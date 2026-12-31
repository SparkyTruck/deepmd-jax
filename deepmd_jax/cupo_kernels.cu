// Multi-architecture CUDA FFI kernels for native DeepMD-JAX simulation acceleration:
//   1. Fused compressed quintic-polynomial radial embedding + environment-matrix
//      contraction (4- and 10-channel, orthorhombic and triclinic cells, selected
//      center subsets, deterministic fixed-64 force and 3x3 box-strain accumulation).
//   2. Fused MP Stage-3 pair frontend (geometry + active-cutoff pruning + direct
//      quintic Horner evaluation + projected SV message field + tanh layer 0 + R_X).
//   3. Fractional-coordinate TSC particle-mesh charge spreading and analytic 27-point
//      gradient gathering for DPLR / DPLR+MP PPPM long-range electrostatics.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

// Continue the endpoint tangent only beyond the final compression knot.
// Reverse kernels evaluate the derivative at the same bounded argument.
__device__ __forceinline__ float extend_quintic(
    float value, float x, float excess, const float* coeff, int stride) {
  if (excess <= 0.0f) return value;
  float slope = __fmaf_rn(5.0f * coeff[0], x, 4.0f * coeff[stride]);
  slope = __fmaf_rn(slope, x, 3.0f * coeff[2 * stride]);
  slope = __fmaf_rn(slope, x, 2.0f * coeff[3 * stride]);
  slope = __fmaf_rn(slope, x, coeff[4 * stride]);
  return __fmaf_rn(excess, slope, value);
}

// Fixed-point scaling factors for deterministic 64-bit integer atomic accumulation.
// 2^32 gives ~2.3e-10 eV/A force resolution up to +-2.1e9 eV/A.
// 2^34 gives ~5.8e-11 e charge-grid resolution up to +-5.3e8 e.
constexpr double kForceFixedScale = 4294967296.0;         // 2^32
constexpr double kInvForceFixedScale = 1.0 / 4294967296.0;
constexpr double kGridFixedScale = 17179869184.0;         // 2^34
constexpr double kInvGridFixedScale = 1.0 / 17179869184.0;

constexpr float kSqrt3 = 1.7320508075688772f;
constexpr float kThreeSqrt2 = 4.242640687119285f;
constexpr float kOneThird = 0.3333333333333333f;

__global__ void zero_f32_kernel(float* buf, int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) buf[idx] = 0.0f;
}

__global__ void zero_i64_kernel(int64_t* buf, int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) buf[idx] = 0;
}

__global__ void convert_i64_to_f32_kernel(
    const int64_t* __restrict__ src,
    float* __restrict__ dst,
    int64_t n,
    double inv_scale) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = static_cast<float>(static_cast<double>(src[idx]) * inv_scale);
  }
}

struct CellGeometry {
  float b[9];
  float rc[9];
  float vol;
};

__device__ __forceinline__ CellGeometry load_cell_geometry(
    const float* __restrict__ box_33,
    int32_t is_ortho) {
  CellGeometry cell;
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    cell.b[k] = box_33[k];
  }
  if (is_ortho) {
    float lx = cell.b[0];
    float ly = cell.b[4];
    float lz = cell.b[8];
    cell.rc[0] = ly * lz;
    cell.rc[1] = lz * lx;
    cell.rc[2] = lx * ly;
    cell.rc[3] = 0.0f;
    cell.rc[4] = 0.0f;
    cell.rc[5] = 0.0f;
    cell.rc[6] = 0.0f;
    cell.rc[7] = 0.0f;
    cell.rc[8] = 0.0f;
    cell.vol = lx * cell.rc[0];
  } else {
    // Row-vector reciprocal cross products matching utils.py:shift().
    cell.rc[0] = cell.b[4] * cell.b[8] - cell.b[5] * cell.b[7];
    cell.rc[1] = cell.b[5] * cell.b[6] - cell.b[3] * cell.b[8];
    cell.rc[2] = cell.b[3] * cell.b[7] - cell.b[4] * cell.b[6];

    cell.rc[3] = cell.b[7] * cell.b[2] - cell.b[8] * cell.b[1];
    cell.rc[4] = cell.b[8] * cell.b[0] - cell.b[6] * cell.b[2];
    cell.rc[5] = cell.b[6] * cell.b[1] - cell.b[7] * cell.b[0];

    cell.rc[6] = cell.b[1] * cell.b[5] - cell.b[2] * cell.b[4];
    cell.rc[7] = cell.b[2] * cell.b[3] - cell.b[0] * cell.b[5];
    cell.rc[8] = cell.b[0] * cell.b[4] - cell.b[1] * cell.b[3];

    cell.vol = cell.b[0] * cell.rc[0] + cell.b[1] * cell.rc[1] + cell.b[2] * cell.rc[2];
  }
  return cell;
}

__device__ __forceinline__ void apply_minimum_image(
    const CellGeometry& cell,
    int32_t is_ortho,
    float& dx,
    float& dy,
    float& dz,
    float& img_x,
    float& img_y,
    float& img_z) {
  if (is_ortho) {
    img_x = floorf((dx * cell.rc[0]) / cell.vol + 0.5f);
    img_y = floorf((dy * cell.rc[1]) / cell.vol + 0.5f);
    img_z = floorf((dz * cell.rc[2]) / cell.vol + 0.5f);
    dx -= img_x * cell.b[0];
    dy -= img_y * cell.b[4];
    dz -= img_z * cell.b[8];
  } else {
    float dot0 = dx * cell.rc[0] + dy * cell.rc[1] + dz * cell.rc[2];
    float dot1 = dx * cell.rc[3] + dy * cell.rc[4] + dz * cell.rc[5];
    float dot2 = dx * cell.rc[6] + dy * cell.rc[7] + dz * cell.rc[8];
    img_x = floorf(dot0 / cell.vol + 0.5f);
    img_y = floorf(dot1 / cell.vol + 0.5f);
    img_z = floorf(dot2 / cell.vol + 0.5f);
    dx -= img_x * cell.b[0] + img_y * cell.b[3] + img_z * cell.b[6];
    dy -= img_x * cell.b[1] + img_y * cell.b[4] + img_z * cell.b[7];
    dz -= img_x * cell.b[2] + img_y * cell.b[5] + img_z * cell.b[8];
  }
}

// ============================================================================
// 1. Fused Compressed Quintic-Polynomial + Environment Matrix Forward/Backward
// ============================================================================

template <bool kUse2nd>
__global__ void __launch_bounds__(64, 8) compressed_embed_fwd_kernel(
    const float* __restrict__ coord_hi,
    const float* __restrict__ coord_lo,
    const float* __restrict__ box_33,
    const int32_t* __restrict__ spatial_perm,
    const int32_t* __restrict__ nbrs_flat,
    const int32_t* __restrict__ center_rows,
    const int32_t* __restrict__ center_groups,
    const int32_t* __restrict__ slot_types,
    const float* __restrict__ poly_table,   // (Z * n_nbr_types, Ngrids, 6, W)
    const float* __restrict__ table_meta,   // (Z * n_nbr_types, 4): [srmin, srmax, delta_hi, delta_lo]
    const float* __restrict__ sr_stats,     // (Z, 2): [sr_mean, inv_sr_std]
    float* __restrict__ out_features,       // (N_centers, X, W)
    int32_t n_atoms,
    int32_t n_centers,
    int32_t m_total,
    int32_t n_nbr_types,
    int32_t ngrids,
    int32_t w_dim,
    float rcut,
    float inv_nnbrs,
    int32_t strict_bounds,
    int32_t is_ortho) {
  constexpr int kXDim = kUse2nd ? 10 : 4;
  int c_idx = blockIdx.x;
  if (c_idx >= n_centers) return;
  int tid = threadIdx.x;

  __shared__ unsigned active_masks[2];
  __shared__ int64_t sh_coeff_base[64];
  __shared__ float sh_x0[64];
  __shared__ float sh_excess[64];
  __shared__ float sh_env[64][kXDim];

  int32_t atom_i = center_rows[c_idx];
  int32_t c_group = center_groups[c_idx];
  float sr_mean = sr_stats[2 * c_group + 0];
  float inv_sr_std = sr_stats[2 * c_group + 1];

  int32_t orig_i = spatial_perm[atom_i];
  float xih = coord_hi[3 * orig_i + 0];
  float yih = coord_hi[3 * orig_i + 1];
  float zih = coord_hi[3 * orig_i + 2];
  float xil = coord_lo[3 * orig_i + 0];
  float yil = coord_lo[3 * orig_i + 1];
  float zil = coord_lo[3 * orig_i + 2];

  CellGeometry cell = load_cell_geometry(box_33, is_ortho);
  float inv_rcut = 1.0f / rcut;
  float rcut2 = rcut * rcut;

  const int32_t* row_nbrs = nbrs_flat + static_cast<int64_t>(atom_i) * m_total;

  for (int w_base = 0; w_base < w_dim; w_base += 64) {
    int w = w_base + tid;
    float acc[kXDim];
    #pragma unroll
    for (int k = 0; k < kXDim; ++k) acc[k] = 0.0f;

    for (int m_base = 0; m_base < m_total; m_base += 64) {
      bool active_slot = false;
      __syncthreads();

      int m = m_base + tid;
      if (m < m_total) {
        int32_t j = row_nbrs[m];
        if (j >= 0 && j < n_atoms) {
          int32_t orig_j = spatial_perm[j];
          float dxh = coord_hi[3 * orig_j + 0] - xih;
          float dyh = coord_hi[3 * orig_j + 1] - yih;
          float dzh = coord_hi[3 * orig_j + 2] - zih;
          float img_x, img_y, img_z;
          apply_minimum_image(cell, is_ortho, dxh, dyh, dzh, img_x, img_y, img_z);
          float dx = dxh + (coord_lo[3 * orig_j + 0] - xil);
          float dy = dyh + (coord_lo[3 * orig_j + 1] - yil);
          float dz = dzh + (coord_lo[3 * orig_j + 2] - zil);
          float r2 = dx * dx + dy * dy + dz * dz;
          if (r2 > 1e-28f && r2 < rcut2) {
            float inv_r = rsqrtf(r2);
            float r = r2 * inv_r;
            float t = r * inv_rcut;
            if (t < 1.0f) {
              const int slot = tid;
              active_slot = true;
              float sw = (1.0f - t) * (1.0f - t) * (1.0f + 2.0f * t);
              float sr_val = sw * inv_r;
              float s = sr_val * inv_sr_std;
              float u_val = (sr_val - sr_mean) * inv_sr_std;

              int32_t n_type = slot_types[m];
              int32_t pair_id = c_group * n_nbr_types + n_type;
              float srmin = table_meta[4 * pair_id + 0];
              float srmax = table_meta[4 * pair_id + 1];
              float delta_hi = table_meta[4 * pair_id + 2];
              float delta_lo = table_meta[4 * pair_id + 3];

              sh_excess[slot] = fmaxf(u_val - srmax, 0.0f);
              float x_rel = fminf(u_val, srmax) - srmin;
              int32_t bin = static_cast<int32_t>(x_rel / delta_hi);
              if (bin < 0) bin = 0;
              if (bin >= ngrids) bin = ngrids - 1;
              float x0 = __fmaf_rn(-static_cast<float>(bin), delta_hi, x_rel)
                         - static_cast<float>(bin) * delta_lo;
              // Absorb 1-2 ULP float rounding just below srmin near r = rcut; only flag truly out-of-range inputs.
              if (u_val < srmin) {
                const float srmin_tol = 4.0f * 1.1920929e-07f * fmaxf(1.0f, fabsf(srmin));
                if (u_val >= srmin - srmin_tol) {
                  bin = 0;
                  x0 = 0.0f;
                } else if (strict_bounds) {
                  x0 = nanf("");
                }
              }

              sh_coeff_base[slot] = (static_cast<int64_t>(pair_id) * ngrids + bin) * (6 * w_dim);
              sh_x0[slot] = x0;

              float ux = dx * inv_r;
              float uy = dy * inv_r;
              float uz = dz * inv_r;
              sh_env[slot][0] = s;
              sh_env[slot][1] = kSqrt3 * s * ux;
              sh_env[slot][2] = kSqrt3 * s * uy;
              sh_env[slot][3] = kSqrt3 * s * uz;
              if constexpr (kUse2nd) {
                sh_env[slot][4] = 3.0f * s * (ux * ux - kOneThird);
                sh_env[slot][5] = 3.0f * s * (uy * uy - kOneThird);
                sh_env[slot][6] = 3.0f * s * (uz * uz - kOneThird);
                sh_env[slot][7] = kThreeSqrt2 * s * ux * uz;
                sh_env[slot][8] = kThreeSqrt2 * s * uy * ux;
                sh_env[slot][9] = kThreeSqrt2 * s * uz * uy;
              }
            }
          }
        }
      }
      // Preserve neighbor order across warps while skipping inactive slots.
      unsigned active_bits = __ballot_sync(0xffffffffu, active_slot);
      if ((tid & 31) == 0) active_masks[tid >> 5] = active_bits;
      __syncthreads();
      unsigned long long remaining = (static_cast<unsigned long long>(active_masks[1]) << 32) | active_masks[0];
      if (w < w_dim) {
        while (remaining) {
          const int v = __ffsll(remaining) - 1;
          remaining &= remaining - 1;
          const float* c_ptr = poly_table + sh_coeff_base[v] + w;
          float x0 = sh_x0[v];
          float c0 = c_ptr[0 * w_dim];
          float c1 = c_ptr[1 * w_dim];
          float c2 = c_ptr[2 * w_dim];
          float c3 = c_ptr[3 * w_dim];
          float c4 = c_ptr[4 * w_dim];
          float c5 = c_ptr[5 * w_dim];
          float p = __fmaf_rn(c0, x0, c1);
          p = __fmaf_rn(p, x0, c2);
          p = __fmaf_rn(p, x0, c3);
          p = __fmaf_rn(p, x0, c4);
          p = __fmaf_rn(p, x0, c5);
          p = extend_quintic(p, x0, sh_excess[v], c_ptr, w_dim);

          #pragma unroll
          for (int k = 0; k < kXDim; ++k) {
            acc[k] = __fmaf_rn(sh_env[v][k], p, acc[k]);
          }
        }
      }
      __syncthreads();
    }

    if (w < w_dim) {
      float* dst = out_features + static_cast<int64_t>(c_idx) * (kXDim * w_dim) + w;
      #pragma unroll
      for (int k = 0; k < kXDim; ++k) {
        dst[k * w_dim] = acc[k] * inv_nnbrs;
      }
    }
  }
}

template <bool kUse2nd>
__global__ void __launch_bounds__(64, 6) compressed_embed_bwd_kernel(
    const float* __restrict__ coord_hi,
    const float* __restrict__ coord_lo,
    const float* __restrict__ box_33,
    const int32_t* __restrict__ spatial_perm,
    const int32_t* __restrict__ nbrs_flat,
    const int32_t* __restrict__ center_rows,
    const int32_t* __restrict__ center_groups,
    const int32_t* __restrict__ slot_types,
    const float* __restrict__ poly_table,
    const float* __restrict__ table_meta,
    const float* __restrict__ sr_stats,
    const float* __restrict__ grad_features,          // (N_centers, X, W)
    unsigned long long* __restrict__ grad_coord_i64,  // (N, 3) in ORIGINAL atom order
    unsigned long long* __restrict__ grad_box_i64,    // (3, 3) full strain derivative
    int32_t n_atoms,
    int32_t n_centers,
    int32_t m_total,
    int32_t n_nbr_types,
    int32_t ngrids,
    int32_t w_dim,
    float rcut,
    float inv_nnbrs,
    int32_t strict_bounds,
    int32_t is_ortho) {
  constexpr int kXDim = kUse2nd ? 10 : 4;
  int c_idx = blockIdx.x;
  if (c_idx >= n_centers) return;
  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;

  __shared__ unsigned active_masks[2];
  __shared__ int32_t sh_orig_j[64];
  __shared__ int64_t sh_coeff_base[64];
  __shared__ float sh_x0[64];
  __shared__ float sh_excess[64];
  __shared__ float sh_ux[64];
  __shared__ float sh_uy[64];
  __shared__ float sh_uz[64];
  __shared__ float sh_inv_r[64];
  __shared__ float sh_s[64];
  __shared__ float sh_ds_dr[64];
  __shared__ float sh_img_x[64];
  __shared__ float sh_img_y[64];
  __shared__ float sh_img_z[64];
  __shared__ float sh_phi[64][kXDim];
  __shared__ float sh_warp_red[2][kXDim + 1];

  int32_t atom_i = center_rows[c_idx];
  int32_t c_group = center_groups[c_idx];
  float sr_mean = sr_stats[2 * c_group + 0];
  float inv_sr_std = sr_stats[2 * c_group + 1];

  int32_t orig_i = spatial_perm[atom_i];
  float xih = coord_hi[3 * orig_i + 0];
  float yih = coord_hi[3 * orig_i + 1];
  float zih = coord_hi[3 * orig_i + 2];
  float xil = coord_lo[3 * orig_i + 0];
  float yil = coord_lo[3 * orig_i + 1];
  float zil = coord_lo[3 * orig_i + 2];

  CellGeometry cell = load_cell_geometry(box_33, is_ortho);
  float inv_rcut = 1.0f / rcut;
  float rcut2 = rcut * rcut;

  const int32_t* row_nbrs = nbrs_flat + static_cast<int64_t>(atom_i) * m_total;

  double center_gx = 0.0;
  double center_gy = 0.0;
  double center_gz = 0.0;
  double local_box_g[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  for (int m_base = 0; m_base < m_total; m_base += 64) {
    bool active_slot = false;
    __syncthreads();

    int m = m_base + tid;
    if (m < m_total) {
      int32_t j = row_nbrs[m];
      if (j >= 0 && j < n_atoms) {
        int32_t orig_j = spatial_perm[j];
        float dxh = coord_hi[3 * orig_j + 0] - xih;
        float dyh = coord_hi[3 * orig_j + 1] - yih;
        float dzh = coord_hi[3 * orig_j + 2] - zih;
        float img_x, img_y, img_z;
        apply_minimum_image(cell, is_ortho, dxh, dyh, dzh, img_x, img_y, img_z);
        float dx = dxh + (coord_lo[3 * orig_j + 0] - xil);
        float dy = dyh + (coord_lo[3 * orig_j + 1] - yil);
        float dz = dzh + (coord_lo[3 * orig_j + 2] - zil);
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 1e-28f && r2 < rcut2) {
          float inv_r = rsqrtf(r2);
          float r = r2 * inv_r;
          float t = r * inv_rcut;
          if (t < 1.0f) {
            const int slot = tid;
            active_slot = true;
            float t2 = t * t;
            float sw = (1.0f - t) * (1.0f - t) * (1.0f + 2.0f * t);
            float sr_val = sw * inv_r;
            float s = sr_val * inv_sr_std;
            float dsr_dr = (t - 1.0f) * (4.0f * t2 + t + 1.0f) * (inv_r * inv_r);
            float ds_dr = dsr_dr * inv_sr_std;
            float u_val = (sr_val - sr_mean) * inv_sr_std;

            int32_t n_type = slot_types[m];
            int32_t pair_id = c_group * n_nbr_types + n_type;
            float srmin = table_meta[4 * pair_id + 0];
            float srmax = table_meta[4 * pair_id + 1];
            float delta_hi = table_meta[4 * pair_id + 2];
            float delta_lo = table_meta[4 * pair_id + 3];

            sh_excess[slot] = fmaxf(u_val - srmax, 0.0f);
            float x_rel = fminf(u_val, srmax) - srmin;
            int32_t bin = static_cast<int32_t>(x_rel / delta_hi);
            if (bin < 0) bin = 0;
            if (bin >= ngrids) bin = ngrids - 1;
            float x0 = __fmaf_rn(-static_cast<float>(bin), delta_hi, x_rel)
                       - static_cast<float>(bin) * delta_lo;
            // Absorb 1-2 ULP float rounding just below srmin near r = rcut; only flag truly out-of-range inputs.
            if (u_val < srmin) {
              const float srmin_tol = 4.0f * 1.1920929e-07f * fmaxf(1.0f, fabsf(srmin));
              if (u_val >= srmin - srmin_tol) {
                bin = 0;
                x0 = 0.0f;
              } else if (strict_bounds) {
                x0 = nanf("");
              }
            }

            float ux = dx * inv_r;
            float uy = dy * inv_r;
            float uz = dz * inv_r;

            sh_orig_j[slot] = orig_j;
            sh_coeff_base[slot] = (static_cast<int64_t>(pair_id) * ngrids + bin) * (6 * w_dim);
            sh_x0[slot] = x0;
            sh_ux[slot] = ux;
            sh_uy[slot] = uy;
            sh_uz[slot] = uz;
            sh_inv_r[slot] = inv_r;
            sh_s[slot] = s;
            sh_ds_dr[slot] = ds_dr;
            sh_img_x[slot] = img_x;
            sh_img_y[slot] = img_y;
            sh_img_z[slot] = img_z;

            sh_phi[slot][0] = 1.0f;
            sh_phi[slot][1] = kSqrt3 * ux;
            sh_phi[slot][2] = kSqrt3 * uy;
            sh_phi[slot][3] = kSqrt3 * uz;
            if constexpr (kUse2nd) {
              sh_phi[slot][4] = 3.0f * (ux * ux - kOneThird);
              sh_phi[slot][5] = 3.0f * (uy * uy - kOneThird);
              sh_phi[slot][6] = 3.0f * (uz * uz - kOneThird);
              sh_phi[slot][7] = kThreeSqrt2 * ux * uz;
              sh_phi[slot][8] = kThreeSqrt2 * uy * ux;
              sh_phi[slot][9] = kThreeSqrt2 * uz * uy;
            }
          }
        }
      }
    }
    // Preserve neighbor order across warps while skipping inactive slots.
    unsigned active_bits = __ballot_sync(0xffffffffu, active_slot);
    if ((tid & 31) == 0) active_masks[tid >> 5] = active_bits;
    __syncthreads();
    unsigned long long remaining = (static_cast<unsigned long long>(active_masks[1]) << 32) | active_masks[0];
    while (remaining) {
      const int v = __ffsll(remaining) - 1;
      remaining &= remaining - 1;
      float x0 = sh_x0[v];
      float s = sh_s[v];
      int64_t c_base = sh_coeff_base[v];

      float local_dx0 = 0.0f;
      float local_denv[kXDim];
      #pragma unroll
      for (int k = 0; k < kXDim; ++k) local_denv[k] = 0.0f;

      for (int w = tid; w < w_dim; w += 64) {
        const float* c_ptr = poly_table + c_base + w;
        const float* g_ptr = grad_features + static_cast<int64_t>(c_idx) * (kXDim * w_dim) + w;
        float c0 = c_ptr[0 * w_dim];
        float c1 = c_ptr[1 * w_dim];
        float c2 = c_ptr[2 * w_dim];
        float c3 = c_ptr[3 * w_dim];
        float c4 = c_ptr[4 * w_dim];
        float c5 = c_ptr[5 * w_dim];

        float p = __fmaf_rn(c0, x0, c1);
        p = __fmaf_rn(p, x0, c2);
        p = __fmaf_rn(p, x0, c3);
        p = __fmaf_rn(p, x0, c4);
        p = __fmaf_rn(p, x0, c5);
        p = extend_quintic(p, x0, sh_excess[v], c_ptr, w_dim);

        float dp = __fmaf_rn(5.0f * c0, x0, 4.0f * c1);
        dp = __fmaf_rn(dp, x0, 3.0f * c2);
        dp = __fmaf_rn(dp, x0, 2.0f * c3);
        dp = __fmaf_rn(dp, x0, c4);

        float gp = 0.0f;
        #pragma unroll
        for (int k = 0; k < kXDim; ++k) {
          float gk = g_ptr[k * w_dim] * inv_nnbrs;
          gp = __fmaf_rn(s * sh_phi[v][k], gk, gp);
          local_denv[k] = __fmaf_rn(gk, p, local_denv[k]);
        }
        local_dx0 = __fmaf_rn(gp, dp, local_dx0);
      }

      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        local_dx0 += __shfl_down_sync(0xFFFFFFFFu, local_dx0, offset);
        #pragma unroll
        for (int k = 0; k < kXDim; ++k) {
          local_denv[k] += __shfl_down_sync(0xFFFFFFFFu, local_denv[k], offset);
        }
      }

      if (lane == 0) {
        sh_warp_red[warp_id][0] = local_dx0;
        #pragma unroll
        for (int k = 0; k < kXDim; ++k) {
          sh_warp_red[warp_id][k + 1] = local_denv[k];
        }
      }
      __syncthreads();

      if (tid == 0) {
        float d_x0 = sh_warp_red[0][0] + sh_warp_red[1][0];
        float d_env[kXDim];
        float d_s = d_x0;
        #pragma unroll
        for (int k = 0; k < kXDim; ++k) {
          d_env[k] = sh_warp_red[0][k + 1] + sh_warp_red[1][k + 1];
          d_s += d_env[k] * sh_phi[v][k];
        }

        float ux = sh_ux[v];
        float uy = sh_uy[v];
        float uz = sh_uz[v];
        float inv_r = sh_inv_r[v];

        float qx = kSqrt3 * s * d_env[1];
        float qy = kSqrt3 * s * d_env[2];
        float qz = kSqrt3 * s * d_env[3];
        if constexpr (kUse2nd) {
          qx += 6.0f * s * ux * d_env[4] + kThreeSqrt2 * s * (uz * d_env[7] + uy * d_env[8]);
          qy += 6.0f * s * uy * d_env[5] + kThreeSqrt2 * s * (ux * d_env[8] + uz * d_env[9]);
          qz += 6.0f * s * uz * d_env[6] + kThreeSqrt2 * s * (ux * d_env[7] + uy * d_env[9]);
        }

        float q_dot_u = qx * ux + qy * uy + qz * uz;
        float radial_factor = d_s * sh_ds_dr[v];
        double gx = static_cast<double>(radial_factor * ux + (qx - q_dot_u * ux) * inv_r);
        double gy = static_cast<double>(radial_factor * uy + (qy - q_dot_u * uy) * inv_r);
        double gz = static_cast<double>(radial_factor * uz + (qz - q_dot_u * uz) * inv_r);

        center_gx -= gx;
        center_gy -= gy;
        center_gz -= gz;

        int32_t orig_j = sh_orig_j[v];
        long long j_gx = llround(gx * kForceFixedScale);
        long long j_gy = llround(gy * kForceFixedScale);
        long long j_gz = llround(gz * kForceFixedScale);
        atomicAdd(&grad_coord_i64[3 * orig_j + 0], static_cast<unsigned long long>(j_gx));
        atomicAdd(&grad_coord_i64[3 * orig_j + 1], static_cast<unsigned long long>(j_gy));
        atomicAdd(&grad_coord_i64[3 * orig_j + 2], static_cast<unsigned long long>(j_gz));

        double ix = static_cast<double>(sh_img_x[v]);
        double iy = static_cast<double>(sh_img_y[v]);
        double iz = static_cast<double>(sh_img_z[v]);
        local_box_g[0] -= ix * gx;
        local_box_g[1] -= ix * gy;
        local_box_g[2] -= ix * gz;
        local_box_g[3] -= iy * gx;
        local_box_g[4] -= iy * gy;
        local_box_g[5] -= iy * gz;
        local_box_g[6] -= iz * gx;
        local_box_g[7] -= iz * gy;
        local_box_g[8] -= iz * gz;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    long long i_gx = llround(center_gx * kForceFixedScale);
    long long i_gy = llround(center_gy * kForceFixedScale);
    long long i_gz = llround(center_gz * kForceFixedScale);
    atomicAdd(&grad_coord_i64[3 * orig_i + 0], static_cast<unsigned long long>(i_gx));
    atomicAdd(&grad_coord_i64[3 * orig_i + 1], static_cast<unsigned long long>(i_gy));
    atomicAdd(&grad_coord_i64[3 * orig_i + 2], static_cast<unsigned long long>(i_gz));

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      if (local_box_g[k] != 0.0) {
        long long bg = llround(local_box_g[k] * kForceFixedScale);
        atomicAdd(&grad_box_i64[k], static_cast<unsigned long long>(bg));
      }
    }
  }
}

ffi::Error CompressedEmbedFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> coord_hi,
    ffi::Buffer<ffi::F32> coord_lo,
    ffi::Buffer<ffi::F32> box_33,
    ffi::Buffer<ffi::S32> spatial_perm,
    ffi::Buffer<ffi::S32> nbrs_flat,
    ffi::Buffer<ffi::S32> center_rows,
    ffi::Buffer<ffi::S32> center_groups,
    ffi::Buffer<ffi::S32> slot_types,
    ffi::Buffer<ffi::F32> poly_table,
    ffi::Buffer<ffi::F32> table_meta,
    ffi::Buffer<ffi::F32> sr_stats,
    float rcut,
    float inv_nnbrs,
    int32_t n_nbr_types,
    int32_t ngrids,
    int32_t x_dim,
    int32_t w_dim,
    int32_t strict_bounds,
    int32_t is_ortho,
    ffi::ResultBuffer<ffi::F32> out_features) {
  int32_t n_atoms = static_cast<int32_t>(coord_hi.dimensions()[0]);
  int32_t n_centers = static_cast<int32_t>(center_rows.dimensions()[0]);
  int32_t m_total = static_cast<int32_t>(nbrs_flat.dimensions()[1]);
  if (n_centers == 0) return ffi::Error::Success();
  if (m_total == 0) {
    int64_t total_out = static_cast<int64_t>(n_centers) * x_dim * w_dim;
    int blocks = static_cast<int>((total_out + 255) / 256);
    zero_f32_kernel<<<blocks, 256, 0, stream>>>(out_features->typed_data(), total_out);
    return ffi::Error::Success();
  }
  if (x_dim == 10) {
    compressed_embed_fwd_kernel<true><<<n_centers, 64, 0, stream>>>(
        coord_hi.typed_data(), coord_lo.typed_data(), box_33.typed_data(),
        spatial_perm.typed_data(), nbrs_flat.typed_data(),
        center_rows.typed_data(), center_groups.typed_data(), slot_types.typed_data(),
        poly_table.typed_data(), table_meta.typed_data(), sr_stats.typed_data(),
        out_features->typed_data(), n_atoms, n_centers, m_total, n_nbr_types,
        ngrids, w_dim, rcut, inv_nnbrs, strict_bounds, is_ortho);
  } else if (x_dim == 4) {
    compressed_embed_fwd_kernel<false><<<n_centers, 64, 0, stream>>>(
        coord_hi.typed_data(), coord_lo.typed_data(), box_33.typed_data(),
        spatial_perm.typed_data(), nbrs_flat.typed_data(),
        center_rows.typed_data(), center_groups.typed_data(), slot_types.typed_data(),
        poly_table.typed_data(), table_meta.typed_data(), sr_stats.typed_data(),
        out_features->typed_data(), n_atoms, n_centers, m_total, n_nbr_types,
        ngrids, w_dim, rcut, inv_nnbrs, strict_bounds, is_ortho);
  } else {
    return ffi::Error::InvalidArgument("x_dim must be 4 or 10.");
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

ffi::Error CompressedEmbedBwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> coord_hi,
    ffi::Buffer<ffi::F32> coord_lo,
    ffi::Buffer<ffi::F32> box_33,
    ffi::Buffer<ffi::S32> spatial_perm,
    ffi::Buffer<ffi::S32> nbrs_flat,
    ffi::Buffer<ffi::S32> center_rows,
    ffi::Buffer<ffi::S32> center_groups,
    ffi::Buffer<ffi::S32> slot_types,
    ffi::Buffer<ffi::F32> poly_table,
    ffi::Buffer<ffi::F32> table_meta,
    ffi::Buffer<ffi::F32> sr_stats,
    ffi::Buffer<ffi::F32> grad_features,
    float rcut,
    float inv_nnbrs,
    int32_t n_nbr_types,
    int32_t ngrids,
    int32_t x_dim,
    int32_t w_dim,
    int32_t strict_bounds,
    int32_t is_ortho,
    ffi::ResultBuffer<ffi::F32> grad_coord,
    ffi::ResultBuffer<ffi::F32> grad_box,
    ffi::ResultBuffer<ffi::S32> grad_coord_i64,
    ffi::ResultBuffer<ffi::S32> grad_box_i64) {
  int32_t n_atoms = static_cast<int32_t>(coord_hi.dimensions()[0]);
  int32_t n_centers = static_cast<int32_t>(center_rows.dimensions()[0]);
  int32_t m_total = static_cast<int32_t>(nbrs_flat.dimensions()[1]);
  int64_t n_coord_elems = static_cast<int64_t>(n_atoms) * 3;
  int threads = 256;
  int zero_blocks = static_cast<int>((n_coord_elems + threads - 1) / threads);
  if (n_centers == 0 || m_total == 0) {
    if (n_coord_elems > 0) {
      zero_f32_kernel<<<zero_blocks, threads, 0, stream>>>(grad_coord->typed_data(), n_coord_elems);
    }
    zero_f32_kernel<<<1, 32, 0, stream>>>(grad_box->typed_data(), 9);
    return ffi::Error::Success();
  }
  zero_i64_kernel<<<zero_blocks, threads, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_coord_i64->typed_data()), n_coord_elems);
  zero_i64_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_box_i64->typed_data()), 9);

  auto* gc_u64 = reinterpret_cast<unsigned long long*>(grad_coord_i64->typed_data());
  auto* gb_u64 = reinterpret_cast<unsigned long long*>(grad_box_i64->typed_data());
  if (x_dim == 10) {
    compressed_embed_bwd_kernel<true><<<n_centers, 64, 0, stream>>>(
        coord_hi.typed_data(), coord_lo.typed_data(), box_33.typed_data(),
        spatial_perm.typed_data(), nbrs_flat.typed_data(),
        center_rows.typed_data(), center_groups.typed_data(), slot_types.typed_data(),
        poly_table.typed_data(), table_meta.typed_data(), sr_stats.typed_data(),
        grad_features.typed_data(), gc_u64, gb_u64,
        n_atoms, n_centers, m_total, n_nbr_types, ngrids, w_dim,
        rcut, inv_nnbrs, strict_bounds, is_ortho);
  } else if (x_dim == 4) {
    compressed_embed_bwd_kernel<false><<<n_centers, 64, 0, stream>>>(
        coord_hi.typed_data(), coord_lo.typed_data(), box_33.typed_data(),
        spatial_perm.typed_data(), nbrs_flat.typed_data(),
        center_rows.typed_data(), center_groups.typed_data(), slot_types.typed_data(),
        poly_table.typed_data(), table_meta.typed_data(), sr_stats.typed_data(),
        grad_features.typed_data(), gc_u64, gb_u64,
        n_atoms, n_centers, m_total, n_nbr_types, ngrids, w_dim,
        rcut, inv_nnbrs, strict_bounds, is_ortho);
  } else {
    return ffi::Error::InvalidArgument("x_dim must be 4 or 10.");
  }

  convert_i64_to_f32_kernel<<<zero_blocks, threads, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_coord_i64->typed_data()),
      grad_coord->typed_data(),
      n_coord_elems,
      kInvForceFixedScale);
  convert_i64_to_f32_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_box_i64->typed_data()),
      grad_box->typed_data(),
      9,
      kInvForceFixedScale);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// ============================================================================
// 2. Fused MP Stage-3 Pair Frontend (Geometry + Direct Poly + SV Field + Tanh)
// ============================================================================

template <bool kUse2nd>
__global__ void __launch_bounds__(128, 4) mp_frontend_fwd_kernel(
    const float* __restrict__ coord,
    const float* __restrict__ box_33,
    const int32_t* __restrict__ spatial_perm,
    const int32_t* __restrict__ atom_rows,      // (B,)
    const int32_t* __restrict__ valid_rows,     // (B,)
    const int32_t* __restrict__ nbrs_b,         // (B, M_b)
    const float* __restrict__ sv_center_zb,     // (B, 4, E)
    const float* __restrict__ sv_target_z,      // (N, 4, E)
    const float* __restrict__ poly_zb,          // (Ngrids, 6, E)
    const float* __restrict__ bias0_zb,         // (E,)
    float* __restrict__ act0_out,               // (B, M_b, E)
    float* __restrict__ env_x_out,              // (B, X, M_b)
    int32_t n_atoms,
    int32_t b_rows,
    int32_t m_cap,
    int32_t ngrids,
    int32_t e_dim,
    float sr_mean,
    float inv_sr_std,
    float srmin,
    float srmax,
    float delta_hi,
    float delta_lo,
    float scale_zb,
    float rcut,
    int32_t is_ortho) {
  constexpr int kXDim = kUse2nd ? 10 : 4;
  // Each warp handles one pair and reduces its derivatives without a block barrier.
  int m = blockIdx.x * 4 + (threadIdx.x >> 5);
  int row = blockIdx.y;
  if (row >= b_rows || m >= m_cap) return;
  int tid = threadIdx.x & 31;

  int64_t pair_slot = static_cast<int64_t>(row) * m_cap + m;
  float* act_dst = act0_out + pair_slot * e_dim;
  float* env_row_base = env_x_out + static_cast<int64_t>(row) * (kXDim * m_cap) + m;

  if (!valid_rows[row]) {
    for (int e = tid; e < e_dim; e += 32) act_dst[e] = 0.0f;
    if (tid < kXDim) env_row_base[tid * m_cap] = 0.0f;
    return;
  }

  int32_t j = nbrs_b[pair_slot];
  if (j < 0 || j >= n_atoms) {
    for (int e = tid; e < e_dim; e += 32) act_dst[e] = 0.0f;
    if (tid < kXDim) env_row_base[tid * m_cap] = 0.0f;
    return;
  }

  int32_t atom_i = atom_rows[row];
  int32_t orig_i = spatial_perm[atom_i];
  int32_t orig_j = spatial_perm[j];

  CellGeometry cell = load_cell_geometry(box_33, is_ortho);
  float dx = coord[3 * orig_j + 0] - coord[3 * orig_i + 0];
  float dy = coord[3 * orig_j + 1] - coord[3 * orig_i + 1];
  float dz = coord[3 * orig_j + 2] - coord[3 * orig_i + 2];
  float img_x, img_y, img_z;
  apply_minimum_image(cell, is_ortho, dx, dy, dz, img_x, img_y, img_z);

  float r2 = dx * dx + dy * dy + dz * dz;
  float rcut2 = rcut * rcut;
  if (!(r2 > 1e-28f && r2 < rcut2)) {
    for (int e = tid; e < e_dim; e += 32) act_dst[e] = 0.0f;
    if (tid < kXDim) env_row_base[tid * m_cap] = 0.0f;
    return;
  }

  float inv_r = rsqrtf(r2);
  float r = r2 * inv_r;
  float t = r / rcut;
  if (t >= 1.0f) {
    for (int e = tid; e < e_dim; e += 32) act_dst[e] = 0.0f;
    if (tid < kXDim) env_row_base[tid * m_cap] = 0.0f;
    return;
  }

  float sw = (1.0f - t) * (1.0f - t) * (1.0f + 2.0f * t);
  float sr_val = sw * inv_r;
  float s = sr_val * inv_sr_std;
  float u_val = (sr_val - sr_mean) * inv_sr_std;

  float ux = dx * inv_r;
  float uy = dy * inv_r;
  float uz = dz * inv_r;
  float r3x = kSqrt3 * s * ux;
  float r3y = kSqrt3 * s * uy;
  float r3z = kSqrt3 * s * uz;

  if (tid == 0) {
    env_row_base[0 * m_cap] = s;
    env_row_base[1 * m_cap] = r3x;
    env_row_base[2 * m_cap] = r3y;
    env_row_base[3 * m_cap] = r3z;
    if constexpr (kUse2nd) {
      env_row_base[4 * m_cap] = 3.0f * s * (ux * ux - kOneThird);
      env_row_base[5 * m_cap] = 3.0f * s * (uy * uy - kOneThird);
      env_row_base[6 * m_cap] = 3.0f * s * (uz * uz - kOneThird);
      env_row_base[7 * m_cap] = kThreeSqrt2 * s * ux * uz;
      env_row_base[8 * m_cap] = kThreeSqrt2 * s * uy * ux;
      env_row_base[9 * m_cap] = kThreeSqrt2 * s * uz * uy;
    }
  }

  const float excess = fmaxf(u_val - srmax, 0.0f);
  float x_rel = fminf(u_val, srmax) - srmin;
  int32_t bin = static_cast<int32_t>(x_rel / delta_hi);
  if (bin < 0) bin = 0;
  if (bin >= ngrids) bin = ngrids - 1;
  float x0 = __fmaf_rn(-static_cast<float>(bin), delta_hi, x_rel)
             - static_cast<float>(bin) * delta_lo;

  const float* poly_bin = poly_zb + static_cast<int64_t>(bin) * (6 * e_dim);
  const float* svc_ptr = sv_center_zb + static_cast<int64_t>(row) * (4 * e_dim);
  const float* svt_ptr = sv_target_z + static_cast<int64_t>(j) * (4 * e_dim);

  for (int e = tid; e < e_dim; e += 32) {
    float c0 = poly_bin[0 * e_dim + e];
    float c1 = poly_bin[1 * e_dim + e];
    float c2 = poly_bin[2 * e_dim + e];
    float c3 = poly_bin[3 * e_dim + e];
    float c4 = poly_bin[4 * e_dim + e];
    float c5 = poly_bin[5 * e_dim + e];
    float direct_e = __fmaf_rn(c0, x0, c1);
    direct_e = __fmaf_rn(direct_e, x0, c2);
    direct_e = __fmaf_rn(direct_e, x0, c3);
    direct_e = __fmaf_rn(direct_e, x0, c4);
    direct_e = __fmaf_rn(direct_e, x0, c5);
    direct_e = extend_quintic(direct_e, x0, excess, poly_bin + e, e_dim);

    float sv0 = svc_ptr[0 * e_dim + e] + svt_ptr[0 * e_dim + e];
    float sv1 = svc_ptr[1 * e_dim + e] + svt_ptr[1 * e_dim + e];
    float sv2 = svc_ptr[2 * e_dim + e] + svt_ptr[2 * e_dim + e];
    float sv3 = svc_ptr[3 * e_dim + e] + svt_ptr[3 * e_dim + e];

    float field_e = sv0 + r3x * sv1 + r3y * sv2 + r3z * sv3 + direct_e;
    field_e = field_e * scale_zb + bias0_zb[e];
    act_dst[e] = tanhf(field_e);
  }
}

template <bool kUse2nd, int kWidth>
__global__ void __launch_bounds__(128, 4) mp_frontend_bwd_kernel(
    const float* __restrict__ coord,
    const float* __restrict__ box_33,
    const int32_t* __restrict__ spatial_perm,
    const int32_t* __restrict__ atom_rows,
    const int32_t* __restrict__ valid_rows,
    const int32_t* __restrict__ nbrs_b,
    const float* __restrict__ sv_center_zb,
    const float* __restrict__ sv_target_z,
    const float* __restrict__ poly_zb,
    const float* __restrict__ act0_saved,
    const float* __restrict__ grad_act0,
    const float* __restrict__ grad_env_x,
    float* __restrict__ grad_sv_center_zb,
    float* __restrict__ grad_sv_target_z,
    unsigned long long* __restrict__ grad_coord_i64,
    unsigned long long* __restrict__ grad_box_i64,
    int32_t n_atoms,
    int32_t b_rows,
    int32_t m_cap,
    int32_t ngrids,
    int32_t channels,
    float sr_mean,
    float inv_sr_std,
    float srmin,
    float srmax,
    float delta_hi,
    float delta_lo,
    float scale_zb,
    float rcut,
    int32_t is_ortho) {
  constexpr int kChunks = kWidth == 64 ? 2 : 8;
  const int e_dim = kWidth == 64 ? 64 : channels;
  constexpr int kXDim = kUse2nd ? 10 : 4;
  // A warp owns a subset of one center's neighbors. Reduce its center
  // gradients locally before merging the partial sums from the other warps.
  const int row = blockIdx.y;
  const int tid = threadIdx.x & 31;
  const int first = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= b_rows || first >= m_cap || !valid_rows[row]) return;
  float center_grad[kChunks][4] = {};
  for (int m = first; m < m_cap; m += gridDim.x * 4) {
    int64_t pair_slot = static_cast<int64_t>(row) * m_cap + m;
    int32_t j = nbrs_b[pair_slot];
    if (j < 0 || j >= n_atoms) continue;

    int32_t atom_i = atom_rows[row];
    int32_t orig_i = spatial_perm[atom_i];
    int32_t orig_j = spatial_perm[j];

    CellGeometry cell = load_cell_geometry(box_33, is_ortho);
    float dx = coord[3 * orig_j + 0] - coord[3 * orig_i + 0];
    float dy = coord[3 * orig_j + 1] - coord[3 * orig_i + 1];
    float dz = coord[3 * orig_j + 2] - coord[3 * orig_i + 2];
    float img_x, img_y, img_z;
    apply_minimum_image(cell, is_ortho, dx, dy, dz, img_x, img_y, img_z);

    float r2 = dx * dx + dy * dy + dz * dz;
    if (!(r2 > 1e-28f && r2 < rcut * rcut)) continue;

    float inv_r = rsqrtf(r2);
    float r = r2 * inv_r;
    float t = r / rcut;
    if (t >= 1.0f) continue;



    float t2 = t * t;
    float sw = (1.0f - t) * (1.0f - t) * (1.0f + 2.0f * t);
    float sr_val = sw * inv_r;
    float s = sr_val * inv_sr_std;
    float dsr_dr = (t - 1.0f) * (4.0f * t2 + t + 1.0f) * (inv_r * inv_r);
    float ds_dr = dsr_dr * inv_sr_std;
    float u_val = (sr_val - sr_mean) * inv_sr_std;

    float ux = dx * inv_r;
    float uy = dy * inv_r;
    float uz = dz * inv_r;
    float r3x = kSqrt3 * s * ux;
    float r3y = kSqrt3 * s * uy;
    float r3z = kSqrt3 * s * uz;

    float x_rel = fminf(u_val, srmax) - srmin;
    int32_t bin = static_cast<int32_t>(x_rel / delta_hi);
    if (bin < 0) bin = 0;
    if (bin >= ngrids) bin = ngrids - 1;
    float x0 = __fmaf_rn(-static_cast<float>(bin), delta_hi, x_rel)
               - static_cast<float>(bin) * delta_lo;

    const float* poly_bin = poly_zb + static_cast<int64_t>(bin) * (6 * e_dim);
    const float* svc_ptr = sv_center_zb + static_cast<int64_t>(row) * (4 * e_dim);
    const float* svt_ptr = sv_target_z + static_cast<int64_t>(j) * (4 * e_dim);
    const float* act_ptr = act0_saved + pair_slot * e_dim;
    const float* gact_ptr = grad_act0 + pair_slot * e_dim;


    float* gsvt_ptr = grad_sv_target_z + static_cast<int64_t>(j) * (4 * e_dim);

    float local_dx0 = 0.0f;
    float local_dr3x = 0.0f;
    float local_dr3y = 0.0f;
    float local_dr3z = 0.0f;

    #pragma unroll 2
    for (int e = tid; e < e_dim; e += 32) {
      float a0 = act_ptr[e];
      float df = gact_ptr[e] * (1.0f - a0 * a0) * scale_zb;

      float df_r3x = df * r3x;
      float df_r3y = df * r3y;
      float df_r3z = df * r3z;
      center_grad[e >> 5][0] += df;
      center_grad[e >> 5][1] += df_r3x;
      center_grad[e >> 5][2] += df_r3y;
      center_grad[e >> 5][3] += df_r3z;

      atomicAdd(&gsvt_ptr[0 * e_dim + e], df);
      atomicAdd(&gsvt_ptr[1 * e_dim + e], df_r3x);
      atomicAdd(&gsvt_ptr[2 * e_dim + e], df_r3y);
      atomicAdd(&gsvt_ptr[3 * e_dim + e], df_r3z);

      float c0 = poly_bin[0 * e_dim + e];
      float c1 = poly_bin[1 * e_dim + e];
      float c2 = poly_bin[2 * e_dim + e];
      float c3 = poly_bin[3 * e_dim + e];
      float c4 = poly_bin[4 * e_dim + e];
      float dp = __fmaf_rn(5.0f * c0, x0, 4.0f * c1);
      dp = __fmaf_rn(dp, x0, 3.0f * c2);
      dp = __fmaf_rn(dp, x0, 2.0f * c3);
      dp = __fmaf_rn(dp, x0, c4);

      local_dx0 = __fmaf_rn(df, dp, local_dx0);
      local_dr3x = __fmaf_rn(df, svc_ptr[1 * e_dim + e] + svt_ptr[1 * e_dim + e], local_dr3x);
      local_dr3y = __fmaf_rn(df, svc_ptr[2 * e_dim + e] + svt_ptr[2 * e_dim + e], local_dr3y);
      local_dr3z = __fmaf_rn(df, svc_ptr[3 * e_dim + e] + svt_ptr[3 * e_dim + e], local_dr3z);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      local_dx0 += __shfl_down_sync(0xFFFFFFFFu, local_dx0, offset);
      local_dr3x += __shfl_down_sync(0xFFFFFFFFu, local_dr3x, offset);
      local_dr3y += __shfl_down_sync(0xFFFFFFFFu, local_dr3y, offset);
      local_dr3z += __shfl_down_sync(0xFFFFFFFFu, local_dr3z, offset);
    }
    if (tid == 0) {
      const float* genv_base = grad_env_x + static_cast<int64_t>(row) * (kXDim * m_cap) + m;
      float d_x0 = local_dx0;
      float d_env[kXDim];
      d_env[0] = genv_base[0 * m_cap];
      d_env[1] = genv_base[1 * m_cap] + (local_dr3x);
      d_env[2] = genv_base[2 * m_cap] + (local_dr3y);
      d_env[3] = genv_base[3 * m_cap] + (local_dr3z);
      if constexpr (kUse2nd) {
        #pragma unroll
        for (int k = 4; k < 10; ++k) {
          d_env[k] = genv_base[k * m_cap];
        }
      }

      float phi[kXDim];
      phi[0] = 1.0f;
      phi[1] = kSqrt3 * ux;
      phi[2] = kSqrt3 * uy;
      phi[3] = kSqrt3 * uz;
      if constexpr (kUse2nd) {
        phi[4] = 3.0f * (ux * ux - kOneThird);
        phi[5] = 3.0f * (uy * uy - kOneThird);
        phi[6] = 3.0f * (uz * uz - kOneThird);
        phi[7] = kThreeSqrt2 * ux * uz;
        phi[8] = kThreeSqrt2 * uy * ux;
        phi[9] = kThreeSqrt2 * uz * uy;
      }

      float d_s = d_x0;
      #pragma unroll
      for (int k = 0; k < kXDim; ++k) {
        d_s += d_env[k] * phi[k];
      }

      float qx = kSqrt3 * s * d_env[1];
      float qy = kSqrt3 * s * d_env[2];
      float qz = kSqrt3 * s * d_env[3];
      if constexpr (kUse2nd) {
        qx += 6.0f * s * ux * d_env[4] + kThreeSqrt2 * s * (uz * d_env[7] + uy * d_env[8]);
        qy += 6.0f * s * uy * d_env[5] + kThreeSqrt2 * s * (ux * d_env[8] + uz * d_env[9]);
        qz += 6.0f * s * uz * d_env[6] + kThreeSqrt2 * s * (ux * d_env[7] + uy * d_env[9]);
      }

      float q_dot_u = qx * ux + qy * uy + qz * uz;
      float radial_factor = d_s * ds_dr;
      double gx = static_cast<double>(radial_factor * ux + (qx - q_dot_u * ux) * inv_r);
      double gy = static_cast<double>(radial_factor * uy + (qy - q_dot_u * uy) * inv_r);
      double gz = static_cast<double>(radial_factor * uz + (qz - q_dot_u * uz) * inv_r);

      long long j_gx = llround(gx * kForceFixedScale);
      long long j_gy = llround(gy * kForceFixedScale);
      long long j_gz = llround(gz * kForceFixedScale);
      atomicAdd(&grad_coord_i64[3 * orig_j + 0], static_cast<unsigned long long>(j_gx));
      atomicAdd(&grad_coord_i64[3 * orig_j + 1], static_cast<unsigned long long>(j_gy));
      atomicAdd(&grad_coord_i64[3 * orig_j + 2], static_cast<unsigned long long>(j_gz));
      atomicAdd(&grad_coord_i64[3 * orig_i + 0], static_cast<unsigned long long>(-j_gx));
      atomicAdd(&grad_coord_i64[3 * orig_i + 1], static_cast<unsigned long long>(-j_gy));
      atomicAdd(&grad_coord_i64[3 * orig_i + 2], static_cast<unsigned long long>(-j_gz));

      double imgs[3] = {static_cast<double>(img_x), static_cast<double>(img_y), static_cast<double>(img_z)};
      double gs[3] = {gx, gy, gz};
      #pragma unroll
      for (int a = 0; a < 3; ++a) {
        if (imgs[a] != 0.0) {
          #pragma unroll
          for (int b = 0; b < 3; ++b) {
            long long bg = llround(-imgs[a] * gs[b] * kForceFixedScale);
            if (bg != 0) {
              atomicAdd(&grad_box_i64[3 * a + b], static_cast<unsigned long long>(bg));
            }
          }
        }
      }
    }
  }
  float* center = grad_sv_center_zb + static_cast<int64_t>(row) * (4 * e_dim);
  for (int e = tid; e < e_dim; e += 32) {
    #pragma unroll
    for (int channel = 0; channel < 4; ++channel) {
      atomicAdd(&center[channel * e_dim + e], center_grad[e >> 5][channel]);
    }
  }
}

ffi::Error MpFrontendFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> coord,
    ffi::Buffer<ffi::F32> box_33,
    ffi::Buffer<ffi::S32> spatial_perm,
    ffi::Buffer<ffi::S32> atom_rows,
    ffi::Buffer<ffi::S32> valid_rows,
    ffi::Buffer<ffi::S32> nbrs_b,
    ffi::Buffer<ffi::F32> sv_center_zb,
    ffi::Buffer<ffi::F32> sv_target_z,
    ffi::Buffer<ffi::F32> poly_zb,
    ffi::Buffer<ffi::F32> bias0_zb,
    float sr_mean,
    float inv_sr_std,
    float srmin,
    float srmax,
    float delta_hi,
    float delta_lo,
    float scale_zb,
    float rcut,
    int32_t ngrids,
    int32_t x_dim,
    int32_t e_dim,
    int32_t is_ortho,
    ffi::ResultBuffer<ffi::F32> act0_out,
    ffi::ResultBuffer<ffi::F32> env_x_out) {
  int32_t n_atoms = static_cast<int32_t>(coord.dimensions()[0]);
  int32_t b_rows = static_cast<int32_t>(nbrs_b.dimensions()[0]);
  int32_t m_cap = static_cast<int32_t>(nbrs_b.dimensions()[1]);
  if (b_rows == 0 || m_cap == 0) return ffi::Error::Success();

  dim3 grid((m_cap + 3) / 4, b_rows);
  if (x_dim == 10) {
    mp_frontend_fwd_kernel<true><<<grid, 128, 0, stream>>>(
        coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
        atom_rows.typed_data(), valid_rows.typed_data(), nbrs_b.typed_data(),
        sv_center_zb.typed_data(), sv_target_z.typed_data(),
        poly_zb.typed_data(), bias0_zb.typed_data(),
        act0_out->typed_data(), env_x_out->typed_data(),
        n_atoms, b_rows, m_cap, ngrids, e_dim,
        sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
  } else if (x_dim == 4) {
    mp_frontend_fwd_kernel<false><<<grid, 128, 0, stream>>>(
        coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
        atom_rows.typed_data(), valid_rows.typed_data(), nbrs_b.typed_data(),
        sv_center_zb.typed_data(), sv_target_z.typed_data(),
        poly_zb.typed_data(), bias0_zb.typed_data(),
        act0_out->typed_data(), env_x_out->typed_data(),
        n_atoms, b_rows, m_cap, ngrids, e_dim,
        sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
  } else {
    return ffi::Error::InvalidArgument("x_dim must be 4 or 10.");
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

ffi::Error MpFrontendBwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> coord,
    ffi::Buffer<ffi::F32> box_33,
    ffi::Buffer<ffi::S32> spatial_perm,
    ffi::Buffer<ffi::S32> atom_rows,
    ffi::Buffer<ffi::S32> valid_rows,
    ffi::Buffer<ffi::S32> nbrs_b,
    ffi::Buffer<ffi::F32> sv_center_zb,
    ffi::Buffer<ffi::F32> sv_target_z,
    ffi::Buffer<ffi::F32> poly_zb,
    ffi::Buffer<ffi::F32> act0_saved,
    ffi::Buffer<ffi::F32> grad_act0,
    ffi::Buffer<ffi::F32> grad_env_x,
    float sr_mean,
    float inv_sr_std,
    float srmin,
    float srmax,
    float delta_hi,
    float delta_lo,
    float scale_zb,
    float rcut,
    int32_t ngrids,
    int32_t x_dim,
    int32_t e_dim,
    int32_t is_ortho,
    ffi::ResultBuffer<ffi::F32> grad_coord,
    ffi::ResultBuffer<ffi::F32> grad_box,
    ffi::ResultBuffer<ffi::F32> grad_sv_center_zb,
    ffi::ResultBuffer<ffi::F32> grad_sv_target_z,
    ffi::ResultBuffer<ffi::S32> grad_coord_i64,
    ffi::ResultBuffer<ffi::S32> grad_box_i64) {
  int32_t n_atoms = static_cast<int32_t>(coord.dimensions()[0]);
  int32_t b_rows = static_cast<int32_t>(nbrs_b.dimensions()[0]);
  int32_t m_cap = static_cast<int32_t>(nbrs_b.dimensions()[1]);
  int64_t n_coord_elems = static_cast<int64_t>(n_atoms) * 3;
  int64_t n_gsvc = static_cast<int64_t>(b_rows) * 4 * e_dim;
  int64_t n_gsvt = static_cast<int64_t>(n_atoms) * 4 * e_dim;
  int threads = 256;

  if (n_gsvc > 0) {
    zero_f32_kernel<<<static_cast<int>((n_gsvc + threads - 1) / threads), threads, 0, stream>>>(
        grad_sv_center_zb->typed_data(), n_gsvc);
  }
  if (n_gsvt > 0) {
    zero_f32_kernel<<<static_cast<int>((n_gsvt + threads - 1) / threads), threads, 0, stream>>>(
        grad_sv_target_z->typed_data(), n_gsvt);
  }
  if (b_rows == 0 || m_cap == 0) {
    if (n_coord_elems > 0) {
      zero_f32_kernel<<<static_cast<int>((n_coord_elems + threads - 1) / threads), threads, 0, stream>>>(
          grad_coord->typed_data(), n_coord_elems);
    }
    zero_f32_kernel<<<1, 32, 0, stream>>>(grad_box->typed_data(), 9);
    return ffi::Error::Success();
  }

  int coord_blocks = static_cast<int>((n_coord_elems + threads - 1) / threads);
  zero_i64_kernel<<<coord_blocks, threads, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_coord_i64->typed_data()), n_coord_elems);
  zero_i64_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_box_i64->typed_data()), 9);

  auto* gc_u64 = reinterpret_cast<unsigned long long*>(grad_coord_i64->typed_data());
  auto* gb_u64 = reinterpret_cast<unsigned long long*>(grad_box_i64->typed_data());
  dim3 grid(1, b_rows);

  if (e_dim < 1 || e_dim > 256 || (x_dim != 10 && x_dim != 4)) {
    return ffi::Error::InvalidArgument("Unsupported MP channel count or environment dimension.");
  }
  // Compile the common width separately so each lane keeps two channels in registers.
  auto launch = [&](auto second_order, auto width) {
    mp_frontend_bwd_kernel<decltype(second_order)::value, decltype(width)::value><<<grid, 128, 0, stream>>>(
        coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
        atom_rows.typed_data(), valid_rows.typed_data(), nbrs_b.typed_data(),
        sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
        act0_saved.typed_data(), grad_act0.typed_data(), grad_env_x.typed_data(),
        grad_sv_center_zb->typed_data(), grad_sv_target_z->typed_data(),
        gc_u64, gb_u64, n_atoms, b_rows, m_cap, ngrids, e_dim,
        sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
  };
  if (e_dim == 64) {
    if (x_dim == 10) launch(std::true_type{}, std::integral_constant<int, 64>{});
    else launch(std::false_type{}, std::integral_constant<int, 64>{});
  } else {
    if (x_dim == 10) launch(std::true_type{}, std::integral_constant<int, 0>{});
    else launch(std::false_type{}, std::integral_constant<int, 0>{});
  }

  convert_i64_to_f32_kernel<<<coord_blocks, threads, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_coord_i64->typed_data()),
      grad_coord->typed_data(),
      n_coord_elems,
      kInvForceFixedScale);
  convert_i64_to_f32_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_box_i64->typed_data()),
      grad_box->typed_data(),
      9,
      kInvForceFixedScale);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// ============================================================================
// 3. Fractional-Coordinate TSC Particle-Mesh Spread & Analytic Gather (DPLR)
// ============================================================================

__device__ __forceinline__ void p3m_tsc_axis(
    float frac_val,
    int mesh_n,
    int idx_out[3],
    float w_out[3],
    float dw_out[3]) {
  float wrapped = frac_val - floorf(frac_val);
  if (wrapped >= 1.0f) wrapped -= 1.0f;
  if (wrapped < 0.0f) wrapped += 1.0f;
  float scaled = wrapped * static_cast<float>(mesh_n);
  float center_f = nearbyintf(scaled);
  int center_i = static_cast<int>(center_f);
  float offset = scaled - center_f;

  #pragma unroll
  for (int d = -1; d <= 1; ++d) {
    int m = (center_i + d) % mesh_n;
    if (m < 0) m += mesh_n;
    idx_out[d + 1] = m;
  }

  float om = offset - 0.5f;
  float op = offset + 0.5f;
  w_out[0] = 0.5f * om * om;
  w_out[1] = 0.75f - offset * offset;
  w_out[2] = 0.5f * op * op;

  dw_out[0] = om;
  dw_out[1] = -2.0f * offset;
  dw_out[2] = op;
}

__global__ void p3m_tsc_spread_fwd_kernel(
    const float* __restrict__ frac_coord,
    const float* __restrict__ charges,
    unsigned long long* __restrict__ grid_i64,
    int32_t n_charges,
    int32_t mx,
    int32_t my,
    int32_t mz) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_charges) return;

  float q = charges[i];
  if (q == 0.0f) return;

  int ix[3], iy[3], iz[3];
  float wx[3], wy[3], wz[3];
  float dwx[3], dwy[3], dwz[3];
  p3m_tsc_axis(frac_coord[3 * i + 0], mx, ix, wx, dwx);
  p3m_tsc_axis(frac_coord[3 * i + 1], my, iy, wy, dwy);
  p3m_tsc_axis(frac_coord[3 * i + 2], mz, iz, wz, dwz);

  double q_scaled = static_cast<double>(q) * kGridFixedScale;
  for (int a = 0; a < 3; ++a) {
    int64_t base_x = static_cast<int64_t>(ix[a]) * my;
    float w_a = wx[a];
    for (int b = 0; b < 3; ++b) {
      int64_t base_xy = (base_x + iy[b]) * mz;
      float w_ab = w_a * wy[b];
      for (int c = 0; c < 3; ++c) {
        long long val = llround(q_scaled * static_cast<double>(w_ab * wz[c]));
        if (val != 0) {
          atomicAdd(&grid_i64[base_xy + iz[c]], static_cast<unsigned long long>(val));
        }
      }
    }
  }
}

__global__ void p3m_tsc_spread_bwd_kernel(
    const float* __restrict__ frac_coord,
    const float* __restrict__ charges,
    const float* __restrict__ grad_grid,
    float* __restrict__ grad_frac,
    float* __restrict__ grad_charges,
    int32_t n_charges,
    int32_t mx,
    int32_t my,
    int32_t mz) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_charges) return;

  int ix[3], iy[3], iz[3];
  float wx[3], wy[3], wz[3];
  float dwx[3], dwy[3], dwz[3];
  p3m_tsc_axis(frac_coord[3 * i + 0], mx, ix, wx, dwx);
  p3m_tsc_axis(frac_coord[3 * i + 1], my, iy, wy, dwy);
  p3m_tsc_axis(frac_coord[3 * i + 2], mz, iz, wz, dwz);

  double g_q = 0.0;
  double d_mx = 0.0;
  double d_my = 0.0;
  double d_mz = 0.0;

  for (int a = 0; a < 3; ++a) {
    int64_t base_x = static_cast<int64_t>(ix[a]) * my;
    for (int b = 0; b < 3; ++b) {
      int64_t base_xy = (base_x + iy[b]) * mz;
      for (int c = 0; c < 3; ++c) {
        double g_val = static_cast<double>(grad_grid[base_xy + iz[c]]);
        g_q += g_val * static_cast<double>(wx[a] * wy[b] * wz[c]);
        d_mx += g_val * static_cast<double>(dwx[a] * wy[b] * wz[c]);
        d_my += g_val * static_cast<double>(wx[a] * dwy[b] * wz[c]);
        d_mz += g_val * static_cast<double>(wx[a] * wy[b] * dwz[c]);
      }
    }
  }

  double q = static_cast<double>(charges[i]);
  grad_charges[i] = static_cast<float>(g_q);
  grad_frac[3 * i + 0] = static_cast<float>(d_mx * q * static_cast<double>(mx));
  grad_frac[3 * i + 1] = static_cast<float>(d_my * q * static_cast<double>(my));
  grad_frac[3 * i + 2] = static_cast<float>(d_mz * q * static_cast<double>(mz));
}

ffi::Error P3mTscSpreadFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> frac_coord,
    ffi::Buffer<ffi::F32> charges,
    int32_t mx,
    int32_t my,
    int32_t mz,
    ffi::ResultBuffer<ffi::F32> grid,
    ffi::ResultBuffer<ffi::S32> grid_i64) {
  int32_t n_charges = static_cast<int32_t>(charges.dimensions()[0]);
  int64_t total_grid = static_cast<int64_t>(mx) * my * mz;
  int threads = 256;
  int grid_blocks = static_cast<int>((total_grid + threads - 1) / threads);
  zero_i64_kernel<<<grid_blocks, threads, 0, stream>>>(
      reinterpret_cast<int64_t*>(grid_i64->typed_data()), total_grid);

  if (n_charges > 0) {
    int q_blocks = (n_charges + threads - 1) / threads;
    p3m_tsc_spread_fwd_kernel<<<q_blocks, threads, 0, stream>>>(
        frac_coord.typed_data(),
        charges.typed_data(),
        reinterpret_cast<unsigned long long*>(grid_i64->typed_data()),
        n_charges, mx, my, mz);
  }

  convert_i64_to_f32_kernel<<<grid_blocks, threads, 0, stream>>>(
      reinterpret_cast<int64_t*>(grid_i64->typed_data()),
      grid->typed_data(),
      total_grid,
      kInvGridFixedScale);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

ffi::Error P3mTscSpreadBwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> frac_coord,
    ffi::Buffer<ffi::F32> charges,
    ffi::Buffer<ffi::F32> grad_grid,
    int32_t mx,
    int32_t my,
    int32_t mz,
    ffi::ResultBuffer<ffi::F32> grad_frac,
    ffi::ResultBuffer<ffi::F32> grad_charges) {
  int32_t n_charges = static_cast<int32_t>(charges.dimensions()[0]);
  if (n_charges > 0) {
    int threads = 256;
    int q_blocks = (n_charges + threads - 1) / threads;
    p3m_tsc_spread_bwd_kernel<<<q_blocks, threads, 0, stream>>>(
        frac_coord.typed_data(),
        charges.typed_data(),
        grad_grid.typed_data(),
        grad_frac->typed_data(),
        grad_charges->typed_data(),
        n_charges, mx, my, mz);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}


// ============================================================================
// 2b. Fused MP Stage-3 Full MLP + Environment Contraction (E in {32, 64, 128}, L<=3)
// ============================================================================

template <bool kUse2nd, int kEDim>
__global__ void __launch_bounds__(128, 2) mp_stage3_fwd_kernel(
    const float* __restrict__ coord,
    const float* __restrict__ box_33,
    const int32_t* __restrict__ spatial_perm,
    const int32_t* __restrict__ atom_rows,      // (B,)
    const int32_t* __restrict__ nbrs_b,         // (B, M_b)
    const float* __restrict__ sv_center_zb,     // (B, 4, E)
    const float* __restrict__ sv_target_z,      // (N, 4, E)
    const float* __restrict__ poly_zb,          // (Ngrids, 6, E)
    const float* __restrict__ kernels_zb,       // (H_or_2H, E, E)
    const float* __restrict__ biases_zb,        // (1 + H, E)
    const float* __restrict__ dts_zb,           // (max(1, H), E)
    float* __restrict__ acc_out,                // (B, X, E)
    int32_t n_atoms,
    int32_t b_rows,
    int32_t m_cap,
    int32_t ngrids,
    int32_t num_hidden,
    float sr_mean,
    float inv_sr_std,
    float srmin,
    float srmax,
    float delta_hi,
    float delta_lo,
    float scale_zb,
    float rcut,
    int32_t is_ortho) {
  constexpr int kXDim = kUse2nd ? 10 : 4;
  constexpr int kGroups = 128 / kEDim;
  constexpr int kStride = kEDim + 1;
  constexpr int kBatch = 8;

  __shared__ float s_W[2][kEDim <= 64 ? kEDim : 1][kStride];
  __shared__ float s_bias[4][kEDim];
  __shared__ float s_dt[3][kEDim];
  __shared__ float s_buf[kGroups][kBatch][kStride];
  __shared__ int32_t s_j[kGroups][kEDim];
  __shared__ float s_u[kGroups][kEDim];
  __shared__ float s_s[kGroups][kEDim];
  __shared__ float s_ux[kGroups][kEDim];
  __shared__ float s_uy[kGroups][kEDim];
  __shared__ float s_uz[kGroups][kEDim];
  __shared__ int32_t s_cnt[kGroups];
  __shared__ int warp_counts[kGroups][kEDim / 32];

  const int tid = threadIdx.x;
  const int g = tid / kEDim;
  const int e = tid % kEDim;
  const int row = blockIdx.x * kGroups + g;
  const bool row_valid = (row < b_rows);

  // Stream wide weights through the read-only cache to stay below 48 KiB.
  const int smem_hidden = kEDim > 64 ? 0 : ((num_hidden < 2) ? num_hidden : 2);
  for (int idx = tid; idx < smem_hidden * kEDim * kEDim; idx += 128) {
    int h = idx / (kEDim * kEDim);
    int rem = idx % (kEDim * kEDim);
    s_W[h][rem / kEDim][rem % kEDim] = __ldg(&kernels_zb[idx]);
  }
  for (int idx = tid; idx < (1 + num_hidden) * kEDim; idx += 128) {
    s_bias[idx / kEDim][idx % kEDim] = __ldg(&biases_zb[idx]);
  }
  for (int idx = tid; idx < num_hidden * kEDim; idx += 128) {
    s_dt[idx / kEDim][idx % kEDim] = __ldg(&dts_zb[idx]);
  }
  __syncthreads();

  CellGeometry cell = load_cell_geometry(box_33, is_ortho);
  int32_t orig_i = 0;
  float xi = 0.0f, yi = 0.0f, zi = 0.0f;
  float svc0 = 0.0f, svc1 = 0.0f, svc2 = 0.0f, svc3 = 0.0f;
  if (row_valid) {
    int32_t atom_i = __ldg(&atom_rows[row]);
    orig_i = __ldg(&spatial_perm[atom_i]);
    xi = __ldg(&coord[3 * orig_i + 0]);
    yi = __ldg(&coord[3 * orig_i + 1]);
    zi = __ldg(&coord[3 * orig_i + 2]);
    const float* svc_ptr = sv_center_zb + static_cast<int64_t>(row) * (4 * kEDim) + e;
    svc0 = __ldg(&svc_ptr[0 * kEDim]);
    svc1 = __ldg(&svc_ptr[1 * kEDim]);
    svc2 = __ldg(&svc_ptr[2 * kEDim]);
    svc3 = __ldg(&svc_ptr[3 * kEDim]);
  }

  float acc_reg[kXDim];
  #pragma unroll
  for (int x = 0; x < kXDim; ++x) acc_reg[x] = 0.0f;

  const float rcut2 = rcut * rcut;
  const float b0_e = s_bias[0][e];
  const float b1_e = (num_hidden >= 1) ? s_bias[1][e] : 0.0f;
  const float b2_e = (num_hidden >= 2) ? s_bias[2][e] : 0.0f;
  const float b3_e = (num_hidden >= 3) ? s_bias[3][e] : 0.0f;
  const float dt0_e = (num_hidden >= 1) ? s_dt[0][e] : 1.0f;
  const float dt1_e = (num_hidden >= 2) ? s_dt[1][e] : 1.0f;
  const float dt2_e = (num_hidden >= 3) ? s_dt[2][e] : 1.0f;

  for (int m_base = 0; m_base < m_cap; m_base += kEDim) {
    if (e == 0) s_cnt[g] = 0;
    __syncthreads();

    int m = m_base + e;
    bool active = false;
    int32_t j = -1;
    float u_val = 0.0f, s_val = 0.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f;
    if (row_valid && m < m_cap) {
      j = __ldg(&nbrs_b[static_cast<int64_t>(row) * m_cap + m]);
      if (j >= 0 && j < n_atoms) {
        int32_t orig_j = __ldg(&spatial_perm[j]);
        float dx = __ldg(&coord[3 * orig_j + 0]) - xi;
        float dy = __ldg(&coord[3 * orig_j + 1]) - yi;
        float dz = __ldg(&coord[3 * orig_j + 2]) - zi;
        float img_x, img_y, img_z;
        apply_minimum_image(cell, is_ortho, dx, dy, dz, img_x, img_y, img_z);
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 1e-28f && r2 < rcut2) {
          float inv_r = rsqrtf(r2);
          float r = r2 * inv_r;
          float t = r / rcut;
          if (t < 1.0f) {
            active = true;
            float sw = (1.0f - t) * (1.0f - t) * (1.0f + 2.0f * t);
            float sr_val = sw * inv_r;
            s_val = sr_val * inv_sr_std;
            u_val = (sr_val - sr_mean) * inv_sr_std;
            ux = dx * inv_r;
            uy = dy * inv_r;
            uz = dz * inv_r;
          }
        }
      }
    }

    const int warp_in_group = e >> 5;
    const int lane = e & 31;
    uint32_t mask_w = __ballot_sync(0xFFFFFFFFu, active);
    int prefix_w = __popc(mask_w & ((1u << lane) - 1u));
    int total_w = __popc(mask_w);
    if constexpr (kEDim >= 64) {
      if (lane == 0) warp_counts[g][warp_in_group] = total_w;
      __syncthreads();
      int base_w = 0;
      for (int w = 0; w < warp_in_group; ++w) base_w += warp_counts[g][w];
      if (e == kEDim - 32) s_cnt[g] = base_w + total_w;
      if (active) {
        int dst = base_w + prefix_w;
        s_j[g][dst] = j;
        s_u[g][dst] = u_val;
        s_s[g][dst] = s_val;
        s_ux[g][dst] = ux;
        s_uy[g][dst] = uy;
        s_uz[g][dst] = uz;
      }
    } else {
      if (lane == 0) s_cnt[g] = total_w;
      if (active) {
        s_j[g][prefix_w] = j;
        s_u[g][prefix_w] = u_val;
        s_s[g][prefix_w] = s_val;
        s_ux[g][prefix_w] = ux;
        s_uy[g][prefix_w] = uy;
        s_uz[g][prefix_w] = uz;
      }
    }
    __syncthreads();

    int max_cnt = 0;
    #pragma unroll
    for (int gg = 0; gg < kGroups; ++gg) {
      if (s_cnt[gg] > max_cnt) max_cnt = s_cnt[gg];
    }
    const int my_cnt = s_cnt[g];

    for (int p_base = 0; p_base < max_cnt; p_base += kBatch) {
      float a_cur[kBatch] = {};

      #pragma unroll
      for (int p = 0; p < kBatch; ++p) {
        int idx = p_base + p;
        if (idx < my_cnt) {
          int32_t nbr_j = s_j[g][idx];
          float sp = s_s[g][idx];
          float r3x = kSqrt3 * sp * s_ux[g][idx];
          float r3y = kSqrt3 * sp * s_uy[g][idx];
          float r3z = kSqrt3 * sp * s_uz[g][idx];

          const float excess = fmaxf(s_u[g][idx] - srmax, 0.0f);
          float x_rel = fminf(s_u[g][idx], srmax) - srmin;
          int32_t bin = static_cast<int32_t>(x_rel / delta_hi);
          if (bin < 0) bin = 0;
          if (bin >= ngrids) bin = ngrids - 1;
          float x0 = __fmaf_rn(-static_cast<float>(bin), delta_hi, x_rel)
                     - static_cast<float>(bin) * delta_lo;

          const float* poly_bin = poly_zb + static_cast<int64_t>(bin) * (6 * kEDim) + e;
          float direct_e = __fmaf_rn(__ldg(&poly_bin[0 * kEDim]), x0, __ldg(&poly_bin[1 * kEDim]));
          direct_e = __fmaf_rn(direct_e, x0, __ldg(&poly_bin[2 * kEDim]));
          direct_e = __fmaf_rn(direct_e, x0, __ldg(&poly_bin[3 * kEDim]));
          direct_e = __fmaf_rn(direct_e, x0, __ldg(&poly_bin[4 * kEDim]));
          direct_e = __fmaf_rn(direct_e, x0, __ldg(&poly_bin[5 * kEDim]));
          direct_e = extend_quintic(direct_e, x0, excess, poly_bin, kEDim);

          const float* svt_ptr = sv_target_z + static_cast<int64_t>(nbr_j) * (4 * kEDim) + e;
          float sv0 = svc0 + __ldg(&svt_ptr[0 * kEDim]);
          float sv1 = svc1 + __ldg(&svt_ptr[1 * kEDim]);
          float sv2 = svc2 + __ldg(&svt_ptr[2 * kEDim]);
          float sv3 = svc3 + __ldg(&svt_ptr[3 * kEDim]);
          float field_e = (sv0 + r3x * sv1 + r3y * sv2 + r3z * sv3 + direct_e) * scale_zb + b0_e;
          a_cur[p] = tanhf(field_e);
        }
      }

      if (num_hidden >= 1) {
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) s_buf[g][p][e] = a_cur[p];
        __syncthreads();

        float z1[kBatch];
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) z1[p] = b1_e;
        #pragma unroll 8
        for (int k = 0; k < kEDim; ++k) {
          float w = kEDim <= 64 ? s_W[0][k][e] : __ldg(&kernels_zb[(0 * kEDim + k) * kEDim + e]);
          #pragma unroll
          for (int p = 0; p < kBatch; ++p) {
            z1[p] = __fmaf_rn(s_buf[g][p][k], w, z1[p]);
          }
        }
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) {
          if (p_base + p < my_cnt) {
            a_cur[p] = __fmaf_rn(tanhf(z1[p]), dt0_e, a_cur[p]);
          }
        }
        __syncthreads();
      }

      if (num_hidden >= 2) {
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) s_buf[g][p][e] = a_cur[p];
        __syncthreads();

        float z2[kBatch];
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) z2[p] = b2_e;
        #pragma unroll 8
        for (int k = 0; k < kEDim; ++k) {
          float w = kEDim <= 64 ? s_W[1][k][e] : __ldg(&kernels_zb[(1 * kEDim + k) * kEDim + e]);
          #pragma unroll
          for (int p = 0; p < kBatch; ++p) {
            z2[p] = __fmaf_rn(s_buf[g][p][k], w, z2[p]);
          }
        }
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) {
          if (p_base + p < my_cnt) {
            a_cur[p] = __fmaf_rn(tanhf(z2[p]), dt1_e, a_cur[p]);
          }
        }
        __syncthreads();
      }

      if (num_hidden >= 3) {
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) s_buf[g][p][e] = a_cur[p];
        __syncthreads();

        float z3[kBatch];
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) z3[p] = b3_e;
        const float* w2_col = kernels_zb + 2 * kEDim * kEDim + e;
        #pragma unroll 8
        for (int k = 0; k < kEDim; ++k) {
          float w = __ldg(&w2_col[k * kEDim]);
          #pragma unroll
          for (int p = 0; p < kBatch; ++p) {
            z3[p] = __fmaf_rn(s_buf[g][p][k], w, z3[p]);
          }
        }
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) {
          if (p_base + p < my_cnt) {
            a_cur[p] = __fmaf_rn(tanhf(z3[p]), dt2_e, a_cur[p]);
          }
        }
        __syncthreads();
      }

      #pragma unroll
      for (int p = 0; p < kBatch; ++p) {
        int idx = p_base + p;
        if (idx < my_cnt) {
          float af = a_cur[p];
          float sp = s_s[g][idx];
          float uxp = s_ux[g][idx];
          float uyp = s_uy[g][idx];
          float uzp = s_uz[g][idx];
          acc_reg[0] = __fmaf_rn(af, sp, acc_reg[0]);
          acc_reg[1] = __fmaf_rn(af, kSqrt3 * sp * uxp, acc_reg[1]);
          acc_reg[2] = __fmaf_rn(af, kSqrt3 * sp * uyp, acc_reg[2]);
          acc_reg[3] = __fmaf_rn(af, kSqrt3 * sp * uzp, acc_reg[3]);
          if constexpr (kUse2nd) {
            acc_reg[4] = __fmaf_rn(af, 3.0f * sp * (uxp * uxp - kOneThird), acc_reg[4]);
            acc_reg[5] = __fmaf_rn(af, 3.0f * sp * (uyp * uyp - kOneThird), acc_reg[5]);
            acc_reg[6] = __fmaf_rn(af, 3.0f * sp * (uzp * uzp - kOneThird), acc_reg[6]);
            acc_reg[7] = __fmaf_rn(af, kThreeSqrt2 * sp * uxp * uzp, acc_reg[7]);
            acc_reg[8] = __fmaf_rn(af, kThreeSqrt2 * sp * uyp * uxp, acc_reg[8]);
            acc_reg[9] = __fmaf_rn(af, kThreeSqrt2 * sp * uzp * uyp, acc_reg[9]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (row_valid) {
    float* out_ptr = acc_out + static_cast<int64_t>(row) * (kXDim * kEDim) + e;
    #pragma unroll
    for (int x = 0; x < kXDim; ++x) {
      out_ptr[x * kEDim] = acc_reg[x];
    }
  }
}


template <bool kUse2nd, int kEDim>
__global__ void __launch_bounds__(128, 2) mp_stage3_bwd_kernel(
    const float* __restrict__ coord,
    const float* __restrict__ box_33,
    const int32_t* __restrict__ spatial_perm,
    const int32_t* __restrict__ atom_rows,
    const int32_t* __restrict__ nbrs_b,
    const float* __restrict__ sv_center_zb,
    const float* __restrict__ sv_target_z,
    const float* __restrict__ poly_zb,
    const float* __restrict__ kernels_zb,
    const float* __restrict__ biases_zb,
    const float* __restrict__ dts_zb,
    const float* __restrict__ grad_acc_out,
    float* __restrict__ grad_sv_center_zb,
    float* __restrict__ grad_sv_target_z,
    unsigned long long* __restrict__ grad_coord_i64,
    unsigned long long* __restrict__ grad_box_i64,
    int32_t n_atoms,
    int32_t b_rows,
    int32_t m_cap,
    int32_t ngrids,
    int32_t num_hidden,
    int32_t t_slice_base,
    float sr_mean,
    float inv_sr_std,
    float srmin,
    float srmax,
    float delta_hi,
    float delta_lo,
    float scale_zb,
    float rcut,
    int32_t is_ortho) {
  constexpr int kXDim = kUse2nd ? 10 : 4;
  constexpr int kGroups = 128 / kEDim;
  constexpr int kStride = kEDim + 1;
  constexpr int kBatch = 8;
  constexpr int kSlotChunk = kEDim;

  __shared__ float s_W[2][kEDim <= 64 ? kEDim : 1][kStride];
  __shared__ float s_bias[4][kEDim];
  __shared__ float s_dt[3][kEDim];
  __shared__ float s_buf[kGroups][kBatch][kStride];
  __shared__ float reductions[kGroups][kEDim / 32][kBatch][kXDim + 1];

  __shared__ int32_t s_j[kGroups][kSlotChunk];
  __shared__ float s_u[kGroups][kSlotChunk];
  __shared__ float s_s[kGroups][kSlotChunk];
  __shared__ float s_dsdr[kGroups][kSlotChunk];
  __shared__ float s_invr[kGroups][kSlotChunk];
  __shared__ float s_ux[kGroups][kSlotChunk];
  __shared__ float s_uy[kGroups][kSlotChunk];
  __shared__ float s_uz[kGroups][kSlotChunk];
  __shared__ float s_imgx[kGroups][kSlotChunk];
  __shared__ float s_imgy[kGroups][kSlotChunk];
  __shared__ float s_imgz[kGroups][kSlotChunk];
  __shared__ int32_t s_cnt[kGroups];
  __shared__ int warp_counts[kGroups][kEDim / 32];

  const int tid = threadIdx.x;
  const int g = tid / kEDim;
  const int e = tid % kEDim;
  const int warp_in_group = e >> 5;
  const int lane = e & 31;
  const int row = blockIdx.x * kGroups + g;
  const bool row_valid = (row < b_rows);

  // Stream wide weights through the read-only cache to stay below 48 KiB.
  const int smem_hidden = kEDim > 64 ? 0 : ((num_hidden < 2) ? num_hidden : 2);
  for (int idx = tid; idx < smem_hidden * kEDim * kEDim; idx += 128) {
    int h = idx / (kEDim * kEDim);
    int rem = idx % (kEDim * kEDim);
    s_W[h][rem / kEDim][rem % kEDim] = __ldg(&kernels_zb[idx]);
  }
  for (int idx = tid; idx < (1 + num_hidden) * kEDim; idx += 128) {
    s_bias[idx / kEDim][idx % kEDim] = __ldg(&biases_zb[idx]);
  }
  for (int idx = tid; idx < num_hidden * kEDim; idx += 128) {
    s_dt[idx / kEDim][idx % kEDim] = __ldg(&dts_zb[idx]);
  }
  __syncthreads();

  CellGeometry cell = load_cell_geometry(box_33, is_ortho);
  int32_t orig_i = 0;
  float xi = 0.0f, yi = 0.0f, zi = 0.0f;
  float svc0 = 0.0f, svc1 = 0.0f, svc2 = 0.0f, svc3 = 0.0f;
  float g_acc[kXDim];
  #pragma unroll
  for (int x = 0; x < kXDim; ++x) g_acc[x] = 0.0f;

  if (row_valid) {
    int32_t atom_i = __ldg(&atom_rows[row]);
    orig_i = __ldg(&spatial_perm[atom_i]);
    xi = __ldg(&coord[3 * orig_i + 0]);
    yi = __ldg(&coord[3 * orig_i + 1]);
    zi = __ldg(&coord[3 * orig_i + 2]);
    const float* svc_ptr = sv_center_zb + static_cast<int64_t>(row) * (4 * kEDim) + e;
    svc0 = __ldg(&svc_ptr[0 * kEDim]);
    svc1 = __ldg(&svc_ptr[1 * kEDim]);
    svc2 = __ldg(&svc_ptr[2 * kEDim]);
    svc3 = __ldg(&svc_ptr[3 * kEDim]);
    const float* gacc_ptr = grad_acc_out + static_cast<int64_t>(row) * (kXDim * kEDim) + e;
    #pragma unroll
    for (int x = 0; x < kXDim; ++x) g_acc[x] = __ldg(&gacc_ptr[x * kEDim]);
  }

  float gsvc0 = 0.0f, gsvc1 = 0.0f, gsvc2 = 0.0f, gsvc3 = 0.0f;
  double center_gx = 0.0, center_gy = 0.0, center_gz = 0.0;
  double local_box_g[9] = {};

  const float rcut2 = rcut * rcut;
  const float b0_e = s_bias[0][e];
  const float b1_e = (num_hidden >= 1) ? s_bias[1][e] : 0.0f;
  const float b2_e = (num_hidden >= 2) ? s_bias[2][e] : 0.0f;
  const float b3_e = (num_hidden >= 3) ? s_bias[3][e] : 0.0f;
  const float dt0_e = (num_hidden >= 1) ? s_dt[0][e] : 1.0f;
  const float dt1_e = (num_hidden >= 2) ? s_dt[1][e] : 1.0f;
  const float dt2_e = (num_hidden >= 3) ? s_dt[2][e] : 1.0f;

  for (int m_base = 0; m_base < m_cap; m_base += kSlotChunk) {
    if (e == 0) s_cnt[g] = 0;
    __syncthreads();

    int m = m_base + e;
    bool active = false;
    int32_t j = -1;
    float u_val = 0.0f, s_val = 0.0f, ds_dr = 0.0f, inv_r = 0.0f;
    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    float img_x = 0.0f, img_y = 0.0f, img_z = 0.0f;
    if (row_valid && m < m_cap) {
      j = __ldg(&nbrs_b[static_cast<int64_t>(row) * m_cap + m]);
      if (j >= 0 && j < n_atoms) {
        int32_t orig_j = __ldg(&spatial_perm[j]);
        float dx = __ldg(&coord[3 * orig_j + 0]) - xi;
        float dy = __ldg(&coord[3 * orig_j + 1]) - yi;
        float dz = __ldg(&coord[3 * orig_j + 2]) - zi;
        apply_minimum_image(cell, is_ortho, dx, dy, dz, img_x, img_y, img_z);
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 1e-28f && r2 < rcut2) {
          inv_r = rsqrtf(r2);
          float r = r2 * inv_r;
          float t = r / rcut;
          if (t < 1.0f) {
            active = true;
            float sw = (1.0f - t) * (1.0f - t) * (1.0f + 2.0f * t);
            float sr_val = sw * inv_r;
            s_val = sr_val * inv_sr_std;
            u_val = (sr_val - sr_mean) * inv_sr_std;
            float dsr_dr = (t - 1.0f) * (4.0f * t * t + t + 1.0f) * (inv_r * inv_r);
            ds_dr = dsr_dr * inv_sr_std;
            ux = dx * inv_r;
            uy = dy * inv_r;
            uz = dz * inv_r;
          }
        }
      }
    }

    uint32_t mask_w = __ballot_sync(0xFFFFFFFFu, active);
    int prefix_w = __popc(mask_w & ((1u << lane) - 1u));
    int total_w = __popc(mask_w);
    if constexpr (kEDim >= 64) {
      if (lane == 0) warp_counts[g][warp_in_group] = total_w;
      __syncthreads();
      int base_w = 0;
      for (int w = 0; w < warp_in_group; ++w) base_w += warp_counts[g][w];
      if (e == kEDim - 32) s_cnt[g] = base_w + total_w;
      if (active) {
        int dst = base_w + prefix_w;
        s_j[g][dst] = j;
        s_u[g][dst] = u_val;
        s_s[g][dst] = s_val;
        s_dsdr[g][dst] = ds_dr;
        s_invr[g][dst] = inv_r;
        s_ux[g][dst] = ux;
        s_uy[g][dst] = uy;
        s_uz[g][dst] = uz;
        s_imgx[g][dst] = img_x;
        s_imgy[g][dst] = img_y;
        s_imgz[g][dst] = img_z;
      }
    } else {
      if (lane == 0) s_cnt[g] = total_w;
      if (active) {
        s_j[g][prefix_w] = j;
        s_u[g][prefix_w] = u_val;
        s_s[g][prefix_w] = s_val;
        s_dsdr[g][prefix_w] = ds_dr;
        s_invr[g][prefix_w] = inv_r;
        s_ux[g][prefix_w] = ux;
        s_uy[g][prefix_w] = uy;
        s_uz[g][prefix_w] = uz;
        s_imgx[g][prefix_w] = img_x;
        s_imgy[g][prefix_w] = img_y;
        s_imgz[g][prefix_w] = img_z;
      }
    }
    __syncthreads();

    int max_cnt = 0;
    #pragma unroll
    for (int gg = 0; gg < kGroups; ++gg) {
      if (s_cnt[gg] > max_cnt) max_cnt = s_cnt[gg];
    }
    const int my_cnt = s_cnt[g];

    for (int p_base = 0; p_base < max_cnt; p_base += kBatch) {
      float a0[kBatch] = {}, y1[kBatch] = {}, y2[kBatch] = {}, y3[kBatch] = {}, a_fin[kBatch] = {};
      int32_t bin_p[kBatch] = {};
      float x0_p[kBatch] = {};

      #pragma unroll
      for (int p = 0; p < kBatch; ++p) {
        int idx = p_base + p;
        if (idx < my_cnt) {
          int32_t nbr_j = s_j[g][idx];
          float sp = s_s[g][idx];
          float r3x = kSqrt3 * sp * s_ux[g][idx];
          float r3y = kSqrt3 * sp * s_uy[g][idx];
          float r3z = kSqrt3 * sp * s_uz[g][idx];

          const float excess = fmaxf(s_u[g][idx] - srmax, 0.0f);
          float x_rel = fminf(s_u[g][idx], srmax) - srmin;
          int32_t bin = static_cast<int32_t>(x_rel / delta_hi);
          if (bin < 0) bin = 0;
          if (bin >= ngrids) bin = ngrids - 1;
          float x0 = __fmaf_rn(-static_cast<float>(bin), delta_hi, x_rel)
                     - static_cast<float>(bin) * delta_lo;
          bin_p[p] = bin;
          x0_p[p] = x0;

          const float* poly_bin = poly_zb + static_cast<int64_t>(bin) * (6 * kEDim) + e;
          float direct_e = __fmaf_rn(__ldg(&poly_bin[0 * kEDim]), x0, __ldg(&poly_bin[1 * kEDim]));
          direct_e = __fmaf_rn(direct_e, x0, __ldg(&poly_bin[2 * kEDim]));
          direct_e = __fmaf_rn(direct_e, x0, __ldg(&poly_bin[3 * kEDim]));
          direct_e = __fmaf_rn(direct_e, x0, __ldg(&poly_bin[4 * kEDim]));
          direct_e = __fmaf_rn(direct_e, x0, __ldg(&poly_bin[5 * kEDim]));
          direct_e = extend_quintic(direct_e, x0, excess, poly_bin, kEDim);

          const float* svt_ptr = sv_target_z + static_cast<int64_t>(nbr_j) * (4 * kEDim) + e;
          float sv0 = svc0 + __ldg(&svt_ptr[0 * kEDim]);
          float sv1 = svc1 + __ldg(&svt_ptr[1 * kEDim]);
          float sv2 = svc2 + __ldg(&svt_ptr[2 * kEDim]);
          float sv3 = svc3 + __ldg(&svt_ptr[3 * kEDim]);
          float field_e = (sv0 + r3x * sv1 + r3y * sv2 + r3z * sv3 + direct_e) * scale_zb + b0_e;
          a0[p] = tanhf(field_e);
          a_fin[p] = a0[p];
        }
      }

      if (num_hidden >= 1) {
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) s_buf[g][p][e] = a0[p];
        __syncthreads();

        float z1[kBatch];
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) z1[p] = b1_e;
        #pragma unroll 8
        for (int k = 0; k < kEDim; ++k) {
          float w = kEDim <= 64 ? s_W[0][k][e] : __ldg(&kernels_zb[(0 * kEDim + k) * kEDim + e]);
          #pragma unroll
          for (int p = 0; p < kBatch; ++p) {
            z1[p] = __fmaf_rn(s_buf[g][p][k], w, z1[p]);
          }
        }
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) {
          if (p_base + p < my_cnt) {
            y1[p] = tanhf(z1[p]);
            a_fin[p] = __fmaf_rn(y1[p], dt0_e, a0[p]);
          }
        }
        __syncthreads();
      }

      if (num_hidden >= 2) {
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) s_buf[g][p][e] = a_fin[p];
        __syncthreads();

        float z2[kBatch];
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) z2[p] = b2_e;
        #pragma unroll 8
        for (int k = 0; k < kEDim; ++k) {
          float w = kEDim <= 64 ? s_W[1][k][e] : __ldg(&kernels_zb[(1 * kEDim + k) * kEDim + e]);
          #pragma unroll
          for (int p = 0; p < kBatch; ++p) {
            z2[p] = __fmaf_rn(s_buf[g][p][k], w, z2[p]);
          }
        }
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) {
          if (p_base + p < my_cnt) {
            y2[p] = tanhf(z2[p]);
            a_fin[p] = __fmaf_rn(y2[p], dt1_e, a_fin[p]);
          }
        }
        __syncthreads();
      }

      if (num_hidden >= 3) {
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) s_buf[g][p][e] = a_fin[p];
        __syncthreads();

        float z3[kBatch];
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) z3[p] = b3_e;
        const float* w2_col = kernels_zb + 2 * kEDim * kEDim + e;
        #pragma unroll 8
        for (int k = 0; k < kEDim; ++k) {
          float w = __ldg(&w2_col[k * kEDim]);
          #pragma unroll
          for (int p = 0; p < kBatch; ++p) {
            z3[p] = __fmaf_rn(s_buf[g][p][k], w, z3[p]);
          }
        }
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) {
          if (p_base + p < my_cnt) {
            y3[p] = tanhf(z3[p]);
            a_fin[p] = __fmaf_rn(y3[p], dt2_e, a_fin[p]);
          }
        }
        __syncthreads();
      }

      float ga[kBatch] = {};
      #pragma unroll
      for (int p = 0; p < kBatch; ++p) {
        int idx = p_base + p;
        if (idx < my_cnt) {
          float sp = s_s[g][idx];
          float uxp = s_ux[g][idx];
          float uyp = s_uy[g][idx];
          float uzp = s_uz[g][idx];
          float sum_g = __fmaf_rn(g_acc[0], sp, 0.0f);
          sum_g = __fmaf_rn(g_acc[1], kSqrt3 * sp * uxp, sum_g);
          sum_g = __fmaf_rn(g_acc[2], kSqrt3 * sp * uyp, sum_g);
          sum_g = __fmaf_rn(g_acc[3], kSqrt3 * sp * uzp, sum_g);
          if constexpr (kUse2nd) {
            sum_g = __fmaf_rn(g_acc[4], 3.0f * sp * (uxp * uxp - kOneThird), sum_g);
            sum_g = __fmaf_rn(g_acc[5], 3.0f * sp * (uyp * uyp - kOneThird), sum_g);
            sum_g = __fmaf_rn(g_acc[6], 3.0f * sp * (uzp * uzp - kOneThird), sum_g);
            sum_g = __fmaf_rn(g_acc[7], kThreeSqrt2 * sp * uxp * uzp, sum_g);
            sum_g = __fmaf_rn(g_acc[8], kThreeSqrt2 * sp * uyp * uxp, sum_g);
            sum_g = __fmaf_rn(g_acc[9], kThreeSqrt2 * sp * uzp * uyp, sum_g);
          }
          ga[p] = sum_g;
        }
      }

      if (num_hidden >= 3) {
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) {
          s_buf[g][p][e] = (p_base + p < my_cnt)
                               ? (ga[p] * dt2_e * (1.0f - y3[p] * y3[p]))
                               : 0.0f;
        }
        __syncthreads();

        if (t_slice_base >= 0) {
          const float* w2_t_col = kernels_zb + (t_slice_base + 2) * kEDim * kEDim + e;
          #pragma unroll 8
          for (int k = 0; k < kEDim; ++k) {
            float wt = __ldg(&w2_t_col[k * kEDim]);
            #pragma unroll
            for (int p = 0; p < kBatch; ++p) {
              ga[p] = __fmaf_rn(s_buf[g][p][k], wt, ga[p]);
            }
          }
        } else {
          const float* w2_row = kernels_zb + 2 * kEDim * kEDim + e * kEDim;
          #pragma unroll 8
          for (int k = 0; k < kEDim; ++k) {
            float wt = __ldg(&w2_row[k]);
            #pragma unroll
            for (int p = 0; p < kBatch; ++p) {
              ga[p] = __fmaf_rn(s_buf[g][p][k], wt, ga[p]);
            }
          }
        }
        __syncthreads();
      }

      if (num_hidden >= 2) {
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) {
          s_buf[g][p][e] = (p_base + p < my_cnt)
                               ? (ga[p] * dt1_e * (1.0f - y2[p] * y2[p]))
                               : 0.0f;
        }
        __syncthreads();

        const float* w1_t_col = (t_slice_base >= 0)
            ? (kernels_zb + (t_slice_base + 1) * kEDim * kEDim + e)
            : nullptr;
        #pragma unroll 8
        for (int k = 0; k < kEDim; ++k) {
          float wt = kEDim <= 64
              ? s_W[1][e][k]
              : (w1_t_col != nullptr
                     ? __ldg(&w1_t_col[k * kEDim])
                     : __ldg(&kernels_zb[(1 * kEDim + e) * kEDim + k]));
          #pragma unroll
          for (int p = 0; p < kBatch; ++p) {
            ga[p] = __fmaf_rn(s_buf[g][p][k], wt, ga[p]);
          }
        }
        __syncthreads();
      }

      if (num_hidden >= 1) {
        #pragma unroll
        for (int p = 0; p < kBatch; ++p) {
          s_buf[g][p][e] = (p_base + p < my_cnt)
                               ? (ga[p] * dt0_e * (1.0f - y1[p] * y1[p]))
                               : 0.0f;
        }
        __syncthreads();

        const float* w0_t_col = (t_slice_base >= 0)
            ? (kernels_zb + (t_slice_base + 0) * kEDim * kEDim + e)
            : nullptr;
        #pragma unroll 8
        for (int k = 0; k < kEDim; ++k) {
          float wt = kEDim <= 64
              ? s_W[0][e][k]
              : (w0_t_col != nullptr
                     ? __ldg(&w0_t_col[k * kEDim])
                     : __ldg(&kernels_zb[(0 * kEDim + e) * kEDim + k]));
          #pragma unroll
          for (int p = 0; p < kBatch; ++p) {
            ga[p] = __fmaf_rn(s_buf[g][p][k], wt, ga[p]);
          }
        }
        __syncthreads();
      }

      #pragma unroll
      for (int p = 0; p < kBatch; ++p) {
        int idx = p_base + p;
        float t_dx0 = 0.0f;
        float t_denv[kXDim];
        #pragma unroll
        for (int x = 0; x < kXDim; ++x) t_denv[x] = 0.0f;

        if (idx < my_cnt) {
          int32_t nbr_j = s_j[g][idx];
          float sp = s_s[g][idx];
          float df = ga[p] * (1.0f - a0[p] * a0[p]) * scale_zb;
          float r3x = kSqrt3 * sp * s_ux[g][idx];
          float r3y = kSqrt3 * sp * s_uy[g][idx];
          float r3z = kSqrt3 * sp * s_uz[g][idx];
          float df_r3x = df * r3x;
          float df_r3y = df * r3y;
          float df_r3z = df * r3z;

          gsvc0 += df;
          gsvc1 += df_r3x;
          gsvc2 += df_r3y;
          gsvc3 += df_r3z;

          float* gsvt_ptr = grad_sv_target_z + static_cast<int64_t>(nbr_j) * (4 * kEDim) + e;
          atomicAdd(&gsvt_ptr[0 * kEDim], df);
          atomicAdd(&gsvt_ptr[1 * kEDim], df_r3x);
          atomicAdd(&gsvt_ptr[2 * kEDim], df_r3y);
          atomicAdd(&gsvt_ptr[3 * kEDim], df_r3z);

          const float* poly_bin = poly_zb + static_cast<int64_t>(bin_p[p]) * (6 * kEDim) + e;
          float x0 = x0_p[p];
          float dp = __fmaf_rn(5.0f * __ldg(&poly_bin[0 * kEDim]), x0, 4.0f * __ldg(&poly_bin[1 * kEDim]));
          dp = __fmaf_rn(dp, x0, 3.0f * __ldg(&poly_bin[2 * kEDim]));
          dp = __fmaf_rn(dp, x0, 2.0f * __ldg(&poly_bin[3 * kEDim]));
          dp = __fmaf_rn(dp, x0, __ldg(&poly_bin[4 * kEDim]));
          t_dx0 = df * dp;

          const float* svt_ptr = sv_target_z + static_cast<int64_t>(nbr_j) * (4 * kEDim) + e;
          #pragma unroll
          for (int x = 0; x < kXDim; ++x) {
            t_denv[x] = g_acc[x] * a_fin[p];
          }
          t_denv[1] = __fmaf_rn(df, svc1 + __ldg(&svt_ptr[1 * kEDim]), t_denv[1]);
          t_denv[2] = __fmaf_rn(df, svc2 + __ldg(&svt_ptr[2 * kEDim]), t_denv[2]);
          t_denv[3] = __fmaf_rn(df, svc3 + __ldg(&svt_ptr[3 * kEDim]), t_denv[3]);
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          t_dx0 += __shfl_down_sync(0xFFFFFFFFu, t_dx0, offset);
          #pragma unroll
          for (int x = 0; x < kXDim; ++x) {
            t_denv[x] += __shfl_down_sync(0xFFFFFFFFu, t_denv[x], offset);
          }
        }
        if (lane == 0) {
          reductions[g][warp_in_group][p][0] = t_dx0;
          #pragma unroll
          for (int x = 0; x < kXDim; ++x) reductions[g][warp_in_group][p][1 + x] = t_denv[x];
        }
      }

      __syncthreads();

      // Parallelize coordinate and virial backward reductions across 8 lanes (e = 0..7).
      if (e < kBatch) {
        int idx = p_base + e;
        if (idx < my_cnt) {
          float d_x0 = reductions[g][0][e][0];
          float d_env[kXDim];
          #pragma unroll
          for (int x = 0; x < kXDim; ++x) d_env[x] = reductions[g][0][e][1 + x];
          for (int w = 1; w < kEDim / 32; ++w) {
            d_x0 += reductions[g][w][e][0];
            #pragma unroll
            for (int x = 0; x < kXDim; ++x) d_env[x] += reductions[g][w][e][1 + x];
          }

          float sp = s_s[g][idx];
          float uxp = s_ux[g][idx];
          float uyp = s_uy[g][idx];
          float uzp = s_uz[g][idx];
          float inv_r = s_invr[g][idx];
          float ds_dr = s_dsdr[g][idx];

          float d_s = d_x0 + d_env[0]
                      + d_env[1] * (kSqrt3 * uxp)
                      + d_env[2] * (kSqrt3 * uyp)
                      + d_env[3] * (kSqrt3 * uzp);
          if constexpr (kUse2nd) {
            d_s += d_env[4] * (3.0f * (uxp * uxp - kOneThird))
                 + d_env[5] * (3.0f * (uyp * uyp - kOneThird))
                 + d_env[6] * (3.0f * (uzp * uzp - kOneThird))
                 + d_env[7] * (kThreeSqrt2 * uxp * uzp)
                 + d_env[8] * (kThreeSqrt2 * uyp * uxp)
                 + d_env[9] * (kThreeSqrt2 * uzp * uyp);
          }

          float qx = kSqrt3 * sp * d_env[1];
          float qy = kSqrt3 * sp * d_env[2];
          float qz = kSqrt3 * sp * d_env[3];
          if constexpr (kUse2nd) {
            qx += 6.0f * sp * uxp * d_env[4] + kThreeSqrt2 * sp * (uzp * d_env[7] + uyp * d_env[8]);
            qy += 6.0f * sp * uyp * d_env[5] + kThreeSqrt2 * sp * (uxp * d_env[8] + uzp * d_env[9]);
            qz += 6.0f * sp * uzp * d_env[6] + kThreeSqrt2 * sp * (uxp * d_env[7] + uyp * d_env[9]);
          }

          float q_dot_u = qx * uxp + qy * uyp + qz * uzp;
          float radial_factor = d_s * ds_dr;
          double gx = static_cast<double>(radial_factor * uxp + (qx - q_dot_u * uxp) * inv_r);
          double gy = static_cast<double>(radial_factor * uyp + (qy - q_dot_u * uyp) * inv_r);
          double gz = static_cast<double>(radial_factor * uzp + (qz - q_dot_u * uzp) * inv_r);

          center_gx -= gx;
          center_gy -= gy;
          center_gz -= gz;

          int32_t orig_j = __ldg(&spatial_perm[s_j[g][idx]]);
          long long j_gx = llround(gx * kForceFixedScale);
          long long j_gy = llround(gy * kForceFixedScale);
          long long j_gz = llround(gz * kForceFixedScale);
          atomicAdd(&grad_coord_i64[3 * orig_j + 0], static_cast<unsigned long long>(j_gx));
          atomicAdd(&grad_coord_i64[3 * orig_j + 1], static_cast<unsigned long long>(j_gy));
          atomicAdd(&grad_coord_i64[3 * orig_j + 2], static_cast<unsigned long long>(j_gz));

          double ix = static_cast<double>(s_imgx[g][idx]);
          double iy = static_cast<double>(s_imgy[g][idx]);
          double iz = static_cast<double>(s_imgz[g][idx]);
          local_box_g[0] -= ix * gx;
          local_box_g[1] -= ix * gy;
          local_box_g[2] -= ix * gz;
          local_box_g[3] -= iy * gx;
          local_box_g[4] -= iy * gy;
          local_box_g[5] -= iy * gz;
          local_box_g[6] -= iz * gx;
          local_box_g[7] -= iz * gy;
          local_box_g[8] -= iz * gz;
        }
      }
      __syncthreads();
    }
    __syncthreads();
  }

  if (row_valid) {
    float* gsvc_ptr = grad_sv_center_zb + static_cast<int64_t>(row) * (4 * kEDim) + e;
    gsvc_ptr[0 * kEDim] = gsvc0;
    gsvc_ptr[1 * kEDim] = gsvc1;
    gsvc_ptr[2 * kEDim] = gsvc2;
    gsvc_ptr[3 * kEDim] = gsvc3;

    if (warp_in_group == 0) {
      #pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        center_gx += __shfl_down_sync(0xFFFFFFFFu, center_gx, offset);
        center_gy += __shfl_down_sync(0xFFFFFFFFu, center_gy, offset);
        center_gz += __shfl_down_sync(0xFFFFFFFFu, center_gz, offset);
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
          local_box_g[k] += __shfl_down_sync(0xFFFFFFFFu, local_box_g[k], offset);
        }
      }
      if (lane == 0) {
        long long i_gx = llround(center_gx * kForceFixedScale);
        long long i_gy = llround(center_gy * kForceFixedScale);
        long long i_gz = llround(center_gz * kForceFixedScale);
        atomicAdd(&grad_coord_i64[3 * orig_i + 0], static_cast<unsigned long long>(i_gx));
        atomicAdd(&grad_coord_i64[3 * orig_i + 1], static_cast<unsigned long long>(i_gy));
        atomicAdd(&grad_coord_i64[3 * orig_i + 2], static_cast<unsigned long long>(i_gz));

        #pragma unroll
        for (int k = 0; k < 9; ++k) {
          if (local_box_g[k] != 0.0) {
            long long bg = llround(local_box_g[k] * kForceFixedScale);
            atomicAdd(&grad_box_i64[k], static_cast<unsigned long long>(bg));
          }
        }
      }
    }
  }
}

ffi::Error MpStage3FwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> coord,
    ffi::Buffer<ffi::F32> box_33,
    ffi::Buffer<ffi::S32> spatial_perm,
    ffi::Buffer<ffi::S32> atom_rows,
    ffi::Buffer<ffi::S32> nbrs_b,
    ffi::Buffer<ffi::F32> sv_center_zb,
    ffi::Buffer<ffi::F32> sv_target_z,
    ffi::Buffer<ffi::F32> poly_zb,
    ffi::Buffer<ffi::F32> kernels_zb,
    ffi::Buffer<ffi::F32> biases_zb,
    ffi::Buffer<ffi::F32> dts_zb,
    float sr_mean,
    float inv_sr_std,
    float srmin,
    float srmax,
    float delta_hi,
    float delta_lo,
    float scale_zb,
    float rcut,
    int32_t ngrids,
    int32_t num_hidden,
    int32_t x_dim,
    int32_t e_dim,
    int32_t is_ortho,
    ffi::ResultBuffer<ffi::F32> acc_out) {
  int32_t n_atoms = static_cast<int32_t>(coord.dimensions()[0]);
  int32_t b_rows = static_cast<int32_t>(nbrs_b.dimensions()[0]);
  int32_t m_cap = static_cast<int32_t>(nbrs_b.dimensions()[1]);
  if (b_rows == 0) return ffi::Error::Success();
  if (m_cap == 0) {
    int64_t total_out = static_cast<int64_t>(b_rows) * x_dim * e_dim;
    zero_f32_kernel<<<static_cast<int>((total_out + 255) / 256), 256, 0, stream>>>(
        acc_out->typed_data(), total_out);
    return ffi::Error::Success();
  }
  if (num_hidden < 0 || num_hidden > 3) {
    return ffi::Error::InvalidArgument("mp_stage3_fwd supports num_hidden in {0, 1, 2, 3}.");
  }

  if (e_dim == 128) {
    int blocks = b_rows;
    if (x_dim == 10) {
      mp_stage3_fwd_kernel<true, 128><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          acc_out->typed_data(), n_atoms, b_rows, m_cap, ngrids, num_hidden,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else if (x_dim == 4) {
      mp_stage3_fwd_kernel<false, 128><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          acc_out->typed_data(), n_atoms, b_rows, m_cap, ngrids, num_hidden,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else {
      return ffi::Error::InvalidArgument("x_dim must be 4 or 10.");
    }
  } else if (e_dim == 64) {
    int blocks = (b_rows + 1) / 2;
    if (x_dim == 10) {
      mp_stage3_fwd_kernel<true, 64><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          acc_out->typed_data(), n_atoms, b_rows, m_cap, ngrids, num_hidden,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else if (x_dim == 4) {
      mp_stage3_fwd_kernel<false, 64><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          acc_out->typed_data(), n_atoms, b_rows, m_cap, ngrids, num_hidden,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else {
      return ffi::Error::InvalidArgument("x_dim must be 4 or 10.");
    }
  } else if (e_dim == 32) {
    int blocks = (b_rows + 3) / 4;
    if (x_dim == 10) {
      mp_stage3_fwd_kernel<true, 32><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          acc_out->typed_data(), n_atoms, b_rows, m_cap, ngrids, num_hidden,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else if (x_dim == 4) {
      mp_stage3_fwd_kernel<false, 32><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          acc_out->typed_data(), n_atoms, b_rows, m_cap, ngrids, num_hidden,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else {
      return ffi::Error::InvalidArgument("x_dim must be 4 or 10.");
    }
  } else {
    return ffi::Error::InvalidArgument("mp_stage3_fwd supports e_dim in {32, 64, 128}.");
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

ffi::Error MpStage3BwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> coord,
    ffi::Buffer<ffi::F32> box_33,
    ffi::Buffer<ffi::S32> spatial_perm,
    ffi::Buffer<ffi::S32> atom_rows,
    ffi::Buffer<ffi::S32> nbrs_b,
    ffi::Buffer<ffi::F32> sv_center_zb,
    ffi::Buffer<ffi::F32> sv_target_z,
    ffi::Buffer<ffi::F32> poly_zb,
    ffi::Buffer<ffi::F32> kernels_zb,
    ffi::Buffer<ffi::F32> biases_zb,
    ffi::Buffer<ffi::F32> dts_zb,
    ffi::Buffer<ffi::F32> grad_acc_out,
    float sr_mean,
    float inv_sr_std,
    float srmin,
    float srmax,
    float delta_hi,
    float delta_lo,
    float scale_zb,
    float rcut,
    int32_t ngrids,
    int32_t num_hidden,
    int32_t x_dim,
    int32_t e_dim,
    int32_t is_ortho,
    ffi::ResultBuffer<ffi::F32> grad_coord,
    ffi::ResultBuffer<ffi::F32> grad_box,
    ffi::ResultBuffer<ffi::F32> grad_sv_center_zb,
    ffi::ResultBuffer<ffi::F32> grad_sv_target_z,
    ffi::ResultBuffer<ffi::S32> grad_coord_i64,
    ffi::ResultBuffer<ffi::S32> grad_box_i64) {
  int32_t n_atoms = static_cast<int32_t>(coord.dimensions()[0]);
  int32_t b_rows = static_cast<int32_t>(nbrs_b.dimensions()[0]);
  int32_t m_cap = static_cast<int32_t>(nbrs_b.dimensions()[1]);
  if (num_hidden < 0 || num_hidden > 3) {
    return ffi::Error::InvalidArgument("mp_stage3_bwd supports num_hidden in {0, 1, 2, 3}.");
  }

  int64_t n_coord_elems = static_cast<int64_t>(n_atoms) * 3;
  int64_t n_gsvc = static_cast<int64_t>(b_rows) * 4 * e_dim;
  int64_t n_gsvt = static_cast<int64_t>(n_atoms) * 4 * e_dim;
  int threads = 256;
  int zero_coord_blocks = static_cast<int>((n_coord_elems + threads - 1) / threads);
  if (zero_coord_blocks < 1) zero_coord_blocks = 1;

  if (b_rows == 0 || m_cap == 0) {
    zero_f32_kernel<<<zero_coord_blocks, threads, 0, stream>>>(grad_coord->typed_data(), n_coord_elems);
    zero_f32_kernel<<<1, 32, 0, stream>>>(grad_box->typed_data(), 9);
    if (n_gsvc > 0) {
      zero_f32_kernel<<<static_cast<int>((n_gsvc + threads - 1) / threads), threads, 0, stream>>>(
          grad_sv_center_zb->typed_data(), n_gsvc);
    }
    if (n_gsvt > 0) {
      zero_f32_kernel<<<static_cast<int>((n_gsvt + threads - 1) / threads), threads, 0, stream>>>(
          grad_sv_target_z->typed_data(), n_gsvt);
    }
    return ffi::Error::Success();
  }

  if (n_gsvt > 0) {
    zero_f32_kernel<<<static_cast<int>((n_gsvt + threads - 1) / threads), threads, 0, stream>>>(
        grad_sv_target_z->typed_data(), n_gsvt);
  }
  zero_i64_kernel<<<zero_coord_blocks, threads, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_coord_i64->typed_data()), n_coord_elems);
  zero_i64_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_box_i64->typed_data()), 9);

  auto* gc_u64 = reinterpret_cast<unsigned long long*>(grad_coord_i64->typed_data());
  auto* gb_u64 = reinterpret_cast<unsigned long long*>(grad_box_i64->typed_data());

  int32_t h_alloc = (num_hidden > 0) ? num_hidden : 1;
  int32_t k_slices = static_cast<int32_t>(kernels_zb.dimensions()[0]);
  int32_t t_slice_base = (k_slices >= 2 * h_alloc) ? h_alloc : -1;

  if (e_dim == 128) {
    int blocks = b_rows;
    if (x_dim == 10) {
      mp_stage3_bwd_kernel<true, 128><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          grad_acc_out.typed_data(),
          grad_sv_center_zb->typed_data(), grad_sv_target_z->typed_data(),
          gc_u64, gb_u64, n_atoms, b_rows, m_cap, ngrids, num_hidden, t_slice_base,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else if (x_dim == 4) {
      mp_stage3_bwd_kernel<false, 128><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          grad_acc_out.typed_data(),
          grad_sv_center_zb->typed_data(), grad_sv_target_z->typed_data(),
          gc_u64, gb_u64, n_atoms, b_rows, m_cap, ngrids, num_hidden, t_slice_base,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else {
      return ffi::Error::InvalidArgument("x_dim must be 4 or 10.");
    }
  } else if (e_dim == 64) {
    int blocks = (b_rows + 1) / 2;
    if (x_dim == 10) {
      mp_stage3_bwd_kernel<true, 64><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          grad_acc_out.typed_data(),
          grad_sv_center_zb->typed_data(), grad_sv_target_z->typed_data(),
          gc_u64, gb_u64, n_atoms, b_rows, m_cap, ngrids, num_hidden, t_slice_base,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else if (x_dim == 4) {
      mp_stage3_bwd_kernel<false, 64><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          grad_acc_out.typed_data(),
          grad_sv_center_zb->typed_data(), grad_sv_target_z->typed_data(),
          gc_u64, gb_u64, n_atoms, b_rows, m_cap, ngrids, num_hidden, t_slice_base,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else {
      return ffi::Error::InvalidArgument("x_dim must be 4 or 10.");
    }
  } else if (e_dim == 32) {
    int blocks = (b_rows + 3) / 4;
    if (x_dim == 10) {
      mp_stage3_bwd_kernel<true, 32><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          grad_acc_out.typed_data(),
          grad_sv_center_zb->typed_data(), grad_sv_target_z->typed_data(),
          gc_u64, gb_u64, n_atoms, b_rows, m_cap, ngrids, num_hidden, t_slice_base,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else if (x_dim == 4) {
      mp_stage3_bwd_kernel<false, 32><<<blocks, 128, 0, stream>>>(
          coord.typed_data(), box_33.typed_data(), spatial_perm.typed_data(),
          atom_rows.typed_data(), nbrs_b.typed_data(),
          sv_center_zb.typed_data(), sv_target_z.typed_data(), poly_zb.typed_data(),
          kernels_zb.typed_data(), biases_zb.typed_data(), dts_zb.typed_data(),
          grad_acc_out.typed_data(),
          grad_sv_center_zb->typed_data(), grad_sv_target_z->typed_data(),
          gc_u64, gb_u64, n_atoms, b_rows, m_cap, ngrids, num_hidden, t_slice_base,
          sr_mean, inv_sr_std, srmin, srmax, delta_hi, delta_lo, scale_zb, rcut, is_ortho);
    } else {
      return ffi::Error::InvalidArgument("x_dim must be 4 or 10.");
    }
  } else {
    return ffi::Error::InvalidArgument("mp_stage3_bwd supports e_dim in {32, 64, 128}.");
  }

  convert_i64_to_f32_kernel<<<zero_coord_blocks, threads, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_coord_i64->typed_data()),
      grad_coord->typed_data(),
      n_coord_elems,
      kInvForceFixedScale);
  convert_i64_to_f32_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<int64_t*>(grad_box_i64->typed_data()),
      grad_box->typed_data(),
      9,
      kInvForceFixedScale);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    cupo_compressed_embed_fwd_f32, CompressedEmbedFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<float>("rcut")
        .Attr<float>("inv_nnbrs")
        .Attr<int32_t>("n_nbr_types")
        .Attr<int32_t>("ngrids")
        .Attr<int32_t>("x_dim")
        .Attr<int32_t>("w_dim")
        .Attr<int32_t>("strict_bounds")
        .Attr<int32_t>("is_ortho")
        .Ret<ffi::Buffer<ffi::F32>>(),
    {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    cupo_compressed_embed_bwd_f32, CompressedEmbedBwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<float>("rcut")
        .Attr<float>("inv_nnbrs")
        .Attr<int32_t>("n_nbr_types")
        .Attr<int32_t>("ngrids")
        .Attr<int32_t>("x_dim")
        .Attr<int32_t>("w_dim")
        .Attr<int32_t>("strict_bounds")
        .Attr<int32_t>("is_ortho")
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::S32>>(),
    {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    cupo_mp_frontend_fwd_f32, MpFrontendFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<float>("sr_mean")
        .Attr<float>("inv_sr_std")
        .Attr<float>("srmin")
        .Attr<float>("srmax")
        .Attr<float>("delta_hi")
        .Attr<float>("delta_lo")
        .Attr<float>("scale_zb")
        .Attr<float>("rcut")
        .Attr<int32_t>("ngrids")
        .Attr<int32_t>("x_dim")
        .Attr<int32_t>("e_dim")
        .Attr<int32_t>("is_ortho")
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>(),
    {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    cupo_mp_frontend_bwd_f32, MpFrontendBwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<float>("sr_mean")
        .Attr<float>("inv_sr_std")
        .Attr<float>("srmin")
        .Attr<float>("srmax")
        .Attr<float>("delta_hi")
        .Attr<float>("delta_lo")
        .Attr<float>("scale_zb")
        .Attr<float>("rcut")
        .Attr<int32_t>("ngrids")
        .Attr<int32_t>("x_dim")
        .Attr<int32_t>("e_dim")
        .Attr<int32_t>("is_ortho")
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::S32>>(),
    {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    cupo_p3m_tsc_spread_fwd_f32, P3mTscSpreadFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("mx")
        .Attr<int32_t>("my")
        .Attr<int32_t>("mz")
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>(),
    {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    cupo_p3m_tsc_spread_bwd_f32, P3mTscSpreadBwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("mx")
        .Attr<int32_t>("my")
        .Attr<int32_t>("mz")
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>(),
    {ffi::Traits::kCmdBufferCompatible});


XLA_FFI_DEFINE_HANDLER_SYMBOL(
    cupo_mp_stage3_fwd_f32, MpStage3FwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<float>("sr_mean")
        .Attr<float>("inv_sr_std")
        .Attr<float>("srmin")
        .Attr<float>("srmax")
        .Attr<float>("delta_hi")
        .Attr<float>("delta_lo")
        .Attr<float>("scale_zb")
        .Attr<float>("rcut")
        .Attr<int32_t>("ngrids")
        .Attr<int32_t>("num_hidden")
        .Attr<int32_t>("x_dim")
        .Attr<int32_t>("e_dim")
        .Attr<int32_t>("is_ortho")
        .Ret<ffi::Buffer<ffi::F32>>(),
    {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    cupo_mp_stage3_bwd_f32, MpStage3BwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<float>("sr_mean")
        .Attr<float>("inv_sr_std")
        .Attr<float>("srmin")
        .Attr<float>("srmax")
        .Attr<float>("delta_hi")
        .Attr<float>("delta_lo")
        .Attr<float>("scale_zb")
        .Attr<float>("rcut")
        .Attr<int32_t>("ngrids")
        .Attr<int32_t>("num_hidden")
        .Attr<int32_t>("x_dim")
        .Attr<int32_t>("e_dim")
        .Attr<int32_t>("is_ortho")
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::S32>>(),
    {ffi::Traits::kCmdBufferCompatible});

// Probe an actual kernel from this translation unit. The CUDA driver
// resolves a compatible image or JIT-compiles PTX for the selected device.
extern "C" int cupo_probe_device(int ordinal) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 0;
  if (ordinal < 0 || ordinal >= count) {
    if (count == 1) {
      ordinal = 0;
    } else {
      return 0;
    }
  }
  int previous = 0;
  if (cudaGetDevice(&previous) != cudaSuccess) return 0;
  if (ordinal != previous && cudaSetDevice(ordinal) != cudaSuccess) return 0;
  cudaFuncAttributes attributes{};
  const cudaError_t status = cudaFuncGetAttributes(&attributes, zero_f32_kernel);
  if (status != cudaSuccess) cudaGetLastError();
  if (ordinal != previous && cudaSetDevice(previous) != cudaSuccess) return -1;
  return status == cudaSuccess ? 1 : 0;
}
