from setuptools import setup, find_packages

setup(
    name='deepmd_jax',
    version='0.2.1',
    packages=find_packages(),
    install_requires=[
        'jax[cuda12]>=0.12.0.1',
        'flax',
        'optax',
        'jax-md',
        'ase',
        'joblib>=1.3',
        'matplotlib',
        'gpustat',
        'ipykernel',
    ],
    author='Ruiqi Gao',
    author_email='ruiqigao@princeton.edu',
    description='DP-JAX',
    url='https://github.com/SparkyTruck/deepmd-jax',
    python_requires='>=3.12',
)
