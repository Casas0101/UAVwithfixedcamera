from setuptools import setup, find_packages

setup(
    name="uav_fixed_camera_rl",
    version="1.0.0",
    description="Fixed-camera quadrotor visual keeping with imaging quality constraints RL",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pyyaml>=6.0",
        "matplotlib>=3.7.0",
        "torch>=2.0.0",
        "gymnasium>=0.29.0",
        "tensorboard>=2.13.0",
        "tqdm>=4.65.0",
    ],
)
