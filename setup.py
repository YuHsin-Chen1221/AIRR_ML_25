from setuptools import setup, find_packages

setup(
    name="airr_ml",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch",
        "pandas",
        "numpy",
        "transformers",
        "tqdm",
    ],
    entry_points={
        'console_scripts': [
            'airr-ml=main:main',
        ],
    },
)
