from setuptools import setup, find_packages

setup(
    name="face-feminization",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        'opencv-python>=4.8.0',
        'mediapipe>=0.10.0',
        'numpy>=1.21.0',
    ],
    entry_points={
        'console_scripts': [
            'face-feminize=main:main',
        ],
    },
)