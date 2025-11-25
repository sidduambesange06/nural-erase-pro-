"""
NeuralErase Pro - Advanced Real-Time Object Removal with Multi-Modal Inpainting
Setup configuration for pip installation
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="neuralerase-pro",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Advanced Real-Time Object Removal with Multi-Modal Inpainting",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/neuralerase-pro",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "albumentations>=1.3.0",
        "PyQt5>=5.15.0",
        "matplotlib>=3.7.0",
        "tensorboard>=2.13.0",
        "SpeechRecognition>=3.10.0",
        "pyttsx3>=2.90",
        "python-Levenshtein>=0.21.0",
        "onnx>=1.14.0",
        "onnxruntime>=1.15.0",
        "PyYAML>=6.0.0",
        "tqdm>=4.66.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.7.0",
            "flake8>=6.1.0",
            "mypy>=1.5.0",
        ],
    },
)
