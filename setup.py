"""
Setup script for nanovLLM.

A custom, high-performance LLM inference framework supporting
DeepSeek-R1-Distill-Qwen-1.5B and similar models.
"""

from setuptools import setup, find_packages

setup(
    name='nanovLLM',
    version='0.1.0',
    description='Custom high-performance LLM inference framework',
    author='nanovLLM Contributors',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'numpy>=1.20.0',
    ],
    extras_require={
        'dev': [
            'pytest>=6.0',
            'pytest-cov>=2.10',
        ],
        'cuda': [
            'torch>=2.0.0',  # Optional CUDA support
        ],
    },
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
)
