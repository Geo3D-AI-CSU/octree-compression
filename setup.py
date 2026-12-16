# -*- coding: utf-8 -*-
"""包安装脚本。

用法：pip install -e .   （可编辑安装，方便开发与复现）
"""

from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="octree-compression",
    version="1.0.0",
    description="自适应八叉树三维地质属性体素模型压缩（论文配套代码）",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="",
    license="MIT",
    packages=find_packages(exclude=("scripts", "tests", "docs", "data")),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24",
        "pandas>=2.0",
        "scipy>=1.10",
        "pyarrow>=12.0",
        "matplotlib>=3.7",
    ],
    extras_require={
        "test": ["pytest>=7.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: GIS",
        "Topic :: Scientific/Engineering :: Visualization",
    ],
)
