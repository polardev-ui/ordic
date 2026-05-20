from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="ordic",
    version="0.1.0",
    author="Josh Clark",
    description="An open source hand tracking engine that exports hand movement data as JSON",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/polardev-ui/ordic",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=[
        "opencv-python>=4.8.1.78",
        "numpy>=1.24.3",
    ],
)
