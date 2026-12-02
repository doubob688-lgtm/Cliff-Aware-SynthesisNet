import setuptools
import os
from pathlib import Path

SETUP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SETUP_ROOT.parent
os.chdir(SETUP_ROOT)

with (PROJECT_ROOT / "README.md").open("r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="synnet",
    version="0.1.0",
    description="Synthetic tree generation using neural networks.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
        python_requires=">=3.9",
)
