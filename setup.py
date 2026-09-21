from setuptools import setup, find_packages
from pathlib import Path

project_root = Path(__file__).resolve().parent

# Lê o README.md para o long_description
with (project_root / "README.md").open(encoding="utf-8") as f:
    long_description = f.read()

# Lê o requirements.txt para instalar dependências
with (project_root / "requirements.txt").open(encoding="utf-8") as f:
    install_requires = [
        line.strip() for line in f
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="shellpy",
    version="1.0.0",
    author="Flávio Augusto Xavier Carneiro Pinho",
    description="Python library for shell analysis using the Ritz method and associated numerical techniques",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/flaviopinho/ShellPy",
    packages=find_packages(where=project_root, include=["shellpy", "shellpy.*"]),
    python_requires="==3.12.*",
    install_requires=install_requires,
    classifiers=[
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
