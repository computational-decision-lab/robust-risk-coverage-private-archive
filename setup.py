"""Explicit metadata for build backends without full PEP 621 support."""
from pathlib import Path

from setuptools import find_namespace_packages, setup

dependencies = [
    line.strip()
    for line in Path(__file__).with_name("requirements.txt").read_text().splitlines()
    if line.strip() and not line.startswith("pytest")
]

setup(
    name="robust-risk-coverage-frontiers",
    version="0.9.0",
    description="Reproduction of event-level TV selective-risk certification",
    python_requires=">=3.10",
    packages=find_namespace_packages(include=["experiments*", "theory*", "scripts*"]),
    install_requires=dependencies,
    extras_require={"test": ["pytest==9.1.1"]},
)
