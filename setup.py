from setuptools import find_packages, setup

EXCLUDE = {"tests", "examples", "outputs"}
subpkgs = [
    p for p in find_packages(where=".", exclude=[f"{e}*" for e in EXCLUDE])
    if p.split(".")[0] not in EXCLUDE
]
packages = ["scaffold_aware_fishing"] + [f"scaffold_aware_fishing.{p}" for p in subpkgs]

setup(
    name="scaffold-aware-fishing",
    version="0.2.0",
    description="Scaffold-aware Fishing — Murcko assignment + DrugCLIP target spectrum (CTS/TPS)",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="Scaffold-aware Fishing contributors",
    license="MIT",
    python_requires=">=3.9",
    packages=packages,
    package_dir={"scaffold_aware_fishing": "."},
    py_modules=["scaffold_aware_fishing.__main__"],
    install_requires=[
        "numpy>=1.21",
        "pandas>=1.3",
        "scipy>=1.7",
        "scikit-learn>=1.0",
        "matplotlib>=3.5",
        "pyyaml>=6.0",
    ],
    extras_require={
        "chemberta": ["torch>=1.12", "transformers>=4.30"],
        "dev": ["pytest>=7.0"],
    },
    entry_points={
        "console_scripts": [
            "scaffold-aware-fishing=scaffold_aware_fishing.cli:main",
            "saf=scaffold_aware_fishing.cli:main",
        ],
    },
)
