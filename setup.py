"""Installation script for the 'fastwhirl' Python package."""

from pathlib import Path
import tomllib

from setuptools import find_namespace_packages, setup

ROOT = Path(__file__).resolve().parent
with (ROOT / "config" / "extension.toml").open("rb") as stream:
    PACKAGE = tomllib.load(stream)["package"]

INSTALL_REQUIRES = [
    "numpy>=2,<3",
    "scipy",
    "PyYAML",
    "psutil>=5.9.8",
]

setup(
    name="fastwhirl",
    packages=find_namespace_packages(where="source/fastwhirl", include=["fastwhirl*"]) + ["fastwhirl.assets.data"],
    package_dir={"": "source/fastwhirl", "fastwhirl.assets.data": "assets"},
    author=PACKAGE["author"],
    maintainer=PACKAGE["maintainer"],
    url=PACKAGE["repository"],
    version=PACKAGE["version"],
    description=PACKAGE["description"],
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    keywords=PACKAGE["keywords"],
    install_requires=INSTALL_REQUIRES,
    entry_points={"isaaclab.tasks": ["fastwhirl = fastwhirl.envs"]},
    license="BSD-3-Clause",
    license_files=["LICENSE"],
    include_package_data=True,
    package_data={"fastwhirl.assets.data": ["hand/**/*", "objects/**/*"]},
    python_requires=">=3.12,<3.13",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.12",
    ],
    zip_safe=False,
)
