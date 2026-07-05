"""Packaging configuration for the ``hcustom`` library.

Install in editable mode from this directory with::

    pip install -e .

This exposes the sub-packages ``hcustom_data``, ``hcustom_indicator``,
``hcustom_ml`` and ``hcustom_helper`` on the Python path.
"""

from setuptools import setup, find_packages

setup(
    name="hcustom",
    version="0.1",
    description="Reusable helpers for volume-profile / ML trading research "
                "(data access, indicators, feature engineering, utilities).",
    packages=find_packages(),  # auto-discover every hcustom_* sub-package
)
