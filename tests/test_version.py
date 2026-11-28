"""Tests for the git-derived package version."""

from importlib import metadata

import pytest
from packaging.version import Version

import umap_dea


def test_version_attribute_exists():
    """The package exposes a non-empty version string."""
    assert isinstance(umap_dea.__version__, str)
    assert umap_dea.__version__


def test_version_is_pep440():
    """The derived version must be a valid PEP 440 version."""
    Version(umap_dea.__version__)


def test_version_matches_installed_metadata():
    """``__version__`` must match an installed distribution record."""
    installed = {
        dist.version
        for dist in metadata.distributions()
        if (dist.metadata["Name"] or "").lower() == "umap-dea"
    }
    if not installed:
        pytest.skip("umap-dea is not installed; run `pip install -e .`")

    # A leftover source-tree ``*.egg-info`` can shadow the installed ``.dist-info``
    # and report an older version, so accept any recorded version.
    assert umap_dea.__version__ in installed


def test_version_is_exported():
    """``__version__`` is part of the public package API."""
    assert "__version__" in umap_dea.__all__
