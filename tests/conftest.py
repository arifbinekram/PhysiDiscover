"""Shared pytest fixtures (set-up pieces that many tests reuse)."""

import pytest  # test framework

import models.baselines  # noqa: F401  (importing it registers LR, DT and MLP)
from evaluation.data_io import DEFAULT_DATA_DIR, GROUND_TRUTH  # location of Group 1's real data
from helpers import write_fake_group1_data  # builds a small fake dataset
from models.base import MODELS  # model registry


@pytest.fixture(scope="session", autouse=True)
def baselines_only():
    """At the start of the test session keep only the three baselines in the registry (even if a GP plug-in was imported)."""
    for name in list(MODELS):
        if name not in ("LR", "DT", "MLP"):  # anything that is not a baseline...
            MODELS.pop(name)  # ...is removed; a test that needs GP registers it itself
    yield  # the tests run here


@pytest.fixture
def clean_registry():
    """If a test registers a new model, put the registry back as it was afterwards (tests must not affect each other)."""
    saved = dict(MODELS)  # copy of the registry
    yield
    MODELS.clear()  # remove the test's models
    MODELS.update(saved)  # restore the originals


@pytest.fixture(scope="session")
def fake_data(tmp_path_factory):
    """A small fake dataset in Group 1's format (two laws, three targets), built once for all tests."""
    return write_fake_group1_data(tmp_path_factory.mktemp("fake_data"))  # folder path


@pytest.fixture(scope="session")
def real_data():
    """Group 1's real data/ folder; if it is missing (e.g. the Group-2-only zip), these tests are skipped."""
    if not (DEFAULT_DATA_DIR / GROUND_TRUTH).exists():  # no real data
        pytest.skip("Group 1's data/ folder is not here; these tests run inside the combined project")  # skip with an explanation
    return DEFAULT_DATA_DIR
