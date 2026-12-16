import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest  # noqa: E402

from driftscope.sweep import Engine, Setting, calibrate, make_variants  # noqa: E402

SMALL_SETTINGS = (Setting(32, 1), Setting(32, 4), Setting(128, 1), Setting(256, 1))


@pytest.fixture(scope="session")
def small_engine():
    return Engine(settings=SMALL_SETTINGS)


@pytest.fixture(scope="session")
def small_floors(small_engine):
    floors, _ = calibrate(small_engine, make_variants(16, 1))
    return floors
