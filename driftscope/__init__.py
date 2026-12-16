"""DriftScope MVP: noise-calibrated conformance testing for LLM inference on accelerators.

Single-thread BLAS keeps repeated runs bit-for-bit reproducible. This must be set
before NumPy is first imported, so it lives at the top of the package.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

__version__ = "0.1.0"
