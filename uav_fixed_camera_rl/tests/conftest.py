"""pytest configuration — prevent MKL threading abort when numpy+MKL and PyTorch coexist.

Both numpy (via mkl-sdl) and PyTorch (via oneAPI MKL) load Intel MKL libraries.
When multi-threaded MKL ops from numpy collide with PyTorch's MKL state, a hard
"Fatal Python error: Aborted" kills the process.  Forcing single-threaded MKL
avoids the race condition without measurable performance impact in unit tests.
"""

import os


def pytest_configure(config):
    """Set MKL/OpenMP thread count to 1 — must happen BEFORE test collection imports."""
    for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "KMP_DUPLICATE_LIB_OK", "KMP_INIT_AT_FORK"):
        os.environ[var] = "1"


def pytest_sessionstart(session):
    """Retroactively force single-thread mode if torch or numpy MKL were already loaded."""
    import sys
    if "torch" in sys.modules:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    try:
        import mkl
        mkl.set_num_threads(1)
    except ImportError:
        pass
