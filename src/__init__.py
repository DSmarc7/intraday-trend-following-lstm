"""Project package init.

We set ``KMP_DUPLICATE_LIB_OK=TRUE`` at import time to avoid a SIGSEGV that
appears on macOS Intel when both PyTorch's bundled libomp and Homebrew's
libomp (pulled in by lightgbm) are loaded in the same process. The variable
must be set before either library is imported, hence the placement here.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
