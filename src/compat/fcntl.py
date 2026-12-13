"""Minimal no-op fcntl.flock compatibility for tsai on Windows.

The project runs Optuna and model training in a single local process, so the
file-lock operation used by fastdownload is not needed for the FCN import.
This module is installed as ``fcntl`` only on Windows when the standard
library module is unavailable.
"""

LOCK_SH = 1
LOCK_EX = 2
LOCK_NB = 4
LOCK_UN = 8


def flock(fd, operation):
    """Accept the fastdownload lock request; there is no POSIX flock on Windows."""
    return None
