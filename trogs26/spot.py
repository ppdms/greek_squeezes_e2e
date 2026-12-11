"""Graceful Spot-interruption detection for trainers.

`aws/startup.sh`'s `watch_spot()` touches `/var/trogs26-spot-interrupt` and (when registered via `install()`)
sends `SIGUSR1` to the active trainer PID, then waits up to 45 s for the trainer to flush an atomic `resume.pt`
and exit before uploading checkpoints to S3 inside AWS's 120-second Spot interruption notice.
"""
from __future__ import annotations

import atexit
import os
import signal
from pathlib import Path

EXIT_INTERRUPTED = 75  # EX_TEMPFAIL: graceful checkpoint flush on Spot notice

_SIGNALLED = False
_REGISTERED_PID: int | None = None


def interrupt_file() -> Path:
    return Path(os.environ.get('TROGS26_SPOT_INTERRUPT_FILE', '/var/trogs26-spot-interrupt'))


def pid_file() -> Path:
    return Path(os.environ.get('TROGS26_SPOT_PID_FILE', '/var/trogs26-usr1.pid'))


def _handle_usr1(_signum, _frame) -> None:
    global _SIGNALLED
    _SIGNALLED = True


def _cleanup_pid() -> None:
    path = pid_file()
    try:
        if path.is_file() and path.read_text().strip() == str(_REGISTERED_PID):
            path.unlink(missing_ok=True)
    except OSError:
        pass


def install() -> None:
    """Install the SIGUSR1 handler and register this PID with `aws/startup.sh` when running on a worker."""
    global _REGISTERED_PID
    if hasattr(signal, 'SIGUSR1'):
        signal.signal(signal.SIGUSR1, _handle_usr1)
    path = pid_file()
    try:
        if path.parent.is_dir() and os.access(path.parent, os.W_OK):
            _REGISTERED_PID = os.getpid()
            path.write_text(f'{_REGISTERED_PID}\n')
            atexit.register(_cleanup_pid)
    except OSError:
        pass


def interrupted() -> bool:
    """Whether a Spot interruption notice has arrived (via flag file or SIGUSR1)."""
    return _SIGNALLED or interrupt_file().exists()


def reset() -> None:
    """Clear the in-process signal flag (for tests)."""
    global _SIGNALLED
    _SIGNALLED = False
