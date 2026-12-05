import copy
import pytest
import os
import tempfile
from contextlib import contextmanager

try:
    # Force a non-interactive backend before any test imports pyplot, so
    # building a figure never depends on a real GUI toolkit (e.g. Tk) being
    # present -- these tests only ever inspect a figure's contents, never
    # display one, and a GUI backend is a real, environment-dependent
    # source of flakiness (e.g. a broken/missing Tcl/Tk install) that a
    # headless test run has no use for regardless.
    import matplotlib

    matplotlib.use("Agg")
except ImportError:
    pass


@contextmanager
def temp_path(*, suffix=""):
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)  # Windows runner compatibility
    try:
        yield path
    finally:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


@pytest.fixture
def make_temp_path():
    """
    Usage:
    def test_for_something(make_temp_path):
        ...

        with make_temp_path(suffix=".json") as p:
            <process with temppath p>

        ...
    """
    return temp_path


def _patches_now(frame):
    patches = frame.get("patches", None)
    if patches is None:
        return None
    return [
        (label, patch, copy.deepcopy(dict(patch.data)))
        for label, patch in patches.items()
    ]


@pytest.fixture
def check_frames_keep_patches(monkeypatch):
    """Record each History frame's patches as it is appended.

    Calling the returned function after a run asserts that every frame
    still holds the same patch objects, with the same data, as when it was
    recorded.
    """
    from loqs.core.history import History

    recorded = []
    append = History.append

    def recording_append(self, item):
        append(self, item)
        recorded.append((self[-1], _patches_now(self[-1])))

    monkeypatch.setattr(History, "append", recording_append)

    # Patches are compared by identity: `recorded` keeps the recorded ones
    # alive, so a replaced patch can't share an id with its replacement
    def key(patches):
        return patches and [(lbl, id(p), data) for lbl, p, data in patches]

    def check():
        assert any(then for _, then in recorded)
        for frame, then in recorded:
            assert key(_patches_now(frame)) == key(then)

    return check
