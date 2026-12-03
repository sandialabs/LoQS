"""Tests for the selective history reads in `loqs.internal.historyread`."""

import pytest

from loqs.core.frame import Frame
from loqs.internal.historyread import Unnavigable, _LazyData, _object
from loqs.internal.serializable import SERIALIZATION_VERSION


@pytest.mark.parametrize("version", [2, 3])
def test_old_version_nodes_are_navigable(version):
    """A `Frame` node from a 1.2/1.3 file (version 2) or a current one
    (version 3) passes the reader's object check, so a selective read of
    an old file doesn't fall back to the full decode."""
    node = {
        "encode_type": "Serializable",
        "module": "loqs.core.frame",
        "class": "Frame",
        "version": version,
    }
    assert _object(node, Frame) is node


def test_lazy_value_decode_failure_falls_back():
    """A value whose decode raises `KeyError` (here a `Frame` node missing
    its attributes) asks for the full decode instead of reading as a key
    the frame doesn't hold."""
    node = {
        "encode_type": "Serializable",
        "module": "loqs.core.frame",
        "class": "Frame",
        "version": SERIALIZATION_VERSION,
    }
    data = _LazyData({"bad": node}, {})
    with pytest.raises(Unnavigable):
        data["bad"]
