"""Odile Direct tools for LlamaIndex."""

from .client import OdileDirectClient, OdileError

__version__ = "0.2.0"
__all__ = ["OdileDirectToolSpec", "OdileDirectClient", "OdileError", "__version__"]


def __getattr__(name):
    if name == "OdileDirectToolSpec":
        from .base import OdileDirectToolSpec
        return OdileDirectToolSpec
    raise AttributeError(name)
