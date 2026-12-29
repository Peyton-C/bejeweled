"""bejeweled: a stem multi-tool for creating, combining, verifying, analysing and styling stems."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bejeweled")
except PackageNotFoundError:  # imported from a source tree that was never installed
    __version__ = "unknown"