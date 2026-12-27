"""Zero-dependency Python SDK for RolloutDB."""

from .client import RolloutDB, RolloutDBError, Session

__all__ = ["RolloutDB", "RolloutDBError", "Session"]
__version__ = "2.0.0"
