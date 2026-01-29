import torchtune.utils
from loguru import logger


def patch_torchtune_logger():
    """Monkey patch torchtune.utils.get_logger to return loguru logger."""
    original_get_logger = torchtune.utils.get_logger

    def patched_get_logger(name: str | None = None):
        """Return loguru logger instead of the default torchtune logger.

        Args:
            name: Logger name (ignored for loguru, but kept for compatibility)

        Returns:
            loguru logger instance
        """
        return logger

    torchtune.utils.get_logger = patched_get_logger

    return original_get_logger


# Apply the patch when this module is imported
patch_torchtune_logger()
