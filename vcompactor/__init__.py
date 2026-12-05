"""VCompactor: learning compact vision tokens for frozen VLMs."""
__version__ = "0.1.0"


def __getattr__(name):
    # lazy, so that `vcompactor.launch` can run before torch is imported
    if name == "VCompactor":
        from vcompactor.models.compactor import VCompactor

        return VCompactor
    if name == "VCompactorConfig":
        from vcompactor.models.config import VCompactorConfig

        return VCompactorConfig
    raise AttributeError(f"module 'vcompactor' has no attribute {name!r}")
