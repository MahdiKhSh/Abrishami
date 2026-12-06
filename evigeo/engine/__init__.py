"""Research training engine with lazy imports."""

__all__ = ["SemiSegResearchTrainer"]


def __getattr__(name):
    if name == "SemiSegResearchTrainer":
        from evigeo.engine.trainer import SemiSegResearchTrainer
        return SemiSegResearchTrainer

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )
