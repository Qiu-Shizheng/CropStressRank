__all__ = ["PhytoAdaptConfig", "PhytoAdaptFM"]


def __getattr__(name):
    if name in __all__:
        from .model import PhytoAdaptConfig, PhytoAdaptFM
        return {"PhytoAdaptConfig": PhytoAdaptConfig, "PhytoAdaptFM": PhytoAdaptFM}[name]
    raise AttributeError(name)
