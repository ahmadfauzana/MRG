"""
RESC dataset adapter for SceneVAD evaluate.py pipeline.
Wraps datasets/resc.py using the _MetaJSONAdapter base class.
"""
from _adapter_base import _MetaJSONAdapter


class RESC(_MetaJSONAdapter):
    CATEGORY        = "RESC"
    CONSTRAINT      = "Normal retinal OCT scan with intact retinal layers and no sub-retinal or intra-retinal fluid."
    _HAS_PIXEL_MASK  = True
    DATASET_FAMILY   = "medical"
    AUPRO_ELIGIBLE   = False   # diffuse retinal layers ≠ discrete defect components
