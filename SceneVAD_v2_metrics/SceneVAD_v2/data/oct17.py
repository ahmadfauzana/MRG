"""
OCT17 dataset adapter for SceneVAD evaluate.py pipeline.
Wraps datasets/oct17.py using the _MetaJSONAdapter base class.
"""
from _adapter_base import _MetaJSONAdapter


class OCT17(_MetaJSONAdapter):
    CATEGORY        = "OCT17"
    CONSTRAINT      = "Normal retinal OCT B-scan with intact layered structure, no fluid, no drusen, no neovascularization."
    _HAS_PIXEL_MASK  = False
    DATASET_FAMILY   = "medical"
    AUPRO_ELIGIBLE   = False
