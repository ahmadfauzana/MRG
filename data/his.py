"""
HIS dataset adapter for SceneVAD evaluate.py pipeline.
Wraps datasets/his.py using the _MetaJSONAdapter base class.
"""
from _adapter_base import _MetaJSONAdapter


class HIS(_MetaJSONAdapter):
    CATEGORY        = "HIS"
    CONSTRAINT      = "Normal H&E stained histopathology tissue with uniform cell morphology and no pleomorphism."
    _HAS_PIXEL_MASK  = False
    DATASET_FAMILY   = "medical"
    AUPRO_ELIGIBLE   = False
