"""
ChestXray dataset adapter for SceneVAD evaluate.py pipeline.
Wraps datasets/chest_xray.py using the _MetaJSONAdapter base class.
"""
from _adapter_base import _MetaJSONAdapter


class ChestXray(_MetaJSONAdapter):
    CATEGORY        = "ChestXray"
    CONSTRAINT      = "Normal chest X-ray with clear lung fields, no opacity, no consolidation, no infiltrates."
    _HAS_PIXEL_MASK  = False
    DATASET_FAMILY   = "medical"
    AUPRO_ELIGIBLE   = False
