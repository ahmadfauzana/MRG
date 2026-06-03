"""
LiverCT dataset adapter for SceneVAD evaluate.py pipeline.
Wraps datasets/liver_ct.py using the _MetaJSONAdapter base class.
"""
from _adapter_base import _MetaJSONAdapter


class LiverCT(_MetaJSONAdapter):
    CATEGORY        = "LiverCT"
    CONSTRAINT      = "Normal CT liver slice with homogeneous parenchyma and no focal lesions or tumors."
    _HAS_PIXEL_MASK  = True
    DATASET_FAMILY   = "medical"
    AUPRO_ELIGIBLE   = False   # diffuse lesions ≠ discrete connected components
