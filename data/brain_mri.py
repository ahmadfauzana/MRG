"""
BrainMRI dataset adapter for SceneVAD evaluate.py pipeline.
Wraps datasets/brain_mri.py using the _MetaJSONAdapter base class.
"""
from _adapter_base import _MetaJSONAdapter


class BrainMRI(_MetaJSONAdapter):
    CATEGORY        = "BrainMRI"
    CONSTRAINT      = "Normal brain MRI slice without lesions, tumors, or focal abnormalities."
    _HAS_PIXEL_MASK  = True
    DATASET_FAMILY   = "medical"
    AUPRO_ELIGIBLE   = False   # diffuse lesions ≠ discrete connected components
