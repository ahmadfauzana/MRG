"""
Zero-Shot CLIP Text Anomaly Scorer for SceneVAD (k=0 mode).

Implements contrastive text-image scoring following the approach in
WinCLIP (CVPR 2023) and AnomalyCLIP (CVPR 2024), using CLIP's
text-image alignment to score anomaly probability without any
reference image.

For each category, two sets of text templates describe normal and
anomalous appearance. The anomaly score is the sigmoid of the
difference between anomaly and normal text-image similarities.
"""
from __future__ import annotations
import re
import numpy as np
from scipy.special import expit
import logging

logger = logging.getLogger(__name__)

# ── Base templates (WinCLIP / AnomalyCLIP inspired) ──────────────────
_NORMAL_TEMPLATES = [
    "a photo of a {category} without any defects",
    "a normal {category} in good condition",
    "a flawless {category} with no surface damage",
    "a {category} in perfect working order",
]
_ANOMALY_TEMPLATES = [
    "a photo of a {category} with visible defects",
    "a damaged {category} with surface anomalies",
    "a defective {category} with cracks or damage",
    "a faulty {category} showing manufacturing defects",
]

# ── Per-category refined templates ────────────────────────────────────
# More specific prompts reduce CLIP ambiguity for known categories.
_CATEGORY_PROMPTS: dict[str, dict] = {
    # MVTec AD
    "bottle":      {"normal": ["a normal glass bottle with intact surface"],
                    "anomaly": ["a broken glass bottle with cracks or chips"]},
    "cable":       {"normal": ["a normal cable with intact insulation"],
                    "anomaly": ["a cable with cut, bent, or missing insulation"]},
    "capsule":     {"normal": ["a pharmaceutical capsule without damage"],
                    "anomaly": ["a capsule with cracks, chips, or stains"]},
    "carpet":      {"normal": ["a uniform carpet texture without defects"],
                    "anomaly": ["carpet with holes, cuts, or color stains"]},
    "grid":        {"normal": ["a metal grid with all wires intact"],
                    "anomaly": ["a grid with bent, broken, or missing wires"]},
    "hazelnut":    {"normal": ["a normal hazelnut without damage"],
                    "anomaly": ["a hazelnut with cuts, cracks, or color defects"]},
    "leather":     {"normal": ["a uniform leather surface without defects"],
                    "anomaly": ["leather with cuts, scratches, or color patches"]},
    "metal_nut":   {"normal": ["a normal metal nut without damage"],
                    "anomaly": ["a metal nut with scratches or wrong type"]},
    "pill":        {"normal": ["a pharmaceutical pill without contamination"],
                    "anomaly": ["a pill with cracks, stains, or contamination"]},
    "screw":       {"normal": ["a normal screw with clean threads"],
                    "anomaly": ["a screw with thread damage or manipulated head"]},
    "tile":        {"normal": ["a tile with uniform glaze and no cracks"],
                    "anomaly": ["a tile with cracks, chips, or glaze defects"]},
    "toothbrush":  {"normal": ["a toothbrush with uniform bristle pattern"],
                    "anomaly": ["a toothbrush with bent or missing bristles"]},
    "transistor":  {"normal": ["a transistor component correctly placed"],
                    "anomaly": ["a transistor that is misplaced or bent"]},
    "wood":        {"normal": ["a wood surface without visible defects"],
                    "anomaly": ["wood with liquid stains, holes, or scratches"]},
    "zipper":      {"normal": ["a zipper with aligned teeth and intact slider"],
                    "anomaly": ["a zipper with broken teeth or wrong fabric"]},
    # VisA
    "candle":      {"normal": ["a candle with smooth uniform wax surface"],
                    "anomaly": ["a candle with wax drips, cracks, or damage"]},
    "capsules":    {"normal": ["an intact pharmaceutical capsule"],
                    "anomaly": ["a capsule with chips, cracks, or contamination"]},
    "cashew":      {"normal": ["a whole cashew nut without defects"],
                    "anomaly": ["a cashew with cracks, stains, or breaks"]},
    "chewinggum":  {"normal": ["a uniform chewinggum piece without defects"],
                    "anomaly": ["chewinggum with scratches or contamination"]},
    "macaroni1":   {"normal": ["normal pasta with intact parallel ridges"],
                    "anomaly": ["pasta with broken, missing, or damaged ridges"]},
    "macaroni2":   {"normal": ["normal macaroni with regular intact stripes"],
                    "anomaly": ["macaroni with missing or broken stripe pattern"]},
    "pcb1":        {"normal": ["a circuit board with all components intact"],
                    "anomaly": ["a PCB with missing or damaged components"]},
    "pcb2":        {"normal": ["a circuit board with intact traces"],
                    "anomaly": ["a PCB with broken traces or component damage"]},
    "pcb3":        {"normal": ["a normal printed circuit board"],
                    "anomaly": ["a PCB with defects or assembly errors"]},
    "pcb4":        {"normal": ["a normal PCB with intact electronic components"],
                    "anomaly": ["a PCB with trace defects or missing components"]},
    # Medical
    "BrainMRI":    {
        "normal": [
            "a normal brain MRI slice with symmetric gray matter",
            "a healthy brain scan with no white matter lesions",
            "a normal brain MRI with intact cortical structure",
        ],
        "anomaly": [
            "a brain MRI showing a tumor or focal lesion",
            "an abnormal brain scan with a bright hyperintense region",
            "a brain MRI with glioma or metastatic lesion",
        ]},
    "LiverCT":     {
        "normal": [
            "a normal CT scan of the liver with homogeneous parenchyma",
            "a healthy liver CT showing uniform density",
            "a normal abdominal CT with smooth liver texture",
        ],
        "anomaly": [
            "a liver CT showing a hypodense focal lesion or tumor",
            "an abdominal CT with liver metastasis or hepatocellular carcinoma",
            "a CT scan revealing a dark liver lesion or cyst",
        ]},
    "RESC":        {
        "normal": [
            "a normal retinal OCT scan with intact retinal layers",
            "a healthy retina OCT with well-defined smooth layers",
            "a normal OCT B-scan with no fluid accumulation",
        ],
        "anomaly": [
            "a retinal OCT with sub-retinal or intra-retinal fluid",
            "an OCT scan showing macular edema with fluid pockets",
            "a retinal OCT with dark hyporeflective fluid regions",
        ]},
    "OCT17":       {
        "normal": [
            "a normal retinal OCT B-scan with intact layered structure",
            "a healthy retina scan with no drusen or fluid",
            "a normal optical coherence tomography of the retina",
        ],
        "anomaly": [
            "a retinal OCT showing drusen, CNV, or macular edema",
            "an OCT scan with choroidal neovascularization or fluid",
            "a diseased retina OCT with disrupted layer structure",
        ]},
    "HIS":         {
        "normal": [
            "a normal H&E stained histology slide with uniform tissue",
            "healthy tissue histopathology with regular cell arrangement",
            "a normal pathology slide with uniform glandular structure",
        ],
        "anomaly": [
            "a cancer histology slide with abnormal cell nuclei",
            "malignant tissue with pleomorphism and high mitosis",
            "a tumor biopsy slide with irregular invasive cells",
        ]},
    "ChestXray":   {
        "normal": [
            "a normal chest X-ray with clear lung fields",
            "a healthy chest radiograph with no infiltrates",
            "a normal posteroanterior chest X-ray",
        ],
        "anomaly": [
            "a chest X-ray showing pulmonary opacity or pneumonia",
            "an abnormal chest radiograph with lung consolidation",
            "a chest X-ray with patchy bilateral lung infiltrates",
        ]},
}


class ZeroShotScorer:
    """
    CLIP contrastive text-image scorer for k=0 anomaly detection.

    Encodes per-category normal and anomaly text templates using the
    CLIP text encoder (pretrained, frozen). At test time, the image
    embedding is compared against both text embedding centroids; the
    difference in similarities forms the zero-shot anomaly score.

    Parameters
    ----------
    clip_model  : CLIPModel instance with text encoding capability
    category    : dataset category name
    temperature : softmax temperature for score calibration
    """

    def __init__(
        self,
        clip_model,
        category: str,
        temperature: float = 100.0,
    ) -> None:
        self.category    = category
        self.temperature = temperature
        self._ready      = False
        self._inverted   = False  # True = CLIP text prompts produce inverted order
        self._t_normal   = None
        self._t_anomaly  = None
        self._build(clip_model, category)

    def _build(self, clip_model, category: str) -> None:
        # Retrieve category-specific or default prompts
        cat_lower = category.lower()
        matched   = None
        for key in _CATEGORY_PROMPTS:
            if key.lower() == cat_lower:
                matched = _CATEGORY_PROMPTS[key]
                break

        # Fall back to generic templates filled with category name
        clean_cat = re.sub(r'[_-]', ' ', category.lower())
        if matched:
            normal_texts  = matched["normal"]
            anomaly_texts = matched["anomaly"]
        else:
            normal_texts  = [t.format(category=clean_cat)
                             for t in _NORMAL_TEMPLATES]
            anomaly_texts = [t.format(category=clean_cat)
                             for t in _ANOMALY_TEMPLATES]

        try:
            # Use FeatureExtractor.extract_clip_text_features — correct API
            self._t_normal  = clip_model.extract_clip_text_features(normal_texts)
            self._t_anomaly = clip_model.extract_clip_text_features(anomaly_texts)
            if (self._t_normal is not None and len(self._t_normal) > 0 and
                    self._t_anomaly is not None and len(self._t_anomaly) > 0):
                # Normalise rows (should already be L2-normalised by extractor)
                self._t_normal  = (
                    self._t_normal  /
                    (np.linalg.norm(self._t_normal,  axis=1, keepdims=True) + 1e-8)
                ).astype(np.float32)
                self._t_anomaly = (
                    self._t_anomaly /
                    (np.linalg.norm(self._t_anomaly, axis=1, keepdims=True) + 1e-8)
                ).astype(np.float32)
                self._ready = True
                logger.info(
                    "ZeroShotScorer [%s]: ready — "
                    "%d normal + %d anomaly CLIP templates",
                    category, len(normal_texts), len(anomaly_texts),
                )
        except Exception as exc:
            logger.warning("ZeroShotScorer [%s]: init failed: %s", category, exc)

    @property
    def is_ready(self) -> bool:
        return self._ready

    def calibrate(self, raw_scores: list) -> None:
        """
        Detect score inversion by checking median of first N scores.
        If median < 0.5, the CLIP text prompts produce inverted ordering
        for this category — flip the scoring direction.

        Call after collecting ~50 scores from a warm-up window.
        """
        if len(raw_scores) < 20:
            return
        import numpy as np
        med = float(np.median(raw_scores))
        if med < 0.45:
            self._inverted = True
        elif med > 0.55:
            self._inverted = False
        # else: ambiguous range, keep current direction

    def score(self, clip_image_feat: np.ndarray) -> float:
        """
        Compute zero-shot anomaly score from a CLIP image embedding.

        Parameters
        ----------
        clip_image_feat : (768,) L2-normalised CLIP image embedding

        Returns
        -------
        float in [0, 1] — higher = more anomalous
        """
        if not self._ready:
            return 0.0
        img = np.array(clip_image_feat, dtype=np.float32).ravel()
        img = img / (np.linalg.norm(img) + 1e-8)

        # Average cosine similarity over template sets
        sim_normal  = float(np.mean(img @ self._t_normal.T))
        sim_anomaly = float(np.mean(img @ self._t_anomaly.T))

        # Sigmoid of scaled difference (AnomalyCLIP-style)
        raw_score = self.temperature * (sim_anomaly - sim_normal)
        score = float(expit(raw_score))
        return (1.0 - score) if self._inverted else score
