"""Is there a cat or a dog in this photo?

A small pretrained model (MobileNetV3) gives a probability to each of 1,000 kinds of things.
Pet score = all the dog and cat probabilities added up. Same model as the notebook, Part B,
saved in the lightweight ONNX format as pet_model.onnx (about 10 MB) so the app does not need PyTorch.
"""
import os

import numpy as np
import onnxruntime as ort
from PIL import Image

# Both numbers come from the combined notebook, Part B (1,000 pet photos vs 1,000 non-pet photos).
PET_THRESHOLD = 0.31   # above this: we see a pet (88.6% of real pet photos, 0.2% of non-pets)
PET_MIN = 0.05         # below this: no pet seen (2.6% of real pet photos score this low)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pet_model.onnx")
_PET = list(range(151, 269)) + list(range(281, 286))   # 118 dog breeds + 5 kinds of cat
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_session = None


def available():
    return os.path.exists(MODEL_PATH)


def pet_score(img):
    global _session
    if _session is None:
        _session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    x = np.asarray(img.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None].astype(np.float32)
    z = _session.run(None, {"image": x})[0][0]
    p = np.exp(z - z.max())
    p /= p.sum()
    return float(p[_PET].sum())


def pet_tier(img):
    """Returns ('pet' | 'unsure' | 'none', score)."""
    s = pet_score(img)
    if s > PET_THRESHOLD:
        return "pet", s
    if s > PET_MIN:
        return "unsure", s
    return "none", s
