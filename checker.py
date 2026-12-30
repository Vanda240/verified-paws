"""The photo checker. Same methods and thresholds as the Kaggle notebooks.

Two tests are combined:
  1. fingerprint (phash)  - instant, catches re-saved / shrunk / blurred copies
  2. keypoints (SIFT)     - catches cropped and captioned copies

Verdicts:
  copy     keypoint inliers > 30, or fingerprint distance <= 12
  similar  keypoint inliers between 10 and 30 (same place, maybe a different shot)
  clear    everything else
"""
import cv2
import imagehash
import numpy as np
from PIL import Image

MAX_SIDE = 384          # same as the notebook, so the thresholds carry over
T_COPY = 30             # chosen on development pets in the combined notebook (Part A2)
T_SIMILAR = 10
T_PHASH = 12            # fingerprint distance; zero false alarms on different pets in development
N_CANDIDATES = 5        # how many library photos get the slow, careful check

_sift = cv2.SIFT_create(nfeatures=800)
_matcher = cv2.BFMatcher(cv2.NORM_L2)


def flip(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def features(img):
    """Find the distinctive spots in a photo."""
    g = np.array(img.convert("L"))
    s = MAX_SIDE / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    kp, des = _sift.detectAndCompute(g, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return pts, des


def inliers(fa, fb):
    """How many spots line up between two photos."""
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 4 or len(db) < 4:
        return 0
    good = []
    for pair in _matcher.knnMatch(da, db, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 4:
        return 0
    src = pa[[m.queryIdx for m in good]].reshape(-1, 1, 2)
    dst = pb[[m.trainIdx for m in good]].reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return int(mask.sum()) if mask is not None else 0


class Library:
    """Every photo the platform has already seen, with who posted it."""

    def __init__(self):
        self.items = []          # dicts: name, owner, img, feat, phash
        self._des = None         # all spot descriptions stacked together
        self._who = None         # which photo each description belongs to

    def add(self, img, name, owner):
        img = img.convert("RGB")
        self.items.append({"name": name, "owner": owner, "img": img,
                           "feat": features(img), "phash": imagehash.phash(img)})
        self._des = None         # rebuild the stack next time it is needed

    def _stack(self):
        if self._des is None:
            des, who = [], []
            for i, it in enumerate(self.items):
                d = it["feat"][1]
                if d is not None:
                    des.append(d)
                    who.append(np.full(len(d), i))
            self._des = np.vstack(des) if des else np.zeros((0, 128), np.float32)
            self._who = np.concatenate(who) if who else np.zeros(0, int)
        return self._des, self._who

    def _candidates(self, feat):
        """Fast vote: which library photos share the most look-alike spots?"""
        des, who = self._stack()
        if feat[1] is None or len(des) == 0:
            return []
        nearest = _matcher.match(feat[1], des)
        votes = np.bincount(who[[m.trainIdx for m in nearest]], minlength=len(self.items))
        top = np.argsort(votes)[::-1][:N_CANDIDATES]
        return [int(i) for i in top if votes[i] > 0]

    def check(self, img, owner):
        """Compare a new photo with everyone else's photos. Returns a dict."""
        img = img.convert("RGB")
        best = {"verdict": "clear", "inliers": 0, "phash_dist": 64, "match": None}
        others = [i for i, it in enumerate(self.items) if it["owner"] != owner]
        if not others:
            return best

        # 1. fingerprint against every photo (very cheap)
        h, hf = imagehash.phash(img), imagehash.phash(flip(img))
        for i in others:
            d = min(h - self.items[i]["phash"], hf - self.items[i]["phash"])
            if d < best["phash_dist"]:
                best["phash_dist"], best["match"] = int(d), self.items[i]

        # 2. keypoints against a handful of candidates only
        for q in (features(img), features(flip(img))):
            for i in self._candidates(q):
                if i not in others:
                    continue
                k = inliers(q, self.items[i]["feat"])
                if k > best["inliers"]:
                    best["inliers"] = k
                    if k > T_SIMILAR:
                        best["match"] = self.items[i]

        if best["inliers"] > T_COPY or best["phash_dist"] <= T_PHASH:
            best["verdict"] = "copy"
        elif best["inliers"] > T_SIMILAR:
            best["verdict"] = "similar"
        else:
            best["match"] = None
        return best
