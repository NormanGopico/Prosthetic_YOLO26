import cv2, numpy as np
from common import imread


def speckle_cover(path):
    """Share of 32x32 tiles (on a 640x640 copy) holding >= 2 isolated speckle pixels.
    Baked-in salt-and-pepper noise covers most tiles; real texture or edges are clustered."""
    g = cv2.cvtColor(imread(path), cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (640, 640))
    d = (np.abs(g.astype(np.int16) - cv2.medianBlur(g, 5).astype(np.int16)) > 50).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(d, 8)
    small = np.isin(lab, np.where(st[:, 4] <= 6)[0][1:]) if n > 1 else d.astype(bool)
    t = small.reshape(20, 32, 20, 32).sum(axis=(1, 3))
    return float((t >= 2).mean())
