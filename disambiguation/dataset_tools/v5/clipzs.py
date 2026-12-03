"""Zero-shot CLIP (ViT-L/14@336px) scoring of box crops, used to check that a box really shows the object
(a modern smartphone rather than a flip/toy phone; a whole fruit rather than a slice; a pencil rather than a pen).
On ROCm for Windows the fused attention kernels fail, so attention is computed with plain matrix products.
  from clipzs import Scorer; s = Scorer(); probs = s.score(crops_bgr, prompts)"""
import os, torch, numpy as np, cv2
import torch.nn.functional as F
import clip
from PIL import Image


def _plain_attention(self, q, k, v, need_weights=False, attn_mask=None):
    # nn.MultiheadAttention replacement (batch_first=False, as CLIP uses it): x is (L, N, E)
    L, N, E = q.shape; h = self.num_heads; d = E // h
    w, b = self.in_proj_weight, self.in_proj_bias
    qkv = F.linear(q, w, b).reshape(L, N, 3, h, d).permute(2, 1, 3, 0, 4)  # 3, N, h, L, d
    a = (qkv[0] @ qkv[1].transpose(-1, -2)) * d ** -0.5
    if attn_mask is not None:
        a = a + attn_mask.to(a.dtype)
    o = (a.softmax(-1) @ qkv[2]).permute(2, 0, 1, 3).reshape(L, N, E)
    return F.linear(o, self.out_proj.weight, self.out_proj.bias), None


torch.nn.MultiheadAttention.forward = _plain_attention


class Scorer:
    def __init__(self, name='ViT-L/14@336px', device='cuda'):
        self.dev = device
        self.m, self.pre = clip.load(name, device=device, jit=False)
        self.m = self.m.eval() if device == 'cuda' else self.m.float().eval()  # clip.load keeps LayerNorm in fp32
        self._txt = {}

    @torch.no_grad()
    def text(self, prompts):
        key = tuple(prompts)
        if key not in self._txt:
            e = self.m.encode_text(clip.tokenize(prompts).to(self.dev)).float()
            self._txt[key] = e / e.norm(dim=-1, keepdim=True)
        return self._txt[key]

    @torch.no_grad()
    def embed(self, crops_bgr, bs=48):
        out = []
        for s in range(0, len(crops_bgr), bs):
            x = torch.stack([self.pre(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops_bgr[s:s + bs]])
            x = x.to(self.dev).type(self.m.dtype)
            e = self.m.encode_image(x).float()
            out.append(e / e.norm(dim=-1, keepdim=True))
        return torch.cat(out) if out else torch.zeros((0, 768), device=self.dev)

    def probs(self, emb, prompts):
        return (100.0 * emb @ self.text(prompts).T).softmax(-1).cpu().numpy()


def crop(im, xyxy, pad=0.12, min_side=0, letterbox=False, min_long=0):
    """Crop a normalized box with some context; returns None when the crop is smaller than min_side px (or its long side
    is under min_long px).
    CLIP's own preprocessing resizes the short side to 336 px and then cuts out the centre square, so for a long thin box
    (a pencil lying flat, a fork, a tall bottle) it sees only the middle of the object. letterbox=True pads the crop to a
    square with grey first, so the whole object is seen. On ground-truth pencils (reviewed Commons, v4, legacy, LVIS)
    against LVIS pens and markers this raised the pencil-vs-pen AUC from 0.80 to 0.92 (0.77 to 0.93 for boxes more than
    1.6x longer than wide), with fewer pens passing as pencils, and it also lets boxes thinner than 32 px be judged."""
    h, w = im.shape[:2]
    x1, y1, x2, y2 = xyxy[0] * w, xyxy[1] * h, xyxy[2] * w, xyxy[3] * h
    if min(x2 - x1, y2 - y1) < min_side or max(x2 - x1, y2 - y1) < min_long:
        return None
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1, x2, y2 = int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(w, x2 + px)), int(min(h, y2 + py))
    if not (x2 > x1 + 2 and y2 > y1 + 2):
        return None
    c = im[y1:y2, x1:x2]
    if letterbox:
        ch, cw = c.shape[:2]
        s = max(ch, cw)
        sq = np.full((s, s, 3), 124, np.uint8)
        sq[(s - ch) // 2:(s - ch) // 2 + ch, (s - cw) // 2:(s - cw) // 2 + cw] = c
        c = sq
    return c
