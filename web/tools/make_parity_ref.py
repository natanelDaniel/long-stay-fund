"""Reference vectors for the browser embedding parity check (web/tools/embed-parity.mjs).

Usage (from the project root, with the project venv):
  ./.venv/Scripts/python -P -E web/tools/make_parity_ref.py [count] [raw_dir]

Writes web/tools/parity-ref.json with, for `count` training photos (<PetID>-1.jpg, evenly spread
over train.csv):
  emb_npz  the vector stored in features/adopt_train_dino.npz (made one photo at a time, like the browser)
  emb_b1   the same photo embedded alone here (batch of 1, like the browser does)
Vectors are base64 of little-endian float32 (768 per photo).
These outputs come from competition photos: they are gitignored and must never be published.
With raw_dir, also writes <PetID>.rgb (PIL-decoded RGB, header: uint32 width, uint32 height) and
<PetID>.chw (the preprocessed float32 3x224x224 tensor) so the JS preprocess can be checked
without any JPEG decoder difference.
The preprocessing below is copied from src/embed_images.py and must stay identical to it.
"""
import base64
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data", "extracted", "petfinder-adoption-prediction")
IMG_DIR = os.path.join(DATA, "train_images")
MODEL = os.path.join(ROOT, "web", "public", "models", "dinov2-small-int8.onnx")
NPZ = os.path.join(ROOT, "features", "adopt_train_dino.npz")
OUT = os.path.join(ROOT, "web", "tools", "parity-ref.json")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(im):
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    im = im.crop((left, top, left + 224, top + 224))
    x = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


def b64(v):
    return base64.b64encode(np.ascontiguousarray(v, dtype="<f4").tobytes()).decode("ascii")


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    raw_dir = sys.argv[2] if len(sys.argv) > 2 else None
    ids = pd.read_csv(os.path.join(DATA, "train", "train.csv"))["PetID"].astype(str).tolist()
    z = np.load(NPZ)
    assert list(z["ids"]) == ids, "npz ids are not in train.csv order"
    usable = [k for k, i in enumerate(ids) if z["found"][k] and os.path.exists(os.path.join(IMG_DIR, i + "-1.jpg"))]
    pick = [usable[round(j * (len(usable) - 1) / (count - 1))] for j in range(count)]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count() or 4
    sess = ort.InferenceSession(MODEL, opts, providers=["CPUExecutionProvider"])
    if raw_dir:
        os.makedirs(raw_dir, exist_ok=True)

    rows = []
    for k in pick:
        pid = ids[k]
        path = os.path.join(IMG_DIR, pid + "-1.jpg")
        im = Image.open(path).convert("RGB")
        x = preprocess(im)
        out = sess.run(None, {"pixel_values": x[None]})[0]
        b1 = np.concatenate([out[:, 0, :], out[:, 1:, :].mean(axis=1)], axis=1)[0]
        rows.append({"id": pid, "file": pid + "-1.jpg", "size": list(im.size),
                     "emb_npz": b64(z["emb"][k]), "emb_b1": b64(b1)})
        if raw_dir:
            w, h = im.size
            with open(os.path.join(raw_dir, pid + ".rgb"), "wb") as f:
                f.write(np.array([w, h], dtype="<u4").tobytes())
                f.write(np.asarray(im, dtype=np.uint8).tobytes())
            x.astype("<f4").tofile(os.path.join(raw_dir, pid + ".chw"))

    with open(OUT, "w") as f:
        json.dump({"model": "dinov2-small-int8.onnx", "onnxruntime": ort.__version__,
                   "pillow": Image.__version__, "rows": rows}, f)
    e1 = np.stack([np.frombuffer(base64.b64decode(r["emb_b1"]), "<f4") for r in rows])
    en = np.stack([np.frombuffer(base64.b64decode(r["emb_npz"]), "<f4") for r in rows])
    cos = (e1 * en).sum(1) / np.linalg.norm(e1, axis=1) / np.linalg.norm(en, axis=1)
    print(f"wrote {OUT}: {len(rows)} photos")
    print(f"python batch-1 vs npz: cosine min {cos.min():.5f} mean {cos.mean():.5f}, "
          f"max abs diff {np.abs(e1 - en).max():.4f}")


if __name__ == "__main__":
    main()
