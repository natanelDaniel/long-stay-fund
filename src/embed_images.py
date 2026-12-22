"""Image embeddings with the same quantized DINOv2-small ONNX file the website will run.

Usage:
  python -P -E embed_images.py <model.onnx> <image_dir> <table.csv> <id_column> <file_suffix> <out.npz>
Example (first photo of each adoption profile):
  ... train.csv PetID -1.jpg out.npz
Output npz: ids, emb (N x 768 = CLS token + mean of patch tokens), found (bool per id).
Preprocessing follows preprocessor_config.json: shortest edge 256 (bicubic), centre crop 224,
scale to 0-1, ImageNet mean/std.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

model_path, image_dir, table, id_col, suffix, out_path = sys.argv[1:7]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load(path):
    try:
        im = Image.open(path).convert("RGB")
    except (FileNotFoundError, OSError):
        return None
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    im = im.crop((left, top, left + 224, top + 224))
    x = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


ids = pd.read_csv(table)[id_col].astype(str).tolist()
opts = ort.SessionOptions()
opts.intra_op_num_threads = os.cpu_count() or 4
sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])

emb = np.zeros((len(ids), 768), dtype=np.float32)
found = np.zeros(len(ids), dtype=bool)
BATCH = 1  # one photo at a time, like the browser: the int8 model quantizes per input tensor, so batch mates change a photo's vector
t0 = time.time()
with ThreadPoolExecutor(max_workers=4) as pool:
    for start in range(0, len(ids), BATCH):
        chunk = ids[start:start + BATCH]
        arrays = list(pool.map(load, [os.path.join(image_dir, i + suffix) for i in chunk]))
        idx = [k for k, a in enumerate(arrays) if a is not None]
        if idx:
            out = sess.run(None, {"pixel_values": np.stack([arrays[k] for k in idx])})[0]
            feats = np.concatenate([out[:, 0, :], out[:, 1:, :].mean(axis=1)], axis=1)
            for j, k in enumerate(idx):
                emb[start + k] = feats[j]
                found[start + k] = True
        if (start // BATCH) % 50 == 0:
            done = start + len(chunk)
            rate = done / (time.time() - t0)
            print(f"{done}/{len(ids)}  {rate:.1f} img/s  eta {(len(ids) - done) / rate / 60:.1f} min", flush=True)

np.savez_compressed(out_path, ids=np.array(ids), emb=emb, found=found)
print(f"saved {out_path}: {found.sum()} of {len(ids)} images found, {time.time() - t0:.0f}s")
