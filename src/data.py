"""Dataset download and loading.

Primary intended dataset (AI4NTD KK2.0 P1.5) is hosted on Kaggle and needs a
Kaggle account; the Nigerian Oyibo/Zenodo combined set is a single 36 GB zip.
This build therefore uses a Hugging Face parquet mirror whose class names and
counts (11 classes x 1,000 images) match the Chula-ParasiteEgg-11 training set.
Raw data is downloaded locally and gitignored, never redistributed.
"""
import hashlib, io, os, urllib.request
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

BASE = "https://huggingface.co/datasets/EricChan1122/parasite_dataset_classification/resolve/main/data"
SPLITS = ["train", "validation", "test"]
CLASSES = ["ascaris","capillaria","diminuta","enterobius","fasciolopsis","hookworm",
           "nana","opisthorchis","paragonimus","taenia","trichuris"]
DISPLAY = {"ascaris":"Ascaris lumbricoides","capillaria":"Capillaria philippinensis",
 "diminuta":"Hymenolepis diminuta","enterobius":"Enterobius vermicularis",
 "fasciolopsis":"Fasciolopsis buski","hookworm":"Hookworm","nana":"Hymenolepis nana",
 "opisthorchis":"Opisthorchis viverrini","paragonimus":"Paragonimus spp.",
 "taenia":"Taenia spp.","trichuris":"Trichuris trichiura"}

def download(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    for s in SPLITS:
        path = os.path.join(data_dir, f"{s}.parquet")
        if not os.path.exists(path):
            urllib.request.urlretrieve(f"{BASE}/{s}-00000-of-00001.parquet", path)
    return data_dir

def load_split(data_dir, split, size=96):
    table = pq.read_table(os.path.join(data_dir, f"{split}.parquet"))
    cats = table.column("category").to_pylist()
    images = table.column("image").to_pylist()
    X = np.empty((len(cats), size, size, 3), dtype=np.uint8)
    hashes = []
    for i, im in enumerate(images):
        raw = im["bytes"]
        hashes.append(hashlib.md5(raw).hexdigest())
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size), Image.BILINEAR)
        X[i] = np.asarray(img)
    y = np.array([CLASSES.index(c) for c in cats])
    return X, y, hashes
