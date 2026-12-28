#!/usr/bin/env python3
"""Train/evaluate helminth egg classification. See README for dataset switch note."""
import argparse, json, os, time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import CLASSES, DISPLAY, download, load_split
from src.model import EggCNN

def batches(X, y, bs, shuffle, rng, augment=False):
    idx = rng.permutation(len(y)) if shuffle else np.arange(len(y))
    for i in range(0, len(idx), bs):
        j = idx[i:i+bs]
        xb = torch.from_numpy(np.ascontiguousarray(
            (X[j].astype(np.float32)/255.0).transpose(0,3,1,2)))
        if augment:
            flip = torch.rand(len(xb)) < 0.5
            xb[flip] = torch.flip(xb[flip], dims=[3])
            flip = torch.rand(len(xb)) < 0.5
            xb[flip] = torch.flip(xb[flip], dims=[2])
            xb = torch.rot90(xb, int(rng.integers(0,4)), dims=[2,3])
            xb = torch.clamp(xb * float(rng.uniform(0.85,1.15)) + float(rng.uniform(-0.05,0.05)), 0, 1)
        yield xb, torch.from_numpy(y[j].astype(np.int64))

@torch.no_grad()
def predict(model, X, y, bs=128):
    model.eval(); preds, losses = [], []
    rng = np.random.default_rng(0)
    for xb, yb in batches(X, y, bs, False, rng):
        logits = model(xb)
        losses.append(nn.functional.cross_entropy(logits, yb, reduction="sum").item())
        preds.append(logits.argmax(1).numpy())
    return np.concatenate(preds), sum(losses)/len(y)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-per-class", type=int, default=0, help="0 = all")
    args = ap.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    torch.set_num_threads(os.cpu_count() or 4)
    download("data")
    data, hashes = {}, {}
    for s in ["train", "validation", "test"]:
        data[s] = load_split("data", s, args.size)
        hashes[s] = set(data[s][2])
        print(s, data[s][0].shape, np.bincount(data[s][1]))
    overlap = {"train_test": len(hashes["train"] & hashes["test"]),
               "train_validation": len(hashes["train"] & hashes["validation"]),
               "validation_test": len(hashes["validation"] & hashes["test"])}
    print("exact-duplicate hash overlap:", overlap)
    Xtr, ytr, _ = data["train"]; Xva, yva, _ = data["validation"]; Xte, yte, _ = data["test"]
    if args.train_per_class:
        keep = np.concatenate([rng.choice(np.where(ytr==c)[0], args.train_per_class, replace=False)
                               for c in range(len(CLASSES))])
        Xtr, ytr = Xtr[keep], ytr[keep]
        print("training subset:", Xtr.shape)
    counts = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float64)
    weights = torch.tensor(len(ytr)/(len(CLASSES)*counts), dtype=torch.float32)
    model = EggCNN(len(CLASSES))
    print("parameters:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    best_f1, best_state, history = -1, None, []
    t0 = time.time()
    for ep in range(1, args.epochs+1):
        model.train(); tot, n = 0.0, 0
        for xb, yb in batches(Xtr, ytr, args.batch_size, True, rng, augment=True):
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
            tot += loss.item()*len(yb); n += len(yb)
        sched.step()
        pv, lv = predict(model, Xva, yva)
        f1 = f1_score(yva, pv, average="macro"); acc = accuracy_score(yva, pv)
        history.append({"epoch": ep, "train_loss": tot/n, "val_loss": lv,
                        "val_accuracy": acc, "val_macro_f1": f1})
        print(f"epoch {ep:02d} train_loss {tot/n:.4f} val_acc {acc:.4f} val_macroF1 {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pv, _ = predict(model, Xva, yva); pt, _ = predict(model, Xte, yte)
    names = [DISPLAY[c] for c in CLASSES]
    report = classification_report(yte, pt, target_names=names, output_dict=True, zero_division=0)
    metrics = {"dataset": "Chula-ParasiteEgg-11-derived HF parquet mirror (EricChan1122/parasite_dataset_classification)",
      "split": "provided train/validation/test (6600/2200/2200), exact-duplicate hash overlap checked",
      "hash_overlap": overlap, "image_size": args.size, "epochs": args.epochs,
      "batch_size": args.batch_size, "seed": args.seed, "train_images_used": int(len(ytr)),
      "parameters": int(sum(p.numel() for p in model.parameters())),
      "train_seconds": round(time.time()-t0, 1),
      "validation": {"accuracy": accuracy_score(yva, pv), "macro_f1": f1_score(yva, pv, average="macro")},
      "test": {"accuracy": accuracy_score(yte, pt), "macro_f1": f1_score(yte, pt, average="macro"),
               "weighted_f1": f1_score(yte, pt, average="weighted"), "per_class": report},
      "history": history}
    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w") as f: json.dump(metrics, f, indent=2)
    torch.save(best_state, "results/best_model.pt")
    # figures (SVG only for snapshot push)
    cm = confusion_matrix(yte, pt, normalize="true")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), [c.title() for c in CLASSES], rotation=45, ha="left")
    ax.set_yticks(range(len(CLASSES)), [c.title() for c in CLASSES])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Test confusion matrix (row-normalised)")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j] > 0.03: ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center", fontsize=7,
                                         color="white" if cm[i, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.85); fig.tight_layout(); fig.savefig("results/confusion_matrix.svg"); plt.close(fig)
    f1s = [report[n]["f1-score"] for n in names]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh([c.title() for c in CLASSES], f1s, color="#2a7f62"); ax.set_xlim(0, 1)
    ax.set_xlabel("Test F1"); ax.set_title("Per-class test F1")
    for i, v in enumerate(f1s): ax.text(v+0.01, i, f"{v:.3f}", va="center", fontsize=8)
    fig.tight_layout(); fig.savefig("results/per_class_f1.svg"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([h["epoch"] for h in history], [h["val_macro_f1"] for h in history], marker="o", ms=3)
    ax.plot([h["epoch"] for h in history], [h["val_accuracy"] for h in history], marker="s", ms=3)
    ax.legend(["Val macro-F1", "Val accuracy"]); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
    ax.set_title("Validation performance by epoch")
    fig.tight_layout(); fig.savefig("results/training_curve.svg"); plt.close(fig)
    print(json.dumps({"validation": metrics["validation"],
          "test_accuracy": metrics["test"]["accuracy"], "test_macro_f1": metrics["test"]["macro_f1"]}, indent=2))
    print(classification_report(yte, pt, target_names=names, zero_division=0))

if __name__ == "__main__":
    main()
