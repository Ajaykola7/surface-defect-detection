"""Compare the detectors on the same test images: python3 run_study.py [--seeds 3]"""
import argparse
import json
import pathlib

import numpy as np

from surface.data import KINDS, batch
from surface.detectors import Contrast, NormalTexture, SmallCNN
from surface.metrics import auroc, hit, threshold

HERE = pathlib.Path(__file__).parent
LIMIT = 0.01                            # accept rejecting 1% of good parts


def train_cnn(kinds, labelled, seed):
    rng = np.random.default_rng(1000 + 17 * seed + labelled)
    bad, masks = batch(rng, labelled, kinds)
    good, empty = batch(rng, labelled)
    return SmallCNN(seed).fit(np.concatenate([bad, good]), np.concatenate([masks, empty]))


def evaluate(detector, test):
    limit = threshold(detector.score(test["aside"]), LIMIT)
    good = detector.score(test["good"])
    out = {"false_rejects": float((good > limit).mean())}
    for k in KINDS:
        images, masks = test[k]
        s = detector.score(images)
        heat = detector.heat(images)
        out[k] = {"auroc": auroc(good, s), "caught": float((s > limit).mean()),
                  "located": float(np.mean([hit(h, m) for h, m in zip(heat, masks)]))}
    return out


def average(runs):
    out = {"false_rejects": float(np.mean([r["false_rejects"] for r in runs]))}
    for k in KINDS:
        out[k] = {m: float(np.mean([r[k][m] for r in runs])) for m in ("auroc", "caught", "located")}
        out[k]["caught_range"] = [min(r[k]["caught"] for r in runs), max(r[k]["caught"] for r in runs)]
    return out


def figure(path, normal, cnn, unseen, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(5)
    fig = plt.figure(figsize=(14, 5.2))
    grid = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 0.25, 1.5, 1.5], wspace=0.06, hspace=0.12)
    for i, k in enumerate(KINDS):
        images, _ = batch(rng, 1, (k,))
        a = fig.add_subplot(grid[0, i])
        a.imshow(images[0], cmap="gray", vmin=60, vmax=200)
        a.set_title(k)
        b = fig.add_subplot(grid[1, i])
        b.imshow(np.sqrt(normal.heat(images)[0]), cmap="inferno", vmin=3, vmax=14)
        for q in (a, b):
            q.set_xticks([])
            q.set_yticks([])
        if i == 0:
            a.set_ylabel("image")
            b.set_ylabel("unusual for good material")
    ax = fig.add_subplot(grid[:, 5:])
    x = np.arange(len(KINDS))
    bars = [("contrast rule", [results["Contrast rule"][k]["caught"] for k in KINDS], "#cccccc"),
            ("learned from good parts only", [results["Learned from good parts only"][k]["caught"] for k in KINDS], "#1f77b4"),
            ("CNN, trained on this defect too", [cnn[k]["caught"] for k in KINDS], "#43a047"),
            ("CNN, never shown this defect", [unseen[k][k]["caught"] for k in KINDS], "#ff7a00")]
    for j, (name, v, colour) in enumerate(bars):
        ax.bar(x + 0.2 * (j - 1.5), 100 * np.array(v), 0.19, color=colour, label=name)
    ax.set_xticks(x, KINDS)
    ax.set_ylim(0, 135)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Defects caught, %, at 1% false rejects")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", columnspacing=1.0)
    fig.savefig(path, dpi=110, bbox_inches="tight", metadata={"Software": None})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    seeds = range(ap.parse_args().seeds)
    rng = np.random.default_rng(7)
    test = {"aside": batch(rng, 1000)[0], "good": batch(rng, 1000)[0], **{k: batch(rng, 200, (k,)) for k in KINDS}}
    normal = NormalTexture().fit(batch(np.random.default_rng(1), 200)[0])
    results = {d.name: evaluate(d, test) for d in (Contrast(), normal)}
    by_labels = {n: average([evaluate(train_cnn(KINDS, n, s), test) for s in seeds]) for n in (8, 20, 40, 160)}
    unseen = {k: average([evaluate(train_cnn(tuple(j for j in KINDS if j != k), 160, s), test) for s in seeds]) for k in KINDS}
    rows = {**results, "CNN, 160 labelled defects of all four kinds": by_labels[160]}
    out = ["| Detector | " + " | ".join(KINDS) + " | False rejects |", "|---" * (len(KINDS) + 2) + "|"]
    out += [f"| {n} | " + " | ".join(f"{r[k]['caught']:.0%}" for k in KINDS) + f" | {r['false_rejects']:.1%} |" for n, r in rows.items()]
    out.append("| CNN, 160 labelled defects, **this kind left out** | " + " | ".join(f"{unseen[k][k]['caught']:.0%} ({unseen[k][k]['caught_range'][0]:.0%} to {unseen[k][k]['caught_range'][1]:.0%})" for k in KINDS) + " | " + f"{np.mean([u['false_rejects'] for u in unseen.values()]):.1%} |")
    out += ["", "| AUROC | " + " | ".join(KINDS) + " |", "|---" * (len(KINDS) + 1) + "|"]
    out += [f"| {n} | " + " | ".join(f"{r[k]['auroc']:.3f}" for k in KINDS) + " |" for n, r in rows.items()]
    out += ["", "| Labelled defects for the CNN | " + " | ".join(KINDS) + " | False rejects |", "|---" * (len(KINDS) + 2) + "|"]
    out += [f"| {n} | " + " | ".join(f"{r[k]['caught']:.0%}" for k in KINDS) + f" | {r['false_rejects']:.1%} |" for n, r in by_labels.items()]
    out += ["", "| Hottest spot is on the defect | " + " | ".join(KINDS) + " |", "|---" * (len(KINDS) + 1) + "|"]
    out += [f"| {n} | " + " | ".join(f"{r[k]['located']:.0%}" for k in KINDS) + " |" for n, r in rows.items()]
    text = "\n".join(out)
    print(text)
    for d in ("results", "docs"):
        (HERE / d).mkdir(exist_ok=True)
    (HERE / "results" / "study.md").write_text(text + "\n")
    (HERE / "results" / "study.json").write_text(json.dumps({"detectors": results, "cnn_by_labels": by_labels, "cnn_left_out": unseen}, indent=1) + "\n")
    figure(HERE / "docs" / "defects.png", normal, by_labels[160], unseen, results)


if __name__ == "__main__":
    main()
