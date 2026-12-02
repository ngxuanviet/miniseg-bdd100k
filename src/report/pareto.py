"""Pareto plot: mask mAP vs throughput per (hw_profile, isa) from results/matrix.csv.
python -m src.report.pareto [--matrix results/matrix.csv] [--outdir reports/assets] [--sla 3]"""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MARK = {"torch": "o", "ort": "s", "openvino": "^", "tflite": "D"}


def pareto_front(df, x="thr_img_s", y="mask_map"):
    d = df.sort_values(x, ascending=False)
    best, idx = -1, []
    for i, r in d.iterrows():
        if r[y] > best:
            best = r[y]; idx.append(i)
    return df.loc[idx].sort_values(x)


def plot(matrix="results/matrix.csv", outdir="reports/assets", sla=3.0, min_map_label=None):
    df = pd.read_csv(matrix)
    df = df[~df.notes.fillna("").str.contains("not comparable")]  # rows run at non-eval conf
    Path(outdir).mkdir(parents=True, exist_ok=True)
    outs = []
    for (hw, isa), g in df.groupby(["hw_profile", "isa"]):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for fam, gf in g.groupby("family"):
            for _, r in gf.iterrows():
                ax.scatter(r.thr_img_s, r.mask_map, marker=MARK.get(r.runtime, "x"),
                           c="tab:blue" if fam == "yolo" else "tab:orange", s=45, alpha=.85,
                           edgecolor="k", linewidth=.4)
                ax.annotate(f"{r.model}|{r.runtime}|{r.precision}", (r.thr_img_s, r.mask_map), fontsize=6,
                            xytext=(3, 3), textcoords="offset points")
        pf = pareto_front(g)
        ax.step(pf.thr_img_s, pf.mask_map, where="post", color="k", lw=1, ls="--", label="Pareto front")
        if hw.startswith("cpu"):
            ax.axvline(sla, color="r", lw=1, label=f"SLA {sla:g} img/s")
        ax.set_xlabel("throughput (img/s, batch 1, 4 threads)"); ax.set_ylabel("mask mAP50-95")
        ax.set_title(f"{hw} / isa={isa}"); ax.grid(alpha=.3)
        ax.scatter([], [], c="tab:blue", label="yolo"); ax.scatter([], [], c="tab:orange", label="rfdetr")
        for rt, m in MARK.items():
            if rt in set(g.runtime):
                ax.scatter([], [], marker=m, c="grey", label=rt)
        ax.legend(fontsize=7, loc="best")
        p = Path(outdir) / f"pareto_{hw}_{isa}.png"
        fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); outs.append(str(p))
    return outs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="results/matrix.csv"); ap.add_argument("--outdir", default="reports/assets")
    ap.add_argument("--sla", type=float, default=3.0)
    a = ap.parse_args()
    print(plot(a.matrix, a.outdir, a.sla))
