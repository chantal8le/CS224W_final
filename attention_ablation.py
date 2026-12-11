"""Attention weights and edge-group ablations for the trained clinical-graph GAT.

Uses the saved pooled clinical model from compare_graphs.py
(runs/graph_compare/all_hospitals_clinical.pt, seed 230, test utility 0.300) and
its dev-chosen alarm threshold. No training happens here.

1. Attention. Runs the test set through the model and records, for every hour,
   how much each variable attends to each neighbor (alpha_ij, averaged over heads).
   Averages are kept separately for septic-labeled hours and other hours.

2. Edge-group ablation. Removes one physiological group of clinical edges at a
   time (circulation, respiration, kidney, liver, blood, electrolytes, shock)
   from the trained model at test time, and re-scores test at the same threshold.
   Also scores with every edge removed (self-loops only). This shows which
   relationships the trained model relies on; it is not the same as retraining
   without those edges.

Outputs in runs/attention_ablation/:
  results.json             ablation metrics and per-edge attention (septic vs. other hours)
  attention_layer1.npz     34 x 34 mean attention matrices (layer 1 and 2, septic / other)
  attention_heatmap.png    figure (if matplotlib is installed)
  ablation_bars.png        figure (if matplotlib is installed)

Usage:
  python attention_ablation.py
  python attention_ablation.py --checkpoint runs/graph_compare/all_hospitals_clinical.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import compare_graphs as cg
from dataset import N_PHYSIO, PHYSIO, StayDataset, collate, load_label_sequences, prepare
from search_gat import build_model
from train_lstm import hospital_names, print_scores

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "attention_ablation"
DEFAULT_CHECKPOINT = ROOT / "runs" / "graph_compare" / "all_hospitals_clinical.pt"
COMPARE_METRICS = ROOT / "runs" / "graph_compare" / "metrics.json"
BATCH = 32


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

def layer_attention(layer, nodes: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
    """The attention weights a DenseGAT layer uses: (..., i, j, heads), softmax over neighbors j."""
    hidden = layer.linear(nodes).view(*nodes.shape[:-1], layer.heads, layer.out_features)
    dst = (hidden * layer.score_dst).sum(-1)
    src = (hidden * layer.score_src).sum(-1)
    logits = F.leaky_relu(dst.unsqueeze(-2) + src.unsqueeze(-3), layer.negative_slope)
    mask = adjacency.view(*([1] * (logits.ndim - 3)), N_PHYSIO, N_PHYSIO, 1)
    return torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-2)


def adjacency_for(edge_index: torch.Tensor, device) -> torch.Tensor:
    """Boolean 34 x 34 adjacency matrix with self-loops for an edge_index."""
    adjacency = torch.zeros(N_PHYSIO, N_PHYSIO, dtype=torch.bool, device=device)
    adjacency.fill_diagonal_(True)
    if edge_index.numel():
        adjacency[edge_index[0].to(device), edge_index[1].to(device)] = True
    return adjacency


@torch.no_grad()
def collect_attention(model, dataset, edge_index, device) -> dict:
    """Mean attention matrices over test hours, split by label."""
    model.eval()
    adjacency = adjacency_for(edge_index, device)
    n_layers = len(model.layers)
    sums = {(l, y): torch.zeros(N_PHYSIO, N_PHYSIO, dtype=torch.float64, device=device)
            for l in range(n_layers) for y in (0, 1)}
    counts = {0: 0, 1: 0}
    lengths = np.diff(dataset.offsets)
    order = np.argsort(lengths, kind="mergesort")
    for start in range(0, len(order), BATCH):
        chosen = order[start : start + BATCH]
        x, labels, mask = collate([dataset[int(i)] for i in chosen])
        x, labels, mask = x.to(device), labels.to(device), mask.to(device)
        # Same node construction as PhysioGAT.forward.
        values = x[:, :N_PHYSIO]
        observed = x[:, N_PHYSIO : 2 * N_PHYSIO]
        since = x[:, 2 * N_PHYSIO : 3 * N_PHYSIO]
        hidden = torch.stack((values, observed, since), dim=-1).permute(0, 2, 1, 3)  # (B, T, 34, 3)
        for l, layer in enumerate(model.layers):
            weights = layer_attention(layer, hidden, adjacency).mean(-1)  # (B, T, 34, 34)
            for y in (0, 1):
                keep = mask & (labels == y)
                if keep.any():
                    sums[(l, y)] += weights[keep].double().sum(0)
            if l < n_layers - 1:
                hidden = model.activation(layer(hidden, adjacency))
        for y in (0, 1):
            counts[y] += int((mask & (labels == y)).sum())
    return {
        f"layer{l + 1}_{'septic' if y else 'other'}": (sums[(l, y)] / max(counts[y], 1)).cpu().numpy()
        for l in range(n_layers) for y in (0, 1)
    } | {"hours_septic": counts[1], "hours_other": counts[0]}


def edge_table(att: dict, layer: int) -> list[dict]:
    """Attention on each clinical edge (both directions) and on self-loops, septic vs. other hours."""
    septic, other = att[f"layer{layer}_septic"], att[f"layer{layer}_other"]
    group_of = {}
    for group, pairs in cg.CLINICAL_GROUPS.items():
        for a, b in pairs:
            group_of[(a, b)] = group_of[(b, a)] = group
    rows = []
    for (a, b), group in group_of.items():
        i, j = PHYSIO.index(a), PHYSIO.index(b)
        rows.append({
            "target": a, "source": b, "group": group,
            "septic": float(septic[i, j]), "other": float(other[i, j]),
            "difference": float(septic[i, j] - other[i, j]),
        })
    for i, name in enumerate(PHYSIO):
        rows.append({
            "target": name, "source": name, "group": "self",
            "septic": float(septic[i, i]), "other": float(other[i, i]),
            "difference": float(septic[i, i] - other[i, i]),
        })
    return sorted(rows, key=lambda r: -abs(r["difference"]))


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------

def edges_without(group: str | None) -> torch.Tensor:
    """Clinical graph with one edge group removed (or the full clinical graph if group is None)."""
    keep = {g: pairs for g, pairs in cg.CLINICAL_GROUPS.items() if g != group}
    index = {name: i for i, name in enumerate(PHYSIO)}
    src, dst = [], []
    for pairs in keep.values():
        for a, b in pairs:
            i, j = index[a], index[b]
            src += [i, j]
            dst += [j, i]
    return torch.tensor([src, dst], dtype=torch.long)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_figures(att: dict, ablation: dict) -> None:
    """Draw the attention heatmaps and the ablation bar chart into runs/attention_ablation/."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures", flush=True)
        return
    clinical = adjacency_for(cg.clinical_edges(), "cpu").numpy()
    off_diagonal = clinical & ~np.eye(N_PHYSIO, dtype=bool)
    # Colour scale from neighbor edges only; variables with no neighbors (e.g. Glucose) put all weight on themselves.
    vmax = float(np.nanmax(np.where(off_diagonal, np.maximum(att["layer1_other"], att["layer1_septic"]), np.nan)))
    diff = att["layer1_septic"] - att["layer1_other"]
    dmax = float(np.nanmax(np.abs(np.where(clinical, diff, np.nan)))) or 1e-6
    fig, axes = plt.subplots(1, 3, figsize=(22, 7.5), constrained_layout=True)
    panels = (
        (axes[0], att["layer1_other"], "Non-septic hours", "viridis", 0, vmax),
        (axes[1], att["layer1_septic"], "Septic hours (label on)", "viridis", 0, vmax),
        (axes[2], diff, "Septic minus non-septic", "RdBu_r", -dmax, dmax),
    )
    for ax, matrix, title, cmap, lo, hi in panels:
        im = ax.imshow(np.where(clinical, matrix, np.nan), cmap=cmap, vmin=lo, vmax=hi)
        ax.set_xticks(range(N_PHYSIO), PHYSIO, rotation=90, fontsize=7)
        ax.set_yticks(range(N_PHYSIO), PHYSIO, fontsize=7)
        ax.set_xlabel("attends to (neighbor j)")
        ax.set_ylabel("variable i")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.6)
    fig.suptitle("Layer-1 attention α_ij on the clinical graph (test hours, averaged over heads)")
    fig.savefig(OUT / "attention_heatmap.png", dpi=200)
    plt.close(fig)

    full = ablation["all clinical edges"]
    names = [n for n in ablation if n != "all clinical edges"]
    drops = [full["auroc"] - ablation[n]["auroc"] for n in names]
    order = np.argsort(drops)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.barh([names[i] for i in order][::-1], [drops[i] for i in order][::-1], color="#4C72B0")
    ax.set_xlabel("drop in test AUROC when removed (higher = model relies on it more)")
    ax.set_title("Which clinical edge groups does the trained GAT rely on?")
    fig.savefig(OUT / "ablation_bars.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Load the clinical GAT checkpoint, record attention in septic vs other hours, and score each edge-group removal."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--threshold", type=float, default=None, help="default: the dev threshold saved by compare_graphs.py")
    args = parser.parse_args()

    prepare()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(saved["config"])
    model.load_state_dict(saved["state_dict"])
    model.to(device).eval()
    threshold = args.threshold
    if threshold is None:
        threshold = json.loads(COMPARE_METRICS.read_text())["results"]["all_hospitals"]["clinical"]["threshold"]
    print(f"device {device}  checkpoint {args.checkpoint.name}  threshold {threshold}", flush=True)

    test = StayDataset("test")
    labels = load_label_sequences("test")
    names = hospital_names("test")
    OUT.mkdir(parents=True, exist_ok=True)

    # 2. Ablation (run first; it also checks the checkpoint reproduces the saved score).
    settings = {"all clinical edges": None} | {f"without {g}": g for g in cg.CLINICAL_GROUPS} | {"no edges (self-loops only)": "ALL"}
    ablation = {}
    for label, group in settings.items():
        edges = torch.zeros(2, 0, dtype=torch.long) if group == "ALL" else edges_without(group)
        overall, sites = cg.score(model, test, labels, names, threshold, edges, device)
        overall["undirected_edges"] = int(edges.shape[1] // 2)
        ablation[label] = overall | {"hospitals": sites}
        print_scores(f"{label} ({overall['undirected_edges']} edges)", overall, sites)

    # 1. Attention.
    print("\ncollecting attention weights on test hours", flush=True)
    att = collect_attention(model, test, cg.clinical_edges(), device)
    np.savez(OUT / "attention_layer1.npz", **{k: v for k, v in att.items() if isinstance(v, np.ndarray)}, variables=np.array(PHYSIO))
    table1 = edge_table(att, 1)
    print("\nlayer-1 edges whose attention changes most in septic hours", flush=True)
    for row in table1[:15]:
        print(f"  {row['target']:>16} <- {row['source']:<16} {row['group']:<12} "
              f"other {row['other']:.3f}  septic {row['septic']:.3f}  diff {row['difference']:+.3f}", flush=True)

    results = {
        "checkpoint": str(args.checkpoint),
        "threshold": threshold,
        "ablation": ablation,
        "attention": {
            "hours_septic": att["hours_septic"],
            "hours_other": att["hours_other"],
            "layer1_edges": table1,
            "layer2_edges": edge_table(att, 2),
        },
        "note": "Ablation removes edges from the trained model at test time; attention is averaged over heads.",
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    make_figures(att, ablation)

    print("\nablation summary (test)", flush=True)
    base = ablation["all clinical edges"]
    for label, row in ablation.items():
        print(f"  {label:32} edges {row['undirected_edges']:3d}  utility {row['utility']:.4f} ({row['utility'] - base['utility']:+.4f})  "
              f"AUROC {row['auroc']:.4f} ({row['auroc'] - base['auroc']:+.4f})", flush=True)
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
