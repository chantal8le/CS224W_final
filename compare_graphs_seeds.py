"""Compare all five graphs with one fixed GAT, over several seeds.

This extends compare_graphs.py (same GAT config, same data, same two regimes)
with two more graphs and a loop over seeds:

  self            no edges between variables (self-loops only)
  clinical        47 hand-built physiological edges
  correlation     91 edges, |r| >= 0.15 on training values
  hybrid          union of clinical and correlation edges
  fully_connected every pair of the 34 variables (561 edges)

Each graph is trained on all hospitals ("all_hospitals") and on hospital A
alone ("train_A"), exactly as in compare_graphs.py. Epoch and alarm threshold
are chosen on dev, then dev and test are scored once.

Results are written to runs/graph_compare_seeds/metrics.json after every run.
If the script is stopped, running it again skips the runs that are already in
that file, so it can be resumed.

Usage:
  python compare_graphs_seeds.py                       # all graphs, seeds 230-234
  python compare_graphs_seeds.py --seeds 230 231 232   # fewer seeds
  python compare_graphs_seeds.py --graphs hybrid fully_connected
  python compare_graphs_seeds.py --regimes all_hospitals
  python compare_graphs_seeds.py --summary             # only print mean +/- std
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import compare_graphs as cg
from dataset import PHYSIO, StayDataset, load_label_sequences, prepare
from train_gat import correlation_matrix, edges_for
from train_lstm import hospital_names, print_scores

RUN = Path(__file__).resolve().parent / "runs" / "graph_compare_seeds"
METRICS = RUN / "metrics.json"
DEFAULT_SEEDS = [230, 231, 232, 233, 234]
GRAPH_NAMES = ["self", "clinical", "correlation", "hybrid", "fully_connected"]
REGIME_NAMES = ["all_hospitals", "train_A"]


def undirected_pairs(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    """Turn a two-row edge list into a set of (smaller, larger) node pairs."""
    pairs = set()
    for i, j in edge_index.t().tolist():
        if i != j:
            pairs.add((min(i, j), max(i, j)))
    return pairs


def edges_from_pairs(pairs: set[tuple[int, int]]) -> torch.Tensor:
    """Build a two-row edge list with both directions of every pair."""
    if not pairs:
        return torch.zeros(2, 0, dtype=torch.long)
    ordered = sorted(pairs)
    src = [i for i, _ in ordered] + [j for _, j in ordered]
    dst = [j for _, j in ordered] + [i for i, _ in ordered]
    return torch.tensor([src, dst], dtype=torch.long)


def build_graphs() -> dict[str, torch.Tensor]:
    """Build all five graphs: self-loops only, clinical, correlation, hybrid (union), fully connected."""
    corr, _support = correlation_matrix()
    correlation = edges_for(corr, 0.15)
    n_corr = len(undirected_pairs(correlation))
    if n_corr != 91:
        raise RuntimeError(f"correlation graph has {n_corr} edges, expected 91")
    clinical = cg.clinical_edges()
    n = len(PHYSIO)
    every_pair = {(i, j) for i in range(n) for j in range(i + 1, n)}
    return {
        "self": torch.zeros(2, 0, dtype=torch.long),
        "clinical": clinical,
        "correlation": correlation,
        "hybrid": edges_from_pairs(undirected_pairs(clinical) | undirected_pairs(correlation)),
        "fully_connected": edges_from_pairs(every_pair),
    }


def load_results() -> dict:
    """Load saved results so finished runs can be skipped."""
    if METRICS.exists():
        return json.loads(METRICS.read_text(encoding="utf-8"))
    return {}


def save(payload: dict) -> None:
    """Write results atomically (temporary file, then rename) so a crash never leaves a half-written file."""
    RUN.mkdir(parents=True, exist_ok=True)
    tmp = METRICS.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(METRICS)


def summarize(payload: dict) -> dict:
    """Mean and sample std over seeds for the headline numbers."""
    summary = {}
    for regime, graphs in payload.get("results", {}).items():
        summary[regime] = {}
        for graph, seeds in graphs.items():
            rows = list(seeds.values())
            metrics = {
                "dev_utility": [r["splits"]["dev"]["utility"] for r in rows],
                "test_utility": [r["splits"]["test"]["utility"] for r in rows],
                "test_A_utility": [r["hospitals"]["test"]["A"]["utility"] for r in rows],
                "test_B_utility": [r["hospitals"]["test"]["B"]["utility"] for r in rows],
                "test_auroc": [r["splits"]["test"]["auroc"] for r in rows],
                "test_auprc": [r["splits"]["test"]["auprc"] for r in rows],
                "test_B_auroc": [r["hospitals"]["test"]["B"]["auroc"] for r in rows],
            }
            summary[regime][graph] = {"n_seeds": len(rows)}
            for key, values in metrics.items():
                arr = np.array([v for v in values if v is not None], dtype=float)
                summary[regime][graph][key] = {
                    "mean": float(arr.mean()) if arr.size else None,
                    "std": float(arr.std(ddof=1)) if arr.size > 1 else None,
                }
    return summary


def print_summary(summary: dict) -> None:
    """Print the mean ± std table produced by summarize()."""
    def fmt(cell):
        """Format one summary cell as 'mean±std'."""
        if cell["mean"] is None:
            return "   n/a      "
        std = f"{cell['std']:.3f}" if cell["std"] is not None else "  -  "
        return f"{cell['mean']:.3f}±{std}"

    for regime, graphs in summary.items():
        print(f"\n{regime}")
        print(f"  {'graph':16} seeds  {'test U':12} {'test A U':12} {'test B U':12} {'test AUROC':12} {'B AUROC':12}")
        for graph, row in graphs.items():
            print(
                f"  {graph:16} {row['n_seeds']:5}  {fmt(row['test_utility'])} {fmt(row['test_A_utility'])} "
                f"{fmt(row['test_B_utility'])} {fmt(row['test_auroc'])} {fmt(row['test_B_auroc'])}",
                flush=True,
            )


def main() -> None:
    """Run every (seed, regime, graph) combination not already saved, or just print the summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--graphs", nargs="+", choices=GRAPH_NAMES, default=GRAPH_NAMES)
    parser.add_argument("--regimes", nargs="+", choices=REGIME_NAMES, default=REGIME_NAMES)
    parser.add_argument("--save-checkpoints", action="store_true", help="save a .pt file per run")
    parser.add_argument("--summary", action="store_true", help="only print the summary of saved results")
    args = parser.parse_args()

    payload = load_results()
    if args.summary:
        print_summary(summarize(payload))
        return

    torch.set_float32_matmul_precision("high")
    meta = prepare()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)

    all_graphs = build_graphs()
    graphs = {name: all_graphs[name] for name in args.graphs}
    edge_counts = {name: len(undirected_pairs(e)) for name, e in all_graphs.items()}
    print("graphs " + " ".join(f"{k}={v}" for k, v in edge_counts.items()), flush=True)

    # Same data and regimes as compare_graphs.py.
    full = {split: StayDataset(split) for split in ("train", "dev", "test")}
    labels = {split: load_label_sequences(split) for split in ("train", "dev", "test")}
    names = {split: hospital_names(split) for split in ("train", "dev", "test")}
    train_a = cg.hospital_indices("train", "A")
    dev_a = cg.hospital_indices("dev", "A")
    regimes_all = {
        "all_hospitals": (full["train"], full["dev"], labels["dev"], float(meta["pos_weight"])),
        "train_A": (
            cg.IndexedStayDataset("train", train_a),
            cg.IndexedStayDataset("dev", dev_a),
            cg.subset_labels("dev", dev_a),
            cg.positive_weight(cg.subset_labels("train", train_a)),
        ),
    }
    regimes = {name: regimes_all[name] for name in args.regimes}

    payload.setdefault("results", {})
    payload.update(
        {
            "config": cg.CONFIG,
            "epochs": cg.EPOCHS,
            "edge_counts": edge_counts,
            "checkpoint": "epoch with the highest dev utility",
            "self_loops": "PhysioGAT always keeps a self-loop on each variable",
            "hybrid": "union of clinical and correlation (|r| >= 0.15) edges",
        }
    )

    total = len(args.seeds) * len(regimes) * len(graphs)
    done = 0
    # Seeds are the outer loop, so every graph gets its first seed before any graph gets a second.
    for seed in args.seeds:
        for regime, (train_set, dev_set, dev_labels, pos_weight_value) in regimes.items():
            for name, edges in graphs.items():
                done += 1
                key = str(seed)
                if key in payload["results"].get(regime, {}).get(name, {}):
                    print(f"[{done}/{total}] skip {regime}/{name} seed {seed} (already saved)", flush=True)
                    continue
                start = time.time()
                # compare_graphs.train_one reads the module-level SEED for set_seed and the batch order.
                cg.SEED = seed
                trained = cg.train_one(
                    f"[{done}/{total}] {regime}/{name} seed {seed}",
                    edges, train_set, dev_set, dev_labels, pos_weight_value, device,
                )
                model = trained.pop("model")
                record = dict(trained)
                record["seed"] = seed
                record["splits"] = {}
                record["hospitals"] = {}
                for split in ("dev", "test"):
                    overall, sites = cg.score(
                        model, full[split], labels[split], names[split], record["threshold"], edges, device
                    )
                    record["splits"][split] = overall
                    record["hospitals"][split] = sites
                    print_scores(f"{regime}/{name} seed {seed} {split}", overall, sites)
                if args.save_checkpoints:
                    RUN.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": cg.CONFIG},
                        RUN / f"{regime}_{name}_seed{seed}.pt",
                    )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                record["minutes"] = round((time.time() - start) / 60, 2)
                payload["results"].setdefault(regime, {}).setdefault(name, {})[key] = record
                payload["summary"] = summarize(payload)
                save(payload)
                print(f"  saved ({record['minutes']} min)", flush=True)

    print_summary(payload["summary"] if "summary" in payload else summarize(payload))
    print(f"\nwrote {METRICS}", flush=True)


if __name__ == "__main__":
    main()
