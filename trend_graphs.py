"""GAT with 24-hour trend features on every node.

The base PhysioGAT gives each variable-node three features: current value,
observed-this-hour mask, and hours since last measured. This adds five trend
features per node, computed from the (forward-filled, standardized) value
series using only the current and past hours:

  change6   value now minus value 6 hours ago
  change24  value now minus value 24 hours ago
  mean24    mean over the last 24 hours
  min24     minimum over the last 24 hours
  max24     maximum over the last 24 hours

Hours before ICU admission are treated as equal to the first hour, so early in
a stay the changes are 0 and the window statistics use what is available.

The trends are computed inside the model from the existing feature tensor, so
no new data files are written. Everything else (GAT config, data, training
loop, threshold selection) is the same as compare_graphs_seeds.py, so results
are directly comparable to runs/graph_compare_seeds with the same seeds.

Results go to runs/graph_trend/metrics.json after every run; rerunning skips saved runs.

Usage:
  python trend_graphs.py                                   # self, clinical, hybrid; pooled; seeds 230-232
  python trend_graphs.py --graphs self clinical correlation hybrid fully_connected
  python trend_graphs.py --regimes all_hospitals train_A
  python trend_graphs.py --seeds 230
  python trend_graphs.py --summary
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import compare_graphs as cg
import compare_graphs_seeds as cgs
from dataset import N_PHYSIO, StayDataset, load_label_sequences, prepare
from model import PhysioGAT
from search_gat import activation_module
from train_lstm import hospital_names, print_scores

RUN = Path(__file__).resolve().parent / "runs" / "graph_trend"
METRICS = RUN / "metrics.json"
DEFAULT_SEEDS = [230, 231, 232]
DEFAULT_GRAPHS = ["self", "clinical", "hybrid"]
WINDOW = 24
N_NODE_FEATURES = 8


def trend_features(values: torch.Tensor) -> torch.Tensor:
    """values: (batch, 34, time) -> (batch, 34, time, 5), using only past and current hours."""
    first = values[..., :1]
    padded = torch.cat([first.expand(*values.shape[:-1], WINDOW - 1), values], dim=-1)  # left pad with first hour
    windows = padded.unfold(-1, WINDOW, 1)  # (batch, 34, time, 24); last entry is the current hour
    change6 = windows[..., -1] - windows[..., -7]
    change24 = windows[..., -1] - windows[..., 0]
    return torch.stack(
        (change6, change24, windows.mean(-1), windows.min(-1).values, windows.max(-1).values), dim=-1
    )


class TrendGAT(PhysioGAT):
    """PhysioGAT whose nodes carry 3 base features plus 5 trend features."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Rebuild the first attention layer for 8 input features instead of 3.
        first = self.layers[0]
        self.layers[0] = type(first)(
            N_NODE_FEATURES, first.out_features, first.heads, first.dropout, first.concat, first.negative_slope
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        values = x[:, :N_PHYSIO]
        observed = x[:, N_PHYSIO : 2 * N_PHYSIO]
        since = x[:, 2 * N_PHYSIO : 3 * N_PHYSIO]
        context = x[:, 3 * N_PHYSIO :].transpose(1, 2)
        base = torch.stack((values, observed, since), dim=-1)  # (batch, 34, time, 3)
        nodes = torch.cat((base, trend_features(values)), dim=-1).permute(0, 2, 1, 3)  # (batch, time, 34, 8)
        adjacency = x.new_zeros(N_PHYSIO, N_PHYSIO, dtype=torch.bool)
        adjacency.fill_diagonal_(True)
        if edge_index.numel():
            edges = edge_index.to(x.device)
            adjacency[edges[0], edges[1]] = True
        hidden = nodes
        for layer in self.layers[:-1]:
            hidden = self.dropout(self.activation(layer(hidden, adjacency)))
        hidden = self.layers[-1](hidden, adjacency)
        pooled = hidden.mean(dim=2) if self.pool == "mean" else hidden.max(dim=2).values
        return self.head(torch.cat((pooled, context), dim=-1)).squeeze(-1)


def build_trend_model(config: dict) -> TrendGAT:
    """Build a TrendGAT with the same hyperparameters as the main GAT."""
    return TrendGAT(
        hidden=config["hidden"],
        heads=config["heads"],
        dropout=config["dropout"],
        n_layers=config["n_layers"],
        activation=activation_module(config),
        negative_slope=config["negative_slope"],
        pool=config["pool"],
    )


def main() -> None:
    """Train the trend-feature GAT on the chosen graphs and seeds, saving to runs/graph_trend/."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--graphs", nargs="+", choices=cgs.GRAPH_NAMES, default=DEFAULT_GRAPHS)
    parser.add_argument("--regimes", nargs="+", choices=cgs.REGIME_NAMES, default=["all_hospitals"])
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    # Reuse the seed script's saving and summary code, pointed at a separate results folder.
    cgs.RUN = RUN
    cgs.METRICS = METRICS
    payload = cgs.load_results()
    if args.summary:
        cgs.print_summary(cgs.summarize(payload))
        return

    # compare_graphs.train_one builds its model with build_model(CONFIG); swap in the trend model.
    cg.build_model = build_trend_model
    # Trend features use more GPU memory; score in smaller batches than compare_graphs (128)
    # so long stays do not run out of memory.
    _predict = cg.predict_ordered
    cg.predict_ordered = lambda model, dataset, batch_size, edge_index, device: _predict(
        model, dataset, min(batch_size, 32), edge_index, device
    )

    torch.set_float32_matmul_precision("high")
    meta = prepare()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    all_graphs = cgs.build_graphs()
    graphs = {name: all_graphs[name] for name in args.graphs}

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
            "node_features": ["value", "observed", "hours_since", "change6", "change24", "mean24", "min24", "max24"],
            "edge_counts": {name: len(cgs.undirected_pairs(e)) for name, e in all_graphs.items()},
            "compare_with": "runs/graph_compare_seeds/metrics.json (same seeds, 3 node features)",
        }
    )

    total = len(args.seeds) * len(regimes) * len(graphs)
    done = 0
    for seed in args.seeds:
        for regime, (train_set, dev_set, dev_labels, pos_weight_value) in regimes.items():
            for name, edges in graphs.items():
                done += 1
                if str(seed) in payload["results"].get(regime, {}).get(name, {}):
                    print(f"[{done}/{total}] skip {regime}/{name} seed {seed} (already saved)", flush=True)
                    continue
                start = time.time()
                cg.SEED = seed
                trained = cg.train_one(
                    f"[{done}/{total}] trend {regime}/{name} seed {seed}",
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
                    print_scores(f"trend {regime}/{name} seed {seed} {split}", overall, sites)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                record["minutes"] = round((time.time() - start) / 60, 2)
                payload["results"].setdefault(regime, {}).setdefault(name, {})[str(seed)] = record
                payload["summary"] = cgs.summarize(payload)
                cgs.save(payload)
                print(f"  saved ({record['minutes']} min)", flush=True)

    cgs.print_summary(cgs.summarize(payload))
    print(f"\nwrote {METRICS}", flush=True)


if __name__ == "__main__":
    main()
