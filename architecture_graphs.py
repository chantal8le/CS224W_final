"""GCN and GraphSAGE on the same graphs as the GAT.

Same data, node features, pooling, prediction head, training loop, threshold
selection, and hyperparameters as compare_graphs_seeds.py. Only the message
passing layer changes:

  GCN        h_i' = sum_j  Â_ij W h_j,   Â = D^-1/2 (A + I) D^-1/2   (Kipf & Welling)
             every neighbor gets a fixed weight set by node degrees.
  GraphSAGE  h_i' = W_self h_i + W_neigh mean_{j in N(i)} h_j        (Hamilton et al.)
             the node keeps its own transform; neighbors are averaged.
  (GAT       h_i' = sum_j alpha_ij W h_j, with learned attention alpha_ij.)

Widths match the GAT: first layer 3 -> 256 (the GAT's 4 heads x 64), second 256 -> 64.
The hyperparameters were tuned for the GAT and are not retuned here.

The "self" graph is skipped by default: with no edges, GCN, GraphSAGE, and GAT all
reduce to the same per-variable network, which runs/graph_compare_seeds already covers.

Results go to runs/graph_arch/metrics.json after every run; rerunning skips saved runs.

Usage:
  python architecture_graphs.py                                # gcn + sage, clinical/correlation/hybrid, seeds 230-232
  python architecture_graphs.py --seeds 230                    # one seed (6 runs)
  python architecture_graphs.py --archs gcn --graphs clinical
  python architecture_graphs.py --summary
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn

import compare_graphs as cg
import compare_graphs_seeds as cgs
from dataset import N_PHYSIO, StayDataset, load_label_sequences, prepare
from search_gat import activation_module
from train_lstm import hospital_names, print_scores

RUN = Path(__file__).resolve().parent / "runs" / "graph_arch"
METRICS = RUN / "metrics.json"
DEFAULT_SEEDS = [230, 231, 232]
DEFAULT_GRAPHS = ["clinical", "correlation", "hybrid"]
ARCHS = ["gcn", "sage"]


class DenseGCN(nn.Module):
    """GCN layer for one fixed 34-node graph (adjacency includes self-loops)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, nodes: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        a = adjacency.float()                          # A + I (self-loops already on the diagonal)
        inv_sqrt = a.sum(-1).rsqrt()                   # D^-1/2
        norm = inv_sqrt[:, None] * a * inv_sqrt[None, :]
        return torch.einsum("ij,...jd->...id", norm, self.linear(nodes)) + self.bias


class DenseSAGE(nn.Module):
    """GraphSAGE layer with mean aggregation over neighbors (self excluded)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.self_linear = nn.Linear(in_features, out_features)
        self.neigh_linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, nodes: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        a = adjacency.float() * (1 - torch.eye(N_PHYSIO, device=adjacency.device))
        degree = a.sum(-1, keepdim=True).clamp(min=1)  # nodes with no neighbors get a zero message
        neighbor_mean = torch.einsum("ij,...jd->...id", a / degree, nodes)
        return self.self_linear(nodes) + self.neigh_linear(neighbor_mean)


class PhysioGraphNet(nn.Module):
    """Same shell as PhysioGAT (node features, mean pooling, context head); swappable layers."""

    def __init__(self, arch: str, config: dict, static: int = 7):
        super().__init__()
        layer = {"gcn": DenseGCN, "sage": DenseSAGE}[arch]
        width = config["hidden"] * config["heads"]     # 256, the GAT's concatenated width
        self.layers = nn.ModuleList([layer(3, width), layer(width, config["hidden"])])
        self.activation = activation_module(config)
        self.dropout = nn.Dropout(config["dropout"])
        self.head = nn.Linear(config["hidden"] + static, 1)
        self.pool = config["pool"]

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        values = x[:, :N_PHYSIO]
        observed = x[:, N_PHYSIO : 2 * N_PHYSIO]
        since = x[:, 2 * N_PHYSIO : 3 * N_PHYSIO]
        context = x[:, 3 * N_PHYSIO :].transpose(1, 2)
        nodes = torch.stack((values, observed, since), dim=-1).permute(0, 2, 1, 3)  # (batch, time, 34, 3)
        adjacency = x.new_zeros(N_PHYSIO, N_PHYSIO, dtype=torch.bool)
        adjacency.fill_diagonal_(True)
        if edge_index.numel():
            edges = edge_index.to(x.device)
            adjacency[edges[0], edges[1]] = True
        hidden = self.dropout(self.activation(self.layers[0](nodes, adjacency)))
        hidden = self.layers[1](hidden, adjacency)
        pooled = hidden.mean(dim=2) if self.pool == "mean" else hidden.max(dim=2).values
        return self.head(torch.cat((pooled, context), dim=-1)).squeeze(-1)


def main() -> None:
    """Train GCN and/or GraphSAGE on the chosen graphs and seeds, saving to runs/graph_arch/."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archs", nargs="+", choices=ARCHS, default=ARCHS)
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

    # Score in smaller batches to keep GPU memory low on long stays.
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
            "layers": "gcn: D^-1/2 (A+I) D^-1/2 X W; sage: W_self x_i + W_neigh mean_j x_j; widths 3->256->64",
            "edge_counts": {name: len(cgs.undirected_pairs(e)) for name, e in all_graphs.items()},
            "compare_with": "runs/graph_compare_seeds/metrics.json (GAT, same seeds and graphs)",
        }
    )

    total = len(args.seeds) * len(args.archs) * len(regimes) * len(graphs)
    done = 0
    for seed in args.seeds:
        for arch in args.archs:
            # compare_graphs.train_one builds its model with build_model(CONFIG); swap in this architecture.
            cg.build_model = lambda config, arch=arch: PhysioGraphNet(arch, config)
            for regime, (train_set, dev_set, dev_labels, pos_weight_value) in regimes.items():
                key = f"{arch}/{regime}"
                for name, edges in graphs.items():
                    done += 1
                    if str(seed) in payload["results"].get(key, {}).get(name, {}):
                        print(f"[{done}/{total}] skip {key}/{name} seed {seed} (already saved)", flush=True)
                        continue
                    start = time.time()
                    cg.SEED = seed
                    trained = cg.train_one(
                        f"[{done}/{total}] {key}/{name} seed {seed}",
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
                        print_scores(f"{key}/{name} seed {seed} {split}", overall, sites)
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    record["minutes"] = round((time.time() - start) / 60, 2)
                    payload["results"].setdefault(key, {}).setdefault(name, {})[str(seed)] = record
                    payload["summary"] = cgs.summarize(payload)
                    cgs.save(payload)
                    print(f"  saved ({record['minutes']} min)", flush=True)

    cgs.print_summary(cgs.summarize(payload))
    print(f"\nwrote {METRICS}", flush=True)


if __name__ == "__main__":
    main()
