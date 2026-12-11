"""Source-only hospital transfer for the GAT graphs (A -> B and B -> A).

In compare_graphs.py, the "train_A" runs still used normalization statistics,
imputation medians, and correlation edges fit on training patients from BOTH
hospitals. Here everything is fit on the source hospital alone:

  * mean / std / median used for scaling and imputation  -> source train patients
  * age and admission-time scaling                       -> source train patients
  * positive class weight                                -> source train patients
  * correlation edges (|r| >= 0.15, >= 500 joint obs.)    -> source train patients
  * epoch and alarm threshold                            -> source dev patients

The target hospital is never seen until its test patients are scored once.
The GAT config, clinical edges, and training loop are the same as compare_graphs.py.

Graphs: self, clinical, correlation, hybrid (clinical + correlation), fully_connected.
The correlation and hybrid graphs are rebuilt per source hospital, so their edge
counts differ from the pooled 91 / 112.

Features for each source are cached in data/processed_source_A and
data/processed_source_B (about 400 MB each). Results go to
runs/graph_source_only/metrics.json after every run; rerunning skips saved runs.

Usage:
  python source_only_graphs.py                        # both directions, 5 graphs, seeds 230-232
  python source_only_graphs.py --sources A            # A -> B only
  python source_only_graphs.py --seeds 230            # one seed
  python source_only_graphs.py --graphs self clinical correlation
  python source_only_graphs.py --summary              # print mean +/- std of saved runs
  python source_only_graphs.py --arch sage            # GraphSAGE instead of GAT (clinical, correlation, hybrid)
  python source_only_graphs.py --arch sage --summary
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import compare_graphs as cg
from compare_graphs_seeds import edges_from_pairs, undirected_pairs
from dataset import (
    DATA,
    N_FEATURES,
    N_PHYSIO,
    PHYSIO,
    manifest_rows,
    read_stay,
    stay_path,
    transform_stay,
)
from train_gat import edges_for
from train_lstm import print_scores

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "graph_source_only"
METRICS = RUN / "metrics.json"
FEATURE_VERSION = 1
MIN_PAIRS = 500
CORR_THRESHOLD = 0.15
DEFAULT_SEEDS = [230, 231, 232]
GRAPH_NAMES = ["self", "clinical", "correlation", "hybrid", "fully_connected"]
OTHER = {"A": "B", "B": "A"}


# ---------------------------------------------------------------------------
# Features fit on one hospital
# ---------------------------------------------------------------------------

def source_dir(source: str) -> Path:
    """Folder for features preprocessed with statistics from one source hospital only."""
    return DATA / f"processed_source_{source}"


def fit_stats(rows: list[dict]) -> tuple[dict, list[int]]:
    """dataset._fit_stats, but a variable never measured at the source hospital is allowed.

    Example: hospital A never records EtCO2. Such a variable gets mean 0, std 1, median 0,
    and is also hidden at the target hospital (see `hide`), because a source-only model
    has never seen it.
    """
    chunks = [[] for _ in range(N_PHYSIO)]
    ages, hosps = [], []
    n_pos = n_hours = 0
    for i, row in enumerate(rows, start=1):
        raw = read_stay(stay_path("train", row))
        phys = raw[:, :N_PHYSIO]
        observed = np.isfinite(phys)
        for j in range(N_PHYSIO):
            if observed[:, j].any():
                chunks[j].append(phys[observed[:, j], j])
        if np.isfinite(raw[0, N_PHYSIO]):
            ages.append(float(raw[0, N_PHYSIO]))
        if np.isfinite(raw[0, N_PHYSIO + 4]):
            hosps.append(float(raw[0, N_PHYSIO + 4]))
        n_pos += int(np.sum(raw[:, -1] == 1))
        n_hours += int(raw.shape[0])
        if i % 5000 == 0:
            print(f"  fit stats {i}/{len(rows)}", flush=True)
    mean = np.zeros(N_PHYSIO, dtype=np.float32)
    std = np.ones(N_PHYSIO, dtype=np.float32)
    median = np.zeros(N_PHYSIO, dtype=np.float32)
    unobserved = []
    for j in range(N_PHYSIO):
        if not chunks[j]:
            unobserved.append(j)
            continue
        values = np.concatenate(chunks[j]).astype(np.float64, copy=False)
        mean[j] = float(values.mean())
        deviation = float(values.std())
        std[j] = deviation if deviation > 1e-6 else 1.0
        median[j] = float(np.median(values))
    ages = np.asarray(ages, dtype=np.float64)
    hosps = np.asarray(hosps, dtype=np.float64)
    n_neg = n_hours - n_pos
    stats = {
        "mean": mean, "std": std, "median": median,
        "age_mean": float(ages.mean()), "age_std": float(ages.std()) or 1.0,
        "hosp_mean": float(hosps.mean()), "hosp_std": float(hosps.std()) or 1.0,
        "n_pos": n_pos, "n_neg": n_neg, "pos_weight": n_neg / n_pos,
    }
    return stats, unobserved


def hide(x: np.ndarray, unobserved: list[int]) -> np.ndarray:
    """Make variables the source never measured look never-measured everywhere."""
    for j in unobserved:
        x[:, j] = 0.0                      # standardized value at the fill
        x[:, N_PHYSIO + j] = 0.0           # observed mask
        x[:, 2 * N_PHYSIO + j] = 1.0       # hours since last measured, capped (24/24)
    return x


def write_split(out: Path, split: str, rows: list[dict], stats: dict, unobserved: list[int]) -> None:
    """Same as dataset._write_split, but into `out` and for a chosen list of stays."""
    n_hours = sum(int(row["n_hours"]) for row in rows)
    features = np.lib.format.open_memmap(
        out / f"{split}_features.npy", mode="w+", dtype=np.float32, shape=(n_hours, N_FEATURES)
    )
    labels = np.lib.format.open_memmap(out / f"{split}_labels.npy", mode="w+", dtype=np.uint8, shape=(n_hours,))
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    with (out / f"{split}_index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["patient_id", "hospital", "start", "n_hours"])
        writer.writeheader()
        cursor = 0
        for i, row in enumerate(rows):
            raw = read_stay(stay_path(split, row))
            x, y = transform_stay(raw, stats)
            x = hide(x, unobserved)
            if x.shape != (raw.shape[0], N_FEATURES) or not np.isfinite(x).all():
                raise ValueError(f"bad features for {row['filename']}")
            end = cursor + raw.shape[0]
            features[cursor:end] = x
            labels[cursor:end] = y
            offsets[i + 1] = end
            writer.writerow(
                {"patient_id": row["patient_id"], "hospital": row["hospital"], "start": cursor, "n_hours": raw.shape[0]}
            )
            cursor = end
            if (i + 1) % 5000 == 0:
                print(f"  wrote {split} {i + 1}/{len(rows)}", flush=True)
    if cursor != n_hours:
        raise ValueError(f"{split} wrote {cursor} hours, expected {n_hours}")
    features.flush()
    labels.flush()
    del features, labels
    np.save(out / f"{split}_offsets.npy", offsets)


def source_correlation(rows: list[dict]) -> np.ndarray:
    """Pearson r over jointly observed raw values of the source training stays (same rule as train_gat)."""
    phys = np.concatenate([read_stay(stay_path("train", row))[:, :N_PHYSIO] for row in rows]).astype(np.float64)
    corr = np.eye(N_PHYSIO, dtype=np.float64)
    for left in range(N_PHYSIO):
        column = phys[:, left]
        finite = np.isfinite(column)
        for right in range(left + 1, N_PHYSIO):
            both = finite & np.isfinite(phys[:, right])
            relation = 0.0
            if int(both.sum()) >= MIN_PAIRS:
                a = column[both] - column[both].mean()
                b = phys[both, right] - phys[both, right].mean()
                denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
                if denom > 0:
                    relation = float((a * b).sum() / denom)
            corr[left, right] = corr[right, left] = relation
    return corr


def prepare_source(source: str) -> dict:
    """Fit everything on the source hospital's training stays and cache the features."""
    out = source_dir(source)
    marker = out / "READY"
    if marker.exists():
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if meta.get("version") == FEATURE_VERSION:
            return meta
    out.mkdir(parents=True, exist_ok=True)
    train_rows = [row for row in manifest_rows("train") if row["hospital"] == source]
    dev_rows = [row for row in manifest_rows("dev") if row["hospital"] == source]
    test_rows = manifest_rows("test")  # both hospitals; scored per hospital
    print(f"source {source}: fitting statistics on {len(train_rows)} training stays", flush=True)
    stats, unobserved = fit_stats(train_rows)
    if unobserved:
        print(f"source {source}: never measured, hidden everywhere: {[PHYSIO[j] for j in unobserved]}", flush=True)
    arrays = {
        "mean": stats["mean"],
        "std": stats["std"],
        "median": stats["median"],
        "age_mean": np.float32(stats["age_mean"]),
        "age_std": np.float32(stats["age_std"]),
        "hosp_mean": np.float32(stats["hosp_mean"]),
        "hosp_std": np.float32(stats["hosp_std"]),
    }
    for split, rows in (("train", train_rows), ("dev", dev_rows), ("test", test_rows)):
        print(f"source {source}: building {split} features ({len(rows)} stays)", flush=True)
        write_split(out, split, rows, arrays, unobserved)
    print(f"source {source}: correlation matrix", flush=True)
    np.save(out / "correlation.npy", source_correlation(train_rows))
    meta = {
        "version": FEATURE_VERSION,
        "source": source,
        "pos_weight": stats["pos_weight"],
        "hidden_variables": [PHYSIO[j] for j in unobserved],
        "train_patients": len(train_rows),
        "dev_patients": len(dev_rows),
        "test_patients": len(test_rows),
    }
    np.savez(out / "stats.npz", **arrays)
    marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class DirStayDataset(Dataset):
    """dataset.StayDataset, reading from a chosen folder."""

    def __init__(self, folder: Path, split: str):
        self.features = np.load(folder / f"{split}_features.npy", mmap_mode="r")
        self.labels = np.load(folder / f"{split}_labels.npy", mmap_mode="r")
        self.offsets = np.load(folder / f"{split}_offsets.npy")

    def __len__(self) -> int:
        return int(self.offsets.shape[0] - 1)

    def __getitem__(self, index: int):
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        x = np.array(self.features[start:end], dtype=np.float32).T
        y = np.array(self.labels[start:end], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def dir_labels(folder: Path, split: str) -> list[np.ndarray]:
    """Hourly label sequences for a split from a preprocessed folder."""
    labels = np.load(folder / f"{split}_labels.npy", mmap_mode="r")
    offsets = np.load(folder / f"{split}_offsets.npy")
    return [np.array(labels[int(a) : int(b)], dtype=np.int32) for a, b in zip(offsets[:-1], offsets[1:])]


def dir_hospitals(folder: Path, split: str) -> list[str]:
    """Hospital of each stay in a split, in the order of a preprocessed folder."""
    with (folder / f"{split}_index.csv").open(newline="", encoding="utf-8") as handle:
        return [row["hospital"] for row in csv.DictReader(handle)]


def source_graphs(source: str) -> dict[str, torch.Tensor]:
    """Build the five graphs, with correlation edges computed on the source hospital only."""
    corr = np.load(source_dir(source) / "correlation.npy")
    correlation = edges_for(corr, CORR_THRESHOLD)
    clinical = cg.clinical_edges()
    n = len(PHYSIO)
    return {
        "self": torch.zeros(2, 0, dtype=torch.long),
        "clinical": clinical,
        "correlation": correlation,
        "hybrid": edges_from_pairs(undirected_pairs(clinical) | undirected_pairs(correlation)),
        "fully_connected": edges_from_pairs({(i, j) for i in range(n) for j in range(i + 1, n)}),
    }


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def load_results() -> dict:
    """Load saved results so finished runs can be skipped."""
    return json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}


def save(payload: dict) -> None:
    """Write results atomically (temporary file, then rename)."""
    RUN.mkdir(parents=True, exist_ok=True)
    tmp = METRICS.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(METRICS)


def summarize(payload: dict) -> dict:
    """Mean and std over seeds of source and target utility/AUROC for each direction and graph."""
    summary = {}
    for direction, graphs in payload.get("results", {}).items():
        source, target = direction.split("_to_")
        summary[direction] = {}
        for graph, seeds in graphs.items():
            rows = list(seeds.values())
            cols = {
                "source_dev_utility": [r["source_dev"]["utility"] for r in rows],
                "source_test_utility": [r["test"][source]["utility"] for r in rows],
                "target_test_utility": [r["test"][target]["utility"] for r in rows],
                "source_test_auroc": [r["test"][source]["auroc"] for r in rows],
                "target_test_auroc": [r["test"][target]["auroc"] for r in rows],
                "target_test_auprc": [r["test"][target]["auprc"] for r in rows],
                "target_fp_per_100": [r["test"][target]["fp_per_100_nonseptic_hours"] for r in rows],
            }
            summary[direction][graph] = {"n_seeds": len(rows), "edges": rows[0]["undirected_edges"]}
            for key, values in cols.items():
                arr = np.array([v for v in values if v is not None], dtype=float)
                summary[direction][graph][key] = {
                    "mean": float(arr.mean()) if arr.size else None,
                    "std": float(arr.std(ddof=1)) if arr.size > 1 else None,
                }
    return summary


def print_summary(summary: dict) -> None:
    """Print the summary table for each transfer direction."""
    def fmt(cell):
        """Format one summary cell as 'mean±std'."""
        if cell["mean"] is None:
            return "    n/a     "
        std = f"{cell['std']:.3f}" if cell["std"] is not None else "  -  "
        return f"{cell['mean']:.3f}±{std}"

    for direction, graphs in summary.items():
        source, target = direction.split("_to_")
        print(f"\ntrain on {source}, test on {target} (source-only)")
        print(f"  {'graph':16} edges seeds  {'test ' + source + ' U':12} {'test ' + target + ' U':12} "
              f"{source + ' AUROC':12} {target + ' AUROC':12}")
        for graph, row in graphs.items():
            print(
                f"  {graph:16} {row['edges']:5} {row['n_seeds']:5}  {fmt(row['source_test_utility'])} "
                f"{fmt(row['target_test_utility'])} {fmt(row['source_test_auroc'])} {fmt(row['target_test_auroc'])}",
                flush=True,
            )


def main() -> None:
    """Train on one hospital, test on the other (A->B and B->A) for every graph and seed not already saved."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", nargs="+", choices=["A", "B"], default=["A", "B"])
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--graphs", nargs="+", choices=GRAPH_NAMES, default=None,
                        help="default: all five for gat; clinical, correlation, hybrid for gcn/sage")
    parser.add_argument("--arch", choices=["gat", "gcn", "sage"], default="gat",
                        help="message-passing layer; gcn/sage results go to runs/graph_source_only_<arch>/")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    global RUN, METRICS
    if args.arch != "gat":
        from architecture_graphs import PhysioGraphNet

        RUN = ROOT / "runs" / f"graph_source_only_{args.arch}"
        METRICS = RUN / "metrics.json"
        # compare_graphs.train_one builds its model with build_model(CONFIG); swap in this architecture.
        cg.build_model = lambda config: PhysioGraphNet(args.arch, config)
        # Score in smaller batches to keep GPU memory low on long stays.
        _predict = cg.predict_ordered
        cg.predict_ordered = lambda model, dataset, batch_size, edge_index, device: _predict(
            model, dataset, min(batch_size, 32), edge_index, device
        )
    if args.graphs is None:
        args.graphs = GRAPH_NAMES if args.arch == "gat" else ["clinical", "correlation", "hybrid"]

    payload = load_results()
    if args.summary:
        print_summary(summarize(payload))
        return

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)

    # Build (or load cached) source-only features first, so a failure shows up before training.
    setups = {}
    for source in args.sources:
        meta = prepare_source(source)
        folder = source_dir(source)
        graphs = source_graphs(source)
        setups[source] = {
            "meta": meta,
            "graphs": {name: graphs[name] for name in args.graphs},
            "edge_counts": {name: len(undirected_pairs(e)) for name, e in graphs.items()},
            "train": DirStayDataset(folder, "train"),
            "dev": DirStayDataset(folder, "dev"),
            "dev_labels": dir_labels(folder, "dev"),
            "test": DirStayDataset(folder, "test"),
            "test_labels": dir_labels(folder, "test"),
            "test_names": dir_hospitals(folder, "test"),
        }
        counts = " ".join(f"{k}={v}" for k, v in setups[source]["edge_counts"].items())
        print(f"source {source}: pos_weight {meta['pos_weight']:.2f}  graphs {counts}", flush=True)

    payload.setdefault("results", {})
    payload.update(
        {
            "config": cg.CONFIG,
            "epochs": cg.EPOCHS,
            "arch": args.arch,
            "protocol": "normalization, imputation medians, class weight, and correlation edges fit on "
                        "source-hospital training stays only; epoch and threshold chosen on source dev; "
                        "target hospital scored once on test",
            "corr_rule": f"|r| >= {CORR_THRESHOLD}, >= {MIN_PAIRS} joint observations",
            "edge_counts": {s: setups[s]["edge_counts"] for s in setups},
        }
    )

    total = len(args.seeds) * len(args.sources) * len(args.graphs)
    done = 0
    for seed in args.seeds:
        for source in args.sources:
            target = OTHER[source]
            direction = f"{source}_to_{target}"
            s = setups[source]
            for name, edges in s["graphs"].items():
                done += 1
                if str(seed) in payload["results"].get(direction, {}).get(name, {}):
                    print(f"[{done}/{total}] skip {direction}/{name} seed {seed} (already saved)", flush=True)
                    continue
                start = time.time()
                cg.SEED = seed  # compare_graphs.train_one reads the module-level SEED
                trained = cg.train_one(
                    f"[{done}/{total}] {direction}/{name} seed {seed}",
                    edges, s["train"], s["dev"], s["dev_labels"], float(s["meta"]["pos_weight"]), device,
                )
                model = trained.pop("model")
                record = dict(trained)
                record["seed"] = seed
                record["source_dev"] = trained["history"][trained["best_epoch"] - 1] | {
                    "utility": trained["history"][trained["best_epoch"] - 1]["dev_utility"]
                }
                overall, sites = cg.score(
                    model, s["test"], s["test_labels"], s["test_names"], record["threshold"], edges, device
                )
                record["test"] = sites
                record["test_overall"] = overall
                print_scores(f"{direction}/{name} seed {seed} test", overall, sites)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                record["minutes"] = round((time.time() - start) / 60, 2)
                payload["results"].setdefault(direction, {}).setdefault(name, {})[str(seed)] = record
                payload["summary"] = summarize(payload)
                save(payload)
                print(f"  saved ({record['minutes']} min)", flush=True)

    print_summary(summarize(payload))
    print(f"\nwrote {METRICS}", flush=True)


if __name__ == "__main__":
    main()
