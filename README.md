# Graph Construction for Early Sepsis Prediction

Stanford CS224W project by Nick Allen, Chantal Le, and Tyler Yamori-Little.

We predict sepsis hour by hour on the PhysioNet/Computing in Cardiology Challenge 2019 data with graph neural networks over physiological variables. Each patient-hour is a graph with one node per variable, and we ask how the choice of edges affects prediction, and whether clinically informed edges transfer between hospitals better than edges estimated from data. The score is the official normalized utility: a perfect alarm sequence scores 1, never alarming scores 0, and false alarms can push the score below 0.

## Split

40,336 stays from hospitals A and B, split 70/15/15 by patient, stratified on hospital, whether the stay is ever septic, and stay length.

| Split | Patients | Septic stays | Hospital A | Median length | Positive hours |
|---|---:|---:|---:|---:|---:|
| Train | 28,235 | 7.27% | 50.42% | 38 h | 1.80% |
| Dev | 6,053 | 7.29% | 50.42% | 39 h | 1.81% |
| Test | 6,048 | 7.26% | 50.40% | 39 h | 1.78% |

The alarm threshold and checkpoint epoch for every model are chosen on dev and then frozen. `SepsisLabel` is already positive from six hours before onset and is not shifted again.

## Graphs

Each patient-hour is a graph with 34 nodes, one per physiological variable. The edges are shared across patients and hours; only node features change. Each node sees its most recent observed value (forward-filled from past hours only, or the training median before the first measurement), whether it was measured this hour, and the hours since its last measurement, capped at 24. Age, sex, ICU unit, hospital-to-ICU admission time, and current ICU hour skip the graph and join the prediction head.

| Graph | Edges | How edges are chosen |
|---|---:|---|
| Self-loops only | 0 | No edges between variables, so no message passing. |
| Clinical | 47 | Hand-built from physiology in seven groups: circulation, respiration and acid-base, kidney, liver, blood, electrolytes, and shock. Listed in `compare_graphs.py`. |
| Correlation | 91 | Pearson \|r\| ≥ 0.15 on jointly observed training values, with at least 500 joint observations. |
| Hybrid | 112 | Union of clinical and correlation edges (26 edges are in both). |
| Fully connected | 561 | Every pair of the 34 variables. |

Every node also keeps a self-loop.

## Model

`model.py` implements the GAT as a dense attention layer over the fixed 34-node graph (`DenseGAT` inside `PhysioGAT`), in plain PyTorch. With the same weights it gives the same outputs as PyTorch Geometric's `GATConv`. One configuration is used for every graph, so only the edges change: 2 layers (4 heads, then 1), 64 hidden units, SiLU, dropout 0.307, mean pooling over nodes, Adam at 1.7e-3, batches of 64 stays, 10 epochs. It is the best trial of a 36-trial random search (`search_gat.py`).

`architecture_graphs.py` swaps the attention layer for GCN or GraphSAGE (dense versions that match PyG's `GCNConv` and `SAGEConv`) and keeps everything else the same.

## Results

Mean ± standard deviation over seeds. Utility is the official normalized utility on the test set.

### Pooled: train on both hospitals (GAT, 5 seeds, `runs/graph_compare_seeds/`)

| Graph | Dev utility | Test utility | Test AUROC | Test A | Test B |
|---|---:|---:|---:|---:|---:|
| Self-loops only | 0.299 ± 0.001 | 0.291 ± 0.001 | 0.715 ± 0.003 | 0.303 | 0.272 |
| Clinical | 0.309 ± 0.001 | 0.302 ± 0.002 | 0.739 ± 0.002 | 0.310 | 0.289 |
| Correlation | 0.316 ± 0.001 | 0.285 ± 0.005 | 0.736 ± 0.001 | 0.298 | 0.265 |
| Hybrid | 0.311 ± 0.003 | 0.300 ± 0.002 | 0.742 ± 0.003 | 0.313 | 0.279 |
| Fully connected | 0.285 ± 0.014 | 0.279 ± 0.007 | 0.730 ± 0.001 | 0.291 | 0.259 |

### Source-only hospital transfer (GAT, 3 seeds, `runs/graph_source_only/`)

Normalization, imputation medians, class weight, and correlation edges are fit on the source hospital only; epoch and threshold are chosen on source dev patients. The target hospital is scored once. Correlation edges are rebuilt per source (98 from A, 86 from B).

| Graph | A→B target utility | A→B target AUROC | B→A target utility | B→A target AUROC |
|---|---:|---:|---:|---:|
| Self-loops only | 0.192 ± 0.020 | 0.687 | 0.216 ± 0.011 | 0.690 |
| Clinical | 0.199 ± 0.010 | 0.706 | 0.251 ± 0.017 | 0.710 |
| Correlation | 0.197 ± 0.014 | 0.706 | 0.245 ± 0.009 | 0.708 |
| Hybrid | 0.187 ± 0.013 | 0.713 | 0.250 ± 0.003 | 0.710 |
| Fully connected | 0.124 ± 0.045 | 0.695 | 0.216 ± 0.007 | 0.683 |

`runs/graph_compare_seeds/` also has a train-on-A regime that keeps preprocessing fit on both hospitals; the source-only runs above are the stricter test.

### GCN and GraphSAGE (pooled, 3 seeds, `runs/graph_arch/`)

| Layer | Clinical | Correlation | Hybrid |
|---|---:|---:|---:|
| GAT (same seeds) | 0.301 | 0.287 | 0.300 |
| GCN | 0.284 ± 0.005 | 0.284 ± 0.004 | 0.284 ± 0.006 |
| GraphSAGE | 0.319 ± 0.002 | 0.301 ± 0.000 | 0.298 ± 0.001 |

Test utility. GCN gives every neighbor a fixed weight and does no better than the GAT with no edges. GraphSAGE on the clinical graph is the best GNN we trained (test AUROC 0.742).

### GraphSAGE source-only transfer (3 seeds, `runs/graph_source_only_sage/`)

| Graph | A→B source utility | A→B target utility | B→A target utility |
|---|---:|---:|---:|
| Clinical | 0.306 | 0.272 ± 0.011 | 0.233 ± 0.007 |
| Correlation | 0.327 | 0.235 ± 0.007 | 0.237 ± 0.007 |
| Hybrid | 0.319 | 0.220 ± 0.012 | 0.238 ± 0.007 |

From A to B, the correlation graph is best at home and worst on the new hospital, while the clinical graph holds up best. From B to A the three graphs are tied.

### Attention and edge-group ablation (`runs/attention_ablation/`)

Uses the seed-230 pooled clinical GAT (`runs/graph_compare/all_hospitals_clinical.pt`, test utility 0.300, AUROC 0.739). Each group of clinical edges is removed at test time, with no retraining.

| Edges removed | Edges left | Test utility | Test AUROC |
|---|---:|---:|---:|
| None | 47 | 0.300 | 0.739 |
| Circulation | 39 | 0.297 | 0.732 |
| Respiration and acid-base | 30 | 0.286 | 0.727 |
| Shock | 42 | 0.301 | 0.735 |
| Kidney, liver, blood, or electrolytes (each) | 42 to 44 | 0.300 to 0.307 | 0.738 to 0.740 |
| All edges | 0 | 0.229 | 0.699 |

`runs/attention_ablation/attention_heatmap.png` compares mean attention in septic and non-septic hours; `ablation_bars.png` plots the table above. The blog versions are Figures 10 and 11 in `figures/`.

### Other experiments

- Trend features (`trend_graphs.py`, `runs/graph_trend/`, 3 seeds, pooled): adding 6 h and 24 h changes and 24 h mean, min, and max to each node did not help (test utility self 0.286, clinical 0.301, hybrid 0.289).
- Masked-value reconstruction (`train_gat_reconstruct.py`, `runs/gat_reconstruct/`): adding a loss for predicting hidden values gave test utility 0.298 vs 0.300 without it.

## Reproduce

Requires Python 3.10+, PyTorch, NumPy, scikit-learn, numba, and matplotlib and Pillow (for the figures). A GPU is optional; a free Colab T4 runs one training run in about 2 to 3 minutes, a laptop CPU in about 17 to 35.

### Get the data

The data is public on PhysioNet: [PhysioNet/CinC Challenge 2019, v1.0.0](https://physionet.org/content/challenge-2019/1.0.0/) (open access, no account needed; see [Data](#data) for the license). We use the training folder: 40,336 stays (`training_setA`, hospital A, and `training_setB`, hospital B), about 42 MB.

**Quickest:** download the exact ZIP we used, [`PhysioNet_2019_Full_Training_Data.zip`](https://drive.google.com/file/d/1Zea6yb0VGRaoBdAGTX_PA2aC65O9Jq0M/view?usp=sharing) (45.9 MB, Google Drive, the unchanged PhysioNet training data), and put it in the repo folder. From the command line:

```bash
pip install gdown
gdown 1Zea6yb0VGRaoBdAGTX_PA2aC65O9Jq0M   # saves PhysioNet_2019_Full_Training_Data.zip
```

**From PhysioNet directly:** download the training folder and pack it into the single ZIP that `make_split.py` reads:

```bash
wget -r -N -c -np https://physionet.org/files/challenge-2019/1.0.0/training/
(cd physionet.org/files/challenge-2019/1.0.0 && zip -qr - training) > PhysioNet_2019_Full_Training_Data.zip
```

`make_split.py` only needs a ZIP whose `.psv` files sit under `training_setA/` and `training_setB/` folders, so a ZIP of the training folder from any other PhysioNet download method works too.

### Run the experiments

```bash
python make_split.py PhysioNet_2019_Full_Training_Data.zip   # patient split, writes data/
python train_gat.py              # correlation matrix and edge rule (cached in runs/gat/)
python search_gat.py             # optional: GAT hyperparameter search
python compare_graphs.py         # first graph comparison, seed 230 (checkpoints used by attention_ablation.py)
python compare_graphs_seeds.py   # 5 graphs x 2 regimes x 5 seeds
python source_only_graphs.py     # source-only transfer, both directions, GAT
python source_only_graphs.py --arch sage   # same with GraphSAGE
python architecture_graphs.py    # GCN and GraphSAGE, pooled
python trend_graphs.py           # trend features
python attention_ablation.py     # attention maps and edge-group ablation
```

Every multi-run script saves after each run and skips finished runs when restarted, and `--summary` prints mean ± std of the saved runs without training. `dataset.py` builds and caches processed features on first use; `source_only_graphs.py` caches its own copies in `data/processed_source_A` and `data/processed_source_B`.

| File | Purpose |
|---|---|
| `compare_graphs.py` | Single-seed graph comparison, clinical edge list, shared training loop |
| `compare_graphs_seeds.py` | All five graphs over several seeds |
| `source_only_graphs.py` | Source-only hospital transfer (GAT, GCN, or GraphSAGE) |
| `architecture_graphs.py` | Dense GCN and GraphSAGE layers and their comparison |
| `trend_graphs.py` | GAT with trend node features |
| `attention_ablation.py` | Attention weights and edge-group ablation |
| `train_gat_reconstruct.py` | GAT with an auxiliary reconstruction loss |
| `train_gat.py` | Correlation matrix, edge rule, threshold selection |
| `search_gat.py` | Random search over GAT hyperparameters |
| `model.py` | `PhysioGAT` and its dense attention layer |
| `dataset.py` | Causal preprocessing and node features |
| `utility.py` | Official normalized utility and threshold choice |
| `make_split.py` | Patient split from the PhysioNet ZIP |
| `figures/` | Every blog figure and table; `figures/scripts/` rebuilds them |
| `train_cnn_baseline.py`, `train_lstm.py`, `winner_data.py` | Shared helpers for metrics, seeding, per-hospital scoring, and raw data loading |
| `logs/` | Console output of the multi-seed and attention runs |
| `224w_milestone/` | Project milestone (compile the `.tex` with `neurips_2022.sty`) |

## Reproduce the blog figures

`figures/` holds every figure and table in the blog post, and `figures/scripts/` holds the code that draws them from the saved results in `runs/`. To rebuild all of them:

```bash
python figures/scripts/make_all.py
```

This takes under a minute on a laptop and needs no GPU or retraining. Figures 1 and 2 show one real ICU stay (`p000283`, hospital A, training split), so run `make_split.py` first; every other figure only reads `runs/`. Each script can also be run on its own, for example `python figures/scripts/results.py`.

The charts use the Inter font and the tables use Source Serif 4 (both free). If they are not installed, or placed in `figures/scripts/fonts/`, matplotlib falls back to its default font; the content is the same.

## Where each blog result comes from

| Blog figure or table | What it shows | Experiment script | Saved results | Figure script |
|---|---|---|---|---|
| Figure 1 | One ICU stay as an hourly 34-node graph (animation) | – (data only) | `data/train/training_setA/p000283.psv` | `overview.py` |
| Figure 2 | Which variables are measured each hour | – (data only) | same stay | `stay.py` |
| Figure 3 | The utility score's reward over time | `utility.py` (score parameters) | – | `utility_fig.py` |
| Figure 4 | Pipeline: hourly record to graph to prediction | – (diagram) | – | `diagrams.py` |
| Figure 5 | The five graph structures | `compare_graphs.py` (clinical edges), `train_gat.py` (correlation edges) | `runs/gat/correlation.npy` | `graphs.py` |
| Figure 6 | How GAT attention works, on lactate's neighbors | `attention_ablation.py` | `runs/attention_ablation/attention_layer1.npz` | `gif_attention.py` |
| Figure 7 | Graph comparison, both hospitals pooled (5 seeds) | `compare_graphs_seeds.py` | `runs/graph_compare_seeds/metrics.json` | `results.py` |
| Figure 8 | Source-only transfer A→B and B→A, GAT (3 seeds) | `source_only_graphs.py` | `runs/graph_source_only/metrics.json` | `results.py` |
| Figure 9 | GCN vs GraphSAGE vs GAT (3 seeds) | `architecture_graphs.py`, `compare_graphs_seeds.py` | `runs/graph_arch/metrics.json`, `runs/graph_compare_seeds/metrics.json` | `results.py` |
| Figure 10 | Attention in septic vs non-septic hours | `attention_ablation.py` | `runs/attention_ablation/attention_layer1.npz` | `attention.py` |
| Figure 11 | AUROC drop when each clinical edge group is removed | `attention_ablation.py` | `runs/attention_ablation/results.json` | `attention.py` |
| Table 1 | Graph comparison, pooled (same numbers as Figure 7) | `compare_graphs_seeds.py` | `runs/graph_compare_seeds/metrics.json` | `tables.py` |
| Table 2 | GraphSAGE source-only transfer A→B | `source_only_graphs.py --arch sage` | `runs/graph_source_only_sage/metrics.json` | `tables.py` |
| Table 3 | Trend features vs no trends | `trend_graphs.py`, `compare_graphs_seeds.py` | `runs/graph_trend/metrics.json` | `tables.py` |

Figure scripts are in `figures/scripts/`. Numbers are mean ± sample standard deviation over seeds, as in the tables above.

## Data

PhysioNet/Computing in Cardiology Challenge 2019, version 1.0.0. Reyna et al., DOI 10.13026/v64v-d857. License: CC BY 4.0. [Dataset and license](https://physionet.org/content/challenge-2019/1.0.0/). Please cite the dataset and Reyna et al. (2020), *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019*, Critical Care Medicine 48(2):210–217. The generated `data/` folder is not tracked in Git; run `make_split.py` to rebuild it.
