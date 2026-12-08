# RACE-Kinetics

Reaction-associated pretraining with frozen ESM-C and MolFormer encoders, followed by ExtraTrees regression of `log10(kcat)`.

The pipeline uses the supplied development/test assignment files.

## Data availability

The curated kinetic dataset is available at [Zenodo, DOI: 10.5281/zenodo.24519257](https://doi.org/10.5281/zenodo.24519257). Download the kinetic table and place it at `data/kcat.csv`. Use the matching random and homology assignments in `data/splits/`; preserve sample IDs and record order.

| Resource | Use | Source |
|---|---|---|
| Curated kinetic dataset | Development and fixed-test evaluation | [RACE-Kinetics data deposit](https://doi.org/10.5281/zenodo.24519257) |
| ReactZyme (Hua et al., 2024) | Enzyme–reaction pretraining without kcat labels | [Zenodo record 13635807, v2](https://zenodo.org/records/13635807) |
| BRENDA (Hauenstein et al., 2026) | Source of measured kinetic values | [Database reference](https://doi.org/10.1093/nar/gkaf1113) |
| SABIO-RK (Wittig et al., 2018) | Source of measured kinetic values | [Database reference](https://doi.org/10.1093/nar/gkx1065) |

See [data/README.md](data/README.md) for download placement, input fields, partition requirements and preprocessing.

## Evaluation protocols

| Protocol | Split file | Development | Fixed test | Inner validation |
|---|---|---:|---:|---|
| Random records | `data/splits/split_random.csv` | 25,215 | 2,802 | 10 folds |
| Homology groups | `data/splits/split.csv` | 25,215 | 2,802 | 10 component-disjoint folds |

The dataset contains 28,017 records. Partition validation checks sample identity and group isolation as described in [data/README.md](data/README.md#fixed-developmenttest-assignments).

Ten-fold validation produces out-of-fold (OOF) predictions for the development partition. The final regressor is fitted on the entire development partition using the configured hyperparameters. Testing loads this model, verifies its training identity and evaluates the fixed test partition. Test records are excluded from fitting, early stopping and hyperparameter selection.

This is a retrospective holdout evaluation of records previously used during model development. Fix the configuration before evaluating the test partition.

## Model and key parameters

The model uses the following architecture and feature layout:

- Frozen ESM-C 600M sequence features, followed by a 256-dimensional residual protein projection.
- Frozen MolFormer molecular features and a shared molecular adapter; the reaction projector consumes `[reactant, product, product - reactant]`.
- ER and RP bidirectional multi-positive contrastive losses, plus conflict-masked DIR binary cross-entropy, with fixed default weights of **1:1:1**.
- 768 learned features, 2,048 Morgan fingerprint bits and seven assay/status fields, giving 2,823 input features. Missing-value handling and the optional product-missingness indicator are described in [data/README.md](data/README.md#kinetic-input-fields).
- ExtraTrees: 200 trees, `max_features=0.3`, `min_samples_leaf=2`.

Key parameters in [configs/default.json](configs/default.json) are listed below. Dotted names identify the corresponding JSON section and field.

| Parameter | Default | Meaning |
|---|---|---|
| `training.epochs` | `20` | Maximum number of pretraining epochs. |
| `training.batch_size` | `64` | Number of enzyme–reaction pairs in each pretraining batch. |
| `training.lr` | `0.00005` | Learning rate for the protein and reaction projections and the ER similarity scale. |
| `training.adapter_lr` | `0.0001` | Learning rate for the shared molecular adapter. |
| `training.new_head_lr` | `0.0001` | Learning rate for the RP projection heads, RP similarity scale and DIR classifier. |
| `training.weight_decay` | `0.0001` | AdamW weight-decay coefficient. |
| `training.patience` | `5` | Consecutive epochs without sufficient validation-loss improvement before early stopping; improvement must exceed `0.0001`. |
| `model.dropout` | `0.1` | Dropout probability in trainable projection, adapter and task-head modules. |
| `model.protein_bottleneck` | `128` | Hidden dimension of the protein residual branch. |
| `loss.enzyme_reaction` | `1.0` | Weight of the enzyme–reaction alignment loss (ER). |
| `loss.reactant_product` | `1.0` | Weight of the reactant–product association loss (RP). |
| `loss.direction` | `1.0` | Weight of the reaction-side order-discrimination loss (DIR). |
| `supervision.direction` | `conflict_masked_bce` | DIR supervision policy: masked BCE excludes invalid, identical-side and reversed-record conflicts; `all_bce` uses all records. |
| `evaluation.n_estimators` | `200` | Number of trees in the ExtraTrees regressor. |
| `evaluation.max_features` | `0.3` | Fraction of input features considered at each tree split. |
| `evaluation.min_samples_leaf` | `2` | Minimum number of training records in each leaf. |
| `evaluation.n_jobs` | `-1` | CPU parallelism for ExtraTrees; `-1` uses all available processors. |
| `extraction.max_length` | `202` | Maximum tokenized MolFormer input length; longer inputs are truncated. |
| `extraction.max_residues` | `2046` | Maximum number of amino-acid residues in each ESM-C sequence window. |
| `extraction.overlap` | `128` | Number of overlapping residues between adjacent sequence windows. |

Feature-only ablations reuse the full model's pretrained representation. Loss ablations train their own representation. Each pretrained representation remains fixed during downstream regression and is shared by both evaluation protocols.

## Installation and inputs

Python 3.10 or newer is required. Install the appropriate PyTorch build for the server before installing the package:

```bash
python -m pip install -e ".[extraction]"
```

Store all data, split files, caches, encoder weights and outputs inside this project; external paths and symlinks are rejected. Place the downloaded input files as follows:

```text
data/
  kcat.csv
  splits/split_random.csv
  splits/split.csv
  pretrain/reactzyme/source/proteins.tsv
  pretrain/reactzyme/source/reactions.tsv
  models/esmc/
  models/molformer/
```

Download and rename the ReactZyme source files according to [data/README.md](data/README.md#download-and-placement).

The regression target is read directly from `log10_value`. Input validation requires nonempty sequences and reactants, and finite target values.

Feature extraction reuses complete feature caches or local encoders. When an encoder is needed and its local files are incomplete, the pipeline downloads the following pinned revision:

| Encoder | Hugging Face repository | Revision | Local directory |
|---|---|---|---|
| ESM-C 600M HF | `biohub/ESMC-600M-hf` | `0fb34e7e5fe1f85d0abaa3d35e2671107c0b458c` | `data/models/esmc/` |
| MolFormer | `ibm-research/MoLFormer-XL-both-10pct` | `361063d0ad524ef77cf39b08469f6be770dc550f` | `data/models/molformer/` |

Downloads require network access. Use `HF_ENDPOINT` to select a Hub endpoint and `HF_TOKEN` when authentication is required. Set `downloads.auto_download=false` to require existing local encoders. Feature extraction loads the local model files.

Features and cache metadata are retained in `data/cache/` and `data/features/`; encoder weights are retained in `data/models/`. Temporary downloads and library caches use an on-demand directory at `data/tmp/run-<pid>-<unique>/`. Normal completion and handled termination clean that run's temporary directory. Forced termination or locked files may leave temporary files requiring manual cleanup.

The preparation stage applies the [pretraining overlap-exclusion procedure](data/README.md#pretraining-preparation) before feature extraction.

## Run

Inspect both supplied partitions and resource availability:

```bash
python run.py --config configs/default.json --stage check
```

Run both protocols for the full model, including preparation, extraction, pretraining, inner validation, final fitting and testing:

```bash
bash scripts/run.sh --config configs/default.json --experiments full --stage all
```

Run all six experiments:

```bash
bash scripts/run.sh --config configs/default.json --experiments all --stage all
```

To run the workflow in stages, complete validation and fitting before testing:

```bash
python run.py --config configs/default.json --stage prepare
python run.py --config configs/default.json --stage extract
python run.py --config configs/default.json --experiments all --stage pretrain
python run.py --config configs/default.json --experiments all --stage features
python run.py --config configs/default.json --experiments all --stage validate
python run.py --config configs/default.json --experiments all --stage fit
python run.py --config configs/default.json --experiments all --stage test
```

Use `--protocol random` or `--protocol homology` to run one protocol. `CUDA_VISIBLE_DEVICES=1` selects physical GPU 1 on a Linux server; ExtraTrees runs on the CPU.

### Fixed-test example

After installing the package and placing the input files above, train and evaluate the full model on the random protocol:

```bash
python run.py --config configs/default.json --protocol random --experiments full --seeds 42 --stage all
```

To repeat only the fixed-test evaluation after that run, retain its weights, prepared data and feature caches, and use the same configuration and result directory:

```bash
python run.py --config configs/default.json --protocol random --experiments full --seeds 42 --stage test
```

Replace `random` with `homology` for the other protocol. The `test` stage evaluates a completed matching model. Keep the complete `kcat.csv` as input; the split file selects test records. The example writes predictions to `results/random/full/seed_42/predictions/test.csv` and metrics to `results/random/full/seed_42/evaluation/test.json`.

Completed final regressors carry their training identity inside the joblib file and can be reused after input/configuration checks. Pretraining keeps a resume checkpoint while incomplete; after successful completion, its completion metadata is stored in the best weights and the resume checkpoint is removed. Development validation and test predictions can be recomputed on later invocations. Changed inputs, parameters or implementation require a new result directory (`--results-dir results/new_run`); incompatible feature caches must also be regenerated. Runs sharing the same result root are serialized by a temporary PID lock.

## Outputs

```text
data/cache/
data/features/
data/features/handcrafted/handcrafted_features.npz
data/features/handcrafted/feature_manifest.json
data/pretrain/reactzyme/prepared/
results/pretraining/<experiment>/weights/
results/<protocol>/<experiment>/seed_<seed>/
  weights/regressor.joblib
  predictions/development_oof.csv
  predictions/test.csv
  evaluation/inner_fold_metrics.csv
  evaluation/development.json
  evaluation/test.json
results/evaluation/test_metrics.csv
results/evaluation/test_summary.csv
```

Audit results and pretraining progress are printed to the terminal. Weights contain the configuration and provenance needed for reuse; cache metadata is stored alongside feature arrays. The handcrafted feature directory holds one dataset/feature-layout version at a time and rejects incompatible caches. Checkpoints must be generated by the current release.

All feature arrays are stored under `data/`. The final development-trained regressor is retained; inner-fold regressors are discarded. `test_summary.csv` reports the mean and sample standard deviation (`ddof=1`) across configured final-regressor runs with fixed pretrained representations. Aggregates are generated when all configured runs are complete.

Only load trusted PyTorch/joblib checkpoints; these formats can deserialize Python objects.

Prediction CSVs include `sample_id`, zero-based `row_index`, `y_true`, `y_pred` and run metadata; development OOF predictions also identify the inner fold. Both `y_true` and `y_pred` are on the log10(kcat) scale. Evaluation reports contain PCC, SCC, R², RMSE, MAE and P1mag. MAE and RMSE are calculated on the log10 scale. P1mag is the percentage of records with `abs(y_pred - y_true) <= 1`, reported on a **0–100** scale. `test_metrics.csv` collects individual experiment results, and `test_summary.csv` provides their aggregates.

## Reproducibility

Use the published kinetic table with its matching split files and run `--stage check` to verify inputs and partition integrity before training. Runtime package versions and source hashes are saved with each fitted experiment. Git tracks the supplied split files and excludes the dataset, feature caches, model files, local configuration and results. Obtain data from the linked deposits and follow their access and reuse conditions.
