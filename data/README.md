# Data

## Download and placement

The curated kinetic dataset is available at [Zenodo, DOI: 10.5281/zenodo.24519257](https://doi.org/10.5281/zenodo.24519257). Place the downloaded kinetic table at `data/kcat.csv`. The current benchmark contains 28,017 records. Preserve its sample IDs and row order so that it matches the supplied split files.

Pretraining uses [ReactZyme (Hua et al., 2024), Zenodo record 13635807, v2](https://zenodo.org/records/13635807). Download the two source tables and rename them as follows, without editing their contents:

| Downloaded file | Project-relative destination |
|---|---|
| `cleaned_uniprot_rhea.tsv` | `data/pretrain/reactzyme/source/proteins.tsv` |
| `rhea_molecules.tsv` | `data/pretrain/reactzyme/source/reactions.tsv` |

Measured kinetic values originate from [BRENDA (Hauenstein et al., 2026)](https://doi.org/10.1093/nar/gkaf1113) and [SABIO-RK (Wittig et al., 2018)](https://doi.org/10.1093/nar/gkx1065). The pipeline uses the curated Zenodo table and matching partition files. The cited years identify the database publications; extraction dates and source-database snapshot versions are not specified here.

All paths below are relative to the project root:

```text
data/
  kcat.csv
  splits/
    split_random.csv
    split.csv
  pretrain/reactzyme/
    source/
      proteins.tsv
      reactions.tsv
    prepared/
  models/
    esmc/
    molformer/
  cache/
    dataset/
    protein/
    molformer/
  features/
  tmp/
```

Download the source TSVs and kinetic table manually. The pipeline prepares the data, generates features and downloads missing encoder weights when needed. All configured paths must remain inside the project.

## Kinetic input fields

The following compact schema is supported. Additional source metadata columns may be retained.

| Column | Meaning and use |
|---|---|
| `sample_id` | Unique, nonempty record identifier; matched to split assignments. Preserve as text. |
| `sequence` | Enzyme amino-acid sequence; required and nonempty. |
| `uniprot` | Protein identifier used by sequence-cache bookkeeping; retain the column. |
| `value` | Original kinetic value, retained as metadata. |
| `temperature` | Numeric assay temperature; used as a feature with a missingness indicator. |
| `ph` | Numeric assay pH; used as a feature with a missingness indicator. |
| `cofactor` | Metadata only. |
| `ec` | Metadata only. |
| `log10_value` | Required finite numeric regression target, already on the log10(kcat) scale. |
| `reactant_smiles` | Required nonempty reactant-side SMILES; multiple components use dot-separated SMILES. |
| `product_smiles` | Product-side SMILES; the column is required, but values may be missing. |
| `enzyme_type` | Metadata only. |

The regression target is read directly from `log10_value`. Temperature values retain the units supplied by the curated dataset, so source units must be consistent. Missing or nonnumeric pH/temperature values are represented by zero-valued features and missingness indicators.

Sequence whitespace is removed and sequences are uppercased. Empty sequences, empty reactants and nonfinite targets raise errors. For missing products, the corresponding reactant side serves as a computational placeholder for molecular encoding and fingerprints. The optional `features.product_missing=true` records original product missingness in the reserved status column. This option defaults to `false`, leaving the reserved column at zero; the feature dimension is unchanged.

## Fixed development/test assignments

| Protocol | File | Development | Test | Inner folds |
|---|---|---:|---:|---:|
| Random | `data/splits/split_random.csv` | 25,215 | 2,802 | 10 |
| Homology | `data/splits/split.csv` | 25,215 | 2,802 | 10 |

Assignments are matched by `sample_id` and checked against zero-based `row_index`. Keep all split-file columns, including partition, inner-fold and grouping metadata. Validation checks observation-group isolation between development/test partitions and between inner folds. The homology audit additionally checks sequence hashes and component isolation. It verifies the supplied grouping without rerunning sequence similarity search; this check alone does not establish an absolute cross-group pairwise identity bound.

The supplied split files determine the evaluation partitions; any `fold` and `group` columns in the raw kinetic table are retained as metadata. Keep the complete kinetic table when running `--stage test`, which selects test records through the split file. The validation and final-fitting procedure is described in the [evaluation protocols](../README.md#evaluation-protocols).

## Pretraining preparation

`proteins.tsv` must contain `Entry`, `Sequence` and `Rhea ID`; `reactions.tsv` must contain `Rhea ID`, `substrate` and `product`. Pretraining uses ReactZyme enzyme–reaction associations without kcat labels.

The preparation stage excludes pretraining records matching the current kinetic dataset by protein sequence **or** complete undirected reaction. Target records with missing products cannot supply a complete reaction for this exclusion. Preparation uses the original product availability, before the downstream fallback. The remaining pretraining tables are written to `data/pretrain/reactzyme/prepared/`; exclusion checks and resulting counts are printed during preparation. Regenerate prepared data and affected caches after modifying sequences or reaction structures.

## Generated files and running the benchmark

- `data/cache/dataset/`: processed kinetic table and its identity metadata; the original `data/kcat.csv` is preserved.
- `data/cache/protein/` and `data/cache/molformer/`: reusable frozen-encoder features and metadata.
- `data/features/`: learned alignment features, handcrafted features and their cache metadata.
- `data/models/`: persistent pretrained encoder weights.
- `data/tmp/`: per-run temporary files, removed on normal completion and handled termination.

Model weights, predictions and evaluation results are stored under `results/`, separately from features. Cache identity metadata is retained to prevent reuse with mismatched data. Input changes require compatible regenerated caches as well as a fresh result directory.

After placing the inputs and installing the package, run from the project root:

```bash
python run.py --config configs/default.json --stage check
python run.py --config configs/default.json --protocol random --experiments full --seeds 42 --stage all
```

The example writes fixed-test predictions to `results/random/full/seed_42/predictions/test.csv` and metrics to `results/random/full/seed_42/evaluation/test.json`. Predictions include sample IDs, true log10(kcat) and predicted log10(kcat). Metrics include PCC, SCC, R², RMSE, MAE and P1mag; P1mag is reported as a percentage (0–100). See the [project README](../README.md) for both-protocol runs, ablations, retained-model testing and the complete output layout.
