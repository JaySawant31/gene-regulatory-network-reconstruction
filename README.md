# Gene Regulatory Network Reconstruction from Single-Cell RNA-seq

This project compares two machine learning approaches for reconstructing gene regulatory networks (GRNs) from single-cell gene expression data.

A GRN describes how transcription factors (TFs) may regulate other genes. Given a cell-by-gene expression matrix, the models assign scores to possible TF–target interactions and rank the most likely regulatory edges.

## Methods

- **GENIE3-style ExtraTrees:** trains an ensemble of 500 randomized trees for each target gene and ranks candidate regulators by feature importance.
- **GeneLink-inspired GNN:** represents genes as nodes in a graph. Two graph attention layers learn embeddings from expression profiles and observed training edges. A multilayer perceptron scores directed TF–target pairs.

Both methods share the same preprocessing, candidate-edge construction, and evaluation metrics.

## Getting started

### 1. Install dependencies

Use Python 3.10 or newer (3.11 is recommended). Open a terminal in this repository.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

The GNN uses a CUDA GPU if available; otherwise it runs on the CPU. To install a particular GPU-enabled PyTorch build, see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

### 2. Prepare the data

Download the [BEELINE benchmark data (v3)](https://zenodo.org/records/3701939), or use the original HSC files from your experiments. The data are not included in this repository. Follow [data/README.md](data/README.md) to arrange the original, 50% dropout, and 70% dropout variants.

The loader accepts a cells-by-genes or genes-by-cells CSV with gene/cell identifiers in the first column. The ground-truth CSV must include source and target gene names (for example, `from` and `to`).

### 3. Run an experiment

```bash
python run_experiment.py --data-dir data/HSC-2000-1 --out-dir results/runs/HSC-2000-1
```

This runs both models with the original project settings, including 500 trees, up to 200 GNN epochs, and top-10 edge evaluation. To run only one model, add `--model genie3` or `--model genelink`.

### 4. Compare all three HSC variants

```bash
python run_benchmark.py
```

Outputs are saved under `results/runs/`: ranked edges, metric tables, precision-recall and ROC plots, GNN training curves, and a cross-dataset comparison plot.

## Historical project results


| Dataset | ExtraTrees AP | GNN AP | ExtraTrees AUROC | GNN AUROC |
|---|---:|---:|---:|---:|
| HSC-2000-1 (original) | 0.4611 | 0.3710 | 0.7793 | 0.6918 |
| HSC-2000-1-50 (50% dropout) | 0.4308 | 0.5673 | 0.7477 | 0.7905 |
| HSC-2000-1-70 (70% dropout) | 0.3785 | 0.3976 | 0.7060 | 0.7021 |

See [results/reported_results.csv](results/reported_results.csv) for the additional top-10 metrics.

The report found that ExtraTrees performed better on the original data, while the GNN had approximately 31.7% higher average precision at 50% dropout. The notebook run inspected for this repository used 2,000 cells, 11 genes, 110 candidate directed edges, and 26 reference positives after removing self-loops. The 2,000-gene setting is a variance-filter cap, not the number of genes processed.

**Evaluation note:** the report scores the full candidate-edge network, including known training positives for the supervised GNN. It is not an independent held-out benchmark and the methods use different supervision. Average precision (AP) is labeled AUPRC in the original project and is computed using scikit-learn's average precision score, not trapezoidal integration. The reference network is incomplete; unlisted edges are treated as negatives for benchmarking, not confirmed biological non-interactions.

For a separate edge-level holdout with disjoint validation/test negatives, run:

```bash
python run_experiment.py --data-dir data/HSC-2000-1 --out-dir results/holdout/HSC-2000-1 --protocol holdout
```

This additional protocol outputs held-out and full-candidate metrics separately. It was not part of the original report; the small test set also limits interpretation. By default, the TF list comes from the ground-truth sources as in the notebook; use `--tf-list path/to/tfs.txt` for an independent regulator list.

## Repository structure

```text
GRN-Reconstruction/
├── README.md
├── requirements.txt
├── .gitignore
├── run_experiment.py       # Run a single dataset
├── run_benchmark.py        # Compare all three variants
├── src/
│   ├── __init__.py
│   ├── preprocessing.py    # Data loading, filtering and candidate edges
│   ├── genie3.py           # Tree-based regulatory inference
│   ├── genelink.py         # GAT link-prediction model
│   └── evaluation.py       # Metrics and plots
├── data/
│   └── README.md
├── results/
│   └── reported_results.csv
└── tests/
    └── test_pipeline.py
```

Run the test suite with `python -m unittest discover -s tests -v`. It uses generated toy data and does not require downloading BEELINE. Both model paths and the disjoint holdout were smoke-tested on CPU using Python 3.12, PyTorch 2.5.1 and PyTorch Geometric 2.6.1. The original HSC datasets were not rerun. Use `python run_experiment.py --help` to view all options.

## References and acknowledgments

- Pratapa et al. (2020). *Benchmarking algorithms for gene regulatory network inference from single-cell transcriptomic data.* Nature Methods. [BEELINE dataset](https://doi.org/10.5281/zenodo.3701939) / [BEELINE code](https://github.com/Murali-group/Beeline).
- Huynh-Thu et al. (2010). *Inferring regulatory networks from expression data using tree-based methods.* PLOS ONE.
- Chen and Liu (2022). *Graph attention network for link prediction of gene regulations from single-cell RNA-sequencing data.* Bioinformatics.
- Veličković et al. (2018). *Graph Attention Networks.* ICLR.

This repository is based on Jay Sunil Sawant's implementation for the CSE 7850 Machine Learning for Computational Biology course project at Georgia Tech. The course report also credits Kartheek Bellamkonda, Shreya S. Chivilkar, Anupama A. Nair, and Vanshika Shah.

This is an educational research implementation inspired by GENIE3 and GeneLink, not the official implementations of either published method. The benchmark data retain their original license; they are not redistributed here.
