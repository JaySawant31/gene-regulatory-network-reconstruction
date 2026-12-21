# Gene Regulatory Network Reconstruction from Single-Cell RNA-seq

This project compares two machine learning approaches for 
reconstructing Gene Regulatory Networks (GRNs) from single-cell 
RNA sequencing (scRNA-seq) data.

A GRN describes how transcription factors (TFs) regulate other 
genes. The objective is to identify and rank potential regulatory 
interactions using gene expression data.

## Methodology

### 1. GENIE3 — Tree-Based Ensemble Learning

The GENIE3-style approach trains an ExtraTreesRegressor containing 
500 randomized decision trees for each target gene. Feature 
importance scores are used to rank potential regulatory interactions.

![GENIE3 Workflow](assets/genie3_workflow.png)

*Figure source: Huynh-Thu et al. (2010), Figure 1, PLOS ONE. 
Reproduced under the Creative Commons Attribution License.*

[Original GENIE3 paper](https://doi.org/10.1371/journal.pone.0012776)

### 2. GeneLink — Graph Neural Network

The GeneLink-inspired model represents genes as graph nodes and 
known regulatory interactions as directed edges. Graph Attention 
Networks (GATs) learn gene embeddings, which are used to predict 
potential TF-target interactions.

```mermaid
flowchart TD
    A["Single-Cell Gene Expression Data"] --> C["Gene Expression Features"]
    B["Known Training Regulatory Edges"] --> D["Graph Construction"]
    C --> E["Graph Attention Layer 1<br/>64 Dimensions × 4 Heads"]
    D --> E
    E --> F["Graph Attention Layer 2<br/>32 Dimensions"]
    F --> G["Source Gene MLP"]
    F --> H["Target Gene MLP"]
    G --> I["Edge-Scoring MLP"]
    H --> I
    I --> J["Regulatory Interaction Scores"]
    J --> K["Ranked Gene Regulatory Network"]
```

*Architecture of the GeneLink-inspired GNN implemented in this project.*

[Original GeneLink paper](https://doi.org/10.1093/bioinformatics/btac559)

## Dataset

The project uses the Hematopoietic Stem Cell (HSC) datasets 
from the BEELINE benchmark.

Three conditions are evaluated:

- Original gene expression data
- 50% simulated dropout
- 70% simulated dropout

The inspected experimental notebook contains:

- 2,000 cells
- 11 genes
- 110 candidate directed regulatory interactions
- 26 reference regulatory interactions

[Download the BEELINE dataset](https://zenodo.org/records/3701939)

Follow the instructions in `data/README.md` to organize the datasets.

## Results

### Performance Comparison

| Dropout | ExtraTrees AUPRC | GeneLink AUPRC | ExtraTrees AUROC | GeneLink AUROC |
|---|---:|---:|---:|---:|
| Original | 0.4611 | 0.3710 | 0.7793 | 0.6918 |
| 50% | 0.4308 | **0.5673** | 0.7477 | **0.7905** |
| 70% | 0.3785 | **0.3976** | 0.7060 | 0.7021 |

### Key Findings

- ExtraTrees performed better on the original expression data.
- GeneLink achieved approximately 31.7% higher AUPRC 
  at 50% dropout.
- Precision@10 improved from 40% to 70% at 50% dropout.
- Both approaches demonstrated complementary strengths 
  under different levels of data sparsity.

These are historical results from the final project report. 
The reported evaluation includes the full candidate-edge network, 
rather than exclusively held-out interactions. A separate held-out 
evaluation option is available in this repository.

## Repository Structure

```text
Gene-Regulatory-Network-Reconstruction/
├── README.md
├── requirements.txt
├── .gitignore
├── run_experiment.py
├── run_benchmark.py
├── assets/
│   └── genie3_workflow.png
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── genie3.py
│   ├── genelink.py
│   └── evaluation.py
├── data/
│   └── README.md
├── results/
│   └── reported_results.csv
└── tests/
    └── test_pipeline.py
```

## Installation

Clone the repository and install the required dependencies.

```bash
git clone https://github.com/JaySawant31/Gene-Regulatory-Network-Reconstruction.git

cd Gene-Regulatory-Network-Reconstruction

pip install -r requirements.txt
```

## Running the Models

### Run both models on a single dataset

```bash
python run_experiment.py --data-dir data/HSC-2000-1 --out-dir results/runs/HSC-2000-1
```

### Run all three benchmark datasets

```bash
python run_benchmark.py
```

### Run the optional held-out evaluation

```bash
python run_experiment.py --data-dir data/HSC-2000-1 --out-dir results/holdout/HSC-2000-1 --protocol holdout
```

### Run automated tests

```bash
python -m unittest discover -s tests -v
```

The outputs include ranked regulatory interactions, performance 
metrics, ROC curves, precision-recall curves, and GNN training plots.

## Technologies Used

- Python
- PyTorch
- PyTorch Geometric
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Graph Neural Networks
- Ensemble Learning

## Acknowledgments

Developed as part of the CSE 7850 Machine Learning for Computational 
Biology course at the Georgia Institute of Technology.

The repository is based on the technical implementation by 
Jay Sunil Sawant. The original course report also credits 
Kartheek Bellamkonda, Shreya S. Chivilkar, Anupama A. Nair, 
and Vanshika Shah.

## References

1. [BEELINE — Pratapa et al., Nature Methods, 2020](https://github.com/Murali-group/Beeline)
2. [GENIE3 — Huynh-Thu et al., PLOS ONE, 2010](https://doi.org/10.1371/journal.pone.0012776)
3. [GeneLink — Chen and Liu, Bioinformatics, 2022](https://doi.org/10.1093/bioinformatics/btac559)

This repository contains research implementations inspired by 
GENIE3 and GeneLink, rather than their official implementations.

## License

The original source code in this repository is licensed under 
the MIT License.

Third-party datasets and figures retain their respective 
original licenses.
