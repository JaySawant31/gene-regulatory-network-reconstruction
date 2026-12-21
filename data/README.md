# Dataset setup

1. Use the HSC data files from the original experiments, or download `BEELINE-data.zip` from the [BEELINE v3 Zenodo dataset](https://zenodo.org/records/3701939).
2. Extract the archive locally and locate the curated HSC expression and matching reference network files.
3. Copy the files into these folders (rename the reference CSV if necessary):

```text
data/
├── HSC-2000-1/
│   ├── ExpressionData.csv
│   └── GroundTruth.csv
├── HSC-2000-1-50/
│   ├── ExpressionData.csv
│   └── GroundTruth.csv
└── HSC-2000-1-70/
    ├── ExpressionData.csv
    └── GroundTruth.csv
```

The names above reflect the final report; if the archive or your original files use different folder names, copy the correct matching files into this layout for the benchmark runner, or point `run_experiment.py --data-dir` at their actual location. The code does not synthesize additional dropout: it uses the supplied pre-generated variants.

- The expression CSV must have IDs in its first column and gene/cell expression values in the remaining columns. The loader detects the orientation using reference gene names, or you can specify it with `--orientation cells-by-genes` or `--orientation genes-by-cells`.
- The reference CSV can be named `GroundTruth.csv` or `GroundTruthNetwork.csv`; supported column pairs are `from,to`, `source,target`, and `TF,target`. Optional weights are not used by this implementation.
- The expression and reference files must refer to the same gene set and correct variant.

BEELINE v3 is distributed under CC BY-NC 4.0 according to the dataset page. Review the original license and attribution requirements before using or redistributing datasets. Raw data and generated run outputs are ignored by Git; obtain the data from its original source.
