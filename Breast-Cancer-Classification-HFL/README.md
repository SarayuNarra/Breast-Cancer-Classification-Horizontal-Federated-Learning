# Breast Cancer Classification Using Horizontal Federated Learning

## Overview

This repository contains an academic implementation of **Horizontal Federated Learning (HFL)** for binary breast cancer classification using a Multilayer Perceptron (MLP).

The project simulates five healthcare clients that collaboratively train a shared model without directly exchanging their local training records. It compares centralized learning with federated approaches under IID and Non-IID data distributions, and investigates FedAvg, FedProx, Differential Privacy (DP), and an educational pairwise-masking secure-aggregation prototype.

> **Scope:** This is a research/learning simulation using a public dataset and simulated clients. It is not a clinically validated diagnostic system.

## Project Objectives

- Implement a five-client Horizontal Federated Learning simulation.
- Compare centralized training with IID and Non-IID Federated Averaging (FedAvg).
- Evaluate FedProx under heterogeneous client data distributions.
- Study Dirichlet partitioning with alpha values of 0.3, 0.5, and 1.0.
- Explore client-level and patient-level Differential Privacy.
- Prototype pairwise masking for secure aggregation.
- Evaluate the main non-private experiments using stratified five-fold cross-validation.

## Dataset

**Wisconsin Breast Cancer Diagnostic dataset**, loaded using `sklearn.datasets.load_breast_cancer()`.

| Property | Value |
|---|---:|
| Samples | 569 |
| Numerical features | 30 |
| Malignant samples (label 0) | 212 |
| Benign samples (label 1) | 357 |
| Task | Binary classification |

The dataset is loaded directly through Scikit-learn; a separate dataset file is not required.

## Model Architecture

The classifier is a fully connected MLP:

| Layer | Configuration |
|---|---|
| Input | 30 features |
| Hidden layer 1 | Linear(30, 64) + ReLU + Dropout(0.2) |
| Hidden layer 2 | Linear(64, 32) + ReLU + Dropout(0.1) |
| Output | Linear(32, 2) |
| Trainable parameters | 4,130 |

## Federated Learning Setup

- Simulated clients: 5
- Communication rounds: 30
- Local epochs: 5
- Batch size: 16
- Optimizer: Adam
- Learning rate: 0.001
- Weight decay: 0.0001
- FedProx coefficient: `mu = 0.001`
- Main evaluation: stratified 5-fold cross-validation

### Methods

1. **Centralized Learning** — baseline trained using the combined training partition.
2. **IID FedAvg** — sample-weighted federated averaging with approximately similar client distributions.
3. **Non-IID FedAvg** — FedAvg with Dirichlet-partitioned client data.
4. **Non-IID FedProx** — local training with a proximal regularization term to reduce local model drift.

The Dirichlet alpha values used were 0.3, 0.5, and 1.0. In these experiments, a smaller alpha generally produced greater client heterogeneity.

## Main Results — Five-Fold Cross-Validation

The following values are the mean results across five folds. The F1 column is the macro F1-score for these main experiments.

| Experiment | Distribution | Accuracy (%) | Precision (%) | Recall (%) | Macro F1 (%) | ROC-AUC (%) |
|---|---|---:|---:|---:|---:|---:|
| Centralized Learning | Centralized | **97.54** | 97.65 | 97.18 | **97.36** | 99.54 |
| IID FedAvg | IID | 97.37 | 97.40 | 97.04 | 97.17 | 99.52 |
| Non-IID FedAvg | α = 0.3 | 91.00 | 94.05 | 88.19 | 88.36 | 99.46 |
| Non-IID FedProx | α = 0.3 | 95.60 | 96.38 | 94.38 | 95.18 | 99.60 |
| Non-IID FedAvg | α = 0.5 | **97.02** | 97.33 | 96.47 | 96.75 | **99.61** |
| Non-IID FedProx | α = 0.5 | 96.67 | 97.00 | 96.10 | 96.37 | **99.61** |
| Non-IID FedAvg | α = 1.0 | 96.67 | 96.69 | 96.19 | 96.41 | 99.48 |
| Non-IID FedProx | α = 1.0 | 96.67 | 96.69 | 96.19 | 96.41 | 99.48 |

### Key observations

- Centralized learning achieved the highest mean accuracy (97.54%) among the main five-fold experiments.
- IID FedAvg achieved 97.37%, close to the centralized baseline.
- The best Non-IID FedAvg mean accuracy was 97.02% at α = 0.5.
- At α = 0.3, FedProx improved mean accuracy from 91.00% to 95.60% and reduced fold-to-fold variability in the tested setup.
- FedProx did not outperform FedAvg in every configuration; its effect depended on the data partition and training setup.

## Privacy Experiments — Single-Fold Pilots

The following privacy experiments were run on Fold 5 with α = 0.5. They are **single-fold pilot observations**, not five-fold means.

| Experiment | Privacy mechanism | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | ROC-AUC (%) |
|---|---|---:|---:|---:|---:|---:|
| Client-level DP FedAvg | Client-update clipping + Gaussian noise | 76.11 | 79.51 | 80.50 | 76.08 | 80.50 |
| Patient-level DP (initial) | Per-patient DP-SGD, SGD | 54.87 | 58.10 | 58.25 | 54.85 | 63.62 |
| Patient-level DP (Adam) | Per-patient DP-SGD, Adam | **78.76** | 79.89 | 73.86 | 75.16 | 87.02 |
| Patient DP + masking | DP-SGD + pairwise-masking prototype | 69.91 | 69.01 | 70.22 | 69.04 | 78.91 |

### Approximate Differential Privacy configurations

| Method | Privacy unit | Noise multiplier | Approx. ε | δ | Accuracy (%) |
|---|---|---:|---:|---:|---:|
| Client-level DP | Hospital/client | 5.0 | 5.86 | 1e-5 | 76.11 |
| Patient-level DP (initial) | Individual patient | 3.0 | 5.61 | 1e-5 | 54.87 |
| Patient-level DP (Adam) | Individual patient | 3.0 | 5.61 | 1e-5 | 78.76 |
| Patient DP + masking | Individual patient | 1.5 | 12.34 | 1e-5 | 69.91 |

**Privacy-accounting caveat:** The epsilon values are approximate estimates based on simplified composition assumptions used in the experiments. They are not independently audited or a substitute for a rigorous privacy accountant. Client-level and patient-level DP protect different privacy units and their epsilon values should not be treated as directly interchangeable.

**Secure aggregation caveat:** Pairwise masking is an educational prototype implemented within the experimental notebook. It is not production-grade cryptographic secure aggregation and does not establish protection against collusion, participant dropout, or a compromised server. The DP guarantee comes from the DP training mechanism, not from the masking prototype.

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── HFL_Breast_Cancer_Classification.ipynb
├── docs/
│   ├── Horizontal_Federated_Learning_Project_Report.pdf
│   └── Horizontal_Federated_Learning_Project_Report_Anonymized.docx
└── results/
    ├── architecture.png
    ├── performance_comparison.png
    ├── confusion_matrix.png
    ├── final_comparison.csv
    └── privacy_comparison.csv
```

The structure above is a suggested layout. Add only files that are actually included in the repository.

## Reproducibility

1. Clone this repository.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Open `notebooks/HFL_Breast_Cancer_Classification.ipynb` in Google Colab or Jupyter.
4. Run the notebook cells in order.

The dataset is loaded from Scikit-learn. Exact runtime hardware and package versions were not recorded for the original experiments, so exact numerical reproduction may vary across environments.

## Limitations

- The experiments use one public dataset containing 569 samples.
- Healthcare institutions are simulated clients, not real hospitals.
- The main non-private comparisons use five-fold cross-validation; privacy experiments use Fold 5 only.
- DP accounting is approximate and needs validation with a rigorous accountant.
- The pairwise masking implementation is an educational prototype, not production cryptography.
- The model has not been clinically validated and must not be used for diagnosis.

## Disclaimer

This repository is an academic machine learning and federated learning experiment. It is not a medical device, does not provide medical advice, and must not be used to make clinical decisions.

## Author

SARAYU NARRA
Academic project on Horizontal Federated Learning and privacy-aware breast cancer classification.
