# Quantum Kernel Learning: Implementation and Comparative Analysis

A hands-on study of **fidelity-based quantum kernels** and their use in Support Vector Machines (SVMs), with experiments on a synthetic classification dataset and an imbalanced credit-card fraud-detection dataset.

The project implements quantum feature-state preparation with [PennyLane](https://pennylane.ai/), constructs fidelity kernel matrices, checks their numerical properties, and compares a quantum-kernel SVM (QSVM) with classical RBF-kernel SVM baselines.

> **Current finding:** The experiments do not demonstrate a quantum advantage. On the reported experiments, the classical RBF SVM performs better on most evaluation metrics. The project documents the implementation, experimental comparison, and limitations of the tested quantum feature map.

## Project contents

```text
QuantumML/
│
├── data/
│   └── creditcard.csv
│
├── experiments/
│   ├── 01_quantum_kernel_svm.ipynb
│   ├── 02_fraud_detection_eda.ipynb
│   ├── 03_quantum_kernel_fraud_detection.ipynb
│   └── __init__.py
│
├── notebooks/
│   └── test_environment.ipynb
│
├── src/
│   ├── qkernel.py
│   └── __init__.py
│
├── results/
│   ├── figures/
│   ├── metrics/
│   └── quantum_kernel_learning_report.tex
│
├── requirements.txt
└── README.md
```

The `figures/` and `metrics/` directories are intended for exported experiment outputs. They may be empty in the current version; the executed notebooks contain the current analysis and outputs.

## Research questions

The current experiments explore the following questions:

1. How can a classical input be mapped to a quantum state and compared using a fidelity kernel?
2. Do the quantum kernel matrix's numerical properties agree with expected kernel behaviour?
3. How does the tested quantum feature map perform against a classical RBF kernel on a synthetic classification task?
4. How does a quantum-kernel SVM behave on a highly imbalanced fraud-detection task?
5. What trade-offs appear between fraud recall, precision, and PR-AUC?

## Method

### Fidelity quantum kernel

A data-encoding circuit maps an input $$x$$ to a quantum state $$\lvert\phi(x)\rangle$$. The fidelity kernel is

$$
K(x,z) = \left|\langle \phi(x)\mid\phi(z)\rangle\right|^2.
$$

The resulting Gram matrix is passed to Scikit-learn's `SVC` using `kernel="precomputed"`.

### Fraud-detection feature map

The fraud-detection experiment uses:

- **4 qubits**
- **2 circuit layers**
- Hadamard gates for superposition
- $$R_Y$$ rotations for data encoding
- Controlled-$$Z$$ gates for entanglement
- PennyLane's `default.qubit` statevector simulator

The statevector contains $$2^4=16$$ amplitudes. Four PCA components are mapped to bounded rotation angles using

$$
\theta_j = \pi\tanh\left(\frac{u_j}{2}\right),
$$

where $$u_j$$ is a PCA-transformed feature.

### Kernel diagnostics

The notebooks inspect:

- Kernel symmetry
- Diagonal values
- Eigenvalue spectrum and numerical positive-semidefiniteness
- Pairwise same-class and different-class similarities
- Kernel-target alignment

## Experiments

### 1. Synthetic two-moons classification

`01_quantum_kernel_svm.ipynb` explores quantum-kernel SVM classification on a synthetic two-moons dataset and compares it with a classical RBF SVM.

Reported results:

| Evaluation | Quantum Kernel SVM | Classical RBF SVM |
|---|---:|---:|
| Single train/test split accuracy | 0.80 | 0.96 |
| 5-fold mean accuracy | 0.56 | 0.93 |
| Kernel-target alignment | 0.0429 | 0.4165 |

The quantum kernel's pairwise similarity AUC was approximately **0.5016** in the reported diagnostic, indicating weak separation between same-class and different-class pairs for this configuration.

### 2. Credit-card fraud dataset

`02_fraud_detection_eda.ipynb` performs exploratory analysis, removes exact duplicate rows, creates chronological data partitions, and evaluates classical baselines.

After duplicate removal:

| Item | Value |
|---|---:|
| Rows | 283,726 |
| Legitimate transactions | 283,253 |
| Fraudulent transactions | 473 |
| Fraud prevalence | 0.1667% |

The data is split chronologically into training (70%), validation (15%), and test (15%) partitions.

| Partition | Rows | Fraud cases |
|---|---:|---:|
| Training | 198,608 | 366 |
| Validation | 42,559 | 55 |
| Test | 42,559 | 52 |

The EDA notebook includes class-distribution analysis, duplicate analysis, transaction-time and amount exploration, logistic regression, and a classical RBF SVM baseline.

### 3. Quantum-kernel fraud detection

`03_quantum_kernel_fraud_detection.ipynb` uses a reduced training subset containing all 366 training fraud cases and 500 sampled legitimate transactions. Standardization and four-component PCA are fitted on this subset. The four components explain **62.03%** of the variance.

The quantum training kernel has shape \(866\times866\). Its reported numerical checks include:

| Diagnostic | Result |
|---|---:|
| Symmetry error | 0.0 |
| Diagonal values | Approximately 1 |
| Minimum eigenvalue | \(-3.69\times10^{-14}\) |
| Eigenvalues below \(-10^{-10}\) | 0 |

The tiny negative minimum eigenvalue is consistent with floating-point numerical precision.

#### Reduced validation subset

The initial comparison uses 1,055 validation observations (1,000 legitimate and 55 fraudulent transactions).

| Metric (fraud class unless noted) | Quantum fidelity SVM | Classical RBF SVM |
|---|---:|---:|
| Precision | 0.3243 | 0.8036 |
| Recall | 0.8727 | 0.8182 |
| F1-score | 0.4729 | 0.8108 |
| PR-AUC (average precision) | 0.7402 | 0.8661 |
| ROC-AUC | 0.9329 | 0.9517 |
| Balanced accuracy | 0.8864 | 0.9036 |

#### Full validation partition

The notebook also evaluates the already-fitted models on all 42,559 observations in the chronological validation partition, using batched kernel computation.

| Metric (fraud class unless noted) | Quantum fidelity SVM | Classical RBF SVM |
|---|---:|---:|
| Precision | 0.0120 | 0.0660 |
| Recall | 0.8727 | 0.8182 |
| F1-score | 0.0236 | 0.1221 |
| PR-AUC (average precision) | 0.1670 | 0.6328 |
| ROC-AUC | 0.9324 | 0.9491 |
| Balanced accuracy | 0.8897 | 0.9016 |
| Accuracy | 0.9067 | 0.9848 |

The quantum model detects 48 of the 55 fraud cases but produces 3,965 false positives. The classical RBF model detects 45 fraud cases and produces 637 false positives. Thus, the quantum model has higher recall at the default decision threshold, but substantially lower precision and PR-AUC on the full validation set.

**Interpretation:** These results show a recall/false-positive trade-off, not quantum superiority. For a highly imbalanced task, accuracy alone is not sufficient; precision, recall, F1-score, and especially precision-recall analysis are important.

## Setup

### Requirements

- Python environment compatible with the packages listed in `requirements.txt`
- Jupyter Notebook or JupyterLab
- The credit-card dataset at `data/creditcard.csv`

Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Dataset

Download the dataset from [Kaggle: Credit Card Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) Place the credit-card fraud dataset at:

```text
data/creditcard.csv
```

The fraud-detection notebooks read the file using a relative path (`../data/creditcard.csv`). Open/run those notebooks with the `experiments/` directory as the working directory, or update the data path to match your notebook server's working directory.

The dataset is not reproduced in this repository documentation. Ensure that you obtain it from its original source and comply with its terms of use and attribution requirements before redistributing it.

## Running the notebooks

Run the notebooks in this order:

1. `experiments/01_quantum_kernel_svm.ipynb`
2. `experiments/02_fraud_detection_eda.ipynb`
3. `experiments/03_quantum_kernel_fraud_detection.ipynb`

The first notebook focuses on the synthetic experiment. The second and third notebooks use `data/creditcard.csv`.

The third notebook includes a full-validation evaluation with batched kernel computation. Quantum kernel evaluation is computationally more expensive than evaluating a standard classical kernel, so runtime depends on the machine and simulator configuration.

## Limitations and scope

- The quantum circuits are evaluated with PennyLane's statevector simulator; no physical quantum hardware execution is reported.
- The experiments do not establish quantum advantage or quantum speedup.
- The fraud-detection quantum experiment uses a four-qubit, two-layer feature map and a reduced training subset of 866 observations.
- The four PCA components retain 62.03% of the variance in the quantum training subset.
- The chronological test partition is created, but final test-set metrics are not reported in the current notebooks.
- The initial single-split two-moons experiment scales features before splitting; the five-fold experiment fits scaling within each fold and is the more appropriate cross-validation estimate.
- Precision, recall, and F1-score depend on the classification threshold. The reported SVM classification metrics use the estimator's default decision rule.

## Report

A detailed LaTeX report covering the mathematical formulation, methodology, experiments, metrics, discussion, and limitations is available at:

```text
results/QuantumML_Project_Report.pdf
```

## Future work

Possible extensions, not yet completed in the current implementation:

- Compare additional quantum feature maps and entanglement patterns.
- Study the effect of qubit count and circuit depth.
- Investigate kernel concentration and kernel-target alignment across feature maps.
- Evaluate the selected approach on the untouched chronological test partition.
- Study threshold selection and precision-recall trade-offs.
- Explore noisy simulation or execution on available quantum hardware.

## Acknowledgements

This project uses PennyLane for quantum circuit simulation and Scikit-learn for classical machine-learning models and SVM evaluation.
