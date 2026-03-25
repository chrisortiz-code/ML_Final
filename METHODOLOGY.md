# Methodology

COSC 3P96 — Project 5: Clustering and Dimensionality Reduction of Facial Data
Dataset: CelebA | Due: March 25, 2026

---

## 1. Pipeline Overview

```
CelebA Images (178k, 218×178 RGB)
        ↓  resize 32×32, flatten
   (N, 3072) pixel vectors
        │
        ├── BRANCH A: Unsupervised ──────────────────────────────────────────┐
        │   PCA: sweep k ∈ {10, 25, 50, 100, 200}                           │
        │       ↓  fix k=50 for main experiments                             │
        │   KMeans (K sweep 2–12)  ──┬── t-SNE visualization                │
        │   Hierarchical (Ward)    ──┘   (color by cluster + attribute)      │
        │       ↓                                                             │
        │   Eval: silhouette, Davies-Bouldin, ARI/NMI vs Male/Smiling/Young  │
        └────────────────────────────────────────────────────────────────────┘
        │
        └── BRANCH B: Supervised ─────────────────────────────────────────────┐
            PCA (k components) → NumPy MLP → predict Smiling                  │
            Sweep k ∈ {0, 25, 50, 100, 200, 500}                             │
            → accuracy / F1 / AUC drop curve                                  │
            └────────────────────────────────────────────────────────────────┘
```

---

## 2. Branch A — Unsupervised Pipeline

**Primary files:** `celeba_pca_pipeline.py`, `PCA.py`, `kmeans.py`, `hierarchical.py`, `tsne.py`

### Step-by-step

| Step | Action | Config | Output |
|------|--------|--------|--------|
| 1 | Load images, resize, flatten | N=5000, 32×32 RGB | `(5000, 3072)` array |
| 2 | PCA sweep | k ∈ {10, 25, 50, 100, 200} | `scree.png`, `cumvar.png` |
| 3 | Fix k=50 | ≥90% explained variance target | `features_pca.npy` |
| 4 | KMeans sweep | K ∈ {2, …, 12} | `elbow.png`, `silhouette.png` |
| 5 | Final KMeans | K = argmax silhouette | `cluster_labels.npy` |
| 6 | Hierarchical clustering | Ward linkage, N_HC=300 | `dendrogram.png`, 4-panel figure |
| 7 | t-SNE embedding | perp ∈ {5, 15, 30, 50} | `tsne_clusters.png`, `tsne_attr.png` |
| 8 | Evaluate | silhouette + Davies-Bouldin + ARI/NMI | metrics table |

### Experiment grid (fill after runs)

| PCA k | KMeans K | Silhouette | Davies-Bouldin | ARI (Male) | ARI (Smiling) | NMI (Male) |
|-------|----------|------------|----------------|------------|---------------|------------|
| 10    | TBD      | —          | —              | —          | —             | —          |
| 50    | TBD      | —          | —              | —          | —             | —          |
| 100   | TBD      | —          | —              | —          | —             | —          |
| 200   | TBD      | —          | —              | —          | —             | —          |

### Research question A
How does k (compression level) affect unsupervised cluster quality?
Is there a sweet spot where PCA removes noise before it removes discriminative signal?

---

## 3. Branch B — Supervised Information-Loss Analysis

**Primary files:** `neural_net_numpy.py`, `NN_Numpy.py`, `PCA.py`

### Architecture

2-hidden-layer NumPy MLP:
- Input: k-dimensional PCA features (or 3072 raw pixels when k=0)
- Hidden layers: 256 → 256, ReLU activations, He initialization
- Output: 1 unit, Sigmoid activation
- Loss: Binary Cross-Entropy
- Target attribute: `Smiling`
- Splits: N_train=10,000 | N_val=2,000 | N_test=2,000

### Experiment grid (fill after runs)

| k | Input dim | Accuracy | F1 | AUC-ROC | Train time/epoch |
|---|-----------|----------|----|---------|------------------|
| 0 (raw pixels) | 3072 | — | — | — | — |
| 25  | 25  | — | — | — | — |
| 50  | 50  | — | — | — | — |
| 100 | 100 | — | — | — | — |
| 200 | 200 | — | — | — | — |
| 500 | 500 | — | — | — | — |

### Research question B
At what k does accuracy peak? Does PCA act as regularization (noise removal →
better generalization) before information loss degrades performance?

---

## 4. Shared Evaluation Framework

### Intrinsic metrics (Branch A — no ground truth needed)

| Metric | Description | Source |
|--------|-------------|--------|
| **Silhouette score** | Mean (b−a)/max(a,b) per point; range [−1, 1] | `kmeans.py` |
| **Davies-Bouldin index** | Within-cluster / between-cluster scatter ratio; lower is better | `scipy` or scratch |
| **Inertia** | Within-cluster sum of squared distances | `KMeans.inertia_` |

### Extrinsic metrics (Branch A — CelebA attributes as soft ground truth)

| Metric | Description | Attributes used |
|--------|-------------|-----------------|
| **ARI** (Adjusted Rand Index) | Cluster-label agreement corrected for chance; range [−1, 1] | Male, Smiling, Young |
| **NMI** (Normalized Mutual Information) | Information-theoretic alignment; range [0, 1] | Male, Smiling, Young |

### Supervised metrics (Branch B)

| Metric | Notes |
|--------|-------|
| Accuracy, Precision, Recall, F1 | Already implemented in `neural_net_numpy.py` |
| AUC-ROC (trapezoidal) | Already implemented in `neural_net_numpy.py` |
| Training time per epoch | Wall-clock; measure speedup vs. raw-pixel baseline |
| Convergence curves | Loss and accuracy vs. epoch for each k condition |

---

## 5. Cross-Branch Connection

The PCA compression level k appears in both branches. Plotting the two key
metrics on the same axis reveals whether PCA's optimal compression point is
consistent across supervised and unsupervised objectives:

```
y-left:  Silhouette score     (Branch A — cluster quality)
y-right: Test accuracy        (Branch B — supervised performance)
x-axis:  k (number of PCA components retained)
```

**Hypothesis:** If the k that maximizes cluster silhouette also maximizes
supervised accuracy, PCA is capturing the same underlying structure regardless
of whether it is interrogated through clustering or classification. Divergence
would suggest that clustering and attribute-prediction rely on different
geometric structure in the face space.

---

## 6. File Index

| File | Role | Branch |
|------|------|--------|
| `PCA.py` | PCA class (fit, transform, inverse_transform) | A + B |
| `celeba_pca_pipeline.py` | End-to-end Branch A orchestration | A |
| `kmeans.py` | KMeans class + silhouette sweep | A |
| `hierarchical.py` | Agglomerative clustering + dendrogram | A |
| `tsne.py` | t-SNE wrapper + perplexity sweep | A |
| `neural_net_numpy.py` | NumPy MLP implementation | B |
| `NN_Numpy.py` | Branch B sweep orchestration | B |
| `celeba_dataloader.py` | CelebA image + attribute loading | A + B |
