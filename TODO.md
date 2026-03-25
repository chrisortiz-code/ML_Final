# COSC 3P96 — Project 5 TODO
**Deadline: March 25, 2026 @ 11:59 PM**

Legend: `[ ]` pending · `[~]` in progress · `[x]` done

---

## Overall

- [x] Transfer code files (kmeans, tsne written from scratch; knn, dataloader, tsne-viz done)
- [ ] Collect all outputs (plots, tables, metrics) into the final PDF
- [ ] Write all sections in `report.tex`
- [ ] Presentation slides

---

## `celeba_dataloader.py` ✅

- [x] Dataset class with configurable split (train/val/test)
- [x] Attribute loading + label vector
- [x] Prevalence stats per attribute
- [x] Ready for use by all downstream scripts

---

## `PCA.py` ✅

- [x] Centre the data (subtract mean)
- [x] SVD / eigen-decomposition (`fit`)
- [x] `transform` (project to reduced space)
- [x] `fit_transform` convenience method
- [x] `inverse_transform(Z)` → `Z @ components_.T + mean_`
- [x] `explained_variance_ratio_full_` stored for scree plots
- [ ] Scree plot — produced by `celeba_pca_pipeline.py`
- [ ] Cumulative explained variance plot — produced by `celeba_pca_pipeline.py`
- [ ] Reconstruction figure — produced by `celeba_pca_pipeline.py`

---

## `kmeans.py` ✅

- [x] k-means++ initialisation
- [x] Assignment step (nearest centroid by L2)
- [x] Update step (recompute means)
- [x] Convergence stopping condition
- [x] Inertia tracking
- [x] `elbow_curve(X, k_range)` — fits KMeans for each k, returns inertias
- [x] `silhouette_score(X, labels)` — vectorised O(N²) implementation
- [ ] Elbow + silhouette plots — produced by `celeba_pca_pipeline.py`
- [ ] Plot representative images per cluster

---

## `tsne.py` ✅

- [x] Pairwise affinity with perplexity binary search
- [x] Momentum-based gradient descent
- [x] 2-D embedding output
- [ ] Perplexity sweep (5, 15, 30, 50) for report figures
- [ ] Save figures for report

---

## `knn.py` ✅

- [x] Hamming distance (for binary attribute vectors)
- [x] Euclidean distance
- [x] `fit` / `predict` / `score`

---

## `celeba_tsne.py` (interactive visualisation) ✅

- [x] Interactive HTML with Bokeh
- [x] Image hover tooltips
- [x] Colour by ground-truth attribute
- [x] Colour by cluster label

---

## `hierarchical.py` ✅

- [x] `AgglomerativeClustering` class — Ward / single / complete / average linkage
- [x] Lance-Williams distance update (correct formula for all 4 methods)
- [x] `cut_tree(Z, N, n_clusters)` — Union-Find flat label extraction
- [x] `plot_dendrogram(Z, N, ax, ...)` — pure-matplotlib U-shape renderer
- [x] Cut-line drawn at chosen K with coloured subtrees
- [x] Integrated into `celeba_pca_pipeline.py` (Step 4: Ward + 4-panel comparison)

---

## `celeba_pca_pipeline.py` — pixel-feature pipeline 🟡

End-to-end script connecting PCA → KMeans → t-SNE on **raw pixel features**:

- [x] Load N images, flatten to (N, H×W×3) pixel vectors
- [x] Fit PCA → scree + cumulative variance plots + reconstruction figure
- [x] Save PCA-reduced features (`features_pca.npy`)
- [x] Elbow plot + silhouette scores
- [x] Final KMeans fit → save cluster labels (`cluster_labels.npy`)
- [x] Hierarchical clustering step: Ward dendrogram + 4-linkage comparison panel
- [x] t-SNE on PCA-reduced features → colour by cluster + by ground-truth attribute
- [x] Save t-SNE embedding (`tsne_embedding.npy`)
- [ ] Run the script end-to-end and verify outputs

---

## `NN_Numpy.py` + `neural_net_numpy.py` ✅

`NN_Numpy.py` (model classes):
- [x] `LinearLayer` — He init, manual weight update
- [x] `ReLU`, `Sigmoid` activation classes
- [x] `NeuralNetwork` — `n_hidden` layers, `binary` mode (sigmoid + BCE)
- [x] `train_step` — returns scalar loss, correct BCE gradient
- [x] `predict_proba`, `evaluate` — return (loss, accuracy)

`neural_net_numpy.py` (training script):
- [x] `--pca-k` arg controls input dimension (0 = raw 3072-dim pixels)
- [x] Loads CelebA train/val/test, flattens images, applies PCA
- [x] Full training loop with mini-batch SGD, per-epoch logging
- [x] Metrics from scratch: accuracy, precision, recall, F1, AUC-ROC
- [x] Saves loss + accuracy curves per k
- [x] `--sweep` mode: loops over k=[0,25,50,100,200,500], plots 3-panel comparison
- [ ] Run end-to-end and verify outputs

---

## `CNN.py` + `cnn_torch.py` ✅

`CNN.py` (model class):
- [x] `CelebACNN` — 3-channel, configurable `img_size`, BN after each conv
- [x] Three conv blocks → flatten → FC(256) → FC(1) binary logit
- [x] `extract_features()` — 256-dim penultimate embedding (for bonus path)

`cnn_torch.py` (training script):
- [x] `--pca-k` arg: 0 = raw images; >0 = PCA-compress pixels then reconstruct
- [x] Loads CelebA, precomputes PCA-reconstructed images if needed
- [x] Training loop: AdamW + ReduceLROnPlateau + BCEWithLogitsLoss
- [x] Saves best checkpoint by val loss
- [x] Metrics: accuracy, F1, AUC-ROC
- [x] Saves loss + accuracy curves per k
- [x] `--sweep` mode: loops over k=[0,50,100,200], plots 3-panel comparison
- [ ] Run end-to-end and verify outputs

---

## Bonus: PCA on CNN features

Use the trained CNN as a feature extractor; run PCA → KMeans → t-SNE on the
**penultimate-layer embeddings** (~256–512 dims of semantic face representations)
rather than raw pixels (~116k dims of mostly noise).

- [ ] Train `cnn_torch.py` on target attributes (e.g. Male, Smiling, Young)
- [ ] Strip final classification layer → feature extractor mode
- [ ] Pass N images → get (N, D) embedding matrix
- [ ] `PCA.fit_transform()` on embeddings → reduce to k dims
- [ ] `KMeans` on PCA-reduced embeddings
- [ ] `TSNE` on PCA-reduced embeddings
- [ ] Feed into `celeba_tsne.py` → interactive HTML coloured by cluster + attribute
- [ ] Compare cluster purity vs. pixel-feature baseline

---

## Report (`report.tex`)

- [ ] Abstract
- [ ] Introduction
- [ ] Dataset + EDA section (use `celeba_explore.ipynb` figures)
- [ ] PCA background + implementation section
- [ ] PCA trade-offs section (pixel features vs. CNN features)
- [ ] K-Means results + discussion (elbow, silhouette, cluster images)
- [ ] t-SNE visualisation section (perplexity sweep + interactive HTML)
- [ ] Part II motivation
- [ ] Part II methodology
- [ ] Part II results (tables + convergence figures)
- [ ] Part II discussion + conclusions (numpy MLP vs. CNN)
- [ ] Bonus section: PCA on CNN features
- [ ] Overall conclusions
- [ ] Fill `references.bib` with additional sources
- [ ] Remove `\lipsum` and `\todo{}` calls before submission
- [ ] Compile final PDF and verify all figures render

---

## Presentation

- [ ] Slides: problem statement + dataset
- [ ] Slides: PCA intuition + results
- [ ] Slides: K-Means + t-SNE results
- [ ] Slides: Part II motivation + experiments
- [ ] Slides: Bonus — PCA on CNN features
- [ ] Slides: conclusions + future work
- [ ] Rehearse

---

## Cleanup

- [ ] Remove / archive `Stage2Model.py` (imports non-existent `VanillaModel`; leftover from prior project, not needed for Project 5)
