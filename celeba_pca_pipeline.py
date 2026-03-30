"""
Unsupervised pipeline: CelebA pixel features → PCA → KMeans → Hierarchical → t-SNE

Outputs (saved to OUT_DIR):
  scree.png              — variance explained per component
  cumvar.png             — cumulative variance with 90 / 95 % thresholds
  reconstruction.png     — original vs. PCA-reconstructed faces
  elbow.png              — KMeans inertia vs. K
  silhouette.png         — mean silhouette score vs. K
  dendrogram.png         — Ward agglomerative dendrogram (N_HC subset)
  dendrogram_4panel.png  — dendrograms for all 4 linkage methods
  hc_labels.npy          — hierarchical cluster assignments (N_HC,)
  tsne_clusters.png      — t-SNE coloured by cluster label
  tsne_attr.png          — t-SNE coloured by ground-truth attribute
  features_pca.npy       — PCA-reduced features  (N, PCA_K)
  cluster_labels.npy     — KMeans assignments     (N,)
  tsne_embedding.npy     — 2-D t-SNE coordinates  (N_TSNE, 2)

Usage:
  python celeba_pca_pipeline.py
  python celeba_pca_pipeline.py --n-images 5000 --pca-k 100 --k-clusters 10
"""

import argparse
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from celeba_dataloader import CelebADataset, ATTR_NAMES
from PCA import PCA
from kmeans import KMeans, elbow_curve, silhouette_score
from hierarchical import AgglomerativeClustering, plot_dendrogram
from tsne import TSNE


# ── Defaults ──────────────────────────────────────────────────────────────────

DATA_DIR  = "C:\\Users\\Chris\\OneDrive\\Brock\\Y3\\S2\\396\\Project\\celeba_data"
OUT_DIR       = 'report/outputs/pca_pipeline'
N_IMAGES      = 5000    # images loaded for PCA + KMeans
N_TSNE        = 1000    # subset used for t-SNE (O(N^2) per iter)
IMG_SIZE      = 64      # resize → 32×32×3 = 3 072 pixel dims
PCA_K         = 50      # principal components to keep
K_RANGE       = range(2, 13)  # sweep for elbow / silhouette plots
K_CLUSTERS    = 8       # final KMeans K
ATTR_COLOR    = 'Male'  # ground-truth attribute to colour the t-SNE plot
TSNE_PERP     = 30.0
N_RECONSTRUCT = 6       # faces shown in reconstruction figure
N_HC          = 300     # subset size for hierarchical clustering (O(N^3))


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='CelebA unsupervised pipeline')
    p.add_argument('--data-dir',   default=DATA_DIR)
    p.add_argument('--out-dir',    default=OUT_DIR)
    p.add_argument('--n-images',   type=int,   default=N_IMAGES)
    p.add_argument('--n-tsne',     type=int,   default=N_TSNE)
    p.add_argument('--img-size',   type=int,   default=IMG_SIZE)
    p.add_argument('--pca-k',      type=int,   default=PCA_K)
    p.add_argument('--k-clusters', type=int,   default=K_CLUSTERS)
    p.add_argument('--attr-color', default=ATTR_COLOR,
                   choices=ATTR_NAMES)
    p.add_argument('--tsne-perp',  type=float, default=TSNE_PERP)
    return p.parse_args()


# ── Step 1: load images ───────────────────────────────────────────────────────

def load_pixel_features(data_dir, n, img_size):
    """
    Load n CelebA training images, resize to img_size×img_size, flatten.

    Returns
    -------
    X : float32 ndarray (N, img_size*img_size*3)  values in [0, 1]
    A : float32 ndarray (N, 40)                   binary attribute labels
    """
    import torchvision.transforms as T

    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),    # → float32 (3, H, W) in [0, 1]
    ])
    dataset = CelebADataset(
        data_dir=data_dir, split='train',
        transform=transform, attr_names=ATTR_NAMES,
    )
    n = min(n, len(dataset))
    D = img_size * img_size * 3
    print(f'Loading {n} images at {img_size}×{img_size} → {D} pixel dims ...')
    t0 = time.time()

    X = np.empty((n, D), dtype=np.float32)
    A = np.empty((n, len(ATTR_NAMES)), dtype=np.float32)
    for i in range(n):
        img, attrs = dataset[i]
        X[i] = img.numpy().reshape(-1)
        A[i] = attrs.numpy()

    print(f'  Done in {time.time() - t0:.1f}s  —  X.shape={X.shape}')
    return X, A


# ── Step 2: PCA plots ─────────────────────────────────────────────────────────

def plot_scree(pca, out_dir, k_chosen, n_show=80):
    ratios = pca.explained_variance_ratio_full_
    n_show = min(n_show, len(ratios))
    comps  = np.arange(1, n_show + 1)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(comps, ratios[:n_show] * 100, color='steelblue', alpha=0.85)
    ax.axvline(k_chosen, color='red', linestyle='--', linewidth=1.5,
               label=f'chosen k={k_chosen}')
    ax.set_xlabel('Principal Component')
    ax.set_ylabel('Variance Explained (%)')
    ax.set_title('Scree Plot')
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, 'scree.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved {path}')


def plot_cumvar(pca, out_dir, k_chosen):
    ratios = pca.explained_variance_ratio_full_
    cumvar = np.cumsum(ratios) * 100
    comps  = np.arange(1, len(cumvar) + 1)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(comps, cumvar, color='steelblue', linewidth=1.5)
    ax.axhline(90, color='darkorange', linestyle='--', label='90 %')
    ax.axhline(95, color='green',      linestyle='--', label='95 %')
    ax.axvline(k_chosen, color='red',  linestyle='--', linewidth=1.5,
               label=f'chosen k={k_chosen}')
    ax.set_xlabel('Number of Components')
    ax.set_ylabel('Cumulative Variance Explained (%)')
    ax.set_title('Cumulative Explained Variance')
    ax.set_xlim(1, len(cumvar))
    ax.set_ylim(0, 101)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, 'cumvar.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved {path}')


def plot_reconstruction(X, pca, out_dir, img_size, n_show=6):
    n_show = min(n_show, len(X))
    rng    = np.random.default_rng(0)
    idx    = rng.choice(len(X), n_show, replace=False)

    Z     = pca.transform(X[idx].astype(np.float64))
    X_rec = np.clip(pca.inverse_transform(Z), 0.0, 1.0).astype(np.float32)

    fig, axes = plt.subplots(2, n_show, figsize=(n_show * 2, 4))
    for col in range(n_show):
        orig = X[idx[col]].reshape(3, img_size, img_size).transpose(1, 2, 0)
        rec  = X_rec[col].reshape(3, img_size, img_size).transpose(1, 2, 0)
        axes[0, col].imshow(orig)
        axes[0, col].axis('off')
        axes[1, col].imshow(rec)
        axes[1, col].axis('off')

    axes[0, 0].set_ylabel('Original',      fontsize=9)
    axes[1, 0].set_ylabel('Reconstructed', fontsize=9)
    fig.suptitle(f'PCA Reconstruction  (k={pca.k})', y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, 'reconstruction.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved {path}')


# ── Step 3: KMeans elbow + silhouette ─────────────────────────────────────────

def plot_elbow(Z, k_range, out_dir):
    print(f'Elbow curve  k={min(k_range)}..{max(k_range)} ...')
    ks, inertias = elbow_curve(Z, k_range)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, inertias, 'o-', color='steelblue')
    ax.set_xlabel('Number of Clusters K')
    ax.set_ylabel('Inertia (within-cluster SSE)')
    ax.set_title('KMeans Elbow Plot')
    ax.set_xticks(ks)
    fig.tight_layout()
    path = os.path.join(out_dir, 'elbow.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved {path}')
    return ks, inertias


def plot_silhouette(Z, k_range, out_dir):
    print(f'Silhouette scores  k={min(k_range)}..{max(k_range)} ...')
    ks     = list(k_range)
    scores = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42)
        labels = km.fit(Z).labels_
        s = silhouette_score(Z, labels)
        scores.append(s)
        print(f'  silhouette k={k:2d}  score={s:.4f}')

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, scores, 'o-', color='darkorange')
    ax.set_xlabel('Number of Clusters K')
    ax.set_ylabel('Mean Silhouette Score')
    ax.set_title('KMeans Silhouette Score vs. K')
    ax.set_xticks(ks)
    fig.tight_layout()
    path = os.path.join(out_dir, 'silhouette.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved {path}')
    return ks, scores


# ── Step 4: Hierarchical clustering ──────────────────────────────────────────

def run_hierarchical(Z_pca, out_dir, n_clusters, n_hc=300):
    """
    Fit agglomerative clustering on a subset of PCA features and plot dendrograms.

    Produces:
      dendrogram.png        — Ward dendrogram with cut line at n_clusters
      dendrogram_4panel.png — one dendrogram per linkage method (comparison)

    Parameters
    ----------
    Z_pca      : (N, pca_k) full PCA-reduced feature matrix
    out_dir    : output directory
    n_clusters : number of flat clusters to mark on the dendrogram
    n_hc       : subset size (algorithm is O(N^3); 200-400 is practical)

    Returns
    -------
    labels : (n_hc,) cluster assignments from Ward linkage
    """
    n_hc  = min(n_hc, len(Z_pca))
    Z_sub = Z_pca[:n_hc]

    print(f'Fitting hierarchical clustering on {n_hc} points ...')

    # ── 1. Ward dendrogram with cut line ─────────────────────────────────
    t0 = time.time()
    hc_ward = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    hc_ward.fit(Z_sub)
    print(f'  Ward done in {time.time() - t0:.1f}s')

    fig, ax = plt.subplots(figsize=(12, 5))
    plot_dendrogram(
        hc_ward.linkage_matrix_, n_hc, ax=ax,
        n_clusters=n_clusters,
        title=f'Ward Agglomerative Dendrogram  (N={n_hc}, k={n_clusters})',
    )
    fig.tight_layout()
    path = os.path.join(out_dir, 'dendrogram.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved {path}')

    np.save(os.path.join(out_dir, 'hc_labels.npy'), hc_ward.labels_)
    print(f'  Saved hc_labels.npy')

    # ── 2. Four-panel comparison across linkage methods ───────────────────
    linkages = ['single', 'complete', 'average', 'ward']
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    for ax_i, link in zip(axes, linkages):
        t0 = time.time()
        hc = AgglomerativeClustering(n_clusters=n_clusters, linkage=link)
        hc.fit(Z_sub)
        print(f'  {link:8s} done in {time.time() - t0:.1f}s')
        plot_dendrogram(
            hc.linkage_matrix_, n_hc, ax=ax_i,
            n_clusters=n_clusters,
            title=f'{link.capitalize()} linkage',
        )
    fig.suptitle(f'Hierarchical Clustering — Linkage Comparison  (N={n_hc}, k={n_clusters})',
                 fontsize=11, y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, 'dendrogram_4panel.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved {path}')

    # ── 3. Print cluster size summary ─────────────────────────────────────
    unique_c, counts = np.unique(hc_ward.labels_, return_counts=True)
    print('  HC cluster sizes (Ward):',
          dict(zip(unique_c.tolist(), counts.tolist())))

    return hc_ward.labels_


# ── Step 5: t-SNE scatter plots ───────────────────────────────────────────────

def _scatter(ax, Y, color_vals, cmap, is_categorical):
    if is_categorical:
        unique_vals = np.unique(color_vals)
        cmap_fn = plt.get_cmap(cmap, len(unique_vals))
        for i, v in enumerate(unique_vals):
            mask = color_vals == v
            ax.scatter(Y[mask, 0], Y[mask, 1], c=[cmap_fn(i)],
                       s=6, alpha=0.6, label=str(v))
        ax.legend(title='Label', markerscale=2, fontsize=8)
    else:
        sc = ax.scatter(Y[:, 0], Y[:, 1], c=color_vals,
                        cmap=cmap, s=6, alpha=0.6)
        plt.colorbar(sc, ax=ax)


def plot_tsne(Y, color_vals, title, fname, out_dir,
              cmap='tab10', is_categorical=True):
    fig, ax = plt.subplots(figsize=(7, 6))
    _scatter(ax, Y, color_vals, cmap, is_categorical)
    ax.set_title(title)
    ax.set_xlabel('t-SNE dim 1')
    ax.set_ylabel('t-SNE dim 2')
    fig.tight_layout()
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved {path}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    # ── 1. Load pixel features ────────────────────────────────────────────────
    print('=' * 60)
    print('Step 1 — Load images')
    print('=' * 60)
    X, A = load_pixel_features(args.data_dir, args.n_images, args.img_size)
    N = len(X)

    # ── 2. PCA ────────────────────────────────────────────────────────────────
    print('\n' + '=' * 60)
    print('Step 2 — PCA')
    print('=' * 60)
    print(f'Fitting PCA  k={args.pca_k}  on {N} samples × {X.shape[1]} features ...')
    t0  = time.time()
    pca = PCA(k=args.pca_k)
    Z   = pca.fit_transform(X.astype(np.float64))   # (N, pca_k)
    print(f'  Done in {time.time() - t0:.1f}s')

    cumvar = np.cumsum(pca.explained_variance_ratio_full_)
    var_k  = cumvar[args.pca_k - 1] * 100
    k90    = int(np.searchsorted(cumvar, 0.90)) + 1
    k95    = int(np.searchsorted(cumvar, 0.95)) + 1
    print(f'  Top-{args.pca_k} components explain {var_k:.1f}% of variance')
    print(f'  90% variance needs k≥{k90},  95% needs k≥{k95}')

    print('\nGenerating PCA plots ...')
    plot_scree(pca, args.out_dir, args.pca_k)
    plot_cumvar(pca, args.out_dir, args.pca_k)
    plot_reconstruction(X, pca, args.out_dir, args.img_size, n_show=N_RECONSTRUCT)

    np.save(os.path.join(args.out_dir, 'features_pca.npy'), Z.astype(np.float32))
    print(f'  Saved features_pca.npy  shape={Z.shape}')

    # ── 3. KMeans evaluation ──────────────────────────────────────────────────
    print('\n' + '=' * 60)
    print('Step 3 — KMeans evaluation')
    print('=' * 60)

    # Use a subset for silhouette (O(N^2))
    sil_n  = min(1500, N)
    Z_eval = Z[:sil_n]

    plot_elbow(Z_eval, K_RANGE, args.out_dir)
    plot_silhouette(Z_eval, K_RANGE, args.out_dir)

    # Final KMeans on full feature set
    print(f'\nFitting final KMeans  k={args.k_clusters}  on {N} points ...')
    km = KMeans(n_clusters=args.k_clusters, random_state=42, verbose=True)
    km.fit(Z)
    cluster_labels = km.labels_
    print(f'  Inertia={km.inertia_:.2f}  converged in {km.n_iter_} iters')

    unique_c, counts = np.unique(cluster_labels, return_counts=True)
    print('  Cluster sizes:', dict(zip(unique_c.tolist(), counts.tolist())))

    np.save(os.path.join(args.out_dir, 'cluster_labels.npy'), cluster_labels)
    print(f'  Saved cluster_labels.npy')

    # ── 4. Hierarchical clustering ────────────────────────────────────────────
    print('\n' + '=' * 60)
    print('Step 4 — Hierarchical clustering (agglomerative)')
    print('=' * 60)
    run_hierarchical(Z, args.out_dir, n_clusters=args.k_clusters, n_hc=N_HC)

    # ── 5. t-SNE ──────────────────────────────────────────────────────────────
    print('\n' + '=' * 60)
    print('Step 5 — t-SNE')
    print('=' * 60)

    tsne_n    = min(args.n_tsne, N)
    idx_tsne  = rng.choice(N, tsne_n, replace=False)
    Z_tsne    = Z[idx_tsne]
    lbl_tsne  = cluster_labels[idx_tsne]

    attr_idx  = ATTR_NAMES.index(args.attr_color)
    attr_tsne = A[idx_tsne, attr_idx].astype(int)

    print(f'Running t-SNE on {tsne_n} points  (perplexity={args.tsne_perp}) ...')
    t0   = time.time()
    tsne = TSNE(perplexity=args.tsne_perp, n_iter=1000, verbose=100)
    Y    = tsne.fit_transform(Z_tsne)
    print(f'  Done in {time.time() - t0:.1f}s')

    np.save(os.path.join(args.out_dir, 'tsne_embedding.npy'), Y)
    print(f'  Saved tsne_embedding.npy  shape={Y.shape}')

    print('\nGenerating t-SNE plots ...')
    plot_tsne(
        Y, lbl_tsne,
        title=f't-SNE coloured by KMeans cluster  (k={args.k_clusters})',
        fname='tsne_clusters.png',
        out_dir=args.out_dir,
        cmap='tab10', is_categorical=True,
    )
    plot_tsne(
        Y, attr_tsne,
        title=f't-SNE coloured by attribute "{args.attr_color}"',
        fname='tsne_attr.png',
        out_dir=args.out_dir,
        cmap='RdBu', is_categorical=True,
    )

    print('\n' + '=' * 60)
    print(f'All done.  Outputs in: {args.out_dir}')
    print('=' * 60)


if __name__ == '__main__':
    main()
