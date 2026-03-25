"""
Agglomerative Hierarchical Clustering — pure numpy.

Supports four linkage criteria via the Lance-Williams distance update:
  'single'   — nearest-neighbour (minimum) distance
  'complete' — farthest-neighbour (maximum) distance
  'average'  — UPGMA (weighted by cluster sizes)
  'ward'     — minimise total within-cluster variance

The fit() method produces a linkage matrix Z of shape (N-1, 4):
    Z[i] = [cluster_a, cluster_b, merge_distance, merged_size]

This is the same format scipy uses, so Z can be passed directly to
scipy.cluster.hierarchy.dendrogram if needed, but this module also
provides a pure-matplotlib dendrogram renderer.

Complexity: O(N^3) time, O(N^2) space.
Recommended: N ≤ 500 for interactive use (N=300 runs in ~2 s on PCA features).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ── Core algorithm ────────────────────────────────────────────────────────────

class AgglomerativeClustering:
    """
    Bottom-up agglomerative hierarchical clustering.

    Parameters
    ----------
    n_clusters : int
        Number of flat clusters to extract via cut_tree after fitting.
    linkage : str
        Distance update rule: 'single' | 'complete' | 'average' | 'ward'

    Attributes
    ----------
    linkage_matrix_ : ndarray (N-1, 4)
        Scipy-compatible linkage matrix recording every merge step.
    labels_ : ndarray (N,)
        Flat cluster assignments after cutting at n_clusters.
    """

    def __init__(self, n_clusters: int = 2, linkage: str = 'ward'):
        if linkage not in ('single', 'complete', 'average', 'ward'):
            raise ValueError(f"linkage must be 'single', 'complete', 'average', or 'ward'; got '{linkage}'")
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.linkage_matrix_: np.ndarray = None
        self.labels_: np.ndarray = None
        self.n_samples_: int = None

    # ── Public interface ──────────────────────────────────────────────────────

    def fit(self, X: np.ndarray) -> 'AgglomerativeClustering':
        """
        Fit hierarchical clustering on X.

        Parameters
        ----------
        X : (N, D) float array
        """
        X = np.asarray(X, dtype=np.float64)
        N = len(X)
        self.n_samples_ = N

        if N < 2:
            raise ValueError("Need at least 2 samples.")
        if self.n_clusters >= N:
            raise ValueError("n_clusters must be < N.")

        # ── Initial pairwise L2 distance matrix ───────────────────────────
        sq  = (X ** 2).sum(axis=1)
        D   = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0))
        np.fill_diagonal(D, np.inf)

        # Cluster metadata
        sizes      = np.ones(N, dtype=np.float64)     # cluster point counts
        active     = np.ones(N, dtype=bool)           # which clusters exist
        cluster_id = np.arange(N, dtype=np.float64)  # current label of each slot
        next_id    = N                                # next new cluster label

        Z = np.zeros((N - 1, 4))

        for step in range(N - 1):
            # ── Find the closest pair of active clusters ──────────────────
            act = np.where(active)[0]
            sub = D[np.ix_(act, act)]
            flat_min = sub.argmin()
            r, c = divmod(flat_min, len(act))
            # canonical order: i < j by index (arbitrary, keeps symmetry)
            i, j = act[min(r, c)], act[max(r, c)]

            d_ij = D[i, j]
            n_i, n_j = sizes[i], sizes[j]
            n_ij = n_i + n_j

            # ── Record merge ──────────────────────────────────────────────
            Z[step] = [cluster_id[i], cluster_id[j], d_ij, n_ij]

            # ── Update distances (Lance-Williams formula) ─────────────────
            for k in act:
                if k == i or k == j:
                    continue
                d_ik = D[i, k]
                d_jk = D[j, k]
                n_k  = sizes[k]

                if self.linkage == 'single':
                    new_d = min(d_ik, d_jk)

                elif self.linkage == 'complete':
                    new_d = max(d_ik, d_jk)

                elif self.linkage == 'average':
                    new_d = (n_i * d_ik + n_j * d_jk) / n_ij

                else:  # ward
                    # Minimise increase in total within-cluster variance.
                    # Lance-Williams update (squared distances, then sqrt):
                    #   d^2(k, {i,j}) = ((n_i+n_k)*d(i,k)^2 + (n_j+n_k)*d(j,k)^2
                    #                    - n_k*d(i,j)^2) / (n_i + n_j + n_k)
                    new_d = np.sqrt(max(
                        ((n_i + n_k) * d_ik**2 + (n_j + n_k) * d_jk**2
                         - n_k * d_ij**2) / (n_ij + n_k),
                        0.0
                    ))

                D[i, k] = D[k, i] = new_d

            # ── Absorb j into i ───────────────────────────────────────────
            sizes[i]      = n_ij
            cluster_id[i] = next_id
            next_id      += 1

            # Deactivate j and reset its distances
            active[j]  = False
            D[j, :]    = np.inf
            D[:, j]    = np.inf
            D[i, i]    = np.inf   # keep self-distance inf

        self.linkage_matrix_ = Z
        self.labels_ = cut_tree(Z, N, self.n_clusters)
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_


# ── Tree utilities ────────────────────────────────────────────────────────────

def cut_tree(Z: np.ndarray, N: int, n_clusters: int) -> np.ndarray:
    """
    Cut the dendrogram to produce flat cluster assignments.

    Uses path-compressed Union-Find to replay the first (N - n_clusters)
    merges; the remaining n_clusters subtree roots become the flat clusters.

    Parameters
    ----------
    Z         : (N-1, 4) linkage matrix
    N         : number of original observations
    n_clusters: desired number of clusters

    Returns
    -------
    labels : (N,) int array (0-indexed cluster IDs)
    """
    n_merges = N - n_clusters          # how many merges to accept
    parent   = np.arange(2 * N - 1)   # node → representative

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]   # path compression
            x = parent[x]
        return x

    for step in range(n_merges):
        a       = int(Z[step, 0])
        b       = int(Z[step, 1])
        new_node = N + step
        parent[find(a)]    = new_node
        parent[find(b)]    = new_node
        parent[new_node]   = new_node

    # Collect the distinct roots that the original N leaves map to
    roots         = sorted({find(i) for i in range(N)})
    root_to_label = {r: idx for idx, r in enumerate(roots)}
    return np.array([root_to_label[find(i)] for i in range(N)])


def _leaf_order(Z: np.ndarray, N: int) -> list:
    """
    Return the left-to-right DFS leaf ordering implied by the linkage tree.
    """
    left_child  = {N + i: int(Z[i, 0]) for i in range(N - 1)}
    right_child = {N + i: int(Z[i, 1]) for i in range(N - 1)}

    def dfs(node):
        if node < N:
            return [node]
        return dfs(left_child[node]) + dfs(right_child[node])

    root = N + N - 2          # final merged node
    return dfs(root)


# ── Dendrogram rendering ──────────────────────────────────────────────────────

def plot_dendrogram(
    Z: np.ndarray,
    N: int,
    ax=None,
    n_clusters: int = None,
    title: str = 'Dendrogram',
    leaf_labels=None,
    color_leaves: bool = True,
):
    """
    Draw a pure-matplotlib dendrogram from a linkage matrix.

    Best for N ≤ 500.  For larger datasets, subsample before fitting.

    Parameters
    ----------
    Z          : (N-1, 4) linkage matrix from AgglomerativeClustering.fit()
    N          : number of original observations
    ax         : matplotlib Axes (created if None)
    n_clusters : if given, draws a horizontal cut-line and colours each
                 subtree by its flat-cluster assignment
    title      : axes title
    leaf_labels: list of N strings for x-axis ticks (hidden if N > 50)
    color_leaves: colour the leaf tick-marks by flat cluster (if n_clusters set)

    Returns
    -------
    ax : the Axes containing the dendrogram
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(max(8, N // 10), 5))

    # ── Precompute x / y positions ────────────────────────────────────────
    order   = _leaf_order(Z, N)
    x_pos   = {leaf: float(i) for i, leaf in enumerate(order)}

    # Internal nodes: x = midpoint of children
    for step in range(N - 1):
        node = N + step
        a, b = int(Z[step, 0]), int(Z[step, 1])
        x_pos[node] = (x_pos[a] + x_pos[b]) / 2.0

    # Node heights = merge distance
    node_h = {i: 0.0 for i in range(N)}
    for step in range(N - 1):
        node_h[N + step] = float(Z[step, 2])

    # ── Optional: colour by flat cluster ─────────────────────────────────
    if n_clusters is not None:
        labels    = cut_tree(Z, N, n_clusters)
        leaf_clr  = plt.get_cmap('tab10', n_clusters)
        # Map each leaf to its cluster colour
        leaf_color = {leaf: leaf_clr(labels[leaf]) for leaf in range(N)}

        # Propagate colour upwards: an internal node gets a colour only if
        # ALL its leaves share the same cluster, else use grey.
        def subtree_color(node):
            if node < N:
                return leaf_color[node]
            ca = subtree_color(int(Z[node - N, 0]))
            cb = subtree_color(int(Z[node - N, 1]))
            return ca if ca == cb else (0.5, 0.5, 0.5, 1.0)

        node_color = {}
        for step in range(N - 1):
            node = N + step
            node_color[node] = subtree_color(node)
    else:
        labels     = None
        node_color = {N + s: 'steelblue' for s in range(N - 1)}

    # ── Draw U-shapes ─────────────────────────────────────────────────────
    for step in range(N - 1):
        node = N + step
        a, b = int(Z[step, 0]), int(Z[step, 1])
        d    = node_h[node]
        xa, ya = x_pos[a], node_h[a]
        xb, yb = x_pos[b], node_h[b]
        color  = node_color[node]
        ax.plot([xa, xa, xb, xb], [ya, d, d, yb],
                color=color, linewidth=0.9)

    # ── Cut line ──────────────────────────────────────────────────────────
    if n_clusters is not None:
        # Cut height = just below the n_clusters-th largest merge distance
        cut_h = Z[N - n_clusters - 1, 2]
        ax.axhline(cut_h, color='red', linestyle='--', linewidth=1.4,
                   label=f'cut → {n_clusters} clusters  (h={cut_h:.3f})')
        ax.legend(fontsize=8)

        # Coloured cluster legend patches
        patches = [mpatches.Patch(color=leaf_clr(c), label=f'Cluster {c}')
                   for c in range(n_clusters)]
        ax.legend(handles=patches, fontsize=7, loc='upper left',
                  title=f'{n_clusters} clusters')
        ax.axhline(cut_h, color='red', linestyle='--', linewidth=1.4,
                   zorder=5)

    # ── Axes decoration ───────────────────────────────────────────────────
    ax.set_ylabel('Merge Distance')
    ax.set_title(title)
    ax.set_xlim(-0.5, N - 0.5)

    if leaf_labels is not None and N <= 50:
        ax.set_xticks(list(range(N)))
        ax.set_xticklabels([str(leaf_labels[o]) for o in order],
                           rotation=90, fontsize=7)
    else:
        ax.set_xticks([])
        ax.set_xlabel(f'N = {N} observations  (leaf labels hidden for readability)')

    return ax


# ── Sanity check ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    # Three clear clusters in 5-D
    X = np.vstack([
        rng.normal([0,  0], 0.4, (40, 5)),
        rng.normal([5,  0], 0.4, (40, 5)),
        rng.normal([2, 4],  0.4, (40, 5)),
    ])
    true_labels = np.repeat([0, 1, 2], 40)

    for link in ('single', 'complete', 'average', 'ward'):
        hc = AgglomerativeClustering(n_clusters=3, linkage=link)
        hc.fit(X)
        acc_labels = hc.labels_
        # Simple purity check (best-case permutation)
        from collections import Counter
        purity = sum(
            Counter(true_labels[acc_labels == c]).most_common(1)[0][1]
            for c in range(3)
        ) / len(X)
        print(f'{link:10s}  purity={purity:.3f}')

    # Plot Ward dendrogram
    hc_ward = AgglomerativeClustering(n_clusters=3, linkage='ward').fit(X)
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_dendrogram(hc_ward.linkage_matrix_, len(X), ax=ax,
                    n_clusters=3, title='Ward Dendrogram (sanity check)')
    fig.tight_layout()
    fig.savefig('dendrogram_test.png', dpi=120)
    plt.show()
    print('Saved dendrogram_test.png')
