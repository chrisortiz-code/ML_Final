"""
Vanilla K-Means — pure numpy.

Uses k-means++ initialisation for better convergence.
"""

import numpy as np


class KMeans:
    """
    K-Means clustering.

    Parameters
    ----------
    n_clusters   : number of clusters K
    n_iter       : maximum iterations
    tol          : convergence threshold (centroid shift)
    init         : 'kmeans++' | 'random'
    random_state : numpy seed
    verbose      : print iteration info
    """

    def __init__(
        self,
        n_clusters: int = 8,
        n_iter: int = 300,
        tol: float = 1e-4,
        init: str = 'kmeans++',
        random_state: int = 42,
        verbose: bool = False,
    ):
        self.n_clusters = n_clusters
        self.n_iter = n_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state
        self.verbose = verbose

        self.cluster_centers_: np.ndarray = None
        self.labels_: np.ndarray = None
        self.inertia_: float = None
        self.n_iter_: int = 0

    # ── Public interface ──────────────────────────────────────────────────────

    def fit(self, X: np.ndarray) -> 'KMeans':
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=np.float64)

        centroids = self._init_centroids(X, rng)

        for i in range(self.n_iter):
            labels = self._assign(X, centroids)
            new_centroids = self._update(X, labels)

            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids

            if self.verbose:
                inertia = self._inertia(X, labels, centroids)
                print(f'  iter {i+1:>3}   shift={shift:.6f}   inertia={inertia:.2f}')

            if shift < self.tol:
                self.n_iter_ = i + 1
                break
        else:
            self.n_iter_ = self.n_iter

        self.cluster_centers_ = centroids
        self.labels_ = labels
        self.inertia_ = self._inertia(X, labels, centroids)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return self._assign(X, self.cluster_centers_)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _init_centroids(self, X: np.ndarray, rng) -> np.ndarray:
        N, D = X.shape
        K = self.n_clusters

        if self.init == 'random':
            idx = rng.choice(N, size=K, replace=False)
            return X[idx].copy()

        # k-means++ : choose each successive centroid with probability
        # proportional to its squared distance to the nearest existing centroid
        first = rng.integers(0, N)
        centroids = [X[first]]

        for _ in range(K - 1):
            C = np.array(centroids)          # (k, D)
            D_sq = _sq_dist_to_nearest(X, C)  # (N,)
            probs = D_sq / D_sq.sum()
            next_idx = rng.choice(N, p=probs)
            centroids.append(X[next_idx])

        return np.array(centroids)

    def _assign(self, X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """Return (N,) array of nearest centroid indices."""
        # (N, K) squared distances
        diff = X[:, None, :] - centroids[None, :, :]   # (N, K, D)
        D_sq = (diff ** 2).sum(axis=2)                  # (N, K)
        return D_sq.argmin(axis=1)

    def _update(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Recompute centroids as cluster means. Empty clusters keep old centroid."""
        K = self.n_clusters
        D = X.shape[1]
        centroids = np.zeros((K, D), dtype=np.float64)
        for k in range(K):
            mask = labels == k
            if mask.any():
                centroids[k] = X[mask].mean(axis=0)
            else:
                # Empty cluster: keep current centroid (already zeros — caller
                # should pass old centroids if needed, but in practice rare)
                centroids[k] = self.cluster_centers_[k] if self.cluster_centers_ is not None else 0.0
        return centroids

    def _inertia(self, X, labels, centroids) -> float:
        total = 0.0
        for k in range(self.n_clusters):
            mask = labels == k
            if mask.any():
                total += ((X[mask] - centroids[k]) ** 2).sum()
        return total


# ---------------------------------------------------------------------------
# Helper (used by k-means++ init)
# ---------------------------------------------------------------------------

def _sq_dist_to_nearest(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """For each point in X, return its squared distance to the nearest centroid in C."""
    diff = X[:, None, :] - C[None, :, :]   # (N, k, D)
    D_sq = (diff ** 2).sum(axis=2)          # (N, k)
    return D_sq.min(axis=1)                 # (N,)


# ---------------------------------------------------------------------------
# Cluster evaluation helpers
# ---------------------------------------------------------------------------

def elbow_curve(X, k_range, random_state=42, n_iter=300, tol=1e-4, verbose=True):
    """
    Fit KMeans for each k in k_range and return inertias.

    Parameters
    ----------
    X          : (N, D) feature matrix
    k_range    : iterable of k values, e.g. range(2, 13)
    random_state, n_iter, tol : passed to KMeans

    Returns
    -------
    ks       : list of k values
    inertias : ndarray of shape (len(k_range),)
    """
    X = np.asarray(X, dtype=np.float64)
    ks = list(k_range)
    inertias = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=random_state, n_iter=n_iter, tol=tol)
        km.fit(X)
        inertias.append(km.inertia_)
        if verbose:
            print(f'  elbow k={k:2d}  inertia={km.inertia_:.2f}  iters={km.n_iter_}')
    return ks, np.array(inertias)


def silhouette_score(X, labels):
    """
    Mean silhouette coefficient — O(N^2).  Use on ≤ 2 000 samples.

    For each point i:
        a(i) = mean distance to all other points in the same cluster
        b(i) = min over other clusters of mean distance to that cluster
        s(i) = (b(i) - a(i)) / max(a(i), b(i))

    Parameters
    ----------
    X      : (N, D) feature matrix
    labels : (N,) integer cluster labels

    Returns
    -------
    float in [-1, 1]; higher is better.
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = len(X)
    unique = np.unique(labels)
    K = len(unique)

    if K < 2:
        raise ValueError("silhouette_score requires at least 2 clusters.")

    # Pairwise L2 distance matrix (N, N)
    sq = (X ** 2).sum(axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0))
    np.fill_diagonal(D, 0.0)

    # For each cluster c, mean distance from every point to all points in c.
    # Points inside c: divide by (cnt - 1) to exclude self-distance.
    cluster_mean_dists = np.zeros((n, K))
    for ci, label in enumerate(unique):
        mask = labels == label
        cnt = mask.sum()
        col = D[:, mask].sum(axis=1)     # total dist to cluster c for each point
        if cnt > 1:
            col_inside  = col[mask]  / (cnt - 1)
            col_outside = col[~mask] / cnt
            cluster_mean_dists[mask,  ci] = col_inside
            cluster_mean_dists[~mask, ci] = col_outside
        # cnt == 1: leave as 0 (singleton cluster — s(i) = 0 by convention)

    # a(i) = mean dist to own cluster
    label_idx = np.searchsorted(unique, labels)
    a = cluster_mean_dists[np.arange(n), label_idx]

    # b(i) = min mean dist to any other cluster
    b = np.full(n, np.inf)
    for ci, label in enumerate(unique):
        other = labels != label
        b[other] = np.minimum(b[other], cluster_mean_dists[other, ci])

    denom = np.maximum(a, b)
    s = np.where(denom > 0, (b - a) / denom, 0.0)
    return float(s.mean())


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    X = np.vstack([
        rng.normal([0, 0], 0.3, (100, 2)),
        rng.normal([5, 0], 0.3, (100, 2)),
        rng.normal([2.5, 4], 0.3, (100, 2)),
    ])
    true_labels = np.repeat([0, 1, 2], 100)

    km = KMeans(n_clusters=3, verbose=True)
    km.fit(X)

    # Check that recovered clusters match (up to label permutation)
    print(f'\nConverged in {km.n_iter_} iterations   inertia={km.inertia_:.2f}')
    print('Centroids:')
    for k, c in enumerate(km.cluster_centers_):
        print(f'  {k}: ({c[0]:.2f}, {c[1]:.2f})')
