"""
Vanilla t-SNE (van der Maaten & Hinton 2008) — pure numpy.

Reference: https://lvdmaaten.github.io/tsne/
"""

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _pairwise_sq_distances(X: np.ndarray) -> np.ndarray:
    """Squared Euclidean pairwise distances. Returns (N, N)."""
    sum_sq = (X ** 2).sum(axis=1)
    D = sum_sq[:, None] + sum_sq[None, :] - 2.0 * (X @ X.T)
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


def _compute_P(D_sq: np.ndarray, perplexity: float,
               tol: float = 1e-5, max_iter: int = 50) -> np.ndarray:
    """
    Compute the (N, N) joint probability matrix P.

    For each row i, binary-searches for sigma_i such that
    the perplexity of the conditional distribution equals the target.
    Then symmetrises and normalises.
    """
    N = D_sq.shape[0]
    target_H = np.log(perplexity)  # target Shannon entropy (nats)
    P_cond = np.zeros((N, N), dtype=np.float64)

    for i in range(N):
        d = D_sq[i].copy()
        d[i] = np.inf   # exclude self

        lo, hi = -np.inf, np.inf
        beta = 1.0       # beta = 1 / (2 sigma^2)

        for _ in range(max_iter):
            e = np.exp(-d * beta)
            e_sum = e.sum() or 1e-10
            p_i = e / e_sum
            H = -np.dot(p_i, np.log(p_i + 1e-10))

            if abs(H - target_H) < tol:
                break
            if H < target_H:   # perplexity too low → widen gaussian → decrease beta
                hi = beta
                beta = (beta + lo) / 2.0 if lo != -np.inf else beta / 2.0
            else:              # perplexity too high → sharpen gaussian → increase beta
                lo = beta
                beta = (beta + hi) / 2.0 if hi != np.inf else beta * 2.0

        P_cond[i] = p_i

    # Symmetrise and normalise → joint distribution over pairs
    P = (P_cond + P_cond.T) / (2.0 * N)
    return np.maximum(P, 1e-12)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class TSNE:
    """
    t-SNE dimensionality reduction.

    Parameters
    ----------
    n_components    : output dimensions (2 for visualisation)
    perplexity      : effective number of neighbours (5–50)
    n_iter          : gradient-descent steps
    learning_rate   : step size (100–1000 typical)
    momentum_switch : iteration at which momentum increases
    exaggeration    : early-exaggeration factor (first ~100 iters)
    metric          : 'euclidean' | 'precomputed'
                      'precomputed' → X is an (N, N) distance matrix
    verbose         : print KL every N iters (0 = silent)
    random_state    : numpy seed
    """

    def __init__(
        self,
        n_components: int = 2,
        perplexity: float = 30.0,
        n_iter: int = 1000,
        learning_rate: float = 200.0,
        momentum_switch: int = 250,
        exaggeration: float = 4.0,
        exaggeration_stop: int = 100,
        metric: str = 'euclidean',
        verbose: int = 100,
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.perplexity = perplexity
        self.n_iter = n_iter
        self.learning_rate = learning_rate
        self.momentum_switch = momentum_switch
        self.exaggeration = exaggeration
        self.exaggeration_stop = exaggeration_stop
        self.metric = metric
        self.verbose = verbose
        self.random_state = random_state

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=np.float64)
        N = X.shape[0]

        # ── High-dim affinities ────────────────────────────────────────────
        if self.verbose:
            print(f'[t-SNE] Computing affinities for {N} points...')

        if self.metric == 'precomputed':
            D_sq = X ** 2
        else:
            D_sq = _pairwise_sq_distances(X)

        P = _compute_P(D_sq, self.perplexity)

        # ── Initialise embedding ───────────────────────────────────────────
        Y = rng.normal(0.0, 1e-4, size=(N, self.n_components))
        velocity = np.zeros_like(Y)

        if self.verbose:
            print(f'[t-SNE] Running {self.n_iter} gradient-descent iterations...')

        # ── Gradient descent ───────────────────────────────────────────────
        for it in range(self.n_iter):
            # Low-dim affinities: Student-t kernel (df = 1)
            D_low = _pairwise_sq_distances(Y)
            num = 1.0 / (1.0 + D_low)
            np.fill_diagonal(num, 0.0)
            Q = num / num.sum()
            Q = np.maximum(Q, 1e-12)

            # Early exaggeration
            P_eff = P * self.exaggeration if it < self.exaggeration_stop else P

            # Gradient (matrix form, avoids (N, N, D) tensor)
            #   dC/dY_i = 4 * sum_j (P_ij - Q_ij) * num_ij * (Y_i - Y_j)
            #           = 4 * (Y_i * row_i - A @ Y)_i   where A = (P-Q)*num
            A = (P_eff - Q) * num
            row_sums = A.sum(axis=1)
            grad = 4.0 * (Y * row_sums[:, None] - A @ Y)

            # Momentum schedule
            mom = 0.5 if it < self.momentum_switch else 0.8
            velocity = mom * velocity - self.learning_rate * grad
            Y += velocity
            Y -= Y.mean(axis=0)   # keep centred

            if self.verbose and (it + 1) % self.verbose == 0:
                kl = float((P_eff * np.log(P_eff / Q)).sum())
                print(f'  iter {it+1:>4}/{self.n_iter}   KL = {kl:.4f}')

        if self.verbose:
            print('[t-SNE] Done.')

        return Y.astype(np.float32)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import time

    rng = np.random.default_rng(0)
    # Three well-separated clusters in 10-D
    X = np.vstack([
        rng.normal([0] * 10, 0.5, (100, 10)),
        rng.normal([5] * 10, 0.5, (100, 10)),
        rng.normal([10] * 10, 0.5, (100, 10)),
    ])
    labels = np.repeat([0, 1, 2], 100)

    t0 = time.time()
    Y = TSNE(n_iter=500, verbose=100).fit_transform(X)
    print(f'\nTotal time: {time.time() - t0:.1f}s')
    print(f'Embedding shape: {Y.shape}')

    # Check clusters are separated in 2D
    for c in range(3):
        m = Y[labels == c].mean(axis=0)
        print(f'  Cluster {c} centroid: ({m[0]:.2f}, {m[1]:.2f})')
