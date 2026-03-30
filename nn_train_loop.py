"""
NumPy MLP training script for CelebA binary attribute prediction.

The number of PCA components (--pca-k) controls input dimensionality:
  --pca-k 0    → raw flattened pixels  (32×32×3 = 3 072 features)
  --pca-k 50   → top-50 PCA components
  --pca-k 100  → top-100 PCA components
  etc.

Usage
-----
Single run:
    python nn_train_loop.py --pca-k 50 --attr Smiling

Sweep k values and compare:
    python nn_train_loop.py --sweep --attr Smiling

Outputs (in --out-dir):
    mlp_k{k}_curves.png    — train/val loss + accuracy curves
    mlp_sweep.png          — test accuracy / F1 / AUC-ROC vs k  (sweep only)
    mlp_k{k}_metrics.txt   — test-set metrics for each k
"""

import argparse
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from celeba_dataloader import CelebADataset, ATTR_NAMES
from PCA import PCA
from NN_Numpy import NeuralNetwork, LinearLayer, ReLU
from Overfitting import OverfitDetector


# ── Defaults ──────────────────────────────────────────────────────────────────

DATA_DIR   = './celeba_data'
OUT_DIR    = 'report/outputs/mlp'
IMG_SIZE   = 32          # resize images to 32×32 before flattening
ATTR       = 'Smiling'
EPOCHS     = 30
LR         = 5e-4
BATCH_SIZE = 128
HIDDEN     = 256         # neurons per hidden layer
N_HIDDEN   = 2           # number of hidden layers
N_TRAIN    = 10_000
N_VAL      = 2_000
N_TEST     = 2_000
SWEEP_KS   = [0, 25, 50, 100, 200, 500]   # 0 = raw pixels


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='NumPy MLP on CelebA + PCA features')
    p.add_argument('--pca-k',    type=int,   default=50,
                   help='PCA components (0 = raw pixels)')
    p.add_argument('--attr',     default=ATTR, choices=ATTR_NAMES,
                   help='Binary attribute to predict')
    p.add_argument('--sweep',    action='store_true',
                   help='Train for all k values in SWEEP_KS and compare')
    p.add_argument('--data-dir', default=DATA_DIR)
    p.add_argument('--out-dir',  default=OUT_DIR)
    p.add_argument('--epochs',   type=int,   default=EPOCHS)
    p.add_argument('--lr',       type=float, default=LR)
    p.add_argument('--batch-sz', type=int,   default=BATCH_SIZE)
    p.add_argument('--hidden',   type=int,   default=HIDDEN)
    p.add_argument('--n-hidden', type=int,   default=N_HIDDEN)
    p.add_argument('--n-train',  type=int,   default=N_TRAIN)
    p.add_argument('--n-val',    type=int,   default=N_VAL)
    p.add_argument('--n-test',   type=int,   default=N_TEST)
    p.add_argument('--img-size',      type=int,   default=IMG_SIZE)
    p.add_argument('--l2',            type=float, default=0.0,
                   help='L2 regularisation strength λ (0 = disabled)')
    p.add_argument('--overfit-window', type=int,   default=0,
                   help='OverfitDetector rolling window (0 = disabled)')
    p.add_argument('--overfit-scale',  type=float, default=2.0,
                   help='OverfitDetector threshold scale multiplier')
    return p.parse_args()


# ── Data loading ──────────────────────────────────────────────────────────────

def load_split(data_dir, split, img_size, attr_name, n_max):
    """
    Load up to n_max images from a CelebA split.

    Parameters
    ----------
    img_size : int or (H, W) tuple
        If int, images are resized to a square (img_size × img_size).
        If tuple (H, W), images are resized to that non-square shape.

    Returns
    -------
    X : float32 (N, H*W*3)  pixel vectors in [0, 1]
    y : float32 (N,)        binary attribute labels {0, 1}
    """
    import torchvision.transforms as T
    if isinstance(img_size, (tuple, list)):
        h, w = img_size
    else:
        h = w = img_size
    transform = T.Compose([T.Resize((h, w)), T.ToTensor()])
    ds = CelebADataset(
        data_dir=data_dir, split=split,
        transform=transform, attr_names=ATTR_NAMES,
    )
    n   = min(n_max, len(ds))
    D   = h * w * 3
    X   = np.empty((n, D),  dtype=np.float32)
    y   = np.empty(n,        dtype=np.float32)
    idx = ATTR_NAMES.index(attr_name)
    for i in range(n):
        img, attrs = ds[i]
        X[i] = img.numpy().reshape(-1)
        y[i] = float(attrs[idx].item())
    return X, y


def apply_pca(X_tr, X_va, X_te, k):
    """
    Fit PCA on X_tr, project all three splits.
    k=0 → return raw features unchanged.

    Returns (Z_tr, Z_va, Z_te, pca_or_None)
    """
    if k == 0 or k >= X_tr.shape[1]:
        Xd = X_tr.astype(np.float64), X_va.astype(np.float64), X_te.astype(np.float64)
        return *Xd, None
    print(f'  Fitting PCA k={k} on {len(X_tr)} samples × {X_tr.shape[1]} dims ...')
    t0  = time.time()
    pca = PCA(k=k)
    Z_tr = pca.fit_transform(X_tr.astype(np.float64))
    Z_va = pca.transform(X_va.astype(np.float64))
    Z_te = pca.transform(X_te.astype(np.float64))
    print(f'  PCA done in {time.time()-t0:.1f}s  '
          f'({np.cumsum(pca.explained_variance_ratio_)[k-1]*100:.1f}% var explained)')
    return Z_tr, Z_va, Z_te, pca


# ── Metrics (all from scratch) ────────────────────────────────────────────────

def _auc_roc(y_true, y_prob):
    """Trapezoidal AUC-ROC."""
    idx = np.argsort(y_prob)[::-1]
    yt  = y_true[idx]
    P   = float(y_true.sum())
    N   = float(len(y_true) - P)
    if P == 0 or N == 0:
        return 0.5
    tpr = np.cumsum(yt) / P
    fpr = np.cumsum(1 - yt) / N
    return float(np.trapz(tpr, fpr))


def compute_metrics(model, X, y):
    """
    Returns dict with accuracy, precision, recall, F1, AUC-ROC.
    All computed from scratch.
    """
    probs = model.predict_proba(X)
    preds = (probs >= 0.5).astype(int)
    y_int = y.astype(int)

    tp = int(np.sum((preds == 1) & (y_int == 1)))
    fp = int(np.sum((preds == 1) & (y_int == 0)))
    fn = int(np.sum((preds == 0) & (y_int == 1)))

    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-10)
    acc  = float(np.mean(preds == y_int))
    auc  = _auc_roc(y, probs)

    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, auc_roc=auc)


# ── Training loop ─────────────────────────────────────────────────────────────

def _save_weights(model):
    return [(l.W.copy(), l.b.copy()) for l in model.layers if isinstance(l, LinearLayer)]

def _load_weights(model, snapshot):
    i = 0
    for l in model.layers:
        if isinstance(l, LinearLayer):
            l.W[:] = snapshot[i][0]
            l.b[:] = snapshot[i][1]
            i += 1


def train(model, X_tr, y_tr, X_va, y_va, epochs, lr, batch_sz,
          overfit_window=0, overfit_scale=2.0):
    """
    Full training loop with optional overfitting detection.

    Uses OverfitDetector (from Overfitting.py): a rolling-window statistical
    test that fires when val loss exceeds mean + scale*std*decay.  The best
    weights seen so far are always restored on early stop.

    Parameters
    ----------
    overfit_window : int
        Window size for OverfitDetector (0 = run all epochs, no detection).
    overfit_scale  : float
        Sensitivity multiplier for the overfitting threshold (default 2.0).

    Returns
    -------
    history   : dict with lists 'tr_loss', 'va_loss', 'tr_acc', 'va_acc'
                and scalar 'stopped_epoch' (None if full run)
    wall_time : float  total seconds
    """
    N        = len(X_tr)
    rng      = np.random.default_rng(42)
    history  = dict(tr_loss=[], va_loss=[], tr_acc=[], va_acc=[],
                    stopped_epoch=None)

    detector     = OverfitDetector(epochs, window=overfit_window,
                                   scale=overfit_scale) if overfit_window > 0 else None
    best_val     = np.inf
    best_weights = None
    t0           = time.time()

    for ep in range(epochs):
        perm = rng.permutation(N)
        Xs, ys = X_tr[perm], y_tr[perm]

        for start in range(0, N, batch_sz):
            model.train_step(Xs[start:start + batch_sz],
                             ys[start:start + batch_sz], lr)

        tr_loss, tr_acc = model.evaluate(X_tr, y_tr)
        va_loss, va_acc = model.evaluate(X_va, y_va)
        history['tr_loss'].append(tr_loss)
        history['va_loss'].append(va_loss)
        history['tr_acc'].append(tr_acc)
        history['va_acc'].append(va_acc)

        # Track best weights so we can restore on overfitting trigger
        if va_loss < best_val:
            best_val     = va_loss
            best_weights = _save_weights(model)

        if (ep + 1) % 5 == 0 or ep == 0:
            print(f'  ep {ep+1:3d}/{epochs}  '
                  f'loss {tr_loss:.4f}/{va_loss:.4f}  '
                  f'acc  {tr_acc:.4f}/{va_acc:.4f}')

        if detector is not None:
            overfit, mean_ev, std_ev = detector.check(va_loss, ep)
            if overfit:
                history['stopped_epoch'] = ep + 1
                print(f'  Overfit detected at epoch {ep+1}  '
                      f'(val={va_loss:.4f} > mean={mean_ev:.4f} + '
                      f'scale*std*decay, restoring best={best_val:.4f})')
                if best_weights is not None:
                    _load_weights(model, best_weights)
                break

    return history, time.time() - t0


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_curves(history, k, out_dir):
    """Loss + accuracy curves for a single run."""
    epochs = range(1, len(history['tr_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    label = f'k={k}' if k > 0 else 'raw pixels'

    ax1.plot(epochs, history['tr_loss'], label='train')
    ax1.plot(epochs, history['va_loss'], label='val')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('BCE Loss')
    ax1.set_title(f'Loss — MLP  ({label})')
    ax1.legend()

    ax2.plot(epochs, history['tr_acc'], label='train')
    ax2.plot(epochs, history['va_acc'], label='val')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title(f'Accuracy — MLP  ({label})')
    ax2.legend()

    fig.tight_layout()
    fname = os.path.join(out_dir, f'mlp_k{k}_curves.png')
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f'  Saved {fname}')


def plot_sweep(results, out_dir):
    """
    Three-panel comparison plot across k values.
    results : list of dicts with keys 'k', 'accuracy', 'f1', 'auc_roc'
    """
    ks   = [r['k']        for r in results]
    accs = [r['accuracy'] for r in results]
    f1s  = [r['f1']       for r in results]
    aucs = [r['auc_roc']  for r in results]
    xlbl = [f'raw\n({r["input_dim"]}d)' if r['k'] == 0 else str(r['k'])
            for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, vals, metric in zip(axes, [accs, f1s, aucs],
                                ['Accuracy', 'F1 Score', 'AUC-ROC']):
        ax.plot(range(len(ks)), vals, 'o-', color='steelblue')
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(xlbl, fontsize=9)
        ax.set_xlabel('PCA components k')
        ax.set_ylabel(metric)
        ax.set_title(f'Test {metric} vs k')
        ax.grid(axis='y', alpha=0.4)

    fig.suptitle('NumPy MLP: effect of PCA dimensionality on test performance',
                 fontsize=10)
    fig.tight_layout()
    fname = os.path.join(out_dir, 'mlp_sweep.png')
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f'  Saved {fname}')


# ── Single run ────────────────────────────────────────────────────────────────

def run_one(args, k, X_tr, y_tr, X_va, y_va, X_te, y_te):
    """Train and evaluate one model at a given k."""
    print(f'\n── k={k}  input_dim={X_tr.shape[1]} ──────────────────')

    Z_tr, Z_va, Z_te, _ = apply_pca(X_tr, X_va, X_te, k)

    np.random.seed(42)
    model = NeuralNetwork(
        input_size=Z_tr.shape[1],
        hidden_size=args.hidden,
        n_hidden=args.n_hidden,
        binary=True,
        lambda_=args.l2,
    )

    history, elapsed = train(
        model, Z_tr, y_tr, Z_va, y_va,
        args.epochs, args.lr, args.batch_sz,
        overfit_window=args.overfit_window,
        overfit_scale=args.overfit_scale,
    )
    print(f'  Training time: {elapsed:.1f}s')

    plot_curves(history, k, args.out_dir)

    metrics = compute_metrics(model, Z_te, y_te)
    metrics['k']         = k
    metrics['input_dim'] = int(Z_tr.shape[1])
    metrics['wall_time'] = elapsed

    # Save metrics text
    fname = os.path.join(args.out_dir, f'mlp_k{k}_metrics.txt')
    with open(fname, 'w') as f:
        for key, val in metrics.items():
            f.write(f'{key}: {val}\n')
    print(f'  Test  acc={metrics["accuracy"]:.4f}  '
          f'f1={metrics["f1"]:.4f}  '
          f'auc={metrics["auc_roc"]:.4f}')

    return metrics


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print('Loading CelebA ...')
    X_tr, y_tr = load_split(args.data_dir, 'train', args.img_size,
                             args.attr, args.n_train)
    X_va, y_va = load_split(args.data_dir, 'valid', args.img_size,
                             args.attr, args.n_val)
    X_te, y_te = load_split(args.data_dir, 'test',  args.img_size,
                             args.attr, args.n_test)
    print(f'  train={len(X_tr)}  val={len(X_va)}  test={len(X_te)}')
    print(f'  class balance (train): {y_tr.mean():.3f} positive')

    if args.sweep:
        all_results = []
        for k in SWEEP_KS:
            res = run_one(args, k, X_tr, y_tr, X_va, y_va, X_te, y_te)
            all_results.append(res)
        plot_sweep(all_results, args.out_dir)
        print('\nSweep summary:')
        print(f'  {"k":>6}  {"dims":>6}  {"acc":>7}  {"f1":>7}  {"auc":>7}  {"time(s)":>8}')
        for r in all_results:
            print(f'  {r["k"]:>6}  {r["input_dim"]:>6}  '
                  f'{r["accuracy"]:>7.4f}  {r["f1"]:>7.4f}  '
                  f'{r["auc_roc"]:>7.4f}  {r["wall_time"]:>8.1f}')
    else:
        run_one(args, args.pca_k, X_tr, y_tr, X_va, y_va, X_te, y_te)


if __name__ == '__main__':
    main()
