"""
CelebA interactive t-SNE visualisation.

- Runs vanilla t-SNE on the 40-dim binary attribute vectors.
- Colours points by a chosen attribute (default: Male / Female).
- Hover over any point to see the face image + its positive attributes.

Note on metric: for binary attribute vectors, Euclidean distance == sqrt(Hamming),
so t-SNE's Gaussian kernel on Euclidean distances is equivalent to using Hamming.

Run:
    python visualize_dset.py
Outputs:
    celeba_tsne.html   (open in any browser)
"""

import base64
import os
import time
import webbrowser
from io import BytesIO

import numpy as np
import plotly.graph_objects as go
from PIL import Image

from celeba_dataloader import CelebADataset, ATTR_NAMES
from tsne import TSNE
from kmeans import KMeans
from PCA import PCA as _PCA

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_DIR       ="C:\\Users\\Chris\\OneDrive\\Brock\\Y3\\S2\\396\\Project\\celeba_data"
SPLIT         = 'train'
SAMPLE_SIZE   = 2000        # t-SNE is O(N^2) — keep ≤ 2000 for reasonable speed
THUMB_SIZE    = 96          # pixel size of hover thumbnail
THUMB_QUALITY = 65          # JPEG quality for hover images

IMG_SIZE      = 72          # resolution to load images at (for transform)

# t-SNE hyperparameters
PERPLEXITY    = 30
N_ITER        = 800
LEARNING_RATE = 200.0

# KMeans clusters (used when COLOUR_MODE = 'cluster')
N_CLUSTERS    = 8

# What to colour by: 'attr' (binary attr) | 'cluster' (k-means on attrs)
COLOUR_MODE   = 'attr'

# PCA pre-processing before t-SNE
# 0 → skip PCA, run t-SNE directly on the 40-dim binary attribute vectors
# k → fit PCA(k) on pixel features, run t-SNE on those k components
PCA_K         = 0
PCA_CACHE_DIR = '.'         # directory to look for / write the cache file

OUTPUT_HTML   = (
    f'celeba_tsne_pca{PCA_K}.html' if PCA_K > 0 else 'celeba_tsne.html'
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def pil_to_b64(img: Image.Image, size: int, quality: int) -> str:
    """Resize a PIL image and return base64-encoded JPEG string."""
    img = img.resize((size, size), Image.BILINEAR)
    buf = BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def load_raw_pil(dataset: CelebADataset, indices: list) -> list:
    """Load original PIL images (no transform) for thumbnail encoding."""
    return [
        Image.open(os.path.join(dataset.img_dir, dataset.filenames[i])).convert('RGB')
        for i in indices
    ]


def build_hover_js(filenames: list, b64_images: list, hover_attrs: list,
                   thumb_size: int) -> str:
    """
    Return a <script> block that:
      1. Stores all thumbnails in a JS dict keyed by filename.
      2. Hooks into Plotly's plotly_hover / plotly_unhover events.
      3. Shows a floating <div> with the face image and positive attributes.

    This bypasses Plotly's hovertemplate HTML escaping entirely.
    """
    # Build the JS thumbnail dict  {"000001.jpg": "<b64>", ...}
    entries = ',\n'.join(
        f'  "{fn}": "{b64}"'
        for fn, b64 in zip(filenames, b64_images)
    )
    thumb_dict = f'{{\n{entries}\n}}'

    return f"""
<script>
(function() {{
  var THUMBS = {thumb_dict};
  var ATTRS  = {_js_array(hover_attrs)};
  var FNAMES = {_js_array(filenames)};

  // floating tooltip div
  var tip = document.createElement('div');
  tip.style.cssText = [
    'position:fixed',
    'background:#fff',
    'border:1px solid #ccc',
    'border-radius:6px',
    'padding:8px',
    'box-shadow:2px 2px 8px rgba(0,0,0,.2)',
    'pointer-events:none',
    'display:none',
    'z-index:9999',
    'max-width:220px',
    'font-family:sans-serif',
    'font-size:11px',
    'line-height:1.4'
  ].join(';');
  document.body.appendChild(tip);

  // SVG overlay for the connector line (z-index just below tooltip)
  var svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.style.cssText = 'position:fixed;top:0;left:0;width:100%;height:100%;pointer-events:none;z-index:9998;';
  document.body.appendChild(svg);

  var connector = document.createElementNS('http://www.w3.org/2000/svg', 'line');
  connector.setAttribute('stroke-width', '2.5');
  connector.setAttribute('stroke-linecap', 'round');
  connector.setAttribute('stroke-opacity', '0.75');
  connector.style.display = 'none';
  svg.appendChild(connector);

  // fixed screen position of the hovered data point
  var _ptX = 0, _ptY = 0, _colour = '#888';

  function show(event, fname, attrs, colour) {{
    _ptX = event.clientX;
    _ptY = event.clientY;
    _colour = colour;
    var b64 = THUMBS[fname];
    tip.style.borderColor = colour;
    tip.innerHTML =
      '<div style="height:4px;background:' + colour + ';border-radius:3px 3px 0 0;' +
      'margin:-8px -8px 6px -8px;"></div>' +
      '<img src="data:image/jpeg;base64,' + b64 + '" ' +
      'style="width:{thumb_size}px;height:{thumb_size}px;display:block;' +
      'border-radius:3px;margin-bottom:5px;">' +
      '<b style="font-size:12px;">' + fname + '</b><br>' +
      '<span style="color:#555;">' + attrs + '</span>';
    tip.style.display = 'block';
    repositionTip(event.clientX, event.clientY);
  }}

  function repositionTip(mx, my) {{
    var x = mx + 14;
    var y = my + 14;
    // keep inside viewport
    if (x + 230 > window.innerWidth)  x = mx - 230;
    if (y + 180 > window.innerHeight) y = my - 180;
    tip.style.left = x + 'px';
    tip.style.top  = y + 'px';
    // update connector after layout so offsetWidth/Height are accurate
    requestAnimationFrame(function() {{ updateConnector(x, y); }});
  }}

  function updateConnector(tx, ty) {{
    var tw = tip.offsetWidth  || 220;
    var th = tip.offsetHeight || 170;
    // pick the corner of the tooltip box closest to the fixed point
    var corners = [
      [tx,      ty     ],
      [tx + tw, ty     ],
      [tx,      ty + th],
      [tx + tw, ty + th],
    ];
    var best = corners[0], bestD = Infinity;
    corners.forEach(function(c) {{
      var d = Math.hypot(c[0] - _ptX, c[1] - _ptY);
      if (d < bestD) {{ bestD = d; best = c; }}
    }});
    connector.setAttribute('x1', _ptX);
    connector.setAttribute('y1', _ptY);
    connector.setAttribute('x2', best[0]);
    connector.setAttribute('y2', best[1]);
    connector.setAttribute('stroke', _colour);
    connector.style.display = '';
  }}

  document.addEventListener('mousemove', function(e) {{
    if (tip.style.display !== 'none') repositionTip(e.clientX, e.clientY);
  }});

  // wait for Plotly to mount the graph div
  document.addEventListener('DOMContentLoaded', function() {{
    var gd = document.querySelector('.plotly-graph-div');
    if (!gd) return;

    gd.on('plotly_hover', function(data) {{
      var pt   = data.points[0];
      var cd   = pt.customdata;   // [filename, attr_string, colour]
      show(data.event, cd[0], cd[1], cd[2]);
    }});

    gd.on('plotly_unhover', function() {{
      tip.style.display = 'none';
      connector.style.display = 'none';
    }});
  }});
}})();
</script>
"""


def _js_array(strings: list) -> str:
    """Render a Python list of strings as a JS array literal."""
    escaped = [s.replace('\\', '\\\\').replace('"', '\\"') for s in strings]
    return '[\n' + ',\n'.join(f'  "{s}"' for s in escaped) + '\n]'


# ── PCA helper ────────────────────────────────────────────────────────────────

def _pca_features(dataset, indices: list, k: int, cache_path: str = None) -> np.ndarray:
    """
    Return (N, k) float64 PCA features for the given dataset indices.

    If cache_path exists, load directly (skips pixel loading and PCA).
    Otherwise load pixel images via the dataset's transform, fit PCA(k),
    and save to cache_path if one is given.
    """
    if cache_path and os.path.exists(cache_path):
        print(f'  Loading cached PCA-{k} features from {cache_path}')
        return np.load(cache_path).astype(np.float64)

    print(f'  Loading {len(indices)} pixel feature vectors for PCA ...')
    X = np.stack([dataset[i][0].numpy().reshape(-1) for i in indices]).astype(np.float32)

    print(f'  Fitting PCA k={k} on {X.shape} ...')
    pca = _PCA(k=k)
    Z   = pca.fit_transform(X.astype(np.float64))   # (N, k)

    if cache_path:
        np.save(cache_path, Z.astype(np.float32))
        print(f'  Cached PCA features → {cache_path}')

    return Z


# ── Main ──────────────────────────────────────────────────────────────────────

def build_html(
    dataset,
    indices,
    colour_attr: str = None,
    colour_labels: list = None,
    colour_map: dict = None,
    Y: np.ndarray = None,
    pca_k: int = 0,
    pca_cache: str = None,
    perplexity: float = 30,
    n_iter: int = 800,
    learning_rate: float = 200.0,
    thumb_size: int = 96,
    thumb_quality: int = 65,
) -> str:
    """
    Build an interactive t-SNE HTML for CelebA attribute space.

    Parameters
    ----------
    dataset       : CelebADataset instance
    indices       : list/array of integer indices into the dataset
    colour_attr   : binary attribute name for colouring (must be in ATTR_NAMES)
    colour_labels : explicit per-point label strings; overrides colour_attr
    colour_map    : {label: hex_colour}; auto-generated from tab10 when None
    Y             : optional pre-computed (N, 2) embedding; if None t-SNE is run
    perplexity, n_iter, learning_rate : t-SNE hyperparameters (ignored when Y given)
    thumb_size, thumb_quality : hover thumbnail settings

    Returns
    -------
    html : str — standalone HTML (Plotly CDN + hover-image JS)
    """
    if colour_attr is None and colour_labels is None:
        raise ValueError("Provide colour_attr or colour_labels.")

    indices = list(indices)
    n       = len(indices)
    attrs   = dataset.attrs[indices].numpy()   # (N, 40) float32 {0, 1}

    if Y is None:
        if pca_k > 0:
            feats = _pca_features(dataset, indices, pca_k, pca_cache)
        else:
            feats = attrs   # 40-dim binary attribute vectors
        print(f'Running t-SNE on {n} × {feats.shape[1]} features'
              f'{f" (PCA k={pca_k})" if pca_k > 0 else " (attr vectors)"}...')
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            n_iter=n_iter,
            learning_rate=learning_rate,
            verbose=100,
        )
        Y = tsne.fit_transform(feats)

    # ── Thumbnails ────────────────────────────────────────────────────────────
    raw_imgs   = load_raw_pil(dataset, indices)
    b64_images = [pil_to_b64(img, thumb_size, thumb_quality) for img in raw_imgs]
    filenames  = [dataset.filenames[idx] for idx in indices]

    def positive_attrs_str(row):
        return ', '.join(name for name, v in zip(ATTR_NAMES, row) if v == 1) or '—'

    hover_attrs = [positive_attrs_str(attrs[i]) for i in range(n)]

    # ── Colour assignment ─────────────────────────────────────────────────────
    if colour_labels is not None:
        colour_strs  = list(colour_labels)
        legend_title = 'Group'
        if colour_map is None:
            import matplotlib.cm as mplcm
            unique_sorted = sorted(set(colour_strs))
            _cm = mplcm.get_cmap('tab10', len(unique_sorted))
            colour_map = {
                lbl: '#{:02x}{:02x}{:02x}'.format(int(r*255), int(g*255), int(b*255))
                for lbl, (r, g, b, _) in zip(unique_sorted,
                                              [_cm(i) for i in range(len(unique_sorted))])
            }
    else:
        col_idx      = ATTR_NAMES.index(colour_attr)
        colour_strs  = [colour_attr if attrs[i, col_idx] else f'Not {colour_attr}'
                        for i in range(n)]
        if colour_map is None:
            colour_map = {colour_attr: '#5b9bd5', f'Not {colour_attr}': '#f06292'}
        legend_title = colour_attr

    unique_groups = sorted(set(colour_strs))
    fig = go.Figure()

    for group in unique_groups:
        mask       = [i for i, c in enumerate(colour_strs) if c == group]
        dot_colour = colour_map[group]
        custom     = [[filenames[i], hover_attrs[i], dot_colour] for i in mask]

        fig.add_trace(go.Scatter(
            x=Y[mask, 0],
            y=Y[mask, 1],
            mode='markers',
            name=group,
            marker=dict(size=5, color=dot_colour, opacity=0.75, line=dict(width=0)),
            customdata=custom,
            hoverinfo='none',
        ))

    pca_label = f', PCA k={pca_k}' if pca_k > 0 else ''
    fig.update_layout(
        title=dict(
            text=(
                f'CelebA t-SNE  (n={n}, perplexity={perplexity}{pca_label})<br>'
                f'<sup>coloured by: {legend_title} | hover to see face</sup>'
            ),
            x=0.5,
        ),
        xaxis_title='t-SNE dim 1',
        yaxis_title='t-SNE dim 2',
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode='closest',
        legend=dict(title=legend_title),
        xaxis=dict(showgrid=True, gridcolor='#eee', zeroline=False),
        yaxis=dict(showgrid=True, gridcolor='#eee', zeroline=False),
    )

    html = fig.to_html(include_plotlyjs='cdn', full_html=True)
    js   = build_hover_js(filenames, b64_images, hover_attrs, thumb_size)
    html = html.replace('</body>', js + '\n</body>')
    return html


def run():
    t0 = time.time()

    # ── 1. Load dataset ───────────────────────────────────────────────────────
    print(f'Loading CelebA ({SPLIT} split)...')
    import torchvision.transforms as T
    transform = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor()])
    dataset = CelebADataset(data_dir=DATA_DIR, split=SPLIT, transform=transform)

    print(f'  {len(dataset):,} images total — sampling {SAMPLE_SIZE}')
    rng     = np.random.default_rng(42)
    indices = rng.choice(len(dataset), size=SAMPLE_SIZE, replace=False).tolist()

    # ── Run t-SNE once on attribute vectors ───────────────────────────────────
    attrs = dataset.attrs[indices].numpy()
    print(f'\nRunning t-SNE on {SAMPLE_SIZE} × {attrs.shape[1]} attribute vectors...')
    tsne = TSNE(n_components=2, perplexity=PERPLEXITY, n_iter=N_ITER,
                learning_rate=LEARNING_RATE, verbose=100)
    Y = tsne.fit_transform(attrs)
    print(f'Embedding done — shape {Y.shape}')

    # ── Colour pairs for each sensitive attribute ─────────────────────────────
    ATTR_COLOURS = {
        'Male':       {'Male':           '#4f8fcc',   # blue
                       'Not Male':       '#e05c8a'},  # rose
        'Attractive': {'Attractive':     '#2e9e6b',   # emerald
                       'Not Attractive': '#e8614a'},  # coral
        'Young':      {'Young':          '#7b52c7',   # violet
                       'Not Young':      '#e6a817'},  # amber
    }

    # ── Build one HTML per attribute, reusing the embedding ───────────────────
    saved = []
    for attr, cmap in ATTR_COLOURS.items():
        out_path = f'celeba_bias_tsne_{attr.lower()}.html'
        print(f'\nBuilding HTML — coloured by: {attr}')
        html = build_html(
            dataset=dataset,
            indices=indices,
            colour_attr=attr,
            colour_map=cmap,
            Y=Y,
            thumb_size=THUMB_SIZE,
            thumb_quality=THUMB_QUALITY,
        )
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(html)
        saved.append(out_path)
        print(f'  Saved → {out_path}')

    print(f'\nTotal time: {time.time() - t0:.1f}s')
    for path in saved:
        webbrowser.open(f'file:///{os.path.abspath(path)}')


if __name__ == '__main__':
    run()
