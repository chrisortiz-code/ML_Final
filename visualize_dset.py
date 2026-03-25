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

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_DIR       ="C:\\Users\\Chris\\OneDrive\\Brock\\Y3\\S2\\396\\Project\\celeba_data"
SPLIT         = 'train'
SAMPLE_SIZE   = 1500        # t-SNE is O(N^2) — keep ≤ 2000 for reasonable speed
THUMB_SIZE    = 96          # pixel size of hover thumbnail
THUMB_QUALITY = 65          # JPEG quality for hover images

IMG_SIZE      = 64          # resolution to load images at (for transform)

# Attribute used for colouring (must be one of ATTR_NAMES)
COLOUR_ATTR   = 'Male'

# t-SNE hyperparameters
PERPLEXITY    = 30
N_ITER        = 800
LEARNING_RATE = 200.0

# KMeans clusters (used when COLOUR_MODE = 'cluster')
N_CLUSTERS    = 8

# What to colour by: 'attr' (binary attr) | 'cluster' (k-means on attrs)
COLOUR_MODE   = 'attr'

OUTPUT_HTML   = 'celeba_tsne.html'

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

  function show(event, fname, attrs, colour) {{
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
    reposition(event);
  }}

  function reposition(event) {{
    var x = event.clientX + 14;
    var y = event.clientY + 14;
    // keep inside viewport
    if (x + 230 > window.innerWidth)  x = event.clientX - 230;
    if (y + 180 > window.innerHeight) y = event.clientY - 180;
    tip.style.left = x + 'px';
    tip.style.top  = y + 'px';
  }}

  document.addEventListener('mousemove', function(e) {{
    if (tip.style.display !== 'none') reposition(e);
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
    }});
  }});
}})();
</script>
"""


def _js_array(strings: list) -> str:
    """Render a Python list of strings as a JS array literal."""
    escaped = [s.replace('\\', '\\\\').replace('"', '\\"') for s in strings]
    return '[\n' + ',\n'.join(f'  "{s}"' for s in escaped) + '\n]'


# ── Main ──────────────────────────────────────────────────────────────────────

def build_html(
    dataset,
    indices,
    colour_attr: str = None,
    colour_labels: list = None,
    colour_map: dict = None,
    Y: np.ndarray = None,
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
        print(f'Running t-SNE on {n} × {attrs.shape[1]} attribute vectors...')
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            n_iter=n_iter,
            learning_rate=learning_rate,
            verbose=100,
        )
        Y = tsne.fit_transform(attrs)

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
        colour_map   = {colour_attr: '#5b9bd5', f'Not {colour_attr}': '#f06292'}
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

    fig.update_layout(
        title=dict(
            text=(
                f'CelebA t-SNE  (n={n}, perplexity={perplexity})<br>'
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
    attrs   = dataset.attrs[indices].numpy()

    if COLOUR_MODE == 'attr':
        html = build_html(
            dataset=dataset,
            indices=indices,
            colour_attr=COLOUR_ATTR,
            perplexity=PERPLEXITY,
            n_iter=N_ITER,
            learning_rate=LEARNING_RATE,
            thumb_size=THUMB_SIZE,
            thumb_quality=THUMB_QUALITY,
        )
    else:
        # ── Cluster mode ──────────────────────────────────────────────────────
        print(f'\nRunning t-SNE on {SAMPLE_SIZE} × {attrs.shape[1]} attribute vectors...')
        tsne = TSNE(n_components=2, perplexity=PERPLEXITY, n_iter=N_ITER,
                    learning_rate=LEARNING_RATE, verbose=100)
        Y = tsne.fit_transform(attrs)

        print(f'\nRunning K-Means (k={N_CLUSTERS})...')
        km             = KMeans(n_clusters=N_CLUSTERS, random_state=42)
        cluster_labels = km.fit_predict(attrs.astype(np.float64))

        raw_imgs   = load_raw_pil(dataset, indices)
        b64_images = [pil_to_b64(img, THUMB_SIZE, THUMB_QUALITY) for img in raw_imgs]
        filenames  = [dataset.filenames[idx] for idx in indices]

        def positive_attrs_str(row):
            return ', '.join(name for name, v in zip(ATTR_NAMES, row) if v == 1) or '—'

        hover_attrs   = [positive_attrs_str(attrs[i]) for i in range(SAMPLE_SIZE)]
        colour_strs   = [f'Cluster {c}' for c in cluster_labels]
        legend_title  = 'K-Means Cluster'
        unique_groups = sorted(set(colour_strs))

        fig = go.Figure()
        for group in unique_groups:
            mask   = [i for i, c in enumerate(colour_strs) if c == group]
            custom = [[filenames[i], hover_attrs[i], '#888'] for i in mask]
            fig.add_trace(go.Scatter(
                x=Y[mask, 0], y=Y[mask, 1], mode='markers', name=group,
                marker=dict(size=5, opacity=0.75, line=dict(width=0)),
                customdata=custom, hoverinfo='none',
            ))
        fig.update_layout(
            title=dict(
                text=(f'CelebA t-SNE — attribute space  (n={SAMPLE_SIZE}, perplexity={PERPLEXITY})<br>'
                      f'<sup>coloured by: {legend_title} | hover to see face</sup>'),
                x=0.5,
            ),
            xaxis_title='t-SNE dim 1', yaxis_title='t-SNE dim 2',
            plot_bgcolor='white', paper_bgcolor='white', hovermode='closest',
            legend=dict(title=legend_title),
            xaxis=dict(showgrid=True, gridcolor='#eee', zeroline=False),
            yaxis=dict(showgrid=True, gridcolor='#eee', zeroline=False),
        )
        html = fig.to_html(include_plotlyjs='cdn', full_html=True)
        js   = build_hover_js(filenames, b64_images, hover_attrs, THUMB_SIZE)
        html = html.replace('</body>', js + '\n</body>')

    with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f'\nTotal time: {time.time() - t0:.1f}s')
    print(f'Saved → {OUTPUT_HTML}')
    webbrowser.open(f'file:///{os.path.abspath(OUTPUT_HTML)}')


if __name__ == '__main__':
    run()
