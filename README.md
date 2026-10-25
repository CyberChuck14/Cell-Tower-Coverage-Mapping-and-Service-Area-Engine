# Chennai Cell Tower Coverage (DSA Case Study)

Click anywhere on a Chennai map (or pick a place) and the app shows a coverage score,
the nearest towers of your SIM operator(s), and their Delaunay neighbours.
Pick one or more operators (Airtel / Jio / BSNL); the score uses the best tower across all of them.

## Run (Windows PowerShell)

```powershell
cd cell-tower-coverage
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Tests: `python -m pytest`  Benchmark: `python scripts/benchmark.py`

The map loads Leaflet and the base map from the internet, so the laptop must be online.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit UI (sidebar filters, results panel, clickable map) |
| `src/spatial_grid.py` | **DSA 1**: Zone-Mapped Column Blocks: nearest + range search |
| `src/triangulation.py` | **DSA 2**: Half-Edge / DCEL built from SciPy Delaunay |
| `src/bitmap_filters.py` | **DSA 3**: Roaring Bitmap operator / radio filters |
| `src/signal_model.py` | Coverage score and the exact per-pixel heat-map raster |
| `src/map_layers.py` | Folium drawing (heat-map, towers, edges, top-right legend) |
| `.streamlit/config.toml` | Black theme and hidden toolbar (no three-dots menu / Deploy) |
| `src/data_loader.py` | Load + validate `data/towers.csv`, add UTM x/y metres |
| `src/distance.py` | Haversine, lat/lon to UTM 44N, point-to-box distance |
| `src/config.py` | All settings (radii, thresholds, block size) |
| `data/towers.csv` | 94 towers: Airtel 36 (LTE), Jio 35 (LTE), BSNL 23 (GSM). Illustrative positions, not surveyed tower sites |

## How the three structures are used in the app

1. **Roaring Bitmaps**: `by_operator["Jio"] & (by_radio["LTE"] | by_radio["GSM"])` gives the allowed tower IDs.
2. **Spatial grid**: towers are in 1.5 km blocks (`dict[(col,row)] -> block`). A min-heap expands blocks
   closest-first and skips any block whose bounding-box distance is worse than the best tower found, so the
   result is exact. Used for the 3 nearest towers and the score of the selected point (range query).
3. **DCEL**: Delaunay triangles of the allowed towers become Vertex / HalfEdge / Face objects
   (`origin, twin, next, face`). The app walks the vertex star to list the nearest tower's neighbours,
   and draws all edges when you tick "Show Delaunay edges".

## Score

`score = 100 × max(0, 1 − distance / radius)`, taking the best tower in range.
Radius: LTE 2.2 km, UMTS 2.0 km, GSM 1.8 km, NR 1.2 km. Green ≥ 60, yellow ≥ 25, red below.
It is a proximity estimate, **not** measured signal (no dBm/RSSI).

### Heat-map accuracy

The map overlay is `score_raster()` in `src/signal_model.py`: the same formula evaluated at every pixel
centre (about 97 m per pixel), with no smoothing, and rows placed in Web-Mercator space so each pixel sits at
its true latitude. Colours are looked up from `SCORE_STOPS` in `src/config.py`, whose stops sit exactly on the
thresholds (0 red, 25 amber, 60 green, 100 dark green), so a pixel's colour always matches the Weak / Fair /
Good label. `tests/test_heatmap.py` checks the raster against `estimate_coverage` and the colours against the
thresholds. (The old version used a 60x60 grid plus Gaussian blur and was up to ~32 points off.)

## Complexity (honest)

| | Build | Query |
|---|---|---|
| Spatial grid | Θ(n) | usually ≪ n distance checks; Θ(n) worst case |
| DCEL | Θ(t) for t triangles | face walk O(1), vertex neighbours O(degree) |
| Roaring filter | Θ(n) | linear in bitmap size, compressed |

## Benchmark (`benchmarks/results.json`)

| Dataset | Grid query | Brute force | Bitmap filter | DataFrame filter |
|---|---|---|---|---|
| App data, 94 towers | 0.038 ms | 0.024 ms | 2.9 µs | 875 µs (~307×) |
| Synthetic, 5000 towers | 0.016 ms | 2.38 ms (~150×) | 8.7 µs | 973 µs (~112×) |

With only 94 towers the grid is *slower* than brute force (heap overhead). It wins once the data
is large. Both always return identical answers. Numbers vary by machine.

## Edge cases handled

Empty dataset, invalid / out-of-Chennai coordinates, duplicate points, fewer than 3 or collinear
points (no triangles), query outside the grid, range radius 0, filters that match nothing,
hull vertices in the DCEL walk.
