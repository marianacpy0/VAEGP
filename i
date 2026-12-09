#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr
  * works from a surface mesh if the .vtp has one; if the file only holds points, it builds
    the wheel from dense sized points (--mode points) that read as a surface

What it writes
  /Wheel
    /Imp1/Sector_00/{blade,hub,shroud}    the real geometry of one passage (vertex colors)
    /Imp1/Sector_01 .. Sector_12          instanced copies, rotated about the axis
    /Imp2/...                             same for impeller 02
    /Looks/FieldMat                       only with --flat: unlit material showing the colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    if getattr(mesh, "n_strips", 0):
        t = np.asarray(mesh.triangulate().faces)
        if t.size:
            print(f"  the file stores triangle strips -> {t.size // 4:,} triangles")
            return t.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    edges = None
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        edges = lines.reshape(-1, 3)[:, 1:]
    elif lines.size:                                   # polylines: split into segments
        seg, i = [], 0
        while i < lines.size:
            n_ = int(lines[i]); ids = lines[i + 1:i + 1 + n_]
            seg.append(np.c_[ids[:-1], ids[1:]]); i += n_ + 1
        edges = np.concatenate(seg) if seg else None
    if edges is None:                                   # graph edges saved as a data array (MeshGraphNet)
        n = mesh.n_points
        for where in ("field_data", "cell_data"):
            store = getattr(mesh, where)
            for k in store.keys():
                a = np.asarray(store[k])
                if a.ndim == 2 and 2 in a.shape and np.issubdtype(a.dtype, np.number) and a.size > 2 * n:
                    a = a if a.shape[1] == 2 else a.T
                    if np.all(np.mod(a[:1000], 1) == 0) and a.min() >= 0 and a.max() < n:
                        print(f"  found graph edges in {where}['{k}'] ({len(a):,})")
                        edges = a.astype(np.int64)
                        break
            if edges is not None:
                break
    if edges is not None and len(edges):
        print(f"  no polygons, but the file stores {len(edges):,} grid edges -> surface faces come from them")
        mesh_triangles.edges = edges
        return None
    print(f"  no triangles or edges in {path}: cells={mesh.n_cells:,}, polygon-array={faces.size:,}, "
          f"line-array={lines.size:,}, vertex-array={np.asarray(mesh.verts).size:,}  -> treating as a point cloud")
    return None


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    mesh_triangles.edges = None
    tris = mesh_triangles(mesh, path)
    if mesh_triangles.edges is not None:
        data["__edges__"] = mesh_triangles.edges
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    c = matplotlib.colormaps[cmap](t)[:, :3]
    # matplotlib colors are sRGB; USD/RTX expects linear colors. Without this the
    # colors look washed out (too pale / whitish) in Isaac Sim.
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c.astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


def revolution_triangulate(p, area, a_floor, axis, k_edge=3.5):
    """Rebuild a surface of revolution (hub, shroud) from its points alone.
    The points are unrolled into a flat chart (meridional arc length m, circumferential
    length r*theta), triangulated there with Delaunay, and long triangles that bridge
    real holes / sector edges are dropped. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import Delaunay

    ai = {"x": 0, "y": 1, "z": 2}[axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    ax = p[:, ai].astype(np.float64)
    r = np.hypot(p[:, p1], p[:, p2]).astype(np.float64)
    th = np.arctan2(p[:, p2], p[:, p1])
    th = np.angle(np.exp(1j * (th - np.angle(np.mean(np.exp(1j * th))))))

    axn = (ax - ax.min()) / max(float(np.ptp(ax)), 1e-12)
    rn = (r - r.min()) / max(float(np.ptp(r)), 1e-12)
    c = np.corrcoef(ax, r)[0, 1] if np.ptp(ax) > 1e-12 and np.ptp(r) > 1e-12 else 1.0
    t = (axn if c >= 0 else -axn) + rn          # strictly increasing along the meridional curve
    edges = np.unique(np.quantile(t, np.linspace(0, 1, 401)))
    nb = len(edges) - 1
    ib = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nb - 1)
    cnt = np.maximum(np.bincount(ib, minlength=nb), 1)
    tb, axb, rb = (np.bincount(ib, weights=w, minlength=nb) / cnt for w in (t, ax, r))
    m = np.interp(t, tb, np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(axb), np.diff(rb)))]))
    tri = Delaunay(np.c_[m, r * th]).simplices

    q = p.astype(np.float64)
    e = np.maximum.reduce([np.linalg.norm(q[tri[:, i]] - q[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tri[:, i]] for i in range(3)]), a_floor))
    tri = tri[e < k_edge * local]
    if not len(tri):
        return None
    # consistent winding in the chart (counter-clockwise), so normals are consistent
    c = np.c_[m, r * th]
    d1, d2 = c[tri[:, 1]] - c[tri[:, 0]], c[tri[:, 2]] - c[tri[:, 0]]
    flip = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri.astype(np.int32)


def knn_triangulate(P, h, K=14, r_fac=2.4, gap_deg=100.0, cos_min=0.5, chunk=250_000):
    """Triangulate a thin sheet (blade) from points alone, with no chart needed.
    Each point looks at its nearest neighbours that lie in its own tangent plane,
    sorts them by angle and forms a fan of triangles. A triangle is kept only if at
    least two of its three vertices proposed it, which removes most false links.
    P: (N,3) points, h: (N,) local spacing. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import cKDTree

    P = np.asarray(P, dtype=np.float64)
    N = len(P)
    if N < 10 or N > 2_000_000:
        return None
    K = min(K, N - 1)
    dist, nb = cKDTree(P).query(P, k=K + 1, workers=-1)
    dist, nb = dist[:, 1:], nb[:, 1:]
    lim = r_fac * h
    gap = np.radians(gap_deg)
    cand = []
    # normals (PCA of near neighbours), done in chunks to bound memory
    nrm = np.empty((N, 3))
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        Q = P[nb[sl]] - P[sl, None, :]
        w = (dist[sl] < lim[sl, None]).astype(np.float64)
        C = np.einsum("nk,nki,nkj->nij", w, Q, Q) + 1e-18 * np.eye(3)
        nrm[sl] = np.linalg.eigh(C)[1][:, :, 0]
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        ids = np.arange(sl.start, sl.stop)
        n, nbs = nrm[sl], nb[sl]
        Q = P[nbs] - P[sl, None, :]
        ok = ((dist[sl] < lim[sl, None])
              & (np.abs(np.einsum("ni,nki->nk", n, nrm[nbs])) > cos_min)
              & (np.abs(np.einsum("ni,nki->nk", n, Q)) < 0.45 * dist[sl]))
        a0 = np.where(np.abs(n[:, 0]) < 0.9, 1.0, 0.0)
        ref = np.stack([a0, 1.0 - a0, np.zeros_like(a0)], axis=1)
        e1 = np.cross(n, ref)
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-18)
        e2 = np.cross(n, e1)
        ang = np.arctan2(np.einsum("ni,nki->nk", e2, Q), np.einsum("ni,nki->nk", e1, Q))
        ang[~ok] = np.inf
        order = np.argsort(ang, axis=1)
        ang = np.take_along_axis(ang, order, axis=1)
        nbs = np.take_along_axis(nbs, order, axis=1)
        okc = np.isfinite(ang)
        for k in range(K - 1):               # consecutive neighbours -> triangle fan
            m = okc[:, k] & okc[:, k + 1] & ((ang[:, k + 1] - ang[:, k]) < gap)
            if m.any():
                cand.append(np.stack([ids[m], nbs[m, k], nbs[m, k + 1]], axis=1))
        cnt = okc.sum(axis=1)                # closing triangle of the fan
        rows = np.flatnonzero(cnt >= 3)
        if len(rows):
            last = cnt[rows] - 1
            wrap = ang[rows, 0] + 2 * np.pi - ang[rows, last]
            m = wrap < gap
            r_ = rows[m]
            if len(r_):
                cand.append(np.stack([ids[r_], nbs[r_, last[m]], nbs[r_, 0]], axis=1))
    if not cand:
        return None
    t = np.sort(np.concatenate(cand), axis=1).astype(np.int64)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])
    t = t[ok]
    key = (t[:, 0] * N + t[:, 1]) * N + t[:, 2]
    uniq, counts = np.unique(key, return_counts=True)
    uniq = uniq[counts >= 2]
    if not len(uniq):
        return None
    tri = np.stack([uniq // (N * N), (uniq // N) % N, uniq % N], axis=1)
    e = np.maximum.reduce([np.linalg.norm(P[tri[:, i]] - P[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    tri = tri[e < 2.0 * lim[tri[:, 0]]]
    return tri.astype(np.int32) if len(tri) else None


def alpha_surface(p, area, a_floor, k_edge=3.0):
    """Surface of a thin solid (blade) from points: 3D Delaunay, keep the tetrahedra whose edges
    are short compared with the LOCAL point spacing (a local 'alpha shape'), then keep the faces
    that belong to exactly one kept tetrahedron = the outer skin. Returns triangles or None."""
    from scipy.spatial import Delaunay

    q = p.astype(np.float64)
    tet = Delaunay(q).simplices
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    e = np.maximum.reduce([np.linalg.norm(q[tet[:, a]] - q[tet[:, b]], axis=1) for a, b in pairs])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tet[:, i]] for i in range(4)]), a_floor))
    tet = tet[e < k_edge * local]
    if len(tet) == 0:
        return None
    f = np.concatenate([tet[:, [0, 1, 2]], tet[:, [0, 1, 3]], tet[:, [0, 2, 3]], tet[:, [1, 2, 3]]])
    f.sort(axis=1)
    n = len(p)
    key = (f[:, 0].astype(np.int64) * n + f[:, 1]) * n + f[:, 2]
    _, first, cnt = np.unique(key, return_index=True, return_counts=True)
    tri = f[first[cnt == 1]]
    return tri.astype(np.int32) if len(tri) else None


def faces_from_edges(edges, mask):
    """The real CFD surface mesh from the grid edges: keep the edges whose two ends are both
    on this surface, then every closed loop of 3 edges is a triangle and every closed loop
    of 4 edges is a quad (split into 2 triangles). Returns (surface point ids, triangles)."""
    e = np.asarray(edges)
    keep = mask[e[:, 0]] & mask[e[:, 1]]
    full = np.flatnonzero(mask)
    loc = np.full(len(mask), -1, dtype=np.int64)
    loc[full] = np.arange(len(full))
    e = np.sort(loc[e[keep]], axis=1)
    e = e[e[:, 0] != e[:, 1]]
    n = len(full)
    key = np.unique(e[:, 0] * n + e[:, 1])
    a, b = key // n, key % n
    if not len(a):
        return full, None
    tri3 = edges_to_triangles(np.c_[a, b], n).astype(np.int64)
    # neighbour lists
    src = np.concatenate([a, b]); dst = np.concatenate([b, a])
    o = np.argsort(src, kind="stable"); src, dst = src[o], dst[o]
    start = np.searchsorted(src, np.arange(n + 1)); deg = np.diff(start)
    D = int(deg.max())
    nbr = np.full((n, D), -1, dtype=np.int64)
    col = np.arange(len(src)) - start[src]
    nbr[src, col] = dst
    # every node m with two neighbours x<y is a path x-m-y; two different middles for the
    # same (x,y) that are not themselves adjacent close a 4-loop x-m1-y-m2
    xs, ys, ms = [], [], []
    for i in range(D):
        for j in range(i + 1, D):
            ok = (nbr[:, i] >= 0) & (nbr[:, j] >= 0)
            x, y = np.minimum(nbr[ok, i], nbr[ok, j]), np.maximum(nbr[ok, i], nbr[ok, j])
            xs.append(x); ys.append(y); ms.append(np.flatnonzero(ok))
    x, y, m = np.concatenate(xs), np.concatenate(ys), np.concatenate(ms)
    pk = x * n + y
    adj = np.isin(pk, key)                      # x,y adjacent -> that's a triangle, not a quad diagonal
    x, y, m, pk = x[~adj], y[~adj], m[~adj], pk[~adj]
    o = np.lexsort((m, pk)); x, y, m, pk = x[o], y[o], m[o], pk[o]
    same = pk[1:] == pk[:-1]
    i = np.flatnonzero(same)
    q = np.c_[x[i], m[i], y[i], m[i + 1]]
    if len(q):
        qs = np.sort(q, axis=1)
        _, u = np.unique(qs[:, 0] * n ** 3 + qs[:, 1] * n ** 2 + qs[:, 2] * n + qs[:, 3], return_index=True)
        q = q[u]
        tri4 = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    else:
        tri4 = np.zeros((0, 3), dtype=np.int64)
    tri = np.concatenate([tri3, tri4])
    return full, (tri.astype(np.int32) if len(tri) else None)


def local_spacing(P, k=6):
    """Typical distance to the nearest neighbours of every point (used when there is no 'area')."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, dtype=np.float64)
    d, _ = cKDTree(P).query(P, k=min(k + 1, len(P)), workers=-1)
    return np.median(d[:, 1:], axis=1)


def ordered_grid_triangulate(P, area, max_lag=60000, k=12):
    """CFD surface grids (TRAF is a structured solver) are often written row by row.
    If so, point i's neighbours are i+-1 and i+-L (L = row length), and the quads
    (i, i+1, i+L+1, i+L) ARE the original surface mesh. Detects L from the data,
    keeps only quads whose sides and area match the local cell size. None if the
    file order is not a grid."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    N = len(P)
    if N < 200:
        return None
    sub = np.random.default_rng(1).choice(N, size=min(N, 200_000), replace=False)
    _, nb = cKDTree(P).query(P[sub], k=min(k + 1, N), workers=-1)
    dl = np.abs(nb[:, 1:] - sub[:, None])
    frac1 = float(np.mean((dl == 1).any(axis=1)))
    if frac1 < 0.6:
        return None
    dl = dl.ravel()
    dl = dl[(dl > 1) & (dl <= max_lag)]
    if not len(dl):
        return None
    cnt = np.bincount(dl)
    lags = [int(L) for L in np.argsort(cnt)[::-1][:12] if L >= 3 and cnt[L] > 0.02 * len(sub)]  # most frequent first
    if not lags:
        return None
    h = np.sqrt(np.maximum(area, 1e-30))
    nrm = lambda x, y: np.linalg.norm(P[x] - P[y], axis=1)
    taken = np.zeros(N, dtype=bool)
    out, ratio_ref = [], None
    for L in lags:
        a = np.flatnonzero(~taken[: max(N - L - 1, 0)])
        if not len(a):
            continue
        b, c, d = a + 1, a + L + 1, a + L
        lim = 5.0 * h[a]
        ok = (nrm(a, b) < lim) & (nrm(b, c) < lim) & (nrm(c, d) < lim) & (nrm(d, a) < lim)
        qa = 0.5 * np.linalg.norm(np.cross(P[c] - P[a], P[d] - P[b]), axis=1)
        ok &= qa > 0.2 * nrm(a, b) * nrm(a, d)          # not flat (rejects lags along a row)
        ratio = qa / np.maximum(area[a], 1e-30)
        if ratio_ref is None and ok.sum() > 100:
            ratio_ref = float(np.median(ratio[ok]))     # calibrates whatever 'area' means
        if ratio_ref is None:
            continue
        ok &= (ratio > 0.35 * ratio_ref) & (ratio < 1.7 * ratio_ref)
        a, b, c, d = a[ok], b[ok], c[ok], d[ok]
        if not len(a):
            continue
        taken[a] = True
        out += [np.c_[a, b, c], np.c_[a, c, d]]
    if not out:
        return None
    return np.concatenate(out).astype(np.int32)


def shrinkwrap(P, h, budget=40e6):
    """Guaranteed solid surface from points: fill sparse spots with small tangent patches,
    compute the distance to the points on a voxel grid and take the iso-surface just
    outside them (marching cubes). Every part comes out as a closed skin, slightly
    thickened (about one voxel). Returns (verts, tris) or None."""
    from scipy.spatial import cKDTree
    from scipy import ndimage

    P = np.asarray(P, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    ext = P.max(0) - P.min(0)
    vox = max(0.5 * float(np.median(h)), float(np.prod(np.maximum(ext, 1e-9)) / budget) ** (1 / 3))
    for _ in range(5):                                     # keep the grid inside the budget
        dims = np.ceil((ext + 8 * vox) / vox).astype(int) + 1
        if np.prod(dims.astype(float)) <= 1.5 * budget:
            break
        vox *= (np.prod(dims.astype(float)) / budget) ** (1 / 3)

    # 1) fill sparse places: points whose cell is bigger than ~1.2 voxels get a small patch
    tree = cKDTree(P)
    big = np.flatnonzero(h > 1.2 * vox)
    extra = []
    if len(big):
        _, nb = tree.query(P[big], k=min(10, len(P)), workers=-1)
        Q = P[nb] - P[big, None, :]
        C = np.einsum("nki,nkj->nij", Q, Q)
        ev = np.linalg.eigh(C)[1]
        t1, t2 = ev[:, :, 2], ev[:, :, 1]                  # tangent directions
        m = np.minimum(np.ceil(h[big] / vox).astype(int), 20)
        rng = np.random.default_rng(3)
        for mm in np.unique(m):
            sel = np.flatnonzero(m == mm)
            g = (np.arange(mm) + 0.5) / mm - 0.5
            gu, gv = [x.ravel() for x in np.meshgrid(g, g)]
            s = h[big[sel], None]
            jit = 0.15 / mm
            uu = (gu[None, :] + jit * rng.standard_normal((len(sel), len(gu)))) * s
            vv = (gv[None, :] + jit * rng.standard_normal((len(sel), len(gu)))) * s
            extra.append((P[big[sel], None, :] + uu[..., None] * t1[sel, None, :]
                          + vv[..., None] * t2[sel, None, :]).reshape(-1, 3))
    D = np.concatenate([P] + extra) if extra else P
    if len(D) > 25_000_000:
        return None

    # 2) distance field in a narrow band around the points
    lo = D.min(0) - 4 * vox
    dims = np.ceil((D.max(0) + 4 * vox - lo) / vox).astype(int) + 1
    occ = np.zeros(dims, dtype=bool)
    ijk = np.clip(np.round((D - lo) / vox).astype(int), 0, dims - 1)
    occ[tuple(ijk.T)] = True
    band = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3), bool), iterations=3)
    del occ
    idx = np.flatnonzero(band.ravel())
    del band
    dtree = cKDTree(D)
    F = np.full(int(np.prod(dims)), 4.0 * vox, dtype=np.float32)
    for i0 in range(0, len(idx), 2_000_000):
        ii = idx[i0:i0 + 2_000_000]
        cen = lo + np.stack(np.unravel_index(ii, dims), axis=1) * vox
        F[ii] = dtree.query(cen, k=1, workers=-1)[0]
    F = F.reshape(dims)
    level = 1.1 * vox

    # 3) iso-surface
    try:
        from skimage.measure import marching_cubes
        verts, tris, mc_n, _ = marching_cubes(F, level=level, spacing=(vox, vox, vox))
        verts = verts + lo
        tris = tris.astype(np.int32)
    except ImportError:
        import pyvista as pv
        g = pv.ImageData(dimensions=tuple(int(x) for x in dims), spacing=(vox, vox, vox), origin=tuple(lo))
        g.point_data["d"] = F.ravel(order="F")
        surf = g.contour([level], scalars="d").triangulate()
        if surf.n_points == 0:
            return None
        verts = np.asarray(surf.points, dtype=np.float64)
        tris = np.asarray(surf.faces).reshape(-1, 4)[:, 1:].astype(np.int32)
    if not len(tris):
        return None
    # winding so the normals point away from the points (outward), for correct lighting
    vn = vertex_normals(verts, tris)
    out_dir = verts - D[dtree.query(verts, k=1, workers=-1)[1]]
    if np.mean(np.einsum("ij,ij->i", vn, out_dir)) < 0:
        tris = tris[:, [0, 2, 1]]
    return verts.astype(np.float32), tris


def vertex_normals(P, tris):
    """Area-weighted smooth vertex normals."""
    p = np.asarray(P, dtype=np.float64)
    fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    nrm = np.zeros_like(p)
    for c in range(3):
        for k in range(3):
            nrm[:, c] += np.bincount(tris[:, k], weights=fn[:, c], minlength=len(p))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-18)
    return nrm.astype(np.float32)


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, " + (f"{len(tris):,} triangles" if tris is not None else "no triangles"))

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")
    points_mode = tris is None or args.mode == "points"
    if tris is None and args.mode == "mesh":
        raise ValueError(f"{path}: --mode mesh needs triangles, but the file has none")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    masks = {s: data[s] > 0.5 for s in surfaces}
    union = np.zeros(len(pts), dtype=bool)
    for m in masks.values():
        union |= m
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    parts = []
    if points_mode:
        rng = np.random.default_rng(0)
        n_sel = int(union.sum())
        keeps, widths = [], {}
        area, a_floor = None, 0.0
        akey = next((k for k in data if k.lower() == "area"), None) or \
            next((k for k in data if "area" in k.lower() and np.asarray(data[k]).ndim == 1), None)
        if akey is not None:
            if akey != "area":
                print(f"  using '{akey}' as the cell-area array")
            data["area"] = data[akey]
            # The mesh is very non-uniform (cell areas span ~5 orders of magnitude), so
            #  1) thin by AREA (uniform coverage, not uniform point count) and
            #  2) size every point from its own cell area, so there are no holes.
            area = data["area"].astype(np.float64)
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
            total_area = sum(tot.values())
            for sf in surfaces:
                idx_s = np.flatnonzero(masks[sf])
                n_s = len(idx_s)
                if args.target_points:
                    n_s = int(min(len(idx_s), max(1, round(args.target_points * tot[sf] / total_area))))
                if n_s >= len(idx_s):
                    idx = idx_s
                else:
                    cum = np.cumsum(area[idx_s])
                    pos = (np.arange(n_s) + rng.random()) * (cum[-1] / n_s)
                    j = np.unique(np.minimum(np.searchsorted(cum, pos), len(idx_s) - 1))
                    idx = idx_s[j]
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            a_floor = total_area / n_keep if n_keep < n_sel else 0.0
            for sf, idx in keeps:
                widths[sf] = (args.width_scale * np.sqrt(np.maximum(area[idx], a_floor))).astype(np.float32)
        else:
            frac = min(1.0, args.target_points / max(n_sel, 1)) if args.target_points else 1.0
            for sf in surfaces:
                idx = np.flatnonzero(masks[sf])
                if frac < 1.0:
                    idx = np.sort(rng.choice(idx, size=max(1, int(len(idx) * frac)), replace=False))
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            w0 = args.width_scale * np.sqrt(float(np.sum(np.ptp(pts[union], axis=0) ** 2)) / max(n_keep, 1))
            for sf, idx in keeps:
                widths[sf] = np.full(len(idx), w0, dtype=np.float32)
        mesh_set = {x.strip() for x in args.mesh_surfaces.split(",") if x.strip()}
        method = getattr(args, "surface_method", "auto")
        if area is None and mesh_set:
            print("  NOTE: no 'area' array in the file -> estimating point spacing from neighbours")
            area = np.zeros(len(pts))
            u_idx = np.flatnonzero(union)
            from scipy.spatial import cKDTree
            for sf_ in surfaces:                      # area per point = pi*d_k^2/k (2D density estimate)
                ii = np.flatnonzero(masks[sf_])
                dk = cKDTree(pts[ii]).query(pts[ii], k=min(9, len(ii)), workers=-1)[0][:, -1]
                area[ii] = np.pi * dk.astype(np.float64) ** 2 / 8.0
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
        for sf, idx in keeps:
            P_out, tri, fl = pts[idx], None, {k: a_[idx] for k, a_ in fields.items()}
            if sf in mesh_set:
                full = np.flatnonzero(masks[sf])
                cov = lambda P_, t_: 0.5 * np.linalg.norm(np.cross(
                    P_[t_[:, 1]].astype(np.float64) - P_[t_[:, 0]], P_[t_[:, 2]].astype(np.float64) - P_[t_[:, 0]]),
                    axis=1).sum() / max(tot[sf], 1e-30)
                try:
                    # 0) the real CFD surface cells, from the grid edges stored in the file
                    if "__edges__" in data and method in ("auto", "edges", "grid"):
                        full_e, t_ = faces_from_edges(data["__edges__"], masks[sf])
                        if t_ is not None:
                            used = np.unique(t_).size / max(len(full_e), 1)
                            c_ = cov(pts[full_e], t_)
                            print(f"  {sf}: CFD grid faces from the file's edges -> {len(t_):,} triangles, "
                                  f"uses {used:.0%} of the points, covers {c_:.2f}x")
                            if used > 0.7:
                                P_out, tri, fl = pts[full_e], t_, {k: a_[full_e] for k, a_ in fields.items()}
                        else:
                            print(f"  {sf}: CFD grid faces from the file's edges -> none found")
                    # 1) the CFD grid hidden in the point order
                    if tri is None and method in ("auto", "grid"):
                        try:
                            t_ = ordered_grid_triangulate(pts[full], area[full])
                        except ImportError:
                            raise
                        except Exception as e:
                            print(f"  {sf}: grid from point order -> error ({type(e).__name__})"); t_ = None
                        c_ = cov(pts[full], t_) if t_ is not None else 0.0
                        print(f"  {sf}: grid from point order -> "
                              + (f"{len(t_):,} triangles, covers {c_:.2f}x" if t_ is not None else "file order is not a grid"))
                        if t_ is not None and 0.75 < c_ < 1.3:
                            P_out, tri, fl = pts[full], t_, {k: a_[full] for k, a_ in fields.items()}
                    # 2) rebuild from the points
                    if tri is None and method in ("auto", "rebuild"):
                        q = pts[idx]
                        h_loc = np.sqrt(np.maximum(area[idx], a_floor))
                        if sf in ("hub", "shroud"):
                            tries = [("unrolled Delaunay", lambda: revolution_triangulate(q, area[idx], a_floor, args.axis))]
                        else:
                            tries = [("alpha shape", lambda: alpha_surface(q, area[idx], a_floor, k_edge=2.5)
                                      if len(idx) <= 600_000 else None),
                                     ("neighbour fans", lambda: knn_triangulate(q, h_loc))]
                        for name, fn in tries:
                            try:
                                t_ = fn()
                            except ImportError:
                                raise
                            except Exception as e:
                                print(f"  {sf}: {name} -> error ({type(e).__name__})"); t_ = None
                            if t_ is None:
                                print(f"  {sf}: {name} -> failed")
                                continue
                            c_ = cov(q, t_)
                            print(f"  {sf}: {name} -> {len(t_):,} triangles, covers {c_:.2f}x")
                            if 0.7 < c_ < 1.4:
                                tri = t_
                                break
                    # 3) shrink-wrap: always gives a solid skin
                    if tri is None and method in ("auto", "wrap"):
                        try:
                            r_ = shrinkwrap(pts[full], np.sqrt(np.maximum(area[full], 1e-30)))
                        except (ImportError, MemoryError):
                            raise
                        except Exception as e:
                            print(f"  {sf}: shrink-wrap -> error ({type(e).__name__}: {e})"); r_ = None
                        if r_ is not None:
                            from scipy.spatial import cKDTree
                            P_out, tri = r_
                            dd, nn = cKDTree(pts[full]).query(P_out, k=4, workers=-1)
                            wgt = 1.0 / np.maximum(dd, 1e-12)
                            wgt /= wgt.sum(1, keepdims=True)
                            fl = {k: (a_[full][nn] * wgt).sum(1).astype(np.float32) for k, a_ in fields.items()}
                            print(f"  {sf}: shrink-wrap -> {len(tri):,} triangles (closed skin)")
                        else:
                            print(f"  {sf}: shrink-wrap -> failed")
                except ImportError as e:
                    print(f"  missing package ({e}) -> keeping points. Fix: pip install scipy scikit-image")
                    mesh_set = set()
                print(f"  {sf}: ==> " + ("MESH" if tri is not None else "POINTS (no surface)"))
            normals = vertex_normals(P_out, tri) if tri is not None else None
            parts.append({"name": sf, "pts": P_out, "tris": tri, "normals": normals,
                          "width": widths[sf], "fields": fl})
        med = float(np.median(np.concatenate(list(widths.values()))))
        print(f"  point cloud, surfaces {surfaces}: {n_sel:,} -> {n_keep:,} points, median point size {med:.4g}")
    else:
        raw = [(s,) + surface_triangles(tris, masks[s]) for s in surfaces]
        n_tri = sum(len(t) for _, _, t in raw)
        h = None
        if args.target_tris and n_tri > args.target_tris:
            area = sum(surface_area(pts[u], t) for _, u, t in raw)
            h = float(np.sqrt(2.0 * area / args.target_tris))
        for s, used, t in raw:
            p = pts[used]
            v = {k: arr[used] for k, arr in fields.items()}
            if h is not None:
                p, t, v = cluster_decimate(p, t, v, h)
            parts.append({"name": s, "pts": p, "tris": t, "normals": vertex_normals(p, t), "fields": v})
        n_out = sum(len(p["tris"]) for p in parts)
        print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = None
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]
    sc = float(args.scale)

    all_pts, ax_mean = [], {}
    for i, info in enumerate(infos, 1):
        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        # Sector_00 holds the real geometry; the other sectors are instanced copies of it
        base = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_00")
        getattr(base, rot_op)().Set(0.0)
        if args.flat:
            # the material must live INSIDE Sector_00, otherwise the instanced copies
            # (Sector_01..12) cannot see it and lose it
            mat = make_material(stage, f"/Wheel/Imp{i}/Sector_00/Looks/FieldMat", flat=True)
            UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(mat)
        for part in info["parts"]:
            p, t = part["pts"] * np.float32(sc), part["tris"]
            all_pts.append(p)
            ax_mean.setdefault(part["name"], []).append(float(p[:, {"x": 0, "y": 1, "z": 2}[args.axis]].mean()))
            path = f"/Wheel/Imp{i}/Sector_00/{part['name']}"
            if t is None:      # point cloud: dense, sized points that read as a surface
                m = UsdGeom.Points.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                wd = np.asarray(part["width"], dtype=np.float32) * np.float32(sc)
                if wd.ndim == 0:
                    wd = np.full(len(p), float(wd), dtype=np.float32)
                m.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(wd)))
            else:
                m = UsdGeom.Mesh.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
                m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
                if part.get("normals") is not None:
                    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(part["normals"])))
                    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        for k in range(1, args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(base.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    # look from the INLET side (where the blades stand on the hub), not from behind the hub disc
    am = {k: np.mean(v) for k, v in ax_mean.items()}
    front = next((am[k] for k in ("blade", "shroud", "inlet") if k in am), None)
    sgn = 1.0
    if front is not None and "hub" in am:
        sgn = 1.0 if front > am["hub"] else -1.0
    if args.view == "back":
        sgn = -sgn
    ea = sgn * e[ai]
    print(f"Axial camera looks from the {'inlet (front)' if args.view == 'front' else 'back'} side")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * ea, c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * ea - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    if not args.no_lights:
        # our own lights, so every face is lit no matter which way it points
        # (the hub faces the axial camera and gets no light from Isaac Sim's default rig)
        from pxr import UsdLux
        UsdGeom.Scope.Define(stage, "/Wheel/Lights")
        dome = UsdLux.DomeLight.Define(stage, "/Wheel/Lights/Dome")
        dome.CreateIntensityAttr(float(args.light) * 0.6)
        for name, eye, inten in (("Key", c + 3.0 * R * ea + 1.0 * R * e[p2], 1.0),
                                 ("Fill", c + R * (2.0 * ea - 1.6 * e[p1] + 1.2 * e[p2]), 0.5),
                                 ("Back", c - 3.0 * R * ea, 0.5)):
            lt = UsdLux.DistantLight.Define(stage, f"/Wheel/Lights/{name}")
            lt.CreateIntensityAttr(float(args.light) * inten)
            lt.CreateAngleAttr(1.0)
            up = e[p2] if abs(np.dot(e[p2], (c - eye) / np.linalg.norm(c - eye))) < 0.99 else e[p1]
            m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, c)),
                                        Gf.Vec3d(*map(float, up))).GetInverse()
            UsdGeom.Xformable(lt).AddTransformOp().Set(m)
    stage.GetRootLayer().Save()

    # self-check: reopen the file and report what is actually in it
    chk = Usd.Stage.Open(out)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(chk.GetDefaultPrim()).ComputeAlignedRange()
    n_inst = sum(1 for p in chk.Traverse() if p.IsInstance())
    print(f"Check: {n_inst} instanced sectors; world bounding box "
          f"{tuple(round(v, 2) for v in box.GetMin())} .. {tuple(round(v, 2) for v in box.GetMax())}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--mode", default="auto", choices=["auto", "mesh", "points"],
                    help="auto = mesh if the file has triangles/edges, else point cloud")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="mesh mode: approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--view", default="front", choices=["front", "back"],
                    help="side the axial camera looks from: front = inlet side (default)")
    ap.add_argument("--light", type=float, default=1500.0, help="light intensity (stage lights)")
    ap.add_argument("--no-lights", action="store_true", help="do not add lights to the file")
    ap.add_argument("--cmap", default=None,
                    help="matplotlib colormap, e.g. viridis (like the team plots), turbo, coolwarm")
    ap.add_argument("--surface-method", default="auto", choices=["auto", "edges", "grid", "rebuild", "wrap"],
                    help="how to turn points into a surface: auto tries edges -> grid -> rebuild -> wrap")
    ap.add_argument("--mesh-surfaces", default="hub,shroud,blade",
                    help="point-only files: surfaces rebuilt as real triangle surfaces (needs scipy); "
                         "others stay points. Use \"\" for none")
    ap.add_argument("--target-points", type=int, default=500_000,
                    help="point mode: points kept per impeller file; 0 = keep all")
    ap.add_argument("--width-scale", type=float, default=1.5,
                    help="point mode: point diameter vs. its cell size (bigger = more solid/blobby)")
    ap.add_argument("--flat", action="store_true",
                    help="unlit emissive material (flat colors like the figure); default: plain displayColor")
    ap.add_argument("--scale", type=float, default=20.0,
                    help="multiply all coordinates (default 20; the file's units are tiny for Omniverse)")
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite the output file if it exists (never do this while it is open in Isaac Sim)")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    if os.path.exists(out) and not args.overwrite:
        stem, ext = os.path.splitext(out)
        n = 2
        while os.path.exists(f"{stem}_{n}{ext}"):
            n += 1
        out = f"{stem}_{n}{ext}"
        print(f"{os.path.basename(args.out or out)} already exists (it may be open in Isaac Sim) -> writing {out}")
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = args.cmap or ("coolwarm" if symmetric else "turbo")
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print("\nSummary:")
    for i, info in enumerate(infos, 1):
        for part in info["parts"]:
            kind = f"MESH, {len(part['tris']):,} triangles" if part["tris"] is not None else "POINTS (no surface)"
            print(f"  impeller {i} {part['name']:>7}: {kind}")
    print(f"\n>>> OPEN THIS FILE IN ISAAC SIM (close older ones first): {os.path.abspath(out)}")


if __name__ == "__main__":
    sys.exit(main())







#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr
  * works from a surface mesh if the .vtp has one; if the file only holds points, it builds
    the wheel from dense sized points (--mode points) that read as a surface

What it writes
  /Wheel
    /Imp1/Sector_00/{blade,hub,shroud}    the real geometry of one passage (vertex colors)
    /Imp1/Sector_01 .. Sector_12          instanced copies, rotated about the axis
    /Imp2/...                             same for impeller 02
    /Looks/FieldMat                       only with --flat: unlit material showing the colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    if getattr(mesh, "n_strips", 0):
        t = np.asarray(mesh.triangulate().faces)
        if t.size:
            print(f"  the file stores triangle strips -> {t.size // 4:,} triangles")
            return t.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    edges = None
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        edges = lines.reshape(-1, 3)[:, 1:]
    elif lines.size:                                   # polylines: split into segments
        seg, i = [], 0
        while i < lines.size:
            n_ = int(lines[i]); ids = lines[i + 1:i + 1 + n_]
            seg.append(np.c_[ids[:-1], ids[1:]]); i += n_ + 1
        edges = np.concatenate(seg) if seg else None
    if edges is None:                                   # graph edges saved as a data array (MeshGraphNet)
        n = mesh.n_points
        for where in ("field_data", "cell_data"):
            store = getattr(mesh, where)
            for k in store.keys():
                a = np.asarray(store[k])
                if a.ndim == 2 and 2 in a.shape and np.issubdtype(a.dtype, np.number) and a.size > 2 * n:
                    a = a if a.shape[1] == 2 else a.T
                    if np.all(np.mod(a[:1000], 1) == 0) and a.min() >= 0 and a.max() < n:
                        print(f"  found graph edges in {where}['{k}'] ({len(a):,})")
                        edges = a.astype(np.int64)
                        break
            if edges is not None:
                break
    if edges is not None and len(edges):
        print(f"  no polygons, but the file stores {len(edges):,} grid edges -> surface faces come from them")
        mesh_triangles.edges = edges
        return None
    print(f"  no triangles or edges in {path}: cells={mesh.n_cells:,}, polygon-array={faces.size:,}, "
          f"line-array={lines.size:,}, vertex-array={np.asarray(mesh.verts).size:,}  -> treating as a point cloud")
    return None


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    mesh_triangles.edges = None
    tris = mesh_triangles(mesh, path)
    if mesh_triangles.edges is not None:
        data["__edges__"] = mesh_triangles.edges
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    c = matplotlib.colormaps[cmap](t)[:, :3]
    # matplotlib colors are sRGB; USD/RTX expects linear colors. Without this the
    # colors look washed out (too pale / whitish) in Isaac Sim.
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c.astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


def revolution_triangulate(p, area, a_floor, axis, k_edge=3.5):
    """Rebuild a surface of revolution (hub, shroud) from its points alone.
    The points are unrolled into a flat chart (meridional arc length m, circumferential
    length r*theta), triangulated there with Delaunay, and long triangles that bridge
    real holes / sector edges are dropped. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import Delaunay

    ai = {"x": 0, "y": 1, "z": 2}[axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    ax = p[:, ai].astype(np.float64)
    r = np.hypot(p[:, p1], p[:, p2]).astype(np.float64)
    th = np.arctan2(p[:, p2], p[:, p1])
    th = np.angle(np.exp(1j * (th - np.angle(np.mean(np.exp(1j * th))))))

    axn = (ax - ax.min()) / max(float(np.ptp(ax)), 1e-12)
    rn = (r - r.min()) / max(float(np.ptp(r)), 1e-12)
    c = np.corrcoef(ax, r)[0, 1] if np.ptp(ax) > 1e-12 and np.ptp(r) > 1e-12 else 1.0
    t = (axn if c >= 0 else -axn) + rn          # strictly increasing along the meridional curve
    edges = np.unique(np.quantile(t, np.linspace(0, 1, 401)))
    nb = len(edges) - 1
    ib = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nb - 1)
    cnt = np.maximum(np.bincount(ib, minlength=nb), 1)
    tb, axb, rb = (np.bincount(ib, weights=w, minlength=nb) / cnt for w in (t, ax, r))
    m = np.interp(t, tb, np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(axb), np.diff(rb)))]))
    tri = Delaunay(np.c_[m, r * th]).simplices

    q = p.astype(np.float64)
    e = np.maximum.reduce([np.linalg.norm(q[tri[:, i]] - q[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tri[:, i]] for i in range(3)]), a_floor))
    tri = tri[e < k_edge * local]
    if not len(tri):
        return None
    # consistent winding in the chart (counter-clockwise), so normals are consistent
    c = np.c_[m, r * th]
    d1, d2 = c[tri[:, 1]] - c[tri[:, 0]], c[tri[:, 2]] - c[tri[:, 0]]
    flip = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri.astype(np.int32)


def knn_triangulate(P, h, K=14, r_fac=2.4, gap_deg=100.0, cos_min=0.5, chunk=250_000):
    """Triangulate a thin sheet (blade) from points alone, with no chart needed.
    Each point looks at its nearest neighbours that lie in its own tangent plane,
    sorts them by angle and forms a fan of triangles. A triangle is kept only if at
    least two of its three vertices proposed it, which removes most false links.
    P: (N,3) points, h: (N,) local spacing. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import cKDTree

    P = np.asarray(P, dtype=np.float64)
    N = len(P)
    if N < 10 or N > 2_000_000:
        return None
    K = min(K, N - 1)
    dist, nb = cKDTree(P).query(P, k=K + 1, workers=-1)
    dist, nb = dist[:, 1:], nb[:, 1:]
    lim = r_fac * h
    gap = np.radians(gap_deg)
    cand = []
    # normals (PCA of near neighbours), done in chunks to bound memory
    nrm = np.empty((N, 3))
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        Q = P[nb[sl]] - P[sl, None, :]
        w = (dist[sl] < lim[sl, None]).astype(np.float64)
        C = np.einsum("nk,nki,nkj->nij", w, Q, Q) + 1e-18 * np.eye(3)
        nrm[sl] = np.linalg.eigh(C)[1][:, :, 0]
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        ids = np.arange(sl.start, sl.stop)
        n, nbs = nrm[sl], nb[sl]
        Q = P[nbs] - P[sl, None, :]
        ok = ((dist[sl] < lim[sl, None])
              & (np.abs(np.einsum("ni,nki->nk", n, nrm[nbs])) > cos_min)
              & (np.abs(np.einsum("ni,nki->nk", n, Q)) < 0.45 * dist[sl]))
        a0 = np.where(np.abs(n[:, 0]) < 0.9, 1.0, 0.0)
        ref = np.stack([a0, 1.0 - a0, np.zeros_like(a0)], axis=1)
        e1 = np.cross(n, ref)
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-18)
        e2 = np.cross(n, e1)
        ang = np.arctan2(np.einsum("ni,nki->nk", e2, Q), np.einsum("ni,nki->nk", e1, Q))
        ang[~ok] = np.inf
        order = np.argsort(ang, axis=1)
        ang = np.take_along_axis(ang, order, axis=1)
        nbs = np.take_along_axis(nbs, order, axis=1)
        okc = np.isfinite(ang)
        for k in range(K - 1):               # consecutive neighbours -> triangle fan
            m = okc[:, k] & okc[:, k + 1] & ((ang[:, k + 1] - ang[:, k]) < gap)
            if m.any():
                cand.append(np.stack([ids[m], nbs[m, k], nbs[m, k + 1]], axis=1))
        cnt = okc.sum(axis=1)                # closing triangle of the fan
        rows = np.flatnonzero(cnt >= 3)
        if len(rows):
            last = cnt[rows] - 1
            wrap = ang[rows, 0] + 2 * np.pi - ang[rows, last]
            m = wrap < gap
            r_ = rows[m]
            if len(r_):
                cand.append(np.stack([ids[r_], nbs[r_, last[m]], nbs[r_, 0]], axis=1))
    if not cand:
        return None
    t = np.sort(np.concatenate(cand), axis=1).astype(np.int64)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])
    t = t[ok]
    key = (t[:, 0] * N + t[:, 1]) * N + t[:, 2]
    uniq, counts = np.unique(key, return_counts=True)
    uniq = uniq[counts >= 2]
    if not len(uniq):
        return None
    tri = np.stack([uniq // (N * N), (uniq // N) % N, uniq % N], axis=1)
    e = np.maximum.reduce([np.linalg.norm(P[tri[:, i]] - P[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    tri = tri[e < 2.0 * lim[tri[:, 0]]]
    return tri.astype(np.int32) if len(tri) else None


def alpha_surface(p, area, a_floor, k_edge=3.0):
    """Surface of a thin solid (blade) from points: 3D Delaunay, keep the tetrahedra whose edges
    are short compared with the LOCAL point spacing (a local 'alpha shape'), then keep the faces
    that belong to exactly one kept tetrahedron = the outer skin. Returns triangles or None."""
    from scipy.spatial import Delaunay

    q = p.astype(np.float64)
    tet = Delaunay(q).simplices
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    e = np.maximum.reduce([np.linalg.norm(q[tet[:, a]] - q[tet[:, b]], axis=1) for a, b in pairs])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tet[:, i]] for i in range(4)]), a_floor))
    tet = tet[e < k_edge * local]
    if len(tet) == 0:
        return None
    f = np.concatenate([tet[:, [0, 1, 2]], tet[:, [0, 1, 3]], tet[:, [0, 2, 3]], tet[:, [1, 2, 3]]])
    f.sort(axis=1)
    n = len(p)
    key = (f[:, 0].astype(np.int64) * n + f[:, 1]) * n + f[:, 2]
    _, first, cnt = np.unique(key, return_index=True, return_counts=True)
    tri = f[first[cnt == 1]]
    return tri.astype(np.int32) if len(tri) else None


def faces_from_edges(edges, mask):
    """The real CFD surface mesh from the grid edges: keep the edges whose two ends are both
    on this surface, then every closed loop of 3 edges is a triangle and every closed loop
    of 4 edges is a quad (split into 2 triangles). Returns (surface point ids, triangles)."""
    e = np.asarray(edges)
    keep = mask[e[:, 0]] & mask[e[:, 1]]
    full = np.flatnonzero(mask)
    loc = np.full(len(mask), -1, dtype=np.int64)
    loc[full] = np.arange(len(full))
    e = np.sort(loc[e[keep]], axis=1)
    e = e[e[:, 0] != e[:, 1]]
    n = len(full)
    key = np.unique(e[:, 0] * n + e[:, 1])
    a, b = key // n, key % n
    if not len(a):
        return full, None
    tri3 = edges_to_triangles(np.c_[a, b], n).astype(np.int64)
    # neighbour lists
    src = np.concatenate([a, b]); dst = np.concatenate([b, a])
    o = np.argsort(src, kind="stable"); src, dst = src[o], dst[o]
    start = np.searchsorted(src, np.arange(n + 1)); deg = np.diff(start)
    D = int(deg.max())
    nbr = np.full((n, D), -1, dtype=np.int64)
    col = np.arange(len(src)) - start[src]
    nbr[src, col] = dst
    # every node m with two neighbours x<y is a path x-m-y; two different middles for the
    # same (x,y) that are not themselves adjacent close a 4-loop x-m1-y-m2
    xs, ys, ms = [], [], []
    for i in range(D):
        for j in range(i + 1, D):
            ok = (nbr[:, i] >= 0) & (nbr[:, j] >= 0)
            x, y = np.minimum(nbr[ok, i], nbr[ok, j]), np.maximum(nbr[ok, i], nbr[ok, j])
            xs.append(x); ys.append(y); ms.append(np.flatnonzero(ok))
    x, y, m = np.concatenate(xs), np.concatenate(ys), np.concatenate(ms)
    pk = x * n + y
    adj = np.isin(pk, key)                      # x,y adjacent -> that's a triangle, not a quad diagonal
    x, y, m, pk = x[~adj], y[~adj], m[~adj], pk[~adj]
    o = np.lexsort((m, pk)); x, y, m, pk = x[o], y[o], m[o], pk[o]
    same = pk[1:] == pk[:-1]
    i = np.flatnonzero(same)
    q = np.c_[x[i], m[i], y[i], m[i + 1]]
    if len(q):
        qs = np.sort(q, axis=1)
        _, u = np.unique(qs[:, 0] * n ** 3 + qs[:, 1] * n ** 2 + qs[:, 2] * n + qs[:, 3], return_index=True)
        q = q[u]
        tri4 = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    else:
        tri4 = np.zeros((0, 3), dtype=np.int64)
    tri = np.concatenate([tri3, tri4])
    return full, (tri.astype(np.int32) if len(tri) else None)


def local_spacing(P, k=6):
    """Typical distance to the nearest neighbours of every point (used when there is no 'area')."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, dtype=np.float64)
    d, _ = cKDTree(P).query(P, k=min(k + 1, len(P)), workers=-1)
    return np.median(d[:, 1:], axis=1)


def ordered_grid_triangulate(P, area, max_lag=60000, k=12):
    """CFD surface grids (TRAF is a structured solver) are often written row by row.
    If so, point i's neighbours are i+-1 and i+-L (L = row length), and the quads
    (i, i+1, i+L+1, i+L) ARE the original surface mesh. Detects L from the data,
    keeps only quads whose sides and area match the local cell size. None if the
    file order is not a grid."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    N = len(P)
    if N < 200:
        return None
    sub = np.random.default_rng(1).choice(N, size=min(N, 200_000), replace=False)
    _, nb = cKDTree(P).query(P[sub], k=min(k + 1, N), workers=-1)
    dl = np.abs(nb[:, 1:] - sub[:, None])
    frac1 = float(np.mean((dl == 1).any(axis=1)))
    if frac1 < 0.6:
        return None
    dl = dl.ravel()
    dl = dl[(dl > 1) & (dl <= max_lag)]
    if not len(dl):
        return None
    cnt = np.bincount(dl)
    lags = [int(L) for L in np.argsort(cnt)[::-1][:12] if L >= 3 and cnt[L] > 0.02 * len(sub)]  # most frequent first
    if not lags:
        return None
    h = np.sqrt(np.maximum(area, 1e-30))
    nrm = lambda x, y: np.linalg.norm(P[x] - P[y], axis=1)
    taken = np.zeros(N, dtype=bool)
    out, ratio_ref = [], None
    for L in lags:
        a = np.flatnonzero(~taken[: max(N - L - 1, 0)])
        if not len(a):
            continue
        b, c, d = a + 1, a + L + 1, a + L
        lim = 5.0 * h[a]
        ok = (nrm(a, b) < lim) & (nrm(b, c) < lim) & (nrm(c, d) < lim) & (nrm(d, a) < lim)
        qa = 0.5 * np.linalg.norm(np.cross(P[c] - P[a], P[d] - P[b]), axis=1)
        ok &= qa > 0.2 * nrm(a, b) * nrm(a, d)          # not flat (rejects lags along a row)
        ratio = qa / np.maximum(area[a], 1e-30)
        if ratio_ref is None and ok.sum() > 100:
            ratio_ref = float(np.median(ratio[ok]))     # calibrates whatever 'area' means
        if ratio_ref is None:
            continue
        ok &= (ratio > 0.35 * ratio_ref) & (ratio < 1.7 * ratio_ref)
        a, b, c, d = a[ok], b[ok], c[ok], d[ok]
        if not len(a):
            continue
        taken[a] = True
        out += [np.c_[a, b, c], np.c_[a, c, d]]
    if not out:
        return None
    return np.concatenate(out).astype(np.int32)


def shrinkwrap(P, h, budget=40e6):
    """Guaranteed solid surface from points: fill sparse spots with small tangent patches,
    compute the distance to the points on a voxel grid and take the iso-surface just
    outside them (marching cubes). Every part comes out as a closed skin, slightly
    thickened (about one voxel). Returns (verts, tris) or None."""
    from scipy.spatial import cKDTree
    from scipy import ndimage

    P = np.asarray(P, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    ext = P.max(0) - P.min(0)
    vox = max(0.5 * float(np.median(h)), float(np.prod(np.maximum(ext, 1e-9)) / budget) ** (1 / 3))
    for _ in range(5):                                     # keep the grid inside the budget
        dims = np.ceil((ext + 8 * vox) / vox).astype(int) + 1
        if np.prod(dims.astype(float)) <= 1.5 * budget:
            break
        vox *= (np.prod(dims.astype(float)) / budget) ** (1 / 3)

    # 1) fill sparse places: points whose cell is bigger than ~1.2 voxels get a small patch
    tree = cKDTree(P)
    big = np.flatnonzero(h > 1.2 * vox)
    extra = []
    if len(big):
        _, nb = tree.query(P[big], k=min(10, len(P)), workers=-1)
        Q = P[nb] - P[big, None, :]
        C = np.einsum("nki,nkj->nij", Q, Q)
        ev = np.linalg.eigh(C)[1]
        t1, t2 = ev[:, :, 2], ev[:, :, 1]                  # tangent directions
        m = np.minimum(np.ceil(h[big] / vox).astype(int), 20)
        rng = np.random.default_rng(3)
        for mm in np.unique(m):
            sel = np.flatnonzero(m == mm)
            g = (np.arange(mm) + 0.5) / mm - 0.5
            gu, gv = [x.ravel() for x in np.meshgrid(g, g)]
            s = h[big[sel], None]
            jit = 0.15 / mm
            uu = (gu[None, :] + jit * rng.standard_normal((len(sel), len(gu)))) * s
            vv = (gv[None, :] + jit * rng.standard_normal((len(sel), len(gu)))) * s
            extra.append((P[big[sel], None, :] + uu[..., None] * t1[sel, None, :]
                          + vv[..., None] * t2[sel, None, :]).reshape(-1, 3))
    D = np.concatenate([P] + extra) if extra else P
    if len(D) > 25_000_000:
        return None

    # 2) distance field in a narrow band around the points
    lo = D.min(0) - 4 * vox
    dims = np.ceil((D.max(0) + 4 * vox - lo) / vox).astype(int) + 1
    occ = np.zeros(dims, dtype=bool)
    ijk = np.clip(np.round((D - lo) / vox).astype(int), 0, dims - 1)
    occ[tuple(ijk.T)] = True
    band = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3), bool), iterations=3)
    del occ
    idx = np.flatnonzero(band.ravel())
    del band
    dtree = cKDTree(D)
    F = np.full(int(np.prod(dims)), 4.0 * vox, dtype=np.float32)
    for i0 in range(0, len(idx), 2_000_000):
        ii = idx[i0:i0 + 2_000_000]
        cen = lo + np.stack(np.unravel_index(ii, dims), axis=1) * vox
        F[ii] = dtree.query(cen, k=1, workers=-1)[0]
    F = F.reshape(dims)
    level = 1.1 * vox

    # 3) iso-surface
    try:
        from skimage.measure import marching_cubes
        verts, tris, mc_n, _ = marching_cubes(F, level=level, spacing=(vox, vox, vox))
        verts = verts + lo
        tris = tris.astype(np.int32)
    except ImportError:
        import pyvista as pv
        g = pv.ImageData(dimensions=tuple(int(x) for x in dims), spacing=(vox, vox, vox), origin=tuple(lo))
        g.point_data["d"] = F.ravel(order="F")
        surf = g.contour([level], scalars="d").triangulate()
        if surf.n_points == 0:
            return None
        verts = np.asarray(surf.points, dtype=np.float64)
        tris = np.asarray(surf.faces).reshape(-1, 4)[:, 1:].astype(np.int32)
    if not len(tris):
        return None
    # winding so the normals point away from the points (outward), for correct lighting
    vn = vertex_normals(verts, tris)
    out_dir = verts - D[dtree.query(verts, k=1, workers=-1)[1]]
    if np.mean(np.einsum("ij,ij->i", vn, out_dir)) < 0:
        tris = tris[:, [0, 2, 1]]
    return verts.astype(np.float32), tris


def vertex_normals(P, tris):
    """Area-weighted smooth vertex normals."""
    p = np.asarray(P, dtype=np.float64)
    fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    nrm = np.zeros_like(p)
    for c in range(3):
        for k in range(3):
            nrm[:, c] += np.bincount(tris[:, k], weights=fn[:, c], minlength=len(p))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-18)
    return nrm.astype(np.float32)


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, " + (f"{len(tris):,} triangles" if tris is not None else "no triangles"))

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")
    points_mode = tris is None or args.mode == "points"
    if tris is None and args.mode == "mesh":
        raise ValueError(f"{path}: --mode mesh needs triangles, but the file has none")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    masks = {s: data[s] > 0.5 for s in surfaces}
    union = np.zeros(len(pts), dtype=bool)
    for m in masks.values():
        union |= m
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    parts = []
    if points_mode:
        rng = np.random.default_rng(0)
        n_sel = int(union.sum())
        keeps, widths = [], {}
        area, a_floor = None, 0.0
        akey = next((k for k in data if k.lower() == "area"), None) or \
            next((k for k in data if "area" in k.lower() and np.asarray(data[k]).ndim == 1), None)
        if akey is not None:
            if akey != "area":
                print(f"  using '{akey}' as the cell-area array")
            data["area"] = data[akey]
            # The mesh is very non-uniform (cell areas span ~5 orders of magnitude), so
            #  1) thin by AREA (uniform coverage, not uniform point count) and
            #  2) size every point from its own cell area, so there are no holes.
            area = data["area"].astype(np.float64)
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
            total_area = sum(tot.values())
            for sf in surfaces:
                idx_s = np.flatnonzero(masks[sf])
                n_s = len(idx_s)
                if args.target_points:
                    n_s = int(min(len(idx_s), max(1, round(args.target_points * tot[sf] / total_area))))
                if n_s >= len(idx_s):
                    idx = idx_s
                else:
                    cum = np.cumsum(area[idx_s])
                    pos = (np.arange(n_s) + rng.random()) * (cum[-1] / n_s)
                    j = np.unique(np.minimum(np.searchsorted(cum, pos), len(idx_s) - 1))
                    idx = idx_s[j]
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            a_floor = total_area / n_keep if n_keep < n_sel else 0.0
            for sf, idx in keeps:
                widths[sf] = (args.width_scale * np.sqrt(np.maximum(area[idx], a_floor))).astype(np.float32)
        else:
            frac = min(1.0, args.target_points / max(n_sel, 1)) if args.target_points else 1.0
            for sf in surfaces:
                idx = np.flatnonzero(masks[sf])
                if frac < 1.0:
                    idx = np.sort(rng.choice(idx, size=max(1, int(len(idx) * frac)), replace=False))
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            w0 = args.width_scale * np.sqrt(float(np.sum(np.ptp(pts[union], axis=0) ** 2)) / max(n_keep, 1))
            for sf, idx in keeps:
                widths[sf] = np.full(len(idx), w0, dtype=np.float32)
        mesh_set = {x.strip() for x in args.mesh_surfaces.split(",") if x.strip()}
        method = getattr(args, "surface_method", "auto")
        if area is None and mesh_set:
            print("  NOTE: no 'area' array in the file -> estimating point spacing from neighbours")
            area = np.zeros(len(pts))
            u_idx = np.flatnonzero(union)
            from scipy.spatial import cKDTree
            for sf_ in surfaces:                      # area per point = pi*d_k^2/k (2D density estimate)
                ii = np.flatnonzero(masks[sf_])
                dk = cKDTree(pts[ii]).query(pts[ii], k=min(9, len(ii)), workers=-1)[0][:, -1]
                area[ii] = np.pi * dk.astype(np.float64) ** 2 / 8.0
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
        for sf, idx in keeps:
            P_out, tri, fl = pts[idx], None, {k: a_[idx] for k, a_ in fields.items()}
            if sf in mesh_set:
                full = np.flatnonzero(masks[sf])
                cov = lambda P_, t_: 0.5 * np.linalg.norm(np.cross(
                    P_[t_[:, 1]].astype(np.float64) - P_[t_[:, 0]], P_[t_[:, 2]].astype(np.float64) - P_[t_[:, 0]]),
                    axis=1).sum() / max(tot[sf], 1e-30)
                try:
                    # 0) the real CFD surface cells, from the grid edges stored in the file
                    if "__edges__" in data and method in ("auto", "edges", "grid"):
                        full_e, t_ = faces_from_edges(data["__edges__"], masks[sf])
                        if t_ is not None:
                            used = np.unique(t_).size / max(len(full_e), 1)
                            c_ = cov(pts[full_e], t_)
                            print(f"  {sf}: CFD grid faces from the file's edges -> {len(t_):,} triangles, "
                                  f"uses {used:.0%} of the points, covers {c_:.2f}x")
                            if used > 0.7:
                                P_out, tri, fl = pts[full_e], t_, {k: a_[full_e] for k, a_ in fields.items()}
                        else:
                            print(f"  {sf}: CFD grid faces from the file's edges -> none found")
                    # 1) the CFD grid hidden in the point order
                    if tri is None and method in ("auto", "grid"):
                        try:
                            t_ = ordered_grid_triangulate(pts[full], area[full])
                        except ImportError:
                            raise
                        except Exception as e:
                            print(f"  {sf}: grid from point order -> error ({type(e).__name__})"); t_ = None
                        c_ = cov(pts[full], t_) if t_ is not None else 0.0
                        print(f"  {sf}: grid from point order -> "
                              + (f"{len(t_):,} triangles, covers {c_:.2f}x" if t_ is not None else "file order is not a grid"))
                        if t_ is not None and 0.75 < c_ < 1.3:
                            P_out, tri, fl = pts[full], t_, {k: a_[full] for k, a_ in fields.items()}
                    # 2) rebuild from the points
                    if tri is None and method in ("auto", "rebuild"):
                        q = pts[idx]
                        h_loc = np.sqrt(np.maximum(area[idx], a_floor))
                        if sf in ("hub", "shroud"):
                            tries = [("unrolled Delaunay", lambda: revolution_triangulate(q, area[idx], a_floor, args.axis))]
                        else:
                            tries = [("alpha shape", lambda: alpha_surface(q, area[idx], a_floor, k_edge=2.5)
                                      if len(idx) <= 600_000 else None),
                                     ("neighbour fans", lambda: knn_triangulate(q, h_loc))]
                        for name, fn in tries:
                            try:
                                t_ = fn()
                            except ImportError:
                                raise
                            except Exception as e:
                                print(f"  {sf}: {name} -> error ({type(e).__name__})"); t_ = None
                            if t_ is None:
                                print(f"  {sf}: {name} -> failed")
                                continue
                            c_ = cov(q, t_)
                            print(f"  {sf}: {name} -> {len(t_):,} triangles, covers {c_:.2f}x")
                            if 0.7 < c_ < 1.4:
                                tri = t_
                                break
                    # 3) shrink-wrap: always gives a solid skin
                    if tri is None and method in ("auto", "wrap"):
                        try:
                            r_ = shrinkwrap(pts[full], np.sqrt(np.maximum(area[full], 1e-30)))
                        except (ImportError, MemoryError):
                            raise
                        except Exception as e:
                            print(f"  {sf}: shrink-wrap -> error ({type(e).__name__}: {e})"); r_ = None
                        if r_ is not None:
                            from scipy.spatial import cKDTree
                            P_out, tri = r_
                            dd, nn = cKDTree(pts[full]).query(P_out, k=4, workers=-1)
                            wgt = 1.0 / np.maximum(dd, 1e-12)
                            wgt /= wgt.sum(1, keepdims=True)
                            fl = {k: (a_[full][nn] * wgt).sum(1).astype(np.float32) for k, a_ in fields.items()}
                            print(f"  {sf}: shrink-wrap -> {len(tri):,} triangles (closed skin)")
                        else:
                            print(f"  {sf}: shrink-wrap -> failed")
                except ImportError as e:
                    print(f"  missing package ({e}) -> keeping points. Fix: pip install scipy scikit-image")
                    mesh_set = set()
                print(f"  {sf}: ==> " + ("MESH" if tri is not None else "POINTS (no surface)"))
            normals = vertex_normals(P_out, tri) if tri is not None else None
            parts.append({"name": sf, "pts": P_out, "tris": tri, "normals": normals,
                          "width": widths[sf], "fields": fl})
        med = float(np.median(np.concatenate(list(widths.values()))))
        print(f"  point cloud, surfaces {surfaces}: {n_sel:,} -> {n_keep:,} points, median point size {med:.4g}")
    else:
        raw = [(s,) + surface_triangles(tris, masks[s]) for s in surfaces]
        n_tri = sum(len(t) for _, _, t in raw)
        h = None
        if args.target_tris and n_tri > args.target_tris:
            area = sum(surface_area(pts[u], t) for _, u, t in raw)
            h = float(np.sqrt(2.0 * area / args.target_tris))
        for s, used, t in raw:
            p = pts[used]
            v = {k: arr[used] for k, arr in fields.items()}
            if h is not None:
                p, t, v = cluster_decimate(p, t, v, h)
            parts.append({"name": s, "pts": p, "tris": t, "normals": vertex_normals(p, t), "fields": v})
        n_out = sum(len(p["tris"]) for p in parts)
        print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = None
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]
    sc = float(args.scale)

    all_pts = []
    for i, info in enumerate(infos, 1):
        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        # Sector_00 holds the real geometry; the other sectors are instanced copies of it
        base = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_00")
        getattr(base, rot_op)().Set(0.0)
        if args.flat:
            # the material must live INSIDE Sector_00, otherwise the instanced copies
            # (Sector_01..12) cannot see it and lose it
            mat = make_material(stage, f"/Wheel/Imp{i}/Sector_00/Looks/FieldMat", flat=True)
            UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(mat)
        for part in info["parts"]:
            p, t = part["pts"] * np.float32(sc), part["tris"]
            all_pts.append(p)
            path = f"/Wheel/Imp{i}/Sector_00/{part['name']}"
            if t is None:      # point cloud: dense, sized points that read as a surface
                m = UsdGeom.Points.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                wd = np.asarray(part["width"], dtype=np.float32) * np.float32(sc)
                if wd.ndim == 0:
                    wd = np.full(len(p), float(wd), dtype=np.float32)
                m.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(wd)))
            else:
                m = UsdGeom.Mesh.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
                m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
                if part.get("normals") is not None:
                    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(part["normals"])))
                    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        for k in range(1, args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(base.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    if not args.no_lights:
        # our own lights, so every face is lit no matter which way it points
        # (the hub faces the axial camera and gets no light from Isaac Sim's default rig)
        from pxr import UsdLux
        UsdGeom.Scope.Define(stage, "/Wheel/Lights")
        dome = UsdLux.DomeLight.Define(stage, "/Wheel/Lights/Dome")
        dome.CreateIntensityAttr(float(args.light) * 0.6)
        for name, eye, inten in (("Key", c + 3.0 * R * e[ai] + 1.0 * R * e[p2], 1.0),
                                 ("Fill", c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), 0.5),
                                 ("Back", c - 3.0 * R * e[ai], 0.5)):
            lt = UsdLux.DistantLight.Define(stage, f"/Wheel/Lights/{name}")
            lt.CreateIntensityAttr(float(args.light) * inten)
            lt.CreateAngleAttr(1.0)
            up = e[p2] if abs(np.dot(e[p2], (c - eye) / np.linalg.norm(c - eye))) < 0.99 else e[p1]
            m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, c)),
                                        Gf.Vec3d(*map(float, up))).GetInverse()
            UsdGeom.Xformable(lt).AddTransformOp().Set(m)
    stage.GetRootLayer().Save()

    # self-check: reopen the file and report what is actually in it
    chk = Usd.Stage.Open(out)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(chk.GetDefaultPrim()).ComputeAlignedRange()
    n_inst = sum(1 for p in chk.Traverse() if p.IsInstance())
    print(f"Check: {n_inst} instanced sectors; world bounding box "
          f"{tuple(round(v, 2) for v in box.GetMin())} .. {tuple(round(v, 2) for v in box.GetMax())}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--mode", default="auto", choices=["auto", "mesh", "points"],
                    help="auto = mesh if the file has triangles/edges, else point cloud")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="mesh mode: approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--light", type=float, default=1500.0, help="light intensity (stage lights)")
    ap.add_argument("--no-lights", action="store_true", help="do not add lights to the file")
    ap.add_argument("--cmap", default=None,
                    help="matplotlib colormap, e.g. viridis (like the team plots), turbo, coolwarm")
    ap.add_argument("--surface-method", default="auto", choices=["auto", "edges", "grid", "rebuild", "wrap"],
                    help="how to turn points into a surface: auto tries edges -> grid -> rebuild -> wrap")
    ap.add_argument("--mesh-surfaces", default="hub,shroud,blade",
                    help="point-only files: surfaces rebuilt as real triangle surfaces (needs scipy); "
                         "others stay points. Use \"\" for none")
    ap.add_argument("--target-points", type=int, default=500_000,
                    help="point mode: points kept per impeller file; 0 = keep all")
    ap.add_argument("--width-scale", type=float, default=1.5,
                    help="point mode: point diameter vs. its cell size (bigger = more solid/blobby)")
    ap.add_argument("--flat", action="store_true",
                    help="unlit emissive material (flat colors like the figure); default: plain displayColor")
    ap.add_argument("--scale", type=float, default=20.0,
                    help="multiply all coordinates (default 20; the file's units are tiny for Omniverse)")
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite the output file if it exists (never do this while it is open in Isaac Sim)")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    if os.path.exists(out) and not args.overwrite:
        stem, ext = os.path.splitext(out)
        n = 2
        while os.path.exists(f"{stem}_{n}{ext}"):
            n += 1
        out = f"{stem}_{n}{ext}"
        print(f"{os.path.basename(args.out or out)} already exists (it may be open in Isaac Sim) -> writing {out}")
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = args.cmap or ("coolwarm" if symmetric else "turbo")
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print("\nSummary:")
    for i, info in enumerate(infos, 1):
        for part in info["parts"]:
            kind = f"MESH, {len(part['tris']):,} triangles" if part["tris"] is not None else "POINTS (no surface)"
            print(f"  impeller {i} {part['name']:>7}: {kind}")
    print(f"\n>>> OPEN THIS FILE IN ISAAC SIM (close older ones first): {os.path.abspath(out)}")


if __name__ == "__main__":
    sys.exit(main())







#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr
  * works from a surface mesh if the .vtp has one; if the file only holds points, it builds
    the wheel from dense sized points (--mode points) that read as a surface

What it writes
  /Wheel
    /Imp1/Sector_00/{blade,hub,shroud}    the real geometry of one passage (vertex colors)
    /Imp1/Sector_01 .. Sector_12          instanced copies, rotated about the axis
    /Imp2/...                             same for impeller 02
    /Looks/FieldMat                       only with --flat: unlit material showing the colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    if getattr(mesh, "n_strips", 0):
        t = np.asarray(mesh.triangulate().faces)
        if t.size:
            print(f"  the file stores triangle strips -> {t.size // 4:,} triangles")
            return t.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    edges = None
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        edges = lines.reshape(-1, 3)[:, 1:]
    elif lines.size:                                   # polylines: split into segments
        seg, i = [], 0
        while i < lines.size:
            n_ = int(lines[i]); ids = lines[i + 1:i + 1 + n_]
            seg.append(np.c_[ids[:-1], ids[1:]]); i += n_ + 1
        edges = np.concatenate(seg) if seg else None
    if edges is None:                                   # graph edges saved as a data array (MeshGraphNet)
        n = mesh.n_points
        for where in ("field_data", "cell_data"):
            store = getattr(mesh, where)
            for k in store.keys():
                a = np.asarray(store[k])
                if a.ndim == 2 and 2 in a.shape and np.issubdtype(a.dtype, np.number) and a.size > 2 * n:
                    a = a if a.shape[1] == 2 else a.T
                    if np.all(np.mod(a[:1000], 1) == 0) and a.min() >= 0 and a.max() < n:
                        print(f"  found graph edges in {where}['{k}'] ({len(a):,})")
                        edges = a.astype(np.int64)
                        break
            if edges is not None:
                break
    if edges is not None and len(edges):
        print(f"  no polygons, but the file stores {len(edges):,} grid edges -> surface faces come from them")
        mesh_triangles.edges = edges
        return None
    print(f"  no triangles or edges in {path}: cells={mesh.n_cells:,}, polygon-array={faces.size:,}, "
          f"line-array={lines.size:,}, vertex-array={np.asarray(mesh.verts).size:,}  -> treating as a point cloud")
    return None


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    mesh_triangles.edges = None
    tris = mesh_triangles(mesh, path)
    if mesh_triangles.edges is not None:
        data["__edges__"] = mesh_triangles.edges
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    c = matplotlib.colormaps[cmap](t)[:, :3]
    # matplotlib colors are sRGB; USD/RTX expects linear colors. Without this the
    # colors look washed out (too pale / whitish) in Isaac Sim.
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c.astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


def revolution_triangulate(p, area, a_floor, axis, k_edge=3.5):
    """Rebuild a surface of revolution (hub, shroud) from its points alone.
    The points are unrolled into a flat chart (meridional arc length m, circumferential
    length r*theta), triangulated there with Delaunay, and long triangles that bridge
    real holes / sector edges are dropped. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import Delaunay

    ai = {"x": 0, "y": 1, "z": 2}[axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    ax = p[:, ai].astype(np.float64)
    r = np.hypot(p[:, p1], p[:, p2]).astype(np.float64)
    th = np.arctan2(p[:, p2], p[:, p1])
    th = np.angle(np.exp(1j * (th - np.angle(np.mean(np.exp(1j * th))))))

    axn = (ax - ax.min()) / max(float(np.ptp(ax)), 1e-12)
    rn = (r - r.min()) / max(float(np.ptp(r)), 1e-12)
    c = np.corrcoef(ax, r)[0, 1] if np.ptp(ax) > 1e-12 and np.ptp(r) > 1e-12 else 1.0
    t = (axn if c >= 0 else -axn) + rn          # strictly increasing along the meridional curve
    edges = np.unique(np.quantile(t, np.linspace(0, 1, 401)))
    nb = len(edges) - 1
    ib = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nb - 1)
    cnt = np.maximum(np.bincount(ib, minlength=nb), 1)
    tb, axb, rb = (np.bincount(ib, weights=w, minlength=nb) / cnt for w in (t, ax, r))
    m = np.interp(t, tb, np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(axb), np.diff(rb)))]))
    tri = Delaunay(np.c_[m, r * th]).simplices

    q = p.astype(np.float64)
    e = np.maximum.reduce([np.linalg.norm(q[tri[:, i]] - q[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tri[:, i]] for i in range(3)]), a_floor))
    tri = tri[e < k_edge * local]
    if not len(tri):
        return None
    # consistent winding in the chart (counter-clockwise), so normals are consistent
    c = np.c_[m, r * th]
    d1, d2 = c[tri[:, 1]] - c[tri[:, 0]], c[tri[:, 2]] - c[tri[:, 0]]
    flip = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri.astype(np.int32)


def knn_triangulate(P, h, K=14, r_fac=2.4, gap_deg=100.0, cos_min=0.5, chunk=250_000):
    """Triangulate a thin sheet (blade) from points alone, with no chart needed.
    Each point looks at its nearest neighbours that lie in its own tangent plane,
    sorts them by angle and forms a fan of triangles. A triangle is kept only if at
    least two of its three vertices proposed it, which removes most false links.
    P: (N,3) points, h: (N,) local spacing. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import cKDTree

    P = np.asarray(P, dtype=np.float64)
    N = len(P)
    if N < 10 or N > 2_000_000:
        return None
    K = min(K, N - 1)
    dist, nb = cKDTree(P).query(P, k=K + 1, workers=-1)
    dist, nb = dist[:, 1:], nb[:, 1:]
    lim = r_fac * h
    gap = np.radians(gap_deg)
    cand = []
    # normals (PCA of near neighbours), done in chunks to bound memory
    nrm = np.empty((N, 3))
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        Q = P[nb[sl]] - P[sl, None, :]
        w = (dist[sl] < lim[sl, None]).astype(np.float64)
        C = np.einsum("nk,nki,nkj->nij", w, Q, Q) + 1e-18 * np.eye(3)
        nrm[sl] = np.linalg.eigh(C)[1][:, :, 0]
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        ids = np.arange(sl.start, sl.stop)
        n, nbs = nrm[sl], nb[sl]
        Q = P[nbs] - P[sl, None, :]
        ok = ((dist[sl] < lim[sl, None])
              & (np.abs(np.einsum("ni,nki->nk", n, nrm[nbs])) > cos_min)
              & (np.abs(np.einsum("ni,nki->nk", n, Q)) < 0.45 * dist[sl]))
        a0 = np.where(np.abs(n[:, 0]) < 0.9, 1.0, 0.0)
        ref = np.stack([a0, 1.0 - a0, np.zeros_like(a0)], axis=1)
        e1 = np.cross(n, ref)
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-18)
        e2 = np.cross(n, e1)
        ang = np.arctan2(np.einsum("ni,nki->nk", e2, Q), np.einsum("ni,nki->nk", e1, Q))
        ang[~ok] = np.inf
        order = np.argsort(ang, axis=1)
        ang = np.take_along_axis(ang, order, axis=1)
        nbs = np.take_along_axis(nbs, order, axis=1)
        okc = np.isfinite(ang)
        for k in range(K - 1):               # consecutive neighbours -> triangle fan
            m = okc[:, k] & okc[:, k + 1] & ((ang[:, k + 1] - ang[:, k]) < gap)
            if m.any():
                cand.append(np.stack([ids[m], nbs[m, k], nbs[m, k + 1]], axis=1))
        cnt = okc.sum(axis=1)                # closing triangle of the fan
        rows = np.flatnonzero(cnt >= 3)
        if len(rows):
            last = cnt[rows] - 1
            wrap = ang[rows, 0] + 2 * np.pi - ang[rows, last]
            m = wrap < gap
            r_ = rows[m]
            if len(r_):
                cand.append(np.stack([ids[r_], nbs[r_, last[m]], nbs[r_, 0]], axis=1))
    if not cand:
        return None
    t = np.sort(np.concatenate(cand), axis=1).astype(np.int64)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])
    t = t[ok]
    key = (t[:, 0] * N + t[:, 1]) * N + t[:, 2]
    uniq, counts = np.unique(key, return_counts=True)
    uniq = uniq[counts >= 2]
    if not len(uniq):
        return None
    tri = np.stack([uniq // (N * N), (uniq // N) % N, uniq % N], axis=1)
    e = np.maximum.reduce([np.linalg.norm(P[tri[:, i]] - P[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    tri = tri[e < 2.0 * lim[tri[:, 0]]]
    return tri.astype(np.int32) if len(tri) else None


def alpha_surface(p, area, a_floor, k_edge=3.0):
    """Surface of a thin solid (blade) from points: 3D Delaunay, keep the tetrahedra whose edges
    are short compared with the LOCAL point spacing (a local 'alpha shape'), then keep the faces
    that belong to exactly one kept tetrahedron = the outer skin. Returns triangles or None."""
    from scipy.spatial import Delaunay

    q = p.astype(np.float64)
    tet = Delaunay(q).simplices
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    e = np.maximum.reduce([np.linalg.norm(q[tet[:, a]] - q[tet[:, b]], axis=1) for a, b in pairs])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tet[:, i]] for i in range(4)]), a_floor))
    tet = tet[e < k_edge * local]
    if len(tet) == 0:
        return None
    f = np.concatenate([tet[:, [0, 1, 2]], tet[:, [0, 1, 3]], tet[:, [0, 2, 3]], tet[:, [1, 2, 3]]])
    f.sort(axis=1)
    n = len(p)
    key = (f[:, 0].astype(np.int64) * n + f[:, 1]) * n + f[:, 2]
    _, first, cnt = np.unique(key, return_index=True, return_counts=True)
    tri = f[first[cnt == 1]]
    return tri.astype(np.int32) if len(tri) else None


def faces_from_edges(edges, mask):
    """The real CFD surface mesh from the grid edges: keep the edges whose two ends are both
    on this surface, then every closed loop of 3 edges is a triangle and every closed loop
    of 4 edges is a quad (split into 2 triangles). Returns (surface point ids, triangles)."""
    e = np.asarray(edges)
    keep = mask[e[:, 0]] & mask[e[:, 1]]
    full = np.flatnonzero(mask)
    loc = np.full(len(mask), -1, dtype=np.int64)
    loc[full] = np.arange(len(full))
    e = np.sort(loc[e[keep]], axis=1)
    e = e[e[:, 0] != e[:, 1]]
    n = len(full)
    key = np.unique(e[:, 0] * n + e[:, 1])
    a, b = key // n, key % n
    if not len(a):
        return full, None
    tri3 = edges_to_triangles(np.c_[a, b], n).astype(np.int64)
    # neighbour lists
    src = np.concatenate([a, b]); dst = np.concatenate([b, a])
    o = np.argsort(src, kind="stable"); src, dst = src[o], dst[o]
    start = np.searchsorted(src, np.arange(n + 1)); deg = np.diff(start)
    D = int(deg.max())
    nbr = np.full((n, D), -1, dtype=np.int64)
    col = np.arange(len(src)) - start[src]
    nbr[src, col] = dst
    # every node m with two neighbours x<y is a path x-m-y; two different middles for the
    # same (x,y) that are not themselves adjacent close a 4-loop x-m1-y-m2
    xs, ys, ms = [], [], []
    for i in range(D):
        for j in range(i + 1, D):
            ok = (nbr[:, i] >= 0) & (nbr[:, j] >= 0)
            x, y = np.minimum(nbr[ok, i], nbr[ok, j]), np.maximum(nbr[ok, i], nbr[ok, j])
            xs.append(x); ys.append(y); ms.append(np.flatnonzero(ok))
    x, y, m = np.concatenate(xs), np.concatenate(ys), np.concatenate(ms)
    pk = x * n + y
    adj = np.isin(pk, key)                      # x,y adjacent -> that's a triangle, not a quad diagonal
    x, y, m, pk = x[~adj], y[~adj], m[~adj], pk[~adj]
    o = np.lexsort((m, pk)); x, y, m, pk = x[o], y[o], m[o], pk[o]
    same = pk[1:] == pk[:-1]
    i = np.flatnonzero(same)
    q = np.c_[x[i], m[i], y[i], m[i + 1]]
    if len(q):
        qs = np.sort(q, axis=1)
        _, u = np.unique(qs[:, 0] * n ** 3 + qs[:, 1] * n ** 2 + qs[:, 2] * n + qs[:, 3], return_index=True)
        q = q[u]
        tri4 = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    else:
        tri4 = np.zeros((0, 3), dtype=np.int64)
    tri = np.concatenate([tri3, tri4])
    return full, (tri.astype(np.int32) if len(tri) else None)


def local_spacing(P, k=6):
    """Typical distance to the nearest neighbours of every point (used when there is no 'area')."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, dtype=np.float64)
    d, _ = cKDTree(P).query(P, k=min(k + 1, len(P)), workers=-1)
    return np.median(d[:, 1:], axis=1)


def ordered_grid_triangulate(P, area, max_lag=60000, k=12):
    """CFD surface grids (TRAF is a structured solver) are often written row by row.
    If so, point i's neighbours are i+-1 and i+-L (L = row length), and the quads
    (i, i+1, i+L+1, i+L) ARE the original surface mesh. Detects L from the data,
    keeps only quads whose sides and area match the local cell size. None if the
    file order is not a grid."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    N = len(P)
    if N < 200:
        return None
    sub = np.random.default_rng(1).choice(N, size=min(N, 200_000), replace=False)
    _, nb = cKDTree(P).query(P[sub], k=min(k + 1, N), workers=-1)
    dl = np.abs(nb[:, 1:] - sub[:, None])
    frac1 = float(np.mean((dl == 1).any(axis=1)))
    if frac1 < 0.6:
        return None
    dl = dl.ravel()
    dl = dl[(dl > 1) & (dl <= max_lag)]
    if not len(dl):
        return None
    cnt = np.bincount(dl)
    lags = [int(L) for L in np.argsort(cnt)[::-1][:12] if L >= 3 and cnt[L] > 0.02 * len(sub)]  # most frequent first
    if not lags:
        return None
    h = np.sqrt(np.maximum(area, 1e-30))
    nrm = lambda x, y: np.linalg.norm(P[x] - P[y], axis=1)
    taken = np.zeros(N, dtype=bool)
    out, ratio_ref = [], None
    for L in lags:
        a = np.flatnonzero(~taken[: max(N - L - 1, 0)])
        if not len(a):
            continue
        b, c, d = a + 1, a + L + 1, a + L
        lim = 5.0 * h[a]
        ok = (nrm(a, b) < lim) & (nrm(b, c) < lim) & (nrm(c, d) < lim) & (nrm(d, a) < lim)
        qa = 0.5 * np.linalg.norm(np.cross(P[c] - P[a], P[d] - P[b]), axis=1)
        ok &= qa > 0.2 * nrm(a, b) * nrm(a, d)          # not flat (rejects lags along a row)
        ratio = qa / np.maximum(area[a], 1e-30)
        if ratio_ref is None and ok.sum() > 100:
            ratio_ref = float(np.median(ratio[ok]))     # calibrates whatever 'area' means
        if ratio_ref is None:
            continue
        ok &= (ratio > 0.35 * ratio_ref) & (ratio < 1.7 * ratio_ref)
        a, b, c, d = a[ok], b[ok], c[ok], d[ok]
        if not len(a):
            continue
        taken[a] = True
        out += [np.c_[a, b, c], np.c_[a, c, d]]
    if not out:
        return None
    return np.concatenate(out).astype(np.int32)


def shrinkwrap(P, h, budget=40e6):
    """Guaranteed solid surface from points: fill sparse spots with small tangent patches,
    compute the distance to the points on a voxel grid and take the iso-surface just
    outside them (marching cubes). Every part comes out as a closed skin, slightly
    thickened (about one voxel). Returns (verts, tris) or None."""
    from scipy.spatial import cKDTree
    from scipy import ndimage

    P = np.asarray(P, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    ext = P.max(0) - P.min(0)
    vox = max(0.5 * float(np.median(h)), float(np.prod(np.maximum(ext, 1e-9)) / budget) ** (1 / 3))
    for _ in range(5):                                     # keep the grid inside the budget
        dims = np.ceil((ext + 8 * vox) / vox).astype(int) + 1
        if np.prod(dims.astype(float)) <= 1.5 * budget:
            break
        vox *= (np.prod(dims.astype(float)) / budget) ** (1 / 3)

    # 1) fill sparse places: points whose cell is bigger than ~1.2 voxels get a small patch
    tree = cKDTree(P)
    big = np.flatnonzero(h > 1.2 * vox)
    extra = []
    if len(big):
        _, nb = tree.query(P[big], k=min(10, len(P)), workers=-1)
        Q = P[nb] - P[big, None, :]
        C = np.einsum("nki,nkj->nij", Q, Q)
        ev = np.linalg.eigh(C)[1]
        t1, t2 = ev[:, :, 2], ev[:, :, 1]                  # tangent directions
        m = np.minimum(np.ceil(h[big] / vox).astype(int), 20)
        rng = np.random.default_rng(3)
        for mm in np.unique(m):
            sel = np.flatnonzero(m == mm)
            g = (np.arange(mm) + 0.5) / mm - 0.5
            gu, gv = [x.ravel() for x in np.meshgrid(g, g)]
            s = h[big[sel], None]
            jit = 0.15 / mm
            uu = (gu[None, :] + jit * rng.standard_normal((len(sel), len(gu)))) * s
            vv = (gv[None, :] + jit * rng.standard_normal((len(sel), len(gu)))) * s
            extra.append((P[big[sel], None, :] + uu[..., None] * t1[sel, None, :]
                          + vv[..., None] * t2[sel, None, :]).reshape(-1, 3))
    D = np.concatenate([P] + extra) if extra else P
    if len(D) > 25_000_000:
        return None

    # 2) distance field in a narrow band around the points
    lo = D.min(0) - 4 * vox
    dims = np.ceil((D.max(0) + 4 * vox - lo) / vox).astype(int) + 1
    occ = np.zeros(dims, dtype=bool)
    ijk = np.clip(np.round((D - lo) / vox).astype(int), 0, dims - 1)
    occ[tuple(ijk.T)] = True
    band = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3), bool), iterations=3)
    del occ
    idx = np.flatnonzero(band.ravel())
    del band
    dtree = cKDTree(D)
    F = np.full(int(np.prod(dims)), 4.0 * vox, dtype=np.float32)
    for i0 in range(0, len(idx), 2_000_000):
        ii = idx[i0:i0 + 2_000_000]
        cen = lo + np.stack(np.unravel_index(ii, dims), axis=1) * vox
        F[ii] = dtree.query(cen, k=1, workers=-1)[0]
    F = F.reshape(dims)
    level = 1.1 * vox

    # 3) iso-surface
    try:
        from skimage.measure import marching_cubes
        verts, tris, mc_n, _ = marching_cubes(F, level=level, spacing=(vox, vox, vox))
        verts = verts + lo
        tris = tris.astype(np.int32)
    except ImportError:
        import pyvista as pv
        g = pv.ImageData(dimensions=tuple(int(x) for x in dims), spacing=(vox, vox, vox), origin=tuple(lo))
        g.point_data["d"] = F.ravel(order="F")
        surf = g.contour([level], scalars="d").triangulate()
        if surf.n_points == 0:
            return None
        verts = np.asarray(surf.points, dtype=np.float64)
        tris = np.asarray(surf.faces).reshape(-1, 4)[:, 1:].astype(np.int32)
    if not len(tris):
        return None
    # winding so the normals point away from the points (outward), for correct lighting
    vn = vertex_normals(verts, tris)
    out_dir = verts - D[dtree.query(verts, k=1, workers=-1)[1]]
    if np.mean(np.einsum("ij,ij->i", vn, out_dir)) < 0:
        tris = tris[:, [0, 2, 1]]
    return verts.astype(np.float32), tris


def vertex_normals(P, tris):
    """Area-weighted smooth vertex normals."""
    p = np.asarray(P, dtype=np.float64)
    fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    nrm = np.zeros_like(p)
    for c in range(3):
        for k in range(3):
            nrm[:, c] += np.bincount(tris[:, k], weights=fn[:, c], minlength=len(p))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-18)
    return nrm.astype(np.float32)


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, " + (f"{len(tris):,} triangles" if tris is not None else "no triangles"))

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")
    points_mode = tris is None or args.mode == "points"
    if tris is None and args.mode == "mesh":
        raise ValueError(f"{path}: --mode mesh needs triangles, but the file has none")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    masks = {s: data[s] > 0.5 for s in surfaces}
    union = np.zeros(len(pts), dtype=bool)
    for m in masks.values():
        union |= m
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    parts = []
    if points_mode:
        rng = np.random.default_rng(0)
        n_sel = int(union.sum())
        keeps, widths = [], {}
        area, a_floor = None, 0.0
        akey = next((k for k in data if k.lower() == "area"), None) or \
            next((k for k in data if "area" in k.lower() and np.asarray(data[k]).ndim == 1), None)
        if akey is not None:
            if akey != "area":
                print(f"  using '{akey}' as the cell-area array")
            data["area"] = data[akey]
            # The mesh is very non-uniform (cell areas span ~5 orders of magnitude), so
            #  1) thin by AREA (uniform coverage, not uniform point count) and
            #  2) size every point from its own cell area, so there are no holes.
            area = data["area"].astype(np.float64)
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
            total_area = sum(tot.values())
            for sf in surfaces:
                idx_s = np.flatnonzero(masks[sf])
                n_s = len(idx_s)
                if args.target_points:
                    n_s = int(min(len(idx_s), max(1, round(args.target_points * tot[sf] / total_area))))
                if n_s >= len(idx_s):
                    idx = idx_s
                else:
                    cum = np.cumsum(area[idx_s])
                    pos = (np.arange(n_s) + rng.random()) * (cum[-1] / n_s)
                    j = np.unique(np.minimum(np.searchsorted(cum, pos), len(idx_s) - 1))
                    idx = idx_s[j]
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            a_floor = total_area / n_keep if n_keep < n_sel else 0.0
            for sf, idx in keeps:
                widths[sf] = (args.width_scale * np.sqrt(np.maximum(area[idx], a_floor))).astype(np.float32)
        else:
            frac = min(1.0, args.target_points / max(n_sel, 1)) if args.target_points else 1.0
            for sf in surfaces:
                idx = np.flatnonzero(masks[sf])
                if frac < 1.0:
                    idx = np.sort(rng.choice(idx, size=max(1, int(len(idx) * frac)), replace=False))
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            w0 = args.width_scale * np.sqrt(float(np.sum(np.ptp(pts[union], axis=0) ** 2)) / max(n_keep, 1))
            for sf, idx in keeps:
                widths[sf] = np.full(len(idx), w0, dtype=np.float32)
        mesh_set = {x.strip() for x in args.mesh_surfaces.split(",") if x.strip()}
        method = getattr(args, "surface_method", "auto")
        if area is None and mesh_set:
            print("  NOTE: no 'area' array in the file -> estimating point spacing from neighbours")
            area = np.zeros(len(pts))
            u_idx = np.flatnonzero(union)
            from scipy.spatial import cKDTree
            for sf_ in surfaces:                      # area per point = pi*d_k^2/k (2D density estimate)
                ii = np.flatnonzero(masks[sf_])
                dk = cKDTree(pts[ii]).query(pts[ii], k=min(9, len(ii)), workers=-1)[0][:, -1]
                area[ii] = np.pi * dk.astype(np.float64) ** 2 / 8.0
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
        for sf, idx in keeps:
            P_out, tri, fl = pts[idx], None, {k: a_[idx] for k, a_ in fields.items()}
            if sf in mesh_set:
                full = np.flatnonzero(masks[sf])
                cov = lambda P_, t_: 0.5 * np.linalg.norm(np.cross(
                    P_[t_[:, 1]].astype(np.float64) - P_[t_[:, 0]], P_[t_[:, 2]].astype(np.float64) - P_[t_[:, 0]]),
                    axis=1).sum() / max(tot[sf], 1e-30)
                try:
                    # 0) the real CFD surface cells, from the grid edges stored in the file
                    if "__edges__" in data and method in ("auto", "edges", "grid"):
                        full_e, t_ = faces_from_edges(data["__edges__"], masks[sf])
                        if t_ is not None:
                            used = np.unique(t_).size / max(len(full_e), 1)
                            c_ = cov(pts[full_e], t_)
                            print(f"  {sf}: CFD grid faces from the file's edges -> {len(t_):,} triangles, "
                                  f"uses {used:.0%} of the points, covers {c_:.2f}x")
                            if used > 0.7:
                                P_out, tri, fl = pts[full_e], t_, {k: a_[full_e] for k, a_ in fields.items()}
                        else:
                            print(f"  {sf}: CFD grid faces from the file's edges -> none found")
                    # 1) the CFD grid hidden in the point order
                    if tri is None and method in ("auto", "grid"):
                        try:
                            t_ = ordered_grid_triangulate(pts[full], area[full])
                        except ImportError:
                            raise
                        except Exception as e:
                            print(f"  {sf}: grid from point order -> error ({type(e).__name__})"); t_ = None
                        c_ = cov(pts[full], t_) if t_ is not None else 0.0
                        print(f"  {sf}: grid from point order -> "
                              + (f"{len(t_):,} triangles, covers {c_:.2f}x" if t_ is not None else "file order is not a grid"))
                        if t_ is not None and 0.75 < c_ < 1.3:
                            P_out, tri, fl = pts[full], t_, {k: a_[full] for k, a_ in fields.items()}
                    # 2) rebuild from the points
                    if tri is None and method in ("auto", "rebuild"):
                        q = pts[idx]
                        h_loc = np.sqrt(np.maximum(area[idx], a_floor))
                        if sf in ("hub", "shroud"):
                            tries = [("unrolled Delaunay", lambda: revolution_triangulate(q, area[idx], a_floor, args.axis))]
                        else:
                            tries = [("alpha shape", lambda: alpha_surface(q, area[idx], a_floor, k_edge=2.5)
                                      if len(idx) <= 600_000 else None),
                                     ("neighbour fans", lambda: knn_triangulate(q, h_loc))]
                        for name, fn in tries:
                            try:
                                t_ = fn()
                            except ImportError:
                                raise
                            except Exception as e:
                                print(f"  {sf}: {name} -> error ({type(e).__name__})"); t_ = None
                            if t_ is None:
                                print(f"  {sf}: {name} -> failed")
                                continue
                            c_ = cov(q, t_)
                            print(f"  {sf}: {name} -> {len(t_):,} triangles, covers {c_:.2f}x")
                            if 0.7 < c_ < 1.4:
                                tri = t_
                                break
                    # 3) shrink-wrap: always gives a solid skin
                    if tri is None and method in ("auto", "wrap"):
                        try:
                            r_ = shrinkwrap(pts[full], np.sqrt(np.maximum(area[full], 1e-30)))
                        except (ImportError, MemoryError):
                            raise
                        except Exception as e:
                            print(f"  {sf}: shrink-wrap -> error ({type(e).__name__}: {e})"); r_ = None
                        if r_ is not None:
                            from scipy.spatial import cKDTree
                            P_out, tri = r_
                            dd, nn = cKDTree(pts[full]).query(P_out, k=4, workers=-1)
                            wgt = 1.0 / np.maximum(dd, 1e-12)
                            wgt /= wgt.sum(1, keepdims=True)
                            fl = {k: (a_[full][nn] * wgt).sum(1).astype(np.float32) for k, a_ in fields.items()}
                            print(f"  {sf}: shrink-wrap -> {len(tri):,} triangles (closed skin)")
                        else:
                            print(f"  {sf}: shrink-wrap -> failed")
                except ImportError as e:
                    print(f"  missing package ({e}) -> keeping points. Fix: pip install scipy scikit-image")
                    mesh_set = set()
                print(f"  {sf}: ==> " + ("MESH" if tri is not None else "POINTS (no surface)"))
            normals = vertex_normals(P_out, tri) if tri is not None else None
            parts.append({"name": sf, "pts": P_out, "tris": tri, "normals": normals,
                          "width": widths[sf], "fields": fl})
        med = float(np.median(np.concatenate(list(widths.values()))))
        print(f"  point cloud, surfaces {surfaces}: {n_sel:,} -> {n_keep:,} points, median point size {med:.4g}")
    else:
        raw = [(s,) + surface_triangles(tris, masks[s]) for s in surfaces]
        n_tri = sum(len(t) for _, _, t in raw)
        h = None
        if args.target_tris and n_tri > args.target_tris:
            area = sum(surface_area(pts[u], t) for _, u, t in raw)
            h = float(np.sqrt(2.0 * area / args.target_tris))
        for s, used, t in raw:
            p = pts[used]
            v = {k: arr[used] for k, arr in fields.items()}
            if h is not None:
                p, t, v = cluster_decimate(p, t, v, h)
            parts.append({"name": s, "pts": p, "tris": t, "normals": vertex_normals(p, t), "fields": v})
        n_out = sum(len(p["tris"]) for p in parts)
        print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = make_material(stage, "/Wheel/Looks/FieldMat", flat=True) if args.flat else None
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]
    sc = float(args.scale)

    all_pts = []
    for i, info in enumerate(infos, 1):
        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        # Sector_00 holds the real geometry; the other sectors are instanced copies of it
        base = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_00")
        getattr(base, rot_op)().Set(0.0)
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(mat)
        for part in info["parts"]:
            p, t = part["pts"] * np.float32(sc), part["tris"]
            all_pts.append(p)
            path = f"/Wheel/Imp{i}/Sector_00/{part['name']}"
            if t is None:      # point cloud: dense, sized points that read as a surface
                m = UsdGeom.Points.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                wd = np.asarray(part["width"], dtype=np.float32) * np.float32(sc)
                if wd.ndim == 0:
                    wd = np.full(len(p), float(wd), dtype=np.float32)
                m.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(wd)))
            else:
                m = UsdGeom.Mesh.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
                m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
                if part.get("normals") is not None:
                    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(part["normals"])))
                    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        for k in range(1, args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(base.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    stage.GetRootLayer().Save()

    # self-check: reopen the file and report what is actually in it
    chk = Usd.Stage.Open(out)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(chk.GetDefaultPrim()).ComputeAlignedRange()
    n_inst = sum(1 for p in chk.Traverse() if p.IsInstance())
    print(f"Check: {n_inst} instanced sectors; world bounding box "
          f"{tuple(round(v, 2) for v in box.GetMin())} .. {tuple(round(v, 2) for v in box.GetMax())}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--mode", default="auto", choices=["auto", "mesh", "points"],
                    help="auto = mesh if the file has triangles/edges, else point cloud")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="mesh mode: approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--cmap", default=None,
                    help="matplotlib colormap, e.g. viridis (like the team plots), turbo, coolwarm")
    ap.add_argument("--surface-method", default="auto", choices=["auto", "edges", "grid", "rebuild", "wrap"],
                    help="how to turn points into a surface: auto tries edges -> grid -> rebuild -> wrap")
    ap.add_argument("--mesh-surfaces", default="hub,shroud,blade",
                    help="point-only files: surfaces rebuilt as real triangle surfaces (needs scipy); "
                         "others stay points. Use \"\" for none")
    ap.add_argument("--target-points", type=int, default=500_000,
                    help="point mode: points kept per impeller file; 0 = keep all")
    ap.add_argument("--width-scale", type=float, default=1.5,
                    help="point mode: point diameter vs. its cell size (bigger = more solid/blobby)")
    ap.add_argument("--flat", action="store_true",
                    help="unlit emissive material (flat colors like the figure); default: plain displayColor")
    ap.add_argument("--scale", type=float, default=20.0,
                    help="multiply all coordinates (default 20; the file's units are tiny for Omniverse)")
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite the output file if it exists (never do this while it is open in Isaac Sim)")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    if os.path.exists(out) and not args.overwrite:
        stem, ext = os.path.splitext(out)
        n = 2
        while os.path.exists(f"{stem}_{n}{ext}"):
            n += 1
        out = f"{stem}_{n}{ext}"
        print(f"{os.path.basename(args.out or out)} already exists (it may be open in Isaac Sim) -> writing {out}")
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = args.cmap or ("coolwarm" if symmetric else "turbo")
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print("\nSummary:")
    for i, info in enumerate(infos, 1):
        for part in info["parts"]:
            kind = f"MESH, {len(part['tris']):,} triangles" if part["tris"] is not None else "POINTS (no surface)"
            print(f"  impeller {i} {part['name']:>7}: {kind}")
    print(f"\n>>> OPEN THIS FILE IN ISAAC SIM (close older ones first): {os.path.abspath(out)}")


if __name__ == "__main__":
    sys.exit(main())






#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr
  * works from a surface mesh if the .vtp has one; if the file only holds points, it builds
    the wheel from dense sized points (--mode points) that read as a surface

What it writes
  /Wheel
    /Imp1/Sector_00/{blade,hub,shroud}    the real geometry of one passage (vertex colors)
    /Imp1/Sector_01 .. Sector_12          instanced copies, rotated about the axis
    /Imp2/...                             same for impeller 02
    /Looks/FieldMat                       only with --flat: unlit material showing the colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    if getattr(mesh, "n_strips", 0):
        t = np.asarray(mesh.triangulate().faces)
        if t.size:
            print(f"  the file stores triangle strips -> {t.size // 4:,} triangles")
            return t.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    edges = None
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        edges = lines.reshape(-1, 3)[:, 1:]
    elif lines.size:                                   # polylines: split into segments
        seg, i = [], 0
        while i < lines.size:
            n_ = int(lines[i]); ids = lines[i + 1:i + 1 + n_]
            seg.append(np.c_[ids[:-1], ids[1:]]); i += n_ + 1
        edges = np.concatenate(seg) if seg else None
    if edges is None:                                   # graph edges saved as a data array (MeshGraphNet)
        n = mesh.n_points
        for where in ("field_data", "cell_data"):
            store = getattr(mesh, where)
            for k in store.keys():
                a = np.asarray(store[k])
                if a.ndim == 2 and 2 in a.shape and np.issubdtype(a.dtype, np.number) and a.size > 2 * n:
                    a = a if a.shape[1] == 2 else a.T
                    if np.all(np.mod(a[:1000], 1) == 0) and a.min() >= 0 and a.max() < n:
                        print(f"  found graph edges in {where}['{k}'] ({len(a):,})")
                        edges = a.astype(np.int64)
                        break
            if edges is not None:
                break
    if edges is not None and len(edges):
        print(f"  no polygons: rebuilding triangles from {len(edges):,} edges ...")
        tris = edges_to_triangles(edges, mesh.n_points)
        if len(tris):
            print(f"  -> {len(tris):,} triangles recovered from the edges")
            return tris
    print(f"  no triangles or edges in {path}: cells={mesh.n_cells:,}, polygon-array={faces.size:,}, "
          f"line-array={lines.size:,}, vertex-array={np.asarray(mesh.verts).size:,}  -> treating as a point cloud")
    return None


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    tris = mesh_triangles(mesh, path)
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    return matplotlib.colormaps[cmap](t)[:, :3].astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


def revolution_triangulate(p, area, a_floor, axis, k_edge=3.5):
    """Rebuild a surface of revolution (hub, shroud) from its points alone.
    The points are unrolled into a flat chart (meridional arc length m, circumferential
    length r*theta), triangulated there with Delaunay, and long triangles that bridge
    real holes / sector edges are dropped. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import Delaunay

    ai = {"x": 0, "y": 1, "z": 2}[axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    ax = p[:, ai].astype(np.float64)
    r = np.hypot(p[:, p1], p[:, p2]).astype(np.float64)
    th = np.arctan2(p[:, p2], p[:, p1])
    th = np.angle(np.exp(1j * (th - np.angle(np.mean(np.exp(1j * th))))))

    axn = (ax - ax.min()) / max(float(np.ptp(ax)), 1e-12)
    rn = (r - r.min()) / max(float(np.ptp(r)), 1e-12)
    c = np.corrcoef(ax, r)[0, 1] if np.ptp(ax) > 1e-12 and np.ptp(r) > 1e-12 else 1.0
    t = (axn if c >= 0 else -axn) + rn          # strictly increasing along the meridional curve
    edges = np.unique(np.quantile(t, np.linspace(0, 1, 401)))
    nb = len(edges) - 1
    ib = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nb - 1)
    cnt = np.maximum(np.bincount(ib, minlength=nb), 1)
    tb, axb, rb = (np.bincount(ib, weights=w, minlength=nb) / cnt for w in (t, ax, r))
    m = np.interp(t, tb, np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(axb), np.diff(rb)))]))
    tri = Delaunay(np.c_[m, r * th]).simplices

    q = p.astype(np.float64)
    e = np.maximum.reduce([np.linalg.norm(q[tri[:, i]] - q[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tri[:, i]] for i in range(3)]), a_floor))
    tri = tri[e < k_edge * local]
    if not len(tri):
        return None
    # consistent winding in the chart (counter-clockwise), so normals are consistent
    c = np.c_[m, r * th]
    d1, d2 = c[tri[:, 1]] - c[tri[:, 0]], c[tri[:, 2]] - c[tri[:, 0]]
    flip = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri.astype(np.int32)


def knn_triangulate(P, h, K=14, r_fac=2.4, gap_deg=100.0, cos_min=0.5, chunk=250_000):
    """Triangulate a thin sheet (blade) from points alone, with no chart needed.
    Each point looks at its nearest neighbours that lie in its own tangent plane,
    sorts them by angle and forms a fan of triangles. A triangle is kept only if at
    least two of its three vertices proposed it, which removes most false links.
    P: (N,3) points, h: (N,) local spacing. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import cKDTree

    P = np.asarray(P, dtype=np.float64)
    N = len(P)
    if N < 10 or N > 2_000_000:
        return None
    K = min(K, N - 1)
    dist, nb = cKDTree(P).query(P, k=K + 1, workers=-1)
    dist, nb = dist[:, 1:], nb[:, 1:]
    lim = r_fac * h
    gap = np.radians(gap_deg)
    cand = []
    # normals (PCA of near neighbours), done in chunks to bound memory
    nrm = np.empty((N, 3))
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        Q = P[nb[sl]] - P[sl, None, :]
        w = (dist[sl] < lim[sl, None]).astype(np.float64)
        C = np.einsum("nk,nki,nkj->nij", w, Q, Q) + 1e-18 * np.eye(3)
        nrm[sl] = np.linalg.eigh(C)[1][:, :, 0]
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        ids = np.arange(sl.start, sl.stop)
        n, nbs = nrm[sl], nb[sl]
        Q = P[nbs] - P[sl, None, :]
        ok = ((dist[sl] < lim[sl, None])
              & (np.abs(np.einsum("ni,nki->nk", n, nrm[nbs])) > cos_min)
              & (np.abs(np.einsum("ni,nki->nk", n, Q)) < 0.45 * dist[sl]))
        a0 = np.where(np.abs(n[:, 0]) < 0.9, 1.0, 0.0)
        ref = np.stack([a0, 1.0 - a0, np.zeros_like(a0)], axis=1)
        e1 = np.cross(n, ref)
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-18)
        e2 = np.cross(n, e1)
        ang = np.arctan2(np.einsum("ni,nki->nk", e2, Q), np.einsum("ni,nki->nk", e1, Q))
        ang[~ok] = np.inf
        order = np.argsort(ang, axis=1)
        ang = np.take_along_axis(ang, order, axis=1)
        nbs = np.take_along_axis(nbs, order, axis=1)
        okc = np.isfinite(ang)
        for k in range(K - 1):               # consecutive neighbours -> triangle fan
            m = okc[:, k] & okc[:, k + 1] & ((ang[:, k + 1] - ang[:, k]) < gap)
            if m.any():
                cand.append(np.stack([ids[m], nbs[m, k], nbs[m, k + 1]], axis=1))
        cnt = okc.sum(axis=1)                # closing triangle of the fan
        rows = np.flatnonzero(cnt >= 3)
        if len(rows):
            last = cnt[rows] - 1
            wrap = ang[rows, 0] + 2 * np.pi - ang[rows, last]
            m = wrap < gap
            r_ = rows[m]
            if len(r_):
                cand.append(np.stack([ids[r_], nbs[r_, last[m]], nbs[r_, 0]], axis=1))
    if not cand:
        return None
    t = np.sort(np.concatenate(cand), axis=1).astype(np.int64)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])
    t = t[ok]
    key = (t[:, 0] * N + t[:, 1]) * N + t[:, 2]
    uniq, counts = np.unique(key, return_counts=True)
    uniq = uniq[counts >= 2]
    if not len(uniq):
        return None
    tri = np.stack([uniq // (N * N), (uniq // N) % N, uniq % N], axis=1)
    e = np.maximum.reduce([np.linalg.norm(P[tri[:, i]] - P[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    tri = tri[e < 2.0 * lim[tri[:, 0]]]
    return tri.astype(np.int32) if len(tri) else None


def alpha_surface(p, area, a_floor, k_edge=3.0):
    """Surface of a thin solid (blade) from points: 3D Delaunay, keep the tetrahedra whose edges
    are short compared with the LOCAL point spacing (a local 'alpha shape'), then keep the faces
    that belong to exactly one kept tetrahedron = the outer skin. Returns triangles or None."""
    from scipy.spatial import Delaunay

    q = p.astype(np.float64)
    tet = Delaunay(q).simplices
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    e = np.maximum.reduce([np.linalg.norm(q[tet[:, a]] - q[tet[:, b]], axis=1) for a, b in pairs])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tet[:, i]] for i in range(4)]), a_floor))
    tet = tet[e < k_edge * local]
    if len(tet) == 0:
        return None
    f = np.concatenate([tet[:, [0, 1, 2]], tet[:, [0, 1, 3]], tet[:, [0, 2, 3]], tet[:, [1, 2, 3]]])
    f.sort(axis=1)
    n = len(p)
    key = (f[:, 0].astype(np.int64) * n + f[:, 1]) * n + f[:, 2]
    _, first, cnt = np.unique(key, return_index=True, return_counts=True)
    tri = f[first[cnt == 1]]
    return tri.astype(np.int32) if len(tri) else None


def local_spacing(P, k=6):
    """Typical distance to the nearest neighbours of every point (used when there is no 'area')."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, dtype=np.float64)
    d, _ = cKDTree(P).query(P, k=min(k + 1, len(P)), workers=-1)
    return np.median(d[:, 1:], axis=1)


def ordered_grid_triangulate(P, area, max_lag=60000, k=12):
    """CFD surface grids (TRAF is a structured solver) are often written row by row.
    If so, point i's neighbours are i+-1 and i+-L (L = row length), and the quads
    (i, i+1, i+L+1, i+L) ARE the original surface mesh. Detects L from the data,
    keeps only quads whose sides and area match the local cell size. None if the
    file order is not a grid."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    N = len(P)
    if N < 200:
        return None
    sub = np.random.default_rng(1).choice(N, size=min(N, 200_000), replace=False)
    _, nb = cKDTree(P).query(P[sub], k=min(k + 1, N), workers=-1)
    dl = np.abs(nb[:, 1:] - sub[:, None])
    frac1 = float(np.mean((dl == 1).any(axis=1)))
    if frac1 < 0.6:
        return None
    dl = dl.ravel()
    dl = dl[(dl > 1) & (dl <= max_lag)]
    if not len(dl):
        return None
    cnt = np.bincount(dl)
    lags = [int(L) for L in np.argsort(cnt)[::-1][:12] if L >= 3 and cnt[L] > 0.02 * len(sub)]  # most frequent first
    if not lags:
        return None
    h = np.sqrt(np.maximum(area, 1e-30))
    nrm = lambda x, y: np.linalg.norm(P[x] - P[y], axis=1)
    taken = np.zeros(N, dtype=bool)
    out, ratio_ref = [], None
    for L in lags:
        a = np.flatnonzero(~taken[: max(N - L - 1, 0)])
        if not len(a):
            continue
        b, c, d = a + 1, a + L + 1, a + L
        lim = 5.0 * h[a]
        ok = (nrm(a, b) < lim) & (nrm(b, c) < lim) & (nrm(c, d) < lim) & (nrm(d, a) < lim)
        qa = 0.5 * np.linalg.norm(np.cross(P[c] - P[a], P[d] - P[b]), axis=1)
        ok &= qa > 0.2 * nrm(a, b) * nrm(a, d)          # not flat (rejects lags along a row)
        ratio = qa / np.maximum(area[a], 1e-30)
        if ratio_ref is None and ok.sum() > 100:
            ratio_ref = float(np.median(ratio[ok]))     # calibrates whatever 'area' means
        if ratio_ref is None:
            continue
        ok &= (ratio > 0.35 * ratio_ref) & (ratio < 1.7 * ratio_ref)
        a, b, c, d = a[ok], b[ok], c[ok], d[ok]
        if not len(a):
            continue
        taken[a] = True
        out += [np.c_[a, b, c], np.c_[a, c, d]]
    if not out:
        return None
    return np.concatenate(out).astype(np.int32)


def shrinkwrap(P, h, budget=40e6):
    """Guaranteed solid surface from points: fill sparse spots with small tangent patches,
    compute the distance to the points on a voxel grid and take the iso-surface just
    outside them (marching cubes). Every part comes out as a closed skin, slightly
    thickened (about one voxel). Returns (verts, tris) or None."""
    from scipy.spatial import cKDTree
    from scipy import ndimage

    P = np.asarray(P, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    ext = P.max(0) - P.min(0)
    vox = max(0.5 * float(np.median(h)), float(np.prod(np.maximum(ext, 1e-9)) / budget) ** (1 / 3))
    for _ in range(5):                                     # keep the grid inside the budget
        dims = np.ceil((ext + 8 * vox) / vox).astype(int) + 1
        if np.prod(dims.astype(float)) <= 1.5 * budget:
            break
        vox *= (np.prod(dims.astype(float)) / budget) ** (1 / 3)

    # 1) fill sparse places: points whose cell is bigger than ~1.2 voxels get a small patch
    tree = cKDTree(P)
    big = np.flatnonzero(h > 1.2 * vox)
    extra = []
    if len(big):
        _, nb = tree.query(P[big], k=min(10, len(P)), workers=-1)
        Q = P[nb] - P[big, None, :]
        C = np.einsum("nki,nkj->nij", Q, Q)
        ev = np.linalg.eigh(C)[1]
        t1, t2 = ev[:, :, 2], ev[:, :, 1]                  # tangent directions
        m = np.minimum(np.ceil(h[big] / vox).astype(int), 20)
        rng = np.random.default_rng(3)
        for mm in np.unique(m):
            sel = np.flatnonzero(m == mm)
            g = (np.arange(mm) + 0.5) / mm - 0.5
            gu, gv = [x.ravel() for x in np.meshgrid(g, g)]
            s = h[big[sel], None]
            jit = 0.15 / mm
            uu = (gu[None, :] + jit * rng.standard_normal((len(sel), len(gu)))) * s
            vv = (gv[None, :] + jit * rng.standard_normal((len(sel), len(gu)))) * s
            extra.append((P[big[sel], None, :] + uu[..., None] * t1[sel, None, :]
                          + vv[..., None] * t2[sel, None, :]).reshape(-1, 3))
    D = np.concatenate([P] + extra) if extra else P
    if len(D) > 25_000_000:
        return None

    # 2) distance field in a narrow band around the points
    lo = D.min(0) - 4 * vox
    dims = np.ceil((D.max(0) + 4 * vox - lo) / vox).astype(int) + 1
    occ = np.zeros(dims, dtype=bool)
    ijk = np.clip(np.round((D - lo) / vox).astype(int), 0, dims - 1)
    occ[tuple(ijk.T)] = True
    band = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3), bool), iterations=3)
    del occ
    idx = np.flatnonzero(band.ravel())
    del band
    dtree = cKDTree(D)
    F = np.full(int(np.prod(dims)), 4.0 * vox, dtype=np.float32)
    for i0 in range(0, len(idx), 2_000_000):
        ii = idx[i0:i0 + 2_000_000]
        cen = lo + np.stack(np.unravel_index(ii, dims), axis=1) * vox
        F[ii] = dtree.query(cen, k=1, workers=-1)[0]
    F = F.reshape(dims)
    level = 1.1 * vox

    # 3) iso-surface
    try:
        from skimage.measure import marching_cubes
        verts, tris, mc_n, _ = marching_cubes(F, level=level, spacing=(vox, vox, vox))
        verts = verts + lo
        tris = tris.astype(np.int32)
    except ImportError:
        import pyvista as pv
        g = pv.ImageData(dimensions=tuple(int(x) for x in dims), spacing=(vox, vox, vox), origin=tuple(lo))
        g.point_data["d"] = F.ravel(order="F")
        surf = g.contour([level], scalars="d").triangulate()
        if surf.n_points == 0:
            return None
        verts = np.asarray(surf.points, dtype=np.float64)
        tris = np.asarray(surf.faces).reshape(-1, 4)[:, 1:].astype(np.int32)
    if not len(tris):
        return None
    # winding so the normals point away from the points (outward), for correct lighting
    vn = vertex_normals(verts, tris)
    out_dir = verts - D[dtree.query(verts, k=1, workers=-1)[1]]
    if np.mean(np.einsum("ij,ij->i", vn, out_dir)) < 0:
        tris = tris[:, [0, 2, 1]]
    return verts.astype(np.float32), tris


def vertex_normals(P, tris):
    """Area-weighted smooth vertex normals."""
    p = np.asarray(P, dtype=np.float64)
    fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    nrm = np.zeros_like(p)
    for c in range(3):
        for k in range(3):
            nrm[:, c] += np.bincount(tris[:, k], weights=fn[:, c], minlength=len(p))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-18)
    return nrm.astype(np.float32)


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, " + (f"{len(tris):,} triangles" if tris is not None else "no triangles"))

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")
    points_mode = tris is None or args.mode == "points"
    if tris is None and args.mode == "mesh":
        raise ValueError(f"{path}: --mode mesh needs triangles, but the file has none")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    masks = {s: data[s] > 0.5 for s in surfaces}
    union = np.zeros(len(pts), dtype=bool)
    for m in masks.values():
        union |= m
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    parts = []
    if points_mode:
        rng = np.random.default_rng(0)
        n_sel = int(union.sum())
        keeps, widths = [], {}
        area, a_floor = None, 0.0
        akey = next((k for k in data if k.lower() == "area"), None) or \
            next((k for k in data if "area" in k.lower() and np.asarray(data[k]).ndim == 1), None)
        if akey is not None:
            if akey != "area":
                print(f"  using '{akey}' as the cell-area array")
            data["area"] = data[akey]
            # The mesh is very non-uniform (cell areas span ~5 orders of magnitude), so
            #  1) thin by AREA (uniform coverage, not uniform point count) and
            #  2) size every point from its own cell area, so there are no holes.
            area = data["area"].astype(np.float64)
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
            total_area = sum(tot.values())
            for sf in surfaces:
                idx_s = np.flatnonzero(masks[sf])
                n_s = len(idx_s)
                if args.target_points:
                    n_s = int(min(len(idx_s), max(1, round(args.target_points * tot[sf] / total_area))))
                if n_s >= len(idx_s):
                    idx = idx_s
                else:
                    cum = np.cumsum(area[idx_s])
                    pos = (np.arange(n_s) + rng.random()) * (cum[-1] / n_s)
                    j = np.unique(np.minimum(np.searchsorted(cum, pos), len(idx_s) - 1))
                    idx = idx_s[j]
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            a_floor = total_area / n_keep if n_keep < n_sel else 0.0
            for sf, idx in keeps:
                widths[sf] = (args.width_scale * np.sqrt(np.maximum(area[idx], a_floor))).astype(np.float32)
        else:
            frac = min(1.0, args.target_points / max(n_sel, 1)) if args.target_points else 1.0
            for sf in surfaces:
                idx = np.flatnonzero(masks[sf])
                if frac < 1.0:
                    idx = np.sort(rng.choice(idx, size=max(1, int(len(idx) * frac)), replace=False))
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            w0 = args.width_scale * np.sqrt(float(np.sum(np.ptp(pts[union], axis=0) ** 2)) / max(n_keep, 1))
            for sf, idx in keeps:
                widths[sf] = np.full(len(idx), w0, dtype=np.float32)
        mesh_set = {x.strip() for x in args.mesh_surfaces.split(",") if x.strip()}
        method = getattr(args, "surface_method", "auto")
        if area is None and mesh_set:
            print("  NOTE: no 'area' array in the file -> estimating point spacing from neighbours")
            area = np.zeros(len(pts))
            u_idx = np.flatnonzero(union)
            from scipy.spatial import cKDTree
            for sf_ in surfaces:                      # area per point = pi*d_k^2/k (2D density estimate)
                ii = np.flatnonzero(masks[sf_])
                dk = cKDTree(pts[ii]).query(pts[ii], k=min(9, len(ii)), workers=-1)[0][:, -1]
                area[ii] = np.pi * dk.astype(np.float64) ** 2 / 8.0
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
        for sf, idx in keeps:
            P_out, tri, fl = pts[idx], None, {k: a_[idx] for k, a_ in fields.items()}
            if sf in mesh_set:
                full = np.flatnonzero(masks[sf])
                cov = lambda P_, t_: 0.5 * np.linalg.norm(np.cross(
                    P_[t_[:, 1]].astype(np.float64) - P_[t_[:, 0]], P_[t_[:, 2]].astype(np.float64) - P_[t_[:, 0]]),
                    axis=1).sum() / max(tot[sf], 1e-30)
                try:
                    # 1) the CFD grid hidden in the point order
                    if method in ("auto", "grid"):
                        try:
                            t_ = ordered_grid_triangulate(pts[full], area[full])
                        except ImportError:
                            raise
                        except Exception as e:
                            print(f"  {sf}: grid from point order -> error ({type(e).__name__})"); t_ = None
                        c_ = cov(pts[full], t_) if t_ is not None else 0.0
                        print(f"  {sf}: grid from point order -> "
                              + (f"{len(t_):,} triangles, covers {c_:.2f}x" if t_ is not None else "file order is not a grid"))
                        if t_ is not None and 0.75 < c_ < 1.3:
                            P_out, tri, fl = pts[full], t_, {k: a_[full] for k, a_ in fields.items()}
                    # 2) rebuild from the points
                    if tri is None and method in ("auto", "rebuild"):
                        q = pts[idx]
                        h_loc = np.sqrt(np.maximum(area[idx], a_floor))
                        if sf in ("hub", "shroud"):
                            tries = [("unrolled Delaunay", lambda: revolution_triangulate(q, area[idx], a_floor, args.axis))]
                        else:
                            tries = [("alpha shape", lambda: alpha_surface(q, area[idx], a_floor, k_edge=2.5)
                                      if len(idx) <= 600_000 else None),
                                     ("neighbour fans", lambda: knn_triangulate(q, h_loc))]
                        for name, fn in tries:
                            try:
                                t_ = fn()
                            except ImportError:
                                raise
                            except Exception as e:
                                print(f"  {sf}: {name} -> error ({type(e).__name__})"); t_ = None
                            if t_ is None:
                                print(f"  {sf}: {name} -> failed")
                                continue
                            c_ = cov(q, t_)
                            print(f"  {sf}: {name} -> {len(t_):,} triangles, covers {c_:.2f}x")
                            if 0.7 < c_ < 1.4:
                                tri = t_
                                break
                    # 3) shrink-wrap: always gives a solid skin
                    if tri is None and method in ("auto", "wrap"):
                        try:
                            r_ = shrinkwrap(pts[full], np.sqrt(np.maximum(area[full], 1e-30)))
                        except (ImportError, MemoryError):
                            raise
                        except Exception as e:
                            print(f"  {sf}: shrink-wrap -> error ({type(e).__name__}: {e})"); r_ = None
                        if r_ is not None:
                            from scipy.spatial import cKDTree
                            P_out, tri = r_
                            dd, nn = cKDTree(pts[full]).query(P_out, k=4, workers=-1)
                            wgt = 1.0 / np.maximum(dd, 1e-12)
                            wgt /= wgt.sum(1, keepdims=True)
                            fl = {k: (a_[full][nn] * wgt).sum(1).astype(np.float32) for k, a_ in fields.items()}
                            print(f"  {sf}: shrink-wrap -> {len(tri):,} triangles (closed skin)")
                        else:
                            print(f"  {sf}: shrink-wrap -> failed")
                except ImportError as e:
                    print(f"  missing package ({e}) -> keeping points. Fix: pip install scipy scikit-image")
                    mesh_set = set()
                print(f"  {sf}: ==> " + ("MESH" if tri is not None else "POINTS (no surface)"))
            normals = vertex_normals(P_out, tri) if tri is not None else None
            parts.append({"name": sf, "pts": P_out, "tris": tri, "normals": normals,
                          "width": widths[sf], "fields": fl})
        med = float(np.median(np.concatenate(list(widths.values()))))
        print(f"  point cloud, surfaces {surfaces}: {n_sel:,} -> {n_keep:,} points, median point size {med:.4g}")
    else:
        raw = [(s,) + surface_triangles(tris, masks[s]) for s in surfaces]
        n_tri = sum(len(t) for _, _, t in raw)
        h = None
        if args.target_tris and n_tri > args.target_tris:
            area = sum(surface_area(pts[u], t) for _, u, t in raw)
            h = float(np.sqrt(2.0 * area / args.target_tris))
        for s, used, t in raw:
            p = pts[used]
            v = {k: arr[used] for k, arr in fields.items()}
            if h is not None:
                p, t, v = cluster_decimate(p, t, v, h)
            parts.append({"name": s, "pts": p, "tris": t, "normals": vertex_normals(p, t), "fields": v})
        n_out = sum(len(p["tris"]) for p in parts)
        print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = make_material(stage, "/Wheel/Looks/FieldMat", flat=True) if args.flat else None
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]
    sc = float(args.scale)

    all_pts = []
    for i, info in enumerate(infos, 1):
        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        # Sector_00 holds the real geometry; the other sectors are instanced copies of it
        base = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_00")
        getattr(base, rot_op)().Set(0.0)
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(mat)
        for part in info["parts"]:
            p, t = part["pts"] * np.float32(sc), part["tris"]
            all_pts.append(p)
            path = f"/Wheel/Imp{i}/Sector_00/{part['name']}"
            if t is None:      # point cloud: dense, sized points that read as a surface
                m = UsdGeom.Points.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                wd = np.asarray(part["width"], dtype=np.float32) * np.float32(sc)
                if wd.ndim == 0:
                    wd = np.full(len(p), float(wd), dtype=np.float32)
                m.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(wd)))
            else:
                m = UsdGeom.Mesh.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
                m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
                if part.get("normals") is not None:
                    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(part["normals"])))
                    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        for k in range(1, args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(base.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    stage.GetRootLayer().Save()

    # self-check: reopen the file and report what is actually in it
    chk = Usd.Stage.Open(out)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(chk.GetDefaultPrim()).ComputeAlignedRange()
    n_inst = sum(1 for p in chk.Traverse() if p.IsInstance())
    print(f"Check: {n_inst} instanced sectors; world bounding box "
          f"{tuple(round(v, 2) for v in box.GetMin())} .. {tuple(round(v, 2) for v in box.GetMax())}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--mode", default="auto", choices=["auto", "mesh", "points"],
                    help="auto = mesh if the file has triangles/edges, else point cloud")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="mesh mode: approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--surface-method", default="auto", choices=["auto", "grid", "rebuild", "wrap"],
                    help="how to turn points into a surface: auto tries grid -> rebuild -> wrap")
    ap.add_argument("--mesh-surfaces", default="hub,shroud,blade",
                    help="point-only files: surfaces rebuilt as real triangle surfaces (needs scipy); "
                         "others stay points. Use \"\" for none")
    ap.add_argument("--target-points", type=int, default=500_000,
                    help="point mode: points kept per impeller file; 0 = keep all")
    ap.add_argument("--width-scale", type=float, default=1.5,
                    help="point mode: point diameter vs. its cell size (bigger = more solid/blobby)")
    ap.add_argument("--flat", action="store_true",
                    help="unlit emissive material (flat colors like the figure); default: plain displayColor")
    ap.add_argument("--scale", type=float, default=20.0,
                    help="multiply all coordinates (default 20; the file's units are tiny for Omniverse)")
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite the output file if it exists (never do this while it is open in Isaac Sim)")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    if os.path.exists(out) and not args.overwrite:
        stem, ext = os.path.splitext(out)
        n = 2
        while os.path.exists(f"{stem}_{n}{ext}"):
            n += 1
        out = f"{stem}_{n}{ext}"
        print(f"{os.path.basename(args.out or out)} already exists (it may be open in Isaac Sim) -> writing {out}")
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = "coolwarm" if symmetric else "turbo"
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print("\nSummary:")
    for i, info in enumerate(infos, 1):
        for part in info["parts"]:
            kind = f"MESH, {len(part['tris']):,} triangles" if part["tris"] is not None else "POINTS (no surface)"
            print(f"  impeller {i} {part['name']:>7}: {kind}")
    print(f"\n>>> OPEN THIS FILE IN ISAAC SIM (close older ones first): {os.path.abspath(out)}")


if __name__ == "__main__":
    sys.exit(main())






#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr
  * works from a surface mesh if the .vtp has one; if the file only holds points, it builds
    the wheel from dense sized points (--mode points) that read as a surface

What it writes
  /Wheel
    /Imp1/Sector_00/{blade,hub,shroud}    the real geometry of one passage (vertex colors)
    /Imp1/Sector_01 .. Sector_12          instanced copies, rotated about the axis
    /Imp2/...                             same for impeller 02
    /Looks/FieldMat                       only with --flat: unlit material showing the colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        print(f"  no polygons: the file stores {lines.size // 3:,} edges; rebuilding triangles ...")
        tris = edges_to_triangles(lines.reshape(-1, 3)[:, 1:], mesh.n_points)
        if len(tris):
            return tris
    print(f"  no triangles or edges in {path}: cells={mesh.n_cells:,}, polygon-array={faces.size:,}, "
          f"line-array={lines.size:,}, vertex-array={np.asarray(mesh.verts).size:,}  -> treating as a point cloud")
    return None


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    tris = mesh_triangles(mesh, path)
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    return matplotlib.colormaps[cmap](t)[:, :3].astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


def revolution_triangulate(p, area, a_floor, axis, k_edge=3.5):
    """Rebuild a surface of revolution (hub, shroud) from its points alone.
    The points are unrolled into a flat chart (meridional arc length m, circumferential
    length r*theta), triangulated there with Delaunay, and long triangles that bridge
    real holes / sector edges are dropped. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import Delaunay

    ai = {"x": 0, "y": 1, "z": 2}[axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    ax = p[:, ai].astype(np.float64)
    r = np.hypot(p[:, p1], p[:, p2]).astype(np.float64)
    th = np.arctan2(p[:, p2], p[:, p1])
    th = np.angle(np.exp(1j * (th - np.angle(np.mean(np.exp(1j * th))))))

    axn = (ax - ax.min()) / max(float(np.ptp(ax)), 1e-12)
    rn = (r - r.min()) / max(float(np.ptp(r)), 1e-12)
    c = np.corrcoef(ax, r)[0, 1] if np.ptp(ax) > 1e-12 and np.ptp(r) > 1e-12 else 1.0
    t = (axn if c >= 0 else -axn) + rn          # strictly increasing along the meridional curve
    edges = np.unique(np.quantile(t, np.linspace(0, 1, 401)))
    nb = len(edges) - 1
    ib = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nb - 1)
    cnt = np.maximum(np.bincount(ib, minlength=nb), 1)
    tb, axb, rb = (np.bincount(ib, weights=w, minlength=nb) / cnt for w in (t, ax, r))
    m = np.interp(t, tb, np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(axb), np.diff(rb)))]))
    tri = Delaunay(np.c_[m, r * th]).simplices

    q = p.astype(np.float64)
    e = np.maximum.reduce([np.linalg.norm(q[tri[:, i]] - q[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tri[:, i]] for i in range(3)]), a_floor))
    tri = tri[e < k_edge * local]
    if not len(tri):
        return None
    # consistent winding in the chart (counter-clockwise), so normals are consistent
    c = np.c_[m, r * th]
    d1, d2 = c[tri[:, 1]] - c[tri[:, 0]], c[tri[:, 2]] - c[tri[:, 0]]
    flip = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri.astype(np.int32)


def knn_triangulate(P, h, K=14, r_fac=2.4, gap_deg=100.0, cos_min=0.5, chunk=250_000):
    """Triangulate a thin sheet (blade) from points alone, with no chart needed.
    Each point looks at its nearest neighbours that lie in its own tangent plane,
    sorts them by angle and forms a fan of triangles. A triangle is kept only if at
    least two of its three vertices proposed it, which removes most false links.
    P: (N,3) points, h: (N,) local spacing. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import cKDTree

    P = np.asarray(P, dtype=np.float64)
    N = len(P)
    if N < 10 or N > 2_000_000:
        return None
    K = min(K, N - 1)
    dist, nb = cKDTree(P).query(P, k=K + 1, workers=-1)
    dist, nb = dist[:, 1:], nb[:, 1:]
    lim = r_fac * h
    gap = np.radians(gap_deg)
    cand = []
    # normals (PCA of near neighbours), done in chunks to bound memory
    nrm = np.empty((N, 3))
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        Q = P[nb[sl]] - P[sl, None, :]
        w = (dist[sl] < lim[sl, None]).astype(np.float64)
        C = np.einsum("nk,nki,nkj->nij", w, Q, Q) + 1e-18 * np.eye(3)
        nrm[sl] = np.linalg.eigh(C)[1][:, :, 0]
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        ids = np.arange(sl.start, sl.stop)
        n, nbs = nrm[sl], nb[sl]
        Q = P[nbs] - P[sl, None, :]
        ok = ((dist[sl] < lim[sl, None])
              & (np.abs(np.einsum("ni,nki->nk", n, nrm[nbs])) > cos_min)
              & (np.abs(np.einsum("ni,nki->nk", n, Q)) < 0.45 * dist[sl]))
        a0 = np.where(np.abs(n[:, 0]) < 0.9, 1.0, 0.0)
        ref = np.stack([a0, 1.0 - a0, np.zeros_like(a0)], axis=1)
        e1 = np.cross(n, ref)
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-18)
        e2 = np.cross(n, e1)
        ang = np.arctan2(np.einsum("ni,nki->nk", e2, Q), np.einsum("ni,nki->nk", e1, Q))
        ang[~ok] = np.inf
        order = np.argsort(ang, axis=1)
        ang = np.take_along_axis(ang, order, axis=1)
        nbs = np.take_along_axis(nbs, order, axis=1)
        okc = np.isfinite(ang)
        for k in range(K - 1):               # consecutive neighbours -> triangle fan
            m = okc[:, k] & okc[:, k + 1] & ((ang[:, k + 1] - ang[:, k]) < gap)
            if m.any():
                cand.append(np.stack([ids[m], nbs[m, k], nbs[m, k + 1]], axis=1))
        cnt = okc.sum(axis=1)                # closing triangle of the fan
        rows = np.flatnonzero(cnt >= 3)
        if len(rows):
            last = cnt[rows] - 1
            wrap = ang[rows, 0] + 2 * np.pi - ang[rows, last]
            m = wrap < gap
            r_ = rows[m]
            if len(r_):
                cand.append(np.stack([ids[r_], nbs[r_, last[m]], nbs[r_, 0]], axis=1))
    if not cand:
        return None
    t = np.sort(np.concatenate(cand), axis=1).astype(np.int64)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])
    t = t[ok]
    key = (t[:, 0] * N + t[:, 1]) * N + t[:, 2]
    uniq, counts = np.unique(key, return_counts=True)
    uniq = uniq[counts >= 2]
    if not len(uniq):
        return None
    tri = np.stack([uniq // (N * N), (uniq // N) % N, uniq % N], axis=1)
    e = np.maximum.reduce([np.linalg.norm(P[tri[:, i]] - P[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    tri = tri[e < 2.0 * lim[tri[:, 0]]]
    return tri.astype(np.int32) if len(tri) else None


def alpha_surface(p, area, a_floor, k_edge=3.0):
    """Surface of a thin solid (blade) from points: 3D Delaunay, keep the tetrahedra whose edges
    are short compared with the LOCAL point spacing (a local 'alpha shape'), then keep the faces
    that belong to exactly one kept tetrahedron = the outer skin. Returns triangles or None."""
    from scipy.spatial import Delaunay

    q = p.astype(np.float64)
    tet = Delaunay(q).simplices
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    e = np.maximum.reduce([np.linalg.norm(q[tet[:, a]] - q[tet[:, b]], axis=1) for a, b in pairs])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tet[:, i]] for i in range(4)]), a_floor))
    tet = tet[e < k_edge * local]
    if len(tet) == 0:
        return None
    f = np.concatenate([tet[:, [0, 1, 2]], tet[:, [0, 1, 3]], tet[:, [0, 2, 3]], tet[:, [1, 2, 3]]])
    f.sort(axis=1)
    n = len(p)
    key = (f[:, 0].astype(np.int64) * n + f[:, 1]) * n + f[:, 2]
    _, first, cnt = np.unique(key, return_index=True, return_counts=True)
    tri = f[first[cnt == 1]]
    return tri.astype(np.int32) if len(tri) else None


def vertex_normals(P, tris):
    """Area-weighted smooth vertex normals."""
    p = np.asarray(P, dtype=np.float64)
    fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    nrm = np.zeros_like(p)
    for c in range(3):
        for k in range(3):
            nrm[:, c] += np.bincount(tris[:, k], weights=fn[:, c], minlength=len(p))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-18)
    return nrm.astype(np.float32)


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, " + (f"{len(tris):,} triangles" if tris is not None else "no triangles"))

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")
    points_mode = tris is None or args.mode == "points"
    if tris is None and args.mode == "mesh":
        raise ValueError(f"{path}: --mode mesh needs triangles, but the file has none")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    masks = {s: data[s] > 0.5 for s in surfaces}
    union = np.zeros(len(pts), dtype=bool)
    for m in masks.values():
        union |= m
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    parts = []
    if points_mode:
        rng = np.random.default_rng(0)
        n_sel = int(union.sum())
        keeps, widths = [], {}
        area, a_floor = None, 0.0
        if "area" in data:
            # The mesh is very non-uniform (cell areas span ~5 orders of magnitude), so
            #  1) thin by AREA (uniform coverage, not uniform point count) and
            #  2) size every point from its own cell area, so there are no holes.
            area = data["area"].astype(np.float64)
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
            total_area = sum(tot.values())
            for sf in surfaces:
                idx_s = np.flatnonzero(masks[sf])
                n_s = len(idx_s)
                if args.target_points:
                    n_s = int(min(len(idx_s), max(1, round(args.target_points * tot[sf] / total_area))))
                if n_s >= len(idx_s):
                    idx = idx_s
                else:
                    cum = np.cumsum(area[idx_s])
                    pos = (np.arange(n_s) + rng.random()) * (cum[-1] / n_s)
                    j = np.unique(np.minimum(np.searchsorted(cum, pos), len(idx_s) - 1))
                    idx = idx_s[j]
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            a_floor = total_area / n_keep if n_keep < n_sel else 0.0
            for sf, idx in keeps:
                widths[sf] = (args.width_scale * np.sqrt(np.maximum(area[idx], a_floor))).astype(np.float32)
        else:
            frac = min(1.0, args.target_points / max(n_sel, 1)) if args.target_points else 1.0
            for sf in surfaces:
                idx = np.flatnonzero(masks[sf])
                if frac < 1.0:
                    idx = np.sort(rng.choice(idx, size=max(1, int(len(idx) * frac)), replace=False))
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            w0 = args.width_scale * np.sqrt(float(np.sum(np.ptp(pts[union], axis=0) ** 2)) / max(n_keep, 1))
            for sf, idx in keeps:
                widths[sf] = np.full(len(idx), w0, dtype=np.float32)
        mesh_set = {x.strip() for x in args.mesh_surfaces.split(",") if x.strip()}
        for sf, idx in keeps:
            tri, normals = None, None
            if sf in mesh_set and area is not None:
                try:
                    if sf in ("hub", "shroud"):        # surfaces of revolution: unroll + Delaunay
                        tri = revolution_triangulate(pts[idx], area[idx], a_floor, args.axis)
                        if tri is not None:
                            normals = vertex_normals(pts[idx], tri)
                    else:                              # blade, periodic, ...: thin sheets
                        q = pts[idx].astype(np.float64)
                        h_loc = np.sqrt(np.maximum(area[idx], a_floor))
                        best = None
                        for name, fn in (("alpha shape", lambda: alpha_surface(pts[idx], area[idx], a_floor, k_edge=2.5)
                                          if len(idx) <= 600_000 else None),
                                         ("neighbour fans", lambda: knn_triangulate(pts[idx], h_loc))):
                            t_ = fn()
                            if t_ is None:
                                continue
                            c_ = 0.5 * np.linalg.norm(np.cross(q[t_[:, 1]] - q[t_[:, 0]],
                                                               q[t_[:, 2]] - q[t_[:, 0]]), axis=1).sum() / tot[sf]
                            print(f"  {sf}: {name} -> {len(t_):,} triangles, covers {c_:.2f}x")
                            if 0.7 < c_ < 1.4:
                                best = t_
                                break
                        tri = best
                except ImportError:
                    print("  scipy is not installed -> keeping points (pip install scipy for real surfaces)")
                    mesh_set = set()
                if tri is not None:
                    q = pts[idx].astype(np.float64)
                    cover = 0.5 * np.linalg.norm(np.cross(q[tri[:, 1]] - q[tri[:, 0]],
                                                          q[tri[:, 2]] - q[tri[:, 0]]), axis=1).sum() / tot[sf]
                    if 0.7 < cover < 1.4:
                        print(f"  {sf}: rebuilt surface, {len(tri):,} triangles from {len(idx):,} points "
                              f"(covers {cover:.2f}x the expected area)")
                    else:
                        print(f"  {sf}: rebuilt surface looks WRONG (covers {cover:.2f}x the expected area) "
                              "-> keeping points")
                        tri = None
                elif mesh_set:
                    print(f"  {sf}: could not rebuild a surface -> keeping points")
            parts.append({"name": sf, "pts": pts[idx], "tris": tri, "normals": normals,
                          "width": widths[sf], "fields": {k: a[idx] for k, a in fields.items()}})
        med = float(np.median(np.concatenate(list(widths.values()))))
        print(f"  point cloud, surfaces {surfaces}: {n_sel:,} -> {n_keep:,} points, median point size {med:.4g}")
    else:
        raw = [(s,) + surface_triangles(tris, masks[s]) for s in surfaces]
        n_tri = sum(len(t) for _, _, t in raw)
        h = None
        if args.target_tris and n_tri > args.target_tris:
            area = sum(surface_area(pts[u], t) for _, u, t in raw)
            h = float(np.sqrt(2.0 * area / args.target_tris))
        for s, used, t in raw:
            p = pts[used]
            v = {k: arr[used] for k, arr in fields.items()}
            if h is not None:
                p, t, v = cluster_decimate(p, t, v, h)
            parts.append({"name": s, "pts": p, "tris": t, "normals": vertex_normals(p, t), "fields": v})
        n_out = sum(len(p["tris"]) for p in parts)
        print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = make_material(stage, "/Wheel/Looks/FieldMat", flat=True) if args.flat else None
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]
    sc = float(args.scale)

    all_pts = []
    for i, info in enumerate(infos, 1):
        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        # Sector_00 holds the real geometry; the other sectors are instanced copies of it
        base = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_00")
        getattr(base, rot_op)().Set(0.0)
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(mat)
        for part in info["parts"]:
            p, t = part["pts"] * np.float32(sc), part["tris"]
            all_pts.append(p)
            path = f"/Wheel/Imp{i}/Sector_00/{part['name']}"
            if t is None:      # point cloud: dense, sized points that read as a surface
                m = UsdGeom.Points.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                wd = np.asarray(part["width"], dtype=np.float32) * np.float32(sc)
                if wd.ndim == 0:
                    wd = np.full(len(p), float(wd), dtype=np.float32)
                m.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(wd)))
            else:
                m = UsdGeom.Mesh.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
                m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
                if part.get("normals") is not None:
                    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(part["normals"])))
                    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        for k in range(1, args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(base.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    stage.GetRootLayer().Save()

    # self-check: reopen the file and report what is actually in it
    chk = Usd.Stage.Open(out)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(chk.GetDefaultPrim()).ComputeAlignedRange()
    n_inst = sum(1 for p in chk.Traverse() if p.IsInstance())
    print(f"Check: {n_inst} instanced sectors; world bounding box "
          f"{tuple(round(v, 2) for v in box.GetMin())} .. {tuple(round(v, 2) for v in box.GetMax())}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--mode", default="auto", choices=["auto", "mesh", "points"],
                    help="auto = mesh if the file has triangles/edges, else point cloud")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="mesh mode: approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--mesh-surfaces", default="hub,shroud,blade",
                    help="point-only files: surfaces rebuilt as real triangle surfaces (needs scipy); "
                         "others stay points. Use \"\" for none")
    ap.add_argument("--target-points", type=int, default=500_000,
                    help="point mode: points kept per impeller file; 0 = keep all")
    ap.add_argument("--width-scale", type=float, default=1.5,
                    help="point mode: point diameter vs. its cell size (bigger = more solid/blobby)")
    ap.add_argument("--flat", action="store_true",
                    help="unlit emissive material (flat colors like the figure); default: plain displayColor")
    ap.add_argument("--scale", type=float, default=20.0,
                    help="multiply all coordinates (default 20; the file's units are tiny for Omniverse)")
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite the output file if it exists (never do this while it is open in Isaac Sim)")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    if os.path.exists(out) and not args.overwrite:
        stem, ext = os.path.splitext(out)
        n = 2
        while os.path.exists(f"{stem}_{n}{ext}"):
            n += 1
        out = f"{stem}_{n}{ext}"
        print(f"{os.path.basename(args.out or out)} already exists (it may be open in Isaac Sim) -> writing {out}")
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = "coolwarm" if symmetric else "turbo"
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.exit(main())






#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr
  * works from a surface mesh if the .vtp has one; if the file only holds points, it builds
    the wheel from dense sized points (--mode points) that read as a surface

What it writes
  /Wheel
    /Imp1/Sector_00/{blade,hub,shroud}    the real geometry of one passage (vertex colors)
    /Imp1/Sector_01 .. Sector_12          instanced copies, rotated about the axis
    /Imp2/...                             same for impeller 02
    /Looks/FieldMat                       only with --flat: unlit material showing the colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        print(f"  no polygons: the file stores {lines.size // 3:,} edges; rebuilding triangles ...")
        tris = edges_to_triangles(lines.reshape(-1, 3)[:, 1:], mesh.n_points)
        if len(tris):
            return tris
    print(f"  no triangles or edges in {path}: cells={mesh.n_cells:,}, polygon-array={faces.size:,}, "
          f"line-array={lines.size:,}, vertex-array={np.asarray(mesh.verts).size:,}  -> treating as a point cloud")
    return None


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    tris = mesh_triangles(mesh, path)
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    return matplotlib.colormaps[cmap](t)[:, :3].astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


def revolution_triangulate(p, area, a_floor, axis, k_edge=3.5):
    """Rebuild a surface of revolution (hub, shroud) from its points alone.
    The points are unrolled into a flat chart (meridional arc length m, circumferential
    length r*theta), triangulated there with Delaunay, and long triangles that bridge
    real holes / sector edges are dropped. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import Delaunay

    ai = {"x": 0, "y": 1, "z": 2}[axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    ax = p[:, ai].astype(np.float64)
    r = np.hypot(p[:, p1], p[:, p2]).astype(np.float64)
    th = np.arctan2(p[:, p2], p[:, p1])
    th = np.angle(np.exp(1j * (th - np.angle(np.mean(np.exp(1j * th))))))

    axn = (ax - ax.min()) / max(float(np.ptp(ax)), 1e-12)
    rn = (r - r.min()) / max(float(np.ptp(r)), 1e-12)
    c = np.corrcoef(ax, r)[0, 1] if np.ptp(ax) > 1e-12 and np.ptp(r) > 1e-12 else 1.0
    t = (axn if c >= 0 else -axn) + rn          # strictly increasing along the meridional curve
    edges = np.unique(np.quantile(t, np.linspace(0, 1, 401)))
    nb = len(edges) - 1
    ib = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nb - 1)
    cnt = np.maximum(np.bincount(ib, minlength=nb), 1)
    tb, axb, rb = (np.bincount(ib, weights=w, minlength=nb) / cnt for w in (t, ax, r))
    m = np.interp(t, tb, np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(axb), np.diff(rb)))]))
    tri = Delaunay(np.c_[m, r * th]).simplices

    q = p.astype(np.float64)
    e = np.maximum.reduce([np.linalg.norm(q[tri[:, i]] - q[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tri[:, i]] for i in range(3)]), a_floor))
    tri = tri[e < k_edge * local]
    if not len(tri):
        return None
    # consistent winding in the chart (counter-clockwise), so normals are consistent
    c = np.c_[m, r * th]
    d1, d2 = c[tri[:, 1]] - c[tri[:, 0]], c[tri[:, 2]] - c[tri[:, 0]]
    flip = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri.astype(np.int32)


def knn_triangulate(P, h, K=14, r_fac=2.4, gap_deg=100.0, cos_min=0.5, chunk=250_000):
    """Triangulate a thin sheet (blade) from points alone, with no chart needed.
    Each point looks at its nearest neighbours that lie in its own tangent plane,
    sorts them by angle and forms a fan of triangles. A triangle is kept only if at
    least two of its three vertices proposed it, which removes most false links.
    P: (N,3) points, h: (N,) local spacing. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import cKDTree

    P = np.asarray(P, dtype=np.float64)
    N = len(P)
    if N < 10 or N > 2_000_000:
        return None
    K = min(K, N - 1)
    dist, nb = cKDTree(P).query(P, k=K + 1, workers=-1)
    dist, nb = dist[:, 1:], nb[:, 1:]
    lim = r_fac * h
    gap = np.radians(gap_deg)
    cand = []
    # normals (PCA of near neighbours), done in chunks to bound memory
    nrm = np.empty((N, 3))
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        Q = P[nb[sl]] - P[sl, None, :]
        w = (dist[sl] < lim[sl, None]).astype(np.float64)
        C = np.einsum("nk,nki,nkj->nij", w, Q, Q) + 1e-18 * np.eye(3)
        nrm[sl] = np.linalg.eigh(C)[1][:, :, 0]
    for i0 in range(0, N, chunk):
        sl = slice(i0, min(N, i0 + chunk))
        ids = np.arange(sl.start, sl.stop)
        n, nbs = nrm[sl], nb[sl]
        Q = P[nbs] - P[sl, None, :]
        ok = ((dist[sl] < lim[sl, None])
              & (np.abs(np.einsum("ni,nki->nk", n, nrm[nbs])) > cos_min)
              & (np.abs(np.einsum("ni,nki->nk", n, Q)) < 0.45 * dist[sl]))
        a0 = np.where(np.abs(n[:, 0]) < 0.9, 1.0, 0.0)
        ref = np.stack([a0, 1.0 - a0, np.zeros_like(a0)], axis=1)
        e1 = np.cross(n, ref)
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-18)
        e2 = np.cross(n, e1)
        ang = np.arctan2(np.einsum("ni,nki->nk", e2, Q), np.einsum("ni,nki->nk", e1, Q))
        ang[~ok] = np.inf
        order = np.argsort(ang, axis=1)
        ang = np.take_along_axis(ang, order, axis=1)
        nbs = np.take_along_axis(nbs, order, axis=1)
        okc = np.isfinite(ang)
        for k in range(K - 1):               # consecutive neighbours -> triangle fan
            m = okc[:, k] & okc[:, k + 1] & ((ang[:, k + 1] - ang[:, k]) < gap)
            if m.any():
                cand.append(np.stack([ids[m], nbs[m, k], nbs[m, k + 1]], axis=1))
        cnt = okc.sum(axis=1)                # closing triangle of the fan
        rows = np.flatnonzero(cnt >= 3)
        if len(rows):
            last = cnt[rows] - 1
            wrap = ang[rows, 0] + 2 * np.pi - ang[rows, last]
            m = wrap < gap
            r_ = rows[m]
            if len(r_):
                cand.append(np.stack([ids[r_], nbs[r_, last[m]], nbs[r_, 0]], axis=1))
    if not cand:
        return None
    t = np.sort(np.concatenate(cand), axis=1).astype(np.int64)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])
    t = t[ok]
    key = (t[:, 0] * N + t[:, 1]) * N + t[:, 2]
    uniq, counts = np.unique(key, return_counts=True)
    uniq = uniq[counts >= 2]
    if not len(uniq):
        return None
    tri = np.stack([uniq // (N * N), (uniq // N) % N, uniq % N], axis=1)
    e = np.maximum.reduce([np.linalg.norm(P[tri[:, i]] - P[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    tri = tri[e < 2.0 * lim[tri[:, 0]]]
    return tri.astype(np.int32) if len(tri) else None


def vertex_normals(P, tris):
    """Area-weighted smooth vertex normals."""
    p = np.asarray(P, dtype=np.float64)
    fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    nrm = np.zeros_like(p)
    for c in range(3):
        for k in range(3):
            nrm[:, c] += np.bincount(tris[:, k], weights=fn[:, c], minlength=len(p))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-18)
    return nrm.astype(np.float32)


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, " + (f"{len(tris):,} triangles" if tris is not None else "no triangles"))

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")
    points_mode = tris is None or args.mode == "points"
    if tris is None and args.mode == "mesh":
        raise ValueError(f"{path}: --mode mesh needs triangles, but the file has none")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    masks = {s: data[s] > 0.5 for s in surfaces}
    union = np.zeros(len(pts), dtype=bool)
    for m in masks.values():
        union |= m
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    parts = []
    if points_mode:
        rng = np.random.default_rng(0)
        n_sel = int(union.sum())
        keeps, widths = [], {}
        area, a_floor = None, 0.0
        if "area" in data:
            # The mesh is very non-uniform (cell areas span ~5 orders of magnitude), so
            #  1) thin by AREA (uniform coverage, not uniform point count) and
            #  2) size every point from its own cell area, so there are no holes.
            area = data["area"].astype(np.float64)
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
            total_area = sum(tot.values())
            for sf in surfaces:
                idx_s = np.flatnonzero(masks[sf])
                n_s = len(idx_s)
                if args.target_points:
                    n_s = int(min(len(idx_s), max(1, round(args.target_points * tot[sf] / total_area))))
                if n_s >= len(idx_s):
                    idx = idx_s
                else:
                    cum = np.cumsum(area[idx_s])
                    pos = (np.arange(n_s) + rng.random()) * (cum[-1] / n_s)
                    j = np.unique(np.minimum(np.searchsorted(cum, pos), len(idx_s) - 1))
                    idx = idx_s[j]
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            a_floor = total_area / n_keep if n_keep < n_sel else 0.0
            for sf, idx in keeps:
                widths[sf] = (args.width_scale * np.sqrt(np.maximum(area[idx], a_floor))).astype(np.float32)
        else:
            frac = min(1.0, args.target_points / max(n_sel, 1)) if args.target_points else 1.0
            for sf in surfaces:
                idx = np.flatnonzero(masks[sf])
                if frac < 1.0:
                    idx = np.sort(rng.choice(idx, size=max(1, int(len(idx) * frac)), replace=False))
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            w0 = args.width_scale * np.sqrt(float(np.sum(np.ptp(pts[union], axis=0) ** 2)) / max(n_keep, 1))
            for sf, idx in keeps:
                widths[sf] = np.full(len(idx), w0, dtype=np.float32)
        mesh_set = {x.strip() for x in args.mesh_surfaces.split(",") if x.strip()}
        for sf, idx in keeps:
            tri, normals = None, None
            if sf in mesh_set and area is not None:
                try:
                    if sf in ("hub", "shroud"):        # surfaces of revolution: unroll + Delaunay
                        tri = revolution_triangulate(pts[idx], area[idx], a_floor, args.axis)
                        if tri is not None:
                            normals = vertex_normals(pts[idx], tri)
                    else:                              # blade, periodic, ...: neighbour fans
                        tri = knn_triangulate(pts[idx], np.sqrt(np.maximum(area[idx], a_floor)))
                except ImportError:
                    print("  scipy is not installed -> keeping points (pip install scipy for real surfaces)")
                    mesh_set = set()
                if tri is not None:
                    q = pts[idx].astype(np.float64)
                    cover = 0.5 * np.linalg.norm(np.cross(q[tri[:, 1]] - q[tri[:, 0]],
                                                          q[tri[:, 2]] - q[tri[:, 0]]), axis=1).sum() / tot[sf]
                    if 0.7 < cover < 1.4:
                        print(f"  {sf}: rebuilt surface, {len(tri):,} triangles from {len(idx):,} points "
                              f"(covers {cover:.2f}x the expected area)")
                    else:
                        print(f"  {sf}: rebuilt surface looks WRONG (covers {cover:.2f}x the expected area) "
                              "-> keeping points")
                        tri = None
                elif mesh_set:
                    print(f"  {sf}: could not rebuild a surface -> keeping points")
            parts.append({"name": sf, "pts": pts[idx], "tris": tri, "normals": normals,
                          "width": widths[sf], "fields": {k: a[idx] for k, a in fields.items()}})
        med = float(np.median(np.concatenate(list(widths.values()))))
        print(f"  point cloud, surfaces {surfaces}: {n_sel:,} -> {n_keep:,} points, median point size {med:.4g}")
    else:
        raw = [(s,) + surface_triangles(tris, masks[s]) for s in surfaces]
        n_tri = sum(len(t) for _, _, t in raw)
        h = None
        if args.target_tris and n_tri > args.target_tris:
            area = sum(surface_area(pts[u], t) for _, u, t in raw)
            h = float(np.sqrt(2.0 * area / args.target_tris))
        for s, used, t in raw:
            p = pts[used]
            v = {k: arr[used] for k, arr in fields.items()}
            if h is not None:
                p, t, v = cluster_decimate(p, t, v, h)
            parts.append({"name": s, "pts": p, "tris": t, "normals": vertex_normals(p, t), "fields": v})
        n_out = sum(len(p["tris"]) for p in parts)
        print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = make_material(stage, "/Wheel/Looks/FieldMat", flat=True) if args.flat else None
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]
    sc = float(args.scale)

    all_pts = []
    for i, info in enumerate(infos, 1):
        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        # Sector_00 holds the real geometry; the other sectors are instanced copies of it
        base = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_00")
        getattr(base, rot_op)().Set(0.0)
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(mat)
        for part in info["parts"]:
            p, t = part["pts"] * np.float32(sc), part["tris"]
            all_pts.append(p)
            path = f"/Wheel/Imp{i}/Sector_00/{part['name']}"
            if t is None:      # point cloud: dense, sized points that read as a surface
                m = UsdGeom.Points.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                wd = np.asarray(part["width"], dtype=np.float32) * np.float32(sc)
                if wd.ndim == 0:
                    wd = np.full(len(p), float(wd), dtype=np.float32)
                m.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(wd)))
            else:
                m = UsdGeom.Mesh.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
                m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
                if part.get("normals") is not None:
                    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(part["normals"])))
                    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        for k in range(1, args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(base.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    stage.GetRootLayer().Save()

    # self-check: reopen the file and report what is actually in it
    chk = Usd.Stage.Open(out)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(chk.GetDefaultPrim()).ComputeAlignedRange()
    n_inst = sum(1 for p in chk.Traverse() if p.IsInstance())
    print(f"Check: {n_inst} instanced sectors; world bounding box "
          f"{tuple(round(v, 2) for v in box.GetMin())} .. {tuple(round(v, 2) for v in box.GetMax())}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--mode", default="auto", choices=["auto", "mesh", "points"],
                    help="auto = mesh if the file has triangles/edges, else point cloud")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="mesh mode: approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--mesh-surfaces", default="hub,shroud,blade",
                    help="point-only files: surfaces rebuilt as real triangle surfaces (needs scipy); "
                         "others stay points. Use \"\" for none")
    ap.add_argument("--target-points", type=int, default=500_000,
                    help="point mode: points kept per impeller file; 0 = keep all")
    ap.add_argument("--width-scale", type=float, default=1.5,
                    help="point mode: point diameter vs. its cell size (bigger = more solid/blobby)")
    ap.add_argument("--flat", action="store_true",
                    help="unlit emissive material (flat colors like the figure); default: plain displayColor")
    ap.add_argument("--scale", type=float, default=20.0,
                    help="multiply all coordinates (default 20; the file's units are tiny for Omniverse)")
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite the output file if it exists (never do this while it is open in Isaac Sim)")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    if os.path.exists(out) and not args.overwrite:
        stem, ext = os.path.splitext(out)
        n = 2
        while os.path.exists(f"{stem}_{n}{ext}"):
            n += 1
        out = f"{stem}_{n}{ext}"
        print(f"{os.path.basename(args.out or out)} already exists (it may be open in Isaac Sim) -> writing {out}")
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = "coolwarm" if symmetric else "turbo"
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.exit(main())





#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr
  * works from a surface mesh if the .vtp has one; if the file only holds points, it builds
    the wheel from dense sized points (--mode points) that read as a surface

What it writes
  /Wheel
    /Imp1/Sector_00/{blade,hub,shroud}    the real geometry of one passage (vertex colors)
    /Imp1/Sector_01 .. Sector_12          instanced copies, rotated about the axis
    /Imp2/...                             same for impeller 02
    /Looks/FieldMat                       only with --flat: unlit material showing the colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        print(f"  no polygons: the file stores {lines.size // 3:,} edges; rebuilding triangles ...")
        tris = edges_to_triangles(lines.reshape(-1, 3)[:, 1:], mesh.n_points)
        if len(tris):
            return tris
    print(f"  no triangles or edges in {path}: cells={mesh.n_cells:,}, polygon-array={faces.size:,}, "
          f"line-array={lines.size:,}, vertex-array={np.asarray(mesh.verts).size:,}  -> treating as a point cloud")
    return None


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    tris = mesh_triangles(mesh, path)
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    return matplotlib.colormaps[cmap](t)[:, :3].astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


def revolution_triangulate(p, area, a_floor, axis, k_edge=3.5):
    """Rebuild a surface of revolution (hub, shroud) from its points alone.
    The points are unrolled into a flat chart (meridional arc length m, circumferential
    length r*theta), triangulated there with Delaunay, and long triangles that bridge
    real holes / sector edges are dropped. Returns (M,3) int32 triangles or None."""
    from scipy.spatial import Delaunay

    ai = {"x": 0, "y": 1, "z": 2}[axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    ax = p[:, ai].astype(np.float64)
    r = np.hypot(p[:, p1], p[:, p2]).astype(np.float64)
    th = np.arctan2(p[:, p2], p[:, p1])
    th = np.angle(np.exp(1j * (th - np.angle(np.mean(np.exp(1j * th))))))

    axn = (ax - ax.min()) / max(float(np.ptp(ax)), 1e-12)
    rn = (r - r.min()) / max(float(np.ptp(r)), 1e-12)
    c = np.corrcoef(ax, r)[0, 1] if np.ptp(ax) > 1e-12 and np.ptp(r) > 1e-12 else 1.0
    t = (axn if c >= 0 else -axn) + rn          # strictly increasing along the meridional curve
    edges = np.unique(np.quantile(t, np.linspace(0, 1, 401)))
    nb = len(edges) - 1
    ib = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nb - 1)
    cnt = np.maximum(np.bincount(ib, minlength=nb), 1)
    tb, axb, rb = (np.bincount(ib, weights=w, minlength=nb) / cnt for w in (t, ax, r))
    m = np.interp(t, tb, np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(axb), np.diff(rb)))]))
    tri = Delaunay(np.c_[m, r * th]).simplices

    q = p.astype(np.float64)
    e = np.maximum.reduce([np.linalg.norm(q[tri[:, i]] - q[tri[:, (i + 1) % 3]], axis=1) for i in range(3)])
    local = np.sqrt(np.maximum(np.maximum.reduce([area[tri[:, i]] for i in range(3)]), a_floor))
    tri = tri[e < k_edge * local]
    return tri.astype(np.int32) if len(tri) else None


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, " + (f"{len(tris):,} triangles" if tris is not None else "no triangles"))

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")
    points_mode = tris is None or args.mode == "points"
    if tris is None and args.mode == "mesh":
        raise ValueError(f"{path}: --mode mesh needs triangles, but the file has none")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    masks = {s: data[s] > 0.5 for s in surfaces}
    union = np.zeros(len(pts), dtype=bool)
    for m in masks.values():
        union |= m
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    parts = []
    if points_mode:
        rng = np.random.default_rng(0)
        n_sel = int(union.sum())
        keeps, widths = [], {}
        area, a_floor = None, 0.0
        if "area" in data:
            # The mesh is very non-uniform (cell areas span ~5 orders of magnitude), so
            #  1) thin by AREA (uniform coverage, not uniform point count) and
            #  2) size every point from its own cell area, so there are no holes.
            area = data["area"].astype(np.float64)
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
            total_area = sum(tot.values())
            for sf in surfaces:
                idx_s = np.flatnonzero(masks[sf])
                n_s = len(idx_s)
                if args.target_points:
                    n_s = int(min(len(idx_s), max(1, round(args.target_points * tot[sf] / total_area))))
                if n_s >= len(idx_s):
                    idx = idx_s
                else:
                    cum = np.cumsum(area[idx_s])
                    pos = (np.arange(n_s) + rng.random()) * (cum[-1] / n_s)
                    j = np.unique(np.minimum(np.searchsorted(cum, pos), len(idx_s) - 1))
                    idx = idx_s[j]
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            a_floor = total_area / n_keep if n_keep < n_sel else 0.0
            for sf, idx in keeps:
                widths[sf] = (args.width_scale * np.sqrt(np.maximum(area[idx], a_floor))).astype(np.float32)
        else:
            frac = min(1.0, args.target_points / max(n_sel, 1)) if args.target_points else 1.0
            for sf in surfaces:
                idx = np.flatnonzero(masks[sf])
                if frac < 1.0:
                    idx = np.sort(rng.choice(idx, size=max(1, int(len(idx) * frac)), replace=False))
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            w0 = args.width_scale * np.sqrt(float(np.sum(np.ptp(pts[union], axis=0) ** 2)) / max(n_keep, 1))
            for sf, idx in keeps:
                widths[sf] = np.full(len(idx), w0, dtype=np.float32)
        mesh_set = {x.strip() for x in args.mesh_surfaces.split(",") if x.strip()}
        for sf, idx in keeps:
            tri = None
            if sf in mesh_set and area is not None:
                try:
                    tri = revolution_triangulate(pts[idx], area[idx], a_floor, args.axis)
                except ImportError:
                    print("  scipy is not installed -> keeping points (pip install scipy for real surfaces)")
                    mesh_set = set()
                if tri is not None:
                    print(f"  {sf}: rebuilt surface, {len(tri):,} triangles from {len(idx):,} points")
                elif mesh_set:
                    print(f"  {sf}: could not rebuild a surface -> keeping points")
            parts.append({"name": sf, "pts": pts[idx], "tris": tri, "width": widths[sf],
                          "fields": {k: a[idx] for k, a in fields.items()}})
        med = float(np.median(np.concatenate(list(widths.values()))))
        print(f"  point cloud, surfaces {surfaces}: {n_sel:,} -> {n_keep:,} points, median point size {med:.4g}")
    else:
        raw = [(s,) + surface_triangles(tris, masks[s]) for s in surfaces]
        n_tri = sum(len(t) for _, _, t in raw)
        h = None
        if args.target_tris and n_tri > args.target_tris:
            area = sum(surface_area(pts[u], t) for _, u, t in raw)
            h = float(np.sqrt(2.0 * area / args.target_tris))
        for s, used, t in raw:
            p = pts[used]
            v = {k: arr[used] for k, arr in fields.items()}
            if h is not None:
                p, t, v = cluster_decimate(p, t, v, h)
            parts.append({"name": s, "pts": p, "tris": t, "fields": v})
        n_out = sum(len(p["tris"]) for p in parts)
        print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = make_material(stage, "/Wheel/Looks/FieldMat", flat=True) if args.flat else None
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]
    sc = float(args.scale)

    all_pts = []
    for i, info in enumerate(infos, 1):
        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        # Sector_00 holds the real geometry; the other sectors are instanced copies of it
        base = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_00")
        getattr(base, rot_op)().Set(0.0)
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(mat)
        for part in info["parts"]:
            p, t = part["pts"] * np.float32(sc), part["tris"]
            all_pts.append(p)
            path = f"/Wheel/Imp{i}/Sector_00/{part['name']}"
            if t is None:      # point cloud: dense, sized points that read as a surface
                m = UsdGeom.Points.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                wd = np.asarray(part["width"], dtype=np.float32) * np.float32(sc)
                if wd.ndim == 0:
                    wd = np.full(len(p), float(wd), dtype=np.float32)
                m.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(wd)))
            else:
                m = UsdGeom.Mesh.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
                m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        for k in range(1, args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(base.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    stage.GetRootLayer().Save()

    # self-check: reopen the file and report what is actually in it
    chk = Usd.Stage.Open(out)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(chk.GetDefaultPrim()).ComputeAlignedRange()
    n_inst = sum(1 for p in chk.Traverse() if p.IsInstance())
    print(f"Check: {n_inst} instanced sectors; world bounding box "
          f"{tuple(round(v, 2) for v in box.GetMin())} .. {tuple(round(v, 2) for v in box.GetMax())}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--mode", default="auto", choices=["auto", "mesh", "points"],
                    help="auto = mesh if the file has triangles/edges, else point cloud")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="mesh mode: approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--mesh-surfaces", default="hub,shroud",
                    help="point-only files: surfaces rebuilt as real triangle surfaces (needs scipy); "
                         "others stay points. Use \"\" for none")
    ap.add_argument("--target-points", type=int, default=500_000,
                    help="point mode: points kept per impeller file; 0 = keep all")
    ap.add_argument("--width-scale", type=float, default=1.5,
                    help="point mode: point diameter vs. its cell size (bigger = more solid/blobby)")
    ap.add_argument("--flat", action="store_true",
                    help="unlit emissive material (flat colors like the figure); default: plain displayColor")
    ap.add_argument("--scale", type=float, default=20.0,
                    help="multiply all coordinates (default 20; the file's units are tiny for Omniverse)")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = "coolwarm" if symmetric else "turbo"
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.exit(main())







#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr
  * works from a surface mesh if the .vtp has one; if the file only holds points, it builds
    the wheel from dense sized points (--mode points) that read as a surface

What it writes
  /Wheel
    /Imp1/Sector_00/{blade,hub,shroud}    the real geometry of one passage (vertex colors)
    /Imp1/Sector_01 .. Sector_12          instanced copies, rotated about the axis
    /Imp2/...                             same for impeller 02
    /Looks/FieldMat                       only with --flat: unlit material showing the colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        print(f"  no polygons: the file stores {lines.size // 3:,} edges; rebuilding triangles ...")
        tris = edges_to_triangles(lines.reshape(-1, 3)[:, 1:], mesh.n_points)
        if len(tris):
            return tris
    print(f"  no triangles or edges in {path}: cells={mesh.n_cells:,}, polygon-array={faces.size:,}, "
          f"line-array={lines.size:,}, vertex-array={np.asarray(mesh.verts).size:,}  -> treating as a point cloud")
    return None


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    tris = mesh_triangles(mesh, path)
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    return matplotlib.colormaps[cmap](t)[:, :3].astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, " + (f"{len(tris):,} triangles" if tris is not None else "no triangles"))

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")
    points_mode = tris is None or args.mode == "points"
    if tris is None and args.mode == "mesh":
        raise ValueError(f"{path}: --mode mesh needs triangles, but the file has none")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    masks = {s: data[s] > 0.5 for s in surfaces}
    union = np.zeros(len(pts), dtype=bool)
    for m in masks.values():
        union |= m
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    parts = []
    if points_mode:
        rng = np.random.default_rng(0)
        n_sel = int(union.sum())
        keeps, widths = [], {}
        if "area" in data:
            # The mesh is very non-uniform (cell areas span ~5 orders of magnitude), so
            #  1) thin by AREA (uniform coverage, not uniform point count) and
            #  2) size every point from its own cell area, so there are no holes.
            area = data["area"].astype(np.float64)
            tot = {sf: float(area[masks[sf]].sum()) for sf in surfaces}
            total_area = sum(tot.values())
            for sf in surfaces:
                idx_s = np.flatnonzero(masks[sf])
                n_s = len(idx_s)
                if args.target_points:
                    n_s = int(min(len(idx_s), max(1, round(args.target_points * tot[sf] / total_area))))
                if n_s >= len(idx_s):
                    idx = idx_s
                else:
                    cum = np.cumsum(area[idx_s])
                    pos = (np.arange(n_s) + rng.random()) * (cum[-1] / n_s)
                    j = np.unique(np.minimum(np.searchsorted(cum, pos), len(idx_s) - 1))
                    idx = idx_s[j]
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            a_floor = total_area / n_keep if n_keep < n_sel else 0.0
            for sf, idx in keeps:
                widths[sf] = (args.width_scale * np.sqrt(np.maximum(area[idx], a_floor))).astype(np.float32)
        else:
            frac = min(1.0, args.target_points / max(n_sel, 1)) if args.target_points else 1.0
            for sf in surfaces:
                idx = np.flatnonzero(masks[sf])
                if frac < 1.0:
                    idx = np.sort(rng.choice(idx, size=max(1, int(len(idx) * frac)), replace=False))
                keeps.append((sf, idx))
            n_keep = sum(len(i) for _, i in keeps)
            w0 = args.width_scale * np.sqrt(float(np.sum(np.ptp(pts[union], axis=0) ** 2)) / max(n_keep, 1))
            for sf, idx in keeps:
                widths[sf] = np.full(len(idx), w0, dtype=np.float32)
        for sf, idx in keeps:
            parts.append({"name": sf, "pts": pts[idx], "tris": None, "width": widths[sf],
                          "fields": {k: a[idx] for k, a in fields.items()}})
        med = float(np.median(np.concatenate(list(widths.values()))))
        print(f"  point cloud, surfaces {surfaces}: {n_sel:,} -> {n_keep:,} points, median point size {med:.4g}")
    else:
        raw = [(s,) + surface_triangles(tris, masks[s]) for s in surfaces]
        n_tri = sum(len(t) for _, _, t in raw)
        h = None
        if args.target_tris and n_tri > args.target_tris:
            area = sum(surface_area(pts[u], t) for _, u, t in raw)
            h = float(np.sqrt(2.0 * area / args.target_tris))
        for s, used, t in raw:
            p = pts[used]
            v = {k: arr[used] for k, arr in fields.items()}
            if h is not None:
                p, t, v = cluster_decimate(p, t, v, h)
            parts.append({"name": s, "pts": p, "tris": t, "fields": v})
        n_out = sum(len(p["tris"]) for p in parts)
        print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = make_material(stage, "/Wheel/Looks/FieldMat", flat=True) if args.flat else None
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]
    sc = float(args.scale)

    all_pts = []
    for i, info in enumerate(infos, 1):
        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        # Sector_00 holds the real geometry; the other sectors are instanced copies of it
        base = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_00")
        getattr(base, rot_op)().Set(0.0)
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(mat)
        for part in info["parts"]:
            p, t = part["pts"] * np.float32(sc), part["tris"]
            all_pts.append(p)
            path = f"/Wheel/Imp{i}/Sector_00/{part['name']}"
            if t is None:      # point cloud: dense, sized points that read as a surface
                m = UsdGeom.Points.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                wd = np.asarray(part["width"], dtype=np.float32) * np.float32(sc)
                if wd.ndim == 0:
                    wd = np.full(len(p), float(wd), dtype=np.float32)
                m.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(wd)))
            else:
                m = UsdGeom.Mesh.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
                m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        for k in range(1, args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(base.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    stage.GetRootLayer().Save()

    # self-check: reopen the file and report what is actually in it
    chk = Usd.Stage.Open(out)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(chk.GetDefaultPrim()).ComputeAlignedRange()
    n_inst = sum(1 for p in chk.Traverse() if p.IsInstance())
    print(f"Check: {n_inst} instanced sectors; world bounding box "
          f"{tuple(round(v, 2) for v in box.GetMin())} .. {tuple(round(v, 2) for v in box.GetMax())}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--mode", default="auto", choices=["auto", "mesh", "points"],
                    help="auto = mesh if the file has triangles/edges, else point cloud")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="mesh mode: approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--target-points", type=int, default=500_000,
                    help="point mode: points kept per impeller file; 0 = keep all")
    ap.add_argument("--width-scale", type=float, default=1.5,
                    help="point mode: point diameter vs. its cell size (bigger = more solid/blobby)")
    ap.add_argument("--flat", action="store_true",
                    help="unlit emissive material (flat colors like the figure); default: plain displayColor")
    ap.add_argument("--scale", type=float, default=100.0,
                    help="multiply all coordinates (default 100, so the wheel is easy to see in Omniverse)")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = "coolwarm" if symmetric else "turbo"
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.exit(main())






#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr
  * works from a surface mesh if the .vtp has one; if the file only holds points, it builds
    the wheel from dense sized points (--mode points) that read as a surface

What it writes
  /Wheel
    /Imp1/Sector_00/{blade,hub,shroud}    the real geometry of one passage (vertex colors)
    /Imp1/Sector_01 .. Sector_12          instanced copies, rotated about the axis
    /Imp2/...                             same for impeller 02
    /Looks/FieldMat                       only with --flat: unlit material showing the colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        print(f"  no polygons: the file stores {lines.size // 3:,} edges; rebuilding triangles ...")
        tris = edges_to_triangles(lines.reshape(-1, 3)[:, 1:], mesh.n_points)
        if len(tris):
            return tris
    print(f"  no triangles or edges in {path}: cells={mesh.n_cells:,}, polygon-array={faces.size:,}, "
          f"line-array={lines.size:,}, vertex-array={np.asarray(mesh.verts).size:,}  -> treating as a point cloud")
    return None


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    tris = mesh_triangles(mesh, path)
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    return matplotlib.colormaps[cmap](t)[:, :3].astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, " + (f"{len(tris):,} triangles" if tris is not None else "no triangles"))

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")
    points_mode = tris is None or args.mode == "points"
    if tris is None and args.mode == "mesh":
        raise ValueError(f"{path}: --mode mesh needs triangles, but the file has none")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    masks = {s: data[s] > 0.5 for s in surfaces}
    union = np.zeros(len(pts), dtype=bool)
    for m in masks.values():
        union |= m
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    parts = []
    if points_mode:
        rng = np.random.default_rng(0)
        n_sel = int(union.sum())
        frac = min(1.0, args.target_points / max(n_sel, 1)) if args.target_points else 1.0
        keeps = []
        for s in surfaces:
            idx = np.flatnonzero(masks[s])
            if frac < 1.0:
                idx = np.sort(rng.choice(idx, size=max(1, int(len(idx) * frac)), replace=False))
            keeps.append((s, idx))
        n_keep = sum(len(i) for _, i in keeps)
        if "area" in data:
            total_area = float(data["area"][union].sum())
        else:
            total_area = float(np.sum(np.ptp(pts[union], axis=0) ** 2))
        width = float(args.width_scale * np.sqrt(total_area / max(n_keep, 1)))
        for s, idx in keeps:
            parts.append({"name": s, "pts": pts[idx], "tris": None, "width": width,
                          "fields": {k: a[idx] for k, a in fields.items()}})
        print(f"  point cloud, surfaces {surfaces}: {n_sel:,} -> {n_keep:,} points, point size {width:.4g}")
    else:
        raw = [(s,) + surface_triangles(tris, masks[s]) for s in surfaces]
        n_tri = sum(len(t) for _, _, t in raw)
        h = None
        if args.target_tris and n_tri > args.target_tris:
            area = sum(surface_area(pts[u], t) for _, u, t in raw)
            h = float(np.sqrt(2.0 * area / args.target_tris))
        for s, used, t in raw:
            p = pts[used]
            v = {k: arr[used] for k, arr in fields.items()}
            if h is not None:
                p, t, v = cluster_decimate(p, t, v, h)
            parts.append({"name": s, "pts": p, "tris": t, "fields": v})
        n_out = sum(len(p["tris"]) for p in parts)
        print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = make_material(stage, "/Wheel/Looks/FieldMat", flat=True) if args.flat else None
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]
    sc = float(args.scale)

    all_pts = []
    for i, info in enumerate(infos, 1):
        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        # Sector_00 holds the real geometry; the other sectors are instanced copies of it
        base = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_00")
        getattr(base, rot_op)().Set(0.0)
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(mat)
        for part in info["parts"]:
            p, t = part["pts"] * np.float32(sc), part["tris"]
            all_pts.append(p)
            path = f"/Wheel/Imp{i}/Sector_00/{part['name']}"
            if t is None:      # point cloud: dense, sized points that read as a surface
                m = UsdGeom.Points.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateWidthsAttr(Vt.FloatArray.FromNumpy(
                    np.full(len(p), part["width"] * sc, dtype=np.float32)))
            else:
                m = UsdGeom.Mesh.Define(stage, path)
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
                m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        for k in range(1, args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(base.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    stage.GetRootLayer().Save()

    # self-check: reopen the file and report what is actually in it
    chk = Usd.Stage.Open(out)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(chk.GetDefaultPrim()).ComputeAlignedRange()
    n_inst = sum(1 for p in chk.Traverse() if p.IsInstance())
    print(f"Check: {n_inst} instanced sectors; world bounding box "
          f"{tuple(round(v, 2) for v in box.GetMin())} .. {tuple(round(v, 2) for v in box.GetMax())}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--mode", default="auto", choices=["auto", "mesh", "points"],
                    help="auto = mesh if the file has triangles/edges, else point cloud")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="mesh mode: approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--target-points", type=int, default=500_000,
                    help="point mode: points kept per impeller file; 0 = keep all")
    ap.add_argument("--width-scale", type=float, default=1.3,
                    help="point mode: point size relative to point spacing (bigger = more solid)")
    ap.add_argument("--flat", action="store_true",
                    help="unlit emissive material (flat colors like the figure); default: plain displayColor")
    ap.add_argument("--scale", type=float, default=100.0,
                    help="multiply all coordinates (default 100, so the wheel is easy to see in Omniverse)")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = "coolwarm" if symmetric else "turbo"
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.exit(main())








#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr
  * works from a surface mesh if the .vtp has one; if the file only holds points, it builds
    the wheel from dense sized points (--mode points) that read as a surface

What it writes
  /Wheel
    /Prototypes/Imp1/{blade,hub,shroud}   one passage each (meshes, vertex colors)
    /Prototypes/Imp2/{blade,hub,shroud}
    /Imp1/Sector_00 .. Sector_12          instanceable references, rotated about the axis
    /Imp2/Sector_00 .. Sector_12
    /Looks/FieldMat                       flat (unlit) material that shows the vertex colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        print(f"  no polygons: the file stores {lines.size // 3:,} edges; rebuilding triangles ...")
        tris = edges_to_triangles(lines.reshape(-1, 3)[:, 1:], mesh.n_points)
        if len(tris):
            return tris
    print(f"  no triangles or edges in {path}: cells={mesh.n_cells:,}, polygon-array={faces.size:,}, "
          f"line-array={lines.size:,}, vertex-array={np.asarray(mesh.verts).size:,}  -> treating as a point cloud")
    return None


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    tris = mesh_triangles(mesh, path)
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    return matplotlib.colormaps[cmap](t)[:, :3].astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, " + (f"{len(tris):,} triangles" if tris is not None else "no triangles"))

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")
    points_mode = tris is None or args.mode == "points"
    if tris is None and args.mode == "mesh":
        raise ValueError(f"{path}: --mode mesh needs triangles, but the file has none")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    masks = {s: data[s] > 0.5 for s in surfaces}
    union = np.zeros(len(pts), dtype=bool)
    for m in masks.values():
        union |= m
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    parts = []
    if points_mode:
        rng = np.random.default_rng(0)
        n_sel = int(union.sum())
        frac = min(1.0, args.target_points / max(n_sel, 1)) if args.target_points else 1.0
        keeps = []
        for s in surfaces:
            idx = np.flatnonzero(masks[s])
            if frac < 1.0:
                idx = np.sort(rng.choice(idx, size=max(1, int(len(idx) * frac)), replace=False))
            keeps.append((s, idx))
        n_keep = sum(len(i) for _, i in keeps)
        if "area" in data:
            total_area = float(data["area"][union].sum())
        else:
            total_area = float(np.sum(np.ptp(pts[union], axis=0) ** 2))
        width = float(args.width_scale * np.sqrt(total_area / max(n_keep, 1)))
        for s, idx in keeps:
            parts.append({"name": s, "pts": pts[idx], "tris": None, "width": width,
                          "fields": {k: a[idx] for k, a in fields.items()}})
        print(f"  point cloud, surfaces {surfaces}: {n_sel:,} -> {n_keep:,} points, point size {width:.4g}")
    else:
        raw = [(s,) + surface_triangles(tris, masks[s]) for s in surfaces]
        n_tri = sum(len(t) for _, _, t in raw)
        h = None
        if args.target_tris and n_tri > args.target_tris:
            area = sum(surface_area(pts[u], t) for _, u, t in raw)
            h = float(np.sqrt(2.0 * area / args.target_tris))
        for s, used, t in raw:
            p = pts[used]
            v = {k: arr[used] for k, arr in fields.items()}
            if h is not None:
                p, t, v = cluster_decimate(p, t, v, h)
            parts.append({"name": s, "pts": p, "tris": t, "fields": v})
        n_out = sum(len(p["tris"]) for p in parts)
        print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = make_material(stage, "/Wheel/Looks/FieldMat", flat=not args.lit)
    UsdGeom.Scope.Define(stage, "/Wheel/Prototypes")
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]

    all_pts = []
    for i, info in enumerate(infos, 1):
        proto = UsdGeom.Xform.Define(stage, f"/Wheel/Prototypes/Imp{i}")
        UsdGeom.Imageable(proto).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        UsdShade.MaterialBindingAPI.Apply(proto.GetPrim()).Bind(mat)
        for part in info["parts"]:
            p, t = part["pts"], part["tris"]
            all_pts.append(p)
            if t is None:      # point cloud: dense, sized points that read as a surface
                m = UsdGeom.Points.Define(stage, f"/Wheel/Prototypes/Imp{i}/{part['name']}")
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.full(len(p), part["width"], dtype=np.float32)))
            else:
                m = UsdGeom.Mesh.Define(stage, f"/Wheel/Prototypes/Imp{i}/{part['name']}")
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
                m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
                m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        for k in range(args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            UsdGeom.Imageable(sec).CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(proto.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    stage.GetRootLayer().Save()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--mode", default="auto", choices=["auto", "mesh", "points"],
                    help="auto = mesh if the file has triangles/edges, else point cloud")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="mesh mode: approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--target-points", type=int, default=500_000,
                    help="point mode: points kept per impeller file; 0 = keep all")
    ap.add_argument("--width-scale", type=float, default=1.3,
                    help="point mode: point size relative to point spacing (bigger = more solid)")
    ap.add_argument("--lit", action="store_true", help="lit surface instead of flat unlit colors")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = "coolwarm" if symmetric else "turbo"
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.exit(main())





#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr

What it writes
  /Wheel
    /Prototypes/Imp1/{blade,hub,shroud}   one passage each (meshes, vertex colors)
    /Prototypes/Imp2/{blade,hub,shroud}
    /Imp1/Sector_00 .. Sector_12          instanceable references, rotated about the axis
    /Imp2/Sector_00 .. Sector_12
    /Looks/FieldMat                       flat (unlit) material that shows the vertex colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def edges_to_triangles(edges, n, chunk=1_000_000):
    """Recover the triangles of a triangle mesh that is stored only as edges
    (e.g. a graph with each edge listed in both directions): every 3-cycle u<v<w
    with edges (u,v), (v,w), (u,w) is one triangle."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(e[:, 0] * n + e[:, 1])          # unique undirected edges, sorted
    src, dst = key // n, key % n
    start = np.searchsorted(src, np.arange(n + 1))  # edges leaving node i: start[i]..start[i+1]
    deg = np.diff(start)
    out = []
    for i0 in range(0, len(src), chunk):
        s, d = src[i0:i0 + chunk], dst[i0:i0 + chunk]
        cnt = deg[d]                                 # candidates w: higher neighbours of d
        total = int(cnt.sum())
        if total == 0:
            continue
        ei = np.repeat(np.arange(len(s)), cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = dst[start[d[ei]] + offs]
        k = s[ei] * n + w
        pos = np.minimum(np.searchsorted(key, k), len(key) - 1)
        ok = key[pos] == k
        out.append(np.stack([s[ei][ok], d[ei][ok], w[ok]], axis=1))
    if not out:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(out).astype(np.int32)


def mesh_triangles(mesh, path=""):
    """Triangles from whatever the PolyData holds: polygons, or edges only."""
    faces = np.asarray(mesh.faces)
    if faces.size:
        if faces.size % 4 != 0 or not (faces[::4] == 3).all():
            faces = np.asarray(mesh.triangulate().faces)
        return faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    lines = np.asarray(mesh.lines)
    if lines.size and lines.size % 3 == 0 and (lines[::3] == 2).all():
        print(f"  no polygons: the file stores {lines.size // 3:,} edges; rebuilding triangles ...")
        tris = edges_to_triangles(lines.reshape(-1, 3)[:, 1:], mesh.n_points)
        if len(tris):
            return tris
    raise ValueError(
        f"{path}: could not find any surface triangles. "
        f"cells={mesh.n_cells:,}, polygon-array size={faces.size:,}, line-array size={lines.size:,}, "
        f"vertex-array size={np.asarray(mesh.verts).size:,}. "
        "This file may be a pure point cloud: use vtp_to_usd.py (point cloud) instead.")


def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    tris = mesh_triangles(mesh, path)
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    return matplotlib.colormaps[cmap](t)[:, :3].astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, {len(tris):,} triangles")

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    # raw triangles per surface (before thinning)
    raw, union = [], np.zeros(len(pts), dtype=bool)
    for s in surfaces:
        mask = data[s] > 0.5
        union |= mask
        used, t = surface_triangles(tris, mask)
        raw.append((s, used, t))
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    # thinning size from the target triangle count
    n_tri = sum(len(t) for _, _, t in raw)
    h = None
    if args.target_tris and n_tri > args.target_tris:
        area = sum(surface_area(pts[u], t) for _, u, t in raw)
        h = float(np.sqrt(2.0 * area / args.target_tris))

    parts = []
    for s, used, t in raw:
        p = pts[used]
        v = {k: arr[used] for k, arr in fields.items()}
        if h is not None:
            p, t, v = cluster_decimate(p, t, v, h)
        parts.append({"name": s, "pts": p, "tris": t, "fields": v})
    n_out = sum(len(p["tris"]) for p in parts)
    print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = make_material(stage, "/Wheel/Looks/FieldMat", flat=not args.lit)
    UsdGeom.Scope.Define(stage, "/Wheel/Prototypes")
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]

    all_pts = []
    for i, info in enumerate(infos, 1):
        proto = UsdGeom.Xform.Define(stage, f"/Wheel/Prototypes/Imp{i}")
        UsdGeom.Imageable(proto).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        UsdShade.MaterialBindingAPI.Apply(proto.GetPrim()).Bind(mat)
        for part in info["parts"]:
            m = UsdGeom.Mesh.Define(stage, f"/Wheel/Prototypes/Imp{i}/{part['name']}")
            p, t = part["pts"], part["tris"]
            all_pts.append(p)
            m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
            m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
            m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
            m.CreateSubdivisionSchemeAttr("none")
            m.CreateDoubleSidedAttr(True)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        for k in range(args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            UsdGeom.Imageable(sec).CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(proto.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    stage.GetRootLayer().Save()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--lit", action="store_true", help="lit surface instead of flat unlit colors")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = "coolwarm" if symmetric else "turbo"
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.exit(main())






#!/usr/bin/env python3
"""
vtp_to_usd_wheel.py - Build the FULL 360-degree impeller wheel in USD from the two
passage files (impeller 01 + impeller 02), colored by a CFD / surrogate field.

Follows the team's 360_impeller.py conventions:
  * shaft axis = x, each passage repeated 13 times, 360/13 = 27.6923 deg apart
  * diff   = truth - pred                    ("p_minus_p_pred")
  * relerr = 100 * (truth - pred) / truth    ("p_rel_perc_error", in %)
  * speed  = sqrt(u^2 + v^2 + w^2)
  * colour limits = 0.5 / 99.5 percentiles, shared by truth and pred, and by BOTH impellers
  * turbo colormap for fields, a symmetric diverging map for diff / relerr

What it writes
  /Wheel
    /Prototypes/Imp1/{blade,hub,shroud}   one passage each (meshes, vertex colors)
    /Prototypes/Imp2/{blade,hub,shroud}
    /Imp1/Sector_00 .. Sector_12          instanceable references, rotated about the axis
    /Imp2/Sector_00 .. Sector_12
    /Looks/FieldMat                       flat (unlit) material that shows the vertex colors
    /Cameras/AxialCam                     orthographic, looking down the shaft (like the figure)
    /Cameras/ObliqueCam                   3/4 view for the 3D shots

Usage
  python vtp_to_usd_wheel.py imp1_flow_001.vtp imp2_flow_002.vtp
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show T --source diff
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --show p --source pred --clim 0.95 1.08
  python vtp_to_usd_wheel.py imp1.vtp imp2.vtp --target-tris 0        # no thinning (heavy!)
"""
import argparse
import os
import sys

import numpy as np

QUANTITIES = ["p", "T", "speed"]
SOURCES = ["truth", "pred", "diff", "relerr"]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def read_vtp(path):
    """-> points (N,3) float32, triangles (M,3) int32, dict of point arrays."""
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    faces = np.asarray(mesh.faces)
    if faces.size == 0 or faces.size % 4 != 0 or not (faces[::4] == 3).all():
        faces = np.asarray(mesh.triangulate().faces)
    if faces.size == 0:
        raise ValueError(f"{path}: no polygon faces found")
    tris = faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    return pts, tris, data


# --------------------------------------------------------------------------
# Fields (team conventions)
# --------------------------------------------------------------------------
def field_key(q, source):
    return {"truth": q, "pred": f"{q}_pred",
            "diff": f"{q}_minus_{q}_pred", "relerr": f"{q}_rel_perc_error"}[source]


def quantity_fields(data, q):
    if q == "speed":
        t = np.sqrt(sum(data[c].astype(np.float64) ** 2 for c in "uvw"))
        pr = np.sqrt(sum(data[c + "_pred"].astype(np.float64) ** 2 for c in "uvw"))
        thr = 1.0e-3
    else:
        t = data[q].astype(np.float64)
        pr = data[q + "_pred"].astype(np.float64)
        thr = float(np.finfo(np.float64).eps)
    diff = t - pr
    rel = np.zeros_like(diff)
    np.divide(100.0 * diff, t, out=rel, where=np.abs(t) > thr)
    f = {q: t, q + "_pred": pr, f"{q}_minus_{q}_pred": diff, f"{q}_rel_perc_error": rel}
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in f.items()}


def clim_from(values, symmetric, lo=0.5, hi=99.5):
    v = np.concatenate([x[np.isfinite(x)] for x in values])
    if symmetric:
        m = float(np.percentile(np.abs(v), hi))
        return -m, m
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


def colorize(values, vmin, vmax, cmap):
    import matplotlib

    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    return matplotlib.colormaps[cmap](t)[:, :3].astype(np.float32)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def surface_triangles(tris, mask):
    """Triangles whose 3 vertices are all in `mask`, with points re-indexed."""
    t = tris[mask[tris].all(axis=1)]
    used, inv = np.unique(t.ravel(), return_inverse=True)
    return used, inv.reshape(-1, 3).astype(np.int32)


def surface_area(pts, tris, chunk=2_000_000):
    total = 0.0
    for i in range(0, len(tris), chunk):
        t = tris[i:i + chunk]
        a = pts[t[:, 1]] - pts[t[:, 0]]
        b = pts[t[:, 2]] - pts[t[:, 0]]
        total += 0.5 * float(np.linalg.norm(np.cross(a, b), axis=1).sum())
    return total


def cluster_decimate(pts, tris, vals, h):
    """Vertex-clustering thinning: points in the same h-sized cell are merged
    (mean position / mean value); degenerate and duplicate triangles are dropped."""
    mn = pts.min(0)
    ijk = np.floor((pts - mn) / h).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    new_pts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=n) / cnt
                        for k in range(3)], axis=1).astype(np.float32)
    new_vals = {k: (np.bincount(inv, weights=v, minlength=n) / cnt).astype(np.float32)
                for k, v in vals.items()}
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if n < 2_000_000:  # drop duplicate triangles (hash fits in int64)
        s = np.sort(t, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True)
        t = t[np.sort(first)]
    return new_pts, t.astype(np.int32), new_vals


def sector_span(points, axis):
    """Angular extent (deg) of points around the shaft axis + radius range."""
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    ang = np.arctan2(points[:, b], points[:, a])
    center = np.angle(np.mean(np.exp(1j * ang)))
    d = np.angle(np.exp(1j * (ang - center)))
    r = np.hypot(points[:, a], points[:, b])
    return float(np.degrees(d.max() - d.min())), float(r.min()), float(r.max())


# --------------------------------------------------------------------------
# One file -> decimated parts (pure numpy)
# --------------------------------------------------------------------------
def process_file(path, args, reader=read_vtp):
    print(f"Reading {path} ...")
    pts, tris, data = reader(path)
    print(f"  {len(pts):,} points, {len(tris):,} triangles")

    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in data:
            raise KeyError(f"mask '{s}' not in {path}. Available: {sorted(data)}")

    want_q = QUANTITIES if args.store_fields else [args.show]
    fields = {}
    for q in want_q:
        fields.update(quantity_fields(data, q))
    key = field_key(args.show, args.source)

    # raw triangles per surface (before thinning)
    raw, union = [], np.zeros(len(pts), dtype=bool)
    for s in surfaces:
        mask = data[s] > 0.5
        union |= mask
        used, t = surface_triangles(tris, mask)
        raw.append((s, used, t))
    meta = {k: float(np.asarray(data[k]).ravel()[0])
            for k in ("mu_op", "phi_op", "mu_des", "phi_des") if k in data}

    # color-limit values from the full-resolution selected points
    if args.source in ("truth", "pred"):
        clim_vals = [fields[field_key(args.show, "truth")][union][::3],
                     fields[field_key(args.show, "pred")][union][::3]]
    else:
        clim_vals = [fields[key][union][::3]]

    # thinning size from the target triangle count
    n_tri = sum(len(t) for _, _, t in raw)
    h = None
    if args.target_tris and n_tri > args.target_tris:
        area = sum(surface_area(pts[u], t) for _, u, t in raw)
        h = float(np.sqrt(2.0 * area / args.target_tris))

    parts = []
    for s, used, t in raw:
        p = pts[used]
        v = {k: arr[used] for k, arr in fields.items()}
        if h is not None:
            p, t, v = cluster_decimate(p, t, v, h)
        parts.append({"name": s, "pts": p, "tris": t, "fields": v})
    n_out = sum(len(p["tris"]) for p in parts)
    print(f"  surfaces {surfaces}: {n_tri:,} -> {n_out:,} triangles")
    sample = pts[union][::4]
    del pts, tris, data
    return {"parts": parts, "meta": meta, "clim_vals": clim_vals, "sample": sample, "key": key}


# --------------------------------------------------------------------------
# USD writing
# --------------------------------------------------------------------------
def make_material(stage, path, flat):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    color_out = rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if flat:  # unlit look, like the figure: color comes out as emission
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def add_camera(stage, path, eye, target, up, ortho_width=None):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    if ortho_width:
        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        # USD orthographic apertures are in tenths of a scene unit
        cam.CreateHorizontalApertureAttr(float(ortho_width) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_width) * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(*map(float, up)))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())


def write_wheel(out, infos, args, clim, cmap):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Wheel")
    stage.SetDefaultPrim(root.GetPrim())
    for k, v in infos[0]["meta"].items():
        root.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Double).Set(v)
    root.GetPrim().CreateAttribute("shown", Sdf.ValueTypeNames.String).Set(infos[0]["key"])
    root.GetPrim().CreateAttribute("clim", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*clim))
    root.GetPrim().CreateAttribute("sectors", Sdf.ValueTypeNames.Int).Set(args.sectors)

    mat = make_material(stage, "/Wheel/Looks/FieldMat", flat=not args.lit)
    UsdGeom.Scope.Define(stage, "/Wheel/Prototypes")
    rot_op = {"x": "AddRotateXOp", "y": "AddRotateYOp", "z": "AddRotateZOp"}[args.axis]
    key = infos[0]["key"]

    all_pts = []
    for i, info in enumerate(infos, 1):
        proto = UsdGeom.Xform.Define(stage, f"/Wheel/Prototypes/Imp{i}")
        UsdGeom.Imageable(proto).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        UsdShade.MaterialBindingAPI.Apply(proto.GetPrim()).Bind(mat)
        for part in info["parts"]:
            m = UsdGeom.Mesh.Define(stage, f"/Wheel/Prototypes/Imp{i}/{part['name']}")
            p, t = part["pts"], part["tris"]
            all_pts.append(p)
            m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, dtype=np.float32)))
            m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, dtype=np.int32)))
            m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(t.ravel())))
            m.CreateSubdivisionSchemeAttr("none")
            m.CreateDoubleSidedAttr(True)
            m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))),
                                              Gf.Vec3f(*map(float, p.max(0)))]))
            colors = colorize(part["fields"][key], clim[0], clim[1], cmap)
            m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors)))
            if args.store_fields:
                api = UsdGeom.PrimvarsAPI(m)
                for name, arr in part["fields"].items():
                    pv = api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)))

        UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}")
        for k in range(args.sectors):
            sec = UsdGeom.Xform.Define(stage, f"/Wheel/Imp{i}/Sector_{k:02d}")
            getattr(sec, rot_op)().Set(k * 360.0 / args.sectors)
            UsdGeom.Imageable(sec).CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
            prim = sec.GetPrim()
            prim.GetReferences().AddInternalReference(proto.GetPath())
            prim.SetInstanceable(True)

    # cameras: axial (orthographic, like the figure) and oblique
    cloud = np.concatenate(all_pts)
    ai = {"x": 0, "y": 1, "z": 2}[args.axis]
    p1, p2 = (ai + 1) % 3, (ai + 2) % 3
    c = np.zeros(3)
    c[ai] = 0.5 * float(cloud[:, ai].min() + cloud[:, ai].max())
    R = float(np.hypot(cloud[:, p1], cloud[:, p2]).max())
    e = np.eye(3)
    UsdGeom.Scope.Define(stage, "/Wheel/Cameras")
    add_camera(stage, "/Wheel/Cameras/AxialCam", c + 3.0 * R * e[ai], c, e[p2], ortho_width=2.12 * R)
    add_camera(stage, "/Wheel/Cameras/ObliqueCam",
               c + R * (2.0 * e[ai] - 1.6 * e[p1] + 1.2 * e[p2]), c, e[p2])
    stage.GetRootLayer().Save()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None, reader=read_vtp):
    ap = argparse.ArgumentParser(description="Full 360 impeller wheel in USD from the passage .vtp files")
    ap.add_argument("vtp", nargs="+", help="impeller 01 and impeller 02 .vtp (1 or 2 files)")
    ap.add_argument("-o", "--out", help="output .usdc/.usda")
    ap.add_argument("--surfaces", default="blade,hub,shroud",
                    help="masks to keep (blade,hub,shroud,inlet,outlet,periodic)")
    ap.add_argument("--show", default="p", choices=QUANTITIES)
    ap.add_argument("--source", default="pred", choices=SOURCES,
                    help="truth (CFD), pred (surrogate), diff (truth-pred), relerr (%%)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="fixed color limits (use the same ones across runs to compare them)")
    ap.add_argument("--sectors", type=int, default=13)
    ap.add_argument("--axis", default="x", choices=["x", "y", "z"], help="shaft axis (team script: x)")
    ap.add_argument("--target-tris", type=int, default=1_500_000,
                    help="approx. triangles per impeller file after thinning; 0 = keep all")
    ap.add_argument("--lit", action="store_true", help="lit surface instead of flat unlit colors")
    ap.add_argument("--store-fields", action="store_true",
                    help="also store p/T/speed truth, pred, diff, relerr as primvars (bigger file)")
    args = ap.parse_args(argv)
    if len(args.vtp) > 2:
        ap.error("give at most two .vtp files (impeller 01 and 02)")

    out = args.out or f"wheel_{args.show}_{args.source}.usdc"
    infos = [process_file(p, args, reader) for p in args.vtp]

    # angular check: both passages together should span ~360/13 = 27.69 deg
    sample = np.concatenate([i["sample"] for i in infos])
    span, rmin, rmax = sector_span(sample, args.axis)
    print(f"Angular span of the file(s) around the {args.axis}-axis: {span:.2f} deg "
          f"(expected ~{360 / args.sectors:.2f}); radius {rmin:.3f} .. {rmax:.3f}")

    symmetric = args.source in ("diff", "relerr")
    cmap = "coolwarm" if symmetric else "turbo"
    clim = tuple(args.clim) if args.clim else clim_from(
        [v for i in infos for v in i["clim_vals"]], symmetric)
    print(f"Coloring by {infos[0]['key']} with {cmap}, limits {clim[0]:.4g} .. {clim[1]:.4g}")

    write_wheel(out, infos, args, clim, cmap)
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
