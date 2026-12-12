"""TO-like versions of an exact part: the chain a density-based TO result goes through before it is an STL.

  1. Element densities: the part's volume fraction in each element of a grid of size e (supersampled 3^3).
  2. Density filter: a Gaussian of sigma x e, normalized within the domain (a TO filter does not erode the part
     where it meets the domain boundary), densities outside the domain 0.
  3. Isosurface at level iso (marching cubes): iso < 0.5 grows the part, iso > 0.5 shrinks it. iso='volume':
     the level at which the surface encloses the part's volume inside the domain (bisection on the level), as a
     TO result meets its volume constraint; the filter at a fixed level 0.5 thins slender members (a rod of 3.5
     elements across lost 15-30 % of its volume at sigma 0.5-0.8).
  4. Taubin smoothing (taubin iterations), as TO exports do.
  5. Density noise: a random field smoothed over one element, std `noise` in density units, added after the
     filter (TO densities vary at the element scale; independent vertex noise folds the surface, which a TO
     export does not). mirror_noise=True: when the element densities are mirror symmetric about a mid-plane of
     the domain's box (the grid is symmetric about it), the noise field is made symmetric too, as a TO of a
     symmetric problem gives a symmetric result; random noise on slender members otherwise breaks the voxel mirror
     tests (rod frame, 6 elements across a rod: mirror overlap 0.97 without noise, 0.93 at noise 0.05, 0.87 at 0.1).
  6. Debris: islands (small balls outside the part, each debris x the part volume) and pinholes (small voids
     inside thick regions), n_debris of each.

The element grid fills the domain's box exactly (per-axis sizes near e). The element size is set from the part's
thinnest member: e = t_min / per_t (per_t elements across it; a TO
filter does not leave members thinner than about two elements), or with n_across from the domain: e = the longest side
of the domain's box / n_across (to2cad.to.target estimates e with n_across = 100). t_min: see thinnest().

  to_like(dom_tris, part_tris, per_t=3, sigma=0.8, iso=0.5, taubin=10, noise=0.1, n_debris=0, debris=1e-3, seed=0)
  -> triangles (n, 3, 3) in the part's coordinates, and info (element size, t_min, faces, iso used, target volume).
"""
import math, os, sys
import numpy as np
from scipy import ndimage as ndi

from to2cad.to import analyze


def thinnest(dom, part, res=250):
    """25th percentile of the medial thickness 2 r of the part (fine grid; ridge points at least 2 voxels deep:
    points next to the surface are spurious)."""
    p = np.vstack([dom.reshape(-1, 3), part.reshape(-1, 3)])
    lo, hi = p.min(0), p.max(0)
    h = np.linalg.norm(hi - lo) / res
    lo = lo - 2 * h
    shape = tuple(int(x) for x in np.ceil((hi + 2 * h - lo) / h))
    V, _ = analyze.voxelize(part, lo, shape, h)
    DT = ndi.distance_transform_edt(np.pad(V, 1))[1:-1, 1:-1, 1:-1]
    ridge = V & (DT >= ndi.maximum_filter(DT, 3) - 0.5) & (DT >= 2.0)
    return float(np.percentile(2 * DT[ridge] * h, 25))


def to_like(dom, part, per_t=3.0, sigma=0.8, iso=0.5, taubin=10, noise=0.1, n_debris=0, debris=1e-3, seed=0,
            t_min=None, mirror_noise=True, n_across=None):
    import trimesh
    from skimage.measure import marching_cubes
    rng = np.random.default_rng(seed)
    t_min = t_min or thinnest(dom, part)
    dlo, dhi = dom.reshape(-1, 3).min(0), dom.reshape(-1, 3).max(0)
    # element size: n_across elements across the domain box's longest side, else per_t across the thinnest member
    e0 = float(np.max(dhi - dlo)) / n_across if n_across else t_min / per_t
    # the element grid fills the domain's box exactly (a TO mesh fills its domain): per-axis element size
    ne = np.maximum(np.round((dhi - dlo) / e0).astype(int), 1)
    ev = (dhi - dlo) / ne
    P = 3                                                       # pad elements outside the domain's box
    lo = dlo - P * ev
    shape = tuple(int(x) for x in ne + 2 * P)
    e = float(np.mean(ev))
    # 1. element densities (3^3 supersampling) and the domain's elements, in element units
    s = 3
    fine = tuple(n * s for n in shape)
    Vf, _ = analyze.voxelize((part - lo) / ev, np.zeros(3), fine, 1.0 / s)
    Df, _ = analyze.voxelize((dom - lo) / ev, np.zeros(3), fine, 1.0 / s)
    rho = Vf.reshape(shape[0], s, shape[1], s, shape[2], s).mean((1, 3, 5))
    Dm = Df.reshape(shape[0], s, shape[1], s, shape[2], s).mean((1, 3, 5)) >= 0.5
    # 6b. pinholes: small voids in thick regions (before the filter, as a TO would leave them)
    vol = float(Vf.sum()) * float(np.prod(ev)) / s ** 3
    if n_debris:
        DT = ndi.distance_transform_edt(rho >= 0.5)
        cand = np.argwhere(DT >= 3)
        rb = max(1.0, (debris * vol * 3 / (4 * math.pi)) ** (1 / 3) / e)
        g = np.indices(shape).reshape(3, -1).T
        for c in cand[rng.choice(len(cand), min(n_debris, len(cand)), replace=False)] if len(cand) else []:
            m = (np.sum((g - c) ** 2, 1) <= rb * rb).reshape(shape)
            rho[m] = 0.0
    # 2. density filter, normalized within the domain
    D = Dm.astype(float)
    num = ndi.gaussian_filter(rho * D, sigma)
    den = ndi.gaussian_filter(D, sigma)
    rf = np.where(Dm, num / np.maximum(den, 1e-9), 0.0)
    # 6a. islands: small balls in the domain, away from the part
    if n_debris:
        far = Dm & (ndi.distance_transform_edt(rf < 0.5) >= 4)
        cand = np.argwhere(far)
        rb = max(1.2, (debris * vol * 3 / (4 * math.pi)) ** (1 / 3) / e)
        g = np.indices(shape).reshape(3, -1).T
        for c in cand[rng.choice(len(cand), min(n_debris, len(cand)), replace=False)] if len(cand) else []:
            d2 = np.sum((g - c) ** 2, 1).reshape(shape)
            rf = np.maximum(rf, np.clip(1.0 - np.sqrt(d2) / (2 * rb), 0, 1) * Dm)
    # 5. density noise: a random field smoothed over one element, std `noise` (in density units), in the domain
    # symmetric densities: within 1 % of the material (the supersampled voxels differ by a sub-voxel at places)
    mirrors = [ax for ax in range(3) if np.abs(rho - np.flip(rho, ax)).sum() <= 0.01 * rho.sum()
               and (Dm == np.flip(Dm, ax)).all()] if mirror_noise else []
    if noise:
        z = ndi.gaussian_filter(rng.normal(0, 1, shape), 1.0)
        for ax in mirrors:
            z = 0.5 * (z + np.flip(z, ax))
        rf = np.where(Dm, np.clip(rf + noise * z / max(z.std(), 1e-9), 0, 1), 0.0)
    # 3. isosurface (iso='volume': bisection on the level, the volume measured after the smoothing)
    rf = np.pad(rf, 1)
    target = float((Vf.reshape(shape[0], s, shape[1], s, shape[2], s) & Df.reshape(shape[0], s, shape[1], s,
                    shape[2], s)).sum()) * float(np.prod(ev)) / s ** 3

    def surface(level):
        v, f, _, _ = marching_cubes(rf, level, spacing=tuple(ev))
        v = v + lo - 0.5 * ev             # padded index j: element j - 1, centred at lo + (j - 1/2) e
        m = trimesh.Trimesh(v, f, process=True)
        # 4. Taubin smoothing
        if taubin:
            trimesh.smoothing.filter_taubin(m, iterations=taubin)
        trimesh.repair.fix_normals(m)
        return m

    if iso == 'volume':
        a, b = 0.2, 0.8                   # the enclosed volume falls as the level rises
        for _ in range(12):
            level = 0.5 * (a + b)
            m = surface(level)
            a, b = (level, b) if m.volume > target else (a, level)
        iso = 0.5 * (a + b)
    m = surface(iso)
    return m.vertices[m.faces], dict(element=e, t_min=t_min, faces=len(m.faces), iso=float(iso), mirrors=mirrors,
                                     volume=float(m.volume), target=target)
