"""Low-wavenumber power of T9 states read one slab file at a time: the large-scale growth test.

For each state directory (initial conditions, a checkpoint generation or a snapshot) this reads
only the voxel occupancy and position offsets of every `t9_slab_NNNN.npz` (never the velocity
codes), rebuilds each particle's position on the position lattice, paints it with CIC onto an
n^3 mesh on JAX's default device, and bins |delta_k|^2 / W_CIC^2 in bins one fundamental mode
wide from k_f / 2 to --k-max. It holds one slab file and the mesh, never the state, so a
4096^3 state (~0.8 TB resident) runs on one GH200 node.

Ratios of these spectra between epochs of one realization cancel its sample variance; the
comparison with linear growth is left to the reader of the JSON.

    pixi run --frozen -e gpu python scripts/validation/lowk_growth.py \\
        --state z9:ICS_DIR --state z0:CKPT_GEN_DIR --n-mesh 1024 --k-max 0.4 --out lowk.json

Conventions: mesh points at x = c * cell (a phase convention; |delta_k|^2 is unaffected); the
lattice spacing must divide the mesh cell, so every CIC weight is an exact binary fraction;
P(k) = V |sum_x delta(x) e^{-ikx}|^2 / n^6, divided per mode by W^2 = prod_a sinc^4(k_a cell / 2),
shot noise V/N reported, not subtracted. Rows within a slab file are grouped by voxel in the
brick-major voxel order of `state._bucket_flat_brick_major`; the slab's occupancy array gives
the voxel boundaries.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import time
import zlib

import numpy as np
from _common import maxrss, write_json

from inexor.codec import LEVELS_PER_BUCKET, T9Layout
from inexor.icgen import read_manifest, slab_files


def _read_slab(path, d):
    """(occupancy int64, off uint8 (rows, 3)) of slab file `path`, crc-checked; the velocity
    codes are not read."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        occ, off = z["occupancy"], z["off"]
    if int(meta["bx"]) != d:
        raise ValueError(f"{path} holds slab {meta['bx']}, not {d}")
    for name, arr in (("occupancy", occ), ("off", off)):
        crc = zlib.crc32(np.ascontiguousarray(arr))
        if crc != meta["crc32"][name]:
            raise ValueError(f"{path}: {name} crc {crc} != {meta['crc32'][name]}")
    if len(off) != int(meta["n_rows"]) or int(occ.sum()) != len(off):
        raise ValueError(f"{path}: {len(off)} rows, occupancy sums to {int(occ.sum())}, "
                         f"meta says {meta['n_rows']}")
    return occ, off


def _voxel_tables(nb, per):
    """Per voxel of a slab, in file order: (x offset within the slab, global y, global z),
    int32. A slab's voxels are its bricks in (by, bz) order, each brick's voxels x-major."""
    j = np.arange(nb * nb * per**3, dtype=np.int64)
    brick, w = np.divmod(j, per**3)
    by, bz = np.divmod(brick, nb)
    wx, r = np.divmod(w, per * per)
    wy, wz = np.divmod(r, per)
    return (wx.astype(np.int32), (by * per + wy).astype(np.int32),
            (bz * per + wz).astype(np.int32))


def measure_state(label, workdir, n_mesh, k_max, jax, jnp, chunk_rows=1 << 24):
    man = read_manifest(workdir)
    t9 = T9Layout(float(man["box_size"]), int(man["n_part"]), int(man["bucket_cells"]))
    nb = int(man["bricks_per_side"])
    per = t9.n_buckets_side // nb
    files = slab_files(man, workdir)
    n_levels = t9.n_buckets_side * LEVELS_PER_BUCKET
    if n_levels % n_mesh:
        raise SystemExit(f"the mesh ({n_mesh}) must divide the position lattice ({n_levels})")
    s = n_levels // n_mesh                     # lattice points per mesh cell
    box = float(man["box_size"])
    n_part = int(man["n_particles"])
    wx_t, wy_t, wz_t = (jnp.asarray(a) for a in _voxel_tables(nb, per))
    print(f"== {label}: {workdir}, {n_part:,} particles in {box} Mpc/h, {nb} slabs, "
          f"mesh {n_mesh}^3 ({s} lattice points per cell)", flush=True)

    @jax.jit
    def paint(mesh, cum, off, r0, n_rows, x0, wx_t, wy_t, wz_t):
        rows = r0 + jnp.arange(chunk_rows, dtype=jnp.int64)
        valid = rows < n_rows
        vox = jnp.searchsorted(cum, jnp.where(valid, rows, 0), side="right")
        lat = (jnp.stack([x0 + wx_t[vox], wy_t[vox], wz_t[vox]], axis=1)
               * LEVELS_PER_BUCKET + off.astype(jnp.int32))
        c0 = lat // s
        f = (lat - c0 * s).astype(jnp.float64) / s
        wt = valid.astype(jnp.float64)
        for dx in (0, 1):
            wxx = f[:, 0] if dx else 1.0 - f[:, 0]
            for dy in (0, 1):
                wyy = f[:, 1] if dy else 1.0 - f[:, 1]
                for dz in (0, 1):
                    wzz = f[:, 2] if dz else 1.0 - f[:, 2]
                    idx = (((c0[:, 0] + dx) % n_mesh) * n_mesh
                           + (c0[:, 1] + dy) % n_mesh) * n_mesh + (c0[:, 2] + dz) % n_mesh
                    mesh = mesh.at[idx].add(wt * wxx * wyy * wzz)
        return mesh

    mesh = jnp.zeros(n_mesh**3, jnp.float64)
    n_seen, t_wait, t_paint, nbytes = 0, 0.0, 0.0, 0
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        fut = ex.submit(_read_slab, os.path.join(workdir, files[0]), 0)
        for d in range(nb):
            tw = time.perf_counter()
            occ, off = fut.result()
            t_wait += time.perf_counter() - tw
            if d + 1 < nb:
                fut = ex.submit(_read_slab, os.path.join(workdir, files[d + 1]), d + 1)
            if occ.size != nb * nb * per**3:
                raise ValueError(f"{files[d]}: {occ.size} voxels, expected {nb * nb * per**3}")
            nbytes += occ.nbytes + off.nbytes
            tp = time.perf_counter()
            n_rows = len(off)
            cum = jnp.cumsum(jnp.asarray(occ))
            for r0 in range(0, n_rows, chunk_rows):
                blk = off[r0:r0 + chunk_rows]
                if len(blk) < chunk_rows:
                    blk = np.concatenate([blk, np.zeros((chunk_rows - len(blk), 3), np.uint8)])
                mesh = paint(mesh, cum, jnp.asarray(blk), jnp.int64(r0), jnp.int64(n_rows),
                             jnp.int32(d * per), wx_t, wy_t, wz_t)
            mesh.block_until_ready()
            t_paint += time.perf_counter() - tp
            n_seen += n_rows
            del occ, off, cum
            if d % 16 == 15 or d == nb - 1:
                el = time.perf_counter() - t0
                print(f"  slab {d + 1}/{nb}: {n_seen:,} particles, {el:.0f} s "
                      f"(waiting on reads {t_wait:.0f} s, painting {t_paint:.0f} s), "
                      f"{nbytes / 1e9 / el:.2f} GB/s read", flush=True)
    if n_seen != n_part:
        raise ValueError(f"{label}: painted {n_seen:,} particles, the manifest has {n_part:,}")
    total = float(mesh.sum())
    if abs(total - n_part) > 1e-6 * n_part:
        raise ValueError(f"{label}: mesh mass {total:.6e} != {n_part:,} particles")

    mean = n_part / n_mesh**3
    fk = jnp.fft.rfftn((mesh / mean - 1.0).reshape(n_mesh, n_mesh, n_mesh))
    del mesh
    kf = 2 * np.pi / box
    cell = box / n_mesh
    m = int(np.ceil(k_max / kf)) + 1
    if 2 * m >= n_mesh:
        raise SystemExit(f"--k-max {k_max} reaches the mesh's Nyquist region; use a finer mesh")
    ii = np.r_[0:m + 1, n_mesh - m:n_mesh]
    sub = np.asarray(fk[ii][:, ii][:, :, :m + 1])
    del fk
    q = np.r_[0:m + 1, -m:0].astype(np.float64)
    kx, ky, kz = (q * kf)[:, None, None], (q * kf)[None, :, None], (np.arange(m + 1) * kf)[None, None, :]
    kk = np.sqrt(kx**2 + ky**2 + kz**2)

    def sinc(x):
        return np.sinc(x / np.pi)

    w2 = (sinc(kx * cell / 2) * sinc(ky * cell / 2) * sinc(kz * cell / 2)) ** 4
    pk = box**3 * np.abs(sub) ** 2 / float(n_mesh) ** 6 / w2
    herm = np.where(np.arange(m + 1) == 0, 1.0, 2.0)[None, None, :] * np.ones_like(kk)
    edges = kf * (0.5 + np.arange(int(np.floor(k_max / kf - 0.5)) + 1))
    b = np.digitize(kk, edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    nbin = len(edges) - 1

    def bsum(a):
        return np.bincount(b[ok], weights=(a * herm)[ok], minlength=nbin)[:nbin]

    cnt = bsum(np.ones_like(kk))
    prov = man.get("provenance") or {}
    # a checkpoint or snapshot records its step and scale factor; ICs their a_init
    res = dict(label=label, workdir=os.path.abspath(workdir), step=prov.get("step"),
               a=prov.get("a", man.get("a_init")), n_particles=n_part, box=box,
               n_mesh=n_mesh, k_edges=edges.tolist(),
               k_mean=(bsum(kk) / cnt).tolist(), n_modes=cnt.tolist(),
               pk=(bsum(pk) / cnt).tolist(), shot_noise=box**3 / n_part,
               bytes_read=nbytes, wall_s=time.perf_counter() - t0, wait_s=t_wait,
               paint_s=t_paint)
    print(f"  {nbin} bins from k = {edges[0]:.5f} to {edges[-1]:.5f}; wall {res['wall_s']:.0f} s",
          flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--state", action="append", required=True, metavar="LABEL:DIR",
                    help="a T9 slab directory and its label; repeat for each epoch")
    ap.add_argument("--n-mesh", type=int, default=1024)
    ap.add_argument("--k-max", type=float, default=0.4, help="h/Mpc")
    ap.add_argument("--chunk-rows", type=int, default=1 << 24,
                    help="rows painted per compiled call (fixed shape; the last is padded)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    print(f"backend {jax.devices()[0].platform}: {jax.devices()}", flush=True)
    states = []
    for spec in args.state:
        label, sep, d = spec.partition(":")
        if not sep or not label or not d:
            raise SystemExit(f"--state {spec!r} is not LABEL:DIR")
        states.append((label, d))
    out = dict(n_mesh=args.n_mesh, k_max=args.k_max, states=[])
    for label, d in states:
        out["states"].append(measure_state(label, d, args.n_mesh, args.k_max, jax, jnp,
                                            args.chunk_rows))
        write_json(args.out, out)   # after every state, so a later failure keeps the earlier
    print(f"peak RSS {maxrss() / 1e9:.1f} GB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
