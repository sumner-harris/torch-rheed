"""Standalone bulk and surface simulation engine for torch_rheed."""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path

import numpy as np
import torch

from .asf import asfparam
from .inputs import load_bulk_input, load_surface_input
from .models import (
    BulkDomain,
    BulkInput,
    BulkSimulation,
    RockingCurveBatchResult,
    RockingCurvePairBatchResult,
    RockingCurveResult,
    ScreenImageConfig,
    SurfaceInput,
)
from .screen import DEFAULT_SCREEN_IMAGE_CONFIG, render_screen_stack


torch.set_default_dtype(torch.float64)


SURFACE_SOLVERS = ("sp6", "multislice")

# Sixth-order, 11-stage symmetric BAB splitting method SRKN^b_11 from
# Blanes and Moan (2002), as used by Kudo, Yamamoto, and Hoshi (2024).
_SP6_BAB = (
    0.0414649985182624,
    0.123229775946271,
    0.198128671918067,
    0.290553797799558,
    -0.0400061921041533,
    -0.127049212625417,
    0.0752539843015807,
    -0.246331761062075,
    -0.0115113874206879,
    0.357208872795928,
    0.2366699247869311,
    0.20477705429147,
    0.2366699247869311,
    0.357208872795928,
    -0.0115113874206879,
    -0.246331761062075,
    0.0752539843015807,
    -0.127049212625417,
    -0.0400061921041533,
    0.290553797799558,
    0.198128671918067,
    0.123229775946271,
    0.0414649985182624,
)
_SP6_STAGES = 11


def _resolve_device(device: str | torch.device | None) -> torch.device:
    """Normalize the requested execution device for solver entrypoints."""

    if device is None:
        return torch.device("cpu")

    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False on this machine")
    return resolved


def _scan_range(azi_deg: float, azf_deg: float, daz_deg: float, gi_deg: float, gf_deg: float, dg_deg: float) -> tuple[float, float, int, float, float, int]:
    """Convert the angular scan definition to radians and discrete counts."""

    rad = math.pi / 180.0
    if abs(daz_deg) < 1e-4:
        naz = 1
    else:
        naz = max(int((azf_deg - azi_deg) / daz_deg + 0.1) + 1, 1)

    if abs(dg_deg) < 1e-4:
        ng = 1
    else:
        ng = max(int((gf_deg - gi_deg) / dg_deg + 0.1) + 1, 1)

    return azi_deg * rad, daz_deg * rad, naz, gi_deg * rad, dg_deg * rad, ng


def _build_scan_vectors(
    *,
    naz: int,
    ng: int,
    azi_rad: float,
    daz_rad: float,
    gi_rad: float,
    dg_rad: float,
    rdom_rad: float,
    wn: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct the scan-dependent beam-projection vectors in loop order."""

    # Screen rendering currently requires ``naz == 1`` and expects the shared
    # scan axis to be the glancing-angle grid, even for a single-point run.
    if naz == 1 or ng > naz:
        az_values = torch.arange(naz, dtype=torch.float64, device=device) * daz_rad + (azi_rad + rdom_rad)
        ga_values = torch.arange(ng, dtype=torch.float64, device=device) * dg_rad + gi_rad
        az_grid = az_values[:, None].expand(naz, ng)
        ga_grid = ga_values[None, :].expand(naz, ng)
        angle_deg = ga_grid.reshape(-1) * (180.0 / math.pi)
    else:
        ga_values = torch.arange(ng, dtype=torch.float64, device=device) * dg_rad + gi_rad
        az_values = torch.arange(naz, dtype=torch.float64, device=device) * daz_rad + (azi_rad + rdom_rad)
        ga_grid = ga_values[:, None].expand(ng, naz)
        az_grid = az_values[None, :].expand(ng, naz)
        angle_deg = az_grid.reshape(-1) * (180.0 / math.pi)

    cga = torch.cos(ga_grid.reshape(-1))
    sga = torch.sin(ga_grid.reshape(-1))
    caz = torch.cos(az_grid.reshape(-1))
    saz = torch.sin(az_grid.reshape(-1))
    wnsga2 = (wn * sga * sga).contiguous()
    wnx = (wn * cga * caz).contiguous()
    wny = (wn * cga * saz).contiguous()
    return angle_deg.contiguous(), wnsga2, torch.stack((wnx, wny), dim=1)


def _complex_sqrt_from_sval(sval: torch.Tensor) -> torch.Tensor:
    """Return the physical square-root branch for propagating or evanescent beams."""

    real_part = torch.sqrt(torch.clamp(sval, min=0.0))
    imag_part = torch.sqrt(torch.clamp(-sval, min=0.0))
    return torch.complex(real_part, imag_part)


def _surface_parameter_signature(surface: SurfaceInput) -> tuple[object, ...]:
    """Return the batch-compatibility signature for one surface parameter block."""

    return (
        surface.nelms,
        tuple(surface.iz),
        tuple(surface.da1),
        tuple(surface.sap),
        tuple(surface.bh),
        tuple(surface.bk),
        tuple(surface.bz),
    )


def _bulk_input_signature(bulk: BulkInput) -> tuple[object, ...]:
    """Return a hashable signature for one parsed bulk input."""

    return (
        bulk.nh,
        bulk.nk,
        bulk.ndom,
        tuple(bulk.nb),
        tuple(bulk.rdom_deg),
        tuple(bulk.ih),
        tuple(bulk.ik),
        bulk.be,
        bulk.azi_deg,
        bulk.azf_deg,
        bulk.daz_deg,
        bulk.gi_deg,
        bulk.gf_deg,
        bulk.dg_deg,
        bulk.dz_input,
        bulk.ml,
        bulk.nelm,
        tuple(bulk.iz),
        tuple(bulk.da1),
        tuple(bulk.sap),
        tuple(bulk.bh),
        tuple(bulk.bk),
        tuple(bulk.bz),
        bulk.nsg,
        bulk.aa,
        bulk.bb,
        bulk.gam_deg,
        bulk.cc,
        bulk.dx,
        bulk.dy,
        bulk.natm,
        tuple(bulk.ielm),
        tuple(bulk.ocr),
        tuple(bulk.x),
        tuple(bulk.y),
        tuple(bulk.z),
    )


def _require_supported_geometry(nsg: int, label: str) -> None:
    if nsg not in (0, 1):
        raise NotImplementedError(
            f"torch_rheed currently supports only p1 symmetry for the {label} layer; got nsg={nsg}"
        )


def _reduce01(x: float) -> float:
    return x - math.floor(x + 1e-4)


def _strfac_p1(
    nv: int,
    ma: int,
    mb: int,
    na: int,
    nb: int,
    gh: torch.Tensor,
    gk: torch.Tensor,
    x: float,
    y: float,
    dx: float,
    dy: float,
) -> torch.Tensor:
    """Evaluate the p1 structure factor contribution for one atom."""

    s = float(ma * nb - mb * na)
    xs = _reduce01((nb * x - na * y) / s)
    ys = _reduce01((ma * y - mb * x) / s)
    xb = ma * xs + na * ys
    yb = mb * xs + nb * ys
    gr = gh[:nv] * (dx + xb) + gk[:nv] * (dy + yb)
    return torch.cos(gr).to(torch.complex128) + 1j * torch.sin(gr).to(torch.complex128)


def _prepare_atomic_factor_tables(
    iz: list[int],
    da1: list[float],
    bz: list[float],
    be: float,
    aa: float,
    bb: float,
    gam_rad: float,
    device: torch.device,
) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute energy-corrected atomic-scattering-factor tables."""

    nelm = len(iz)
    a_all = torch.empty((4, nelm), dtype=torch.float64, device=device)
    b_all = torch.empty((4, nelm), dtype=torch.float64, device=device)
    c_all = torch.empty((4, nelm), dtype=torch.float64, device=device)

    c2m = 511.001
    ek = 0.262466
    wn = math.sqrt(1e3 * be * ek * (1.0 + 0.5 * be / c2m))
    rel = (1.0 + be / c2m) * 4.0 * math.pi / (aa * bb * math.sin(gam_rad))

    for i, iz_i in enumerate(iz):
        a, b = asfparam(iz_i, device=device)
        if iz_i > 0:
            a = a.clone()
            a[0] = a[0] - da1[i]
        else:
            a = a * da1[i]

        scale = torch.sqrt(torch.tensor(4.0 * math.pi, dtype=torch.float64, device=device) / (b + bz[i])) * rel
        a_all[:, i] = a * scale
        c_all[:, i] = b / (16.0 * math.pi * math.pi)
        b_all[:, i] = 4.0 * math.pi * math.pi / (b + bz[i])

    return wn, a_all, b_all, c_all


def _asfcef(
    igh: list[int],
    igk: list[int],
    bh: list[float],
    bk: list[float],
    ghx: float,
    ghy: float,
    gky: float,
    a_all: torch.Tensor,
    b_all: torch.Tensor,
    c_all: torch.Tensor,
) -> torch.Tensor:
    """Compute beam-dependent atomic-scattering-factor coefficients."""

    pi2 = 2.0 * math.pi
    uf = 70.0
    device = a_all.device

    igh_tensor = torch.tensor(igh, dtype=torch.float64, device=device).unsqueeze(1)
    igk_tensor = torch.tensor(igk, dtype=torch.float64, device=device).unsqueeze(1)
    bh_tensor = torch.tensor(bh, dtype=torch.float64, device=device).unsqueeze(0)
    bk_tensor = torch.tensor(bk, dtype=torch.float64, device=device).unsqueeze(0)

    xh = ghx * igh_tensor
    yh = ghy * igh_tensor
    yk = gky * igk_tensor
    s = xh.square() + (yh + yk).square()

    uh = torch.sqrt(bh_tensor * 0.5) / pi2
    uk = torch.sqrt(bk_tensor * 0.5) / pi2
    xi = uh * xh
    yi = uh * yh + uk * yk
    si = 0.5 * (xi.square() + yi.square())

    ex = c_all.transpose(0, 1).unsqueeze(0) * s.unsqueeze(-1) + si.unsqueeze(-1)
    asf = a_all.transpose(0, 1).unsqueeze(0) * torch.exp(-ex)
    asf = torch.where(ex > uf, torch.zeros_like(asf), asf)
    return asf.permute(0, 2, 1).contiguous()


# Upper bound on elements per (nv, atom-chunk) array in _scpot (2**24 complex128 = 256 MiB).
_SCPOT_CHUNK_ELEMENTS = 2**24


def _scpot(
    nv_use: int,
    ns: int,
    ielm: list[int],
    ocr: list[float],
    x: list[float],
    y: list[float],
    z: list[float],
    zo: float,
    dz: float,
    sap: list[float],
    nsg: int,
    ma: int,
    mb: int,
    na: int,
    nb: int,
    gh: torch.Tensor,
    gk: torch.Tensor,
    dx: float,
    dy: float,
    asf: torch.Tensor,
    b_all: torch.Tensor,
    v: torch.Tensor,
    vi: torch.Tensor,
    *,
    negpos: int = -1,
    iclr: int = 1,
    sample_z: torch.Tensor | None = None,
) -> None:
    """Accumulate the scattering potential for one layer stack."""

    _require_supported_geometry(nsg, "bulk" if ma == 1 and mb == 0 and na == 0 and nb == 1 else "surface")
    natm = len(ielm)
    if natm == 0 or ns == 0:
        return

    if iclr == 1:
        v[:, :] = 0.0j
        vi[:, :] = 0.0j

    uf = 70.0
    rmesh = 1.0 / abs(ma * nb - mb * na)
    device = gh.device
    atom_x = torch.tensor(x, dtype=torch.float64, device=device)
    atom_y = torch.tensor(y, dtype=torch.float64, device=device)
    atom_z = torch.tensor(z, dtype=torch.float64, device=device)
    atom_ielm = torch.tensor(ielm, dtype=torch.long, device=device) - 1
    atom_ocr = torch.tensor(ocr, dtype=torch.float64, device=device) * rmesh
    sap_tensor = torch.tensor(sap, dtype=torch.float64, device=device)

    s = float(ma * nb - mb * na)
    xs = (nb * atom_x - na * atom_y) / s
    xs = xs - torch.floor(xs + 1e-4)
    ys = (ma * atom_y - mb * atom_x) / s
    ys = ys - torch.floor(ys + 1e-4)
    xb = ma * xs + na * ys
    yb = mb * xs + nb * ys

    if sample_z is None:
        layer_z = dz * 0.5 + zo + dz * torch.arange(ns, dtype=torch.float64, device=device)
    else:
        if sample_z.ndim != 1 or sample_z.numel() != ns:
            raise ValueError(f"sample_z must contain exactly ns={ns} positions")
        layer_z = sample_z.to(dtype=torch.float64, device=device) + zo
    positive_sap = torch.clamp(sap_tensor[atom_ielm], min=0.0)
    abs_sap = torch.abs(sap_tensor[atom_ielm])
    gh_use = gh[:nv_use].unsqueeze(1)
    gk_use = gk[:nv_use].unsqueeze(1)

    # The atom sum is a matrix product, (nv, natm) @ (natm, ns) -> (nv, ns), done over
    # chunks of atoms so the (nv, natm) structure-factor arrays never exist in full.
    # For large surface supercells both nv and natm grow with patch size.
    chunk = max(1, _SCPOT_CHUNK_ELEMENTS // max(nv_use, ns, 1))
    for start in range(0, natm, chunk):
        sl = slice(start, min(start + chunk, natm))
        ielm_c = atom_ielm[sl]
        gr = gh_use * (dx + xb[sl]).unsqueeze(0) + gk_use * (dy + yb[sl]).unsqueeze(0)
        st = torch.complex(torch.cos(gr), torch.sin(gr))
        z2 = (layer_z.unsqueeze(1) - atom_z[sl].unsqueeze(0)).square()
        vi_scale = positive_sap[sl].unsqueeze(0).expand(nv_use, -1).clone()
        vi_scale[0, :] = abs_sap[sl]
        ocr_c = atom_ocr[sl].unsqueeze(0)
        for term in range(4):
            ex = b_all[term, ielm_c].unsqueeze(0) * z2
            exv = torch.where(ex < uf, torch.exp(-ex) * ocr_c, torch.zeros_like(ex))
            weighted_st = torch.index_select(asf[:nv_use, term, :], 1, ielm_c) * st
            exv_t = exv.to(weighted_st.dtype).transpose(0, 1)
            v[:nv_use, :] += weighted_st @ exv_t
            vi[:nv_use, :] += 1j * (weighted_st.mul(vi_scale) @ exv_t)

    if iclr == -1 and negpos > 0:
        v[:, :] = -v


def _blkibg(nb: int, nh: int, nk: int, ih: list[int], ik: list[int]) -> tuple[list[int], list[int]]:
    """Group bulk beams that interact through the same modulo class."""

    if nh == 1 and nk == 1:
        return list(range(nb)), [nb]

    jorg: list[int] = []
    nbg: list[int] = []
    done = [False] * nb
    init = 0
    while True:
        group = [init]
        done[init] = True
        ih0 = ih[init]
        ik0 = ik[init]
        next_init: int | None = None
        for i in range(init + 1, nb):
            if done[i]:
                continue
            if (ih[i] - ih0) % nh == 0 and (ik[i] - ik0) % nk == 0:
                done[i] = True
                group.append(i)
            elif next_init is None:
                next_init = i
        jorg.extend(group)
        nbg.append(len(group))
        if len(jorg) >= nb:
            break
        if next_init is None:
            raise RuntimeError("failed to choose next beam group in bulk interaction partition")
        init = next_init
    return jorg, nbg


def _blkghk(nb: int, jorg: list[int], nbg: list[int], ih: list[int], ik: list[int]) -> tuple[int, list[int], list[int], list[list[int]]]:
    """Build the bulk beam-difference lookup table."""

    nbgm = max(nbg)
    nvm = 1 + sum(count * (count - 1) // 2 for count in nbg)
    igh = [0]
    igk = [0]
    iv = [[0 for _ in range(nb)] for _ in range(nbgm)]
    ibas = 0
    for group_size in nbg:
        iend = ibas + group_size
        for k in range(ibas, iend - 1):
            for l in range(k + 1, iend):
                ih0 = ih[jorg[l]] - ih[jorg[k]]
                ik0 = ik[jorg[l]] - ik[jorg[k]]
                found = False
                for m in range(1, len(igh)):
                    if ih0 == igh[m] and ik0 == igk[m]:
                        iv[l - ibas][k] = m
                        found = True
                        break
                if not found:
                    if len(igh) >= nvm:
                        raise ValueError(f"bulk beam-difference table overflow: {len(igh)} >= {nvm}")
                    igh.append(ih0)
                    igk.append(ik0)
                    iv[l - ibas][k] = len(igh) - 1
        ibas = iend
    return len(igh), igh, igk, iv


def _srfghk_loop(nb: int, ih: list[int], ik: list[int], igh_seed: list[int], igk_seed: list[int]) -> tuple[int, list[int], list[int], list[list[int]]]:
    """Reference beam-difference table built with a linear search (kept for tests and empty seeds)."""

    nvm = 1 + nb * (nb - 1) // 2
    igh = list(igh_seed)
    igk = list(igk_seed)
    iv = [[0 for _ in range(nb)] for _ in range(nb)]
    for k in range(nb - 1):
        for l in range(k + 1, nb):
            ih0 = ih[l] - ih[k]
            ik0 = ik[l] - ik[k]
            found = False
            for m in range(1, len(igh)):
                if ih0 == igh[m] and ik0 == igk[m]:
                    iv[l][k] = m
                    found = True
                    break
            if not found:
                if len(igh) >= nvm:
                    raise ValueError(f"surface beam-difference table overflow: {len(igh)} >= {nvm}")
                igh.append(ih0)
                igk.append(ik0)
                iv[l][k] = len(igh) - 1
    return len(igh), igh, igk, iv


def _srfghk(nb: int, ih: list[int], ik: list[int], igh_seed: list[int], igk_seed: list[int]) -> tuple[int, list[int], list[int], np.ndarray]:
    """Build the surface beam-difference lookup table.

    Gives the same table as `_srfghk_loop`: every beam pair (k, l > k) gets the index of the
    first matching seed entry (searching from index 1), and new differences are appended in
    the order the pairs are visited. The table is returned as an (nb, nb) integer array.
    """

    n_seed_total = len(igh_seed)
    if n_seed_total == 0:
        nv, igh, igk, iv_list = _srfghk_loop(nb, ih, ik, igh_seed, igk_seed)
        return nv, igh, igk, np.asarray(iv_list, dtype=np.int64).reshape(nb, nb)

    nvm = 1 + nb * (nb - 1) // 2
    iv = np.zeros((nb, nb), dtype=np.int64)
    if nb < 2:
        return n_seed_total, list(igh_seed), list(igk_seed), iv

    ih_arr = np.asarray(ih, dtype=np.int64)
    ik_arr = np.asarray(ik, dtype=np.int64)
    # np.triu_indices is row-major, so pairs come in the loop's order: k outer, l inner.
    k_idx, l_idx = np.triu_indices(nb, 1)
    dh = ih_arr[l_idx] - ih_arr[k_idx]
    dk = ik_arr[l_idx] - ik_arr[k_idx]

    # Seed entries from index 1 can be matched; index 0 never is.
    seed_h = np.asarray(igh_seed[1:], dtype=np.int64)
    seed_k = np.asarray(igk_seed[1:], dtype=np.int64)
    n_seed = seed_h.size
    all_h = np.concatenate((seed_h, dh))
    all_k = np.concatenate((seed_k, dk))
    k_min = int(all_k.min())
    span_k = int(all_k.max()) - k_min + 1
    keys = (all_h - int(all_h.min())) * span_k + (all_k - k_min)

    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    table_id = np.empty(first.size, dtype=np.int64)
    in_seed = first < n_seed
    table_id[in_seed] = first[in_seed] + 1
    new_keys = np.nonzero(~in_seed)[0]
    new_keys = new_keys[np.argsort(first[new_keys], kind="stable")]
    table_id[new_keys] = n_seed_total + np.arange(new_keys.size, dtype=np.int64)

    nv = n_seed_total + new_keys.size
    if nv > nvm:
        raise ValueError(f"surface beam-difference table overflow: {nv - 1} >= {nvm}")

    iv[l_idx, k_idx] = table_id[inverse[n_seed:]]
    igh = list(igh_seed) + all_h[first[new_keys]].tolist()
    igk = list(igk_seed) + all_k[first[new_keys]].tolist()
    return nv, igh, igk, iv


def _right_solve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute `a @ inv(b)` in a numerically stable way."""

    return torch.linalg.solve(b.transpose(-2, -1), a.transpose(-2, -1)).transpose(-2, -1).contiguous()


def _trmat(nb: int, gma: torch.Tensor, v: torch.Tensor, vi: torch.Tensor, iv: list[list[int]], dz: float) -> torch.Tensor:
    """Compute the transfer matrix for one slice."""

    batched = gma.ndim == 2
    if not batched:
        gma = gma.unsqueeze(0)
    device = gma.device

    batch = gma.shape[0]
    if v.ndim == 1:
        v_batch = v.unsqueeze(0).expand(batch, -1)
    else:
        v_batch = v
    if vi.ndim == 1:
        vi_batch = vi.unsqueeze(0).expand(batch, -1)
    else:
        vi_batch = vi

    if nb == 1:
        eigvals = (v_batch[:, 0] + vi_batch[:, 0] + gma[:, 0] * gma[:, 0]).unsqueeze(1)
        eigvecs = torch.ones((batch, 1, 1), dtype=torch.complex128, device=device)
    else:
        h = torch.zeros((batch, nb, nb), dtype=torch.complex128, device=device)
        base = (v_batch[:, 0] + vi_batch[:, 0]).unsqueeze(1)
        diag_idx = torch.arange(nb, device=device)
        h[:, diag_idx, diag_idx] = base + gma * gma
        for i in range(nb):
            for j in range(i + 1, nb):
                idx = iv[j][i]
                h[:, j, i] = v_batch[:, idx] + vi_batch[:, idx]
                h[:, i, j] = torch.conj(v_batch[:, idx] - vi_batch[:, idx])
        eigvals, eigvecs = torch.linalg.eig(h)

    x1 = gma.unsqueeze(2)
    x2 = torch.sqrt(eigvals).unsqueeze(1)
    x3 = eigvecs
    tau = (x1 + x2) * x3
    rou = (x1 - x2) * x3
    ph = torch.exp((1j * dz) * x2)
    ph2 = 1.0 / ph

    nb2 = nb + nb
    t1 = torch.zeros((batch, nb2, nb2), dtype=torch.complex128, device=device)
    t3 = torch.zeros((batch, nb2, nb2), dtype=torch.complex128, device=device)
    t1[:, :nb, :nb] = tau * ph
    t1[:, :nb, nb:] = rou * ph2
    t1[:, nb:, :nb] = rou * ph
    t1[:, nb:, nb:] = tau * ph2
    t3[:, :nb, :nb] = tau
    t3[:, :nb, nb:] = rou
    t3[:, nb:, :nb] = rou
    t3[:, nb:, nb:] = tau

    result = _right_solve(t1, t3)
    return result if batched else result[0]


def _transfer_to_scattering(
    transfer: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a transfer matrix into bounded two-port scattering blocks.

    The returned blocks are ``(r_top, t_up, t_down, r_bottom)``.  Unlike a
    transfer matrix, these blocks do not carry exponentially growing
    evanescent amplitudes through subsequent layer compositions.
    """

    nb2 = transfer.shape[-1]
    if nb2 % 2 != 0:
        raise ValueError(f"transfer matrix dimension must be even, got {nb2}")
    nb = nb2 // 2
    top_left = transfer[..., :nb, :nb]
    top_right = transfer[..., :nb, nb:]
    bottom_left = transfer[..., nb:, :nb]
    bottom_right = transfer[..., nb:, nb:]

    identity = torch.eye(nb, dtype=transfer.dtype, device=transfer.device)
    identity = identity.expand(*transfer.shape[:-2], nb, nb)
    r_top = _right_solve(top_right, bottom_right)
    t_up = top_left - r_top @ bottom_left
    t_down = torch.linalg.solve(bottom_right, identity)
    r_bottom = -(t_down @ bottom_left)
    return r_top, t_up, t_down, r_bottom


def _compose_scattering(
    upper: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    lower: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compose adjacent two-port scattering matrices with a Redheffer product."""

    r_upper, t_up_upper, t_down_upper, r_bottom_upper = upper
    r_lower, t_up_lower, t_down_lower, r_bottom_lower = lower
    nb = r_upper.shape[-1]
    identity = torch.eye(nb, dtype=r_upper.dtype, device=r_upper.device)
    identity = identity.expand(*r_upper.shape[:-2], nb, nb)

    lower_denominator = identity - r_lower @ r_bottom_upper
    upper_denominator = identity - r_bottom_upper @ r_lower
    lower_to_upper = torch.linalg.solve(lower_denominator, r_lower @ t_down_upper)
    lower_transmission = torch.linalg.solve(lower_denominator, t_up_lower)
    upper_transmission = torch.linalg.solve(upper_denominator, t_down_upper)

    r_top = r_upper + t_up_upper @ lower_to_upper
    t_up = t_up_upper @ lower_transmission
    t_down = t_down_lower @ upper_transmission
    r_bottom = r_bottom_lower + t_down_lower @ r_bottom_upper @ lower_transmission
    return r_top, t_up, t_down, r_bottom


def _terminate_scattering(
    scattering: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    lower_reflection: torch.Tensor,
) -> torch.Tensor:
    """Return the reflection seen above a scattering region and lower load."""

    r_top, t_up, t_down, r_bottom = scattering
    nb = r_top.shape[-1]
    identity = torch.eye(nb, dtype=r_top.dtype, device=r_top.device)
    identity = identity.expand(*r_top.shape[:-2], nb, nb)
    internal = torch.linalg.solve(identity - r_bottom @ lower_reflection, t_down)
    return r_top + t_up @ lower_reflection @ internal


def _normalize_surface_solver(solver: str) -> str:
    normalized = solver.lower().strip()
    if normalized not in SURFACE_SOLVERS:
        choices = ", ".join(SURFACE_SOLVERS)
        raise ValueError(f"unknown surface solver {solver!r}; expected one of: {choices}")
    return normalized


def _surface_domain_length(bulk: BulkSimulation, surface: SurfaceInput) -> float:
    """Return the legacy surface integration extent without moving its boundary."""

    if surface.nsgs < 1:
        return 0.0
    if surface.natms > 0:
        requested_extent = max(surface.z) + surface.dthick + bulk.source.cc
    else:
        requested_extent = surface.dthick + bulk.source.cc
    legacy_slices = int(requested_extent / bulk.dz) + 1
    return legacy_slices * bulk.dz


def _sp6_sample_grid(
    bulk: BulkSimulation,
    surface: SurfaceInput,
    requested_step: float,
) -> tuple[torch.Tensor, int, float]:
    """Build all potential-evaluation nodes for the SRKN^b_11 BAB scheme."""

    if requested_step <= 0.0:
        raise ValueError("SP6 integration_step must be positive")
    extent = _surface_domain_length(bulk, surface)
    if extent == 0.0:
        return torch.empty(0, dtype=torch.float64, device=bulk.device), 0, requested_step

    step_count = max(1, int(math.floor(extent / requested_step + 0.5)))
    step_size = extent / step_count
    a_coefficients = torch.tensor(_SP6_BAB[1::2], dtype=torch.float64, device=bulk.device)
    stage_offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.float64, device=bulk.device),
            torch.cumsum(a_coefficients[:-1], dim=0),
        )
    )
    step_starts = torch.arange(step_count, dtype=torch.float64, device=bulk.device) * step_size
    sample_z = (step_starts[:, None] + step_size * stage_offsets[None, :]).reshape(-1)
    sample_z = torch.cat((sample_z, torch.tensor([extent], dtype=torch.float64, device=bulk.device)))
    return sample_z, step_count, step_size


def _hermitian_index_tensors(
    nb: int,
    iv: list[list[int]] | np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Upper-triangle (row, col) positions of U(z) and their beam-difference indices."""

    if nb <= 1:
        return None
    rows, cols = torch.triu_indices(nb, nb, offset=1)
    iv_table = torch.as_tensor(iv, dtype=torch.long)
    gather = iv_table[cols, rows]
    return rows.to(device), cols.to(device), gather.to(device)


def _potential_hermitian(
    nb: int,
    v: torch.Tensor,
    vi: torch.Tensor,
    iv: list[list[int]],
    index_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Assemble U(z)^H for every leading batch/sample dimension.

    ``index_tensors`` may be precomputed with ``_hermitian_index_tensors`` so the
    upper-triangle bookkeeping is not rebuilt on every call.
    """

    result = torch.zeros((*v.shape[:-1], nb, nb), dtype=torch.complex128, device=v.device)
    diagonal = torch.arange(nb, device=v.device)
    result[..., diagonal, diagonal] = torch.conj(v[..., 0] + vi[..., 0]).unsqueeze(-1)

    if nb > 1:
        if index_tensors is None:
            index_tensors = _hermitian_index_tensors(nb, iv, v.device)
        rows, cols, gather = index_tensors
        result[..., rows, cols] = torch.conj(v.index_select(-1, gather) + vi.index_select(-1, gather))
        result[..., cols, rows] = v.index_select(-1, gather) - vi.index_select(-1, gather)
    return result


def _gershgorin_condition_estimate(matrix: torch.Tensor) -> torch.Tensor:
    """Estimate the condition number with the paper's Gershgorin bound."""

    magnitudes = matrix.abs()
    diagonal = magnitudes.diagonal(dim1=-2, dim2=-1)
    radii = magnitudes.sum(dim=-2) - diagonal
    lower = (diagonal - radii).amin(dim=-1)
    upper = (diagonal + radii).amax(dim=-1)
    return torch.where(lower > 0.0, upper / lower, torch.full_like(lower, float("inf")))


def _rhst_normalize(
    q: torch.Tensor,
    p: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply [Q, P] <- [I, Q^-1 P] for selected batched states."""

    selected = torch.nonzero(mask.reshape(-1), as_tuple=False).squeeze(-1)
    if selected.numel() == 0:
        return q, p

    nb = q.shape[-1]
    q_flat = q.reshape(-1, nb, nb)
    p_flat = p.reshape(-1, nb, nb)
    normalized_p = torch.linalg.solve(q_flat.index_select(0, selected), p_flat.index_select(0, selected))
    p_flat = p_flat.clone()
    q_flat = q_flat.clone()
    p_flat[selected] = normalized_p
    identity = torch.eye(nb, dtype=q.dtype, device=q.device).expand(selected.numel(), -1, -1)
    q_flat[selected] = identity
    return q_flat.reshape_as(q), p_flat.reshape_as(p)


def _integrate_sp6_reflection(
    initial_reflection: torch.Tensor,
    gma: torch.Tensor,
    potential_h: torch.Tensor | Callable[[int], torch.Tensor],
    step_counts: torch.Tensor,
    step_sizes: torch.Tensor,
    *,
    rhst_threshold: float,
) -> torch.Tensor:
    """Propagate surface reflection matrices with sixth-order BAB splitting.

    ``potential_h`` is either the full ``(n_structures, n_samples, nb, nb)``
    stack of U(z)^H matrices, or a callable returning the
    ``(n_structures, nb, nb)`` matrices for one sample index. The callable form
    lets the caller build each sample on demand instead of holding every
    nb x nb matrix in memory at once; both give identical results.
    """

    if rhst_threshold <= 1.0:
        raise ValueError("rhst_threshold must be greater than 1")
    n_structures, n_angles, nb, _ = initial_reflection.shape
    max_steps = int(step_counts.max().item())
    if max_steps == 0:
        return initial_reflection
    if callable(potential_h):
        potential_at = potential_h
    else:
        if potential_h.shape[:2] != (n_structures, max_steps * _SP6_STAGES + 1):
            raise ValueError("potential_h does not match the requested SP6 step grid")
        stack = potential_h

        def potential_at(index: int) -> torch.Tensor:
            return stack[:, index]

    identity = torch.eye(nb, dtype=torch.complex128, device=initial_reflection.device)
    identity_batch = identity.expand(n_structures, n_angles, -1, -1)
    reflection_h = initial_reflection.conj().transpose(-2, -1)
    p = torch.linalg.solve(identity_batch + reflection_h, identity_batch - reflection_h)
    p = (1j * torch.conj(gma).unsqueeze(-1)) * p
    q = identity_batch.clone()

    b_coefficients = _SP6_BAB[0::2]
    a_coefficients = _SP6_BAB[1::2]
    h = step_sizes.view(n_structures, 1, 1, 1)
    gma_squared_h = torch.conj(gma.square()).unsqueeze(-2)

    for step in range(max_steps):
        active_structure = step < step_counts
        active = active_structure.view(n_structures, 1, 1, 1)
        for stage, (cb, ca) in enumerate(zip(b_coefficients[:-1], a_coefficients, strict=True)):
            u_h = potential_at(step * _SP6_STAGES + stage).unsqueeze(1)
            force = q @ u_h + q * gma_squared_h
            next_p = p - (cb * h) * force
            next_q = q + (ca * h) * next_p
            p = torch.where(active, next_p, p)
            q = torch.where(active, next_q, q)

        endpoint_h = potential_at(step * _SP6_STAGES + _SP6_STAGES).unsqueeze(1)
        endpoint_force = q @ endpoint_h + q * gma_squared_h
        next_p = p - (b_coefficients[-1] * h) * endpoint_force
        p = torch.where(active, next_p, p)

        condition = _gershgorin_condition_estimate(q)
        final_step = (step + 1 == step_counts).view(n_structures, 1)
        normalize = active_structure.view(n_structures, 1) & ((condition > rhst_threshold) | final_step)
        q, p = _rhst_normalize(q, p, normalize)

    gamma_h = torch.diag_embed(torch.conj(gma))
    denominator = gamma_h - 1j * p
    numerator = gamma_h + 1j * p
    reflection_h = torch.linalg.solve(denominator, numerator)
    return reflection_h.conj().transpose(-2, -1).contiguous()


def _simulate_bulk_domain(
    bulk_input: BulkInput,
    *,
    rdom_rad: float,
    ih: list[int],
    ik: list[int],
    dz: float,
    naz: int,
    ng: int,
    azi_rad: float,
    daz_rad: float,
    gi_rad: float,
    dg_rad: float,
    epsb: float,
    gam_rad: float,
    wn: float,
    a_all: torch.Tensor,
    b_all: torch.Tensor,
    c_all: torch.Tensor,
) -> BulkDomain:
    """Simulate the bulk scattering matrices for a single domain."""

    nb = len(ih)
    jorg, nbg = _blkibg(nb, bulk_input.nh, bulk_input.nk, ih, ik)
    nv, igh, igk, iv = _blkghk(nb, jorg, nbg, ih, ik)
    device = a_all.device

    ghx = (2.0 * math.pi) / (bulk_input.aa * bulk_input.nh)
    ghy = -(2.0 * math.pi) / (bulk_input.aa * math.tan(gam_rad) * bulk_input.nh)
    gky = (2.0 * math.pi) / (bulk_input.bb * math.sin(gam_rad) * bulk_input.nk)
    asf = _asfcef(igh, igk, bulk_input.bh, bulk_input.bk, ghx, ghy, gky, a_all, b_all, c_all)

    gh = torch.tensor([(-(2.0 * math.pi) / bulk_input.nh) * float(v) for v in igh], dtype=torch.float64, device=device)
    gk = torch.tensor([(-(2.0 * math.pi) / bulk_input.nk) * float(v) for v in igk], dtype=torch.float64, device=device)

    ns = int(bulk_input.cc / bulk_input.dz_input) + 1
    if ns < 2:
        raise ValueError(f"too few bulk slices after discretization: ns={ns}")
    v = torch.zeros((nv, ns), dtype=torch.complex128, device=device)
    vi = torch.zeros((nv, ns), dtype=torch.complex128, device=device)
    _scpot(
        nv_use=nv,
        ns=ns,
        ielm=bulk_input.ielm,
        ocr=bulk_input.ocr,
        x=bulk_input.x,
        y=bulk_input.y,
        z=bulk_input.z,
        zo=0.0,
        dz=dz,
        sap=bulk_input.sap,
        nsg=bulk_input.nsg,
        ma=1,
        mb=0,
        na=0,
        nb=1,
        gh=gh,
        gk=gk,
        dx=0.0,
        dy=0.0,
        asf=asf,
        b_all=b_all,
        v=v,
        vi=vi,
        iclr=1,
    )
    _scpot(
        nv_use=nv,
        ns=ns,
        ielm=bulk_input.ielm,
        ocr=bulk_input.ocr,
        x=bulk_input.x,
        y=bulk_input.y,
        z=bulk_input.z,
        zo=bulk_input.cc,
        dz=dz,
        sap=bulk_input.sap,
        nsg=bulk_input.nsg,
        ma=1,
        mb=0,
        na=0,
        nb=1,
        gh=gh,
        gk=gk,
        dx=-bulk_input.dx,
        dy=-bulk_input.dy,
        asf=asf,
        b_all=b_all,
        v=v,
        vi=vi,
        iclr=0,
    )
    _scpot(
        nv_use=nv,
        ns=ns,
        ielm=bulk_input.ielm,
        ocr=bulk_input.ocr,
        x=bulk_input.x,
        y=bulk_input.y,
        z=bulk_input.z,
        zo=-bulk_input.cc,
        dz=dz,
        sap=bulk_input.sap,
        nsg=bulk_input.nsg,
        ma=1,
        mb=0,
        na=0,
        nb=1,
        gh=gh,
        gk=gk,
        dx=bulk_input.dx,
        dy=bulk_input.dy,
        asf=asf,
        b_all=b_all,
        v=v,
        vi=vi,
        iclr=-1,
    )

    if abs(bulk_input.dx) > 1e-4 or abs(bulk_input.dy) > 1e-4:
        pih = bulk_input.dx * 2.0 * math.pi / bulk_input.nh
        pik = bulk_input.dy * 2.0 * math.pi / bulk_input.nk
        ph = [
            complex(math.cos(pih * ih_i + pik * ik_i), math.sin(pih * ih_i + pik * ik_i))
            for ih_i, ik_i in zip(ih, ik)
        ]
    else:
        ph = None

    nrep1 = naz if ng > naz else ng
    nrep2 = ng if ng > naz else naz
    angle_deg, _, wave_xy = _build_scan_vectors(
        naz=naz,
        ng=ng,
        azi_rad=azi_rad,
        daz_rad=daz_rad,
        gi_rad=gi_rad,
        dg_rad=dg_rad,
        rdom_rad=rdom_rad,
        wn=wn,
        device=device,
    )
    n_angles = angle_deg.numel()
    wnx = wave_xy[:, 0].unsqueeze(1)
    wny = wave_xy[:, 1].unsqueeze(1)
    ih_tensor = torch.tensor(ih, dtype=torch.float64, device=device)
    ik_tensor = torch.tensor(ik, dtype=torch.float64, device=device)
    ph_tensor = torch.tensor(ph, dtype=torch.complex128, device=device) if ph is not None else None

    group_blocks: list[torch.Tensor] = []
    ibas = 0
    for group_size in nbg:
        iend = ibas + group_size
        nbf = group_size
        indices = torch.tensor(jorg[ibas:iend], dtype=torch.long, device=device)
        ih_group = ih_tensor.index_select(0, indices).unsqueeze(0)
        ik_group = ik_tensor.index_select(0, indices).unsqueeze(0)
        sval = wn * wn - (ghx * ih_group + wnx).square() - (ghy * ih_group + gky * ik_group + wny).square()
        gma = _complex_sqrt_from_sval(sval)

        cell_scattering: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        for layer in range(ns):
            transfer = _trmat(nbf, gma, v[:, layer], vi[:, layer], iv, dz)
            layer_scattering = _transfer_to_scattering(transfer)
            cell_scattering = (
                layer_scattering
                if cell_scattering is None
                else _compose_scattering(layer_scattering, cell_scattering)
            )

        if cell_scattering is None:
            raise RuntimeError("bulk scattering composition was not initialized")

        if ph_tensor is not None:
            factor = ph_tensor.index_select(0, indices)
            inverse_factor = 1.0 / factor
            r_top, t_up, t_down, r_bottom = cell_scattering
            t_up = t_up * factor.view(1, 1, -1)
            t_down = inverse_factor.view(1, -1, 1) * t_down
            r_bottom = inverse_factor.view(1, -1, 1) * r_bottom * factor.view(1, 1, -1)
            cell_scattering = r_top, t_up, t_down, r_bottom

        r20 = torch.zeros((n_angles, nbf), dtype=torch.float64, device=device)
        active = torch.ones((n_angles,), dtype=torch.bool, device=device)
        t4_block = torch.zeros((n_angles, nbf, nbf), dtype=torch.complex128, device=device)

        for layer_count in range(1, bulk_input.ml + 1):
            new_block = _terminate_scattering(cell_scattering, t4_block)

            if layer_count < 20:
                t4_block = new_block
                continue

            diag_power = new_block.diagonal(dim1=-2, dim2=-1).abs().square()
            if layer_count == 20:
                t4_block = new_block
                r20 = diag_power
                continue

            rat = torch.abs(diag_power - r20).amax(dim=1)
            t4_block = torch.where(active.view(-1, 1, 1), new_block, t4_block)
            r20 = torch.where(active.view(-1, 1), diag_power, r20)
            active = active & (rat >= epsb)
            if not torch.any(active):
                break

        group_blocks.append(t4_block.clone())
        ibas = iend

    matrices: list[torch.Tensor] = []
    for angle_index in range(n_angles):
        for group_index in range(len(nbg)):
            matrices.append(group_blocks[group_index][angle_index].clone())

    return BulkDomain(
        nb=nb,
        rdom_rad=rdom_rad,
        ih=ih,
        ik=ik,
        jorg=jorg,
        ngr=len(nbg),
        nvb=nv,
        nv=nv,
        nbg=nbg,
        igh=igh,
        igk=igk,
        iv=iv,
        matrices=matrices,
    )


def _build_surface_common_state(
    bulk: BulkSimulation,
    domain: BulkDomain,
) -> tuple[int, list[int], list[int], list[list[int]], float, float, float, torch.Tensor, torch.Tensor]:
    """Build beam-difference and reciprocal-space state shared across a surface batch."""

    nv, igh, igk, iv = _srfghk(domain.nb, domain.ih, domain.ik, domain.igh, domain.igk)
    ghx = (2.0 * math.pi) / (bulk.source.aa * bulk.source.nh)
    ghy = -(2.0 * math.pi) / (bulk.source.aa * math.tan(bulk.gam_rad) * bulk.source.nh)
    gky = (2.0 * math.pi) / (bulk.source.bb * math.sin(bulk.gam_rad) * bulk.source.nk)
    gh = torch.tensor(
        [(-(2.0 * math.pi) / bulk.source.nh) * float(v) for v in igh],
        dtype=torch.float64,
        device=bulk.device,
    )
    gk = torch.tensor(
        [(-(2.0 * math.pi) / bulk.source.nk) * float(v) for v in igk],
        dtype=torch.float64,
        device=bulk.device,
    )
    return nv, igh, igk, iv, ghx, ghy, gky, gh, gk


def _build_surface_potential(
    bulk: BulkSimulation,
    surface: SurfaceInput,
    domain: BulkDomain,
    *,
    nv: int,
    igh: list[int],
    igk: list[int],
    ghx: float,
    ghy: float,
    gky: float,
    gh: torch.Tensor,
    gk: torch.Tensor,
    sample_z: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Assemble the surface-side scattering potential for one structure."""

    iz_all = surface.iz + bulk.source.iz
    da1_all = surface.da1 + bulk.source.da1
    sap_all = surface.sap + bulk.source.sap
    bh_all = surface.bh + bulk.source.bh
    bk_all = surface.bk + bulk.source.bk
    bz_all = surface.bz + bulk.source.bz

    _, a_all, b_all, c_all = _prepare_atomic_factor_tables(
        iz_all,
        da1_all,
        bz_all,
        bulk.source.be,
        bulk.source.aa,
        bulk.source.bb,
        bulk.gam_rad,
        bulk.device,
    )
    asf = _asfcef(igh, igk, bh_all, bk_all, ghx, ghy, gky, a_all, b_all, c_all)

    if surface.nsgs < 1:
        ns = 0
    elif sample_z is not None:
        ns = sample_z.numel()
    elif surface.natms > 0:
        ns = int((max(surface.z) + surface.dthick + bulk.source.cc) / bulk.dz) + 1
    else:
        ns = int((surface.dthick + bulk.source.cc) / bulk.dz) + 1

    v = torch.zeros((nv, ns), dtype=torch.complex128, device=bulk.device)
    vi = torch.zeros((nv, ns), dtype=torch.complex128, device=bulk.device)

    ielm_bulk = [value + surface.nelms for value in bulk.source.ielm]
    _scpot(
        nv_use=nv,
        ns=ns,
        ielm=surface.ielm,
        ocr=surface.ocr,
        x=surface.x,
        y=surface.y,
        z=surface.z,
        zo=-bulk.source.cc,
        dz=bulk.dz,
        sap=sap_all,
        nsg=surface.nsgs,
        ma=surface.msa,
        mb=surface.msb,
        na=surface.nsa,
        nb=surface.nsb,
        gh=gh,
        gk=gk,
        dx=surface.dxs + bulk.source.dx,
        dy=surface.dys + bulk.source.dy,
        asf=asf,
        b_all=b_all,
        v=v,
        vi=vi,
        iclr=1,
        sample_z=sample_z,
    )
    _scpot(
        nv_use=domain.nvb,
        ns=ns,
        ielm=ielm_bulk,
        ocr=bulk.source.ocr,
        x=bulk.source.x,
        y=bulk.source.y,
        z=bulk.source.z,
        zo=0.0,
        dz=bulk.dz,
        sap=sap_all,
        nsg=bulk.source.nsg,
        ma=1,
        mb=0,
        na=0,
        nb=1,
        gh=gh,
        gk=gk,
        dx=bulk.source.dx,
        dy=bulk.source.dy,
        asf=asf,
        b_all=b_all,
        v=v,
        vi=vi,
        iclr=0,
        sample_z=sample_z,
    )
    _scpot(
        nv_use=domain.nvb,
        ns=ns,
        ielm=ielm_bulk,
        ocr=bulk.source.ocr,
        x=bulk.source.x,
        y=bulk.source.y,
        z=bulk.source.z,
        zo=bulk.source.cc,
        dz=bulk.dz,
        sap=sap_all,
        nsg=bulk.source.nsg,
        ma=1,
        mb=0,
        na=0,
        nb=1,
        gh=gh,
        gk=gk,
        dx=0.0,
        dy=0.0,
        asf=asf,
        b_all=b_all,
        v=v,
        vi=vi,
        iclr=-1,
        sample_z=sample_z,
    )
    return v, vi, ns


def _assemble_initial_reflection_batch(domain: BulkDomain, n_angles: int) -> torch.Tensor:
    """Assemble the bulk-reflection seed matrices for every scan angle."""

    device = domain.matrices[0].device
    f = torch.zeros((n_angles, domain.nb, domain.nb), dtype=torch.complex128, device=device)
    matrix_index = 0
    ib1 = 0
    for group_index in range(domain.ngr):
        ib2 = ib1 + domain.nbg[group_index]
        block_batch = torch.stack(
            [domain.matrices[angle_index * domain.ngr + group_index] for angle_index in range(n_angles)],
            dim=0,
        )
        group_indices = torch.tensor(domain.jorg[ib1:ib2], dtype=torch.long, device=device)
        f[:, group_indices.unsqueeze(1), group_indices.unsqueeze(0)] = block_batch
        ib1 = ib2
        matrix_index += n_angles
    return f


def simulate_bulk(bulk_input: BulkInput, *, device: str | torch.device | None = None) -> BulkSimulation:
    """Run the bulk stage from a parsed `bulk.txt` input."""

    if bulk_input.ndom != 1:
        raise NotImplementedError("torch_rheed currently supports only single-domain inputs")
    _require_supported_geometry(bulk_input.nsg, "bulk")
    resolved_device = _resolve_device(device)

    azi_rad, daz_rad, naz, gi_rad, dg_rad, ng = _scan_range(
        bulk_input.azi_deg,
        bulk_input.azf_deg,
        bulk_input.daz_deg,
        bulk_input.gi_deg,
        bulk_input.gf_deg,
        bulk_input.dg_deg,
    )
    gam_rad = bulk_input.gam_deg * math.pi / 180.0
    dz = bulk_input.cc / (int(bulk_input.cc / bulk_input.dz_input) + 1)
    epsb = 1e-10
    inegpos = -1
    idiag = 0

    wn, a_all, b_all, c_all = _prepare_atomic_factor_tables(
        bulk_input.iz,
        bulk_input.da1,
        bulk_input.bz,
        bulk_input.be,
        bulk_input.aa,
        bulk_input.bb,
        gam_rad,
        resolved_device,
    )

    domains: list[BulkDomain] = []
    ibt = 0
    for domain_index, count in enumerate(bulk_input.nb):
        ih = bulk_input.ih[ibt : ibt + count]
        ik = bulk_input.ik[ibt : ibt + count]
        domain = _simulate_bulk_domain(
            bulk_input,
            rdom_rad=bulk_input.rdom_deg[domain_index] * math.pi / 180.0,
            ih=ih,
            ik=ik,
            dz=dz,
            naz=naz,
            ng=ng,
            azi_rad=azi_rad,
            daz_rad=daz_rad,
            gi_rad=gi_rad,
            dg_rad=dg_rad,
            epsb=epsb,
            gam_rad=gam_rad,
            wn=wn,
            a_all=a_all,
            b_all=b_all,
            c_all=c_all,
        )
        domains.append(domain)
        ibt += count

    return BulkSimulation(
        source=bulk_input,
        device=resolved_device,
        inegpos=inegpos,
        idiag=idiag,
        naz=naz,
        ng=ng,
        azi_rad=azi_rad,
        daz_rad=daz_rad,
        gi_rad=gi_rad,
        dg_rad=dg_rad,
        dz=dz,
        epsb=epsb,
        gam_rad=gam_rad,
        wn=wn,
        domains=domains,
    )


def simulate_rocking_curve(
    bulk: BulkSimulation,
    surface: SurfaceInput,
    *,
    screen_config: ScreenImageConfig | None = DEFAULT_SCREEN_IMAGE_CONFIG,
    solver: str = "sp6",
    integration_step: float | None = None,
    rhst_threshold: float = 1_000.0,
) -> RockingCurveResult:
    """Run the surface rocking-curve solver and detector-image renderer for one structure."""

    return simulate_rocking_curve_batch(
        bulk,
        [surface],
        screen_config=screen_config,
        solver=solver,
        integration_step=integration_step,
        rhst_threshold=rhst_threshold,
    ).get_result(0)


def simulate_rocking_curve_batch(
    bulk: BulkSimulation,
    surfaces: list[SurfaceInput],
    *,
    screen_config: ScreenImageConfig | None = DEFAULT_SCREEN_IMAGE_CONFIG,
    solver: str = "sp6",
    integration_step: float | None = None,
    rhst_threshold: float = 1_000.0,
) -> RockingCurveBatchResult:
    """Run a batched rocking-curve solve and detector-image render for compatible structures."""

    if bulk.source.ndom != 1:
        raise NotImplementedError("torch_rheed currently supports only single-domain inputs")
    if not surfaces:
        raise ValueError("at least one surface structure is required for batched simulation")
    solver = _normalize_surface_solver(solver)
    if solver == "multislice" and integration_step is not None:
        raise ValueError("integration_step is only used by the SP6 surface solver")

    domain = bulk.domains[0]
    for surface in surfaces:
        _require_supported_geometry(surface.nsgs, "surface")
    signature0 = _surface_parameter_signature(surfaces[0])
    for surface in surfaces[1:]:
        if _surface_parameter_signature(surface) != signature0:
            raise NotImplementedError(
                "batched multi-structure simulation currently requires identical surface element parameter blocks"
            )

    nv, igh, igk, iv, ghx, ghy, gky, gh, gk = _build_surface_common_state(bulk, domain)
    nb0 = next(i for i, (ih, ik) in enumerate(zip(domain.ih, domain.ik)) if ih == 0 and ik == 0)
    angle_tensor, wnsga2, wave_xy = _build_scan_vectors(
        naz=bulk.naz,
        ng=bulk.ng,
        azi_rad=bulk.azi_rad,
        daz_rad=bulk.daz_rad,
        gi_rad=bulk.gi_rad,
        dg_rad=bulk.dg_rad,
        rdom_rad=domain.rdom_rad,
        wn=bulk.wn,
        device=bulk.device,
    )
    n_angles = angle_tensor.numel()
    n_structures = len(surfaces)

    ih_tensor = torch.tensor(domain.ih, dtype=torch.float64, device=bulk.device).unsqueeze(0)
    ik_tensor = torch.tensor(domain.ik, dtype=torch.float64, device=bulk.device).unsqueeze(0)
    wnx = wave_xy[:, 0].unsqueeze(1)
    wny = wave_xy[:, 1].unsqueeze(1)
    sval = bulk.wn * bulk.wn - (ghx * ih_tensor + wnx).square() - (ghy * ih_tensor + gky * ik_tensor + wny).square()
    gma = _complex_sqrt_from_sval(sval)

    f = _assemble_initial_reflection_batch(domain, n_angles).unsqueeze(0).expand(n_structures, -1, -1, -1).clone()
    gma_batch = gma.unsqueeze(0).expand(n_structures, -1, -1)
    if solver == "multislice":
        potentials: list[torch.Tensor] = []
        imaginary_potentials: list[torch.Tensor] = []
        layer_counts: list[int] = []
        for surface in surfaces:
            v, vi, ns = _build_surface_potential(
                bulk,
                surface,
                domain,
                nv=nv,
                igh=igh,
                igk=igk,
                ghx=ghx,
                ghy=ghy,
                gky=gky,
                gh=gh,
                gk=gk,
            )
            potentials.append(v)
            imaginary_potentials.append(vi)
            layer_counts.append(ns)

        max_ns = max(layer_counts)
        v_batch = torch.zeros((n_structures, nv, max_ns), dtype=torch.complex128, device=bulk.device)
        vi_batch = torch.zeros((n_structures, nv, max_ns), dtype=torch.complex128, device=bulk.device)
        active_layers = torch.zeros((n_structures, max_ns), dtype=torch.bool, device=bulk.device)
        for index, (v, vi, ns) in enumerate(zip(potentials, imaginary_potentials, layer_counts)):
            if ns > 0:
                v_batch[index, :, :ns] = v
                vi_batch[index, :, :ns] = vi
                active_layers[index, :ns] = True

        for layer in range(max_ns):
            v_flat = v_batch[:, :, layer].unsqueeze(1).expand(-1, n_angles, -1).reshape(-1, nv)
            vi_flat = vi_batch[:, :, layer].unsqueeze(1).expand(-1, n_angles, -1).reshape(-1, nv)
            transfer = _trmat(
                domain.nb,
                gma_batch.reshape(-1, domain.nb),
                v_flat,
                vi_flat,
                iv,
                bulk.dz,
            )
            scattering_flat = _transfer_to_scattering(transfer)
            scattering = tuple(
                block.reshape(n_structures, n_angles, domain.nb, domain.nb)
                for block in scattering_flat
            )
            new_f = _terminate_scattering(scattering, f)
            f = torch.where(active_layers[:, layer].view(-1, 1, 1, 1), new_f, f)
    else:
        requested_step = integration_step if integration_step is not None else 10.0 * bulk.dz
        # Keep only the compact Fourier coefficients v, vi with shape
        # (n_samples, nv) per structure. U(z)^H is assembled one sample at a time
        # inside the integrator, so memory scales with nb^2 rather than
        # n_samples * nb^2 (and is not multiplied again by n_structures).
        potential_samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        step_counts_list: list[int] = []
        step_sizes_list: list[float] = []
        for surface in surfaces:
            sample_z, step_count, step_size = _sp6_sample_grid(bulk, surface, requested_step)
            v, vi, _ = _build_surface_potential(
                bulk,
                surface,
                domain,
                nv=nv,
                igh=igh,
                igk=igk,
                ghx=ghx,
                ghy=ghy,
                gky=gky,
                gh=gh,
                gk=gk,
                sample_z=sample_z,
            )
            potential_samples.append((v.transpose(0, 1), vi.transpose(0, 1)))
            step_counts_list.append(step_count)
            step_sizes_list.append(step_size)

        max_steps = max(step_counts_list)
        n_samples = max_steps * _SP6_STAGES + 1
        # Padded samples stay zero, matching the zero padding of the former
        # full (n_structures, n_samples, nb, nb) stack: U(z) is linear in v, vi.
        v_stack = torch.zeros((n_structures, n_samples, nv), dtype=torch.complex128, device=bulk.device)
        vi_stack = torch.zeros_like(v_stack)
        for index, (v_samples, vi_samples) in enumerate(potential_samples):
            count = v_samples.shape[0]
            if count > 0:
                v_stack[index, :count] = v_samples
                vi_stack[index, :count] = vi_samples
        del potential_samples
        index_tensors = _hermitian_index_tensors(domain.nb, iv, bulk.device)

        def potential_at(sample_index: int) -> torch.Tensor:
            return _potential_hermitian(
                domain.nb,
                v_stack[:, sample_index],
                vi_stack[:, sample_index],
                iv,
                index_tensors,
            )

        f = _integrate_sp6_reflection(
            f,
            gma_batch,
            potential_at,
            torch.tensor(step_counts_list, dtype=torch.long, device=bulk.device),
            torch.tensor(step_sizes_list, dtype=torch.float64, device=bulk.device),
            rhst_threshold=rhst_threshold,
        )

    sval_real = gma.real.unsqueeze(0)
    amp2 = torch.abs(f[:, :, :, nb0]).square()
    numerator = amp2 * wnsga2.view(1, n_angles, 1)
    intensity_tensor = torch.where(
        sval_real > 1e-10,
        numerator / sval_real,
        torch.zeros_like(numerator),
    )
    screen_images = None
    resolved_screen_config = None
    if screen_config is not None:
        screen_images, resolved_screen_config = render_screen_stack(
            bulk,
            list(zip(domain.ih, domain.ik)),
            angle_tensor,
            intensity_tensor,
            config=screen_config,
        )
    return RockingCurveBatchResult(
        beam_indices=list(zip(domain.ih, domain.ik)),
        angles_deg=angle_tensor,
        intensities=intensity_tensor,
        naz=bulk.naz,
        ng=bulk.ng,
        surface_paths=[surface.source_path for surface in surfaces],
        screen_images=screen_images,
        screen_config=resolved_screen_config,
    )


def simulate_from_files(
    bulk_path: Path,
    surface_path: Path,
    *,
    device: str | torch.device | None = None,
    screen_config: ScreenImageConfig | None = DEFAULT_SCREEN_IMAGE_CONFIG,
    solver: str = "sp6",
    integration_step: float | None = None,
    rhst_threshold: float = 1_000.0,
) -> RockingCurveResult:
    """Run a complete standalone simulation from `bulk.txt` and `surf.txt`."""

    bulk_input = load_bulk_input(bulk_path)
    surface_input = load_surface_input(surface_path, bulk_input.ndom)
    bulk = simulate_bulk(bulk_input, device=device)
    return simulate_rocking_curve(
        bulk,
        surface_input,
        screen_config=screen_config,
        solver=solver,
        integration_step=integration_step,
        rhst_threshold=rhst_threshold,
    )


def simulate_from_files_batch(
    bulk_path: Path,
    surface_paths: list[Path],
    *,
    device: str | torch.device | None = None,
    screen_config: ScreenImageConfig | None = DEFAULT_SCREEN_IMAGE_CONFIG,
    solver: str = "sp6",
    integration_step: float | None = None,
    rhst_threshold: float = 1_000.0,
) -> RockingCurveBatchResult:
    """Run the optimized shared-bulk batch path for multiple surface files."""

    if not surface_paths:
        raise ValueError("at least one surface path is required for batched simulation")
    bulk_input = load_bulk_input(bulk_path)
    bulk = simulate_bulk(bulk_input, device=device)
    surfaces = [load_surface_input(path, bulk_input.ndom) for path in surface_paths]
    return simulate_rocking_curve_batch(
        bulk,
        surfaces,
        screen_config=screen_config,
        solver=solver,
        integration_step=integration_step,
        rhst_threshold=rhst_threshold,
    )


def simulate_pairs_batch(
    input_pairs: list[tuple[Path, Path]],
    *,
    device: str | torch.device | None = None,
    screen_config: ScreenImageConfig | None = DEFAULT_SCREEN_IMAGE_CONFIG,
    solver: str = "sp6",
    integration_step: float | None = None,
    rhst_threshold: float = 1_000.0,
) -> RockingCurvePairBatchResult:
    """Run a high-level batch of ``(bulk.txt, surf.txt)`` pairs.

    The scheduler groups compatible pairs onto the shared-bulk fast path where
    possible, while preserving the original input order in the returned results.
    """

    if not input_pairs:
        raise ValueError("at least one (bulk_path, surface_path) pair is required")

    loaded_pairs: list[tuple[int, Path, Path, BulkInput, SurfaceInput, tuple[object, ...], tuple[object, ...]]] = []
    for index, (bulk_path, surface_path) in enumerate(input_pairs):
        bulk_input = load_bulk_input(bulk_path)
        surface_input = load_surface_input(surface_path, bulk_input.ndom)
        loaded_pairs.append(
            (
                index,
                bulk_path,
                surface_path,
                bulk_input,
                surface_input,
                _bulk_input_signature(bulk_input),
                _surface_parameter_signature(surface_input),
            )
        )

    grouped_pairs: dict[tuple[object, ...], list[tuple[int, Path, Path, BulkInput, SurfaceInput, tuple[object, ...], tuple[object, ...]]]] = {}
    for item in loaded_pairs:
        group_key = (item[5], item[6])
        grouped_pairs.setdefault(group_key, []).append(item)

    bulk_cache: dict[tuple[object, ...], BulkSimulation] = {}
    ordered_results: list[RockingCurveResult | None] = [None] * len(input_pairs)

    for group_items in grouped_pairs.values():
        bulk_input = group_items[0][3]
        bulk_signature = group_items[0][5]
        bulk = bulk_cache.get(bulk_signature)
        if bulk is None:
            bulk = simulate_bulk(bulk_input, device=device)
            bulk_cache[bulk_signature] = bulk

        surfaces = [item[4] for item in group_items]
        if len(surfaces) == 1:
            ordered_results[group_items[0][0]] = simulate_rocking_curve(
                bulk,
                surfaces[0],
                screen_config=screen_config,
                solver=solver,
                integration_step=integration_step,
                rhst_threshold=rhst_threshold,
            )
            continue

        batch_result = simulate_rocking_curve_batch(
            bulk,
            surfaces,
            screen_config=screen_config,
            solver=solver,
            integration_step=integration_step,
            rhst_threshold=rhst_threshold,
        )
        for local_index, item in enumerate(group_items):
            ordered_results[item[0]] = batch_result.get_result(local_index)

    if any(result is None for result in ordered_results):
        raise RuntimeError("pair-batch scheduling failed to populate every result")

    return RockingCurvePairBatchResult(
        input_pairs=list(input_pairs),
        results=[result for result in ordered_results if result is not None],
    )
