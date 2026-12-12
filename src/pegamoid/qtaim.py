################################################################################
# QTAIM (Quantum Theory of Atoms in Molecules) analysis engine & window
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import math
import numpy as np

from pegamoid.compute import (
  eval_qtaim_field, eval_qtaim_rho_or_lapl, eval_qtaim_elf_and_lol,
  expand_real_density_components, _probe_numba, _run_numpy_slices, _config,
)
from pegamoid.orbitals import is_complex_orbital, parse_density_label


_spline_numba_fn = None


def _get_spline_numba_fn():
  global _spline_numba_fn
  if (_spline_numba_fn is not None):
    return _spline_numba_fn
  info = _probe_numba()
  if (not info['available']):
    return None
  numba = info['module']

  @numba.njit(nogil=True, fastmath=False)
  def nb_eval_spline_slice(pts_2d, p0, p1, C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, need_hess, use_log, eps0, rho_out, grad_out, hess_out):
    wx = np.empty(4, dtype=np.float64)
    wy = np.empty(4, dtype=np.float64)
    wz = np.empty(4, dtype=np.float64)
    dwx = np.empty(4, dtype=np.float64)
    dwy = np.empty(4, dtype=np.float64)
    dwz = np.empty(4, dtype=np.float64)
    d2wx = np.empty(4, dtype=np.float64)
    d2wy = np.empty(4, dtype=np.float64)
    d2wz = np.empty(4, dtype=np.float64)
    hu = np.empty((3, 3), dtype=np.float64)
    tmp = np.empty((3, 3), dtype=np.float64)

    for p in range(p0, p1):
      dx = pts_2d[p, 0] - r0[0]
      dy = pts_2d[p, 1] - r0[1]
      dz = pts_2d[p, 2] - r0[2]
      ux = J[0, 0] * dx + J[0, 1] * dy + J[0, 2] * dz
      uy = J[1, 0] * dx + J[1, 1] * dy + J[1, 2] * dz
      uz = J[2, 0] * dx + J[2, 1] * dy + J[2, 2] * dz

      if (nx > 1):
        if pbc_x:
          fnx = float(nx)
          ux = ux - math.floor(ux / fnx) * fnx
          if (ux >= fnx) or (ux < 0.0):
            ux = 0.0
          ix0 = int(math.floor(ux))
          tx = ux - float(ix0)
        else:
          if (ux < 0.0):
            ux = 0.0
          elif (ux > float(nx - 1)):
            ux = float(nx - 1)
          ix0 = int(math.floor(ux))
          if (ix0 > nx - 2):
            ix0 = nx - 2
          tx = ux - float(ix0)
      else:
        ix0 = 0
        tx = 0.0

      if (ny > 1):
        if pbc_y:
          fny = float(ny)
          uy = uy - math.floor(uy / fny) * fny
          if (uy >= fny) or (uy < 0.0):
            uy = 0.0
          iy0 = int(math.floor(uy))
          ty = uy - float(iy0)
        else:
          if (uy < 0.0):
            uy = 0.0
          elif (uy > float(ny - 1)):
            uy = float(ny - 1)
          iy0 = int(math.floor(uy))
          if (iy0 > ny - 2):
            iy0 = ny - 2
          ty = uy - float(iy0)
      else:
        iy0 = 0
        ty = 0.0

      if (nz > 1):
        if pbc_z:
          fnz = float(nz)
          uz = uz - math.floor(uz / fnz) * fnz
          if (uz >= fnz) or (uz < 0.0):
            uz = 0.0
          iz0 = int(math.floor(uz))
          tz = uz - float(iz0)
        else:
          if (uz < 0.0):
            uz = 0.0
          elif (uz > float(nz - 1)):
            uz = float(nz - 1)
          iz0 = int(math.floor(uz))
          if (iz0 > nz - 2):
            iz0 = nz - 2
          tz = uz - float(iz0)
      else:
        iz0 = 0
        tz = 0.0

      om = 1.0 - tx
      t2 = tx * tx
      t3 = t2 * tx
      wx[0] = (om * om * om) / 6.0
      wx[1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
      wx[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * tx + 1.0) / 6.0
      wx[3] = t3 / 6.0
      dwx[0] = -0.5 * om * om
      dwx[1] = 0.5 * (3.0 * t2 - 4.0 * tx)
      dwx[2] = 0.5 * (-3.0 * t2 + 2.0 * tx + 1.0)
      dwx[3] = 0.5 * t2
      if need_hess:
        d2wx[0] = om
        d2wx[1] = 3.0 * tx - 2.0
        d2wx[2] = -3.0 * tx + 1.0
        d2wx[3] = tx

      om = 1.0 - ty
      t2 = ty * ty
      t3 = t2 * ty
      wy[0] = (om * om * om) / 6.0
      wy[1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
      wy[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * ty + 1.0) / 6.0
      wy[3] = t3 / 6.0
      dwy[0] = -0.5 * om * om
      dwy[1] = 0.5 * (3.0 * t2 - 4.0 * ty)
      dwy[2] = 0.5 * (-3.0 * t2 + 2.0 * ty + 1.0)
      dwy[3] = 0.5 * t2
      if need_hess:
        d2wy[0] = om
        d2wy[1] = 3.0 * ty - 2.0
        d2wy[2] = -3.0 * ty + 1.0
        d2wy[3] = ty

      om = 1.0 - tz
      t2 = tz * tz
      t3 = t2 * tz
      wz[0] = (om * om * om) / 6.0
      wz[1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
      wz[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * tz + 1.0) / 6.0
      wz[3] = t3 / 6.0
      dwz[0] = -0.5 * om * om
      dwz[1] = 0.5 * (3.0 * t2 - 4.0 * tz)
      dwz[2] = 0.5 * (-3.0 * t2 + 2.0 * tz + 1.0)
      dwz[3] = 0.5 * t2
      if need_hess:
        d2wz[0] = om
        d2wz[1] = 3.0 * tz - 2.0
        d2wz[2] = -3.0 * tz + 1.0
        d2wz[3] = tz

      r_val = 0.0
      gu0 = 0.0
      gu1 = 0.0
      gu2 = 0.0
      hxx = 0.0
      hxy = 0.0
      hxz = 0.0
      hyy = 0.0
      hyz = 0.0
      hzz = 0.0

      for a in range(4):
        ia = ix0 + a
        pzy = 0.0
        pzdy = 0.0
        pdzy = 0.0
        pz_d2y = 0.0
        pdz_dy = 0.0
        pd2z_y = 0.0
        for b in range(4):
          ib = iy0 + b
          c0 = C[ia, ib, iz0]
          c1 = C[ia, ib, iz0 + 1]
          c2 = C[ia, ib, iz0 + 2]
          c3 = C[ia, ib, iz0 + 3]
          pz = c0 * wz[0] + c1 * wz[1] + c2 * wz[2] + c3 * wz[3]
          pdz = c0 * dwz[0] + c1 * dwz[1] + c2 * dwz[2] + c3 * dwz[3]
          wyb = wy[b]
          dwyb = dwy[b]
          pzy += pz * wyb
          pzdy += pz * dwyb
          pdzy += pdz * wyb
          if need_hess:
            pd2z = c0 * d2wz[0] + c1 * d2wz[1] + c2 * d2wz[2] + c3 * d2wz[3]
            pz_d2y += pz * d2wy[b]
            pdz_dy += pdz * dwyb
            pd2z_y += pd2z * wyb

        wxa = wx[a]
        dwxa = dwx[a]
        r_val += pzy * wxa
        gu0 += pzy * dwxa
        gu1 += pzdy * wxa
        gu2 += pdzy * wxa
        if need_hess:
          hxx += pzy * d2wx[a]
          hxy += pzdy * dwxa
          hxz += pdzy * dwxa
          hyy += pz_d2y * wxa
          hyz += pdz_dy * wxa
          hzz += pd2z_y * wxa

      gx = gu0 * J[0, 0] + gu1 * J[1, 0] + gu2 * J[2, 0]
      gy = gu0 * J[0, 1] + gu1 * J[1, 1] + gu2 * J[2, 1]
      gz = gu0 * J[0, 2] + gu1 * J[1, 2] + gu2 * J[2, 2]

      if need_hess:
        hu[0, 0] = hxx
        hu[0, 1] = hxy
        hu[1, 0] = hxy
        hu[0, 2] = hxz
        hu[2, 0] = hxz
        hu[1, 1] = hyy
        hu[1, 2] = hyz
        hu[2, 1] = hyz
        hu[2, 2] = hzz
        for a in range(3):
          for j in range(3):
            tmp[a, j] = hu[a, 0] * J[0, j] + hu[a, 1] * J[1, j] + hu[a, 2] * J[2, j]
        for i in range(3):
          for j in range(3):
            hess_out[p, i, j] = J[0, i] * tmp[0, j] + J[1, i] * tmp[1, j] + J[2, i] * tmp[2, j]

      if use_log:
        rt = math.exp(r_val)
        r_out = (rt - eps0) if (rt > eps0) else 0.0
        if need_hess:
          hess_out[p, 0, 0] = rt * (hess_out[p, 0, 0] + gx * gx)
          hess_out[p, 0, 1] = rt * (hess_out[p, 0, 1] + gx * gy)
          hess_out[p, 1, 0] = hess_out[p, 0, 1]
          hess_out[p, 0, 2] = rt * (hess_out[p, 0, 2] + gx * gz)
          hess_out[p, 2, 0] = hess_out[p, 0, 2]
          hess_out[p, 1, 1] = rt * (hess_out[p, 1, 1] + gy * gy)
          hess_out[p, 1, 2] = rt * (hess_out[p, 1, 2] + gy * gz)
          hess_out[p, 2, 1] = hess_out[p, 1, 2]
          hess_out[p, 2, 2] = rt * (hess_out[p, 2, 2] + gz * gz)
        grad_out[p, 0] = rt * gx
        grad_out[p, 1] = rt * gy
        grad_out[p, 2] = rt * gz
        rho_out[p] = r_out
      else:
        grad_out[p, 0] = gx
        grad_out[p, 1] = gy
        grad_out[p, 2] = gz
        rho_out[p] = r_val

  _spline_numba_fn = nb_eval_spline_slice
  return _spline_numba_fn


_ias_merge_numba_fns = None


def _get_ias_merge_numba_fns():
  global _ias_merge_numba_fns
  if (_ias_merge_numba_fns is not None):
    return _ias_merge_numba_fns
  info = _probe_numba()
  if (not info['available']):
    return None
  numba = info['module']

  @numba.njit(nogil=True, fastmath=False)
  def nb_pt_tri_dist2(px, py, pz, ax, ay, az, bx, by, bz, cx_t, cy_t, cz_t):
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx_t - ax, cy_t - ay, cz_t - az
    apx, apy, apz = px - ax, py - ay, pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if (d1 <= 0.0) and (d2 <= 0.0):
      qx, qy, qz = ax, ay, az
    else:
      bpx, bpy, bpz = px - bx, py - by, pz - bz
      d3 = abx * bpx + aby * bpy + abz * bpz
      d4 = acx * bpx + acy * bpy + acz * bpz
      if (d3 >= 0.0) and (d4 <= d3):
        qx, qy, qz = bx, by, bz
      else:
        vc = d1 * d4 - d3 * d2
        if (vc <= 0.0) and (d1 >= 0.0) and (d3 <= 0.0):
          v = d1 / max(d1 - d3, 1e-30)
          qx, qy, qz = ax + v * abx, ay + v * aby, az + v * abz
        else:
          cpx, cpy, cpz = px - cx_t, py - cy_t, pz - cz_t
          d5 = abx * cpx + aby * cpy + abz * cpz
          d6 = acx * cpx + acy * cpy + acz * cpz
          if (d6 >= 0.0) and (d5 <= d6):
            qx, qy, qz = cx_t, cy_t, cz_t
          else:
            vb = d5 * d2 - d1 * d6
            if (vb <= 0.0) and (d2 >= 0.0) and (d6 <= 0.0):
              w = d2 / max(d2 - d6, 1e-30)
              qx, qy, qz = ax + w * acx, ay + w * acy, az + w * acz
            else:
              va = d3 * d6 - d5 * d4
              if (va <= 0.0) and ((d4 - d3) >= 0.0) and ((d5 - d6) >= 0.0):
                w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-30)
                qx = bx + w * (cx_t - bx)
                qy = by + w * (cy_t - by)
                qz = bz + w * (cz_t - bz)
              else:
                denom = 1.0 / max(va + vb + vc, 1e-30)
                v = vb * denom
                w = vc * denom
                qx = ax + abx * v + acx * w
                qy = ay + aby * v + acy * w
                qz = az + abz * v + acz * w
    dx, dy, dz = px - qx, py - qy, pz - qz
    return (dx * dx + dy * dy + dz * dz, qx, qy, qz)

  @numba.njit(nogil=True, fastmath=False)
  def nb_build_tri_grid(m_V, m_F, pad, origin, inv_cell, nx, ny, nz):
    nt = m_F.shape[0]
    ncells = nx * ny * nz
    counts = np.zeros(ncells, dtype=np.int32)
    bounds = np.empty((nt, 6), dtype=np.int32)
    for ti in range(nt):
      i0, i1, i2 = m_F[ti, 0], m_F[ti, 1], m_F[ti, 2]
      x0 = min(m_V[i0, 0], m_V[i1, 0], m_V[i2, 0]) - pad
      x1 = max(m_V[i0, 0], m_V[i1, 0], m_V[i2, 0]) + pad
      y0 = min(m_V[i0, 1], m_V[i1, 1], m_V[i2, 1]) - pad
      y1 = max(m_V[i0, 1], m_V[i1, 1], m_V[i2, 1]) + pad
      z0 = min(m_V[i0, 2], m_V[i1, 2], m_V[i2, 2]) - pad
      z1 = max(m_V[i0, 2], m_V[i1, 2], m_V[i2, 2]) + pad
      ix0 = max(0, min(nx - 1, int(math.floor((x0 - origin[0]) * inv_cell))))
      ix1 = max(0, min(nx - 1, int(math.floor((x1 - origin[0]) * inv_cell))))
      iy0 = max(0, min(ny - 1, int(math.floor((y0 - origin[1]) * inv_cell))))
      iy1 = max(0, min(ny - 1, int(math.floor((y1 - origin[1]) * inv_cell))))
      iz0 = max(0, min(nz - 1, int(math.floor((z0 - origin[2]) * inv_cell))))
      iz1 = max(0, min(nz - 1, int(math.floor((z1 - origin[2]) * inv_cell))))
      bounds[ti, 0], bounds[ti, 1] = ix0, ix1
      bounds[ti, 2], bounds[ti, 3] = iy0, iy1
      bounds[ti, 4], bounds[ti, 5] = iz0, iz1
      for ix in range(ix0, ix1 + 1):
        for iy in range(iy0, iy1 + 1):
          base = (ix * ny + iy) * nz
          for iz in range(iz0, iz1 + 1):
            counts[base + iz] += 1

    offsets = np.empty(ncells + 1, dtype=np.int32)
    offsets[0] = 0
    for c in range(ncells):
      offsets[c + 1] = offsets[c] + counts[c]
    tris = np.empty(offsets[ncells], dtype=np.int32)
    cursor = offsets[:-1].copy()
    for ti in range(nt):
      ix0, ix1 = bounds[ti, 0], bounds[ti, 1]
      iy0, iy1 = bounds[ti, 2], bounds[ti, 3]
      iz0, iz1 = bounds[ti, 4], bounds[ti, 5]
      for ix in range(ix0, ix1 + 1):
        for iy in range(iy0, iy1 + 1):
          base = (ix * ny + iy) * nz
          for iz in range(iz0, iz1 + 1):
            cid = base + iz
            tris[cursor[cid]] = ti
            cursor[cid] += 1
    return (offsets, tris)

  @numba.njit(nogil=True, fastmath=False)
  def nb_closest_on_tris(q_pts, q_norms, exclude_sid, m_V, m_F, m_fnorms, m_sid,
                         origin, inv_cell, nx, ny, nz, cell_offsets, cell_tris,
                         max_dist, cos_min):
    nq = q_pts.shape[0]
    out_dist = np.full(nq, 1e9, dtype=np.float64)
    out_proj = np.empty((nq, 3), dtype=np.float64)
    out_tri = np.full(nq, -1, dtype=np.int32)
    max_d2 = max_dist * max_dist

    for qi in range(nq):
      px, py, pz = q_pts[qi, 0], q_pts[qi, 1], q_pts[qi, 2]
      out_proj[qi, 0], out_proj[qi, 1], out_proj[qi, 2] = px, py, pz
      ix = int(math.floor((px - origin[0]) * inv_cell))
      iy = int(math.floor((py - origin[1]) * inv_cell))
      iz = int(math.floor((pz - origin[2]) * inv_cell))
      if (ix < 0) or (ix >= nx) or (iy < 0) or (iy >= ny) or (iz < 0) or (iz >= nz):
        continue
      cid = (ix * ny + iy) * nz + iz
      start, end = cell_offsets[cid], cell_offsets[cid + 1]
      if (start == end):
        continue
      nx_q, ny_q, nz_q = q_norms[qi, 0], q_norms[qi, 1], q_norms[qi, 2]
      best_d2 = max_d2
      best_t = -1
      bx, by, bz = px, py, pz
      for idx in range(start, end):
        ti = cell_tris[idx]
        if (exclude_sid >= 0) and (m_sid[ti] == exclude_sid):
          continue
        if (abs(nx_q * m_fnorms[ti, 0] + ny_q * m_fnorms[ti, 1] + nz_q * m_fnorms[ti, 2]) < cos_min):
          continue
        i0, i1, i2 = m_F[ti, 0], m_F[ti, 1], m_F[ti, 2]
        dist2, qx, qy, qz = nb_pt_tri_dist2(
          px, py, pz,
          m_V[i0, 0], m_V[i0, 1], m_V[i0, 2],
          m_V[i1, 0], m_V[i1, 1], m_V[i1, 2],
          m_V[i2, 0], m_V[i2, 1], m_V[i2, 2]
        )
        if (dist2 < best_d2):
          best_d2 = dist2
          best_t = ti
          bx, by, bz = qx, qy, qz
      if (best_t >= 0):
        out_dist[qi] = math.sqrt(best_d2)
        out_proj[qi, 0], out_proj[qi, 1], out_proj[qi, 2] = bx, by, bz
        out_tri[qi] = best_t
    return (out_dist, out_proj, out_tri)

  @numba.njit(nogil=True, fastmath=False)
  def nb_deleted_stack_reach(q_pts, q_norms, exclude_raw_sid, n_raw_sheets,
                             d_V, d_F, d_fnorms, d_raw_sid,
                             origin, inv_cell, nx, ny, nz, cell_offsets, cell_tris,
                             max_stack_rad, start_gap, chain_gap, cos_min):
    nq = q_pts.shape[0]
    reach_p = np.zeros(nq, dtype=np.float64)
    reach_m = np.zeros(nq, dtype=np.float64)
    has_del = np.zeros(nq, dtype=np.bool_)
    sid_mask = np.zeros((nq, n_raw_sheets), dtype=np.bool_)
    max_d2 = max_stack_rad * max_stack_rad
    near_tol = 0.22 * start_gap
    near_d2 = min(2.25e-4, near_tol * near_tol)

    buf_sid = np.empty(32, dtype=np.int32)
    buf_d2 = np.empty(32, dtype=np.float64)
    buf_sgn = np.empty(32, dtype=np.float64)
    pos_arr = np.empty(32, dtype=np.float64)
    pos_sid = np.empty(32, dtype=np.int32)
    neg_arr = np.empty(32, dtype=np.float64)
    neg_sid = np.empty(32, dtype=np.int32)

    for qi in range(nq):
      px, py, pz = q_pts[qi, 0], q_pts[qi, 1], q_pts[qi, 2]
      ix = int(math.floor((px - origin[0]) * inv_cell))
      iy = int(math.floor((py - origin[1]) * inv_cell))
      iz = int(math.floor((pz - origin[2]) * inv_cell))
      if (ix < 0) or (ix >= nx) or (iy < 0) or (iy >= ny) or (iz < 0) or (iz >= nz):
        continue
      cid = (ix * ny + iy) * nz + iz
      start, end = cell_offsets[cid], cell_offsets[cid + 1]
      if (start == end):
        continue
      nx_q, ny_q, nz_q = q_norms[qi, 0], q_norms[qi, 1], q_norms[qi, 2]
      n_found = 0

      for idx in range(start, end):
        ti = cell_tris[idx]
        sid = d_raw_sid[ti]
        if (sid == exclude_raw_sid):
          continue
        if (abs(nx_q * d_fnorms[ti, 0] + ny_q * d_fnorms[ti, 1] + nz_q * d_fnorms[ti, 2]) < cos_min):
          continue
        i0, i1, i2 = d_F[ti, 0], d_F[ti, 1], d_F[ti, 2]
        dist2, qx, qy, qz = nb_pt_tri_dist2(
          px, py, pz,
          d_V[i0, 0], d_V[i0, 1], d_V[i0, 2],
          d_V[i1, 0], d_V[i1, 1], d_V[i1, 2],
          d_V[i2, 0], d_V[i2, 1], d_V[i2, 2]
        )
        if (dist2 >= max_d2):
          continue
        dx, dy, dz = qx - px, qy - py, qz - pz
        s_off = dx * nx_q + dy * ny_q + dz * nz_q
        if (dist2 > near_d2) and (s_off * s_off < 0.58 * dist2):
          continue
        slot = -1
        for k in range(n_found):
          if (buf_sid[k] == sid):
            slot = k
            break
        if (slot >= 0):
          if (dist2 < buf_d2[slot]):
            buf_d2[slot] = dist2
            buf_sgn[slot] = s_off
        elif (n_found < 32):
          buf_sid[n_found] = sid
          buf_d2[n_found] = dist2
          buf_sgn[n_found] = s_off
          n_found += 1

      if (n_found == 0):
        continue

      np_cnt = 0
      nm_cnt = 0
      any_close = False
      for k in range(n_found):
        so = buf_sgn[k]
        dist_k = math.sqrt(buf_d2[k])
        if (dist_k <= start_gap):
          any_close = True
        if (so >= -0.015):
          pos_arr[np_cnt] = max(so, dist_k * 0.85) if (so >= 0.0) else 0.0
          pos_sid[np_cnt] = buf_sid[k]
          np_cnt += 1
        if (so <= 0.015):
          neg_arr[nm_cnt] = max(-so, dist_k * 0.85) if (so <= 0.0) else 0.0
          neg_sid[nm_cnt] = buf_sid[k]
          nm_cnt += 1

      if (not any_close):
        continue

      for i in range(1, np_cnt):
        kv = pos_arr[i]
        ks = pos_sid[i]
        j = i - 1
        while (j >= 0) and (pos_arr[j] > kv):
          pos_arr[j + 1] = pos_arr[j]
          pos_sid[j + 1] = pos_sid[j]
          j -= 1
        pos_arr[j + 1] = kv
        pos_sid[j + 1] = ks
      rp = 0.0
      for i in range(np_cnt):
        gap_lim = start_gap if (i == 0) else (rp + chain_gap)
        if (pos_arr[i] <= gap_lim):
          sid_mask[qi, pos_sid[i]] = True
          if (pos_arr[i] > rp):
            rp = pos_arr[i]
        else:
          break

      for i in range(1, nm_cnt):
        kv = neg_arr[i]
        ks = neg_sid[i]
        j = i - 1
        while (j >= 0) and (neg_arr[j] > kv):
          neg_arr[j + 1] = neg_arr[j]
          neg_sid[j + 1] = neg_sid[j]
          j -= 1
        neg_arr[j + 1] = kv
        neg_sid[j + 1] = ks
      rm = 0.0
      for i in range(nm_cnt):
        gap_lim = start_gap if (i == 0) else (rm + chain_gap)
        if (neg_arr[i] <= gap_lim):
          sid_mask[qi, neg_sid[i]] = True
          if (neg_arr[i] > rm):
            rm = neg_arr[i]
        else:
          break

      reach_p[qi] = rp
      reach_m[qi] = rm
      has_del[qi] = True

    return (reach_p, reach_m, has_del, sid_mask)

  @numba.njit(nogil=True, fastmath=False)
  def nb_climb_grad3d_rk2(pts_in, grad_flat, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, att_xyz, att_ids, r_trap2, max_steps):
    nq = pts_in.shape[0]
    n_att = att_ids.shape[0]
    out_att = np.full(nq, -1, dtype=np.int32)
    s_x = ny * nz
    s_y = nz
    s_xy = s_x + s_y
    per_x = float(max(1, nx - 1))
    per_y = float(max(1, ny - 1))
    per_z = float(max(1, nz - 1))

    for pi in range(nq):
      x, y, z = pts_in[pi, 0], pts_in[pi, 1], pts_in[pi, 2]
      assigned = -1
      for _ in range(max_steps):
        best_a = 0
        min_d2 = 1e30
        for a in range(n_att):
          dx, dy, dz = x - att_xyz[a, 0], y - att_xyz[a, 1], z - att_xyz[a, 2]
          d2 = dx * dx + dy * dy + dz * dz
          if (d2 < min_d2):
            min_d2 = d2
            best_a = a
        if (min_d2 <= r_trap2[best_a]):
          assigned = att_ids[best_a]
          break

        rx, ry, rz = x - r0[0], y - r0[1], z - r0[2]
        u = J[0, 0] * rx + J[0, 1] * ry + J[0, 2] * rz
        v = J[1, 0] * rx + J[1, 1] * ry + J[1, 2] * rz
        w = J[2, 0] * rx + J[2, 1] * ry + J[2, 2] * rz
        u = (u - math.floor(u / per_x) * per_x) if pbc_x else min(max(u, 0.0), nx - 1.000001)
        v = (v - math.floor(v / per_y) * per_y) if pbc_y else min(max(v, 0.0), ny - 1.000001)
        w = (w - math.floor(w / per_z) * per_z) if pbc_z else min(max(w, 0.0), nz - 1.000001)
        if pbc_x and ((u >= per_x) or (u < 0.0)):
          u = 0.0
        if pbc_y and ((v >= per_y) or (v < 0.0)):
          v = 0.0
        if pbc_z and ((w >= per_z) or (w < 0.0)):
          w = 0.0
        i0 = min(max(int(math.floor(u)), 0), nx - 2)
        j0 = min(max(int(math.floor(v)), 0), ny - 2)
        k0 = min(max(int(math.floor(w)), 0), nz - 2)
        tx, ty, tz = u - i0, v - j0, w - k0
        omx, omy, omz = 1.0 - tx, 1.0 - ty, 1.0 - tz
        base = (i0 * ny + j0) * nz + k0
        w000, w100, w010, w110 = omx * omy * omz, tx * omy * omz, omx * ty * omz, tx * ty * omz
        w001, w101, w011, w111 = omx * omy * tz, tx * omy * tz, omx * ty * tz, tx * ty * tz
        gx1 = (grad_flat[base, 0] * w000 + grad_flat[base + s_x, 0] * w100 + grad_flat[base + s_y, 0] * w010 + grad_flat[base + s_xy, 0] * w110
               + grad_flat[base + 1, 0] * w001 + grad_flat[base + s_x + 1, 0] * w101 + grad_flat[base + s_y + 1, 0] * w011 + grad_flat[base + s_xy + 1, 0] * w111)
        gy1 = (grad_flat[base, 1] * w000 + grad_flat[base + s_x, 1] * w100 + grad_flat[base + s_y, 1] * w010 + grad_flat[base + s_xy, 1] * w110
               + grad_flat[base + 1, 1] * w001 + grad_flat[base + s_x + 1, 1] * w101 + grad_flat[base + s_y + 1, 1] * w011 + grad_flat[base + s_xy + 1, 1] * w111)
        gz1 = (grad_flat[base, 2] * w000 + grad_flat[base + s_x, 2] * w100 + grad_flat[base + s_y, 2] * w010 + grad_flat[base + s_xy, 2] * w110
               + grad_flat[base + 1, 2] * w001 + grad_flat[base + s_x + 1, 2] * w101 + grad_flat[base + s_y + 1, 2] * w011 + grad_flat[base + s_xy + 1, 2] * w111)
        gn1 = math.sqrt(gx1 * gx1 + gy1 * gy1 + gz1 * gz1)
        if (gn1 < 1e-24):
          break
        ds = min(0.24, max(0.035, 0.38 * math.sqrt(min_d2)))
        hinv = (0.5 * ds) / gn1
        xm, ym, zm = x + gx1 * hinv, y + gy1 * hinv, z + gz1 * hinv

        rx, ry, rz = xm - r0[0], ym - r0[1], zm - r0[2]
        u = J[0, 0] * rx + J[0, 1] * ry + J[0, 2] * rz
        v = J[1, 0] * rx + J[1, 1] * ry + J[1, 2] * rz
        w = J[2, 0] * rx + J[2, 1] * ry + J[2, 2] * rz
        u = (u - math.floor(u / per_x) * per_x) if pbc_x else min(max(u, 0.0), nx - 1.000001)
        v = (v - math.floor(v / per_y) * per_y) if pbc_y else min(max(v, 0.0), ny - 1.000001)
        w = (w - math.floor(w / per_z) * per_z) if pbc_z else min(max(w, 0.0), nz - 1.000001)
        if pbc_x and ((u >= per_x) or (u < 0.0)):
          u = 0.0
        if pbc_y and ((v >= per_y) or (v < 0.0)):
          v = 0.0
        if pbc_z and ((w >= per_z) or (w < 0.0)):
          w = 0.0
        i0 = min(max(int(math.floor(u)), 0), nx - 2)
        j0 = min(max(int(math.floor(v)), 0), ny - 2)
        k0 = min(max(int(math.floor(w)), 0), nz - 2)
        tx, ty, tz = u - i0, v - j0, w - k0
        omx, omy, omz = 1.0 - tx, 1.0 - ty, 1.0 - tz
        base = (i0 * ny + j0) * nz + k0
        w000, w100, w010, w110 = omx * omy * omz, tx * omy * omz, omx * ty * omz, tx * ty * omz
        w001, w101, w011, w111 = omx * omy * tz, tx * omy * tz, omx * ty * tz, tx * ty * tz
        gx2 = (grad_flat[base, 0] * w000 + grad_flat[base + s_x, 0] * w100 + grad_flat[base + s_y, 0] * w010 + grad_flat[base + s_xy, 0] * w110
               + grad_flat[base + 1, 0] * w001 + grad_flat[base + s_x + 1, 0] * w101 + grad_flat[base + s_y + 1, 0] * w011 + grad_flat[base + s_xy + 1, 0] * w111)
        gy2 = (grad_flat[base, 1] * w000 + grad_flat[base + s_x, 1] * w100 + grad_flat[base + s_y, 1] * w010 + grad_flat[base + s_xy, 1] * w110
               + grad_flat[base + 1, 1] * w001 + grad_flat[base + s_x + 1, 1] * w101 + grad_flat[base + s_y + 1, 1] * w011 + grad_flat[base + s_xy + 1, 1] * w111)
        gz2 = (grad_flat[base, 2] * w000 + grad_flat[base + s_x, 2] * w100 + grad_flat[base + s_y, 2] * w010 + grad_flat[base + s_xy, 2] * w110
               + grad_flat[base + 1, 2] * w001 + grad_flat[base + s_x + 1, 2] * w101 + grad_flat[base + s_y + 1, 2] * w011 + grad_flat[base + s_xy + 1, 2] * w111)
        gn2 = math.sqrt(gx2 * gx2 + gy2 * gy2 + gz2 * gz2)
        if (gn2 < 1e-24):
          break
        finv = ds / gn2
        x += gx2 * finv
        y += gy2 * finv
        z += gz2 * finv

      if (assigned < 0):
        best_a = 0
        min_d2 = 1e30
        for a in range(n_att):
          dx, dy, dz = x - att_xyz[a, 0], y - att_xyz[a, 1], z - att_xyz[a, 2]
          d2 = dx * dx + dy * dy + dz * dz
          if (d2 < min_d2):
            min_d2 = d2
            best_a = a
        assigned = att_ids[best_a]
      out_att[pi] = assigned
    return out_att

  _ias_merge_numba_fns = (nb_build_tri_grid, nb_closest_on_tris, nb_deleted_stack_reach, nb_climb_grad3d_rk2)
  return _ias_merge_numba_fns


_qtaim_hot_numba_fns = None


def _get_qtaim_hot_numba_fns():
  global _qtaim_hot_numba_fns
  if (_qtaim_hot_numba_fns is not None):
    return _qtaim_hot_numba_fns
  info = _probe_numba()
  if (not info['available']):
    return None
  numba = info['module']

  @numba.njit(nogil=True, fastmath=False)
  def nb_spline_rho_grad_pt(px, py, pz, C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0):
    dx = px - r0[0]
    dy = py - r0[1]
    dz = pz - r0[2]
    ux = J[0, 0] * dx + J[0, 1] * dy + J[0, 2] * dz
    uy = J[1, 0] * dx + J[1, 1] * dy + J[1, 2] * dz
    uz = J[2, 0] * dx + J[2, 1] * dy + J[2, 2] * dz

    if (nx > 1):
      if pbc_x:
        fnx = float(nx)
        ux = ux - math.floor(ux / fnx) * fnx
        if (ux >= fnx) or (ux < 0.0):
          ux = 0.0
        ix0 = int(math.floor(ux))
        tx = ux - float(ix0)
      else:
        if (ux < 0.0):
          ux = 0.0
        elif (ux > float(nx - 1)):
          ux = float(nx - 1)
        ix0 = int(math.floor(ux))
        if (ix0 > nx - 2):
          ix0 = nx - 2
        tx = ux - float(ix0)
    else:
      ix0 = 0
      tx = 0.0

    if (ny > 1):
      if pbc_y:
        fny = float(ny)
        uy = uy - math.floor(uy / fny) * fny
        if (uy >= fny) or (uy < 0.0):
          uy = 0.0
        iy0 = int(math.floor(uy))
        ty = uy - float(iy0)
      else:
        if (uy < 0.0):
          uy = 0.0
        elif (uy > float(ny - 1)):
          uy = float(ny - 1)
        iy0 = int(math.floor(uy))
        if (iy0 > ny - 2):
          iy0 = ny - 2
        ty = uy - float(iy0)
    else:
      iy0 = 0
      ty = 0.0

    if (nz > 1):
      if pbc_z:
        fnz = float(nz)
        uz = uz - math.floor(uz / fnz) * fnz
        if (uz >= fnz) or (uz < 0.0):
          uz = 0.0
        iz0 = int(math.floor(uz))
        tz = uz - float(iz0)
      else:
        if (uz < 0.0):
          uz = 0.0
        elif (uz > float(nz - 1)):
          uz = float(nz - 1)
        iz0 = int(math.floor(uz))
        if (iz0 > nz - 2):
          iz0 = nz - 2
        tz = uz - float(iz0)
    else:
      iz0 = 0
      tz = 0.0

    om = 1.0 - tx
    t2 = tx * tx
    t3 = t2 * tx
    wx = (
      (om * om * om) / 6.0,
      (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
      (-3.0 * t3 + 3.0 * t2 + 3.0 * tx + 1.0) / 6.0,
      t3 / 6.0,
    )
    dwx = (
      -0.5 * om * om,
      0.5 * (3.0 * t2 - 4.0 * tx),
      0.5 * (-3.0 * t2 + 2.0 * tx + 1.0),
      0.5 * t2,
    )

    om = 1.0 - ty
    t2 = ty * ty
    t3 = t2 * ty
    wy = (
      (om * om * om) / 6.0,
      (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
      (-3.0 * t3 + 3.0 * t2 + 3.0 * ty + 1.0) / 6.0,
      t3 / 6.0,
    )
    dwy = (
      -0.5 * om * om,
      0.5 * (3.0 * t2 - 4.0 * ty),
      0.5 * (-3.0 * t2 + 2.0 * ty + 1.0),
      0.5 * t2,
    )

    om = 1.0 - tz
    t2 = tz * tz
    t3 = t2 * tz
    wz0 = (om * om * om) / 6.0
    wz1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    wz2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * tz + 1.0) / 6.0
    wz3 = t3 / 6.0
    dwz0 = -0.5 * om * om
    dwz1 = 0.5 * (3.0 * t2 - 4.0 * tz)
    dwz2 = 0.5 * (-3.0 * t2 + 2.0 * tz + 1.0)
    dwz3 = 0.5 * t2

    r_val = 0.0
    gu0 = 0.0
    gu1 = 0.0
    gu2 = 0.0
    for a in range(4):
      ia = ix0 + a
      pzy = 0.0
      pzdy = 0.0
      pdzy = 0.0
      for b in range(4):
        ib = iy0 + b
        c0 = C[ia, ib, iz0]
        c1 = C[ia, ib, iz0 + 1]
        c2 = C[ia, ib, iz0 + 2]
        c3 = C[ia, ib, iz0 + 3]
        pz = c0 * wz0 + c1 * wz1 + c2 * wz2 + c3 * wz3
        pdz = c0 * dwz0 + c1 * dwz1 + c2 * dwz2 + c3 * dwz3
        wyb = wy[b]
        pzy += pz * wyb
        pzdy += pz * dwy[b]
        pdzy += pdz * wyb
      wxa = wx[a]
      r_val += pzy * wxa
      gu0 += pzy * dwx[a]
      gu1 += pzdy * wxa
      gu2 += pdzy * wxa

    gx = gu0 * J[0, 0] + gu1 * J[1, 0] + gu2 * J[2, 0]
    gy = gu0 * J[0, 1] + gu1 * J[1, 1] + gu2 * J[2, 1]
    gz = gu0 * J[0, 2] + gu1 * J[1, 2] + gu2 * J[2, 2]

    if use_log:
      rt = math.exp(r_val)
      r_out = (rt - eps0) if (rt > eps0) else 0.0
      return (r_out, rt * gx, rt * gy, rt * gz)
    return (r_val, gx, gy, gz)

  @numba.njit(nogil=True, fastmath=False)
  def nb_clip_seg_box_pt(p0x, p0y, p0z, p1x, p1y, p1z, box_r0, box_J, bnx, bny, bnz, pbc_x, pbc_y, pbc_z):
    d0x, d0y, d0z = p0x - box_r0[0], p0y - box_r0[1], p0z - box_r0[2]
    d1x, d1y, d1z = p1x - box_r0[0], p1y - box_r0[1], p1z - box_r0[2]
    u0x = box_J[0, 0] * d0x + box_J[0, 1] * d0y + box_J[0, 2] * d0z
    u0y = box_J[1, 0] * d0x + box_J[1, 1] * d0y + box_J[1, 2] * d0z
    u0z = box_J[2, 0] * d0x + box_J[2, 1] * d0y + box_J[2, 2] * d0z
    u1x = box_J[0, 0] * d1x + box_J[0, 1] * d1y + box_J[0, 2] * d1z
    u1y = box_J[1, 0] * d1x + box_J[1, 1] * d1y + box_J[1, 2] * d1z
    u1z = box_J[2, 0] * d1x + box_J[2, 1] * d1y + box_J[2, 2] * d1z
    t_hit = 1.0
    if (not pbc_x):
      du = u1x - u0x
      hi = float(bnx - 1)
      if (u1x < 0.0) and (abs(du) > 1e-15):
        t_d = -u0x / du
        if (0.0 <= t_d < t_hit):
          t_hit = t_d
      elif (u1x > hi) and (abs(du) > 1e-15):
        t_d = (hi - u0x) / du
        if (0.0 <= t_d < t_hit):
          t_hit = t_d
    if (not pbc_y):
      du = u1y - u0y
      hi = float(bny - 1)
      if (u1y < 0.0) and (abs(du) > 1e-15):
        t_d = -u0y / du
        if (0.0 <= t_d < t_hit):
          t_hit = t_d
      elif (u1y > hi) and (abs(du) > 1e-15):
        t_d = (hi - u0y) / du
        if (0.0 <= t_d < t_hit):
          t_hit = t_d
    if (not pbc_z):
      du = u1z - u0z
      hi = float(bnz - 1)
      if (u1z < 0.0) and (abs(du) > 1e-15):
        t_d = -u0z / du
        if (0.0 <= t_d < t_hit):
          t_hit = t_d
      elif (u1z > hi) and (abs(du) > 1e-15):
        t_d = (hi - u0z) / du
        if (0.0 <= t_d < t_hit):
          t_hit = t_d
    return (
      p0x + t_hit * (p1x - p0x),
      p0y + t_hit * (p1y - p0y),
      p0z + t_hit * (p1z - p0z),
    )

  @numba.njit(nogil=True, fastmath=False)
  def nb_trace_spline_downhill_slice(starts, dirs_init, s0, s1,
                                     C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0,
                                     check_box, box_r0, box_J, bnx, bny, bnz, bpbc_x, bpbc_y, bpbc_z,
                                     check_iso, rho_bound, has_targets, stop_targets,
                                     max_steps, ds_base, has_max_d2, max_d2_arr,
                                     pts_buf, lens_out, hit_out):
    n_tgt = stop_targets.shape[0]
    ds_thr = max(0.065, ds_base / 0.30) + 1.0e-6
    hi_bx = float(bnx - 1)
    hi_by = float(bny - 1)
    hi_bz = float(bnz - 1)
    close_d2 = 0.018 * 0.018
    turn_d2 = 0.065 * 0.065

    for idx in range(s0, s1):
      loc = idx - s0
      sx, sy, sz = starts[idx, 0], starts[idx, 1], starts[idx, 2]
      cx, cy, cz = sx, sy, sz
      pdx, pdy, pdz = dirs_init[idx, 0], dirs_init[idx, 1], dirs_init[idx, 2]
      pts_buf[loc, 0, 0] = sx
      pts_buf[loc, 0, 1] = sy
      pts_buf[loc, 0, 2] = sz
      plen = 1
      hit_out[loc] = -1

      rho_cur, gx_cur, gy_cur, gz_cur = nb_spline_rho_grad_pt(
        cx, cy, cz, C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0
      )

      if check_iso and (not (rho_cur > rho_bound)):
        lens_out[loc] = plen
        continue
      if check_box:
        dbx, dby, dbz = cx - box_r0[0], cy - box_r0[1], cz - box_r0[2]
        u0x = box_J[0, 0] * dbx + box_J[0, 1] * dby + box_J[0, 2] * dbz
        u0y = box_J[1, 0] * dbx + box_J[1, 1] * dby + box_J[1, 2] * dbz
        u0z = box_J[2, 0] * dbx + box_J[2, 1] * dby + box_J[2, 2] * dbz
        if ((not bpbc_x) and ((u0x < 0.0) or (u0x > hi_bx))) or \
           ((not bpbc_y) and ((u0y < 0.0) or (u0y > hi_by))) or \
           ((not bpbc_z) and ((u0z < 0.0) or (u0z > hi_bz))):
          lens_out[loc] = plen
          continue

      min_dst = 1.0e30
      lb_dst = 1.0e30
      if has_targets:
        min_d2 = 1.0e30
        for t in range(n_tgt):
          tdx = cx - stop_targets[t, 0]
          tdy = cy - stop_targets[t, 1]
          tdz = cz - stop_targets[t, 2]
          d2 = tdx * tdx + tdy * tdy + tdz * tdz
          if (d2 < min_d2):
            min_d2 = d2
        min_dst = math.sqrt(min_d2)
        lb_dst = min_dst

      max_d2_i = max_d2_arr[idx] if has_max_d2 else 0.0

      for _ in range(max_steps):
        if has_targets and (lb_dst <= ds_thr):
          ds = min(ds_base, max(0.005, 0.30 * min_dst))
        else:
          ds = ds_base

        n1 = max(math.sqrt(gx_cur * gx_cur + gy_cur * gy_cur + gz_cur * gz_cur), 1.0e-30)
        k1x, k1y, k1z = -gx_cur / n1, -gy_cur / n1, -gz_cur / n1

        hds = 0.5 * ds
        _, g2x, g2y, g2z = nb_spline_rho_grad_pt(
          cx + hds * k1x, cy + hds * k1y, cz + hds * k1z,
          C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0
        )
        n2 = max(math.sqrt(g2x * g2x + g2y * g2y + g2z * g2z), 1.0e-30)
        k2x, k2y, k2z = -g2x / n2, -g2y / n2, -g2z / n2

        _, g3x, g3y, g3z = nb_spline_rho_grad_pt(
          cx + hds * k2x, cy + hds * k2y, cz + hds * k2z,
          C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0
        )
        n3 = max(math.sqrt(g3x * g3x + g3y * g3y + g3z * g3z), 1.0e-30)
        k3x, k3y, k3z = -g3x / n3, -g3y / n3, -g3z / n3

        _, g4x, g4y, g4z = nb_spline_rho_grad_pt(
          cx + ds * k3x, cy + ds * k3y, cz + ds * k3z,
          C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0
        )
        n4 = max(math.sqrt(g4x * g4x + g4y * g4y + g4z * g4z), 1.0e-30)
        k4x, k4y, k4z = -g4x / n4, -g4y / n4, -g4z / n4

        ds6 = ds / 6.0
        nx_p = cx + ds6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        ny_p = cy + ds6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        nz_p = cz + ds6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)

        rho_nxt, gx_nxt, gy_nxt, gz_nxt = nb_spline_rho_grad_pt(
          nx_p, ny_p, nz_p, C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0
        )
        gn_nxt = math.sqrt(gx_nxt * gx_nxt + gy_nxt * gy_nxt + gz_nxt * gz_nxt)
        dn_nxt = max(gn_nxt, 1.0e-30)
        ndx, ndy, ndz = -gx_nxt / dn_nxt, -gy_nxt / dn_nxt, -gz_nxt / dn_nxt

        if check_box:
          dbx, dby, dbz = nx_p - box_r0[0], ny_p - box_r0[1], nz_p - box_r0[2]
          u1x = box_J[0, 0] * dbx + box_J[0, 1] * dby + box_J[0, 2] * dbz
          u1y = box_J[1, 0] * dbx + box_J[1, 1] * dby + box_J[1, 2] * dbz
          u1z = box_J[2, 0] * dbx + box_J[2, 1] * dby + box_J[2, 2] * dbz
          if ((not bpbc_x) and ((u1x < 0.0) or (u1x > hi_bx))) or \
             ((not bpbc_y) and ((u1y < 0.0) or (u1y > hi_by))) or \
             ((not bpbc_z) and ((u1z < 0.0) or (u1z > hi_bz))):
            pcx, pcy, pcz = nb_clip_seg_box_pt(
              cx, cy, cz, nx_p, ny_p, nz_p, box_r0, box_J, bnx, bny, bnz, bpbc_x, bpbc_y, bpbc_z
            )
            if check_iso:
              r_clip, _, _, _ = nb_spline_rho_grad_pt(
                pcx, pcy, pcz, C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0
              )
              if (r_clip <= rho_bound) and (rho_cur > r_clip):
                t_iso = min(1.0, max(0.0, (rho_cur - rho_bound) / max(1.0e-30, rho_cur - r_clip)))
                pcx = cx + t_iso * (pcx - cx)
                pcy = cy + t_iso * (pcy - cy)
                pcz = cz + t_iso * (pcz - cz)
            pts_buf[loc, plen, 0] = pcx
            pts_buf[loc, plen, 1] = pcy
            pts_buf[loc, plen, 2] = pcz
            plen += 1
            break

        if check_iso and (rho_nxt <= rho_bound):
          t_iso = min(1.0, max(0.0, (rho_cur - rho_bound) / max(1.0e-30, rho_cur - rho_nxt)))
          pmx = cx + t_iso * (nx_p - cx)
          pmy = cy + t_iso * (ny_p - cy)
          pmz = cz + t_iso * (nz_p - cz)
          r_mid, _, _, _ = nb_spline_rho_grad_pt(
            pmx, pmy, pmz, C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0
          )
          if (r_mid > rho_bound) and (r_mid > rho_nxt):
            t2 = min(1.0, max(0.0, (r_mid - rho_bound) / max(1.0e-30, r_mid - rho_nxt)))
            pex = pmx + t2 * (nx_p - pmx)
            pey = pmy + t2 * (ny_p - pmy)
            pez = pmz + t2 * (nz_p - pmz)
          elif (r_mid < rho_bound) and (rho_cur > r_mid):
            t2 = min(1.0, max(0.0, (rho_cur - rho_bound) / max(1.0e-30, rho_cur - r_mid)))
            pex = cx + t2 * (pmx - cx)
            pey = cy + t2 * (pmy - cy)
            pez = cz + t2 * (pmz - cz)
          else:
            pex, pey, pez = pmx, pmy, pmz
          pts_buf[loc, plen, 0] = pex
          pts_buf[loc, plen, 1] = pey
          pts_buf[loc, plen, 2] = pez
          plen += 1
          break

        if has_targets:
          step_dx, step_dy, step_dz = nx_p - cx, ny_p - cy, nz_p - cz
          lb_nxt = lb_dst - math.sqrt(step_dx * step_dx + step_dy * step_dy + step_dz * step_dz)
          if (lb_nxt > ds_thr):
            lb_dst = lb_nxt
          else:
            best_t = 0
            best_d2 = 1.0e30
            for t in range(n_tgt):
              tdx = nx_p - stop_targets[t, 0]
              tdy = ny_p - stop_targets[t, 1]
              tdz = nz_p - stop_targets[t, 2]
              d2 = tdx * tdx + tdy * tdy + tdz * tdz
              if (d2 < best_d2):
                best_d2 = d2
                best_t = t
            if (best_d2 < close_d2):
              if (best_d2 > 1.0e-8):
                pts_buf[loc, plen, 0] = nx_p
                pts_buf[loc, plen, 1] = ny_p
                pts_buf[loc, plen, 2] = nz_p
                plen += 1
              pts_buf[loc, plen, 0] = stop_targets[best_t, 0]
              pts_buf[loc, plen, 1] = stop_targets[best_t, 1]
              pts_buf[loc, plen, 2] = stop_targets[best_t, 2]
              plen += 1
              hit_out[loc] = best_t
              break
            if (best_d2 < turn_d2):
              if ((pdx * ndx + pdy * ndy + pdz * ndz) < 0.0):
                pts_buf[loc, plen, 0] = stop_targets[best_t, 0]
                pts_buf[loc, plen, 1] = stop_targets[best_t, 1]
                pts_buf[loc, plen, 2] = stop_targets[best_t, 2]
                plen += 1
                hit_out[loc] = best_t
                break
            min_dst = math.sqrt(best_d2)
            lb_dst = min_dst

        pts_buf[loc, plen, 0] = nx_p
        pts_buf[loc, plen, 1] = ny_p
        pts_buf[loc, plen, 2] = nz_p
        plen += 1

        stag = (gn_nxt < 1.0e-11) or (rho_nxt < 1.0e-9)
        if (not stag) and has_max_d2:
          ddx, ddy, ddz = nx_p - sx, ny_p - sy, nz_p - sz
          if ((ddx * ddx + ddy * ddy + ddz * ddz) >= max_d2_i):
            stag = True
        if stag:
          break

        cx, cy, cz = nx_p, ny_p, nz_p
        pdx, pdy, pdz = ndx, ndy, ndz
        rho_cur = rho_nxt
        gx_cur, gy_cur, gz_cur = gx_nxt, gy_nxt, gz_nxt

      lens_out[loc] = plen

  @numba.njit(nogil=True, fastmath=False)
  def nb_triangulate_ias_sheet(verts, vids, slit_after_arr, max_cross_chord):
    nr = vids.shape[0]
    n_ring_pts = vids.shape[1]
    max_tris = nr * (1 + 2 * max(0, n_ring_pts - 1))
    out_tris = np.empty((max_tris, 3), dtype=np.int32)
    cnt = 0
    v0x, v0y, v0z = verts[0, 0], verts[0, 1], verts[0, 2]

    for r_i in range(nr):
      if slit_after_arr[r_i]:
        continue
      r_j = (r_i + 1) % nr
      v0_i = vids[r_i, 0]
      v0_j = vids[r_j, 0]
      if (v0_i >= 0) and (v0_j >= 0) and (v0_i != v0_j):
        dx = verts[v0_j, 0] - verts[v0_i, 0]
        dy = verts[v0_j, 1] - verts[v0_i, 1]
        dz = verts[v0_j, 2] - verts[v0_i, 2]
        if (math.sqrt(dx * dx + dy * dy + dz * dz) <= max_cross_chord):
          ux, uy, uz = verts[v0_i, 0] - v0x, verts[v0_i, 1] - v0y, verts[v0_i, 2] - v0z
          vx, vy, vz = verts[v0_j, 0] - v0x, verts[v0_j, 1] - v0y, verts[v0_j, 2] - v0z
          cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
          if (math.sqrt(cx * cx + cy * cy + cz * cz) > 1.0e-12):
            out_tris[cnt, 0], out_tris[cnt, 1], out_tris[cnt, 2] = 0, v0_i, v0_j
            cnt += 1

      for s in range(n_ring_pts - 1):
        a0 = vids[r_i, s]
        a1 = vids[r_i, s + 1]
        b0 = vids[r_j, s]
        b1 = vids[r_j, s + 1]
        if (a0 < 0) or (a1 < 0) or (b0 < 0) or (b1 < 0):
          continue
        if (a0 == b0) and (a1 == b1):
          continue
        a0x, a0y, a0z = verts[a0, 0], verts[a0, 1], verts[a0, 2]
        a1x, a1y, a1z = verts[a1, 0], verts[a1, 1], verts[a1, 2]
        b0x, b0y, b0z = verts[b0, 0], verts[b0, 1], verts[b0, 2]
        b1x, b1y, b1z = verts[b1, 0], verts[b1, 1], verts[b1, 2]

        if (a1 == b1):
          if (a0 != b0) and (a0 != a1) and (b0 != a1):
            dx, dy, dz = b0x - a0x, b0y - a0y, b0z - a0z
            if (math.sqrt(dx * dx + dy * dy + dz * dz) <= max_cross_chord):
              ux, uy, uz = a1x - a0x, a1y - a0y, a1z - a0z
              cx, cy, cz = uy * dz - uz * dy, uz * dx - ux * dz, ux * dy - uy * dx
              if (math.sqrt(cx * cx + cy * cy + cz * cz) > 1.0e-12):
                out_tris[cnt, 0], out_tris[cnt, 1], out_tris[cnt, 2] = a0, a1, b0
                cnt += 1
          continue

        if (a0 == b0):
          if (a1 != b1) and (a0 != a1) and (a0 != b1):
            dx, dy, dz = b1x - a1x, b1y - a1y, b1z - a1z
            if (math.sqrt(dx * dx + dy * dy + dz * dz) <= max_cross_chord):
              ux, uy, uz = a1x - a0x, a1y - a0y, a1z - a0z
              vx, vy, vz = b1x - a0x, b1y - a0y, b1z - a0z
              cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
              if (math.sqrt(cx * cx + cy * cy + cz * cz) > 1.0e-12):
                out_tris[cnt, 0], out_tris[cnt, 1], out_tris[cnt, 2] = a0, a1, b1
                cnt += 1
          continue

        dx0, dy0, dz0 = b0x - a0x, b0y - a0y, b0z - a0z
        dx1, dy1, dz1 = b1x - a1x, b1y - a1y, b1z - a1z
        w0 = math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0)
        w1 = math.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1)
        if (max(w0, w1) > max_cross_chord):
          continue

        # Diagonal 1: (a0, a1, b0) & (b0, a1, b1)
        ea_x, ea_y, ea_z = a1x - a0x, a1y - a0y, a1z - a0z
        n1ax = ea_y * dz0 - ea_z * dy0
        n1ay = ea_z * dx0 - ea_x * dz0
        n1az = ea_x * dy0 - ea_y * dx0
        l1_a = math.sqrt(n1ax * n1ax + n1ay * n1ay + n1az * n1az)

        eb_x, eb_y, eb_z = a1x - b0x, a1y - b0y, a1z - b0z
        ec_x, ec_y, ec_z = b1x - b0x, b1y - b0y, b1z - b0z
        n1bx = eb_y * ec_z - eb_z * ec_y
        n1by = eb_z * ec_x - eb_x * ec_z
        n1bz = eb_x * ec_y - eb_y * ec_x
        l1_b = math.sqrt(n1bx * n1bx + n1by * n1by + n1bz * n1bz)
        if (l1_a > 1.0e-12) and (l1_b > 1.0e-12):
          d1 = (n1ax * n1bx + n1ay * n1by + n1az * n1bz) / max(l1_a * l1_b, 1.0e-30)
        else:
          d1 = -2.0

        # Diagonal 2: (a0, a1, b1) & (a0, b1, b0)
        ed_x, ed_y, ed_z = b1x - a0x, b1y - a0y, b1z - a0z
        n2ax = ea_y * ed_z - ea_z * ed_y
        n2ay = ea_z * ed_x - ea_x * ed_z
        n2az = ea_x * ed_y - ea_y * ed_x
        l2_a = math.sqrt(n2ax * n2ax + n2ay * n2ay + n2az * n2az)

        n2bx = ed_y * dz0 - ed_z * dy0
        n2by = ed_z * dx0 - ed_x * dz0
        n2bz = ed_x * dy0 - ed_y * dx0
        l2_b = math.sqrt(n2bx * n2bx + n2by * n2by + n2bz * n2bz)
        if (l2_a > 1.0e-12) and (l2_b > 1.0e-12):
          d2 = (n2ax * n2bx + n2ay * n2by + n2az * n2bz) / max(l2_a * l2_b, 1.0e-30)
        else:
          d2 = -2.0

        ok1 = (d1 > 0.35)
        ok2 = (d2 > 0.35)
        if ok1 and (not ok2):
          use_d1 = True
        elif ok2 and (not ok1):
          use_d1 = False
        elif (not ok1) and (not ok2) and (max(d1, d2) > -1.5):
          use_d1 = (d1 >= d2)
        else:
          len_d1 = math.sqrt(eb_x * eb_x + eb_y * eb_y + eb_z * eb_z)
          len_d2 = math.sqrt(ed_x * ed_x + ed_y * ed_y + ed_z * ed_z)
          use_d1 = (len_d1 <= len_d2)

        if use_d1:
          if (a0 != a1) and (a1 != b0) and (a0 != b0) and (l1_a > 1.0e-12):
            out_tris[cnt, 0], out_tris[cnt, 1], out_tris[cnt, 2] = a0, a1, b0
            cnt += 1
          if (b0 != a1) and (a1 != b1) and (b0 != b1) and (l1_b > 1.0e-12):
            out_tris[cnt, 0], out_tris[cnt, 1], out_tris[cnt, 2] = b0, a1, b1
            cnt += 1
        else:
          if (a0 != a1) and (a1 != b1) and (a0 != b1) and (l2_a > 1.0e-12):
            out_tris[cnt, 0], out_tris[cnt, 1], out_tris[cnt, 2] = a0, a1, b1
            cnt += 1
          if (a0 != b1) and (b1 != b0) and (a0 != b0) and (l2_b > 1.0e-12):
            out_tris[cnt, 0], out_tris[cnt, 1], out_tris[cnt, 2] = a0, b1, b0
            cnt += 1

    return out_tris[:cnt].copy()

  @numba.njit(nogil=True, fastmath=False)
  def nb_closest_away_range(pts, p_start, p_end, bx, by, bz, tx, ty, tz, min_leave, max_reach):
    n_p = p_end - p_start
    i_s = p_start
    i_e = p_end
    if (n_p > 3):
      ml2 = min_leave * min_leave
      mr2 = max_reach * max_reach
      first_m = -1
      last_m = -1
      cnt_m = 0
      for p in range(p_start, p_end):
        dx = pts[p, 0] - bx
        dy = pts[p, 1] - by
        dz = pts[p, 2] - bz
        d2_b = dx * dx + dy * dy + dz * dz
        if (d2_b >= ml2) and (d2_b <= mr2):
          if (first_m < 0):
            first_m = p
          last_m = p
          cnt_m += 1
      if (cnt_m >= 2):
        i_s = first_m
        i_e = last_m + 1

    if ((i_e - i_s) <= 1):
      qx, qy, qz = pts[i_s, 0], pts[i_s, 1], pts[i_s, 2]
      dx, dy, dz = qx - tx, qy - ty, qz - tz
      return (math.sqrt(dx * dx + dy * dy + dz * dz), qx, qy, qz, i_s - p_start)

    best_d2 = 1.0e30
    best_qx, best_qy, best_qz = pts[i_s, 0], pts[i_s, 1], pts[i_s, 2]
    best_ci = (i_s - p_start) + 1
    for s in range(i_s, i_e - 1):
      p0x, p0y, p0z = pts[s, 0], pts[s, 1], pts[s, 2]
      sx, sy, sz = pts[s + 1, 0] - p0x, pts[s + 1, 1] - p0y, pts[s + 1, 2] - p0z
      slen2 = sx * sx + sy * sy + sz * sz
      if (slen2 > 1.0e-24):
        t = ((tx - p0x) * sx + (ty - p0y) * sy + (tz - p0z) * sz) / slen2
        if (t < 0.0):
          t = 0.0
        elif (t > 1.0):
          t = 1.0
      else:
        t = 0.0
      qx = p0x + t * sx
      qy = p0y + t * sy
      qz = p0z + t * sz
      dx, dy, dz = qx - tx, qy - ty, qz - tz
      d2 = dx * dx + dy * dy + dz * dz
      if (d2 < best_d2):
        best_d2 = d2
        best_qx, best_qy, best_qz = qx, qy, qz
        best_ci = (s - p_start) + 1
    return (math.sqrt(best_d2), best_qx, best_qy, best_qz, best_ci)

  @numba.njit(nogil=True, fastmath=False)
  def nb_scan_ring_brackets(flat_pts, poly_offsets, bcp_xyz, rcp_targets, rcp_nvecs, min_leaves, max_reaches):
    n_th = poly_offsets.shape[0] - 1
    n_rcp = rcp_targets.shape[0]
    dists_all = np.empty((n_rcp, n_th), dtype=np.float64)
    sigs_all = np.empty((n_rcp, n_th), dtype=np.float64)
    bx, by, bz = bcp_xyz[0], bcp_xyz[1], bcp_xyz[2]
    for r in range(n_rcp):
      tx, ty, tz = rcp_targets[r, 0], rcp_targets[r, 1], rcp_targets[r, 2]
      nx_v, ny_v, nz_v = rcp_nvecs[r, 0], rcp_nvecs[r, 1], rcp_nvecs[r, 2]
      ml = min_leaves[r]
      mr = max_reaches[r]
      for k in range(n_th):
        dk, qx, qy, qz, _ = nb_closest_away_range(
          flat_pts, poly_offsets[k], poly_offsets[k + 1], bx, by, bz, tx, ty, tz, ml, mr
        )
        dists_all[r, k] = dk
        sigs_all[r, k] = (qx - tx) * nx_v + (qy - ty) * ny_v + (qz - tz) * nz_v
    return (dists_all, sigs_all)

  @numba.njit(nogil=True, fastmath=False)
  def nb_bisect_closest_away(flat_pts, poly_offsets, bcp_xyz_arr, target_arr, nvec_arr, min_leaves, max_reaches):
    m = poly_offsets.shape[0] - 1
    dks = np.empty(m, dtype=np.float64)
    sigs = np.empty(m, dtype=np.float64)
    cis = np.empty(m, dtype=np.int32)
    for k in range(m):
      tx, ty, tz = target_arr[k, 0], target_arr[k, 1], target_arr[k, 2]
      dk, qx, qy, qz, ci = nb_closest_away_range(
        flat_pts, poly_offsets[k], poly_offsets[k + 1],
        bcp_xyz_arr[k, 0], bcp_xyz_arr[k, 1], bcp_xyz_arr[k, 2],
        tx, ty, tz, min_leaves[k], max_reaches[k]
      )
      dks[k] = dk
      sigs[k] = (qx - tx) * nvec_arr[k, 0] + (qy - ty) * nvec_arr[k, 1] + (qz - tz) * nvec_arr[k, 2]
      cis[k] = ci
    return (dks, sigs, cis)

  @numba.njit(nogil=True, fastmath=False)
  def nb_trace_on_g3d_slice(pts_w0, s0, s1, grad_flat, r0, J_grid,
                            nx, ny, nz, gnx_c, gny_c, gnz_c, pbc_x, pbc_y, pbc_z,
                            att_xyz, att_ids_exp, r_trap_trace2,
                            has_safe, safe_mask, ga_lookup, safe_disp2, max_steps, out_ass):
    n_att = att_ids_exp.shape[0]
    s_x = gny_c * gnz_c
    s_y = gnz_c
    s_xy = s_x + s_y
    fnx = float(nx)
    fny = float(ny)
    fnz = float(nz)
    hi_x = max(0.0, float(gnx_c) - 1.000001)
    hi_y = max(0.0, float(gny_c) - 1.000001)
    hi_z = max(0.0, float(gnz_c) - 1.000001)
    max_ix = max(0, gnx_c - 2)
    max_iy = max(0, gny_c - 2)
    max_iz = max(0, gnz_c - 2)

    for pi in range(s0, s1):
      x0, y0, z0 = pts_w0[pi, 0], pts_w0[pi, 1], pts_w0[pi, 2]
      x, y, z = x0, y0, z0
      assigned = -1
      for st_i in range(max_steps):
        best_a = 0
        min_d2 = 1.0e30
        for a in range(n_att):
          dx, dy, dz = x - att_xyz[a, 0], y - att_xyz[a, 1], z - att_xyz[a, 2]
          d2 = dx * dx + dy * dy + dz * dz
          if (d2 < min_d2):
            min_d2 = d2
            best_a = a
        if (min_d2 <= r_trap_trace2[best_a]):
          assigned = att_ids_exp[best_a]
          break

        if has_safe and (st_i >= 4):
          ddx, ddy, ddz = x - x0, y - y0, z - z0
          if ((ddx * ddx + ddy * ddy + ddz * ddz) >= safe_disp2):
            rx, ry, rz = x - r0[0], y - r0[1], z - r0[2]
            scx = J_grid[0, 0] * rx + J_grid[0, 1] * ry + J_grid[0, 2] * rz
            scy = J_grid[1, 0] * rx + J_grid[1, 1] * ry + J_grid[1, 2] * rz
            scz = J_grid[2, 0] * rx + J_grid[2, 1] * ry + J_grid[2, 2] * rz
            ir = (int(round(scx)) % nx) if pbc_x else min(max(int(round(scx)), 0), nx - 1)
            jr = (int(round(scy)) % ny) if pbc_y else min(max(int(round(scy)), 0), ny - 1)
            kr = (int(round(scz)) % nz) if pbc_z else min(max(int(round(scz)), 0), nz - 1)
            if safe_mask[ir, jr, kr]:
              assigned = ga_lookup[ir, jr, kr]
              break

        ds_cap = 0.08 if (st_i < 6) else (0.20 if (st_i < 18) else 0.30)
        ds = min(ds_cap, max(0.03, 0.38 * math.sqrt(min_d2)))

        rx, ry, rz = x - r0[0], y - r0[1], z - r0[2]
        u = J_grid[0, 0] * rx + J_grid[0, 1] * ry + J_grid[0, 2] * rz
        v = J_grid[1, 0] * rx + J_grid[1, 1] * ry + J_grid[1, 2] * rz
        w = J_grid[2, 0] * rx + J_grid[2, 1] * ry + J_grid[2, 2] * rz
        if pbc_x:
          u = u - math.floor(u / fnx) * fnx
          if (u >= fnx) or (u < 0.0):
            u = 0.0
        else:
          u = min(max(u, 0.0), hi_x)
        if pbc_y:
          v = v - math.floor(v / fny) * fny
          if (v >= fny) or (v < 0.0):
            v = 0.0
        else:
          v = min(max(v, 0.0), hi_y)
        if pbc_z:
          w = w - math.floor(w / fnz) * fnz
          if (w >= fnz) or (w < 0.0):
            w = 0.0
        else:
          w = min(max(w, 0.0), hi_z)
        i0 = min(max(int(math.floor(u)), 0), max_ix)
        j0 = min(max(int(math.floor(v)), 0), max_iy)
        k0 = min(max(int(math.floor(w)), 0), max_iz)
        tx, ty, tz = u - float(i0), v - float(j0), w - float(k0)
        omx, omy, omz = 1.0 - tx, 1.0 - ty, 1.0 - tz
        base = (i0 * gny_c + j0) * gnz_c + k0
        w000, w100, w010, w110 = omx * omy * omz, tx * omy * omz, omx * ty * omz, tx * ty * omz
        w001, w101, w011, w111 = omx * omy * tz, tx * omy * tz, omx * ty * tz, tx * ty * tz
        gx1 = (grad_flat[base, 0] * w000 + grad_flat[base + s_x, 0] * w100 + grad_flat[base + s_y, 0] * w010 + grad_flat[base + s_xy, 0] * w110
               + grad_flat[base + 1, 0] * w001 + grad_flat[base + s_x + 1, 0] * w101 + grad_flat[base + s_y + 1, 0] * w011 + grad_flat[base + s_xy + 1, 0] * w111)
        gy1 = (grad_flat[base, 1] * w000 + grad_flat[base + s_x, 1] * w100 + grad_flat[base + s_y, 1] * w010 + grad_flat[base + s_xy, 1] * w110
               + grad_flat[base + 1, 1] * w001 + grad_flat[base + s_x + 1, 1] * w101 + grad_flat[base + s_y + 1, 1] * w011 + grad_flat[base + s_xy + 1, 1] * w111)
        gz1 = (grad_flat[base, 2] * w000 + grad_flat[base + s_x, 2] * w100 + grad_flat[base + s_y, 2] * w010 + grad_flat[base + s_xy, 2] * w110
               + grad_flat[base + 1, 2] * w001 + grad_flat[base + s_x + 1, 2] * w101 + grad_flat[base + s_y + 1, 2] * w011 + grad_flat[base + s_xy + 1, 2] * w111)
        gn1 = max(math.sqrt(gx1 * gx1 + gy1 * gy1 + gz1 * gz1), 1.0e-30)
        u1x, u1y, u1z = gx1 / gn1, gy1 / gn1, gz1 / gn1

        if (st_i < 10):
          xm, ym, zm = x + 0.5 * ds * u1x, y + 0.5 * ds * u1y, z + 0.5 * ds * u1z
          rx, ry, rz = xm - r0[0], ym - r0[1], zm - r0[2]
          u = J_grid[0, 0] * rx + J_grid[0, 1] * ry + J_grid[0, 2] * rz
          v = J_grid[1, 0] * rx + J_grid[1, 1] * ry + J_grid[1, 2] * rz
          w = J_grid[2, 0] * rx + J_grid[2, 1] * ry + J_grid[2, 2] * rz
          if pbc_x:
            u = u - math.floor(u / fnx) * fnx
            if (u >= fnx) or (u < 0.0):
              u = 0.0
          else:
            u = min(max(u, 0.0), hi_x)
          if pbc_y:
            v = v - math.floor(v / fny) * fny
            if (v >= fny) or (v < 0.0):
              v = 0.0
          else:
            v = min(max(v, 0.0), hi_y)
          if pbc_z:
            w = w - math.floor(w / fnz) * fnz
            if (w >= fnz) or (w < 0.0):
              w = 0.0
          else:
            w = min(max(w, 0.0), hi_z)
          i0 = min(max(int(math.floor(u)), 0), max_ix)
          j0 = min(max(int(math.floor(v)), 0), max_iy)
          k0 = min(max(int(math.floor(w)), 0), max_iz)
          tx, ty, tz = u - float(i0), v - float(j0), w - float(k0)
          omx, omy, omz = 1.0 - tx, 1.0 - ty, 1.0 - tz
          base = (i0 * gny_c + j0) * gnz_c + k0
          w000, w100, w010, w110 = omx * omy * omz, tx * omy * omz, omx * ty * omz, tx * ty * omz
          w001, w101, w011, w111 = omx * omy * tz, tx * omy * tz, omx * ty * tz, tx * ty * tz
          gx2 = (grad_flat[base, 0] * w000 + grad_flat[base + s_x, 0] * w100 + grad_flat[base + s_y, 0] * w010 + grad_flat[base + s_xy, 0] * w110
                 + grad_flat[base + 1, 0] * w001 + grad_flat[base + s_x + 1, 0] * w101 + grad_flat[base + s_y + 1, 0] * w011 + grad_flat[base + s_xy + 1, 0] * w111)
          gy2 = (grad_flat[base, 1] * w000 + grad_flat[base + s_x, 1] * w100 + grad_flat[base + s_y, 1] * w010 + grad_flat[base + s_xy, 1] * w110
                 + grad_flat[base + 1, 1] * w001 + grad_flat[base + s_x + 1, 1] * w101 + grad_flat[base + s_y + 1, 1] * w011 + grad_flat[base + s_xy + 1, 1] * w111)
          gz2 = (grad_flat[base, 2] * w000 + grad_flat[base + s_x, 2] * w100 + grad_flat[base + s_y, 2] * w010 + grad_flat[base + s_xy, 2] * w110
                 + grad_flat[base + 1, 2] * w001 + grad_flat[base + s_x + 1, 2] * w101 + grad_flat[base + s_y + 1, 2] * w011 + grad_flat[base + s_xy + 1, 2] * w111)
          gn2 = max(math.sqrt(gx2 * gx2 + gy2 * gy2 + gz2 * gz2), 1.0e-30)
          x += ds * (gx2 / gn2)
          y += ds * (gy2 / gn2)
          z += ds * (gz2 / gn2)
        else:
          x += ds * u1x
          y += ds * u1y
          z += ds * u1z

      if (assigned < 0):
        best_a = 0
        min_d2 = 1.0e30
        for a in range(n_att):
          dx, dy, dz = x - att_xyz[a, 0], y - att_xyz[a, 1], z - att_xyz[a, 2]
          d2 = dx * dx + dy * dy + dz * dz
          if (d2 < min_d2):
            min_d2 = d2
            best_a = a
        assigned = att_ids_exp[best_a]
      out_ass[pi] = assigned

  @numba.njit(nogil=True, fastmath=False)
  def nb_trace_spline_attractors_slice(pts_in, s0, s1,
                                       C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0,
                                       att_xyz, att_global_ids, r_trap2, r_core, max_steps, out_res):
    n_att = att_global_ids.shape[0]
    for pi in range(s0, s1):
      x, y, z = pts_in[pi, 0], pts_in[pi, 1], pts_in[pi, 2]
      assigned = -1
      for step_i in range(max_steps):
        bl = 0
        md2 = 1.0e30
        for a in range(n_att):
          dx, dy, dz = x - att_xyz[a, 0], y - att_xyz[a, 1], z - att_xyz[a, 2]
          d2 = dx * dx + dy * dy + dz * dz
          if (d2 < md2):
            md2 = d2
            bl = a
        if (md2 <= r_trap2[bl]):
          assigned = att_global_ids[bl]
          break

        md = math.sqrt(md2)
        if (step_i < 10):
          ds_cap = 0.036
        elif (step_i < 22):
          ds_cap = 0.080
        elif (step_i < 44):
          ds_cap = 0.145
        else:
          ds_cap = 0.200
        ds = min(ds_cap, max(0.018, 0.32 * md))

        _, g1x, g1y, g1z = nb_spline_rho_grad_pt(
          x, y, z, C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0
        )
        gn1 = math.sqrt(g1x * g1x + g1y * g1y + g1z * g1z)
        if (gn1 < 1.0e-8):
          assigned = att_global_ids[bl]
          break
        u1x, u1y, u1z = g1x / gn1, g1y / gn1, g1z / gn1

        if (step_i >= 6) and (md <= r_core[bl]):
          tnx, tny, tnz = att_xyz[bl, 0] - x, att_xyz[bl, 1] - y, att_xyz[bl, 2] - z
          rcos = (u1x * tnx + u1y * tny + u1z * tnz) / max(md, 1.0e-30)
          if (rcos >= 0.92):
            assigned = att_global_ids[bl]
            break

        hds = 0.5 * ds
        _, g2x, g2y, g2z = nb_spline_rho_grad_pt(
          x + hds * u1x, y + hds * u1y, z + hds * u1z,
          C, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, use_log, eps0
        )
        gn2 = max(math.sqrt(g2x * g2x + g2y * g2y + g2z * g2z), 1.0e-30)
        x += ds * (g2x / gn2)
        y += ds * (g2y / gn2)
        z += ds * (g2z / gn2)

      if (assigned < 0):
        bl = 0
        md2 = 1.0e30
        for a in range(n_att):
          dx, dy, dz = x - att_xyz[a, 0], y - att_xyz[a, 1], z - att_xyz[a, 2]
          d2 = dx * dx + dy * dy + dz * dz
          if (d2 < md2):
            md2 = d2
            bl = a
        assigned = att_global_ids[bl]
      out_res[pi] = assigned

  @numba.njit(nogil=True, fastmath=False)
  def nb_regularize_cross_ring(pts_ring, sm_l, has_sm_l, sm_r, has_sm_r, blend_w, seam_scale, curv_3d, is_ccp):
    m_tot = pts_ring.shape[0]
    if (m_tot < 4) or (blend_w <= 1.0e-6):
      return
    segs_raw = np.empty(m_tot - 1, dtype=np.float64)
    for i in range(m_tot - 1):
      dx = pts_ring[i + 1, 0] - pts_ring[i, 0]
      dy = pts_ring[i + 1, 1] - pts_ring[i, 1]
      dz = pts_ring[i + 1, 2] - pts_ring[i, 2]
      segs_raw[i] = math.sqrt(dx * dx + dy * dy + dz * dz)
    med_seg = max(float(np.median(segs_raw)), 1.0e-4)

    cuts = np.empty(m_tot + 1, dtype=np.int32)
    cuts[0] = 0
    n_cuts = 1
    if (not is_ccp):
      jump_thr = max(0.85, 3.2 * med_seg)
      for k in range(m_tot - 1):
        if (segs_raw[k] > jump_thr):
          cuts[n_cuts] = k + 1
          n_cuts += 1
    cuts[n_cuts] = m_tot

    max_disp = max(0.08, min(0.24, 0.55 * med_seg))
    for ci in range(n_cuts):
      s0 = cuts[ci]
      s1 = cuts[ci + 1]
      m_r = s1 - s0
      if (m_r < 4):
        continue
      sub = pts_ring[s0:s1]
      orig_in = sub[1:m_r - 1].copy()
      psx, psy, psz = sub[0, 0], sub[0, 1], sub[0, 2]
      pex, pey, pez = sub[m_r - 1, 0], sub[m_r - 1, 1], sub[m_r - 1, 2]
      span_r2 = 0.0
      for i in range(1, m_r):
        dx, dy, dz = sub[i, 0] - psx, sub[i, 1] - psy, sub[i, 2] - psz
        d2 = dx * dx + dy * dy + dz * dz
        if (d2 > span_r2):
          span_r2 = d2
      span_r = max(math.sqrt(span_r2), 1.0e-9)
      if (span_r <= 1.0e-6):
        continue

      edx, edy, edz = pex - psx, pey - psy, pez - psz
      open_ends = (math.sqrt(edx * edx + edy * edy + edz * edz) > 0.15 * span_r)
      ref_rad = min(0.15, 0.35 * span_r)
      ref_rad2 = ref_rad * ref_rad
      turn_rad = min(0.10, 0.30 * span_r)
      seam_clear = (seam_scale * min(0.06, 0.05 * span_r)) if ((span_r > 0.35) and (seam_scale > 0.0)) else 0.0
      sc2 = seam_clear * seam_clear
      use_sm_l = has_sm_l and (s0 == 0) and (seam_clear > 0.0)
      use_sm_r = has_sm_r and (s1 == m_tot) and (seam_clear > 0.0)
      s_cap_lim = m_r if open_ends else max(2, m_r // 3)
      e_cap_lim = 0 if open_ends else min(m_r - 3, m_r - 1 - m_r // 3)

      j_ref_s = min(m_r - 1, max(1, m_r // 4))
      for j_c in range(1, m_r - 1):
        dx, dy, dz = sub[j_c, 0] - psx, sub[j_c, 1] - psy, sub[j_c, 2] - psz
        if ((dx * dx + dy * dy + dz * dz) >= ref_rad2):
          j_ref_s = j_c
          break
      dsx, dsy, dsz = sub[j_ref_s, 0] - psx, sub[j_ref_s, 1] - psy, sub[j_ref_s, 2] - psz

      j_ref_e = max(0, m_r - 1 - max(1, m_r // 4))
      for j_c in range(m_r - 2, 0, -1):
        dx, dy, dz = pex - sub[j_c, 0], pey - sub[j_c, 1], pez - sub[j_c, 2]
        if ((dx * dx + dy * dy + dz * dz) >= ref_rad2):
          j_ref_e = j_c
          break
      dex, dey, dez = pex - sub[j_ref_e, 0], pey - sub[j_ref_e, 1], pez - sub[j_ref_e, 2]

      q_buf = np.empty((m_r, 3), dtype=np.float64)
      q_idx = np.empty(m_r, dtype=np.float64)
      q_buf[0, 0], q_buf[0, 1], q_buf[0, 2] = psx, psy, psz
      q_idx[0] = 0.0
      nq = 1

      for j_p in range(1, m_r - 1):
        px, py, pz = sub[j_p, 0], sub[j_p, 1], sub[j_p, 2]
        if use_sm_l:
          skip_l = False
          for sl_i in range(sm_l.shape[0]):
            dx, dy, dz = sm_l[sl_i, 0] - px, sm_l[sl_i, 1] - py, sm_l[sl_i, 2] - pz
            if ((dx * dx + dy * dy + dz * dz) < sc2):
              skip_l = True
              break
          if skip_l:
            continue
        if use_sm_r:
          skip_r = False
          for sr_i in range(sm_r.shape[0]):
            dx, dy, dz = sm_r[sr_i, 0] - px, sm_r[sr_i, 1] - py, sm_r[sr_i, 2] - pz
            if ((dx * dx + dy * dy + dz * dz) < sc2):
              skip_r = True
              break
          if skip_r:
            continue
        if (j_p <= s_cap_lim):
          dx, dy, dz = px - psx, py - psy, pz - psz
          if ((dx * dx + dy * dy + dz * dz) < ref_rad2) and ((dx * dsx + dy * dsy + dz * dsz) <= 0.0):
            continue
        if (j_p >= e_cap_lim):
          dx, dy, dz = pex - px, pey - py, pez - pz
          if ((dx * dx + dy * dy + dz * dz) < ref_rad2) and ((dx * dex + dy * dey + dz * dez) <= 0.0):
            continue
        vpx, vpy, vpz = px - q_buf[nq - 1, 0], py - q_buf[nq - 1, 1], pz - q_buf[nq - 1, 2]
        d_prev = math.sqrt(vpx * vpx + vpy * vpy + vpz * vpz)
        if (d_prev <= 3.0e-4):
          continue
        if (nq >= 2):
          vbx = q_buf[nq - 1, 0] - q_buf[nq - 2, 0]
          vby = q_buf[nq - 1, 1] - q_buf[nq - 2, 1]
          vbz = q_buf[nq - 1, 2] - q_buf[nq - 2, 2]
          d_back = math.sqrt(vbx * vbx + vby * vby + vbz * vbz)
          dot_vb = vpx * vbx + vpy * vby + vpz * vbz
          if (dot_vb < -0.57 * d_prev * d_back) or ((min(d_prev, d_back) < turn_rad) and (dot_vb < -0.15 * d_prev * d_back)):
            continue
        q_buf[nq, 0], q_buf[nq, 1], q_buf[nq, 2] = px, py, pz
        q_idx[nq] = float(j_p)
        nq += 1

      while (nq >= 2):
        vlx, vly, vlz = pex - q_buf[nq - 1, 0], pey - q_buf[nq - 1, 1], pez - q_buf[nq - 1, 2]
        d_last = math.sqrt(vlx * vlx + vly * vly + vlz * vlz)
        if (d_last <= 3.0e-4):
          nq -= 1
          continue
        if open_ends:
          vbx = q_buf[nq - 1, 0] - q_buf[nq - 2, 0]
          vby = q_buf[nq - 1, 1] - q_buf[nq - 2, 1]
          vbz = q_buf[nq - 1, 2] - q_buf[nq - 2, 2]
          d_prev_q = math.sqrt(vbx * vbx + vby * vby + vbz * vbz)
          dot_vq = vlx * vbx + vly * vby + vlz * vbz
          if (dot_vq < -0.57 * d_last * d_prev_q) or ((min(d_last, d_prev_q) < turn_rad) and (dot_vq < -0.15 * d_last * d_prev_q)):
            nq -= 1
            continue
        break

      q_buf[nq, 0], q_buf[nq, 1], q_buf[nq, 2] = pex, pey, pez
      q_idx[nq] = float(m_r - 1)
      nq += 1

      seg_q = np.empty(nq - 1, dtype=np.float64)
      cum_q = np.empty(nq, dtype=np.float64)
      cum_q[0] = 0.0
      for i in range(nq - 1):
        dx = q_buf[i + 1, 0] - q_buf[i, 0]
        dy = q_buf[i + 1, 1] - q_buf[i, 1]
        dz = q_buf[i + 1, 2] - q_buf[i, 2]
        sl = math.sqrt(dx * dx + dy * dy + dz * dz)
        seg_q[i] = sl
        cum_q[i + 1] = cum_q[i] + sl
      len_q = cum_q[nq - 1]
      if (len_q <= 1.0e-9):
        continue

      n_in = m_r - 2
      tgt_q = np.empty(n_in, dtype=np.float64)
      if is_ccp:
        step_l = len_q / float(m_r - 1)
        for i in range(n_in):
          tgt_q[i] = float(i + 1) * step_l
      else:
        t_all = np.interp(np.arange(m_r, dtype=np.float64), q_idx[:nq], cum_q)
        t_tmp = np.empty(m_r, dtype=np.float64)
        for _ in range(2):
          t_tmp[0] = t_all[0]
          t_tmp[m_r - 1] = t_all[m_r - 1]
          for i in range(1, m_r - 1):
            t_tmp[i] = 0.25 * t_all[i - 1] + 0.50 * t_all[i] + 0.25 * t_all[i + 1]
          for i in range(1, m_r - 1):
            t_all[i] = t_tmp[i]
        for i in range(n_in):
          tgt_q[i] = t_all[i + 1]

      reg_lin = np.empty((n_in, 3), dtype=np.float64)
      for d in range(3):
        reg_lin[:, d] = np.interp(tgt_q, cum_q, q_buf[:nq, d])

      if (nq <= 2) or (curv_3d <= 1.0e-4):
        reg_in = reg_lin
      else:
        h_q = np.empty(nq - 1, dtype=np.float64)
        sec_q = np.empty((nq - 1, 3), dtype=np.float64)
        for i in range(nq - 1):
          hq = max(seg_q[i], 1.0e-12)
          h_q[i] = hq
          sec_q[i, 0] = (q_buf[i + 1, 0] - q_buf[i, 0]) / hq
          sec_q[i, 1] = (q_buf[i + 1, 1] - q_buf[i, 1]) / hq
          sec_q[i, 2] = (q_buf[i + 1, 2] - q_buf[i, 2]) / hq
        tan_q = np.empty((nq, 3), dtype=np.float64)
        for i in range(1, nq - 1):
          w0 = h_q[i] / (h_q[i - 1] + h_q[i])
          w1 = 1.0 - w0
          tan_q[i, 0] = w0 * sec_q[i - 1, 0] + w1 * sec_q[i, 0]
          tan_q[i, 1] = w0 * sec_q[i - 1, 1] + w1 * sec_q[i, 1]
          tan_q[i, 2] = w0 * sec_q[i - 1, 2] + w1 * sec_q[i, 2]
        for d in range(3):
          tan_q[0, d] = 1.5 * sec_q[0, d] - 0.5 * tan_q[1, d]
          tan_q[nq - 1, d] = 1.5 * sec_q[nq - 2, d] - 0.5 * tan_q[nq - 2, d]
        for i in range(nq):
          tn = math.sqrt(tan_q[i, 0] * tan_q[i, 0] + tan_q[i, 1] * tan_q[i, 1] + tan_q[i, 2] * tan_q[i, 2])
          sc_t = min(1.0, 1.25 / max(tn, 1.0e-12))
          tan_q[i, 0] *= sc_t
          tan_q[i, 1] *= sc_t
          tan_q[i, 2] *= sc_t

        reg_in = np.empty((n_in, 3), dtype=np.float64)
        k_cur = 0
        for i in range(n_in):
          tv = tgt_q[i]
          while (k_cur < nq - 2) and (cum_q[k_cur + 1] <= tv):
            k_cur += 1
          while (k_cur > 0) and (cum_q[k_cur] > tv):
            k_cur -= 1
          hk = h_q[k_cur]
          uq = min(max((tv - cum_q[k_cur]) / hk, 0.0), 1.0)
          u2 = uq * uq
          u3 = u2 * uq
          h00 = 2.0 * u3 - 3.0 * u2 + 1.0
          h10 = (u3 - 2.0 * u2 + uq) * hk
          h01 = -2.0 * u3 + 3.0 * u2
          h11 = (u3 - u2) * hk
          for d in range(3):
            rc = h00 * q_buf[k_cur, d] + h10 * tan_q[k_cur, d] + h01 * q_buf[k_cur + 1, d] + h11 * tan_q[k_cur + 1, d]
            reg_in[i, d] = rc if (curv_3d >= 0.999) else ((1.0 - curv_3d) * reg_lin[i, d] + curv_3d * rc)

      for i in range(n_in):
        rx = reg_in[i, 0]
        ry = reg_in[i, 1]
        rz = reg_in[i, 2]
        ox = orig_in[i, 0]
        oy = orig_in[i, 1]
        oz = orig_in[i, 2]
        if (not is_ccp):
          dvx, dvy, dvz = rx - ox, ry - oy, rz - oz
          dn = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
          if (dn > max_disp):
            sc_d = max_disp / max(dn, 1.0e-30)
            rx = ox + dvx * sc_d
            ry = oy + dvy * sc_d
            rz = oz + dvz * sc_d
        if (blend_w >= 0.999):
          pts_ring[s0 + 1 + i, 0] = rx
          pts_ring[s0 + 1 + i, 1] = ry
          pts_ring[s0 + 1 + i, 2] = rz
        else:
          omw = 1.0 - blend_w
          pts_ring[s0 + 1 + i, 0] = omw * ox + blend_w * rx
          pts_ring[s0 + 1 + i, 1] = omw * oy + blend_w * ry
          pts_ring[s0 + 1 + i, 2] = omw * oz + blend_w * rz

  _qtaim_hot_numba_fns = {
    'trace_spline_downhill': nb_trace_spline_downhill_slice,
    'triangulate_ias': nb_triangulate_ias_sheet,
    'scan_ring_brackets': nb_scan_ring_brackets,
    'bisect_closest_away': nb_bisect_closest_away,
    'trace_on_g3d': nb_trace_on_g3d_slice,
    'trace_spline_attractors': nb_trace_spline_attractors_slice,
    'regularize_cross_ring': nb_regularize_cross_ring,
  }
  return _qtaim_hot_numba_fns


# ==============================================================================
# 1. Unified Electron Density Field Evaluators (Analytical & 3D Cubic B-Spline)
# ==============================================================================

def _bspline_prefilter_1d(f, axis):
  f = np.moveaxis(np.asarray(f, dtype=np.float64), axis, 0)
  n = f.shape[0]
  rest_shape = f.shape[1:]
  f2 = f.reshape(n, -1)
  m = f2.shape[1]
  c = np.zeros((n + 2, m), dtype=np.float64)

  if (n == 1):
    c[:] = f2[0:1, :]
    return np.moveaxis(c.reshape((n + 2,) + rest_shape), 0, axis)

  if (n >= 4):
    d0 = 2.0 * f2[0] - 5.0 * f2[1] + 4.0 * f2[2] - f2[3]
    dn = 2.0 * f2[n - 1] - 5.0 * f2[n - 2] + 4.0 * f2[n - 3] - f2[n - 4]
  else:
    d0 = np.zeros(m, dtype=np.float64)
    dn = np.zeros(m, dtype=np.float64)

  c0 = f2[0] - d0 / 6.0
  cn1 = f2[n - 1] - dn / 6.0
  c[1] = c0
  c[n] = cn1

  n_int = n - 2
  if (n_int == 1):
    c[2] = (6.0 * f2[1] - c0 - cn1) / 4.0
  elif (n_int > 1):
    rhs = 6.0 * f2[1:n - 1].copy()
    rhs[0] -= c0
    rhs[-1] -= cn1
    denom = np.empty(n_int, dtype=np.float64)
    gam = np.empty(n_int, dtype=np.float64)
    sol = np.empty((n_int, m), dtype=np.float64)
    denom[0] = 4.0
    sol[0] = rhs[0] / 4.0
    for i in range(1, n_int):
      gam[i] = 1.0 / denom[i - 1]
      denom[i] = 4.0 - gam[i]
      sol[i] = (rhs[i] - sol[i - 1]) / denom[i]
    for i in range(n_int - 2, -1, -1):
      sol[i] -= gam[i + 1] * sol[i + 1]
    c[2:n] = sol

  c[0] = 2.0 * c[1] - c[2] + d0
  c[n + 1] = 2.0 * c[n] - c[n - 1] + dn
  return np.moveaxis(c.reshape((n + 2,) + rest_shape), 0, axis)


def _bspline_prefilter_1d_periodic(f, axis):
  f_m = np.moveaxis(np.asarray(f, dtype=np.float64), axis, 0)
  n = f_m.shape[0]
  rest_shape = f_m.shape[1:]
  if (n <= 1):
    c = np.repeat(f_m[0:1], n + 3, axis=0)
    return np.moveaxis(c, 0, axis)
  k = np.arange(n // 2 + 1, dtype=np.float64)
  eig = (4.0 + 2.0 * np.cos((2.0 * math.pi / float(n)) * k)) / 6.0
  c_core = np.fft.irfft(
    np.fft.rfft(f_m, axis=0) / eig.reshape((-1,) + (1,) * len(rest_shape)),
    n=n, axis=0,
  )
  c_pad = np.empty((n + 3,) + rest_shape, dtype=np.float64)
  c_pad[0] = c_core[-1]
  c_pad[1:n + 1] = c_core
  c_pad[n + 1] = c_core[0]
  c_pad[n + 2] = c_core[1]
  return np.moveaxis(c_pad, 0, axis)


def _bspline_prefilter_3d(vol, pbc=(False, False, False)):
  c = vol
  for ax in range(3):
    if pbc[ax]:
      c = _bspline_prefilter_1d_periodic(c, ax)
    else:
      c = _bspline_prefilter_1d(c, ax)
  return np.ascontiguousarray(c, dtype=np.float64)


def _sync_periodic_bspline_halo(C, ngrid, pbc):
  for ax in range(3):
    if pbc[ax]:
      n = int(ngrid[ax])
      s0 = [slice(None), slice(None), slice(None)]
      s1 = [slice(None), slice(None), slice(None)]
      s2 = [slice(None), slice(None), slice(None)]
      sn = [slice(None), slice(None), slice(None)]
      snp1 = [slice(None), slice(None), slice(None)]
      snp2 = [slice(None), slice(None), slice(None)]
      s0[ax], s1[ax], s2[ax] = 0, 1, 2
      sn[ax], snp1[ax], snp2[ax] = n, n + 1, n + 2
      C[tuple(s0)] = C[tuple(sn)]
      C[tuple(snp1)] = C[tuple(s1)]
      C[tuple(snp2)] = C[tuple(s2)]


def _bspline_weights(t, need_d2=False):
  om = 1.0 - t
  t2 = t * t
  t3 = t2 * t
  w = np.empty((t.shape[0], 4), dtype=np.float64)
  w[:, 0] = (om * om * om) / 6.0
  w[:, 1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
  w[:, 2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
  w[:, 3] = t3 / 6.0

  dw = np.empty((t.shape[0], 4), dtype=np.float64)
  dw[:, 0] = -0.5 * om * om
  dw[:, 1] = 0.5 * (3.0 * t2 - 4.0 * t)
  dw[:, 2] = 0.5 * (-3.0 * t2 + 2.0 * t + 1.0)
  dw[:, 3] = 0.5 * t2

  if (not need_d2):
    return (w, dw, None)

  d2w = np.empty((t.shape[0], 4), dtype=np.float64)
  d2w[:, 0] = om
  d2w[:, 1] = 3.0 * t - 2.0
  d2w[:, 2] = -3.0 * t + 1.0
  d2w[:, 3] = t
  return (w, dw, d2w)


QTAIM_ACCURACY_PRESETS = {
  'Low': {
    'seed_grid_max': 28,
    'seed_dedup': 0.14,
    'newton_max_iter': 28,
    'newton_tol': 1e-8,
    'rho_min': 5e-5,
    'path_ds': 0.080,
    'path_max_steps': 180,
    'ring_scan': 48,
    'ring_bisect': 9,
    'ias_base_rays': 36,
    'ias_subdiv_passes': 1,
    'ias_max_gap': 0.95,
    'ias_ds': 0.090,
    'ias_max_steps': 220,
    'ias_rad_samples': 30,
    'ias_merge_eps': 0.036,
    'grad_line_density': 8,
    'grad_start_radius': 1.5,
    'grad_init_step': 0.12,
    'grad_max_steps': 25,
  },
  'Medium': {
    'seed_grid_max': 38,
    'seed_dedup': 0.08,
    'newton_max_iter': 45,
    'newton_tol': 1e-10,
    'rho_min': 1e-5,
    'path_ds': 0.045,
    'path_max_steps': 260,
    'ring_scan': 96,
    'ring_bisect': 12,
    'ias_base_rays': 60,
    'ias_subdiv_passes': 2,
    'ias_max_gap': 0.65,
    'ias_ds': 0.055,
    'ias_max_steps': 260,
    'ias_rad_samples': 48,
    'ias_merge_eps': 0.022,
    'grad_line_density': 12,
    'grad_start_radius': 1.5,
    'grad_init_step': 0.10,
    'grad_max_steps': 35,
  },
  'High': {
    'seed_grid_max': 50,
    'seed_dedup': 0.06,
    'newton_max_iter': 60,
    'newton_tol': 1e-11,
    'rho_min': 3e-6,
    'path_ds': 0.028,
    'path_max_steps': 380,
    'ring_scan': 144,
    'ring_bisect': 15,
    'ias_base_rays': 90,
    'ias_subdiv_passes': 3,
    'ias_max_gap': 0.45,
    'ias_ds': 0.036,
    'ias_max_steps': 380,
    'ias_rad_samples': 68,
    'ias_merge_eps': 0.014,
    'grad_line_density': 15,
    'grad_start_radius': 1.5,
    'grad_init_step': 0.08,
    'grad_max_steps': 45,
  },
  'Ultra': {
    'seed_grid_max': 62,
    'seed_dedup': 0.045,
    'newton_max_iter': 75,
    'newton_tol': 1e-12,
    'rho_min': 1e-6,
    'path_ds': 0.018,
    'path_max_steps': 520,
    'ring_scan': 192,
    'ring_bisect': 18,
    'ias_base_rays': 120,
    'ias_subdiv_passes': 3,
    'ias_max_gap': 0.32,
    'ias_ds': 0.024,
    'ias_max_steps': 520,
    'ias_rad_samples': 92,
    'ias_merge_eps': 0.010,
    'grad_line_density': 20,
    'grad_start_radius': 1.5,
    'grad_init_step': 0.05,
    'grad_max_steps': 65,
  },
}


def _emit_progress(progress_fn, msg, pct=0):
  if (progress_fn is None):
    return
  try:
    progress_fn(msg)
  except TypeError:
    progress_fn(msg, pct)


def get_accuracy_params(level='Medium'):
  if isinstance(level, dict):
    out = dict(QTAIM_ACCURACY_PRESETS['Medium'])
    out.update(level)
    return out
  key = str(level or 'Medium').split()[0].capitalize()
  return dict(QTAIM_ACCURACY_PRESETS.get(key, QTAIM_ACCURACY_PRESETS['Medium']))


def list_state_densities(orb, is_grid=False):
  if (orb is None):
    return []

  if is_grid:
    items = []
    mos = getattr(orb, 'MO', None) or []
    for i, m in enumerate(mos):
      if isinstance(m, dict) and is_complex_orbital(m):
        continue
      lbl = m.get('label') if isinstance(m, dict) else None
      lbl_str = str(lbl) if (lbl is not None) else str(i + 1)
      low = lbl_str.lower()
      if (('dens' in low) or ('rho' in low)) and ('spin' not in low) and ('diff' not in low) and ('trans' not in low):
        items.append(('Grid', i, lbl_str))
    if (not items) and (len(mos) == 1) and (not (isinstance(mos[0], dict) and is_complex_orbital(mos[0]))):
      try:
        vals = orb.mo(0, 0, 0, 0)
        if (not np.iscomplexobj(vals)) and (float(np.nanmin(vals)) >= -1e-4) and (float(np.nanmax(vals)) > 1e-4):
          lbl = mos[0].get('label') if isinstance(mos[0], dict) else None
          items.append(('Grid', 0, str(lbl) if lbl else 'Grid density'))
      except Exception:
        pass
    return items

  items = []
  roots = getattr(orb, 'roots', None)
  has_so = bool(getattr(orb, 'has_so', False))
  so_roots = getattr(orb, 'so_roots', None)
  wf = getattr(orb, 'wf', '') or ''
  if roots and (len(roots) > 1):
    prefix = 'State (SF)' if has_so else ('State' if (wf in ('PT2', 'SI')) else 'Root')
    for r_id, r_lbl in roots:
      if (r_id != 0):
        items.append(('State', int(r_id), '{0} {1}'.format(prefix, r_lbl)))
  else:
    base_mo = getattr(orb, 'base_MO', None)
    if isinstance(base_mo, dict):
      mo_lists = (base_mo.get(0) or (), base_mo.get('a') or (), base_mo.get('b') or ())
    else:
      mo_lists = (getattr(orb, 'MO', None) or (), getattr(orb, 'MO_a', None) or (), getattr(orb, 'MO_b', None) or ())
    occ_sum = sum(float(m.get('occup', 0.0)) for lst in mo_lists for m in lst if (abs(float(m.get('occup', 0.0))) > orb.eps))
    if (occ_sum > orb.eps):
      e_val = getattr(orb, 'energy', None)
      scf_lbl = 'SCF: {0:.6f}'.format(float(e_val)) if (e_val is not None) else 'SCF'
      items.append(('SCF', 0, scf_lbl))

  if has_so and so_roots:
    for r_id, r_lbl in so_roots:
      if (r_id != 0):
        items.append(('State (SO)', int(r_id), 'State (SO) {0}'.format(r_lbl)))

  wfa_orbs = getattr(orb, 'wfa_orbs', None) or []
  for idx, wlbl in enumerate(wfa_orbs):
    if ('_NO' in wlbl) and ('_NDO' not in wlbl) and ('_NTO' not in wlbl):
      items.append(('WFA', int(idx), 'WFA: {0}'.format(wlbl)))

  return items


def resolve_active_main_density(main):
  if (main is None) or (getattr(main, 'orbitals', None) is None):
    return ([], None)
  is_grid = bool(getattr(main, 'isGrid', False))
  choices = list_state_densities(main.orbitals, is_grid=is_grid)
  if (not choices):
    return ([], None)
  if (len(choices) == 1):
    return (choices, choices[0])

  if is_grid:
    orb_val = getattr(main, 'orbital', None)
    if (orb_val is not None):
      g_idx = int(orb_val) - 1
      for item in choices:
        if (item[0] == 'Grid') and (item[1] == g_idx):
          return (choices, item)
    return (choices, None)

  dens_mode = getattr(main, 'dens', '') or ''
  base_d, is_so_d = parse_density_label(dens_mode)
  canon_d = '{0} (SO)'.format(base_d) if is_so_d else base_d
  root_val = getattr(main, 'root', None)
  if (canon_d in ('State', 'State (SO)')) and (root_val is not None) and (root_val != 0):
    for item in choices:
      if (item[0] == canon_d) and (item[1] == int(root_val)):
        return (choices, item)
  elif (canon_d == 'WFA') and (root_val is not None):
    for item in choices:
      if (item[0] == 'WFA') and (item[1] == int(root_val)):
        return (choices, item)
  return (choices, None)


def compute_main_density_signature(main, choice):
  if (main is None) or (getattr(main, 'orbitals', None) is None) or (choice is None):
    return None
  orb = main.orbitals
  mode, key, _ = choice
  if (mode == 'Grid'):
    return ('grid', getattr(orb, 'file', ''), id(orb), int(key))
  eff_mask = None
  main_d = getattr(main, 'dens', '') or ''
  base_d, is_so_d = parse_density_label(main_d)
  canon_main_d = '{0} (SO)'.format(base_d) if is_so_d else base_d
  if (mode == 'SCF') or ((mode == canon_main_d) and (key == getattr(main, 'root', None))):
    in_ao = hasattr(main, 'is_ao_view') and main.is_ao_view()
    notes = getattr(main, '_saved_mo_notes', None) if in_ao else getattr(main, 'notes', None)
    if notes:
      m = tuple(bool(o.get('density', True)) for o in notes)
      if not all(m):
        eff_mask = m
  return ('wf', getattr(orb, 'file', ''), id(orb), mode, int(key), eff_mask)


def build_field_for_choice(main, choice):
  if (main is None) or (getattr(main, 'orbitals', None) is None) or (choice is None):
    return None
  mode, key, lbl = choice
  if (mode == 'Grid'):
    return SplineGridDensityField.from_grid_object(main.orbitals, selected_idx=int(key))
  sig = compute_main_density_signature(main, choice)
  eff_mask = sig[5] if (sig is not None) else None
  return AnalyticalDensityField.from_state_choice(
    main.orbitals, mode, key, label=lbl, mask=list(eff_mask) if (eff_mask is not None) else None
  )


class AnalyticalDensityField(object):

  is_analytical = True
  has_kinetic_density = True
  pbc = (False, False, False)
  lattice = None

  def __init__(self, orb, occups=None, coeffs_sorted=None, mask=None, label='Electron density', spin_channels=None):
    self.orb = orb
    self.centers = orb.centers
    self.label = label
    if ((occups is None) or (coeffs_sorted is None)):
      occups, coeffs_sorted = orb.extract_density_mos(mask=mask)
      spin_channels = orb.extract_spin_density_mos(mask=mask)
      if ((occups.size == 0) and ((mask is None) or all(mask)) and getattr(orb, 'roots', None)):
        saved = (orb.MO, orb.MO_a, orb.MO_b, getattr(orb, 'current_orbs', None))
        try:
          for r_id, r_lbl in orb.roots:
            if (r_id != 0):
              orb.get_orbitals('State', r_id)
              occ_try, c_try = orb.extract_density_mos(mask=None)
              if (occ_try.size > 0) and (abs(float(np.sum(occ_try))) > orb.eps):
                occups, coeffs_sorted = occ_try, c_try
                spin_channels = orb.extract_spin_density_mos(mask=None)
                label = 'Electron density ({0})'.format(r_lbl)
                break
        finally:
          orb.MO, orb.MO_a, orb.MO_b, orb.current_orbs = saved
      self.label = label
    raw_occups = np.asarray(occups, dtype=np.float64)
    raw_coeffs = np.asarray(coeffs_sorted)
    if (spin_channels is None):
      self.spin_channels = ((raw_occups, raw_coeffs), None, False)
    else:
      self.spin_channels = spin_channels
    self.total_electrons = float(np.sum(raw_occups))
    self.occups, self.coeffs_sorted = expand_real_density_components(raw_occups, raw_coeffs, orb.eps)
    if (self.occups.size > 0):
      self.active_bf = np.any(np.abs(self.coeffs_sorted) > orb.eps, axis=0)
      self.active_idx = np.flatnonzero(self.active_bf).astype(np.int32)
      self.coeffs_nz = np.ascontiguousarray(self.coeffs_sorted[:, self.active_idx], dtype=np.float64)
    else:
      nbas = int(sum(orb.N_bas))
      self.active_bf = np.zeros(nbas, dtype=np.bool_)
      self.active_idx = np.zeros(0, dtype=np.int32)
      self.coeffs_nz = np.zeros((0, 0), dtype=np.float64)

  @classmethod
  def from_state_choice(cls, orb, mode, key, label=None, mask=None):
    saved = (orb.MO, orb.MO_a, orb.MO_b, getattr(orb, 'current_orbs', None))
    try:
      if (mode in ('State', 'State (SO)')):
        orb.get_orbitals(mode, int(key))
      elif (mode == 'WFA'):
        orb.get_orbitals('WFA', int(key))
      elif (mode == 'SCF') and hasattr(orb, 'get_orbitals'):
        orb.get_orbitals('State', 0)
      eff_mask = mask
      if (eff_mask is not None):
        n_mo = len(orb.MO_a) + len(orb.MO_b) if orb.MO_b else len(orb.MO)
        if (len(eff_mask) != n_mo):
          eff_mask = None
      occups, coeffs_sorted = orb.extract_density_mos(mask=eff_mask)
      spin_channels = orb.extract_spin_density_mos(mask=eff_mask)
    finally:
      orb.MO, orb.MO_a, orb.MO_b, orb.current_orbs = saved
    lbl = label or '{0} {1}'.format(mode, key)
    if (eff_mask is not None) and (not all(eff_mask)):
      lbl += ' [masked]'
    return cls(orb, occups=occups, coeffs_sorted=coeffs_sorted, label=lbl, spin_channels=spin_channels)

  @classmethod
  def from_main(cls, main):
    orb = main.orbitals
    choices = list_state_densities(orb, is_grid=False)
    in_ao = hasattr(main, 'is_ao_view') and main.is_ao_view()
    notes = getattr(main, '_saved_mo_notes', None) if in_ao else getattr(main, 'notes', None)
    mask = [o.get('density', True) for o in notes] if notes else None
    if choices:
      dens_mode = getattr(main, 'dens', '') or ''
      base_d, is_so_d = parse_density_label(dens_mode)
      canon_d = '{0} (SO)'.format(base_d) if is_so_d else base_d
      root = getattr(main, 'root', None)
      chosen = choices[0]
      for item in choices:
        if (item[0] == canon_d) and (item[1] == root):
          chosen = item
          break
      return cls.from_state_choice(orb, chosen[0], chosen[1], label=chosen[2], mask=mask)
    return cls(orb, mask=mask, label='Electron density')

  def evaluate(self, pts, need_hess=False, interrupt=False):
    return eval_qtaim_field(
      self.orb, pts, self.occups, self.coeffs_sorted, need_hess=need_hess,
      active_bf=self.active_bf, active_idx=self.active_idx, coeffs_nz=self.coeffs_nz,
      interrupt=interrupt
    )

  def evaluate_rho_only(self, pts, ao_cache=None, progress_fn=None, interrupt=False):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    npts = pts.shape[0]
    rho_out = np.zeros(npts, dtype=np.float64)
    if (self.occups.size == 0) or (npts == 0):
      return rho_out
    can_use_cache = (
      (ao_cache is not None)
      and hasattr(ao_cache, 'shape')
      and (len(ao_cache.shape) == 3)
      and (ao_cache.shape[2] == npts)
    )
    ao_cb = (lambda txt, **kw: _emit_progress(progress_fn, str(txt))) if (progress_fn is not None) else None
    if can_use_cache:
      from pegamoid.compute import eval_ao
      x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
      chunk = 32768
      nchunks = max(1, (npts + chunk - 1) // chunk)
      ao = eval_ao(self.orb, x, y, z, self.active_bf, cache=ao_cache, callback=ao_cb, der=0, interrupt=interrupt)
      if (ao is None):
        return rho_out
      for ci, start in enumerate(range(0, npts, chunk), 1):
        if bool(interrupt):
          break
        _emit_progress(progress_fn, 'Computing density: {0}/{1} ...'.format(ci, nchunks))
        end = min(npts, start + chunk)
        mo_vals = np.dot(self.coeffs_nz, np.asarray(ao[0, self.active_idx, start:end], dtype=np.float64))
        rho_out[start:end] = np.dot(self.occups, mo_vals * mo_vals)
      return rho_out

    return eval_qtaim_rho_or_lapl(
      self.orb, pts, self.occups, self.active_bf, self.active_idx, self.coeffs_nz,
      lapl=False, callback=ao_cb, interrupt=interrupt
    )

  def evaluate_laplacian(self, pts, progress_fn=None, interrupt=False):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    npts = pts.shape[0]
    if (self.occups.size == 0) or (npts == 0):
      return np.zeros(npts, dtype=np.float64)
    ao_cb = (lambda txt, **kw: _emit_progress(progress_fn, str(txt))) if (progress_fn is not None) else None
    return eval_qtaim_rho_or_lapl(
      self.orb, pts, self.occups, self.active_bf, self.active_idx, self.coeffs_nz,
      lapl=True, callback=ao_cb, interrupt=interrupt
    )

  def evaluate_elf_and_lol(self, pts, progress_fn=None, interrupt=False):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    npts = pts.shape[0]
    if (self.occups.size == 0) or (npts == 0):
      z = np.zeros(npts, dtype=np.float64)
      return (z, z.copy())
    ao_cb = (lambda txt, **kw: _emit_progress(progress_fn, str(txt))) if (progress_fn is not None) else None
    return eval_qtaim_elf_and_lol(
      self.orb, pts, self.spin_channels, callback=ao_cb, interrupt=interrupt
    )


class SplineGridDensityField(object):

  is_analytical = False
  has_kinetic_density = False

  def __init__(self, vol, r0, step_matrix, centers=None, label='Grid density (cubic B-spline)',
               log_cusp_damping=False, pbc=(False, False, False), lattice=None):
    self.vol = np.asarray(vol, dtype=np.float64)
    self.ngrid = tuple(int(n) for n in self.vol.shape)
    self.r0 = np.asarray(r0, dtype=np.float64).reshape(3)
    self.A = np.asarray(step_matrix, dtype=np.float64).reshape(3, 3)
    self.J = np.linalg.inv(self.A)
    self.pbc = tuple(bool(pbc[d]) and (self.ngrid[d] >= 2) for d in range(3))
    if (lattice is not None):
      self.lattice = np.asarray(lattice, dtype=np.float64).reshape(3, 3).copy()
    elif any(self.pbc):
      self.lattice = self.A * np.array([float(n) for n in self.ngrid], dtype=np.float64)[None, :]
    else:
      self.lattice = None
    self.centers = centers if (centers is not None) else []
    self.label = label
    self._eps0 = 1e-12
    self._use_log = False
    if log_cusp_damping and (np.nanmin(self.vol) >= -1e-9):
      p95 = max(1e-6, float(np.nanpercentile(self.vol, 95)))
      vmax = float(np.nanmax(self.vol))
      if (vmax > 20.0 * p95):
        self._use_log = True
        s_vol = np.log(np.maximum(self.vol, 0.0) + self._eps0)
        c_interp = _bspline_prefilter_3d(s_vol, pbc=self.pbc)
        s_pad = s_vol
        for ax in range(3):
          pw = [(0, 0), (0, 0), (0, 0)]
          pw[ax] = (1, 1)
          s_pad = np.pad(s_pad, pw, mode=('wrap' if self.pbc[ax] else 'edge'))
        lap_s = np.maximum.reduce([
          np.abs(s_pad[2:, 1:-1, 1:-1] - 2.0 * s_pad[1:-1, 1:-1, 1:-1] + s_pad[:-2, 1:-1, 1:-1]),
          np.abs(s_pad[1:-1, 2:, 1:-1] - 2.0 * s_pad[1:-1, 1:-1, 1:-1] + s_pad[1:-1, :-2, 1:-1]),
          np.abs(s_pad[1:-1, 1:-1, 2:] - 2.0 * s_pad[1:-1, 1:-1, 1:-1] + s_pad[1:-1, 1:-1, :-2]),
        ]) * (self.vol > 0.3)
        alpha = np.clip((lap_s - 2.2) / 2.5, 0.0, 1.0)
        alpha_d = alpha.copy()
        for ax in range(3):
          alpha_d = np.maximum(alpha_d, np.roll(alpha, 1, axis=ax))
          alpha_d = np.maximum(alpha_d, np.roll(alpha, -1, axis=ax))
        sl_core = tuple(slice(1, 1 + self.ngrid[ax]) for ax in range(3))
        c_interp[sl_core] = (1.0 - alpha_d) * c_interp[sl_core] + alpha_d * s_vol
        if any(self.pbc):
          _sync_periodic_bspline_halo(c_interp, self.ngrid, self.pbc)
        self.coeffs = np.ascontiguousarray(c_interp, dtype=np.float64)
    if (not self._use_log):
      self.coeffs = _bspline_prefilter_3d(self.vol, pbc=self.pbc)
    dvol = abs(float(np.linalg.det(self.A)))
    self.total_electrons = float(np.sum(self.vol)) * dvol
    self._offs = np.arange(4, dtype=np.int32)[None, :]

  def closed_volume(self):
    if (not any(self.pbc)):
      return self.vol
    pad_w = tuple((0, 1 if self.pbc[d] else 0) for d in range(3))
    return np.ascontiguousarray(np.pad(self.vol, pad_w, mode='wrap'), dtype=np.float64)

  @classmethod
  def from_grid_object(cls, grid_orb, selected_idx=None, interrupt=False):
    ngrid = tuple(int(n) for n in grid_orb.ngrid)
    T = np.asarray(grid_orb.transform, dtype=np.float64)
    orig = np.asarray(grid_orb.orig, dtype=np.float64)
    end = np.asarray(grid_orb.end, dtype=np.float64)
    r0 = T[0:3, 3] + np.dot(T[0:3, 0:3], orig)
    scales = np.array([
      (end[d] - orig[d]) / max(1, ngrid[d] - 1) for d in range(3)
    ], dtype=np.float64)
    step_matrix = T[0:3, 0:3] * scales[None, :]
    pbc_orb = tuple(bool(b) for b in getattr(grid_orb, 'pbc', (False, False, False)))
    lat_orb = getattr(grid_orb, 'lattice', None)

    def _to_unique(v_arr):
      if any(pbc_orb) and hasattr(grid_orb, 'unique_volume'):
        return grid_orb.unique_volume(v_arr)
      return v_arr

    # 1. Prefer explicit total electron density grid if present
    dens_idx = None
    for idx, mo_entry in enumerate(grid_orb.MO):
      lbl = mo_entry.get('label', '').strip().lower()
      if lbl in ('density', 'electron density', 'total density', 'scf density'):
        dens_idx = idx
        break
    if (dens_idx is None):
      for idx, mo_entry in enumerate(grid_orb.MO):
        lbl = mo_entry.get('label', '').strip().lower()
        if ('dens' in lbl) and ('spin' not in lbl) and ('diff' not in lbl) and ('trans' not in lbl):
          dens_idx = idx
          break

    if (dens_idx is not None):
      vol = _to_unique(grid_orb.mo(dens_idx, None, None, None, interrupt=interrupt))
      lbl = grid_orb.MO[dens_idx].get('label', 'Density')
      return cls(
        vol, r0, step_matrix, centers=grid_orb.centers,
        label='Grid {0} (cubic B-spline)'.format(lbl), log_cusp_damping=True,
        pbc=pbc_orb, lattice=lat_orb,
      )

    # 2. Otherwise reconstruct sum_i occup_i * |phi_i|^2 if occupations are present
    occ_indices = [(idx, float(m.get('occup', 0.0))) for idx, m in enumerate(grid_orb.MO) if (float(m.get('occup', 0.0)) > 1e-8)]
    if occ_indices:
      vol = np.zeros(ngrid, dtype=np.float64)
      idxs_only = [idx for idx, _ in occ_indices]
      if hasattr(grid_orb, 'mos') and (len(idxs_only) > 1):
        phis = grid_orb.mos(idxs_only, interrupt=interrupt)
        for k_o, (_, occ) in enumerate(occ_indices):
          if interrupt or (k_o >= len(phis)):
            break
          phi = phis[k_o]
          vol += occ * (phi * phi)
      else:
        for idx, occ in occ_indices:
          if interrupt:
            break
          phi = grid_orb.mo(idx, None, None, None, interrupt=interrupt)
          vol += occ * (phi * phi)
      return cls(
        _to_unique(vol), r0, step_matrix, centers=grid_orb.centers,
        label='Grid MO density (cubic B-spline)', log_cusp_damping=True,
        pbc=pbc_orb, lattice=lat_orb,
      )

    # 3. Fallback: use selected grid entry (taking |f| or f if non-negative, or f^2 if orbital-like)
    use_idx = 0 if ((selected_idx is None) or (selected_idx < 0) or (selected_idx >= len(grid_orb.MO))) else int(selected_idx)
    raw = _to_unique(np.asarray(grid_orb.mo(use_idx, None, None, None, interrupt=interrupt), dtype=np.float64))
    lbl = grid_orb.MO[use_idx].get('label', '#{0}'.format(use_idx + 1))
    if (np.nanmin(raw) < -1e-5 * max(1.0, float(np.nanmax(np.abs(raw))))):
      vol = raw * raw
      desc = 'Grid ({0})² (cubic B-spline)'.format(lbl)
    else:
      vol = np.maximum(raw, 0.0)
      desc = 'Grid {0} (cubic B-spline)'.format(lbl)
    return cls(
      vol, r0, step_matrix, centers=grid_orb.centers, label=desc, log_cusp_damping=True,
      pbc=pbc_orb, lattice=lat_orb,
    )

  def in_bounds_mask(self, pts, tol=1e-6):
    pts_2d = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if all(self.pbc):
      return np.ones(pts_2d.shape[0], dtype=np.bool_)
    u = np.dot(pts_2d - self.r0[None, :], self.J.T)
    mask = np.ones(pts_2d.shape[0], dtype=np.bool_)
    for d in range(3):
      if (not self.pbc[d]):
        mask &= (u[:, d] >= -tol) & (u[:, d] <= (self.ngrid[d] - 1) + tol)
    return mask

  def evaluate(self, pts, need_hess=False, interrupt=False):
    pts_2d = np.ascontiguousarray(np.asarray(pts, dtype=np.float64).reshape(-1, 3), dtype=np.float64)
    npts = pts_2d.shape[0]
    rho = np.zeros(npts, dtype=np.float64)
    grad = np.zeros((npts, 3), dtype=np.float64)
    hess = np.zeros((npts, 3, 3), dtype=np.float64) if need_hess else None
    g_kin = None

    if (npts == 0):
      return (rho, grad, hess, g_kin) if need_hess else (rho, grad)

    nx, ny, nz = self.ngrid
    px_b, py_b, pz_b = bool(self.pbc[0]), bool(self.pbc[1]), bool(self.pbc[2])
    nb_fn = _get_spline_numba_fn()
    if (nb_fn is not None):
      h_arg = hess if need_hess else np.empty((0, 3, 3), dtype=np.float64)
      r0_c = np.ascontiguousarray(self.r0, dtype=np.float64)
      J_c = np.ascontiguousarray(self.J, dtype=np.float64)
      threads = _config['threads']
      if ((npts <= 2048) or (threads <= 1)):
        nb_fn(
          pts_2d, 0, npts, self.coeffs, r0_c, J_c,
          int(nx), int(ny), int(nz), px_b, py_b, pz_b,
          bool(need_hess), bool(self._use_log), float(self._eps0),
          rho, grad, h_arg
        )
      else:
        blk = max(2048, (npts + max(1, threads) - 1) // max(1, threads))
        _run_numpy_slices(
          npts, threads,
          lambda s0, s1: nb_fn(
            pts_2d, s0, s1, self.coeffs, r0_c, J_c,
            int(nx), int(ny), int(nz), px_b, py_b, pz_b,
            bool(need_hess), bool(self._use_log), float(self._eps0),
            rho, grad, h_arg
          ),
          interrupt=interrupt, blk=blk, use_blas=False
        )
      return (rho, grad, hess, g_kin) if need_hess else (rho, grad)

    u = np.dot(pts_2d - self.r0[None, :], self.J.T)

    if px_b and (nx > 1):
      ux = np.mod(u[:, 0], float(nx))
      ux = np.where((ux >= float(nx)) | (ux < 0.0), 0.0, ux)
      ix0 = np.floor(ux).astype(np.int32)
      tx = ux - ix0
    else:
      ux = np.clip(u[:, 0], 0.0, float(max(0, nx - 1)))
      ix0 = np.minimum(np.floor(ux).astype(np.int32), max(0, nx - 2)) if (nx > 1) else np.zeros(npts, dtype=np.int32)
      tx = (ux - ix0) if (nx > 1) else np.zeros(npts, dtype=np.float64)

    if py_b and (ny > 1):
      uy = np.mod(u[:, 1], float(ny))
      uy = np.where((uy >= float(ny)) | (uy < 0.0), 0.0, uy)
      iy0 = np.floor(uy).astype(np.int32)
      ty = uy - iy0
    else:
      uy = np.clip(u[:, 1], 0.0, float(max(0, ny - 1)))
      iy0 = np.minimum(np.floor(uy).astype(np.int32), max(0, ny - 2)) if (ny > 1) else np.zeros(npts, dtype=np.int32)
      ty = (uy - iy0) if (ny > 1) else np.zeros(npts, dtype=np.float64)

    if pz_b and (nz > 1):
      uz = np.mod(u[:, 2], float(nz))
      uz = np.where((uz >= float(nz)) | (uz < 0.0), 0.0, uz)
      iz0 = np.floor(uz).astype(np.int32)
      tz = uz - iz0
    else:
      uz = np.clip(u[:, 2], 0.0, float(max(0, nz - 1)))
      iz0 = np.minimum(np.floor(uz).astype(np.int32), max(0, nz - 2)) if (nz > 1) else np.zeros(npts, dtype=np.int32)
      tz = (uz - iz0) if (nz > 1) else np.zeros(npts, dtype=np.float64)

    wx, dwx, d2wx = _bspline_weights(tx, need_d2=need_hess)
    wy, dwy, d2wy = _bspline_weights(ty, need_d2=need_hess)
    wz, dwz, d2wz = _bspline_weights(tz, need_d2=need_hess)

    C = self.coeffs
    offs = self._offs
    JT = self.J.T
    chunk = 8192
    grad_u = np.empty((min(chunk, npts), 3), dtype=np.float64)
    hess_u = np.empty((min(chunk, npts), 3, 3), dtype=np.float64) if need_hess else None

    for p0 in range(0, npts, chunk):
      if interrupt:
        break
      p1 = min(p0 + chunk, npts)
      blen = p1 - p0
      ix = ix0[p0:p1, None] + offs
      iy = iy0[p0:p1, None] + offs
      iz = iz0[p0:p1, None] + offs
      patch = C[ix[:, :, None, None], iy[:, None, :, None], iz[:, None, None, :]]

      wxs = wx[p0:p1]
      wys = wy[p0:p1]
      wzs = wz[p0:p1]
      dwxs = dwx[p0:p1]
      dwys = dwy[p0:p1]
      dwzs = dwz[p0:p1]

      Pz = np.einsum('nijk,nk->nij', patch, wzs)
      Pdz = np.einsum('nijk,nk->nij', patch, dwzs)
      Pzy = np.einsum('nij,nj->ni', Pz, wys)
      Pzdy = np.einsum('nij,nj->ni', Pz, dwys)
      Pdzy = np.einsum('nij,nj->ni', Pdz, wys)

      rho[p0:p1] = np.sum(Pzy * wxs, axis=1)
      gu = grad_u[:blen]
      gu[:, 0] = np.sum(Pzy * dwxs, axis=1)
      gu[:, 1] = np.sum(Pzdy * wxs, axis=1)
      gu[:, 2] = np.sum(Pdzy * wxs, axis=1)
      grad[p0:p1] = np.dot(gu, self.J)

      if need_hess:
        d2wxs = d2wx[p0:p1]
        d2wys = d2wy[p0:p1]
        d2wzs = d2wz[p0:p1]
        Pd2z = np.einsum('nijk,nk->nij', patch, d2wzs)
        Pz_d2y = np.einsum('nij,nj->ni', Pz, d2wys)
        Pdz_dy = np.einsum('nij,nj->ni', Pdz, dwys)
        Pd2z_y = np.einsum('nij,nj->ni', Pd2z, wys)

        hxx = np.sum(Pzy * d2wxs, axis=1)
        hxy = np.sum(Pzdy * dwxs, axis=1)
        hxz = np.sum(Pdzy * dwxs, axis=1)
        hyy = np.sum(Pz_d2y * wxs, axis=1)
        hyz = np.sum(Pdz_dy * wxs, axis=1)
        hzz = np.sum(Pd2z_y * wxs, axis=1)

        hu = hess_u[:blen]
        hu[:, 0, 0] = hxx
        hu[:, 0, 1] = hxy
        hu[:, 1, 0] = hxy
        hu[:, 0, 2] = hxz
        hu[:, 2, 0] = hxz
        hu[:, 1, 1] = hyy
        hu[:, 1, 2] = hyz
        hu[:, 2, 1] = hyz
        hu[:, 2, 2] = hzz
        hess[p0:p1] = np.matmul(np.matmul(JT, hu), self.J)

    if self._use_log:
      rt = np.exp(rho)
      rho_val = np.maximum(0.0, rt - self._eps0)
      if need_hess:
        hess = rt[:, None, None] * (hess + grad[:, :, None] * grad[:, None, :])
      grad = rt[:, None] * grad
      rho = rho_val

    return (rho, grad, hess, g_kin) if need_hess else (rho, grad)

  def evaluate_rho_only(self, pts, ao_cache=None, progress_fn=None, interrupt=False):
    rho, _ = self.evaluate(pts, need_hess=False, interrupt=bool(interrupt))
    return rho

  def evaluate_laplacian(self, pts, progress_fn=None, interrupt=False):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    npts = pts.shape[0]
    lapl_out = np.zeros(npts, dtype=np.float64)
    if (npts == 0):
      return lapl_out
    lin = self if (not self._use_log) else SplineGridDensityField(
      self.vol, self.r0, self.A, centers=self.centers, label=self.label, log_cusp_damping=False,
      pbc=self.pbc, lattice=self.lattice,
    )
    chunk = 32768
    nchunks = max(1, (npts + chunk - 1) // chunk)
    for ci, start in enumerate(range(0, npts, chunk), 1):
      if bool(interrupt):
        break
      _emit_progress(progress_fn, 'Computing Laplacian: {0}/{1} ...'.format(ci, nchunks))
      end = min(npts, start + chunk)
      _, _, hess, _ = lin.evaluate(pts[start:end], need_hess=True, interrupt=bool(interrupt))
      lapl_out[start:end] = hess[:, 0, 0] + hess[:, 1, 1] + hess[:, 2, 2]
    return lapl_out


def compute_numerical_laplacian_3d(rho_3d, step_matrix, pbc=(False, False, False), unique_shape=None):
  f = np.asarray(rho_3d, dtype=np.float64)
  nx, ny, nz = f.shape
  pbc_t = tuple(bool(pbc[d]) for d in range(3))
  if (not any(pbc_t)):
    out = np.full((nx, ny, nz), np.nan, dtype=np.float64)
    if (nx < 3) or (ny < 3) or (nz < 3):
      return out
    A = np.asarray(step_matrix, dtype=np.float64).reshape(3, 3)
    g = np.linalg.inv(np.dot(A.T, A))
    c = f[1:-1, 1:-1, 1:-1]
    lap = (
      g[0, 0] * (f[2:, 1:-1, 1:-1] - 2.0 * c + f[:-2, 1:-1, 1:-1])
      + g[1, 1] * (f[1:-1, 2:, 1:-1] - 2.0 * c + f[1:-1, :-2, 1:-1])
      + g[2, 2] * (f[1:-1, 1:-1, 2:] - 2.0 * c + f[1:-1, 1:-1, :-2])
    )
    if (abs(g[0, 1]) > 1e-14):
      lap += 0.5 * g[0, 1] * (f[2:, 2:, 1:-1] + f[:-2, :-2, 1:-1] - f[2:, :-2, 1:-1] - f[:-2, 2:, 1:-1])
    if (abs(g[0, 2]) > 1e-14):
      lap += 0.5 * g[0, 2] * (f[2:, 1:-1, 2:] + f[:-2, 1:-1, :-2] - f[2:, 1:-1, :-2] - f[:-2, 1:-1, 2:])
    if (abs(g[1, 2]) > 1e-14):
      lap += 0.5 * g[1, 2] * (f[1:-1, 2:, 2:] + f[1:-1, :-2, :-2] - f[1:-1, 2:, :-2] - f[1:-1, :-2, 2:])
    out[1:-1, 1:-1, 1:-1] = lap
    return out

  ux = int(unique_shape[0]) if (pbc_t[0] and (unique_shape is not None)) else ((nx - 1) if pbc_t[0] else nx)
  uy = int(unique_shape[1]) if (pbc_t[1] and (unique_shape is not None)) else ((ny - 1) if pbc_t[1] else ny)
  uz = int(unique_shape[2]) if (pbc_t[2] and (unique_shape is not None)) else ((nz - 1) if pbc_t[2] else nz)
  fu = f[:ux, :uy, :uz]
  if any((n < 3) for n in fu.shape):
    return np.full((nx, ny, nz), np.nan, dtype=np.float64)
  pad_in = tuple((1, 1) if pbc_t[d] else (0, 0) for d in range(3))
  fp = np.pad(fu, pad_in, mode='wrap')
  A = np.asarray(step_matrix, dtype=np.float64).reshape(3, 3)
  g = np.linalg.inv(np.dot(A.T, A))
  c = fp[1:-1, 1:-1, 1:-1]
  lap = (
    g[0, 0] * (fp[2:, 1:-1, 1:-1] - 2.0 * c + fp[:-2, 1:-1, 1:-1])
    + g[1, 1] * (fp[1:-1, 2:, 1:-1] - 2.0 * c + fp[1:-1, :-2, 1:-1])
    + g[2, 2] * (fp[1:-1, 1:-1, 2:] - 2.0 * c + fp[1:-1, 1:-1, :-2])
  )
  if (abs(g[0, 1]) > 1e-14):
    lap += 0.5 * g[0, 1] * (fp[2:, 2:, 1:-1] + fp[:-2, :-2, 1:-1] - fp[2:, :-2, 1:-1] - fp[:-2, 2:, 1:-1])
  if (abs(g[0, 2]) > 1e-14):
    lap += 0.5 * g[0, 2] * (fp[2:, 1:-1, 2:] + fp[:-2, 1:-1, :-2] - fp[2:, 1:-1, :-2] - fp[:-2, 1:-1, 2:])
  if (abs(g[1, 2]) > 1e-14):
    lap += 0.5 * g[1, 2] * (fp[1:-1, 2:, 2:] + fp[1:-1, :-2, :-2] - fp[1:-1, 2:, :-2] - fp[1:-1, :-2, 2:])
  out_u = np.full(fu.shape, np.nan, dtype=np.float64)
  sl_dst = tuple(slice(None) if pbc_t[d] else slice(1, -1) for d in range(3))
  out_u[sl_dst] = lap
  pad_back = tuple((0, max(0, (nx, ny, nz)[d] - out_u.shape[d])) for d in range(3))
  if any((pb[1] > 0) for pb in pad_back):
    return np.ascontiguousarray(np.pad(out_u, pad_back, mode='wrap'), dtype=np.float64)
  return out_u


def build_grid_points_from_box_spec(box_spec):
  nx, ny, nz = box_spec['ngrid']
  ii, jj, kk = np.meshgrid(
    np.arange(nx, dtype=np.float64),
    np.arange(ny, dtype=np.float64),
    np.arange(nz, dtype=np.float64),
    indexing='ij',
  )
  ijk = np.column_stack([ii.ravel(order='F'), jj.ravel(order='F'), kk.ravel(order='F')])
  return box_spec['r0'][None, :] + np.dot(ijk, box_spec['A'].T)


# ==============================================================================
# 2. QTAIM Topology Engine (Critical Points, Critical Paths, Basin Boundaries)
# ==============================================================================

_ANGSTROM_TO_BOHR = 1.88972612590

# Approximate covalent radii in bohr for geometric pair seeding (Z = 0..36 + fallback)
_COV_RAD_ANG = {
  1: 0.31, 2: 0.28,
  3: 1.28, 4: 0.96, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 10: 0.58,
  11: 1.66, 12: 1.41, 13: 1.21, 14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 18: 1.06,
  19: 2.03, 20: 1.76, 21: 1.70, 22: 1.60, 23: 1.53, 24: 1.39, 25: 1.39,
  26: 1.32, 27: 1.26, 28: 1.24, 29: 1.32, 30: 1.22, 31: 1.22, 32: 1.20,
  33: 1.19, 34: 1.20, 35: 1.20, 36: 1.16,
}


def _cov_radius_bohr(Z):
  return _COV_RAD_ANG.get(int(Z), 1.45) * _ANGSTROM_TO_BOHR


def _field_pbc_info(field, box_spec=None):
  pbc_raw = getattr(field, 'pbc', None)
  if (pbc_raw is None) and (box_spec is not None):
    pbc_raw = box_spec.get('pbc')
  pbc = tuple(bool(b) for b in (pbc_raw or (False, False, False)))
  if (not any(pbc)):
    return (False, (False, False, False), None, None, None, None, None)
  if isinstance(field, SplineGridDensityField):
    r0, A, J, ushape = (field.r0, field.A, field.J, field.ngrid)
    L = field.lattice
  elif (box_spec is not None):
    r0, A, J = (box_spec['r0'], box_spec['A'], box_spec['J'])
    ushape = box_spec.get('unique_shape', box_spec['ngrid'])
    L = box_spec.get('lattice')
  else:
    return (False, (False, False, False), None, None, None, None, None)
  if (L is None):
    L = A * np.array([float(n) for n in ushape], dtype=np.float64)[None, :]
  return (True, pbc, r0, A, J, tuple(int(n) for n in ushape), L)


def _periodic_image_shifts(field, max_shell=1, box_spec=None):
  any_pbc, pbc, _, _, _, _, L = _field_pbc_info(field, box_spec=box_spec)
  if (not any_pbc):
    return (np.zeros((1, 3), dtype=np.float64), [(0, 0, 0)])
  rngs = [range(-max_shell, max_shell + 1) if pbc[d] else (0,) for d in range(3)]
  vecs = [np.zeros(3, dtype=np.float64)]
  tups = [(0, 0, 0)]
  for ia in rngs[0]:
    for ib in rngs[1]:
      for ic in rngs[2]:
        if (ia == 0) and (ib == 0) and (ic == 0):
          continue
        tups.append((ia, ib, ic))
        vecs.append(ia * L[:, 0] + ib * L[:, 1] + ic * L[:, 2])
  return (np.array(vecs, dtype=np.float64), tups)


def _expand_periodic_targets(pts, ids=None, extras=None, field=None, max_shell=1, box_spec=None):
  pts_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
  k = pts_arr.shape[0]
  if (ids is None):
    ids_arr = np.arange(k, dtype=np.int32)
  else:
    ids_arr = np.asarray(ids, dtype=np.int32)
  shifts_arr, _ = _periodic_image_shifts(field, max_shell=max_shell, box_spec=box_spec)
  if (shifts_arr.shape[0] <= 1) or (k == 0):
    if (extras is None):
      return (pts_arr, ids_arr)
    return (pts_arr, ids_arr, np.asarray(extras))
  m = shifts_arr.shape[0]
  pts_exp = (pts_arr[None, :, :] + shifts_arr[:, None, :]).reshape(m * k, 3)
  ids_exp = np.tile(ids_arr, m)
  if (extras is None):
    return (pts_exp, ids_exp)
  ex_arr = np.asarray(extras)
  ex_exp = np.tile(ex_arr, (m,) + (1,) * (ex_arr.ndim - 1)) if (ex_arr.ndim > 1) else np.tile(ex_arr, m)
  return (pts_exp, ids_exp, ex_exp)


def _wrap_points_pbc(pts, field, box_spec=None):
  pts_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
  any_pbc, pbc, r0, A, J, ushape, _ = _field_pbc_info(field, box_spec=box_spec)
  if (not any_pbc) or (pts_arr.shape[0] == 0):
    return pts_arr.copy()
  u = np.dot(pts_arr - r0[None, :], J.T)
  for d in range(3):
    if pbc[d]:
      u[:, d] = np.mod(u[:, d], float(ushape[d]))
  return r0[None, :] + np.dot(u, A.T)


def _min_image_dist2_and_vec(ref_pts, query_pt, shifts_arr):
  ref_arr = np.asarray(ref_pts, dtype=np.float64).reshape(-1, 3)
  if (ref_arr.shape[0] == 0):
    return (np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64))
  diff = (query_pt[None, None, :] - ref_arr[:, None, :]) - shifts_arr[None, :, :]
  d2 = np.sum(diff * diff, axis=2)
  best_m = np.argmin(d2, axis=1)
  ar = np.arange(ref_arr.shape[0])
  return (d2[ar, best_m], diff[ar, best_m])


def _fold_polyline_pbc(poly, field, box_spec=None):
  poly_arr = np.asarray(poly, dtype=np.float64).reshape(-1, 3)
  any_pbc, pbc, r0, _, J, ushape, L = _field_pbc_info(field, box_spec=box_spec)
  if (not any_pbc) or (poly_arr.shape[0] < 2):
    return [poly_arr]
  pieces = [poly_arr]
  for d in range(3):
    if (not pbc[d]):
      continue
    per = float(ushape[d])
    Jd = J[d]
    next_pieces = []
    for seg in pieces:
      if (seg.shape[0] < 2):
        continue
      sd = np.dot(seg - r0[None, :], Jd) / per
      cur_pts = [seg[0]]
      for m in range(seg.shape[0] - 1):
        s0_v = float(sd[m])
        s1_v = float(sd[m + 1])
        ds_v = s1_v - s0_v
        if (abs(ds_v) > 1.0e-12):
          if (ds_v > 0.0):
            k_min = int(math.floor(s0_v + 1.0e-10)) + 1
            k_max = int(math.ceil(s1_v - 1.0e-10)) - 1
            ks = range(k_min, k_max + 1)
          else:
            k_max = int(math.ceil(s0_v - 1.0e-10)) - 1
            k_min = int(math.floor(s1_v + 1.0e-10)) + 1
            ks = range(k_max, k_min - 1, -1)
          for k_plane in ks:
            t_c = (float(k_plane) - s0_v) / ds_v
            if (1.0e-9 < t_c < (1.0 - 1.0e-9)):
              p_cut = seg[m] + t_c * (seg[m + 1] - seg[m])
              cur_pts.append(p_cut)
              if (len(cur_pts) >= 2):
                next_pieces.append(np.array(cur_pts, dtype=np.float64))
              cur_pts = [p_cut]
        cur_pts.append(seg[m + 1])
      if (len(cur_pts) >= 2):
        next_pieces.append(np.array(cur_pts, dtype=np.float64))
    pieces = next_pieces

  inv_u = 1.0 / np.array([float(max(1, n)) for n in ushape], dtype=np.float64)
  folded = []
  for sub in pieces:
    if (sub.shape[0] < 2):
      continue
    diffs = np.diff(sub, axis=0)
    if (float(np.sum(np.sqrt(np.sum(diffs * diffs, axis=1)))) <= 1.0e-7):
      continue
    s_mid = np.mean(np.dot(sub - r0[None, :], J.T) * inv_u[None, :], axis=0)
    sh = np.zeros(3, dtype=np.float64)
    for d in range(3):
      if pbc[d]:
        kd = int(math.floor(float(s_mid[d])))
        if (kd != 0):
          sh += float(kd) * L[:, d]
    folded.append(sub - sh[None, :])
  return folded if folded else [poly_arr]


def _fold_ias_surface_pbc(surf, field, box_spec=None):
  any_pbc, pbc, r0, _, J, ushape, L = _field_pbc_info(field, box_spec=box_spec)
  if (not any_pbc) or (surf['triangles'].shape[0] == 0):
    return [surf]
  V = np.asarray(surf['vertices'], dtype=np.float64).copy()
  F = np.asarray(surf['triangles'], dtype=np.int32).copy()
  ra = (
    np.asarray(surf['rho'], dtype=np.float64).copy()
    if (surf.get('rho') is not None) else np.zeros(V.shape[0], dtype=np.float64)
  )
  eps_p = 1.0e-9
  for d in range(3):
    if (not pbc[d]) or (F.shape[0] == 0):
      continue
    per = float(ushape[d])
    Jd = J[d]
    sd = np.dot(V - r0[None, :], Jd) / per
    k_lo = int(math.floor(float(np.min(sd)) + eps_p)) + 1
    k_hi = int(math.ceil(float(np.max(sd)) - eps_p)) - 1
    for k_plane in range(k_lo, k_hi + 1):
      if (F.shape[0] == 0):
        break
      kp = float(k_plane)
      above = (sd > kp + eps_p)
      below = (sd < kp - eps_p)
      has_ab = (above[F[:, 0]] | above[F[:, 1]] | above[F[:, 2]]) & (below[F[:, 0]] | below[F[:, 1]] | below[F[:, 2]])
      if (not np.any(has_ab)):
        continue
      keep_F = F[~has_ab]
      cut_idx = np.flatnonzero(has_ab)
      edge_map = {}
      new_V = []
      new_ra = []
      new_sd = []
      extra_F = []
      n_orig = V.shape[0]

      def _edge_cut(u_i, v_i):
        ek = (u_i, v_i) if (u_i < v_i) else (v_i, u_i)
        vid = edge_map.get(ek)
        if (vid is None):
          vid = n_orig + len(new_V)
          edge_map[ek] = vid
          a_i, b_i = ek
          sa, sb = float(sd[a_i]), float(sd[b_i])
          t_ab = float(np.clip((kp - sa) / (sb - sa), 1.0e-6, 1.0 - 1.0e-6)) if (abs(sb - sa) > 1.0e-15) else 0.5
          new_V.append((1.0 - t_ab) * V[a_i] + t_ab * V[b_i])
          new_ra.append((1.0 - t_ab) * ra[a_i] + t_ab * ra[b_i])
          new_sd.append(kp)
        return vid

      for ti in cut_idx:
        i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
        on0 = (not above[i0]) and (not below[i0])
        on1 = (not above[i1]) and (not below[i1])
        on2 = (not above[i2]) and (not below[i2])
        if (on0 or on1 or on2):
          a_v, b_v, c_v = (i0, i1, i2) if on0 else ((i1, i2, i0) if on1 else (i2, i0, i1))
          m_bc = _edge_cut(b_v, c_v)
          extra_F.append((a_v, b_v, m_bc))
          extra_F.append((a_v, m_bc, c_v))
        else:
          cnt_a = int(above[i0]) + int(above[i1]) + int(above[i2])
          if (cnt_a == 1):
            u_v, v_v, w_v = (i0, i1, i2) if above[i0] else ((i1, i2, i0) if above[i1] else (i2, i0, i1))
          else:
            u_v, v_v, w_v = (i0, i1, i2) if below[i0] else ((i1, i2, i0) if below[i1] else (i2, i0, i1))
          c_uv = _edge_cut(u_v, v_v)
          c_uw = _edge_cut(u_v, w_v)
          extra_F.append((u_v, c_uv, c_uw))
          extra_F.append((c_uv, v_v, w_v))
          extra_F.append((c_uv, w_v, c_uw))

      if new_V:
        V = np.vstack([V, np.array(new_V, dtype=np.float64)])
        ra = np.concatenate([ra, np.array(new_ra, dtype=np.float64)])
        sd = np.concatenate([sd, np.array(new_sd, dtype=np.float64)])
      F = np.vstack([keep_F, np.array(extra_F, dtype=np.int32)]) if extra_F else keep_F

  if (F.shape[0] == 0):
    return []
  inv_u = 1.0 / np.array([float(max(1, n)) for n in ushape], dtype=np.float64)
  c_pts = np.mean(V[F], axis=1)
  s_c = np.dot(c_pts - r0[None, :], J.T) * inv_u[None, :]
  k_cols = [
    np.floor(s_c[:, d]).astype(np.int32) if pbc[d] else np.zeros(F.shape[0], dtype=np.int32)
    for d in range(3)
  ]
  cell_map = {}
  for ti in range(F.shape[0]):
    ck = (int(k_cols[0][ti]), int(k_cols[1][ti]), int(k_cols[2][ti]))
    cell_map.setdefault(ck, []).append(ti)

  sorted_keys = sorted(cell_map.keys(), key=lambda k: (0 if (k == (0, 0, 0)) else 1, k[0] * k[0] + k[1] * k[1] + k[2] * k[2], k))
  out_pieces = []
  for ck in sorted_keys:
    F_k = F[np.array(cell_map[ck], dtype=np.int32)]
    fn_k = np.cross(V[F_k[:, 1]] - V[F_k[:, 0]], V[F_k[:, 2]] - V[F_k[:, 0]])
    ok_k = (np.linalg.norm(fn_k, axis=1) > 1.0e-11)
    F_k = F_k[ok_k]
    if (F_k.shape[0] == 0):
      continue
    used_k = np.unique(F_k.ravel())
    rm_k = np.empty(V.shape[0], dtype=np.int32)
    rm_k[used_k] = np.arange(used_k.size, dtype=np.int32)
    sh = ck[0] * L[:, 0] + ck[1] * L[:, 1] + ck[2] * L[:, 2]
    V_k = V[used_k] - sh[None, :]
    F_kc = rm_k[F_k]
    ra_k = ra[used_k]
    piece = dict(surf)
    piece['vertices'] = V_k
    piece['triangles'] = F_kc
    piece['rho'] = ra_k
    piece['normals'] = _compute_mesh_vertex_normals(V_k, F_kc)
    out_pieces.append(piece)
  return out_pieces


def _dedup_points(pts, tol):
  pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
  if (pts.shape[0] <= 1):
    return pts
  tol2 = tol * tol
  kept = [pts[0]]
  kept_arr = pts[0:1].copy()
  for i in range(1, pts.shape[0]):
    p = pts[i]
    d2 = np.sum((kept_arr - p[None, :]) ** 2, axis=1)
    if (float(np.min(d2)) > tol2):
      kept.append(p)
      if (len(kept) % 64 == 0):
        kept_arr = np.array(kept, dtype=np.float64)
      else:
        kept_arr = np.vstack([kept_arr, p[None, :]])
  return np.array(kept, dtype=np.float64)


def _find_short_cycles(adj, max_len=8):
  cycles = set()
  n = len(adj)
  for s in range(n):
    nbrs = adj[s]
    for idx_u in range(len(nbrs)):
      u = nbrs[idx_u]
      if (u < s):
        continue
      # BFS from u to s without using direct edge (u, s), restricted to vertices >= s
      parent = {u: -1}
      depth = {u: 1}
      queue = [u]
      found_cycle = None
      qi = 0
      while (qi < len(queue)) and (found_cycle is None):
        curr = queue[qi]
        qi += 1
        d_curr = depth[curr]
        if (d_curr >= max_len):
          continue
        for w in adj[curr]:
          if (w < s):
            continue
          if ((curr == u) and (w == s)):
            continue
          if (w == s):
            path = [s]
            x = curr
            while (x != -1):
              path.append(x)
              x = parent[x]
            found_cycle = tuple(sorted(path))
            break
          if (w not in parent):
            parent[w] = curr
            depth[w] = d_curr + 1
            queue.append(w)
      if (found_cycle is not None) and (len(found_cycle) >= 3):
        cycles.add(found_cycle)
  return [list(c) for c in cycles]


def _extract_grid_seeds(rho_3d, r0, step_matrix, rho_min=1e-5, max_seeds=600, pbc=(False, False, False)):
  pbc_t = tuple(bool(pbc[d]) for d in range(3))
  if any(pbc_t):
    pad_w = tuple((1, 1) if pbc_t[d] else (0, 0) for d in range(3))
    rho_work = np.pad(rho_3d, pad_w, mode='wrap')
    r0_work = r0 - sum((step_matrix[:, d] for d in range(3) if pbc_t[d]), np.zeros(3, dtype=np.float64))
  else:
    rho_work = rho_3d
    r0_work = r0

  nx, ny, nz = rho_work.shape
  if ((nx < 3) or (ny < 3) or (nz < 3)):
    return np.zeros((0, 3), dtype=np.float64)

  J = np.linalg.inv(step_matrix)
  gu = np.zeros(rho_work.shape + (3,), dtype=np.float64)
  gu[1:-1, :, :, 0] = 0.5 * (rho_work[2:, :, :] - rho_work[:-2, :, :])
  gu[:, 1:-1, :, 1] = 0.5 * (rho_work[:, 2:, :] - rho_work[:, :-2, :])
  gu[:, :, 1:-1, 2] = 0.5 * (rho_work[:, :, 2:] - rho_work[:, :, :-2])
  gu[0, :, :, 0] = rho_work[1, :, :] - rho_work[0, :, :]
  gu[-1, :, :, 0] = rho_work[-1, :, :] - rho_work[-2, :, :]
  gu[:, 0, :, 1] = rho_work[:, 1, :] - rho_work[:, 0, :]
  gu[:, -1, :, 1] = rho_work[:, -1, :] - rho_work[:, -2, :]
  gu[:, :, 0, 2] = rho_work[:, :, 1] - rho_work[:, :, 0]
  gu[:, :, -1, 2] = rho_work[:, :, -1] - rho_work[:, :, -2]

  grad_r = np.dot(gu.reshape(-1, 3), J).reshape(nx, ny, nz, 3)
  g2 = np.sum(grad_r * grad_r, axis=3)

  seeds_u = []

  # 1. Separable 26-neighbor interior local minima of |grad rho|^2
  g2_int = g2[1:-1, 1:-1, 1:-1]
  rho_int = rho_work[1:-1, 1:-1, 1:-1]
  m0 = np.minimum(np.minimum(g2[:-2, :, :], g2[1:-1, :, :]), g2[2:, :, :])
  m1 = np.minimum(np.minimum(m0[:, :-2, :], m0[:, 1:-1, :]), m0[:, 2:, :])
  m2 = np.minimum(np.minimum(m1[:, :, :-2], m1[:, :, 1:-1]), m1[:, :, 2:])
  is_min = (rho_int > rho_min) & (g2_int <= m2)

  mi, mj, mk = np.nonzero(is_min)
  if (mi.size > 0):
    vals = g2_int[mi, mj, mk]
    order = np.argsort(vals)[:max_seeds // 2]
    u_min = np.column_stack([mi[order] + 1.0, mj[order] + 1.0, mk[order] + 1.0])
    seeds_u.append(u_min)

  # 2. Separable 2x2x2 cells where all 3 Cartesian gradient components change sign
  if ((nx >= 4) and (ny >= 4) and (nz >= 4)):
    c_rho = rho_work[1:-2, 1:-2, 1:-2]
    gr_in = grad_r[1:-1, 1:-1, 1:-1]
    p0 = np.maximum(gr_in[:-1, :, :, :], gr_in[1:, :, :, :])
    p1 = np.maximum(p0[:, :-1, :, :], p0[:, 1:, :, :])
    p2 = np.maximum(p1[:, :, :-1, :], p1[:, :, 1:, :])
    n0 = np.minimum(gr_in[:-1, :, :, :], gr_in[1:, :, :, :])
    n1 = np.minimum(n0[:, :-1, :, :], n0[:, 1:, :, :])
    n2 = np.minimum(n1[:, :, :-1, :], n1[:, :, 1:, :])
    sc_mask = (c_rho > rho_min) & np.all((p2 >= 0.0) & (n2 <= 0.0), axis=3)
    si, sj, sk = np.nonzero(sc_mask)
    if (si.size > 0):
      s_vals = np.zeros(si.size, dtype=np.float64)
      for di in (0, 1):
        for dj in (0, 1):
          for dk in (0, 1):
            gv = grad_r[si + 1 + di, sj + 1 + dj, sk + 1 + dk]
            s_vals += np.sum(gv * gv, axis=1)
      order = np.argsort(s_vals)[:max_seeds // 2]
      u_sc = np.column_stack([si[order] + 1.5, sj[order] + 1.5, sk[order] + 1.5])
      seeds_u.append(u_sc)

  # 3. Separable 26-neighbor local maxima of rho_work (attractors / NNAs)
  x0 = np.maximum(np.maximum(rho_work[:-2, :, :], rho_work[1:-1, :, :]), rho_work[2:, :, :])
  x1 = np.maximum(np.maximum(x0[:, :-2, :], x0[:, 1:-1, :]), x0[:, 2:, :])
  x2 = np.maximum(np.maximum(x1[:, :, :-2], x1[:, :, 1:-1]), x1[:, :, 2:])
  is_max = (rho_int > rho_min) & (rho_int >= x2)
  xi, xj, xk = np.nonzero(is_max)
  if (xi.size > 0):
    u_max = np.column_stack([xi + 1.0, xj + 1.0, xk + 1.0])
    seeds_u.append(u_max)

  if (not seeds_u):
    return np.zeros((0, 3), dtype=np.float64)
  u_all = np.vstack(seeds_u)
  return r0_work[None, :] + np.dot(u_all, step_matrix.T)


def _generate_geometric_seeds(centers, include_rings_cages=True, return_split=False, field=None):
  empty = np.zeros((0, 3), dtype=np.float64)
  if (not centers):
    return (empty, empty) if return_split else empty
  active_centers = [c for c in centers if (c.get('Z', 0) >= 1) or bool(c.get('basis'))]
  if (not active_centers):
    active_centers = list(centers)
  coords_canon = np.array([c['xyz'] for c in active_centers], dtype=np.float64)
  zs_canon = [int(c.get('Z', 6)) for c in active_centers]
  nat_canon = coords_canon.shape[0]

  any_pbc, _, _, _, _, _, _ = _field_pbc_info(field)
  if any_pbc:
    coords_w = _wrap_points_pbc(coords_canon, field)
    shifts_arr, _ = _periodic_image_shifts(field, max_shell=1)
    c_min = np.min(coords_w, axis=0) - 7.6
    c_max = np.max(coords_w, axis=0) + 7.6
    coords_list = [coords_w]
    zs = list(zs_canon)
    for sh in shifts_arr[1:]:
      c_sh = coords_w + sh[None, :]
      near = np.all((c_sh >= c_min[None, :]) & (c_sh <= c_max[None, :]), axis=1)
      if np.any(near):
        near_idx = np.flatnonzero(near)
        coords_list.append(c_sh[near_idx])
        zs.extend(zs_canon[int(k)] for k in near_idx)
    coords = np.vstack(coords_list)
  else:
    coords = coords_canon
    zs = zs_canon
  nat = coords.shape[0]
  i_limit = nat_canon if any_pbc else nat

  ess_list = [coords_canon.copy()]
  bulk_list = []

  if (nat == 1):
    res_ess = np.vstack(ess_list)
    return (res_ess, empty) if return_split else res_ess

  diff = coords[:, None, :] - coords[None, :, :]
  dist = np.linalg.norm(diff, axis=2)

  pair_pts = []
  adj_cov = [[] for _ in range(nat)]
  adj_cov_set = [set() for _ in range(nat)]
  adj_med = [[] for _ in range(nat)]
  for i in range(nat):
    ri = _cov_radius_bohr(zs[i])
    for j in range(i + 1, nat):
      d = dist[i, j]
      if (d < 1e-4) or (d > 7.4):
        continue
      rj = _cov_radius_bohr(zs[j])
      if (i < i_limit):
        tcov = float(np.clip(ri / max(1e-6, ri + rj), 0.2, 0.8))
        dv = coords[j] - coords[i]
        if (d <= 1.65 * (ri + rj) + 1.0):
          for t in (0.35, 0.50, 0.65):
            pair_pts.append(coords[i] + t * dv)
          if (min(abs(tcov - 0.35), abs(tcov - 0.50), abs(tcov - 0.65)) > 0.04):
            pair_pts.append(coords[i] + tcov * dv)
        else:
          pair_pts.append(coords[i] + 0.50 * dv)
          if (abs(tcov - 0.50) > 0.06):
            pair_pts.append(coords[i] + tcov * dv)
      if include_rings_cages:
        if (d <= 1.35 * (ri + rj) + 0.6):
          adj_cov[i].append(j)
          adj_cov[j].append(i)
          adj_cov_set[i].add(j)
          adj_cov_set[j].add(i)
        if (d <= 5.8):
          adj_med[i].append(j)
          adj_med[j].append(i)

  if pair_pts:
    ess_list.append(np.array(pair_pts, dtype=np.float64))

  if (not include_rings_cages):
    res_ess = np.vstack(ess_list)
    if any_pbc:
      res_ess[nat_canon:] = _wrap_points_pbc(res_ess[nat_canon:], field)
    return (res_ess, empty) if return_split else res_ess

  # Short covalent cycles (3..8-membered rings touching at least one canonical atom)
  ring_centroids = []
  for cyc in _find_short_cycles(adj_cov, max_len=8):
    if (not any_pbc) or any((v < nat_canon) for v in cyc):
      rc = np.mean(coords[cyc], axis=0)
      ring_centroids.append(rc)

  # Nearby triples (3-rings, metallocene M-C-C faces, hydrogen-bond rings)
  tri_ess = []
  tri_bulk = []
  for i in range(i_limit):
    nbrs = [j for j in adj_med[i] if (j > i)]
    for a_i in range(len(nbrs)):
      j = nbrs[a_i]
      ij_cov = (j in adj_cov_set[i])
      for b_i in range(a_i + 1, len(nbrs)):
        k = nbrs[b_i]
        if (dist[j, k] <= 5.8):
          pt = (coords[i] + coords[j] + coords[k]) / 3.0
          if (ij_cov or (k in adj_cov_set[i]) or (k in adj_cov_set[j])):
            tri_ess.append(pt)
          else:
            tri_bulk.append(pt)
  if tri_ess:
    ess_list.append(_dedup_points(np.array(tri_ess, dtype=np.float64), 0.20))
  if tri_bulk:
    bulk_list.append(_dedup_points(np.array(tri_bulk, dtype=np.float64), 0.32))

  if ring_centroids:
    rc_arr = _dedup_points(np.array(ring_centroids, dtype=np.float64), 0.15)
    ess_list.append(rc_arr)
    # Seeds between ring centroids and nearby atoms / other ring centroids (metallocene / cage CPs!)
    cage_pts = []
    for r_i in range(rc_arr.shape[0]):
      rc = rc_arr[r_i]
      for a_i in range(nat):
        d_ra = float(np.linalg.norm(rc - coords[a_i]))
        if (0.5 < d_ra < 6.0):
          for t in (0.25, 0.50, 0.75):
            cage_pts.append(rc + t * (coords[a_i] - rc))
      for r_j in range(r_i + 1, rc_arr.shape[0]):
        if (float(np.linalg.norm(rc - rc_arr[r_j])) < 8.0):
          for t in (0.25, 0.50, 0.75):
            cage_pts.append(rc + t * (rc_arr[r_j] - rc))
    if cage_pts:
      ess_list.append(_dedup_points(np.array(cage_pts, dtype=np.float64), 0.20))

  # Compact 4-tuples for cage structures (cubane, adamantane, tetrahedral clusters, crystal voids)
  tet_pts = []
  if (i_limit <= 80):
    for i in range(i_limit):
      nbrs = [j for j in adj_med[i] if (j > i)]
      if (len(nbrs) > 12):
        nbrs = sorted(nbrs, key=lambda j: dist[i, j])[:12]
      ln = len(nbrs)
      for a_i in range(ln):
        j = nbrs[a_i]
        for b_i in range(a_i + 1, ln):
          k = nbrs[b_i]
          if (dist[j, k] > 5.8):
            continue
          for c_i in range(b_i + 1, ln):
            m = nbrs[c_i]
            if ((dist[j, m] <= 5.8) and (dist[k, m] <= 5.8)):
              tet_pts.append(0.25 * (coords[i] + coords[j] + coords[k] + coords[m]))
  if tet_pts:
    bulk_list.append(_dedup_points(np.array(tet_pts, dtype=np.float64), 0.35))

  res_ess = np.vstack(ess_list) if ess_list else empty
  res_bulk = np.vstack(bulk_list) if bulk_list else empty
  if any_pbc:
    if (res_ess.shape[0] > nat_canon):
      res_ess = np.vstack([
        _wrap_points_pbc(res_ess[:nat_canon], field),
        _dedup_points(_wrap_points_pbc(res_ess[nat_canon:], field), 0.16),
      ])
    elif (res_ess.shape[0] > 0):
      res_ess = _wrap_points_pbc(res_ess, field)
    if (res_bulk.shape[0] > 0):
      res_bulk = _dedup_points(_wrap_points_pbc(res_bulk, field), 0.28)
  if return_split:
    return (res_ess, res_bulk)
  return np.vstack([a for a in (res_ess, res_bulk) if a.shape[0] > 0])


def _trilinear_rho_grid(pts, rho_3d, r0, J_grid):
  nx, ny, nz = rho_3d.shape
  u = np.dot(pts - r0[None, :], J_grid.T)
  in_b = (
    (u[:, 0] >= 0.0) & (u[:, 0] <= nx - 1.0) &
    (u[:, 1] >= 0.0) & (u[:, 1] <= ny - 1.0) &
    (u[:, 2] >= 0.0) & (u[:, 2] <= nz - 1.0)
  )
  ux = np.clip(u[:, 0], 0.0, max(0.0, nx - 1.000001))
  uy = np.clip(u[:, 1], 0.0, max(0.0, ny - 1.000001))
  uz = np.clip(u[:, 2], 0.0, max(0.0, nz - 1.000001))
  i0 = np.clip(np.floor(ux).astype(np.int32), 0, max(0, nx - 2))
  j0 = np.clip(np.floor(uy).astype(np.int32), 0, max(0, ny - 2))
  k0 = np.clip(np.floor(uz).astype(np.int32), 0, max(0, nz - 2))
  tx = ux - i0
  ty = uy - j0
  tz = uz - k0
  c00 = rho_3d[i0, j0, k0] * (1.0 - tx) + rho_3d[i0 + 1, j0, k0] * tx
  c10 = rho_3d[i0, j0 + 1, k0] * (1.0 - tx) + rho_3d[i0 + 1, j0 + 1, k0] * tx
  c01 = rho_3d[i0, j0, k0 + 1] * (1.0 - tx) + rho_3d[i0 + 1, j0, k0 + 1] * tx
  c11 = rho_3d[i0, j0 + 1, k0 + 1] * (1.0 - tx) + rho_3d[i0 + 1, j0 + 1, k0 + 1] * tx
  val = (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) + (c01 * (1.0 - ty) + c11 * ty) * tz
  return (val, in_b)


def _prerelax_bulk_seeds_on_grid(bulk_pts, rho_3d, r0, step_matrix, nuc_pts, rho_min):
  if (bulk_pts.shape[0] == 0) or (rho_3d is None):
    return bulk_pts
  nx, ny, nz = rho_3d.shape
  if (min(nx, ny, nz) < 6):
    return bulk_pts
  J_grid = np.linalg.inv(step_matrix)
  r_val, in_b = _trilinear_rho_grid(bulk_pts, rho_3d, r0, J_grid)
  keep = (~in_b) | (r_val >= 0.25 * rho_min)
  pts = bulk_pts[keep].copy()
  if (pts.shape[0] == 0) or (min(nx, ny, nz) < 34):
    return pts

  for _ in range(4):
    u = np.dot(pts - r0[None, :], J_grid.T)
    ok = (
      (u[:, 0] >= 1.2) & (u[:, 0] <= nx - 2.2) &
      (u[:, 1] >= 1.2) & (u[:, 1] <= ny - 2.2) &
      (u[:, 2] >= 1.2) & (u[:, 2] <= nz - 2.2)
    )
    if (nuc_pts.shape[0] > 0):
      d2_nuc = np.min(np.sum((pts[:, None, :] - nuc_pts[None, :, :]) ** 2, axis=2), axis=1)
      ok &= (d2_nuc > 0.85 * 0.85)
    idx = np.flatnonzero(ok)
    if (idx.size == 0):
      break
    ui = u[idx]
    ic = np.clip(np.rint(ui[:, 0]).astype(np.int32), 1, nx - 2)
    jc = np.clip(np.rint(ui[:, 1]).astype(np.int32), 1, ny - 2)
    kc = np.clip(np.rint(ui[:, 2]).astype(np.int32), 1, nz - 2)
    du = ui - np.column_stack([ic, jc, kc])

    f000 = rho_3d[ic, jc, kc]
    ok_r = (f000 >= 0.25 * rho_min)
    if (not np.any(ok_r)):
      break
    idx = idx[ok_r]
    ic, jc, kc, du, f000 = ic[ok_r], jc[ok_r], kc[ok_r], du[ok_r], f000[ok_r]

    fxp, fxm = rho_3d[ic + 1, jc, kc], rho_3d[ic - 1, jc, kc]
    fyp, fym = rho_3d[ic, jc + 1, kc], rho_3d[ic, jc - 1, kc]
    fzp, fzm = rho_3d[ic, jc, kc + 1], rho_3d[ic, jc, kc - 1]

    gu0 = np.column_stack([0.5 * (fxp - fxm), 0.5 * (fyp - fym), 0.5 * (fzp - fzm)])
    huu = fxp - 2.0 * f000 + fxm
    hvv = fyp - 2.0 * f000 + fym
    hww = fzp - 2.0 * f000 + fzm
    huv = 0.25 * (rho_3d[ic + 1, jc + 1, kc] - rho_3d[ic + 1, jc - 1, kc] - rho_3d[ic - 1, jc + 1, kc] + rho_3d[ic - 1, jc - 1, kc])
    huw = 0.25 * (rho_3d[ic + 1, jc, kc + 1] - rho_3d[ic + 1, jc, kc - 1] - rho_3d[ic - 1, jc, kc + 1] + rho_3d[ic - 1, jc, kc - 1])
    hvw = 0.25 * (rho_3d[ic, jc + 1, kc + 1] - rho_3d[ic, jc + 1, kc - 1] - rho_3d[ic, jc - 1, kc + 1] + rho_3d[ic, jc - 1, kc - 1])

    H_u = np.empty((idx.size, 3, 3), dtype=np.float64)
    H_u[:, 0, 0] = huu
    H_u[:, 1, 1] = hvv
    H_u[:, 2, 2] = hww
    H_u[:, 0, 1] = H_u[:, 1, 0] = huv
    H_u[:, 0, 2] = H_u[:, 2, 0] = huw
    H_u[:, 1, 2] = H_u[:, 2, 1] = hvw

    g_loc = gu0 + np.einsum('nij,nj->ni', H_u, du)
    ev, evec = np.linalg.eigh(H_u)
    hs = np.maximum(1e-6, np.max(np.abs(ev), axis=1, keepdims=True))
    gp = np.einsum('nij,ni->nj', evec, g_loc)
    reg = 2e-2 * hs
    st_e = -ev * gp / (ev * ev + reg * reg + 1e-30)
    du_step = np.einsum('nij,nj->ni', evec, st_e)
    dx = np.dot(du_step, step_matrix.T)
    dn = np.linalg.norm(dx, axis=1, keepdims=True)
    dx *= np.minimum(1.0, 0.18 / np.maximum(dn, 1e-30))
    pts[idx] += dx

  r_val2, in_b2 = _trilinear_rho_grid(pts, rho_3d, r0, J_grid)
  return pts[(~in_b2) | (r_val2 >= 0.25 * rho_min)]


def _refine_seeds_newton(field, seeds, bbox_min, bbox_max, rho_min=1e-5, max_iter=45, g_tol_override=None,
                         only_attractors_bcps=False,
                         progress_fn=None, progress_label='Refining critical points', interrupt_fn=None):
  seeds = np.asarray(seeds, dtype=np.float64).reshape(-1, 3)
  if (seeds.shape[0] == 0):
    return np.zeros((0, 3), dtype=np.float64)

  is_ana = field.is_analytical
  if (g_tol_override is not None) and is_ana:
    g_tol = float(g_tol_override)
    step_tol = max(1e-11, 10.0 * g_tol)
  else:
    g_tol = 1e-10 if is_ana else 1e-7
    step_tol = 1e-9 if is_ana else 1e-7
  trust_rad = 0.25 if is_ana else 0.20

  pts = seeds.copy()
  n_total = pts.shape[0]
  active = np.arange(n_total, dtype=np.int32)
  low_rho_streak = np.zeros(n_total, dtype=np.int32)
  converged = []

  for it in range(max_iter):
    if ((interrupt_fn is not None) and interrupt_fn()):
      break
    if (active.size == 0):
      break
    if (progress_fn is not None):
      _emit_progress(progress_fn, '{0}: {1}/{2} seeds ...'.format(progress_label, n_total - active.size, n_total))

    cur = pts[active]
    rho, grad, hess, _ = field.evaluate(cur, need_hess=True)
    gnorm = np.linalg.norm(grad, axis=1)
    evals, evecs = np.linalg.eigh(hess)
    hscale = np.maximum(1.0, np.max(np.abs(evals), axis=1))

    # Projections of gradient onto Hessian eigenvectors: shape (M, 3)
    g_proj = np.einsum('nij,ni->nj', evecs, grad)
    reg = np.where(gnorm[:, None] > 1e-3, 1e-4 * hscale[:, None], 1e-13 * hscale[:, None])
    step_eig = -evals * g_proj / (evals * evals + reg * reg + 1e-30)
    step = np.einsum('nij,nj->ni', evecs, step_eig)
    snorm = np.linalg.norm(step, axis=1)

    conv_mask = (
      (rho >= rho_min) &
      (np.min(np.abs(evals), axis=1) > (1e-9 if is_ana else 1e-6)) &
      (gnorm <= np.maximum(g_tol, (1e-12 if is_ana else 1e-7) * hscale)) &
      (snorm <= np.maximum(step_tol, 1e-11))
    )
    if (not is_ana):
      conv_mask &= field.in_bounds_mask(cur, tol=-1e-3)

    if np.any(conv_mask):
      # Take one final tiny polish step if safe
      c_pts = cur[conv_mask] + np.where(snorm[conv_mask, None] < 1e-4, step[conv_mask], 0.0)
      converged.append(c_pts)

    prune_rcp_ccp = (
      only_attractors_bcps & (gnorm < 2e-3) & (snorm < 0.08) & (evals[:, 1] > 1e-3)
    )
    keep = (~conv_mask) & (~prune_rcp_ccp)
    if (not np.any(keep)):
      break

    active = active[keep]
    cur = cur[keep]
    rho = rho[keep]
    gnorm = gnorm[keep]
    step = step[keep]
    snorm = snorm[keep]

    # Trust-region cap
    scale = np.minimum(1.0, trust_rad / np.maximum(snorm, 1e-30))
    d_step = step * scale[:, None]
    trial = cur + d_step

    # Single backtracking check on |grad| for points not yet in the quadratic basin
    check_bt = (gnorm > 1e-4) & ((snorm >= 0.04) | (gnorm >= 0.05))
    if np.any(check_bt):
      bt_idx = np.flatnonzero(check_bt)
      _, g_tr = field.evaluate(trial[bt_idx], need_hess=False)
      gn_tr = np.linalg.norm(g_tr, axis=1)
      worse = gn_tr > 1.05 * gnorm[bt_idx]
      if np.any(worse):
        w_idx = bt_idx[worse]
        trial2 = cur[w_idx] + 0.25 * d_step[w_idx]
        _, g_tr2 = field.evaluate(trial2, need_hess=False)
        gn_tr2 = np.linalg.norm(g_tr2, axis=1)
        use2 = gn_tr2 <= gn_tr[worse]
        trial[w_idx[use2]] = trial2[use2]
        still_bad = w_idx[~use2]
        if (still_bad.size > 0):
          trial[still_bad] = cur[still_bad] + 0.0625 * d_step[still_bad]

    if any(getattr(field, 'pbc', (False, False, False))):
      trial = _wrap_points_pbc(trial, field)
    pts[active] = trial

    # Prune points outside bounding box or stuck in vacuum
    if all(getattr(field, 'pbc', (False, False, False))):
      in_box = np.ones(trial.shape[0], dtype=np.bool_)
    else:
      in_box = np.all((trial >= bbox_min[None, :]) & (trial <= bbox_max[None, :]), axis=1)
    if (not is_ana):
      in_box &= field.in_bounds_mask(trial, tol=-1e-3)
    low_rho = (rho < 0.2 * rho_min)
    low_rho_streak[active[low_rho]] += 1
    low_rho_streak[active[~low_rho]] = 0
    alive = in_box & (low_rho_streak[active] < 4)
    active = active[alive]

    # Collapse duplicate trajectories that merged onto the same Newton path
    if (it in (2, 5, 10, 16)) and (active.size > 12):
      dtol = 2.5e-3 if (it == 2) else (1.2e-3 if (it == 5) else 6e-4)
      dtol2 = dtol * dtol
      order_g = np.argsort(gnorm[alive])
      act_sorted = active[order_g]
      cur_sorted = pts[act_sorted]
      keep_act = [int(act_sorted[0])]
      kept_xyz = cur_sorted[0:1].copy()
      for ki in range(1, act_sorted.size):
        pk = cur_sorted[ki]
        if (float(np.min(np.sum((kept_xyz - pk[None, :]) ** 2, axis=1))) > dtol2):
          keep_act.append(int(act_sorted[ki]))
          if (len(keep_act) % 64 == 0):
            kept_xyz = pts[np.array(keep_act, dtype=np.int32)]
          else:
            kept_xyz = np.vstack([kept_xyz, pk[None, :]])
      active = np.array(keep_act, dtype=np.int32)

  # Accept near-converged stragglers on interpolated grids or steep heavy-atom cores
  if (active.size > 0):
    cur = pts[active]
    rho, grad, hess, _ = field.evaluate(cur, need_hess=True)
    gnorm = np.linalg.norm(grad, axis=1)
    evals, evecs = np.linalg.eigh(hess)
    hscale = np.maximum(1.0, np.max(np.abs(evals), axis=1))
    g_proj = np.einsum('nij,ni->nj', evecs, grad)
    reg = 1e-13 * hscale[:, None]
    step_end = np.einsum('nij,nj->ni', evecs, -evals * g_proj / (evals * evals + reg * reg + 1e-30))
    snorm_end = np.linalg.norm(step_end, axis=1)
    eig_min_strag = 1e-8 if (is_ana or any(getattr(field, 'pbc', (False, False, False)))) else 1e-5
    ok = (
      (rho >= rho_min) &
      (np.min(np.abs(evals), axis=1) > eig_min_strag) &
      (gnorm <= np.maximum(1e-7 if is_ana else 5e-5, 1e-10 * hscale)) &
      (snorm_end <= (1e-5 if is_ana else 2e-3))
    )
    if (not is_ana):
      ok &= field.in_bounds_mask(cur, tol=-1e-2)
    if np.any(ok):
      converged.append(cur[ok])

  if (not converged):
    return np.zeros((0, 3), dtype=np.float64)
  out_conv = np.vstack(converged)
  if any(getattr(field, 'pbc', (False, False, False))):
    out_conv = _wrap_points_pbc(out_conv, field)
  return out_conv


def _classify_and_dedup_cps(field, raw_pts, centers, rho_min=1e-5):
  if (raw_pts.shape[0] == 0):
    return []

  any_pbc, _, _, _, _, _, _ = _field_pbc_info(field)
  if any_pbc:
    raw_pts = _wrap_points_pbc(raw_pts, field)
    shifts_arr, _ = _periodic_image_shifts(field, max_shell=1)
  else:
    shifts_arr = None

  is_ana = field.is_analytical
  dup_tol = 1e-3 if is_ana else 2.5e-2
  rho, grad, hess, g_kin = field.evaluate(raw_pts, need_hess=True)
  gnorm = np.linalg.norm(grad, axis=1)
  evals, evecs = np.linalg.eigh(hess)
  hscale = np.maximum(1.0, np.max(np.abs(evals), axis=1))
  rel_g = gnorm / hscale

  # Sort candidates by convergence quality (lowest rel_g first) before deduplicating
  order = np.argsort(rel_g)
  kept_indices = []
  kept_pts = []
  dup_tol2 = dup_tol * dup_tol
  eig_zero_tol = 1e-8 if (is_ana or any_pbc) else 1e-5

  for idx in order:
    if (rho[idx] < rho_min):
      continue
    if (np.min(np.abs(evals[idx])) <= eig_zero_tol):
      continue
    p = raw_pts[idx]
    if kept_pts:
      if any_pbc:
        d2, _ = _min_image_dist2_and_vec(kept_pts, p, shifts_arr)
      else:
        d2 = np.sum((np.asarray(kept_pts) - p[None, :]) ** 2, axis=1)
      if (float(np.min(d2)) <= dup_tol2):
        continue
    kept_indices.append(int(idx))
    kept_pts.append(p)

  nuc_coords_orig = np.array([c['xyz'] for c in centers], dtype=np.float64) if centers else np.zeros((0, 3))
  nuc_coords = _wrap_points_pbc(nuc_coords_orig, field) if (any_pbc and (nuc_coords_orig.shape[0] > 0)) else nuc_coords_orig
  nuc_Z = [int(c.get('Z', 0)) for c in centers] if centers else []
  nuc_names = [''.join(c.get('name', 'X{0}'.format(i + 1)).split()) for i, c in enumerate(centers)] if centers else []

  type_order = {'NCP': 0, 'NNA': 1, 'BCP': 2, 'RCP': 3, 'CCP': 4}
  cps = []

  for idx in kept_indices:
    ev = evals[idx].copy()
    vec = evecs[idx].copy()
    # Ensure right-handed eigenframe
    if (np.linalg.det(vec) < 0.0):
      vec[:, 2] *= -1.0
    signs = int(np.sum(np.where(ev > 0.0, 1, -1)))
    p = raw_pts[idx].copy()
    rv = float(rho[idx])
    gv = float(gnorm[idx])
    lap = float(ev[0] + ev[1] + ev[2])

    atom_idx = None
    conn = ''
    ellip = None
    if (signs == -3):
      matched_atom = None
      if (nuc_coords.shape[0] > 0):
        if any_pbc:
          d2_nuc, vec_nuc = _min_image_dist2_and_vec(nuc_coords, p, shifts_arr)
          dists = np.sqrt(d2_nuc)
        else:
          dists = np.linalg.norm(nuc_coords - p[None, :], axis=1)
          vec_nuc = None
        best_a = int(np.argmin(dists))
        if ((nuc_Z[best_a] >= 1) and (dists[best_a] <= (0.35 if is_ana else 0.55))):
          matched_atom = best_a
          if any_pbc and (vec_nuc is not None):
            p = nuc_coords_orig[best_a] + vec_nuc[best_a]
      if (matched_atom is not None):
        cp_type = 'NCP'
        atom_idx = matched_atom
        conn = nuc_names[matched_atom]
      else:
        cp_type = 'NNA'
        conn = 'Non-nuclear'
    elif (signs == -1):
      cp_type = 'BCP'
      ellip = float(ev[0] / ev[1] - 1.0) if (abs(ev[1]) > 1e-15) else 0.0
    elif (signs == 1):
      cp_type = 'RCP'
    else:
      cp_type = 'CCP'

    G_val = float(g_kin[idx]) if (g_kin is not None) else None
    V_val = (0.25 * lap - 2.0 * G_val) if (G_val is not None) else None
    H_val = (G_val + V_val) if (G_val is not None) else None

    cps.append({
      'type': cp_type,
      'rank': 3,
      'signature': signs,
      'xyz': p,
      'rho': rv,
      'grad_norm': gv,
      'laplacian': lap,
      'evals': ev,
      'evecs': vec,
      'ellipticity': ellip,
      'G': G_val,
      'V': V_val,
      'H': H_val,
      'atom_idx': atom_idx,
      'label': '',
      'connectivity': conn,
      'connected_cps': [],
      'path_length': None,
      'geom_length': None,
      '_sort_key': (
        type_order[cp_type],
        atom_idx if (atom_idx is not None) else 999999,
        -rv,
      ),
    })

  cps.sort(key=lambda c: c['_sort_key'])
  counters = {'NCP': 0, 'NNA': 0, 'BCP': 0, 'RCP': 0, 'CCP': 0}
  for i, cp in enumerate(cps):
    cp.pop('_sort_key', None)
    cp['index'] = i + 1
    t = cp['type']
    counters[t] += 1
    if (t == 'NCP'):
      cp['label'] = cp['connectivity']
    else:
      cp['label'] = '{0}{1}'.format(t, counters[t])
  return cps


def _poincare_hopf_sum(cps):
  counts = {'NCP': 0, 'NNA': 0, 'BCP': 0, 'RCP': 0, 'CCP': 0}
  for cp in cps:
    counts[cp['type']] += 1
  ph = (counts['NCP'] + counts['NNA']) - counts['BCP'] + counts['RCP'] - counts['CCP']
  return (ph, counts)


def find_critical_points(field, grid_info=None, rho_min=None, accuracy='Medium', only_attractors_bcps=False,
                         progress_fn=None, interrupt_fn=None):
  acc = get_accuracy_params(accuracy)
  if (rho_min is None):
    rho_min = acc['rho_min']
  centers = field.centers
  any_pbc, pbc_field, _, _, _, _, _ = _field_pbc_info(field)
  if isinstance(field, SplineGridDensityField) and any_pbc:
    corners = []
    nx, ny, nz = field.ngrid
    for iu in (0, nx):
      for iv in (0, ny):
        for iw in (0, nz):
          corners.append(field.r0 + np.dot(field.A, np.array([iu, iv, iw], dtype=np.float64)))
    c_arr = np.array(corners)
    bbox_min = np.min(c_arr, axis=0) - 5.0
    bbox_max = np.max(c_arr, axis=0) + 5.0
  elif centers:
    c_xyz = np.array([c['xyz'] for c in centers], dtype=np.float64)
    bbox_min = np.min(c_xyz, axis=0) - 5.0
    bbox_max = np.max(c_xyz, axis=0) + 5.0
  elif isinstance(field, SplineGridDensityField):
    corners = []
    nx, ny, nz = field.ngrid
    for iu in (0, nx - 1):
      for iv in (0, ny - 1):
        for iw in (0, nz - 1):
          corners.append(field.r0 + np.dot(field.A, np.array([iu, iv, iw], dtype=np.float64)))
    c_arr = np.array(corners)
    bbox_min = np.min(c_arr, axis=0)
    bbox_max = np.max(c_arr, axis=0)
  else:
    bbox_min = np.array([-10.0, -10.0, -10.0])
    bbox_max = np.array([10.0, 10.0, 10.0])

  _emit_progress(progress_fn, 'Seeding critical points ...', 8)

  ess_geom, bulk_geom = _generate_geometric_seeds(
    centers, include_rings_cages=(not only_attractors_bcps), return_split=True, field=field
  )
  bulk_batches = []
  if (bulk_geom.shape[0] > 0):
    bulk_batches.append(bulk_geom)

  ref_vol = None
  ref_r0 = None
  ref_A = None

  # Discretized 3D grid initial guesses
  if isinstance(field, SplineGridDensityField):
    ref_vol, ref_r0, ref_A = (field.vol, field.r0, field.A)
    g_seeds = _extract_grid_seeds(field.vol, field.r0, field.A, rho_min=rho_min, pbc=pbc_field)
    if (g_seeds.shape[0] > 0):
      if any_pbc:
        g_seeds = _wrap_points_pbc(g_seeds, field)
      bulk_batches.append(g_seeds)
  elif (grid_info is not None) and (grid_info.get('rho_3d') is not None):
    ref_vol, ref_r0, ref_A = (grid_info['rho_3d'], grid_info['r0'], grid_info['step_matrix'])
    g_seeds = _extract_grid_seeds(ref_vol, ref_r0, ref_A, rho_min=rho_min)
    if (g_seeds.shape[0] > 0):
      bulk_batches.append(g_seeds)
  elif field.is_analytical and centers:
    g_max = int(acc['seed_grid_max'])
    span = np.maximum(bbox_max - bbox_min - 4.0, 4.0)
    r0_c = 0.5 * (bbox_min + bbox_max) - 0.5 * span
    h_step = max(0.24, float(np.max(span)) / float(g_max))
    nx = max(12, min(g_max + 4, int(math.ceil(span[0] / h_step)) + 1))
    ny = max(12, min(g_max + 4, int(math.ceil(span[1] / h_step)) + 1))
    nz = max(12, min(g_max + 4, int(math.ceil(span[2] / h_step)) + 1))
    step_mat = np.diag([span[0] / (nx - 1), span[1] / (ny - 1), span[2] / (nz - 1)])
    ux = np.linspace(r0_c[0], r0_c[0] + span[0], nx)
    uy = np.linspace(r0_c[1], r0_c[1] + span[1], ny)
    uz = np.linspace(r0_c[2], r0_c[2] + span[2], nz)
    X, Y, Z = np.meshgrid(ux, uy, uz, indexing='ij')
    pts_c = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    rho_coarse = field.evaluate_rho_only(pts_c, interrupt=(interrupt_fn() if interrupt_fn else False)).reshape(nx, ny, nz)
    ref_vol, ref_r0, ref_A = (rho_coarse, r0_c, step_mat)
    g_seeds = _extract_grid_seeds(rho_coarse, r0_c, step_mat, rho_min=rho_min)
    if (g_seeds.shape[0] > 0):
      bulk_batches.append(g_seeds)

  if (ess_geom.shape[0] == 0) and (not bulk_batches):
    return ([], {'NCP': 0, 'NNA': 0, 'BCP': 0, 'RCP': 0, 'CCP': 0}, 0)

  nuc_pts = np.array([c['xyz'] for c in centers], dtype=np.float64) if centers else np.zeros((0, 3))
  dedup_tol = float(acc['seed_dedup'])

  # Keep topological essential seeds unrelaxed (filtering only pure vacuum far from nuclei)
  ess_other = _dedup_points(ess_geom[nuc_pts.shape[0]:], min(0.22, dedup_tol)) if (ess_geom.shape[0] > nuc_pts.shape[0]) else np.zeros((0, 3), dtype=np.float64)
  if (ess_other.shape[0] > 0) and field.is_analytical and (ref_vol is not None):
    J_ref = np.linalg.inv(ref_A)
    rv_e, in_e = _trilinear_rho_grid(ess_other, ref_vol, ref_r0, J_ref)
    if (nuc_pts.shape[0] > 0):
      d2_ne = np.min(np.sum((ess_other[:, None, :] - nuc_pts[None, :, :]) ** 2, axis=2), axis=1)
      ess_other = ess_other[(~in_e) | (d2_ne <= 1.44) | (rv_e >= 0.12 * rho_min)]
    else:
      ess_other = ess_other[(~in_e) | (rv_e >= 0.12 * rho_min)]
  ess_all = np.vstack([a for a in (nuc_pts, ess_other) if a.shape[0] > 0]) if ((nuc_pts.shape[0] > 0) or (ess_other.shape[0] > 0)) else np.zeros((0, 3), dtype=np.float64)

  # Pre-screen and grid-relax volumetric bulk seeds so redundant grid/tetrahedral guesses collapse before analytical Hessians
  if bulk_batches:
    bulk_raw = _dedup_points(np.vstack(bulk_batches), dedup_tol)
    if field.is_analytical and (ref_vol is not None):
      bulk_rel = _prerelax_bulk_seeds_on_grid(bulk_raw, ref_vol, ref_r0, ref_A, nuc_pts, rho_min)
      bulk_ded = _dedup_points(bulk_rel, max(0.20, 0.75 * dedup_tol))
    else:
      bulk_ded = bulk_raw
    if (ess_all.shape[0] > 0) and (bulk_ded.shape[0] > 0):
      d2_eb = np.min(np.sum((bulk_ded[:, None, :] - ess_all[None, :, :]) ** 2, axis=2), axis=1)
      bulk_ded = bulk_ded[d2_eb > (0.18 * 0.18)]
    all_seeds = np.vstack([ess_all, bulk_ded]) if (ess_all.shape[0] > 0) else bulk_ded
  else:
    all_seeds = ess_all

  if (not field.is_analytical):
    all_seeds = all_seeds[field.in_bounds_mask(all_seeds, tol=-1e-3)]

  raw_conv = _refine_seeds_newton(
    field, all_seeds, bbox_min, bbox_max, rho_min=rho_min,
    max_iter=int(acc['newton_max_iter']), g_tol_override=acc['newton_tol'],
    only_attractors_bcps=only_attractors_bcps,
    progress_fn=progress_fn, progress_label='Refining critical points', interrupt_fn=interrupt_fn
  )
  cps = _classify_and_dedup_cps(field, raw_conv, centers, rho_min=rho_min)
  if only_attractors_bcps:
    cps = [cp for cp in cps if cp['type'] in ('NCP', 'NNA', 'BCP')]
    for idx_i, cp in enumerate(cps):
      cp['index'] = idx_i + 1
    ph, counts = _poincare_hopf_sum(cps)
    return (cps, counts, ph)

  ph, counts = _poincare_hopf_sum(cps)
  target_ph = 0 if any_pbc else 1

  if (field.is_analytical or any_pbc) and (ph != target_ph) and (len(cps) >= 2) and (not (interrupt_fn and interrupt_fn())):
    extra = []
    cp_xyz = np.array([c['xyz'] for c in cps], dtype=np.float64)
    ncp = cp_xyz.shape[0]
    shifts_ex, _ = _periodic_image_shifts(field, max_shell=1) if any_pbc else (np.zeros((1, 3), dtype=np.float64), [(0, 0, 0)])
    for i in range(ncp):
      for sh_i, sh_v in enumerate(shifts_ex):
        j_start = (i + 1) if (sh_i == 0) else 0
        for j in range(j_start, ncp):
          pj = cp_xyz[j] + sh_v
          d = float(np.linalg.norm(cp_xyz[i] - pj))
          if (0.2 < d < 6.0):
            extra.append(0.5 * (cp_xyz[i] + pj))
      if cps[i]['type'] in ('BCP', 'RCP'):
        for m in range(3):
          v = cps[i]['evecs'][:, m]
          for dist_s in (0.4, 0.9, 1.5):
            extra.append(cp_xyz[i] + dist_s * v)
            extra.append(cp_xyz[i] - dist_s * v)
    if extra:
      extra_pts = np.array(extra, dtype=np.float64)
      if any_pbc:
        extra_pts = _wrap_points_pbc(extra_pts, field)
      extra_arr = _dedup_points(extra_pts, float(acc['seed_dedup']) * 0.85)
      raw_extra = _refine_seeds_newton(
        field, extra_arr, bbox_min, bbox_max, rho_min=rho_min,
        max_iter=int(acc['newton_max_iter']), g_tol_override=acc['newton_tol'],
        progress_fn=progress_fn, progress_label='Refining extra seeds', interrupt_fn=interrupt_fn
      )
      if (raw_extra.shape[0] > 0):
        combined = np.vstack([raw_conv, raw_extra]) if (raw_conv.shape[0] > 0) else raw_extra
        cps = _classify_and_dedup_cps(field, combined, centers, rho_min=rho_min)
        ph, counts = _poincare_hopf_sum(cps)

  return (cps, counts, ph)


def _rk4_unit_step(field, pts, sign, ds, g1=None):
  if (g1 is None):
    _, g1 = field.evaluate(pts, need_hess=False)
  n1 = np.maximum(np.sqrt(np.sum(g1 * g1, axis=1, keepdims=True)), 1e-30)
  k1 = sign * (g1 / n1)

  _, g2 = field.evaluate(pts + 0.5 * ds[:, None] * k1, need_hess=False)
  n2 = np.maximum(np.sqrt(np.sum(g2 * g2, axis=1, keepdims=True)), 1e-30)
  k2 = sign * (g2 / n2)

  _, g3 = field.evaluate(pts + 0.5 * ds[:, None] * k2, need_hess=False)
  n3 = np.maximum(np.sqrt(np.sum(g3 * g3, axis=1, keepdims=True)), 1e-30)
  k3 = sign * (g3 / n3)

  p4 = pts + ds[:, None] * k3
  rho4, g4 = field.evaluate(p4, need_hess=False)
  n4 = np.maximum(np.sqrt(np.sum(g4 * g4, axis=1, keepdims=True)), 1e-30)
  k4 = sign * (g4 / n4)

  next_pts = pts + (ds[:, None] / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
  return (next_pts, k1, k4, rho4)


def _polyline_length(pts):
  if (pts.shape[0] < 2):
    return 0.0
  d = np.diff(pts, axis=0)
  return float(np.sum(np.sqrt(np.sum(d * d, axis=1))))


def _closest_approach_to_point(poly, target):
  if (poly.shape[0] == 1):
    dv = poly[0] - target
    return (math.sqrt(float(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2])), poly[0], 0)
  p0 = poly[:-1]
  p1 = poly[1:]
  seg = p1 - p0
  seg_len2 = np.sum(seg * seg, axis=1)
  t = np.where(seg_len2 > 1e-24, np.sum((target[None, :] - p0) * seg, axis=1) / np.maximum(seg_len2, 1e-24), 0.0)
  t = np.clip(t, 0.0, 1.0)
  proj = p0 + t[:, None] * seg
  dp = proj - target[None, :]
  d2 = np.sum(dp * dp, axis=1)
  best = int(np.argmin(d2))
  return (math.sqrt(float(d2[best])), proj[best], best + 1)


def _clip_segment_to_box(p_prev, p_next, box_r0, box_J, box_ngrid, pbc=(False, False, False)):
  u0 = np.dot(p_prev - box_r0, box_J.T)
  u1 = np.dot(p_next - box_r0, box_J.T)
  du = u1 - u0
  t_hit = 1.0
  for d in range(3):
    if pbc[d]:
      continue
    hi = float(box_ngrid[d] - 1)
    if (u1[d] < 0.0) and (abs(du[d]) > 1e-15):
      t_d = (0.0 - u0[d]) / du[d]
      if (0.0 <= t_d < t_hit):
        t_hit = t_d
    elif (u1[d] > hi) and (abs(du[d]) > 1e-15):
      t_d = (hi - u0[d]) / du[d]
      if (0.0 <= t_d < t_hit):
        t_hit = t_d
  return p_prev + t_hit * (p_next - p_prev)


def _trace_downhill_rays(field, starts, dirs_init, bound_mode, rho_bound, box_spec,
                         stop_targets=None, max_steps=180, ds_base=0.055, max_dist_from_start=None,
                         progress_fn=None, progress_label=None, group_ids=None, n_groups=0,
                         interrupt_fn=None):
  n = starts.shape[0]
  if (n == 0):
    return ([], np.full(0, -1, dtype=np.int32))

  paths = [[starts[i].copy()] for i in range(n)]
  hit_target = np.full(n, -1, dtype=np.int32)
  cur = starts.copy()
  prev_dir = dirs_init.copy()
  active = np.arange(n, dtype=np.int32)
  group_arr = np.asarray(group_ids, dtype=np.int32) if (group_ids is not None) else None
  max_d_arr = np.asarray(max_dist_from_start, dtype=np.float64) if (max_dist_from_start is not None) else None
  if (max_d_arr is not None) and (max_d_arr.ndim == 0):
    max_d_arr = np.full(n, float(max_d_arr), dtype=np.float64)
  max_d2_arr = (max_d_arr * max_d_arr) if (max_d_arr is not None) else None

  box_r0 = box_spec['r0'] if (box_spec is not None) else None
  box_J = box_spec['J'] if (box_spec is not None) else None
  box_ngrid = box_spec['ngrid'] if (box_spec is not None) else None
  any_pbc, pbc_ray, _, _, _, _, L_ray = _field_pbc_info(field, box_spec=box_spec)
  if any_pbc and (max_dist_from_start is None) and (L_ray is not None):
    p_diag = float(np.sum([np.linalg.norm(L_ray[:, d]) for d in range(3) if pbc_ray[d]]))
    if (p_diag > 1.0e-6):
      max_d_arr = np.full(n, 1.75 * p_diag, dtype=np.float64)
      max_d2_arr = max_d_arr * max_d_arr
  use_box = (bound_mode == 'box') and (box_spec is not None)
  check_box = (box_spec is not None) and (not all(pbc_ray)) and (use_box or (not field.is_analytical))
  check_iso = (bound_mode == 'isosurface')
  has_targets = (stop_targets is not None) and (stop_targets.shape[0] > 0)

  tgt_orig_idx = None
  stop_work = stop_targets
  if has_targets and (max_d_arr is not None) and (stop_targets.shape[0] > 16):
    pad_t = max(0.75, float(ds_base) / 0.30 + float(ds_base) + 0.25)
    bmin_t = np.min(starts - max_d_arr[:, None], axis=0) - pad_t
    bmax_t = np.max(starts + max_d_arr[:, None], axis=0) + pad_t
    in_t = np.all((stop_targets >= bmin_t[None, :]) & (stop_targets <= bmax_t[None, :]), axis=1)
    if np.any(in_t):
      if (not np.all(in_t)):
        tgt_orig_idx = np.flatnonzero(in_t).astype(np.int32)
        stop_work = np.ascontiguousarray(stop_targets[tgt_orig_idx], dtype=np.float64)
    else:
      has_targets = False

  hot_fns = _get_qtaim_hot_numba_fns() if isinstance(field, SplineGridDensityField) else None
  if (hot_fns is not None):
    nb_ray_fn = hot_fns['trace_spline_downhill']
    starts_c = np.ascontiguousarray(starts, dtype=np.float64)
    dirs_c = np.ascontiguousarray(dirs_init, dtype=np.float64)
    r0_c = np.ascontiguousarray(field.r0, dtype=np.float64)
    J_c = np.ascontiguousarray(field.J, dtype=np.float64)
    fnx, fny, fnz = int(field.ngrid[0]), int(field.ngrid[1]), int(field.ngrid[2])
    fpx, fpy, fpz = bool(field.pbc[0]), bool(field.pbc[1]), bool(field.pbc[2])
    box_r0_c = np.ascontiguousarray(box_r0, dtype=np.float64) if check_box else np.zeros(3, dtype=np.float64)
    box_J_c = np.ascontiguousarray(box_J, dtype=np.float64) if check_box else np.eye(3, dtype=np.float64)
    bnx = int(box_ngrid[0]) if check_box else 2
    bny = int(box_ngrid[1]) if check_box else 2
    bnz = int(box_ngrid[2]) if check_box else 2
    bpbc_x, bpbc_y, bpbc_z = bool(pbc_ray[0]), bool(pbc_ray[1]), bool(pbc_ray[2])
    stop_c = np.ascontiguousarray(stop_work, dtype=np.float64) if has_targets else np.empty((0, 3), dtype=np.float64)
    has_md2 = (max_d2_arr is not None)
    md2_c = np.ascontiguousarray(max_d2_arr, dtype=np.float64) if has_md2 else np.empty(0, dtype=np.float64)
    msteps_i = int(max_steps)
    ds_f = float(ds_base)
    rb_f = float(rho_bound)

    out_paths = [starts_c[i:i + 1].copy() for i in range(n)]
    if (progress_fn is not None) and progress_label:
      tot_p = n_groups if ((group_arr is not None) and (n_groups > 0)) else n
      _emit_progress(progress_fn, '{0} 1/{1} ...'.format(progress_label, tot_p))

    def _run_ray_slice(s0, s1):
      if (interrupt_fn is not None) and interrupt_fn():
        return
      cnt_s = s1 - s0
      pts_buf = np.empty((cnt_s, msteps_i + 2, 3), dtype=np.float64)
      lens_loc = np.empty(cnt_s, dtype=np.int32)
      hits_loc = np.full(cnt_s, -1, dtype=np.int32)
      nb_ray_fn(
        starts_c, dirs_c, int(s0), int(s1),
        field.coeffs, r0_c, J_c, fnx, fny, fnz, fpx, fpy, fpz, bool(field._use_log), float(field._eps0),
        bool(check_box), box_r0_c, box_J_c, bnx, bny, bnz, bpbc_x, bpbc_y, bpbc_z,
        bool(check_iso), rb_f, bool(has_targets), stop_c,
        msteps_i, ds_f, bool(has_md2), md2_c,
        pts_buf, lens_loc, hits_loc
      )
      for loc in range(cnt_s):
        out_paths[s0 + loc] = pts_buf[loc, :int(lens_loc[loc])].copy()
      hit_target[s0:s1] = hits_loc

    threads = _config['threads']
    if (n <= 16) or (threads <= 1):
      _run_ray_slice(0, n)
    else:
      blk = max(16, min(96, (n + max(1, threads) - 1) // max(1, threads)))
      _run_numpy_slices(
        n, threads, _run_ray_slice,
        interrupt=(bool(interrupt_fn()) if (interrupt_fn is not None) else False),
        blk=blk, use_blas=False
      )
    if (tgt_orig_idx is not None):
      valid_h = (hit_target >= 0)
      if np.any(valid_h):
        hit_target[valid_h] = tgt_orig_idx[hit_target[valid_h]]
    if (progress_fn is not None) and progress_label and (not (interrupt_fn and interrupt_fn())):
      tot_p = n_groups if ((group_arr is not None) and (n_groups > 0)) else n
      _emit_progress(progress_fn, '{0} {1}/{1} ...'.format(progress_label, tot_p))
    return (out_paths, hit_target)

  tgt_norm2 = np.sum(stop_work * stop_work, axis=1)[None, :] if has_targets else None
  rho_cur, g_cur = field.evaluate(cur, need_hess=False)

  # Pre-check rays starting already outside boundary
  keep0 = np.ones(n, dtype=np.bool_)
  if check_iso:
    keep0 &= (rho_cur > rho_bound)
  if check_box:
    u0 = np.dot(cur - box_r0[None, :], box_J.T)
    in_b = np.ones(n, dtype=np.bool_)
    for d_ax in range(3):
      if (not pbc_ray[d_ax]):
        in_b &= (u0[:, d_ax] >= 0.0) & (u0[:, d_ax] <= box_ngrid[d_ax] - 1)
    keep0 &= in_b
  active = active[keep0]
  cur = cur[keep0]
  prev_dir = prev_dir[keep0]
  rho_cur = rho_cur[keep0]
  g_cur = g_cur[keep0]
  if has_targets and (cur.shape[0] > 0):
    d2_init = np.maximum(0.0, np.sum(cur * cur, axis=1, keepdims=True) + tgt_norm2 - 2.0 * np.dot(cur, stop_work.T))
    min_dst = np.sqrt(np.min(d2_init, axis=1))
  else:
    min_dst = None

  for step_i in range(max_steps):
    m_act = active.size
    if ((interrupt_fn is not None) and interrupt_fn()) or (m_act == 0):
      break
    if (progress_fn is not None) and progress_label:
      if (group_arr is not None) and (n_groups > 0):
        done_g = n_groups - int(np.unique(group_arr[active]).size)
        _emit_progress(progress_fn, '{0} {1}/{2} ...'.format(progress_label, min(done_g + 1, n_groups), n_groups))
      else:
        _emit_progress(progress_fn, '{0} {1}/{2} ...'.format(progress_label, min((n - m_act) + 1, n), n))

    if has_targets:
      ds = np.minimum(ds_base, np.maximum(0.005, 0.30 * min_dst))
    else:
      ds = np.full(m_act, ds_base, dtype=np.float64)

    nxt, k1, k4, _ = _rk4_unit_step(field, cur, -1.0, ds, g1=g_cur)
    rho_nxt, g_nxt = field.evaluate(nxt, need_hess=False)
    gn_nxt = np.sqrt(np.sum(g_nxt * g_nxt, axis=1))
    new_dir = -g_nxt / np.maximum(gn_nxt[:, None], 1e-30)

    still_going = np.ones(m_act, dtype=np.bool_)
    handled = np.zeros(m_act, dtype=np.bool_)
    pending_iso_box = []
    pending_iso_sec = []
    iso_eval_pts = []

    # 1. Vectorized box clipping check (only along non-periodic axes)
    if check_box:
      u1 = np.dot(nxt - box_r0[None, :], box_J.T)
      out_box = np.zeros(m_act, dtype=np.bool_)
      for d_ax in range(3):
        if (not pbc_ray[d_ax]):
          out_box |= (u1[:, d_ax] < 0.0) | (u1[:, d_ax] > box_ngrid[d_ax] - 1)
      if np.any(out_box):
        for loc_i in np.flatnonzero(out_box):
          gi = int(active[loc_i])
          p_prev = cur[loc_i]
          p_clip = _clip_segment_to_box(p_prev, nxt[loc_i], box_r0, box_J, box_ngrid, pbc=pbc_ray)
          if check_iso:
            pending_iso_box.append((gi, p_prev, p_clip, float(rho_cur[loc_i]), len(iso_eval_pts)))
            iso_eval_pts.append(p_clip)
          else:
            paths[gi].append(p_clip)
        still_going[out_box] = False
        handled |= out_box

    # 2. Vectorized outer density isosurface clipping check
    if check_iso:
      iso_hit = (~handled) & (rho_nxt <= rho_bound)
      if np.any(iso_hit):
        for loc_i in np.flatnonzero(iso_hit):
          gi = int(active[loc_i])
          p_prev = cur[loc_i]
          p_next = nxt[loc_i]
          r_prev = float(rho_cur[loc_i])
          r_next = float(rho_nxt[loc_i])
          t_iso = min(1.0, max(0.0, (r_prev - rho_bound) / max(1e-30, r_prev - r_next)))
          p_mid = p_prev + t_iso * (p_next - p_prev)
          pending_iso_sec.append((gi, p_prev, p_mid, p_next, r_prev, r_next, len(iso_eval_pts)))
          iso_eval_pts.append(p_mid)
        still_going[iso_hit] = False
        handled |= iso_hit

    # 3. Vectorized interior CCP stagnation check
    if has_targets:
      d2_tn = np.maximum(0.0, np.sum(nxt * nxt, axis=1, keepdims=True) + tgt_norm2 - 2.0 * np.dot(nxt, stop_work.T))
      best_t_arr = np.argmin(d2_tn, axis=1)
      best_d2_arr = d2_tn[np.arange(m_act), best_t_arr]
      hit_close = (~handled) & (best_d2_arr < (0.018 * 0.018))
      if np.any(hit_close):
        for loc_i in np.flatnonzero(hit_close):
          gi = int(active[loc_i])
          bt = int(best_t_arr[loc_i])
          if (best_d2_arr[loc_i] > 1e-8):
            paths[gi].append(nxt[loc_i])
          paths[gi].append(stop_work[bt].copy())
          hit_target[gi] = int(tgt_orig_idx[bt]) if (tgt_orig_idx is not None) else bt
        still_going[hit_close] = False
        handled |= hit_close

      rem_cand = (~handled) & (best_d2_arr < (0.065 * 0.065))
      if np.any(rem_cand):
        dots = np.sum(prev_dir * new_dir, axis=1)
        hit_turn = rem_cand & (dots < 0.0)
        if np.any(hit_turn):
          for loc_i in np.flatnonzero(hit_turn):
            gi = int(active[loc_i])
            bt = int(best_t_arr[loc_i])
            paths[gi].append(stop_work[bt].copy())
            hit_target[gi] = int(tgt_orig_idx[bt]) if (tgt_orig_idx is not None) else bt
          still_going[hit_turn] = False
          handled |= hit_turn

    # 4. Vectorized vacuum stagnation & optional per-ray distance cap
    stag = (~handled) & ((gn_nxt < 1e-11) | (rho_nxt < 1e-9))
    if (max_d2_arr is not None):
      ds_vec = nxt - starts[active]
      stag |= (~handled) & (np.sum(ds_vec * ds_vec, axis=1) >= max_d2_arr[active])
    still_going[stag] = False

    # Append nxt[loc_i] for all non-handled rays (both continuing and stagnated/capped)
    active_list = active.tolist()
    if np.any(handled):
      for loc_i in np.flatnonzero(~handled):
        paths[active_list[loc_i]].append(nxt[loc_i])
    else:
      for loc_i, gi in enumerate(active_list):
        paths[gi].append(nxt[loc_i])

    if iso_eval_pts:
      iso_rhos = field.evaluate_rho_only(np.array(iso_eval_pts, dtype=np.float64))
      for gi, p_prev, p_clip, r_prev, idx_e in pending_iso_box:
        r_clip = float(iso_rhos[idx_e])
        if (r_clip <= rho_bound) and (r_prev > r_clip):
          t_iso = min(1.0, max(0.0, (r_prev - rho_bound) / max(1e-30, r_prev - r_clip)))
          p_clip = p_prev + t_iso * (p_clip - p_prev)
        paths[gi].append(p_clip)
      for gi, p_prev, p_mid, p_next, r_prev, r_next, idx_e in pending_iso_sec:
        r_mid = float(iso_rhos[idx_e])
        if (r_mid > rho_bound) and (r_mid > r_next):
          t2 = min(1.0, max(0.0, (r_mid - rho_bound) / max(1e-30, r_mid - r_next)))
          p_end = p_mid + t2 * (p_next - p_mid)
        elif (r_mid < rho_bound) and (r_prev > r_mid):
          t2 = min(1.0, max(0.0, (r_prev - rho_bound) / max(1e-30, r_prev - r_mid)))
          p_end = p_prev + t2 * (p_mid - p_prev)
        else:
          p_end = p_mid
        paths[gi].append(p_end)

    active = active[still_going]
    cur = nxt[still_going]
    prev_dir = new_dir[still_going]
    rho_cur = rho_nxt[still_going]
    g_cur = g_nxt[still_going]
    if has_targets:
      min_dst = np.sqrt(best_d2_arr[still_going])

  return ([np.array(p, dtype=np.float64) for p in paths], hit_target)


def _fallback_box_spec(field):
  if isinstance(field, SplineGridDensityField):
    closed_ng = tuple((field.ngrid[d] + 1) if field.pbc[d] else field.ngrid[d] for d in range(3))
    return {
      'r0': field.r0, 'A': field.A, 'J': field.J,
      'ngrid': closed_ng, 'unique_shape': field.ngrid,
      'pbc': field.pbc, 'lattice': field.lattice,
    }
  if field.centers:
    coords = np.array([c['xyz'] for c in field.centers], dtype=np.float64)
    bmin = np.min(coords, axis=0) - 6.0
    bmax = np.max(coords, axis=0) + 6.0
  else:
    bmin = np.array([-8.0, -8.0, -8.0], dtype=np.float64)
    bmax = np.array([8.0, 8.0, 8.0], dtype=np.float64)
  span = np.maximum(bmax - bmin, 1.0)
  ngrid = (2, 2, 2)
  A = np.diag(span)
  J = np.diag(1.0 / span)
  return {'r0': bmin, 'A': A, 'J': J, 'ngrid': ngrid}


def _refresh_rcp_connectivity(cps):
  for cp in cps:
    if (cp['type'] == 'RCP') and cp['connected_cps']:
      ring_atoms = []
      for b_idx in cp['connected_cps']:
        for a_idx in cps[b_idx]['connected_cps']:
          lbl = cps[a_idx]['label']
          if (lbl not in ring_atoms):
            ring_atoms.append(lbl)
      if ring_atoms:
        cp['connectivity'] = 'Ring ({0})'.format('-'.join(ring_atoms[:8]))
      else:
        cp['connectivity'] = '{0} BCPs'.format(len(cp['connected_cps']))


def trace_bond_paths(field, cps, accuracy='Medium', progress_fn=None, interrupt_fn=None):
  acc = get_accuracy_params(accuracy)
  attractors = [(i, cp) for i, cp in enumerate(cps) if cp['type'] in ('NCP', 'NNA')]
  bcps = [(i, cp) for i, cp in enumerate(cps) if (cp['type'] == 'BCP')]
  bond_paths = []
  if (not bcps) or (not attractors):
    return bond_paths

  n_bcps = len(bcps)
  _emit_progress(progress_fn, 'Tracing bond path 1/{0} ...'.format(n_bcps), 45)
  att_xyz_base = np.array([cp['xyz'] for _, cp in attractors], dtype=np.float64)
  att_global_base = np.array([i for i, _ in attractors], dtype=np.int32)
  att_xyz, att_global_idx = _expand_periodic_targets(att_xyz_base, att_global_base, field=field, max_shell=1)
  att_global_idx = att_global_idx.tolist()
  delta0 = 0.015

  starts = []
  dirs = []
  branch_meta = []
  branch_b_loc = []
  for b_loc, (b_idx, bcp) in enumerate(bcps):
    v3 = bcp['evecs'][:, 2]
    for sgn in (1.0, -1.0):
      starts.append(bcp['xyz'] + (sgn * delta0) * v3)
      dirs.append(sgn * v3)
      branch_meta.append(b_idx)
      branch_b_loc.append(b_loc)

  starts = np.array(starts, dtype=np.float64)
  prev_dir = np.array(dirs, dtype=np.float64)
  b_loc_arr = np.array(branch_b_loc, dtype=np.int32)
  nb = starts.shape[0]
  b_polys = [[cps[branch_meta[k]]['xyz'].copy(), starts[k].copy()] for k in range(nb)]
  b_hit = np.full(nb, -1, dtype=np.int32)
  cur = starts.copy()
  active = np.arange(nb, dtype=np.int32)
  ds_cap = float(acc['path_ds'])
  max_st = int(acc['path_max_steps'])
  _, g_cur = field.evaluate(cur, need_hess=False) if (cur.shape[0] > 0) else (None, np.zeros((0, 3), dtype=np.float64))

  for _ in range(max_st):
    if ((interrupt_fn is not None) and interrupt_fn()) or (active.size == 0):
      break
    if (progress_fn is not None):
      done_b = n_bcps - int(np.unique(b_loc_arr[active]).size)
      _emit_progress(progress_fn, 'Tracing bond path {0}/{1} ...'.format(min(done_b + 1, n_bcps), n_bcps))
    diff_att = cur[:, None, :] - att_xyz[None, :, :]
    min_d = np.sqrt(np.min(np.sum(diff_att * diff_att, axis=2), axis=1))
    ds = np.minimum(ds_cap, np.maximum(0.006, 0.35 * min_d))
    nxt, _, _, _ = _rk4_unit_step(field, cur, +1.0, ds, g1=g_cur)
    _, g_nxt = field.evaluate(nxt, need_hess=False)
    gn = np.sqrt(np.sum(g_nxt * g_nxt, axis=1))
    ndir = g_nxt / np.maximum(gn[:, None], 1e-30)

    diff_na = nxt[:, None, :] - att_xyz[None, :, :]
    d2_na = np.sum(diff_na * diff_na, axis=2)
    best_a_arr = np.argmin(d2_na, axis=1)
    best_d2_na = d2_na[np.arange(active.size), best_a_arr]

    keep = np.ones(active.size, dtype=np.bool_)
    for loc_i in range(active.size):
      gi = int(active[loc_i])
      p_next = nxt[loc_i]
      best_a = int(best_a_arr[loc_i])
      d2_b = float(best_d2_na[loc_i])
      if (d2_b < (0.03 * 0.03)) or (
        (d2_b < (0.12 * 0.12)) and (float(np.dot(prev_dir[loc_i], ndir[loc_i])) < 0.0)
      ) or ((not field.is_analytical) and (d2_b < (0.18 * 0.18)) and (gn[loc_i] < 1e-3)):
        b_polys[gi].append(att_xyz[best_a].copy())
        b_hit[gi] = att_global_idx[best_a]
        keep[loc_i] = False
        continue
      if (not field.is_analytical) and (not field.in_bounds_mask(p_next[None, :], tol=-1e-3)[0]):
        b_polys[gi].append(p_next)
        keep[loc_i] = False
        continue
      b_polys[gi].append(p_next)
    active = active[keep]
    cur = nxt[keep]
    prev_dir = ndir[keep]
    g_cur = g_nxt[keep]

  for k_b, (b_idx, bcp) in enumerate(bcps):
    p_plus = np.array(b_polys[2 * k_b], dtype=np.float64)
    p_minus = np.array(b_polys[2 * k_b + 1], dtype=np.float64)
    a1 = int(b_hit[2 * k_b])
    a2 = int(b_hit[2 * k_b + 1])
    full_poly = np.vstack([p_plus[::-1], p_minus[1:]])
    plen = _polyline_length(full_poly)
    bcp['path_length'] = plen
    conns = []
    if (a1 >= 0):
      conns.append(a1)
    if (a2 >= 0) and (a2 != a1):
      conns.append(a2)
    bcp['connected_cps'] = conns
    if (a1 >= 0) and (a2 >= 0):
      bcp['connectivity'] = u'{0}–{1}'.format(cps[a1]['label'], cps[a2]['label'])
      bcp['geom_length'] = float(np.linalg.norm(p_plus[-1] - p_minus[-1]))
    elif (a1 >= 0):
      bcp['connectivity'] = u'{0}–?'.format(cps[a1]['label'])
    elif (a2 >= 0):
      bcp['connectivity'] = u'?–{0}'.format(cps[a2]['label'])
    else:
      bcp['connectivity'] = 'Unconnected'
    bond_paths.append({
      'bcp_idx': b_idx,
      'att_indices': (a1, a2),
      'points': full_poly,
      'segments': _fold_polyline_pbc(full_poly, field),
      'length': plen,
    })

  _refresh_rcp_connectivity(cps)
  return bond_paths


def trace_cage_paths(field, cps, box_spec=None, accuracy='Medium', progress_fn=None, interrupt_fn=None):
  acc = get_accuracy_params(accuracy)
  rcps = [(i, cp) for i, cp in enumerate(cps) if (cp['type'] == 'RCP')]
  ccps = [(i, cp) for i, cp in enumerate(cps) if (cp['type'] == 'CCP')]
  cage_paths = []
  if (not rcps) or (not ccps) or (interrupt_fn and interrupt_fn()):
    return cage_paths

  if (box_spec is None):
    box_spec = _fallback_box_spec(field)

  ccp_xyz_base = np.array([cp['xyz'] for _, cp in ccps], dtype=np.float64)
  ccp_global_base = np.array([i for i, _ in ccps], dtype=np.int32)
  ccp_xyz, ccp_global_arr = _expand_periodic_targets(ccp_xyz_base, ccp_global_base, field=field, max_shell=1, box_spec=box_spec)
  ccp_global_idx = ccp_global_arr.tolist()
  delta0 = 0.015
  c_starts = []
  c_dirs = []
  c_meta = []
  c_rloc = []
  for r_loc, (r_idx, rcp) in enumerate(rcps):
    v1 = rcp['evecs'][:, 0]
    for sgn in (1.0, -1.0):
      c_starts.append(rcp['xyz'] + (sgn * delta0) * v1)
      c_dirs.append(sgn * v1)
      c_meta.append(r_idx)
      c_rloc.append(r_loc)
  c_polys, c_hits = _trace_downhill_rays(
    field, np.array(c_starts, dtype=np.float64), np.array(c_dirs, dtype=np.float64),
    bound_mode='box', rho_bound=1e-8, box_spec=box_spec,
    stop_targets=ccp_xyz, max_steps=int(acc['path_max_steps']), ds_base=float(acc['path_ds']),
    progress_fn=progress_fn, progress_label='Tracing cage path', group_ids=c_rloc, n_groups=len(rcps),
    interrupt_fn=interrupt_fn
  )
  for k_c, hit_local in enumerate(c_hits):
    if (hit_local >= 0):
      r_idx = c_meta[k_c]
      c_idx = ccp_global_idx[int(hit_local)]
      poly = np.vstack([cps[r_idx]['xyz'][None, :], c_polys[k_c]])
      cage_paths.append({
        'rcp_idx': r_idx,
        'ccp_idx': c_idx,
        'points': poly,
        'segments': _fold_polyline_pbc(poly, field, box_spec=box_spec),
      })
      if (r_idx not in cps[c_idx]['connected_cps']):
        cps[c_idx]['connected_cps'].append(r_idx)

  for _, ccp in ccps:
    if ccp['connected_cps']:
      ccp['connectivity'] = 'Cage ({0})'.format(', '.join(cps[r]['label'] for r in ccp['connected_cps'][:6]))
    else:
      ccp['connectivity'] = 'Cage'
  return cage_paths


def trace_ring_paths(field, cps, box_spec=None, accuracy='Medium', progress_fn=None, interrupt_fn=None):
  acc = get_accuracy_params(accuracy)
  bcps = [(i, cp) for i, cp in enumerate(cps) if (cp['type'] == 'BCP')]
  rcps = [(i, cp) for i, cp in enumerate(cps) if (cp['type'] == 'RCP')]
  ccps = [(i, cp) for i, cp in enumerate(cps) if (cp['type'] == 'CCP')]
  ring_paths = []
  bcp_seam_info = {b_idx: [] for b_idx, _ in bcps}
  if (not bcps) or (not rcps) or (interrupt_fn and interrupt_fn()):
    return (ring_paths, bcp_seam_info)

  if (box_spec is None):
    box_spec = _fallback_box_spec(field)

  rcp_xyz_base = np.array([cp['xyz'] for _, cp in rcps], dtype=np.float64)
  rcp_v1_base = np.array([cp['evecs'][:, 0] for _, cp in rcps], dtype=np.float64)
  rcp_global_base = np.array([i for i, _ in rcps], dtype=np.int32)
  rcp_rhos_base = np.array([cp['rho'] for _, cp in rcps], dtype=np.float64)
  rcp_xyz, rcp_global_arr, rcp_v1 = _expand_periodic_targets(
    rcp_xyz_base, rcp_global_base, extras=rcp_v1_base, field=field, max_shell=1, box_spec=box_spec
  )
  _, _, rcp_rhos = _expand_periodic_targets(
    rcp_xyz_base, rcp_global_base, extras=rcp_rhos_base, field=field, max_shell=1, box_spec=box_spec
  )
  rcp_global_idx = rcp_global_arr.tolist()
  if ccps:
    ccp_xyz_base = np.array([cp['xyz'] for _, cp in ccps], dtype=np.float64)
    ccp_xyz, _ = _expand_periodic_targets(ccp_xyz_base, field=field, max_shell=1, box_spec=box_spec)
  else:
    ccp_xyz = None

  # Candidate BCPs within 5.5 bohr of at least one RCP with rho(BCP) >= rho(RCP) - 1e-3
  cand_bcps = []
  for b_idx, bcp in bcps:
    d_r = np.linalg.norm(rcp_xyz - bcp['xyz'][None, :], axis=1)
    near_r = np.flatnonzero((d_r < 5.5) & (bcp['rho'] >= rcp_rhos - 1e-3))
    if (near_r.size > 0):
      cand_bcps.append((b_idx, bcp, near_r, float(np.max(d_r[near_r]))))

  if cand_bcps:
    n_scan_base = int(acc['ring_scan'])
    ds_rp = min(0.030, float(acc['path_ds']))
    delta0 = 0.008 if field.is_analytical else 0.020
    two_pi = 2.0 * math.pi
    max_d_all = max(c[3] for c in cand_bcps)
    max_rp = max(80, min(int(acc['path_max_steps']), int(math.ceil(1.6 * max_d_all / ds_rp)) + 20))

    u_scan = np.linspace(0.0, two_pi, n_scan_base, endpoint=False)
    fine_offs = np.radians(np.array([-5.0, -3.0, -1.6, -0.8, -0.35, -0.12, 0.0, 0.12, 0.35, 0.8, 1.6, 3.0, 5.0]))

    s_pts = []
    s_dirs = []
    s_maxd = []
    s_groups = []
    b_thetas = []
    b_slices = []
    offset_cur = 0

    for cb_i, (b_idx, bcp, near_r, max_db) in enumerate(cand_bcps):
      v1 = bcp['evecs'][:, 0]
      v2 = bcp['evecs'][:, 1]
      ev = bcp['evals']
      ratio = max(0.15, min(1.0, abs(ev[1]) / max(1e-12, abs(ev[0]))))
      th_base = np.mod(np.arctan2(np.sin(u_scan) / ratio, np.cos(u_scan)), two_pi)
      extra = []
      if (bcp.get('ellipticity') or 0.0) > 0.35:
        extra.extend([0.5 * math.pi + fine_offs, 1.5 * math.pi + fine_offs])
      for r_loc in near_r:
        dv = rcp_xyz[r_loc] - bcp['xyz']
        if (float(np.linalg.norm(dv)) < 3.2):
          th_g = math.atan2(float(np.dot(dv, v2)), float(np.dot(dv, v1))) % two_pi
          extra.append(th_g + fine_offs)
      all_th = np.mod(np.concatenate([th_base] + extra) if extra else th_base, two_pi)
      all_th.sort()
      keep_th = [float(all_th[0])]
      for t in all_th[1:]:
        if ((t - keep_th[-1]) >= 5e-4) and ((two_pi - (t - keep_th[0])) >= 5e-4):
          keep_th.append(float(t))
      th_b = np.array(keep_th, dtype=np.float64)
      b_thetas.append(th_b)
      dirs_b = np.cos(th_b)[:, None] * v1[None, :] + np.sin(th_b)[:, None] * v2[None, :]
      s_dirs.append(dirs_b)
      s_pts.append(bcp['xyz'][None, :] + delta0 * dirs_b)
      s_maxd.extend([max(1.2, 1.32 * max_db)] * th_b.size)
      s_groups.extend([cb_i] * th_b.size)
      b_slices.append((offset_cur, offset_cur + th_b.size))
      offset_cur += th_b.size

    scan_polys, _ = _trace_downhill_rays(
      field, np.vstack(s_pts), np.vstack(s_dirs),
      bound_mode='isosurface', rho_bound=1e-4, box_spec=box_spec,
      stop_targets=ccp_xyz, max_steps=max_rp, ds_base=ds_rp, max_dist_from_start=s_maxd,
      progress_fn=progress_fn, progress_label='Scanning ring paths: BCP', group_ids=s_groups, n_groups=len(cand_bcps),
      interrupt_fn=interrupt_fn
    )

    def _closest_away_from_bcp(poly, bcp_pt, target, min_leave, max_reach):
      if (poly.shape[0] > 3):
        d_bcp = np.linalg.norm(poly - bcp_pt[None, :], axis=1)
        idx_m = np.flatnonzero((d_bcp >= min_leave) & (d_bcp <= max_reach))
        if (idx_m.size >= 2):
          i_s, i_e = int(idx_m[0]), int(idx_m[-1]) + 1
          dk, pk, ci = _closest_approach_to_point(poly[i_s:i_e], target)
          return (dk, pk, i_s + ci)
      return _closest_approach_to_point(poly, target)

    # Bracket sign changes of (p_closest - r_RCP) . v1_RCP across adjacent angles
    hot_rp_fns = _get_qtaim_hot_numba_fns()
    nb_scan_br = hot_rp_fns['scan_ring_brackets'] if (hot_rp_fns is not None) else None
    nb_bis_ca = hot_rp_fns['bisect_closest_away'] if (hot_rp_fns is not None) else None

    brackets = []
    for cb_i, (b_idx, bcp, near_r, _) in enumerate(cand_bcps):
      i0, i1 = b_slices[cb_i]
      polys_b = scan_polys[i0:i1]
      th_b = b_thetas[cb_i]
      n_th = th_b.size
      near_r_arr = np.asarray(near_r, dtype=np.int32)
      if (near_r_arr.size == 0) or (n_th == 0):
        continue
      rcp_t_sub = np.ascontiguousarray(rcp_xyz[near_r_arr], dtype=np.float64)
      rcp_n_sub = np.ascontiguousarray(rcp_v1[near_r_arr], dtype=np.float64)
      d_br_arr = np.linalg.norm(rcp_t_sub - bcp['xyz'][None, :], axis=1)
      ml_arr = np.minimum(0.25, 0.30 * d_br_arr)
      mr_arr = np.maximum(1.4, 1.38 * d_br_arr)
      if (nb_scan_br is not None):
        p_lens = np.array([p.shape[0] for p in polys_b], dtype=np.int32)
        p_offs = np.empty(n_th + 1, dtype=np.int32)
        p_offs[0] = 0
        np.cumsum(p_lens, out=p_offs[1:])
        flat_b = np.ascontiguousarray(np.vstack(polys_b), dtype=np.float64)
        dists_mat, sigs_mat = nb_scan_br(
          flat_b, p_offs, np.ascontiguousarray(bcp['xyz'], dtype=np.float64),
          rcp_t_sub, rcp_n_sub, ml_arr, mr_arr
        )
      else:
        dists_mat = None
        sigs_mat = None

      for r_ii, r_loc in enumerate(near_r):
        d_br = float(d_br_arr[r_ii])
        if (dists_mat is not None):
          dists = dists_mat[r_ii]
          sigs = sigs_mat[r_ii]
        else:
          target = rcp_xyz[r_loc]
          min_leave = float(ml_arr[r_ii])
          max_reach = float(mr_arr[r_ii])
          n_vec = rcp_v1[r_loc]
          dists = np.empty(n_th, dtype=np.float64)
          sigs = np.empty(n_th, dtype=np.float64)
          for k in range(n_th):
            dk, pk, _ = _closest_away_from_bcp(polys_b[k], bcp['xyz'], target, min_leave, max_reach)
            dists[k] = dk
            sigs[k] = float(np.dot(pk - target, n_vec))
        used_k = set()
        max_br_d = min(0.85, 0.85 * d_br)
        for k in range(n_th):
          kn = (k + 1) % n_th
          d_ang = (th_b[kn] - th_b[k]) % two_pi
          if (d_ang < 0.38) and (min(dists[k], dists[kn]) < max_br_d) and (max(dists[k], dists[kn]) < 3.5) and (sigs[k] * sigs[kn] <= 0.0):
            th_a = float(th_b[k])
            th_hi = float(th_b[kn]) if (kn > k) else float(th_b[kn] + two_pi)
            brackets.append([b_idx, bcp, int(r_loc), th_a, th_hi, float(sigs[k]), d_br, float(sigs[k])])
            used_k.add(k)
            used_k.add(kn)
        best_k = int(np.argmin(dists))
        if (best_k not in used_k) and (dists[best_k] < 0.10):
          km = (best_k - 1) % n_th
          kp = (best_k + 1) % n_th
          th_a = float(th_b[km])
          th_hi = float(th_b[kp])
          if (th_hi <= th_a):
            th_hi += two_pi
          brackets.append([b_idx, bcp, int(r_loc), th_a, th_hi, float(sigs[km]), d_br, float(sigs[km])])

    if brackets:
      n_bis = max(26, int(acc['ring_bisect'])) if field.is_analytical else max(16, int(acc['ring_bisect']))
      best_track = [(1e9, 0.0, None) for _ in brackets]
      active_br = list(range(len(brackets)))
      conv_tol = 0.006 if field.is_analytical else 0.025

      for bis_i in range(n_bis):
        if (not active_br) or ((interrupt_fn is not None) and interrupt_fn()):
          break
        _emit_progress(progress_fn, 'Refining ring paths: step {0}/{1} ...'.format(bis_i + 1, n_bis))
        max_d_act = max(brackets[bi][6] for bi in active_br)
        step_lim = max(40, min(max_rp, int(math.ceil(1.35 * max_d_act / ds_rp)) + 12))
        m_pts = []
        m_dirs = []
        m_maxd = []
        m_ths = []
        for bi in active_br:
          b_idx, bcp, r_loc, th_a, th_b, s_a, d_br, _ = brackets[bi]
          th_m = 0.5 * (th_a + th_b)
          m_ths.append(th_m)
          d_m = math.cos(th_m) * bcp['evecs'][:, 0] + math.sin(th_m) * bcp['evecs'][:, 1]
          m_dirs.append(d_m)
          m_pts.append(bcp['xyz'] + delta0 * d_m)
          m_maxd.append(max(1.0, 1.30 * d_br))
        m_polys, _ = _trace_downhill_rays(
          field, np.array(m_pts, dtype=np.float64), np.array(m_dirs, dtype=np.float64),
          bound_mode='isosurface', rho_bound=1e-4, box_spec=box_spec,
          stop_targets=ccp_xyz, max_steps=step_lim, ds_base=ds_rp, max_dist_from_start=m_maxd,
          interrupt_fn=interrupt_fn
        )
        if (nb_bis_ca is not None) and m_polys:
          m_cnt = len(active_br)
          m_lens = np.array([p.shape[0] for p in m_polys], dtype=np.int32)
          m_offs = np.empty(m_cnt + 1, dtype=np.int32)
          m_offs[0] = 0
          np.cumsum(m_lens, out=m_offs[1:])
          flat_m = np.ascontiguousarray(np.vstack(m_polys), dtype=np.float64)
          b_xyz_m = np.array([brackets[bi][1]['xyz'] for bi in active_br], dtype=np.float64)
          r_ids_m = np.array([brackets[bi][2] for bi in active_br], dtype=np.int32)
          d_br_m = np.array([brackets[bi][6] for bi in active_br], dtype=np.float64)
          dks_m, sigs_m, cis_m = nb_bis_ca(
            flat_m, m_offs, b_xyz_m,
            np.ascontiguousarray(rcp_xyz[r_ids_m], dtype=np.float64),
            np.ascontiguousarray(rcp_v1[r_ids_m], dtype=np.float64),
            np.minimum(0.25, 0.30 * d_br_m),
            np.maximum(1.4, 1.38 * d_br_m),
          )
        else:
          dks_m, sigs_m, cis_m = (None, None, None)

        next_active = []
        for loc_k, bi in enumerate(active_br):
          br = brackets[bi]
          b_idx, bcp, r_loc, th_a, th_b, s_a, d_br, _ = br
          th_m = m_ths[loc_k]
          if (dks_m is not None):
            dk_m = float(dks_m[loc_k])
            s_m = float(sigs_m[loc_k])
            ci_m = int(cis_m[loc_k])
          else:
            dk_m, pm, ci_m = _closest_away_from_bcp(
              m_polys[loc_k], bcp['xyz'], rcp_xyz[r_loc], min(0.25, 0.30 * d_br), max(1.4, 1.38 * d_br)
            )
            s_m = float(np.dot(pm - rcp_xyz[r_loc], rcp_v1[r_loc]))
          if (dk_m < best_track[bi][0]):
            best_track[bi] = (dk_m, th_m % two_pi, (m_polys[loc_k], ci_m))
          if (s_a * s_m <= 0.0):
            br[4] = th_m
          else:
            br[3] = th_m
            br[5] = s_m
            if (abs(s_m) > 1e-5):
              br[7] = float(s_m)
          best_d = best_track[bi][0]
          if (best_d <= conv_tol):
            continue
          if (bis_i >= 9) and (best_d > 0.38):
            continue
          if (bis_i >= 15) and (best_d > 0.14):
            continue
          next_active.append(bi)
        active_br = next_active

      seen_pairs = set()
      tol_accept = 0.09 if field.is_analytical else 0.22
      for bi, br in enumerate(brackets):
        b_idx, bcp, r_loc, _, _, _, _, lo_sig = br
        d_min, th_star, poly_ci = best_track[bi]
        if (poly_ci is None) or (d_min > tol_accept):
          continue
        r_idx = rcp_global_idx[r_loc]
        target = rcp_xyz[r_loc]
        dup = False
        for (sb, sr, sth) in seen_pairs:
          if (sb == b_idx) and (sr == r_idx):
            ang_diff = abs(((th_star - sth + math.pi) % two_pi) - math.pi)
            if (ang_diff < 0.08):
              dup = True
              break
        if dup:
          continue
        seen_pairs.add((b_idx, r_idx, th_star))
        raw_poly, cut_i = poly_ci
        poly_trunc = np.vstack([bcp['xyz'][None, :], raw_poly[:max(1, cut_i)], target[None, :]])
        ring_paths.append({
          'bcp_idx': b_idx,
          'rcp_idx': r_idx,
          'points': poly_trunc,
          'segments': _fold_polyline_pbc(poly_trunc, field, box_spec=box_spec),
          'theta': th_star,
        })
        side_lo = +1 if (lo_sig >= 0.0) else -1
        bcp_seam_info[b_idx].append((th_star, poly_trunc, r_idx, side_lo))
        if (b_idx not in cps[r_idx]['connected_cps']):
          cps[r_idx]['connected_cps'].append(b_idx)

  _refresh_rcp_connectivity(cps)
  return (ring_paths, bcp_seam_info)


def trace_critical_paths(field, cps, bound_mode='box', rho_bound=0.001, box_spec=None,
                         accuracy='Medium', progress_fn=None, interrupt_fn=None):
  bond_paths = trace_bond_paths(field, cps, accuracy=accuracy, progress_fn=progress_fn, interrupt_fn=interrupt_fn)
  cage_paths = trace_cage_paths(field, cps, box_spec=box_spec, accuracy=accuracy, progress_fn=progress_fn, interrupt_fn=interrupt_fn)
  ring_paths, bcp_seam_info = trace_ring_paths(field, cps, box_spec=box_spec, accuracy=accuracy, progress_fn=progress_fn, interrupt_fn=interrupt_fn)
  return (bond_paths, ring_paths, cage_paths, bcp_seam_info)


def _resample_polyline(poly, n_samples):
  if (poly.shape[0] == 1):
    return np.repeat(poly, n_samples, axis=0)
  diffs = np.diff(poly, axis=0)
  seg = np.linalg.norm(diffs, axis=1)
  cum = np.concatenate([[0.0], np.cumsum(seg)])
  total = cum[-1]
  if (total < 1e-12):
    return np.repeat(poly[0:1], n_samples, axis=0)
  targets = np.linspace(0.0, total, n_samples)
  out = np.empty((n_samples, 3), dtype=np.float64)
  for d in range(3):
    out[:, d] = np.interp(targets, cum, poly[:, d])
  return out


def _resample_seam_polyline(seam_poly, adj_len, n_samples):
  seam_len = _polyline_length(seam_poly)
  if (adj_len <= seam_len + 1e-9) or (seam_len < 1e-12):
    return _resample_polyline(seam_poly, n_samples)
  frac = max(0.15, min(1.0, seam_len / adj_len))
  n_active = max(2, int(round(frac * (n_samples - 1))) + 1)
  head = _resample_polyline(seam_poly, n_active)
  if (n_active >= n_samples):
    return head[:n_samples]
  tail = np.repeat(seam_poly[-1:], n_samples - n_active, axis=0)
  return np.vstack([head, tail])


def trace_basin_surfaces(field, cps, bcp_seam_info=None, bound_mode='box', rho_bound=0.001,
                         box_spec=None, grid_info=None, n_base_rays=None, n_rad_samples=None, accuracy='Medium',
                         merge_ias=True, progress_fn=None, interrupt_fn=None):
  acc = get_accuracy_params(accuracy)
  if (n_base_rays is None):
    n_base_rays = int(acc['ias_base_rays'])
  if (n_rad_samples is None):
    n_rad_samples = int(acc['ias_rad_samples'])
  ias_ds = float(acc['ias_ds'])
  ias_max_steps = int(acc['ias_max_steps'])
  bcps = [(i, cp) for i, cp in enumerate(cps) if (cp['type'] == 'BCP')]
  rcps = [(i, cp) for i, cp in enumerate(cps) if (cp['type'] == 'RCP')]
  if (not bcps):
    return []

  if (box_spec is None):
    box_spec = _fallback_box_spec(field)

  any_pbc_ias, _, _, _, _, _, _ = _field_pbc_info(field, box_spec=box_spec)
  ccps = [(i, cp) for i, cp in enumerate(cps) if (cp['type'] == 'CCP')]
  if ccps:
    ccp_xyz_base = np.array([cp['xyz'] for _, cp in ccps], dtype=np.float64)
    ccp_xyz, _ = _expand_periodic_targets(ccp_xyz_base, field=field, max_shell=(2 if any_pbc_ias else 1), box_spec=box_spec)
  else:
    ccp_xyz = None
  delta0 = 0.008 if field.is_analytical else 0.020
  two_pi = 2.0 * math.pi

  def _resolve_ccp_img_idx(pt_xyz):
    if (ccp_xyz is None) or (ccp_xyz.shape[0] == 0):
      return -1
    d2_c = np.sum((ccp_xyz - pt_xyz[None, :]) ** 2, axis=1)
    bi_c = int(np.argmin(d2_c))
    return bi_c if (float(d2_c[bi_c]) <= (0.08 * 0.08)) else -1

  # Pre-trace the 2 downhill unstable branches (+v1 and -v1) from every RCP up to CCP or box boundary
  rcp_branches = {}
  if rcps and (not (interrupt_fn and interrupt_fn())):
    r_starts = []
    r_dirs = []
    r_meta = []
    for r_idx, rcp in rcps:
      v1_r = rcp['evecs'][:, 0]
      for sgn in (+1, -1):
        r_starts.append(rcp['xyz'] + (sgn * 0.012) * v1_r)
        r_dirs.append(sgn * v1_r)
        r_meta.append((r_idx, sgn))
    r_ds = min(0.028, ias_ds)
    r_max_steps = max(int(math.ceil(ias_max_steps * (ias_ds / max(r_ds, 1e-4)))), 480)
    r_traced, r_hits = _trace_downhill_rays(
      field, np.array(r_starts, dtype=np.float64), np.array(r_dirs, dtype=np.float64),
      bound_mode=bound_mode, rho_bound=rho_bound, box_spec=box_spec,
      stop_targets=ccp_xyz, max_steps=r_max_steps, ds_base=r_ds,
      interrupt_fn=interrupt_fn
    )
    for k, (r_idx, sgn) in enumerate(r_meta):
      rcp_branches.setdefault(r_idx, {})[sgn] = (
        np.vstack([cps[r_idx]['xyz'][None, :], r_traced[k]]),
        int(r_hits[k]),
      )

  # Build per-BCP initial angle lists: curvature-weighted base angles + lambda-lemma RCP Y-split seams
  bcp_rays = []
  batch_req = []

  for b_loc, (b_idx, bcp) in enumerate(bcps):
    ev = bcp['evals']
    ratio = max(0.18, min(1.0, abs(ev[1]) / max(1e-12, abs(ev[0]))))
    u_ang = np.linspace(0.0, two_pi, n_base_rays, endpoint=False)
    base_thetas = np.mod(np.arctan2(np.sin(u_ang) / ratio, np.cos(u_ang)), two_pi)

    raw_seams = (bcp_seam_info or {}).get(b_idx, [])
    seams = []
    for item in raw_seams:
      if (len(item) >= 4):
        seams.append(item)
      else:
        seams.append((item[0], item[1], None, +1))

    keep_entries = []
    for th in base_thetas:
      if not any(abs(((th - s[0] + math.pi) % two_pi) - math.pi) < 0.045 for s in seams):
        keep_entries.append({'theta': float(th), 'poly': None, 'is_seam': False, 'slit_after': False, 'hit_ccp': -1})

    for seam_id, (sth, spoly, r_idx, side_lo) in enumerate(seams):
      for sgn_o in (-1.0, +1.0):
        th_o = (sth + sgn_o * 0.065) % two_pi
        if not any(abs(((th_o - s[0] + math.pi) % two_pi) - math.pi) < 0.040 for s in seams):
          keep_entries.append({'theta': float(th_o), 'poly': None, 'is_seam': False, 'slit_after': False, 'hit_ccp': -1})

      if (r_idx is not None) and (r_idx in rcp_branches):
        br_lo0, hit_lo0 = rcp_branches[r_idx][side_lo]
        br_hi0, hit_hi0 = rcp_branches[r_idx][-side_lo]
        if any_pbc_ias and (spoly is not None) and (spoly.shape[0] > 0):
          rcp_sh = spoly[-1] - cps[r_idx]['xyz']
          if (float(np.dot(rcp_sh, rcp_sh)) > 1.0e-8):
            br_lo = br_lo0 + rcp_sh[None, :]
            br_hi = br_hi0 + rcp_sh[None, :]
            hit_lo = _resolve_ccp_img_idx(br_lo[-1]) if (hit_lo0 >= 0) else -1
            hit_hi = _resolve_ccp_img_idx(br_hi[-1]) if (hit_hi0 >= 0) else -1
          else:
            br_lo, hit_lo = br_lo0, hit_lo0
            br_hi, hit_hi = br_hi0, hit_hi0
        else:
          br_lo, hit_lo = br_lo0, hit_lo0
          br_hi, hit_hi = br_hi0, hit_hi0
        full_lo = np.vstack([spoly, br_lo[1:]])
        full_hi = np.vstack([spoly, br_hi[1:]])
        th_lo_s = (sth - 5e-7) % two_pi
        th_hi_s = (sth + 5e-7) % two_pi
        if (th_lo_s > th_hi_s):
          th_lo_s = max(0.0, sth - 5e-7)
          th_hi_s = th_lo_s + 1e-6
        keep_entries.append({
          'theta': float(th_lo_s), 'poly': full_lo,
          'is_seam': True, 'slit_after': True,
          'seam_id': seam_id, 'rcp_idx': r_idx,
          'trunk_poly': spoly, 'br_poly': br_lo, 'hit_ccp': hit_lo,
        })
        keep_entries.append({
          'theta': float(th_hi_s), 'poly': full_hi,
          'is_seam': True, 'slit_after': False,
          'seam_id': seam_id, 'rcp_idx': r_idx,
          'trunk_poly': spoly, 'br_poly': br_hi, 'hit_ccp': hit_hi,
        })
      else:
        keep_entries.append({
          'theta': float(sth % two_pi), 'poly': spoly,
          'is_seam': True, 'slit_after': False,
          'seam_id': seam_id, 'rcp_idx': r_idx,
          'trunk_poly': spoly, 'br_poly': None, 'hit_ccp': -1,
        })

    keep_entries.sort(key=lambda e: e['theta'])
    bcp_rays.append(keep_entries)

    v1 = bcp['evecs'][:, 0]
    v2 = bcp['evecs'][:, 1]
    for r_i, entry in enumerate(keep_entries):
      if (entry['poly'] is None):
        th = entry['theta']
        d_vec = math.cos(th) * v1 + math.sin(th) * v2
        batch_req.append((b_loc, r_i, bcp['xyz'] + delta0 * d_vec, d_vec))

  if batch_req:
    starts = np.array([r[2] for r in batch_req], dtype=np.float64)
    dirs = np.array([r[3] for r in batch_req], dtype=np.float64)
    grp_ids = [r[0] for r in batch_req]
    traced, traced_hits = _trace_downhill_rays(
      field, starts, dirs, bound_mode=bound_mode, rho_bound=rho_bound, box_spec=box_spec,
      stop_targets=ccp_xyz, max_steps=ias_max_steps, ds_base=ias_ds,
      progress_fn=progress_fn, progress_label='Tracing basin boundary', group_ids=grp_ids, n_groups=len(bcps),
      interrupt_fn=interrupt_fn
    )
    for k, (b_loc, r_i, _, _) in enumerate(batch_req):
      _, bcp = bcps[b_loc]
      bcp_rays[b_loc][r_i]['poly'] = np.vstack([bcp['xyz'][None, :], traced[k]])
      bcp_rays[b_loc][r_i]['hit_ccp'] = int(traced_hits[k])

  # Orient each RCP Y-split seam pair (i_lo, i_hi) using well-separated interior sector rays
  for b_loc in range(len(bcps)):
    rays = bcp_rays[b_loc]
    nr = len(rays)
    if (nr < 4):
      continue
    for i_lo in range(nr):
      if (not rays[i_lo].get('slit_after')) or (rays[i_lo].get('br_poly') is None):
        continue
      i_hi = (i_lo + 1) % nr
      if (not rays[i_hi].get('is_seam')) or (rays[i_hi].get('br_poly') is None):
        continue
      # Walk ~2..3 rays into each flanking sector so saddle-adjacent jitter never misorients a seam
      i_prev = (i_lo - 1) % nr
      for step_back in (2, 3, 1):
        cand_p = (i_lo - step_back) % nr
        if (not rays[cand_p]['is_seam']):
          i_prev = cand_p
          if (step_back >= 2):
            break
      i_next = (i_hi + 1) % nr
      for step_fwd in (2, 3, 1):
        cand_n = (i_hi + step_fwd) % nr
        if (not rays[cand_n]['is_seam']):
          i_next = cand_n
          if (step_fwd >= 2):
            break
      p_prev = rays[i_prev]['poly'][-1]
      p_next = rays[i_next]['poly'][-1]
      p_lo = rays[i_lo]['poly'][-1]
      p_hi = rays[i_hi]['poly'][-1]
      cost_keep = float(np.linalg.norm(p_prev - p_lo) + np.linalg.norm(p_next - p_hi))
      cost_swap = float(np.linalg.norm(p_prev - p_hi) + np.linalg.norm(p_next - p_lo))
      if (cost_swap + 0.20 < cost_keep):
        for k_sw in ('poly', 'br_poly', 'hit_ccp'):
          rays[i_lo][k_sw], rays[i_hi][k_sw] = rays[i_hi][k_sw], rays[i_lo][k_sw]

  def _filter_sector_rays():
    for b_loc in range(len(bcps)):
      rays = bcp_rays[b_loc]
      slit_indices = [i for i, e in enumerate(rays) if e.get('slit_after')]
      if (not slit_indices):
        continue
      nr = len(rays)
      keep_mask = [True] * nr
      for si_k, s_end in enumerate(slit_indices):
        s_start = (slit_indices[si_k - 1] + 1) % nr
        end_a_ccp = int(rays[s_start].get('hit_ccp', -1))
        end_b_ccp = int(rays[s_end].get('hit_ccp', -1))
        p_a = rays[s_start]['poly'][-1]
        p_b = rays[s_end]['poly'][-1]
        p_opp_a = rays[(s_start - 1) % nr]['poly'][-1]
        p_opp_b = rays[(s_end + 1) % nr]['poly'][-1]
        sep_a = float(np.linalg.norm(p_a - p_opp_a))
        sep_b = float(np.linalg.norm(p_b - p_opp_b))
        idx_c = (s_start + 1) % nr
        while (idx_c != s_end):
          if (not rays[idx_c]['is_seam']):
            hc = int(rays[idx_c].get('hit_ccp', -1))
            if (end_a_ccp == end_b_ccp) and (hc != end_a_ccp):
              keep_mask[idx_c] = False
            elif (end_a_ccp == -1) and (end_b_ccp == -1):
              pc = rays[idx_c]['poly'][-1]
              dth_a = (rays[idx_c]['theta'] - rays[s_start]['theta']) % two_pi
              dth_b = (rays[s_end]['theta'] - rays[idx_c]['theta']) % two_pi
              if (dth_a < 0.09) and (sep_a > 1.5) and (np.linalg.norm(pc - p_opp_a) + 0.3 < np.linalg.norm(pc - p_a)):
                keep_mask[idx_c] = False
              elif (dth_b < 0.09) and (sep_b > 1.5) and (np.linalg.norm(pc - p_opp_b) + 0.3 < np.linalg.norm(pc - p_b)):
                keep_mask[idx_c] = False
          idx_c = (idx_c + 1) % nr
      bcp_rays[b_loc] = [r for k_r, r in enumerate(rays) if keep_mask[k_r]]

  # Ensure sector-endpoint consistency when finite RK4 step sizes shift a guide ray across a seam
  _filter_sector_rays()

  _ARC_CHK_FRACS = np.array([0.20, 0.40, 0.60, 0.80, 1.00], dtype=np.float64)

  def _get_arc5(entry):
    pts5 = entry.get('_arc5')
    if pts5 is not None:
      return pts5
    poly = entry['poly']
    if poly.shape[0] <= 1:
      pts5 = np.repeat(poly[0:1], 5, axis=0)
    else:
      seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
      cs = np.concatenate([[0.0], np.cumsum(seg)])
      st = float(cs[-1])
      if st <= 1e-12:
        pts5 = np.repeat(poly[0:1], 5, axis=0)
      else:
        tgt = _ARC_CHK_FRACS * st
        pts5 = np.column_stack([np.interp(tgt, cs, poly[:, d]) for d in range(3)])
    entry['_arc5'] = pts5
    return pts5

  # Adaptive angular subdivision within each continuous sector (arc-fraction aligned)
  max_gap = float(acc['ias_max_gap'])
  ccp_max_gap = max_gap if any_pbc_ias else min(max_gap, 0.14)
  large_gap_thr = max(1.50, 2.20 * max_gap)
  n_sub_passes = int(acc['ias_subdiv_passes'])
  n_tot_passes = (n_sub_passes + 1) if any_pbc_ias else (n_sub_passes + 2)
  for sub_i in range(n_tot_passes):
    if (interrupt_fn is not None) and interrupt_fn():
      break
    extra_pass = (sub_i >= n_sub_passes)
    do_ccp_extra = (not any_pbc_ias) and (sub_i == n_sub_passes) and (ccp_xyz is not None)
    insert_plans = []
    for b_loc, (b_idx, bcp) in enumerate(bcps):
      rays = bcp_rays[b_loc]
      nr = len(rays)
      v1 = bcp['evecs'][:, 0]
      v2 = bcp['evecs'][:, 1]
      for r_i in range(nr):
        if rays[r_i].get('slit_after'):
          continue
        r_j = (r_i + 1) % nr
        hc_a = int(rays[r_i].get('hit_ccp', -1))
        hc_b = int(rays[r_j].get('hit_ccp', -1))
        is_ccp_pair = (hc_a >= 0) and (hc_a == hc_b)
        is_seam_pair = bool(rays[r_i]['is_seam'] or rays[r_j]['is_seam'])
        th_a = rays[r_i]['theta']
        th_b = rays[r_j]['theta']
        dth = (th_b - th_a) % two_pi
        if extra_pass:
          if do_ccp_extra and is_ccp_pair:
            min_dth = 0.0015
            thr_gap = ccp_max_gap
          elif (not is_seam_pair) and (not is_ccp_pair):
            min_dth = 0.003
            thr_gap = large_gap_thr
          else:
            continue
        else:
          min_dth = 0.0015 if is_ccp_pair else (0.035 if is_seam_pair else 1e-5)
          thr_gap = ccp_max_gap if is_ccp_pair else max_gap
        if (dth < min_dth):
          continue
        gap_arc = float(np.max(np.linalg.norm(_get_arc5(rays[r_i]) - _get_arc5(rays[r_j]), axis=1)))
        if (gap_arc > thr_gap):
          th_m = (th_a + 0.5 * dth) % two_pi
          d_vec = math.cos(th_m) * v1 + math.sin(th_m) * v2
          insert_plans.append((b_loc, th_m, bcp['xyz'] + delta0 * d_vec, d_vec))
    if (not insert_plans):
      break
    starts = np.array([p[2] for p in insert_plans], dtype=np.float64)
    dirs = np.array([p[3] for p in insert_plans], dtype=np.float64)
    traced, sub_hits = _trace_downhill_rays(
      field, starts, dirs, bound_mode=bound_mode, rho_bound=rho_bound, box_spec=box_spec,
      stop_targets=ccp_xyz, max_steps=ias_max_steps, ds_base=ias_ds,
      progress_fn=progress_fn,
      progress_label='Refining basin boundaries ({0}/{1}): ray'.format(min(sub_i + 1, n_sub_passes), n_sub_passes),
      interrupt_fn=interrupt_fn
    )
    for k, (b_loc, th_m, _, _) in enumerate(insert_plans):
      _, bcp = bcps[b_loc]
      bcp_rays[b_loc].append({
        'theta': th_m,
        'poly': np.vstack([bcp['xyz'][None, :], traced[k]]),
        'hit_ccp': int(sub_hits[k]),
        'is_seam': False,
        'slit_after': False,
      })
    for b_loc in range(len(bcps)):
      bcp_rays[b_loc].sort(key=lambda item: item['theta'])
    _filter_sector_rays()

  # Evaluate rho along raw polylines and seam sub-polylines for smooth hybrid parameterization
  raw_blocks = []
  raw_targets = []
  raw_off = 0
  for b_loc in range(len(bcps)):
    for entry in bcp_rays[b_loc]:
      for key_p, key_r in (('poly', 'poly_rho'), ('trunk_poly', 'trunk_rho'), ('br_poly', 'br_rho')):
        p_arr = entry.get(key_p)
        if (p_arr is not None) and (p_arr.shape[0] > 0):
          raw_blocks.append(p_arr)
          raw_targets.append((entry, key_r, raw_off, raw_off + p_arr.shape[0]))
          raw_off += p_arr.shape[0]
  if raw_blocks and (not (interrupt_fn and interrupt_fn())):
    stacked_raw = np.vstack(raw_blocks)
    if field.is_analytical:
      raw_rho_all = field.evaluate_rho_only(stacked_raw)
    else:
      raw_rho_all, _ = field.evaluate(stacked_raw, need_hess=False)
    for entry, key_r, i0_r, i1_r in raw_targets:
      entry[key_r] = np.maximum(raw_rho_all[i0_r:i1_r], 1e-12)

  def _ray_sigma(poly, poly_rho, rho_top, s_weight=0.22):
    diffs = np.diff(poly, axis=0)
    seg = np.linalg.norm(diffs, axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg)])
    if (poly_rho is None) or (poly_rho.shape[0] != poly.shape[0]):
      return cum_s
    r_top = max(float(rho_top), float(poly_rho[0]), 1e-12)
    r_mono = np.minimum.accumulate(np.clip(poly_rho, 1e-10, r_top))
    return np.sqrt(np.maximum(0.0, np.log(r_top / r_mono))) + s_weight * cum_s

  def _interp_along_coord(coord_arr, poly, targets):
    out = np.empty((targets.size, 3), dtype=np.float64)
    for d in range(3):
      out[:, d] = np.interp(targets, coord_arr, poly[:, d])
    return out

  hot_reg_fns = _get_qtaim_hot_numba_fns()
  nb_reg_ring = hot_reg_fns['regularize_cross_ring'] if (hot_reg_fns is not None) else None
  empty_sm = np.empty((0, 3), dtype=np.float64)

  def _regularize_cross_ring(pts_ring, seam_l_pts=None, seam_r_pts=None, blend_w=1.0, seam_scale=1.0, curv_3d=0.0, is_ccp=False):
    if (nb_reg_ring is not None):
      has_l = (seam_l_pts is not None) and (seam_l_pts.shape[0] > 0)
      has_r = (seam_r_pts is not None) and (seam_r_pts.shape[0] > 0)
      sm_l_c = np.ascontiguousarray(seam_l_pts, dtype=np.float64) if has_l else empty_sm
      sm_r_c = np.ascontiguousarray(seam_r_pts, dtype=np.float64) if has_r else empty_sm
      nb_reg_ring(
        pts_ring, sm_l_c, bool(has_l), sm_r_c, bool(has_r),
        float(blend_w), float(seam_scale), float(curv_3d), bool(is_ccp)
      )
      return
    m_tot = pts_ring.shape[0]
    if (m_tot < 4) or (blend_w <= 1e-6):
      return
    segs_raw = np.linalg.norm(np.diff(pts_ring, axis=0), axis=1)
    med_seg = max(float(np.median(segs_raw)), 1e-4)
    if is_ccp:
      sub_ranges = [(0, m_tot)]
    else:
      jump_thr = max(0.85, 3.2 * med_seg)
      jumps = np.flatnonzero(segs_raw > jump_thr)
      if (jumps.size == 0):
        sub_ranges = [(0, m_tot)]
      else:
        cuts = [0] + [int(k) + 1 for k in jumps] + [m_tot]
        sub_ranges = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]

    max_disp = max(0.08, min(0.24, 0.55 * med_seg))
    for s0, s1 in sub_ranges:
      m_r = s1 - s0
      if (m_r < 4):
        continue
      sub = pts_ring[s0:s1]
      orig_in = sub[1:-1].copy()
      p_start = sub[0]
      p_end = sub[-1]
      span_r = max(float(np.max(np.linalg.norm(sub - p_start[None, :], axis=1))), 1e-9)
      if (span_r <= 1e-6):
        continue
      open_ends = (float(np.linalg.norm(p_end - p_start)) > 0.15 * span_r)
      ref_rad = min(0.15, 0.35 * span_r)
      turn_rad = min(0.10, 0.30 * span_r)
      seam_clear = (seam_scale * min(0.06, 0.05 * span_r)) if ((span_r > 0.35) and (seam_scale > 0.0)) else 0.0
      sm_l = seam_l_pts if (s0 == 0) else None
      sm_r = seam_r_pts if (s1 == m_tot) else None
      s_cap_lim = m_r if open_ends else max(2, m_r // 3)
      e_cap_lim = 0 if open_ends else min(m_r - 3, m_r - 1 - m_r // 3)

      j_ref_s = min(m_r - 1, max(1, m_r // 4))
      for j_c in range(1, m_r - 1):
        if (float(np.linalg.norm(sub[j_c] - p_start)) >= ref_rad):
          j_ref_s = j_c
          break
      dir_s = sub[j_ref_s] - p_start

      j_ref_e = max(0, m_r - 1 - max(1, m_r // 4))
      for j_c in range(m_r - 2, 0, -1):
        if (float(np.linalg.norm(p_end - sub[j_c])) >= ref_rad):
          j_ref_e = j_c
          break
      dir_e = p_end - sub[j_ref_e]

      q_list = [p_start]
      q_idx = [0]
      for j_p in range(1, m_r - 1):
        pt = sub[j_p]
        if (seam_clear > 0.0):
          if (sm_l is not None) and (float(np.min(np.linalg.norm(sm_l - pt[None, :], axis=1))) < seam_clear):
            continue
          if (sm_r is not None) and (float(np.min(np.linalg.norm(sm_r - pt[None, :], axis=1))) < seam_clear):
            continue
        if (j_p <= s_cap_lim):
          d_s0 = float(np.linalg.norm(pt - p_start))
          if (d_s0 < ref_rad) and (float(np.dot(pt - p_start, dir_s)) <= 0.0):
            continue
        if (j_p >= e_cap_lim):
          d_e0 = float(np.linalg.norm(p_end - pt))
          if (d_e0 < ref_rad) and (float(np.dot(p_end - pt, dir_e)) <= 0.0):
            continue
        v_prev = pt - q_list[-1]
        d_prev = float(np.linalg.norm(v_prev))
        if (d_prev <= 3e-4):
          continue
        if (len(q_list) >= 2):
          v_back = q_list[-1] - q_list[-2]
          d_back = float(np.linalg.norm(v_back))
          dot_vb = float(np.dot(v_prev, v_back))
          if (dot_vb < -0.57 * d_prev * d_back) or ((min(d_prev, d_back) < turn_rad) and (dot_vb < -0.15 * d_prev * d_back)):
            continue
        q_list.append(pt)
        q_idx.append(j_p)
      while (len(q_list) >= 2):
        v_last = p_end - q_list[-1]
        d_last = float(np.linalg.norm(v_last))
        if (d_last <= 3e-4):
          q_list.pop()
          q_idx.pop()
          continue
        if open_ends:
          v_prev_q = q_list[-1] - q_list[-2]
          d_prev_q = float(np.linalg.norm(v_prev_q))
          dot_vq = float(np.dot(v_last, v_prev_q))
          if (dot_vq < -0.57 * d_last * d_prev_q) or ((min(d_last, d_prev_q) < turn_rad) and (dot_vq < -0.15 * d_last * d_prev_q)):
            q_list.pop()
            q_idx.pop()
            continue
        break
      q_list.append(p_end)
      q_idx.append(m_r - 1)
      q_arr = np.array(q_list, dtype=np.float64)
      seg_q = np.linalg.norm(np.diff(q_arr, axis=0), axis=1)
      cum_q = np.concatenate([[0.0], np.cumsum(seg_q)])
      len_q = float(cum_q[-1])
      if (len_q > 1e-9):
        if is_ccp:
          tgt_q = np.linspace(0.0, len_q, m_r)[1:-1]
        else:
          t_all = np.interp(np.arange(m_r, dtype=np.float64), np.array(q_idx, dtype=np.float64), cum_q)
          for _ in range(2):
            t_all[1:-1] = 0.25 * t_all[:-2] + 0.50 * t_all[1:-1] + 0.25 * t_all[2:]
          tgt_q = t_all[1:-1]
        n_q = q_arr.shape[0]
        if (n_q <= 2) or (curv_3d <= 1e-4):
          reg_in = _interp_along_coord(cum_q, q_arr, tgt_q)
        else:
          reg_lin = _interp_along_coord(cum_q, q_arr, tgt_q)
          h_q = np.maximum(seg_q, 1e-12)
          sec_q = (q_arr[1:] - q_arr[:-1]) / h_q[:, None]
          tan_q = np.empty_like(q_arr)
          w0_q = h_q[1:] / (h_q[:-1] + h_q[1:])
          tan_q[1:-1] = w0_q[:, None] * sec_q[:-1] + (1.0 - w0_q)[:, None] * sec_q[1:]
          tan_q[0] = 1.5 * sec_q[0] - 0.5 * tan_q[1]
          tan_q[-1] = 1.5 * sec_q[-1] - 0.5 * tan_q[-2]
          tn_q = np.linalg.norm(tan_q, axis=1)
          tan_q *= np.minimum(1.0, 1.25 / np.maximum(tn_q, 1e-12))[:, None]
          k_q = np.clip(np.searchsorted(cum_q, tgt_q, side='right') - 1, 0, n_q - 2)
          hk_q = h_q[k_q]
          u_q = np.clip((tgt_q - cum_q[k_q]) / hk_q, 0.0, 1.0)
          u2_q = u_q * u_q
          u3_q = u2_q * u_q
          h00 = (2.0 * u3_q - 3.0 * u2_q + 1.0)[:, None]
          h10 = ((u3_q - 2.0 * u2_q + u_q) * hk_q)[:, None]
          h01 = (-2.0 * u3_q + 3.0 * u2_q)[:, None]
          h11 = ((u3_q - u2_q) * hk_q)[:, None]
          reg_cub = h00 * q_arr[k_q] + h10 * tan_q[k_q] + h01 * q_arr[k_q + 1] + h11 * tan_q[k_q + 1]
          reg_in = reg_cub if (curv_3d >= 0.999) else ((1.0 - curv_3d) * reg_lin + curv_3d * reg_cub)
        if (not is_ccp):
          disp_v = reg_in - orig_in
          disp_n = np.linalg.norm(disp_v, axis=1, keepdims=True)
          if np.any(disp_n > max_disp):
            reg_in = orig_in + disp_v * np.minimum(1.0, max_disp / np.maximum(disp_n, 1e-30))
        pts_ring[s0 + 1:s1 - 1] = reg_in if (blend_w >= 0.999) else ((1.0 - blend_w) * orig_in + blend_w * reg_in)

  ccp_sph_top = {}
  if (ccp_xyz is not None) and rcp_branches:
    for r_idx_b, br_dict in rcp_branches.items():
      for br_p, hc_b in br_dict.values():
        if (hc_b >= 0) and (br_p.shape[0] > 0):
          d_rc = float(np.linalg.norm(br_p[0] - ccp_xyz[hc_b]))
          if (d_rc > 1e-6):
            prev_min = ccp_sph_top.get(hc_b)
            ccp_sph_top[hc_b] = d_rc if (prev_min is None) else min(prev_min, d_rc)
    for hc_b in list(ccp_sph_top.keys()):
      ccp_sph_top[hc_b] = 0.48 * ccp_sph_top[hc_b]

  def _ccp_branch_d_schedule(d0_val, hc_idx, n_steps):
    d0_v = max(float(d0_val), 1e-9)
    d_top = ccp_sph_top.get(hc_idx)
    if (d_top is None) or (n_steps < 6) or (d_top >= 0.78 * d0_v):
      return np.linspace(d0_v, 0.0, n_steps + 1)[1:]
    n_tr = max(3, n_steps // 3)
    n_sp = n_steps - n_tr
    return np.concatenate([
      np.linspace(d0_v, d_top, n_tr + 1)[1:],
      np.linspace(d_top, 0.0, n_sp + 1)[1:],
    ])

  def _pick_quad_tris(verts_arr, a0, a1, b0, b1):
    # Prefer a diagonal whose two triangles agree in normal (avoiding 180-deg folds on curved quads)
    p_a0, p_a1, p_b0, p_b1 = verts_arr[a0], verts_arr[a1], verts_arr[b0], verts_arr[b1]
    n1_a = np.cross(p_a1 - p_a0, p_b0 - p_a0)
    n1_b = np.cross(p_a1 - p_b0, p_b1 - p_b0)
    l1_a, l1_b = float(np.linalg.norm(n1_a)), float(np.linalg.norm(n1_b))
    d1 = float(np.dot(n1_a, n1_b)) / max(l1_a * l1_b, 1e-30) if ((l1_a > 1e-12) and (l1_b > 1e-12)) else -2.0

    n2_a = np.cross(p_a1 - p_a0, p_b1 - p_a0)
    n2_b = np.cross(p_b1 - p_a0, p_b0 - p_a0)
    l2_a, l2_b = float(np.linalg.norm(n2_a)), float(np.linalg.norm(n2_b))
    d2 = float(np.dot(n2_a, n2_b)) / max(l2_a * l2_b, 1e-30) if ((l2_a > 1e-12) and (l2_b > 1e-12)) else -2.0

    ok1 = (d1 > 0.35)
    ok2 = (d2 > 0.35)
    if ok1 and (not ok2):
      return ((a0, a1, b0), (b0, a1, b1))
    if ok2 and (not ok1):
      return ((a0, a1, b1), (a0, b1, b0))
    if (not ok1) and (not ok2) and (max(d1, d2) > -1.5):
      return ((a0, a1, b0), (b0, a1, b1)) if (d1 >= d2) else ((a0, a1, b1), (a0, b1, b0))
    if (np.linalg.norm(p_a1 - p_b0) <= np.linalg.norm(p_a0 - p_b1)):
      return ((a0, a1, b0), (b0, a1, b1))
    return ((a0, a1, b1), (a0, b1, b0))

  surfaces = []
  all_vert_blocks = []
  for b_loc, (b_idx, bcp) in enumerate(bcps):
    _emit_progress(progress_fn, 'Triangulating basin boundary {0}/{1} ...'.format(b_loc + 1, len(bcps)), 90)
    rays = bcp_rays[b_loc]
    nr = len(rays)
    if (nr < 3):
      continue

    rho_bcp = max(float(bcp['rho']), 1e-12)
    n_ring_pts = n_rad_samples - 1
    slit_idx = [i for i, e in enumerate(rays) if e.get('slit_after')]

    vert_list = [bcp['xyz'].copy()]
    vids = np.full((nr, n_ring_pts), -1, dtype=np.int32)
    ray_pts = np.empty((nr, n_rad_samples, 3), dtype=np.float64)
    ray_pts[:, 0, :] = bcp['xyz'][None, :]

    def _alloc_verts(pts_2d):
      start_v = len(vert_list)
      for k_v in range(pts_2d.shape[0]):
        vert_list.append(pts_2d[k_v].copy())
      return np.arange(start_v, start_v + pts_2d.shape[0], dtype=np.int32)

    ccp_vid_map = {}
    if (ccp_xyz is not None):
      for entry in rays:
        hc = int(entry.get('hit_ccp', -1))
        if (hc >= 0) and (hc not in ccp_vid_map):
          ccp_vid_map[hc] = int(_alloc_verts(ccp_xyz[hc:hc + 1])[0])

    if (not slit_idx):
      # Periodic seam-free IAS: shared interior contour schedule + smooth individual outer rim landing
      sigmas = [_ray_sigma(r['poly'], r.get('poly_rho'), rho_bcp, s_weight=0.12) for r in rays]
      sig_ends = np.array([max(float(sg[-1]), 1e-9) for sg in sigmas], dtype=np.float64)
      sig_cut = 0.84 * float(np.min(sig_ends))
      n_in = max(2, int(round(0.78 * n_ring_pts)))
      n_out = n_ring_pts - n_in
      t_in = np.linspace(0.0, sig_cut, n_in + 1)[1:]
      for r_i, entry in enumerate(rays):
        poly = entry['poly']
        sg = sigmas[r_i]
        if (poly.shape[0] <= 1) or (sg[-1] <= 1e-12):
          pts_r = np.repeat(poly[0:1], n_ring_pts, axis=0)
        else:
          t_out = np.linspace(sig_cut, float(sg[-1]), n_out + 1)[1:] if (n_out > 0) else np.zeros(0, dtype=np.float64)
          targets = np.concatenate([t_in, t_out])
          pts_r = _interp_along_coord(sg, poly, targets)
        ray_pts[r_i, 1:, :] = pts_r
        hc = int(entry.get('hit_ccp', -1))
        if (hc >= 0) and (hc in ccp_vid_map):
          if (n_ring_pts > 1):
            vids[r_i, :-1] = _alloc_verts(pts_r[:-1])
          vids[r_i, -1] = ccp_vid_map[hc]
        else:
          vids[r_i, :] = _alloc_verts(pts_r)
    else:
      # Branched IAS with RCP seams: shared watertight BCP->RCP trunks + shared CCP fan vertices
      k_rcp = max(6, min(n_ring_pts - 8, int(round(0.46 * n_ring_pts))))
      n_br = n_ring_pts - k_rcp
      seam_trunk_cache = {}
      s_w_br = 0.30

      # 1. Build seam rays first (sharing trunk vertices 1..k_rcp across i_lo and i_hi of each RCP seam)
      for r_i, entry in enumerate(rays):
        if (not entry.get('is_seam')):
          continue
        sm_id = entry.get('seam_id')
        t_poly = entry.get('trunk_poly')
        b_poly = entry.get('br_poly')
        r_idx_s = entry.get('rcp_idx')
        if (t_poly is not None) and (b_poly is not None) and (sm_id is not None):
          if (sm_id not in seam_trunk_cache):
            sg_t = _ray_sigma(t_poly, entry.get('trunk_rho'), rho_bcp, s_weight=s_w_br)
            sg_rcp_t = max(float(sg_t[-1]), 1e-12)
            tgt_t = np.linspace(0.0, sg_rcp_t, k_rcp + 1)[1:]
            pts_t = _interp_along_coord(sg_t, t_poly, tgt_t)
            if (r_idx_s is not None):
              pts_t[-1] = t_poly[-1] if any_pbc_ias else cps[r_idx_s]['xyz']
            vids_t = _alloc_verts(pts_t)
            seam_trunk_cache[sm_id] = (pts_t, vids_t, sg_rcp_t)
          else:
            pts_t, vids_t, sg_rcp_t = seam_trunk_cache[sm_id]
          entry['_sg_rcp'] = sg_rcp_t

          hc = int(entry.get('hit_ccp', -1))
          if (hc >= 0) and (hc in ccp_vid_map) and (ccp_xyz is not None):
            # Shared concentric distance-to-CCP schedule along RCP -> CCP cage branch
            c_pt_b = ccp_xyz[hc]
            d_br_raw = np.linalg.norm(b_poly - c_pt_b[None, :], axis=1)
            d_br_dec = np.maximum.accumulate(d_br_raw[::-1])[::-1]
            d_tgt_b = _ccp_branch_d_schedule(d_br_dec[0], hc, n_br)
            pts_b = _interp_along_coord(-d_br_dec, b_poly, -d_tgt_b)
            pts_b[-1] = c_pt_b
            vids_b = np.empty(n_br, dtype=np.int32)
            if (n_br > 1):
              vids_b[:-1] = _alloc_verts(pts_b[:-1])
            vids_b[-1] = ccp_vid_map[hc]
          else:
            # Slice full-ray sigma (with identical s_weight=0.30) from RCP onward for zero-jump continuity
            sg_full = _ray_sigma(entry['poly'], entry.get('poly_rho'), rho_bcp, s_weight=s_w_br)
            idx_rcp_f = max(0, t_poly.shape[0] - 1)
            sg_b_sub = sg_full[idx_rcp_f:]
            sg_rcp_v = float(sg_b_sub[0])
            sg_end_v = max(float(sg_b_sub[-1]), sg_rcp_v + 1e-12)
            entry['_sg_rcp_frac'] = float(np.clip(sg_rcp_v / sg_end_v, 0.12, 0.90))
            tgt_b = np.linspace(sg_rcp_v, sg_end_v, n_br + 1)[1:]
            pts_b = _interp_along_coord(sg_b_sub, b_poly, tgt_b)
            vids_b = _alloc_verts(pts_b)

          ray_pts[r_i, 1:1 + k_rcp, :] = pts_t
          ray_pts[r_i, 1 + k_rcp:, :] = pts_b
          vids[r_i, :k_rcp] = vids_t
          vids[r_i, k_rcp:] = vids_b
        else:
          poly = entry['poly']
          sg = _ray_sigma(poly, entry.get('poly_rho'), rho_bcp, s_weight=s_w_br)
          pts_r = _interp_along_coord(sg, poly, np.linspace(0.0, max(float(sg[-1]), 1e-12), n_ring_pts + 1)[1:])
          ray_pts[r_i, 1:, :] = pts_r
          vids[r_i, :] = _alloc_verts(pts_r)

      # 2. Resample interior rays sector-by-sector and regularize cross-sectional rings
      for sk, s_end in enumerate(slit_idx):
        s_start = (slit_idx[sk - 1] + 1) % nr
        idxs = []
        ic = s_start
        while True:
          idxs.append(ic)
          if (ic == s_end):
            break
          ic = (ic + 1) % nr
        if (len(idxs) <= 2):
          continue

        th_left = rays[s_start]['theta']
        th_right = rays[s_end]['theta']
        dth_sec = (th_right - th_left) % two_pi
        if (dth_sec < 1e-4):
          dth_sec = two_pi

        end_a_ccp = int(rays[s_start].get('hit_ccp', -1))
        end_b_ccp = int(rays[s_end].get('hit_ccp', -1))
        is_ccp_sec = (end_a_ccp >= 0) and (end_a_ccp == end_b_ccp) and (ccp_xyz is not None)
        sg_l = float(rays[s_start].get('_sg_rcp', 0.6))
        sg_r = float(rays[s_end].get('_sg_rcp', 0.6))

        if is_ccp_sec:
          c_loc = end_a_ccp
          c_pt = ccp_xyz[c_loc]

          for r_i in idxs[1:-1]:
            if (vids[r_i, 0] >= 0):
              continue
            w = float(((rays[r_i]['theta'] - th_left) % two_pi) / dth_sec)
            poly = rays[r_i]['poly']
            sg_poly = _ray_sigma(poly, rays[r_i].get('poly_rho'), rho_bcp, s_weight=s_w_br)
            sg_end_p = max(float(sg_poly[-1]), 1e-9)
            sg_krcp = min((1.0 - w) * sg_l + w * sg_r, 0.78 * sg_end_p)

            pts_t = _interp_along_coord(sg_poly, poly, np.linspace(0.0, sg_krcp, k_rcp + 1)[1:])
            idx_tail = max(0, int(np.searchsorted(sg_poly, sg_krcp)) - 1)
            poly_tail = np.vstack([pts_t[-1:], poly[idx_tail + 1:]])
            d_tail_raw = np.linalg.norm(poly_tail - c_pt[None, :], axis=1)
            d_tail_dec = np.maximum.accumulate(d_tail_raw[::-1])[::-1]
            d0_cur = max(float(d_tail_dec[0]), 1e-9)
            d_tgt = _ccp_branch_d_schedule(d0_cur, c_loc, n_br)

            pts_b = _interp_along_coord(-d_tail_dec, poly_tail, -d_tgt)
            pts_b[-1] = c_pt
            ray_pts[r_i, 1:, :] = np.vstack([pts_t, pts_b])

          if (len(idxs) >= 4):
            e3_b = bcp['evecs'][:, 2]
            w_span = float(np.max(np.abs(np.dot((ray_pts[idxs, 1:, :] - bcp['xyz'][None, None, :]).reshape(-1, 3), e3_b))))
            c3d = min(1.0, max(0.0, (w_span - 0.01) / 0.05))
            for s_ring in range(n_ring_pts - 1):
              w_reg = 0.0 if (s_ring == 0) else min(1.0, float(s_ring) / 3.0)
              ring_slice = ray_pts[idxs, s_ring + 1, :].copy()
              _regularize_cross_ring(ring_slice, blend_w=w_reg, curv_3d=c3d, is_ccp=True)
              ray_pts[idxs, s_ring + 1, :] = ring_slice

          for r_i in idxs[1:-1]:
            if (vids[r_i, 0] >= 0):
              continue
            if (n_ring_pts > 1):
              vids[r_i, :-1] = _alloc_verts(ray_pts[r_i, 1:-1, :])
            vids[r_i, -1] = ccp_vid_map[c_loc]
        else:
          f_l = float(rays[s_start].get('_sg_rcp_frac', 0.46))
          f_r = float(rays[s_end].get('_sg_rcp_frac', 0.46))
          for r_i in idxs[1:-1]:
            if (vids[r_i, 0] >= 0):
              continue
            w = float(((rays[r_i]['theta'] - th_left) % two_pi) / dth_sec)
            poly = rays[r_i]['poly']
            sg_poly = _ray_sigma(poly, rays[r_i].get('poly_rho'), rho_bcp, s_weight=s_w_br)
            sg_end = max(float(sg_poly[-1]), 1e-9)
            sg_krcp = ((1.0 - w) * f_l + w * f_r) * sg_end

            tgt_t = np.linspace(0.0, sg_krcp, k_rcp + 1)[1:]
            tgt_o = np.linspace(sg_krcp, sg_end, n_br + 1)[1:]
            pts_r = _interp_along_coord(sg_poly, poly, np.concatenate([tgt_t, tgt_o]))
            hc = int(rays[r_i].get('hit_ccp', -1))
            if (hc >= 0) and (hc in ccp_vid_map):
              pts_r[-1] = ccp_xyz[hc]
            ray_pts[r_i, 1:, :] = pts_r

          if (len(idxs) >= 4):
            e3_b = bcp['evecs'][:, 2]
            w_span = float(np.max(np.abs(np.dot((ray_pts[idxs, 1:, :] - bcp['xyz'][None, None, :]).reshape(-1, 3), e3_b))))
            c3d = min(1.0, max(0.0, (w_span - 0.01) / 0.05))
            br_l_raw = rays[s_start].get('br_poly')
            br_r_raw = rays[s_end].get('br_poly')
            sm_l_br = br_l_raw[::2] if (br_l_raw is not None) else None
            sm_r_br = br_r_raw[::2] if (br_r_raw is not None) else None
            for s_ring in range(n_ring_pts):
              w_reg = 0.0 if (s_ring == 0) else min(1.0, float(s_ring) / 3.0)
              sc_w = min(1.0, max(0.0, float(s_ring - k_rcp) / 4.0))
              ring_slice = ray_pts[idxs, s_ring + 1, :].copy()
              if (sc_w > 0.0):
                _regularize_cross_ring(ring_slice, sm_l_br, sm_r_br, blend_w=w_reg, seam_scale=sc_w, curv_3d=c3d)
              else:
                _regularize_cross_ring(ring_slice, blend_w=w_reg, curv_3d=c3d)
              ray_pts[idxs, s_ring + 1, :] = ring_slice

          for r_i in idxs[1:-1]:
            if (vids[r_i, 0] >= 0):
              continue
            hc = int(rays[r_i].get('hit_ccp', -1))
            if (hc >= 0) and (hc in ccp_vid_map):
              if (n_ring_pts > 1):
                vids[r_i, :-1] = _alloc_verts(ray_pts[r_i, 1:-1, :])
              vids[r_i, -1] = ccp_vid_map[hc]
            else:
              vids[r_i, :] = _alloc_verts(ray_pts[r_i, 1:, :])

    verts = np.array(vert_list, dtype=np.float64)
    max_cross_chord = max(2.20, 3.20 * max_gap)
    hot_tri_fns = _get_qtaim_hot_numba_fns()
    if (hot_tri_fns is not None):
      slit_arr = np.array([bool(rays[r_i].get('slit_after')) for r_i in range(nr)], dtype=np.bool_)
      tris_arr = hot_tri_fns['triangulate_ias'](verts, vids, slit_arr, float(max_cross_chord))
      if (tris_arr.shape[0] > 0):
        surfaces.append({
          'bcp_idx': b_idx,
          'vertices': verts,
          'triangles': tris_arr,
          'rho': None,
        })
        all_vert_blocks.append(verts)
      continue

    tris = []
    for r_i in range(nr):
      if rays[r_i].get('slit_after'):
        continue
      r_j = (r_i + 1) % nr
      v0_i = int(vids[r_i, 0])
      v0_j = int(vids[r_j, 0])
      if (v0_i >= 0) and (v0_j >= 0) and (v0_i != v0_j):
        if (float(np.linalg.norm(verts[v0_j] - verts[v0_i])) <= max_cross_chord):
          if (np.linalg.norm(np.cross(verts[v0_i] - verts[0], verts[v0_j] - verts[0])) > 1e-12):
            tris.append((0, v0_i, v0_j))
      for s in range(n_ring_pts - 1):
        a0 = int(vids[r_i, s])
        a1 = int(vids[r_i, s + 1])
        b0 = int(vids[r_j, s])
        b1 = int(vids[r_j, s + 1])
        if (a0 < 0) or (a1 < 0) or (b0 < 0) or (b1 < 0):
          continue
        if (a0 == b0) and (a1 == b1):
          continue
        if (a1 == b1):
          if (a0 != b0) and (a0 != a1) and (b0 != a1):
            if (float(np.linalg.norm(verts[b0] - verts[a0])) <= max_cross_chord):
              if (np.linalg.norm(np.cross(verts[a1] - verts[a0], verts[b0] - verts[a0])) > 1e-12):
                tris.append((a0, a1, b0))
          continue
        if (a0 == b0):
          if (a1 != b1) and (a0 != a1) and (a0 != b1):
            if (float(np.linalg.norm(verts[b1] - verts[a1])) <= max_cross_chord):
              if (np.linalg.norm(np.cross(verts[a1] - verts[a0], verts[b1] - verts[a0])) > 1e-12):
                tris.append((a0, a1, b1))
          continue
        w_cross = max(float(np.linalg.norm(verts[b0] - verts[a0])), float(np.linalg.norm(verts[b1] - verts[a1])))
        if (w_cross > max_cross_chord):
          continue
        cand = _pick_quad_tris(verts, a0, a1, b0, b1)
        for i0, i1, i2 in cand:
          if (i0 != i1) and (i1 != i2) and (i0 != i2):
            area2 = np.linalg.norm(np.cross(verts[i1] - verts[i0], verts[i2] - verts[i0]))
            if (area2 > 1e-12):
              tris.append((i0, i1, i2))

    if tris:
      surfaces.append({
        'bcp_idx': b_idx,
        'vertices': verts,
        'triangles': np.array(tris, dtype=np.int32),
        'rho': None,
      })
      all_vert_blocks.append(verts)

  if all_vert_blocks and (not (interrupt_fn and interrupt_fn())):
    stacked_v = np.vstack(all_vert_blocks)
    nv_tot = stacked_v.shape[0]
    v_chunk = 16384
    n_vchunks = max(1, (nv_tot + v_chunk - 1) // v_chunk)
    all_rho = np.empty(nv_tot, dtype=np.float64)
    for ci, st_v in enumerate(range(0, nv_tot, v_chunk), 1):
      if (interrupt_fn is not None) and interrupt_fn():
        return surfaces
      _emit_progress(progress_fn, 'Evaluating basin boundary densities: {0}/{1} ...'.format(ci, n_vchunks))
      en_v = min(nv_tot, st_v + v_chunk)
      if field.is_analytical:
        all_rho[st_v:en_v] = field.evaluate_rho_only(stacked_v[st_v:en_v])
      else:
        all_rho[st_v:en_v], _ = field.evaluate(stacked_v[st_v:en_v], need_hess=False)
    off = 0
    for s in surfaces:
      nv = s['vertices'].shape[0]
      s['rho'] = np.maximum(all_rho[off:off + nv], 1e-30)
      off += nv

    # Prune any wide outer triangles whose chord cuts across a higher-density atomic basin interior
    wide_thr = max(0.65, 1.05 * max_gap)
    wide_mids = []
    wide_meta = []
    for s_idx, s in enumerate(surfaces):
      V_s = s['vertices']
      F_s = s['triangles']
      if (F_s.shape[0] == 0):
        continue
      e0 = np.linalg.norm(V_s[F_s[:, 1]] - V_s[F_s[:, 0]], axis=1)
      e1 = np.linalg.norm(V_s[F_s[:, 2]] - V_s[F_s[:, 1]], axis=1)
      e2 = np.linalg.norm(V_s[F_s[:, 0]] - V_s[F_s[:, 2]], axis=1)
      w_idx = np.flatnonzero(np.maximum(e0, np.maximum(e1, e2)) > wide_thr)
      if (w_idx.size > 0):
        mids_s = np.mean(V_s[F_s[w_idx]], axis=1)
        wide_meta.append((s_idx, w_idx, len(wide_mids), len(wide_mids) + w_idx.size))
        wide_mids.extend(mids_s)
    if wide_mids and (not (interrupt_fn and interrupt_fn())):
      mids_arr = np.array(wide_mids, dtype=np.float64)
      if field.is_analytical:
        mid_rhos = field.evaluate_rho_only(mids_arr)
      else:
        mid_rhos, _ = field.evaluate(mids_arr, need_hess=False)
      for s_idx, w_idx, i0_m, i1_m in wide_meta:
        s = surfaces[s_idx]
        F_s = s['triangles']
        r_s = s['rho']
        rm = mid_rhos[i0_m:i1_m]
        rv_max = np.max(r_s[F_s[w_idx]], axis=1)
        bad_w = w_idx[rm > np.maximum(1.25 * rv_max, rv_max + 0.004)]
        if (bad_w.size > 0):
          keep_t = np.ones(F_s.shape[0], dtype=np.bool_)
          keep_t[bad_w] = False
          s['triangles'] = F_s[keep_t]

  raw_surfs = []
  for s in surfaces:
    if (s['triangles'].shape[0] > 0):
      bi_s = int(s['bcp_idx'])
      if any_pbc_ias:
        pieces = _fold_ias_surface_pbc(s, field, box_spec=box_spec)
        for p_s in pieces:
          p_s['bcp_rho'] = float(cps[bi_s]['rho'])
          raw_surfs.append(p_s)
      else:
        s_raw = dict(s)
        s_raw['bcp_rho'] = float(cps[bi_s]['rho'])
        s_raw['normals'] = _compute_mesh_vertex_normals(s_raw['vertices'], s_raw['triangles'])
        raw_surfs.append(s_raw)
  if (not merge_ias) or ((interrupt_fn is not None) and interrupt_fn()):
    return raw_surfs
  rho_3d = grid_info.get('rho_3d') if (grid_info is not None) else None
  return _merge_coinciding_ias_surfaces(
    field, cps, raw_surfs, rho_3d=rho_3d, box_spec=box_spec, accuracy=accuracy,
    progress_fn=progress_fn, interrupt_fn=interrupt_fn
  )


def _compute_mesh_vertex_normals(V, F):
  vn = np.zeros_like(V)
  if (F.shape[0] == 0):
    return vn
  fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
  for c in range(3):
    np.add.at(vn, F[:, c], fn)
  nlen = np.linalg.norm(vn, axis=1, keepdims=True)
  return vn / np.maximum(nlen, 1e-30)


def _build_4th_order_grad_flat(rho_3d, J_grid, pbc=(False, False, False)):
  pbc_t = tuple(bool(pbc[d]) for d in range(3))
  if (not any(pbc_t)):
    nx, ny, nz = rho_3d.shape
    gu = np.empty((nx, ny, nz, 3), dtype=np.float64)
    for ax, n_ax in enumerate((nx, ny, nz)):
      if (n_ax >= 5):
        so, sp2, sp1, sm1, sm2 = [slice(None)] * 3 + [ax], [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
        so[ax], sp2[ax], sp1[ax], sm1[ax], sm2[ax] = slice(2, -2), slice(4, None), slice(3, -1), slice(1, -3), slice(0, -4)
        gu[tuple(so)] = (-rho_3d[tuple(sp2)] + 8.0 * rho_3d[tuple(sp1)] - 8.0 * rho_3d[tuple(sm1)] + rho_3d[tuple(sm2)]) / 12.0
        for idx_b, sl_a, sl_b in ((1, 2, 0), (-2, -1, -3)):
          so_b, sa_b, sb_b = [slice(None)] * 3 + [ax], [slice(None)] * 3, [slice(None)] * 3
          so_b[ax], sa_b[ax], sb_b[ax] = idx_b, sl_a, sl_b
          gu[tuple(so_b)] = 0.5 * (rho_3d[tuple(sa_b)] - rho_3d[tuple(sb_b)])
      elif (n_ax >= 3):
        so_c, sa_c, sb_c = [slice(None)] * 3 + [ax], [slice(None)] * 3, [slice(None)] * 3
        so_c[ax], sa_c[ax], sb_c[ax] = slice(1, -1), slice(2, None), slice(0, -2)
        gu[tuple(so_c)] = 0.5 * (rho_3d[tuple(sa_c)] - rho_3d[tuple(sb_c)])
      for idx_e, sl_a, sl_b in ((0, 1, 0), (-1, -1, -2)):
        so_e, sa_e, sb_e = [slice(None)] * 3 + [ax], [slice(None)] * 3, [slice(None)] * 3
        so_e[ax], sa_e[ax], sb_e[ax] = idx_e, sl_a, sl_b
        gu[tuple(so_e)] = rho_3d[tuple(sa_e)] - rho_3d[tuple(sb_e)]
    return np.ascontiguousarray(np.dot(gu.reshape(-1, 3), J_grid), dtype=np.float64)

  nx, ny, nz = rho_3d.shape
  ux = (nx - 1) if pbc_t[0] else nx
  uy = (ny - 1) if pbc_t[1] else ny
  uz = (nz - 1) if pbc_t[2] else nz
  ru = rho_3d[:ux, :uy, :uz]
  gu_u = np.empty((ux, uy, uz, 3), dtype=np.float64)
  for ax, (n_ax, is_p) in enumerate(zip((ux, uy, uz), pbc_t)):
    if is_p:
      if (n_ax >= 5):
        gu_u[..., ax] = (
          -np.roll(ru, -2, axis=ax) + 8.0 * np.roll(ru, -1, axis=ax)
          - 8.0 * np.roll(ru, 1, axis=ax) + np.roll(ru, 2, axis=ax)
        ) / 12.0
      else:
        gu_u[..., ax] = 0.5 * (np.roll(ru, -1, axis=ax) - np.roll(ru, 1, axis=ax))
    else:
      if (n_ax >= 5):
        so, sp2, sp1, sm1, sm2 = [slice(None)] * 3 + [ax], [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
        so[ax], sp2[ax], sp1[ax], sm1[ax], sm2[ax] = slice(2, -2), slice(4, None), slice(3, -1), slice(1, -3), slice(0, -4)
        gu_u[tuple(so)] = (-ru[tuple(sp2)] + 8.0 * ru[tuple(sp1)] - 8.0 * ru[tuple(sm1)] + ru[tuple(sm2)]) / 12.0
        for idx_b, sl_a, sl_b in ((1, 2, 0), (-2, -1, -3)):
          so_b, sa_b, sb_b = [slice(None)] * 3 + [ax], [slice(None)] * 3, [slice(None)] * 3
          so_b[ax], sa_b[ax], sb_b[ax] = idx_b, sl_a, sl_b
          gu_u[tuple(so_b)] = 0.5 * (ru[tuple(sa_b)] - ru[tuple(sb_b)])
      elif (n_ax >= 3):
        so_c, sa_c, sb_c = [slice(None)] * 3 + [ax], [slice(None)] * 3, [slice(None)] * 3
        so_c[ax], sa_c[ax], sb_c[ax] = slice(1, -1), slice(2, None), slice(0, -2)
        gu_u[tuple(so_c)] = 0.5 * (ru[tuple(sa_c)] - ru[tuple(sb_c)])
      for idx_e, sl_a, sl_b in ((0, 1, 0), (-1, -1, -2)):
        so_e, sa_e, sb_e = [slice(None)] * 3 + [ax], [slice(None)] * 3, [slice(None)] * 3
        so_e[ax], sa_e[ax], sb_e[ax] = idx_e, sl_a, sl_b
        gu_u[tuple(so_e)] = ru[tuple(sa_e)] - ru[tuple(sb_e)]
  pad_w = tuple((0, 1 if pbc_t[d] else 0) for d in range(3)) + ((0, 0),)
  gu = np.pad(gu_u, pad_w, mode='wrap')
  return np.ascontiguousarray(np.dot(gu.reshape(-1, 3), J_grid), dtype=np.float64)


def _np_pt_tri_dist2_batch(p_xyz, A, B, C):
  AB = B - A
  AC = C - A
  AP = p_xyz[None, :] - A
  d1 = np.sum(AB * AP, axis=1)
  d2 = np.sum(AC * AP, axis=1)
  Q = np.empty_like(A)
  done = np.zeros(A.shape[0], dtype=np.bool_)

  m = (d1 <= 0.0) & (d2 <= 0.0)
  Q[m] = A[m]
  done |= m

  BP = p_xyz[None, :] - B
  d3 = np.sum(AB * BP, axis=1)
  d4 = np.sum(AC * BP, axis=1)
  m = (~done) & (d3 >= 0.0) & (d4 <= d3)
  Q[m] = B[m]
  done |= m

  vc = d1 * d4 - d3 * d2
  m = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
  if np.any(m):
    v = d1[m] / np.maximum(d1[m] - d3[m], 1e-30)
    Q[m] = A[m] + v[:, None] * AB[m]
    done |= m

  CP = p_xyz[None, :] - C
  d5 = np.sum(AB * CP, axis=1)
  d6 = np.sum(AC * CP, axis=1)
  m = (~done) & (d6 >= 0.0) & (d5 <= d6)
  Q[m] = C[m]
  done |= m

  vb = d5 * d2 - d1 * d6
  m = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
  if np.any(m):
    w = d2[m] / np.maximum(d2[m] - d6[m], 1e-30)
    Q[m] = A[m] + w[:, None] * AC[m]
    done |= m

  va = d3 * d6 - d5 * d4
  m = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
  if np.any(m):
    w = (d4[m] - d3[m]) / np.maximum((d4[m] - d3[m]) + (d5[m] - d6[m]), 1e-30)
    Q[m] = B[m] + w[:, None] * (C[m] - B[m])
    done |= m

  m = ~done
  if np.any(m):
    denom = 1.0 / np.maximum(va[m] + vb[m] + vc[m], 1e-30)
    v = vb[m] * denom
    w = vc[m] * denom
    Q[m] = A[m] + v[:, None] * AB[m] + w[:, None] * AC[m]

  diff = p_xyz[None, :] - Q
  return (np.sum(diff * diff, axis=1), Q)


def _get_ias_merge_backends():
  nb_fns = _get_ias_merge_numba_fns()
  if (nb_fns is not None):
    return nb_fns

  def py_build_tri_grid(m_V, m_F, pad, origin, inv_cell, nx, ny, nz):
    nt = m_F.shape[0]
    ncells = nx * ny * nz
    tri_verts = m_V[m_F]
    vmin = np.min(tri_verts, axis=1) - pad
    vmax = np.max(tri_verts, axis=1) + pad
    i0 = np.clip(np.floor((vmin - origin[None, :]) * inv_cell).astype(np.int32), 0, np.array([nx - 1, ny - 1, nz - 1], dtype=np.int32))
    i1 = np.clip(np.floor((vmax - origin[None, :]) * inv_cell).astype(np.int32), 0, np.array([nx - 1, ny - 1, nz - 1], dtype=np.int32))
    cell_lists = [[] for _ in range(ncells)]
    for ti in range(nt):
      for ix in range(int(i0[ti, 0]), int(i1[ti, 0]) + 1):
        for iy in range(int(i0[ti, 1]), int(i1[ti, 1]) + 1):
          base = (ix * ny + iy) * nz
          for iz in range(int(i0[ti, 2]), int(i1[ti, 2]) + 1):
            cell_lists[base + iz].append(ti)
    counts = np.array([len(cl) for cl in cell_lists], dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(counts, dtype=np.int32)])
    flat_t = np.array([t for cl in cell_lists for t in cl], dtype=np.int32) if (offsets[-1] > 0) else np.zeros(0, dtype=np.int32)
    return (offsets, flat_t)

  def py_closest_on_tris(q_pts, q_norms, exclude_sid, m_V, m_F, m_fnorms, m_sid,
                         origin, inv_cell, nx, ny, nz, cell_offsets, cell_tris,
                         max_dist, cos_min):
    nq = q_pts.shape[0]
    out_dist = np.full(nq, 1e9, dtype=np.float64)
    out_proj = q_pts.copy()
    out_tri = np.full(nq, -1, dtype=np.int32)
    max_d2 = max_dist * max_dist
    ijk = np.floor((q_pts - origin[None, :]) * inv_cell).astype(np.int32)
    in_b = (ijk[:, 0] >= 0) & (ijk[:, 0] < nx) & (ijk[:, 1] >= 0) & (ijk[:, 1] < ny) & (ijk[:, 2] >= 0) & (ijk[:, 2] < nz)
    for qi in np.flatnonzero(in_b):
      cid = (int(ijk[qi, 0]) * ny + int(ijk[qi, 1])) * nz + int(ijk[qi, 2])
      st, en = int(cell_offsets[cid]), int(cell_offsets[cid + 1])
      if (st == en):
        continue
      tis = cell_tris[st:en]
      mask = np.abs(np.dot(m_fnorms[tis], q_norms[qi])) >= cos_min
      if (exclude_sid >= 0):
        mask &= (m_sid[tis] != exclude_sid)
      tis = tis[mask]
      if (tis.size == 0):
        continue
      d2, Q = _np_pt_tri_dist2_batch(q_pts[qi], m_V[m_F[tis, 0]], m_V[m_F[tis, 1]], m_V[m_F[tis, 2]])
      bi = int(np.argmin(d2))
      if (d2[bi] < max_d2):
        out_dist[qi] = math.sqrt(float(d2[bi]))
        out_proj[qi] = Q[bi]
        out_tri[qi] = int(tis[bi])
    return (out_dist, out_proj, out_tri)

  def py_deleted_stack_reach(q_pts, q_norms, exclude_raw_sid, n_raw_sheets,
                             d_V, d_F, d_fnorms, d_raw_sid,
                             origin, inv_cell, nx, ny, nz, cell_offsets, cell_tris,
                             max_stack_rad, start_gap, chain_gap, cos_min):
    nq = q_pts.shape[0]
    reach_p = np.zeros(nq, dtype=np.float64)
    reach_m = np.zeros(nq, dtype=np.float64)
    has_del = np.zeros(nq, dtype=np.bool_)
    sid_mask = np.zeros((nq, n_raw_sheets), dtype=np.bool_)
    max_d2 = max_stack_rad * max_stack_rad
    near_tol = 0.22 * start_gap
    near_d2 = min(2.25e-4, near_tol * near_tol)
    ijk = np.floor((q_pts - origin[None, :]) * inv_cell).astype(np.int32)
    in_b = (ijk[:, 0] >= 0) & (ijk[:, 0] < nx) & (ijk[:, 1] >= 0) & (ijk[:, 1] < ny) & (ijk[:, 2] >= 0) & (ijk[:, 2] < nz)
    for qi in np.flatnonzero(in_b):
      cid = (int(ijk[qi, 0]) * ny + int(ijk[qi, 1])) * nz + int(ijk[qi, 2])
      st, en = int(cell_offsets[cid]), int(cell_offsets[cid + 1])
      if (st == en):
        continue
      tis = cell_tris[st:en]
      nq_v = q_norms[qi]
      mask = (d_raw_sid[tis] != exclude_raw_sid) & (np.abs(np.dot(d_fnorms[tis], nq_v)) >= cos_min)
      tis = tis[mask]
      if (tis.size == 0):
        continue
      d2, Q = _np_pt_tri_dist2_batch(q_pts[qi], d_V[d_F[tis, 0]], d_V[d_F[tis, 1]], d_V[d_F[tis, 2]])
      s_off = np.dot(Q - q_pts[qi][None, :], nq_v)
      ok = (d2 < max_d2) & ((d2 <= near_d2) | ((s_off * s_off) >= 0.58 * d2))
      if (not np.any(ok)):
        continue
      best_by_sid = {}
      for idx_l in np.flatnonzero(ok):
        sid = int(d_raw_sid[tis[idx_l]])
        dv2 = float(d2[idx_l])
        if (sid not in best_by_sid) or (dv2 < best_by_sid[sid][0]):
          best_by_sid[sid] = (dv2, float(s_off[idx_l]))
      if not any(math.sqrt(v[0]) <= start_gap for v in best_by_sid.values()):
        continue
      pos_items = sorted((max(so, math.sqrt(dv2) * 0.85) if (so >= 0.0) else 0.0, sid) for sid, (dv2, so) in best_by_sid.items() if (so >= -0.015))
      neg_items = sorted((max(-so, math.sqrt(dv2) * 0.85) if (so <= 0.0) else 0.0, sid) for sid, (dv2, so) in best_by_sid.items() if (so <= 0.015))
      rp = 0.0
      for i_p, (val_p, sid_p) in enumerate(pos_items):
        if (val_p <= (start_gap if (i_p == 0) else (rp + chain_gap))):
          sid_mask[qi, sid_p] = True
          rp = max(rp, val_p)
        else:
          break
      rm = 0.0
      for i_m, (val_m, sid_m) in enumerate(neg_items):
        if (val_m <= (start_gap if (i_m == 0) else (rm + chain_gap))):
          sid_mask[qi, sid_m] = True
          rm = max(rm, val_m)
        else:
          break
      reach_p[qi] = rp
      reach_m[qi] = rm
      has_del[qi] = True
    return (reach_p, reach_m, has_del, sid_mask)

  def py_climb_grad3d_rk2(pts_in, grad_flat, r0, J, nx, ny, nz, pbc_x, pbc_y, pbc_z, att_xyz, att_ids, r_trap2, max_steps):
    cur = pts_in.copy()
    assigned = np.full(pts_in.shape[0], -1, dtype=np.int32)
    act = np.arange(pts_in.shape[0], dtype=np.int32)
    s_x, s_y = ny * nz, nz
    s_xy = s_x + s_y
    att_n2 = np.sum(att_xyz * att_xyz, axis=1)[None, :]
    per_x = float(max(1, nx - 1))
    per_y = float(max(1, ny - 1))
    per_z = float(max(1, nz - 1))

    def _ig(p_arr):
      sc = np.dot(p_arr - r0[None, :], J.T)
      u = np.mod(sc[:, 0], per_x) if pbc_x else np.clip(sc[:, 0], 0.0, max(0.0, nx - 1.000001))
      v = np.mod(sc[:, 1], per_y) if pbc_y else np.clip(sc[:, 1], 0.0, max(0.0, ny - 1.000001))
      w = np.mod(sc[:, 2], per_z) if pbc_z else np.clip(sc[:, 2], 0.0, max(0.0, nz - 1.000001))
      i0 = np.clip(np.floor(u).astype(np.int32), 0, max(0, nx - 2))
      j0 = np.clip(np.floor(v).astype(np.int32), 0, max(0, ny - 2))
      k0 = np.clip(np.floor(w).astype(np.int32), 0, max(0, nz - 2))
      base = (i0 * ny + j0) * nz + k0
      tx, ty, tz = (u - i0)[:, None], (v - j0)[:, None], (w - k0)[:, None]
      c00 = grad_flat[base] * (1.0 - tx) + grad_flat[base + s_x] * tx
      c10 = grad_flat[base + s_y] * (1.0 - tx) + grad_flat[base + s_xy] * tx
      c01 = grad_flat[base + 1] * (1.0 - tx) + grad_flat[base + s_x + 1] * tx
      c11 = grad_flat[base + s_y + 1] * (1.0 - tx) + grad_flat[base + s_xy + 1] * tx
      return (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) + (c01 * (1.0 - ty) + c11 * ty) * tz

    for _ in range(max_steps):
      if (act.size == 0):
        break
      c2 = np.sum(cur * cur, axis=1, keepdims=True)
      dm2 = np.maximum(0.0, c2 + att_n2 - 2.0 * np.dot(cur, att_xyz.T))
      bl = np.argmin(dm2, axis=1)
      md2 = dm2[np.arange(act.size), bl]
      hit = (md2 <= r_trap2[bl])
      if np.any(hit):
        assigned[act[hit]] = att_ids[bl[hit]]
        keep = ~hit
        act, cur, md2 = act[keep], cur[keep], md2[keep]
        if (act.size == 0):
          break
      ds = np.minimum(0.24, np.maximum(0.035, 0.38 * np.sqrt(md2)))
      g1 = _ig(cur)
      u1 = g1 / np.maximum(np.linalg.norm(g1, axis=1, keepdims=True), 1e-30)
      g2 = _ig(cur + (0.5 * ds)[:, None] * u1)
      u2 = g2 / np.maximum(np.linalg.norm(g2, axis=1, keepdims=True), 1e-30)
      cur = cur + ds[:, None] * u2
    if (act.size > 0):
      c2 = np.sum(cur * cur, axis=1, keepdims=True)
      dm2 = np.maximum(0.0, c2 + att_n2 - 2.0 * np.dot(cur, att_xyz.T))
      assigned[act] = att_ids[np.argmin(dm2, axis=1)]
    return assigned

  return (py_build_tri_grid, py_closest_on_tris, py_deleted_stack_reach, py_climb_grad3d_rk2)


def _barycentric_interp_on_tris(pts, tri_V, tri_F, *vert_arrays):
  A = tri_V[tri_F[:, 0]]
  B = tri_V[tri_F[:, 1]]
  C = tri_V[tri_F[:, 2]]
  e0 = B - A
  e1 = C - A
  vp = pts - A
  d00 = np.sum(e0 * e0, axis=1)
  d01 = np.sum(e0 * e1, axis=1)
  d11 = np.sum(e1 * e1, axis=1)
  d20 = np.sum(vp * e0, axis=1)
  d21 = np.sum(vp * e1, axis=1)
  denom = np.maximum(d00 * d11 - d01 * d01, 1e-24)
  w1 = np.clip((d11 * d20 - d01 * d21) / denom, 0.0, 1.0)
  w2 = np.clip((d00 * d21 - d01 * d20) / denom, 0.0, 1.0)
  s12 = w1 + w2
  over = (s12 > 1.0)
  if np.any(over):
    w1[over] /= s12[over]
    w2[over] /= s12[over]
  w0 = 1.0 - w1 - w2
  outs = []
  for arr in vert_arrays:
    if (arr.ndim == 1):
      outs.append(w0 * arr[tri_F[:, 0]] + w1 * arr[tri_F[:, 1]] + w2 * arr[tri_F[:, 2]])
    else:
      outs.append(w0[:, None] * arr[tri_F[:, 0]] + w1[:, None] * arr[tri_F[:, 1]] + w2[:, None] * arr[tri_F[:, 2]])
  return outs


def _mesh_edge_arrays(F, n_verts):
  all_e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
  lo = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
  hi = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
  stride = int(max(n_verts, 1) + 1)
  uk = np.unique(lo * stride + hi)
  eu = (uk // stride).astype(np.int32)
  ev = (uk % stride).astype(np.int32)
  deg = np.zeros(n_verts, dtype=np.float64)
  np.add.at(deg, eu, 1.0)
  np.add.at(deg, ev, 1.0)
  return (eu, ev, deg)


def _gentle_seam_relax(V_all, vn_all, start_idx, seam_edges, check_tris, n_iters=3, alpha=0.35):
  if (V_all.shape[0] <= start_idx) or (not seam_edges):
    return
  adj = {}
  for u, v in seam_edges:
    if (u >= start_idx) and (v >= start_idx) and (u != v):
      adj.setdefault(u, set()).add(v)
      adj.setdefault(v, set()).add(u)
  deg2 = np.array([k for k, nbrs in adj.items() if (len(nbrs) == 2)], dtype=np.int32)
  if (deg2.size == 0):
    return
  nbr0 = np.array([min(adj[int(k)]) for k in deg2], dtype=np.int32)
  nbr1 = np.array([max(adj[int(k)]) for k in deg2], dtype=np.int32)

  ct_arr = np.asarray(check_tris, dtype=np.int32) if (len(check_tris) > 0) else np.zeros((0, 3), dtype=np.int32)
  inc_map = {int(k): [] for k in deg2}
  if (ct_arr.shape[0] > 0):
    ref_fn = np.cross(V_all[ct_arr[:, 1]] - V_all[ct_arr[:, 0]], V_all[ct_arr[:, 2]] - V_all[ct_arr[:, 0]])
    ref_fl = np.linalg.norm(ref_fn, axis=1, keepdims=True)
    ref_fn = np.where(ref_fl > 1e-12, ref_fn / np.maximum(ref_fl, 1e-30), vn_all[ct_arr[:, 0]])
    for ti in range(ct_arr.shape[0]):
      for c in (0, 1, 2):
        vid = int(ct_arr[ti, c])
        if (vid in inc_map):
          inc_map[vid].append(ti)

  for _ in range(n_iters):
    mid = 0.5 * (V_all[nbr0] + V_all[nbr1])
    dp = mid - V_all[deg2]
    n_d = vn_all[deg2]
    dp_tan = dp - np.sum(dp * n_d, axis=1, keepdims=True) * n_d
    old_pos = V_all[deg2].copy()
    V_all[deg2] = old_pos + alpha * dp_tan
    if (ct_arr.shape[0] > 0):
      bad_v = []
      for loc_i, vid in enumerate(deg2):
        t_list = inc_map[int(vid)]
        if (not t_list):
          continue
        ts = ct_arr[t_list]
        fn_new = np.cross(V_all[ts[:, 1]] - V_all[ts[:, 0]], V_all[ts[:, 2]] - V_all[ts[:, 0]])
        fl_new = np.linalg.norm(fn_new, axis=1)
        if np.any(fl_new <= 1e-10) or np.any(np.sum((fn_new / np.maximum(fl_new[:, None], 1e-30)) * ref_fn[t_list], axis=1) < 0.35):
          bad_v.append(loc_i)
      if bad_v:
        bi_arr = np.array(bad_v, dtype=np.int32)
        V_all[deg2[bi_arr]] = old_pos[bi_arr]


def _surviving_sheet_clearance(q_pts, q_norms, rp, rm, exclude_ts_id,
                               sv_V, sv_F, sv_fn, sv_own,
                               origin, inv_cell, nx, ny, nz, cell_offsets, cell_tris,
                               max_rad, cos_min=0.68):
  nq = q_pts.shape[0]
  surv_p = np.full(nq, 1e9, dtype=np.float64)
  surv_m = np.full(nq, 1e9, dtype=np.float64)
  if (nq == 0) or (sv_F.shape[0] == 0):
    return (surv_p, surv_m)
  max_d2 = max_rad * max_rad
  ijk = np.floor((q_pts - origin[None, :]) * inv_cell).astype(np.int32)
  in_b = (
    (ijk[:, 0] >= 0) & (ijk[:, 0] < nx)
    & (ijk[:, 1] >= 0) & (ijk[:, 1] < ny)
    & (ijk[:, 2] >= 0) & (ijk[:, 2] < nz)
  )
  for qi in np.flatnonzero(in_b):
    cid = (int(ijk[qi, 0]) * ny + int(ijk[qi, 1])) * nz + int(ijk[qi, 2])
    st, en = int(cell_offsets[cid]), int(cell_offsets[cid + 1])
    if (st == en):
      continue
    tis = cell_tris[st:en]
    nq_v = q_norms[qi]
    mask = (sv_own[tis] != exclude_ts_id) & (np.abs(np.dot(sv_fn[tis], nq_v)) >= cos_min)
    tis = tis[mask]
    if (tis.size == 0):
      continue
    d2, Q = _np_pt_tri_dist2_batch(q_pts[qi], sv_V[sv_F[tis, 0]], sv_V[sv_F[tis, 1]], sv_V[sv_F[tis, 2]])
    s_off = np.dot(Q - q_pts[qi][None, :], nq_v)
    ok = (d2 < max_d2) & ((s_off * s_off) >= 0.50 * d2)
    if (not np.any(ok)):
      continue
    so_ok = s_off[ok]
    p_m = (so_ok > (float(rp[qi]) + 0.002))
    if np.any(p_m):
      surv_p[qi] = float(np.min(so_ok[p_m]))
    m_m = ((-so_ok) > (float(rm[qi]) + 0.002))
    if np.any(m_m):
      surv_m[qi] = float(np.min(-so_ok[m_m]))
  return (surv_p, surv_m)


def _merge_coinciding_ias_surfaces(field, cps, surfaces, rho_3d=None, box_spec=None,
                                   eps_coinc=None, accuracy='Medium', progress_fn=None, interrupt_fn=None):
  n_sheets = len(surfaces)
  if (n_sheets == 0):
    return []
  if (n_sheets == 1):
    s0 = dict(surfaces[0])
    bi0 = int(s0['bcp_idx'])
    conn0 = cps[bi0].get('connected_cps', ())
    s0['bcp_indices'] = (bi0,)
    s0['att_indices'] = (min(int(conn0[0]), int(conn0[1])), max(int(conn0[0]), int(conn0[1]))) if (len(conn0) >= 2) else tuple(int(c) for c in conn0)
    s0['bcp_rho'] = float(cps[bi0]['rho'])
    if ('normals' not in s0) or (s0['normals'] is None):
      s0['normals'] = _compute_mesh_vertex_normals(s0['vertices'], s0['triangles'])
    return [s0]

  if (eps_coinc is None):
    acc = get_accuracy_params(accuracy)
    eps_coinc = float(acc.get('ias_merge_eps', 0.022))
    if (field is not None) and (not field.is_analytical):
      eps_coinc = max(eps_coinc, 0.028)
  eps_coinc = max(float(eps_coinc), 1e-4)

  _emit_progress(progress_fn, 'Merging coincident basin boundaries ...', 96)
  fn_build_grid, fn_closest, fn_stack_reach, fn_climb_g3d = _get_ias_merge_backends()
  any_pbc_m, pbc_m, _, _, _, _, _ = _field_pbc_info(field, box_spec=box_spec)
  if all(pbc_m):
    out_3d = []
    for surf in surfaces:
      s_c = dict(surf)
      bi_c = int(s_c['bcp_idx'])
      conn_c = cps[bi_c].get('connected_cps', ())
      s_c['bcp_indices'] = (bi_c,)
      s_c['att_indices'] = (
        (min(int(conn_c[0]), int(conn_c[1])), max(int(conn_c[0]), int(conn_c[1])))
        if (len(conn_c) >= 2) else tuple(int(c) for c in conn_c)
      )
      s_c['bcp_rho'] = float(cps[bi_c]['rho'])
      if ('normals' not in s_c) or (s_c['normals'] is None):
        s_c['normals'] = _compute_mesh_vertex_normals(s_c['vertices'], s_c['triangles'])
      out_3d.append(s_c)
    return out_3d

  order = sorted(range(n_sheets), key=lambda i: (-float(cps[surfaces[i]['bcp_idx']]['rho']), i))
  all_v_min = np.min([np.min(s['vertices'], axis=0) for s in surfaces], axis=0) - 0.5
  all_v_max = np.max([np.max(s['vertices'], axis=0) for s in surfaces], axis=0) + 0.5
  cell_h = 0.48
  inv_cell = 1.0 / cell_h
  gnx = max(1, int(math.ceil((all_v_max[0] - all_v_min[0]) * inv_cell)) + 1)
  gny = max(1, int(math.ceil((all_v_max[1] - all_v_min[1]) * inv_cell)) + 1)
  gnz = max(1, int(math.ceil((all_v_max[2] - all_v_min[2]) * inv_cell)) + 1)

  rcp_pts_raw = np.array([c['xyz'] for c in cps if (c['type'] == 'RCP')], dtype=np.float64) if any(c['type'] == 'RCP' for c in cps) else None
  ccp_pts_raw = np.array([c['xyz'] for c in cps if (c['type'] == 'CCP')], dtype=np.float64) if any(c['type'] == 'CCP' for c in cps) else None
  if any_pbc_m:
    rcp_pts = _expand_periodic_targets(rcp_pts_raw, field=field, max_shell=1, box_spec=box_spec)[0] if (rcp_pts_raw is not None) else None
    ccp_pts = _expand_periodic_targets(ccp_pts_raw, field=field, max_shell=1, box_spec=box_spec)[0] if (ccp_pts_raw is not None) else None
    shifts_m, _ = _periodic_image_shifts(field, max_shell=1, box_spec=box_spec)
  else:
    rcp_pts = rcp_pts_raw
    ccp_pts = ccp_pts_raw
    shifts_m = None

  # Step 1: Smooth inductive master-sheet geometric deduplication + flush Y-junction snapping
  seen_V_blocks, seen_F_blocks, seen_fn_blocks, seen_master_blocks = [], [], [], []
  seen_v_off = 0
  surv_V_blocks, surv_F_blocks, surv_fn_blocks, surv_master_blocks, surv_ra_blocks = [], [], [], [], []
  surv_v_off = 0
  del_V_blocks, del_F_blocks, del_fn_blocks, del_sid_blocks, del_master_blocks = [], [], [], [], []
  del_v_off = 0

  trimmed_sheets = []
  search_rad = max(eps_coinc * 4.2, 0.12)
  snap_rad = max(3.5 * eps_coinc, 0.10)

  for s_idx in order:
    if (interrupt_fn is not None) and interrupt_fn():
      return surfaces
    surf = surfaces[s_idx]
    bi = int(surf['bcp_idx'])
    bcp_pt = cps[bi]['xyz']
    V_raw = surf['vertices']
    F_raw = surf['triangles']
    V = V_raw.copy()
    F = F_raw.copy()
    ra = surf['rho'].copy()
    vnorms = surf['normals'].copy() if (('normals' in surf) and (surf['normals'] is not None)) else _compute_mesh_vertex_normals(V, F)

    fn_raw0 = np.cross(V_raw[F_raw[:, 1]] - V_raw[F_raw[:, 0]], V_raw[F_raw[:, 2]] - V_raw[F_raw[:, 0]])
    fn_l0 = np.linalg.norm(fn_raw0, axis=1)
    ok_raw0 = (fn_l0 > 1e-10)
    F_raw_ok = F_raw[ok_raw0]
    fn_raw_ok = fn_raw0[ok_raw0] / fn_l0[ok_raw0, None]
    raw_tri_master = np.full(F_raw_ok.shape[0], -1, dtype=np.int32)

    if seen_F_blocks:
      sn_V = np.vstack(seen_V_blocks)
      sn_F = np.vstack(seen_F_blocks)
      sn_fn = np.vstack(seen_fn_blocks)
      sn_own = np.concatenate(seen_master_blocks)
      sn_offs, sn_ctris = fn_build_grid(sn_V, sn_F, search_rad, all_v_min, inv_cell, gnx, gny, gnz)

      dists, _, hit_t = fn_closest(
        V, vnorms, -1, sn_V, sn_F, sn_fn, sn_own,
        all_v_min, inv_cell, gnx, gny, gnz, sn_offs, sn_ctris, search_rad, 0.74
      )
      if any_pbc_m and (shifts_m is not None):
        bcp_imgs = bcp_pt[None, :] + shifts_m
        prot_v = (np.min(np.linalg.norm(V[:, None, :] - bcp_imgs[None, :, :], axis=2), axis=1) < 0.24)
      else:
        bcp_imgs = None
        prot_v = (np.linalg.norm(V - bcp_pt[None, :], axis=1) < 0.24)
      if (rcp_pts is not None):
        prot_v |= (np.min(np.linalg.norm(V[:, None, :] - rcp_pts[None, :, :], axis=2), axis=1) < 0.16)
      if (ccp_pts is not None):
        prot_v |= (np.min(np.linalg.norm(V[:, None, :] - ccp_pts[None, :, :], axis=2), axis=1) < 0.22)
      dists_cap = np.where(prot_v, search_rad, np.minimum(dists, search_rad))
      deep_coinc = (~prot_v) & (dists <= 0.35 * eps_coinc)

      if np.any(dists_cap <= eps_coinc * 1.5):
        eu, ev, deg = _mesh_edge_arrays(F, V.shape[0])
        valid_d = (deg > 0.0)
        upd_d = valid_d & (~prot_v)
        for _ in range(2):
          acc_d = np.zeros_like(dists_cap)
          np.add.at(acc_d, eu, dists_cap[ev])
          np.add.at(acc_d, ev, dists_cap[eu])
          dists_cap[upd_d] = 0.62 * dists_cap[upd_d] + 0.38 * (acc_d[upd_d] / deg[upd_d])
          if np.any(deep_coinc):
            dists_cap[deep_coinc] = np.minimum(dists_cap[deep_coinc], 0.55 * eps_coinc)

      coinc0 = (dists_cap <= eps_coinc) & (~prot_v)
      cnt0 = (~coinc0[F[:, 0]]).astype(np.int32) + (~coinc0[F[:, 1]]).astype(np.int32) + (~coinc0[F[:, 2]]).astype(np.int32)
      full_idx = np.flatnonzero(cnt0 == 3)
      if (full_idx.size > 0):
        F_chk = F[full_idx]
        fn_chk = np.cross(V[F_chk[:, 1]] - V[F_chk[:, 0]], V[F_chk[:, 2]] - V[F_chk[:, 0]])
        fn_cl = np.maximum(np.linalg.norm(fn_chk, axis=1, keepdims=True), 1e-30)
        c_pts = np.mean(V[F_chk], axis=1)
        c_d, _, c_ht = fn_closest(
          c_pts, fn_chk / fn_cl, -1, sn_V, sn_F, sn_fn, sn_own,
          all_v_min, inv_cell, gnx, gny, gnz, sn_offs, sn_ctris, 0.85 * eps_coinc, 0.74
        )
        if any_pbc_m and (bcp_imgs is not None):
          c_prot = (np.min(np.linalg.norm(c_pts[:, None, :] - bcp_imgs[None, :, :], axis=2), axis=1) < 0.24)
        else:
          c_prot = (np.linalg.norm(c_pts - bcp_pt[None, :], axis=1) < 0.24)
        if (rcp_pts is not None):
          c_prot |= (np.min(np.linalg.norm(c_pts[:, None, :] - rcp_pts[None, :, :], axis=2), axis=1) < 0.16)
        if (ccp_pts is not None):
          c_prot |= (np.min(np.linalg.norm(c_pts[:, None, :] - ccp_pts[None, :, :], axis=2), axis=1) < 0.22)
        bad_mask = (c_d <= 0.85 * eps_coinc) & (~c_prot)
        if np.any(bad_mask):
          bad_full = F_chk[bad_mask]
          bad_ht = c_ht[bad_mask]
          min_c = np.argmin(dists_cap[bad_full], axis=1)
          v_mark = bad_full[np.arange(bad_full.shape[0]), min_c]
          ok_vm = ~prot_v[v_mark]
          v_mark = v_mark[ok_vm]
          if (v_mark.size > 0):
            dists_cap[v_mark] = np.minimum(dists_cap[v_mark], 0.92 * eps_coinc)
            hit_t[v_mark] = np.where(hit_t[v_mark] >= 0, hit_t[v_mark], bad_ht[ok_vm])

      coinc_v = (dists_cap <= eps_coinc) & (~prot_v)
      if np.any(coinc_v) and np.any(~coinc_v):
        kv0 = ~coinc_v
        k_adj = {}
        for a0, a1, a2 in F:
          u0, u1, u2 = int(a0), int(a1), int(a2)
          if kv0[u0] and kv0[u1]:
            k_adj.setdefault(u0, []).append(u1)
            k_adj.setdefault(u1, []).append(u0)
          if kv0[u1] and kv0[u2]:
            k_adj.setdefault(u1, []).append(u2)
            k_adj.setdefault(u2, []).append(u1)
          if kv0[u2] and kv0[u0]:
            k_adj.setdefault(u2, []).append(u0)
            k_adj.setdefault(u0, []).append(u2)
        vis_k = np.zeros(V.shape[0], dtype=np.bool_)
        for sv in np.flatnonzero(kv0):
          sv_i = int(sv)
          if vis_k[sv_i]:
            continue
          comp_k = [sv_i]
          vis_k[sv_i] = True
          has_p = bool(prot_v[sv_i])
          qh = 0
          while qh < len(comp_k):
            cv = comp_k[qh]
            qh += 1
            for wv in k_adj.get(cv, ()):
              if not vis_k[wv]:
                vis_k[wv] = True
                if prot_v[wv]:
                  has_p = True
                comp_k.append(wv)
          if (not has_p) and (len(comp_k) < 25):
            ck_arr = np.array(comp_k, dtype=np.int32)
            ok_ht = ck_arr[hit_t[ck_arr] >= 0]
            if (ok_ht.size > 0):
              ref_ht = int(hit_t[ok_ht[int(np.argmin(dists[ok_ht]))]])
              coinc_v[ck_arr] = True
              dists_cap[ck_arr] = np.minimum(dists_cap[ck_arr], 0.95 * eps_coinc)
              hit_t[ck_arr] = np.where(hit_t[ck_arr] >= 0, hit_t[ck_arr], ref_ht)

      if np.any(coinc_v):
        c_valid = coinc_v[F_raw_ok] & (hit_t[F_raw_ok] >= 0)
        tri_has_coinc = np.any(c_valid, axis=1)
        if np.any(tri_has_coinc):
          f_sub = F_raw_ok[tri_has_coinc]
          d_sub = np.where(c_valid[tri_has_coinc], dists[f_sub], 1e30)
          best_c = np.argmin(d_sub, axis=1)
          best_v = f_sub[np.arange(f_sub.shape[0]), best_c]
          raw_tri_master[tri_has_coinc] = sn_own[hit_t[best_v]]

      keep_v = ~coinc_v
      if (not np.any(keep_v)):
        valid_rm = (raw_tri_master >= 0)
        if np.any(valid_rm):
          del_V_blocks.append(V_raw)
          del_F_blocks.append(F_raw_ok[valid_rm] + del_v_off)
          del_fn_blocks.append(fn_raw_ok[valid_rm])
          del_sid_blocks.append(np.full(int(np.sum(valid_rm)), s_idx, dtype=np.int32))
          del_master_blocks.append(raw_tri_master[valid_rm].copy())
          del_v_off += V_raw.shape[0]
          seen_V_blocks.append(V_raw)
          seen_F_blocks.append(F_raw_ok[valid_rm] + seen_v_off)
          seen_fn_blocks.append(fn_raw_ok[valid_rm])
          seen_master_blocks.append(raw_tri_master[valid_rm])
          seen_v_off += V_raw.shape[0]
        continue

      if (not np.all(keep_v)):
        cnt = keep_v[F[:, 0]].astype(np.int32) + keep_v[F[:, 1]].astype(np.int32) + keep_v[F[:, 2]].astype(np.int32)
        F_full = F[cnt == 3]
        F_del_full = F[cnt == 0]
        mixed = np.flatnonzero((cnt == 1) | (cnt == 2))
        edge_map = {}
        new_V, new_ra, new_norm, extra_F, seam_edges = [], [], [], [], []
        del_extra_F, del_extra_vref = [], []
        n_orig = V.shape[0]
        for ti in mixed:
          i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
          for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            if (keep_v[u] != keep_v[v]):
              key = (u, v) if (u < v) else (v, u)
              if (key not in edge_map):
                edge_map[key] = n_orig + len(new_V)
                du_c = float(dists_cap[u])
                dv_c = float(dists_cap[v])
                if keep_v[u]:
                  t_c = float(np.clip((du_c - eps_coinc) / max(abs(du_c - dv_c), 1e-12), 0.03, 0.97))
                else:
                  t_c = float(np.clip((eps_coinc - du_c) / max(abs(dv_c - du_c), 1e-12), 0.03, 0.97))
                new_V.append((1.0 - t_c) * V[u] + t_c * V[v])
                new_ra.append((1.0 - t_c) * ra[u] + t_c * ra[v])
                nm_uv = (1.0 - t_c) * vnorms[u] + t_c * vnorms[v]
                new_norm.append(nm_uv / max(float(np.linalg.norm(nm_uv)), 1e-30))
          if (int(cnt[ti]) == 1):
            u, v, w = (i0, i1, i2) if keep_v[i0] else ((i1, i2, i0) if keep_v[i1] else (i2, i0, i1))
            c1 = edge_map[(u, v) if (u < v) else (v, u)]
            c2 = edge_map[(u, w) if (u < w) else (w, u)]
            extra_F.append((u, c1, c2))
            seam_edges.append((c1, c2))
            v_ref = v if ((hit_t[v] >= 0) and ((hit_t[w] < 0) or (dists[v] <= dists[w]))) else w
            del_extra_F.append((c1, v, w))
            del_extra_vref.append(v_ref)
            del_extra_F.append((c1, w, c2))
            del_extra_vref.append(v_ref)
          else:
            u, v, w = (i0, i1, i2) if (not keep_v[i2]) else ((i1, i2, i0) if (not keep_v[i0]) else (i2, i0, i1))
            c_vw = edge_map[(v, w) if (v < w) else (w, v)]
            c_uw = edge_map[(u, w) if (u < w) else (w, u)]
            extra_F.append((u, v, c_vw))
            extra_F.append((u, c_vw, c_uw))
            seam_edges.append((c_vw, c_uw))
            del_extra_F.append((c_uw, c_vw, w))
            del_extra_vref.append(w)
        if new_V:
          V = np.vstack([V, np.array(new_V, dtype=np.float64)])
          vnorms = np.vstack([vnorms, np.array(new_norm, dtype=np.float64)])
          ra = np.concatenate([ra, np.array(new_ra, dtype=np.float64)])
          _gentle_seam_relax(V, vnorms, n_orig, seam_edges, extra_F, n_iters=4, alpha=0.38)
          if surv_F_blocks:
            sv_V = np.vstack(surv_V_blocks)
            sv_F = np.vstack(surv_F_blocks)
            sv_fn = np.vstack(surv_fn_blocks)
            sv_own = np.concatenate(surv_master_blocks)
            sv_ra = np.concatenate(surv_ra_blocks)
            sv_offs, sv_ctris = fn_build_grid(sv_V, sv_F, snap_rad, all_v_min, inv_cell, gnx, gny, gnz)
            _, cut_projs, cut_ht = fn_closest(
              V[n_orig:], vnorms[n_orig:], -1, sv_V, sv_F, sv_fn, sv_own,
              all_v_min, inv_cell, gnx, gny, gnz, sv_offs, sv_ctris, snap_rad, 0.65
            )
            ok_p = (cut_ht >= 0)
            if np.any(ok_p):
              V[n_orig:][ok_p] = cut_projs[ok_p]
              interp_ra, = _barycentric_interp_on_tris(cut_projs[ok_p], sv_V, sv_F[cut_ht[ok_p]], sv_ra)
              ra[n_orig:][ok_p] = np.maximum(interp_ra, 1e-30)

        # Record strictly the discarded triangles/sub-triangles (terminating flush at the snapped Y-junction seam)
        del_parts_f, del_parts_m = [], []
        if (F_del_full.shape[0] > 0):
          ht_df = hit_t[F_del_full]
          d_df = np.where(ht_df >= 0, dists[F_del_full], 1e30)
          bc_df = np.argmin(d_df, axis=1)
          bv_df = F_del_full[np.arange(F_del_full.shape[0]), bc_df]
          ok_df = (hit_t[bv_df] >= 0)
          if np.any(ok_df):
            del_parts_f.append(F_del_full[ok_df])
            del_parts_m.append(sn_own[hit_t[bv_df[ok_df]]])
        if del_extra_F:
          de_f = np.array(del_extra_F, dtype=np.int32)
          de_vr = np.array(del_extra_vref, dtype=np.int32)
          ok_de = (hit_t[de_vr] >= 0)
          if np.any(ok_de):
            del_parts_f.append(de_f[ok_de])
            del_parts_m.append(sn_own[hit_t[de_vr[ok_de]]])
        if del_parts_f:
          F_disc = np.vstack(del_parts_f)
          M_disc = np.concatenate(del_parts_m)
          fn_d = np.cross(V[F_disc[:, 1]] - V[F_disc[:, 0]], V[F_disc[:, 2]] - V[F_disc[:, 0]])
          fl_d = np.linalg.norm(fn_d, axis=1)
          ok_fd = (fl_d > 1e-10)
          if np.any(ok_fd):
            used_d = np.unique(F_disc[ok_fd].ravel())
            rm_d = np.empty(V.shape[0], dtype=np.int32)
            rm_d[used_d] = np.arange(used_d.size, dtype=np.int32)
            del_V_blocks.append(V[used_d])
            del_F_blocks.append(rm_d[F_disc[ok_fd]] + del_v_off)
            del_fn_blocks.append(fn_d[ok_fd] / fl_d[ok_fd, None])
            del_sid_blocks.append(np.full(int(np.sum(ok_fd)), s_idx, dtype=np.int32))
            del_master_blocks.append(M_disc[ok_fd].astype(np.int32))
            del_v_off += used_d.size

        parts_f = []
        if (F_full.shape[0] > 0):
          parts_f.append(F_full)
        if extra_F:
          parts_f.append(np.array(extra_F, dtype=np.int32))
        F = np.vstack(parts_f) if parts_f else np.zeros((0, 3), dtype=np.int32)

    fn_cur = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) if (F.shape[0] > 0) else np.zeros((0, 3))
    fn_len = np.linalg.norm(fn_cur, axis=1) if (F.shape[0] > 0) else np.zeros(0)
    good_f = (fn_len > 1e-10)
    F = F[good_f]
    if (F.shape[0] == 0):
      valid_rm = (raw_tri_master >= 0)
      if np.any(valid_rm):
        seen_V_blocks.append(V_raw)
        seen_F_blocks.append(F_raw_ok[valid_rm] + seen_v_off)
        seen_fn_blocks.append(fn_raw_ok[valid_rm])
        seen_master_blocks.append(raw_tri_master[valid_rm])
        seen_v_off += V_raw.shape[0]
      continue

    # Compact V, ra to active triangles
    used_k = np.unique(F.ravel())
    if (used_k.size < V.shape[0]):
      rm_k = np.empty(V.shape[0], dtype=np.int32)
      rm_k[used_k] = np.arange(used_k.size, dtype=np.int32)
      V = V[used_k]
      ra = ra[used_k]
      F = rm_k[F]
    fn_unit = fn_cur[good_f] / fn_len[good_f, None]
    vnorms = _compute_mesh_vertex_normals(V, F)

    ts_id = len(trimmed_sheets)
    trimmed_sheets.append({
      'raw_sid': s_idx,
      'bcp_idx': bi,
      'vertices': V,
      'normals': vnorms,
      'triangles': F,
      'rho': ra,
    })

    raw_tri_master[raw_tri_master < 0] = ts_id
    seen_V_blocks.append(V_raw)
    seen_F_blocks.append(F_raw_ok + seen_v_off)
    seen_fn_blocks.append(fn_raw_ok)
    seen_master_blocks.append(raw_tri_master)
    seen_v_off += V_raw.shape[0]

    surv_V_blocks.append(V)
    surv_F_blocks.append(F + surv_v_off)
    surv_fn_blocks.append(fn_unit)
    surv_master_blocks.append(np.full(F.shape[0], ts_id, dtype=np.int32))
    surv_ra_blocks.append(ra)
    surv_v_off += V.shape[0]

  # Step 2: Per-master-sheet stack-aware flanking-basin classification
  sheet_va_vb = {}
  sheet_sid_masks = {}
  sheet_has_del = {}
  if del_F_blocks and (not (interrupt_fn and interrupt_fn())):
    d_V = np.vstack(del_V_blocks)
    d_F = np.vstack(del_F_blocks)
    d_fn = np.vstack(del_fn_blocks)
    d_sid = np.concatenate(del_sid_blocks)
    d_master = np.concatenate(del_master_blocks)
    max_stack_rad = max(6.0 * eps_coinc, 0.22)
    start_gap = max(1.75 * eps_coinc, 0.032)
    chain_gap = max(2.10 * eps_coinc, 0.040)

    att_ids_base = np.array([i for i, c in enumerate(cps) if c['type'] in ('NCP', 'NNA')], dtype=np.int32)
    if (att_ids_base.size >= 2) or (any_pbc_m and (att_ids_base.size >= 1)):
      att_xyz_base = np.array([cps[i]['xyz'] for i in att_ids_base], dtype=np.float64)
      bcp_xyz_base = np.array([c['xyz'] for c in cps if (c['type'] == 'BCP')], dtype=np.float64)
      if any_pbc_m and (bcp_xyz_base.shape[0] > 0):
        bcp_xyz, _ = _expand_periodic_targets(bcp_xyz_base, field=field, max_shell=1, box_spec=box_spec)
      else:
        bcp_xyz = bcp_xyz_base
      r_trap_base = (
        np.clip(0.45 * np.min(np.linalg.norm(att_xyz_base[:, None, :] - bcp_xyz[None, :, :], axis=2), axis=1), 0.16, 0.36)
        if (bcp_xyz.shape[0] > 0) else np.full(att_xyz_base.shape[0], 0.25, dtype=np.float64)
      )
      if any_pbc_m:
        att_xyz, att_ids, r_trap = _expand_periodic_targets(
          att_xyz_base, att_ids_base, extras=r_trap_base, field=field, max_shell=1, box_spec=box_spec
        )
      else:
        att_xyz, att_ids, r_trap = (att_xyz_base, att_ids_base, r_trap_base)
      r_trap2 = r_trap * r_trap
      has_g3d = (rho_3d is not None) and (box_spec is not None)
      grad_flat = _build_4th_order_grad_flat(rho_3d, box_spec['J'], pbc=pbc_m) if has_g3d else None
      rho_shape = rho_3d.shape if has_g3d else None
      n_an_adapt = 62 if has_g3d else 68

      def _hybrid_climb(pts_q):
        pts0 = np.asarray(pts_q, dtype=np.float64).reshape(-1, 3)
        nq = pts0.shape[0]
        if (nq == 0):
          return np.full(0, -1, dtype=np.int32)
        cur = pts0.copy()
        assigned = np.full(nq, -1, dtype=np.int32)
        active = np.arange(nq, dtype=np.int32)
        for st_i in range(n_an_adapt):
          if (active.size == 0) or (interrupt_fn and interrupt_fn()):
            break
          d_mat = np.linalg.norm(cur[:, None, :] - att_xyz[None, :, :], axis=2)
          bl = np.argmin(d_mat, axis=1)
          min_d = d_mat[np.arange(active.size), bl]
          hit = (min_d <= r_trap[bl])
          if np.any(hit):
            assigned[active[hit]] = att_ids[bl[hit]]
            keep = ~hit
            active, cur, min_d = active[keep], cur[keep], min_d[keep]
            if (active.size == 0):
              break
          if (st_i < 8):
            ds_cap = 0.055
          elif (st_i < 22):
            ds_cap = 0.140
          else:
            ds_cap = 0.240
          ds = np.minimum(ds_cap, np.maximum(0.022, 0.35 * min_d))
          _, g1 = field.evaluate(cur, need_hess=False)
          u1 = g1 / np.maximum(np.linalg.norm(g1, axis=1, keepdims=True), 1e-30)
          if (st_i < 26):
            _, g2 = field.evaluate(cur + (0.5 * ds)[:, None] * u1, need_hess=False)
            u2 = g2 / np.maximum(np.linalg.norm(g2, axis=1, keepdims=True), 1e-30)
            cur = cur + ds[:, None] * u2
          else:
            cur = cur + ds[:, None] * u1
        if (active.size > 0):
          if has_g3d:
            assigned[active] = fn_climb_g3d(
              cur, grad_flat, box_spec['r0'], box_spec['J'],
              rho_shape[0], rho_shape[1], rho_shape[2],
              bool(pbc_m[0]), bool(pbc_m[1]), bool(pbc_m[2]),
              att_xyz, att_ids, r_trap2, 65
            )
          else:
            d_mat = np.linalg.norm(cur[:, None, :] - att_xyz[None, :, :], axis=2)
            assigned[active] = att_ids[np.argmin(d_mat, axis=1)]
        return assigned

      delta_clear = max(0.010, min(0.028, 0.65 * eps_coinc))
      surv_rad = max_stack_rad + 2.5 * delta_clear
      if surv_F_blocks:
        sv_V_s2 = np.vstack(surv_V_blocks)
        sv_F_s2 = np.vstack(surv_F_blocks)
        sv_fn_s2 = np.vstack(surv_fn_blocks)
        sv_own_s2 = np.concatenate(surv_master_blocks)
        sv_offs_s2, sv_ctris_s2 = fn_build_grid(sv_V_s2, sv_F_s2, surv_rad, all_v_min, inv_cell, gnx, gny, gnz)
      else:
        sv_V_s2 = sv_F_s2 = sv_fn_s2 = sv_own_s2 = sv_offs_s2 = sv_ctris_s2 = None

      raw_cand_entries = []
      total_cand_v = 0

      for si, ts in enumerate(trimmed_sheets):
        m_sel = (d_master == si)
        if (not np.any(m_sel)):
          continue
        d_F_si = d_F[m_sel]
        d_fn_si = d_fn[m_sel]
        d_sid_si = d_sid[m_sel]
        d_offs_si, d_ctris_si = fn_build_grid(d_V, d_F_si, max_stack_rad, all_v_min, inv_cell, gnx, gny, gnz)

        V, F, vn = ts['vertices'], ts['triangles'], ts['normals']
        used_mask = np.zeros(V.shape[0], dtype=np.bool_)
        used_mask[F.ravel()] = True
        used_idx = np.flatnonzero(used_mask)
        rp_u, rm_u, has_del_u, smask_u = fn_stack_reach(
          V[used_idx], vn[used_idx], int(ts['raw_sid']), n_sheets,
          d_V, d_F_si, d_fn_si, d_sid_si,
          all_v_min, inv_cell, gnx, gny, gnz, d_offs_si, d_ctris_si,
          max_stack_rad, start_gap, chain_gap, 0.72
        )
        if np.any(smask_u):
          sm_full = np.zeros((V.shape[0], n_sheets), dtype=np.bool_)
          sm_full[used_idx] = smask_u
          sheet_sid_masks[si] = sm_full

        d_bcp = np.linalg.norm(V[used_idx] - cps[ts['bcp_idx']]['xyz'][None, :], axis=1)
        sel_m = has_del_u & (d_bcp >= 0.25)
        if (ccp_pts is not None):
          sel_m &= (np.min(np.linalg.norm(V[used_idx][:, None, :] - ccp_pts[None, :, :], axis=2), axis=1) >= 0.22)
        if (not np.any(sel_m)):
          continue

        hd_full = np.zeros(V.shape[0], dtype=np.bool_)
        hd_full[used_idx[sel_m]] = True
        sheet_has_del[si] = hd_full

        rp_full = np.zeros(V.shape[0], dtype=np.float64)
        rm_full = np.zeros(V.shape[0], dtype=np.float64)
        rp_full[used_idx] = rp_u
        rm_full[used_idx] = rm_u
        cand_v = used_idx[sel_m]

        off_p_full = rp_full + delta_clear
        off_m_full = rm_full + delta_clear
        if (sv_F_s2 is not None) and (cand_v.size > 0):
          rp_c = rp_full[cand_v]
          rm_c = rm_full[cand_v]
          surv_p, surv_m = _surviving_sheet_clearance(
            V[cand_v], vn[cand_v], rp_c, rm_c, si,
            sv_V_s2, sv_F_s2, sv_fn_s2, sv_own_s2,
            all_v_min, inv_cell, gnx, gny, gnz, sv_offs_s2, sv_ctris_s2, surv_rad, 0.68
          )
          off_p_full[cand_v] = np.where(
            surv_p < (rp_c + 1.6 * delta_clear),
            np.maximum(rp_c + 0.0025, 0.5 * (rp_c + surv_p)),
            rp_c + delta_clear,
          )
          off_m_full[cand_v] = np.where(
            surv_m < (rm_c + 1.6 * delta_clear),
            np.maximum(rm_c + 0.0025, 0.5 * (rm_c + surv_m)),
            rm_c + delta_clear,
          )

        total_cand_v += int(cand_v.size)
        raw_cand_entries.append((si, vn, off_p_full, off_m_full, cand_v))

      use_direct = (total_cand_v <= 4500)
      coarse_h = 0.16
      sheet_probe_info = {}
      coarse_pts_list = []
      coarse_slices = []

      for si, vn, off_p_full, off_m_full, cand_v in raw_cand_entries:
        V = trimmed_sheets[si]['vertices']
        if use_direct:
          seed_v = cand_v
          inv_bucket = np.arange(cand_v.size, dtype=np.int32)
        else:
          b_ijk = np.floor((V[cand_v] - all_v_min[None, :]) / coarse_h).astype(np.int64)
          b_key = (b_ijk[:, 0] * 1048576) + (b_ijk[:, 1] * 1024) + b_ijk[:, 2]
          _, first_pos, inv_bucket = np.unique(b_key, return_index=True, return_inverse=True)
          seed_v = cand_v[first_pos]

        i0_p = sum(x.shape[0] for x in coarse_pts_list)
        coarse_pts_list.append(V[seed_v] + off_p_full[seed_v, None] * vn[seed_v])
        coarse_pts_list.append(V[seed_v] - off_m_full[seed_v, None] * vn[seed_v])
        sheet_probe_info[si] = (vn, off_p_full, off_m_full, cand_v, seed_v, inv_bucket)
        coarse_slices.append((si, i0_p, seed_v.size))

      if coarse_pts_list and (not (interrupt_fn and interrupt_fn())):
        att_c = _hybrid_climb(np.vstack(coarse_pts_list))
        fine_pts_list = []
        fine_slices = []
        for si, i0_p, n_sv in coarse_slices:
          ts = trimmed_sheets[si]
          bi = ts['bcp_idx']
          conn = cps[bi].get('connected_cps', ())
          def_a = min(int(conn[0]), int(conn[1])) if (len(conn) >= 2) else -1
          def_b = max(int(conn[0]), int(conn[1])) if (len(conn) >= 2) else -1
          if (def_a < 0):
            continue
          V, F = ts['vertices'], ts['triangles']
          vn, off_p_full, off_m_full, cand_v, seed_v, inv_bucket = sheet_probe_info[si]
          ap_s = att_c[i0_p:i0_p + n_sv]
          am_s = att_c[i0_p + n_sv:i0_p + 2 * n_sv]
          plo_s = np.minimum(ap_s, am_s)
          phi_s = np.maximum(ap_s, am_s)
          ok_s = (plo_s >= 0) & (plo_s != phi_s)
          s_va = np.where(ok_s, plo_s, def_a)
          s_vb = np.where(ok_s, phi_s, def_b)

          va = np.full(V.shape[0], def_a, dtype=np.int32)
          vb = np.full(V.shape[0], def_b, dtype=np.int32)
          va[cand_v] = s_va[inv_bucket]
          vb[cand_v] = s_vb[inv_bucket]

          if (not use_direct):
            cand_mask = np.zeros(V.shape[0], dtype=np.bool_)
            cand_mask[cand_v] = True
            pk = va.astype(np.int64) * 100000 + vb.astype(np.int64)
            t_mixed = ~((pk[F[:, 0]] == pk[F[:, 1]]) & (pk[F[:, 1]] == pk[F[:, 2]]))
            ref_mask = np.zeros(V.shape[0], dtype=np.bool_)
            if np.any(t_mixed):
              ref_mask[F[t_mixed].ravel()] = True
              for _ in range(2):
                hit_f = ref_mask[F[:, 0]] | ref_mask[F[:, 1]] | ref_mask[F[:, 2]]
                ref_mask[F[hit_f].ravel()] = True
            bad_seed_mask = (~ok_s)[inv_bucket]
            if np.any(bad_seed_mask):
              ref_mask[cand_v[bad_seed_mask]] = True
            ref_mask &= cand_mask
            already_done = np.zeros(V.shape[0], dtype=np.bool_)
            already_done[seed_v[ok_s]] = True
            ref_v = np.flatnonzero(ref_mask & (~already_done))
            if (ref_v.size > 0):
              i0_f = sum(x.shape[0] for x in fine_pts_list)
              fine_pts_list.append(V[ref_v] + off_p_full[ref_v, None] * vn[ref_v])
              fine_pts_list.append(V[ref_v] - off_m_full[ref_v, None] * vn[ref_v])
              fine_slices.append((si, ref_v, i0_f, ref_v.size))
          sheet_va_vb[si] = (va, vb, seed_v[~ok_s])

        if fine_pts_list and (not (interrupt_fn and interrupt_fn())):
          att_f = _hybrid_climb(np.vstack(fine_pts_list))
          for si, ref_v, i0_f, n_rv in fine_slices:
            va, vb, bad_sv = sheet_va_vb[si]
            ap_f = att_f[i0_f:i0_f + n_rv]
            am_f = att_f[i0_f + n_rv:i0_f + 2 * n_rv]
            plo_f = np.minimum(ap_f, am_f)
            phi_f = np.maximum(ap_f, am_f)
            ok_f = (plo_f >= 0) & (plo_f != phi_f)
            va[ref_v[ok_f]] = plo_f[ok_f]
            vb[ref_v[ok_f]] = phi_f[ok_f]
            deg_all = np.concatenate([bad_sv, ref_v[~ok_f]]) if (bad_sv.size > 0) else ref_v[~ok_f]
            sheet_va_vb[si] = (va, vb, deg_all)

  if (interrupt_fn is not None) and interrupt_fn():
    return surfaces

  # Step 3: Sequential binary harmonic 0.5-level-set splitting (eliminates multi-label triple-junction cusps)
  raw_bcp_ids = np.array([int(s['bcp_idx']) for s in surfaces], dtype=np.int32)
  final_surfaces = []

  def _subpatch_bcps(bi_own, sm_arr, orig_used_idx):
    if (sm_arr is None) or (orig_used_idx.size == 0):
      return (bi_own,)
    min_cnt = max(3, int(math.ceil(0.32 * float(orig_used_idx.size))))
    hit_sids = np.flatnonzero(np.sum(sm_arr[orig_used_idx], axis=0) >= min_cnt)
    if (hit_sids.size == 0):
      return (bi_own,)
    b_set = {bi_own}
    for s_hit in hit_sids:
      b_set.add(int(raw_bcp_ids[int(s_hit)]))
    return tuple(sorted(b_set))

  for si, ts in enumerate(trimmed_sheets):
    bi = int(ts['bcp_idx'])
    bcp_rho = float(cps[bi]['rho'])
    conn = cps[bi].get('connected_cps', ())
    def_a = min(int(conn[0]), int(conn[1])) if (len(conn) >= 2) else -1
    def_b = max(int(conn[0]), int(conn[1])) if (len(conn) >= 2) else -1
    V, vn, F, ra = ts['vertices'], ts['normals'], ts['triangles'], ts['rho']
    sm_arr = sheet_sid_masks.get(si)

    if (si not in sheet_va_vb) or (def_a < 0):
      used0 = np.unique(F.ravel())
      final_surfaces.append({
        'bcp_idx': bi,
        'bcp_indices': _subpatch_bcps(bi, sm_arr, used0),
        'att_indices': (def_a, def_b) if (def_a >= 0) else tuple(int(c) for c in conn),
        'bcp_rho': bcp_rho,
        'merge_eps': eps_coinc,
        'vertices': V,
        'normals': vn,
        'triangles': F,
        'rho': ra,
      })
      continue

    va, vb, deg_v = sheet_va_vb[si]
    def_pk = int(def_a) * 100000 + int(def_b)
    pair_key = va.astype(np.int64) * 100000 + vb.astype(np.int64)
    adj = {}
    for i0, i1, i2 in F:
      u0, u1, u2 = int(i0), int(i1), int(i2)
      adj.setdefault(u0, []).extend((u1, u2))
      adj.setdefault(u1, []).extend((u0, u2))
      adj.setdefault(u2, []).extend((u0, u1))
    if (deg_v.size > 0):
      deg_set = set(int(x) for x in deg_v)
      for _ in range(3):
        resolved = []
        for x in list(deg_set):
          cs = [int(pair_key[w]) for w in adj.get(x, ()) if (w not in deg_set)]
          if cs:
            pair_key[x] = max(set(cs), key=cs.count)
            resolved.append(x)
        for x in resolved:
          deg_set.discard(x)

    # Absorb tiny isolated grazing vertex islands (<14 vertices) into their dominant adjacent label before diffusion
    visited_v = set()
    for start_v in adj:
      if start_v in visited_v:
        continue
      pk0 = int(pair_key[start_v])
      comp_v = [start_v]
      visited_v.add(start_v)
      qi = 0
      border_pks = []
      while qi < len(comp_v):
        cv = comp_v[qi]
        qi += 1
        for w in adj.get(cv, ()):
          pkw = int(pair_key[w])
          if pkw == pk0:
            if w not in visited_v:
              visited_v.add(w)
              comp_v.append(w)
          else:
            border_pks.append(pkw)
      if border_pks:
        is_detached_def = (
          (pk0 == def_pk)
          and (float(np.min(np.linalg.norm(V[np.array(comp_v, dtype=np.int32)] - cps[bi]['xyz'][None, :], axis=1))) > 0.60)
        )
        if is_detached_def or ((pk0 != def_pk) and (len(comp_v) < 14)):
          best_pk = max(set(border_pks), key=border_pks.count)
          for cv in comp_v:
            pair_key[cv] = best_pk

    used_verts = np.unique(F.ravel())
    uniq_keys = np.unique(pair_key[used_verts])
    if (uniq_keys.size == 1):
      k0 = int(uniq_keys[0])
      final_surfaces.append({
        'bcp_idx': bi,
        'bcp_indices': _subpatch_bcps(bi, sm_arr, used_verts),
        'att_indices': (int(k0 // 100000), int(k0 % 100000)),
        'bcp_rho': bcp_rho,
        'merge_eps': eps_coinc,
        'vertices': V,
        'normals': vn,
        'triangles': F,
        'rho': ra,
      })
      continue

    fn_m = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fl_m = np.linalg.norm(fn_m, axis=1)
    ok_mf = (fl_m > 1e-10)
    if np.any(ok_mf):
      F_mok = F[ok_mf]
      fn_mok = fn_m[ok_mf] / fl_m[ok_mf, None]
      m_offs, m_ctris = fn_build_grid(V, F_mok, 0.25, all_v_min, inv_cell, gnx, gny, gnz)
      m_dummy_own = np.zeros(F_mok.shape[0], dtype=np.int32)
    else:
      F_mok = fn_mok = m_offs = m_ctris = m_dummy_own = None

    other_pks = sorted(
      (int(k) for k in uniq_keys if int(k) != def_pk),
      key=lambda k: (-float(np.mean(ra[used_verts[pair_key[used_verts] == k]])), k),
    )
    ordered_pks = ([def_pk] if (def_pk in set(int(k) for k in uniq_keys)) else []) + other_pks

    cur_V, cur_vn, cur_ra, cur_F = V, vn, ra, F
    cur_pk = pair_key.copy()
    cur_orig = np.arange(V.shape[0], dtype=np.int32)
    bcp_xyz_si = cps[bi]['xyz']
    subpatches_by_pk = {}

    def _record_subpatch(pk_val, V_s, vn_s, ra_s, F_s, orig_s):
      if (F_s.shape[0] == 0):
        return
      u_s = np.unique(F_s.ravel())
      rm_s = np.empty(V_s.shape[0], dtype=np.int32)
      rm_s[u_s] = np.arange(u_s.size, dtype=np.int32)
      orig_u = orig_s[u_s]
      orig_u = orig_u[orig_u >= 0]
      if (pk_val not in subpatches_by_pk):
        subpatches_by_pk[pk_val] = (V_s[u_s], vn_s[u_s], ra_s[u_s], rm_s[F_s], orig_u)
      else:
        pV, pvn, pra, pF, porig = subpatches_by_pk[pk_val]
        off_p = pV.shape[0]
        subpatches_by_pk[pk_val] = (
          np.vstack([pV, V_s[u_s]]),
          np.vstack([pvn, vn_s[u_s]]),
          np.concatenate([pra, ra_s[u_s]]),
          np.vstack([pF, rm_s[F_s] + off_p]),
          np.unique(np.concatenate([porig, orig_u])),
        )

    for target_pk in ordered_pks[:-1]:
      if (cur_F.shape[0] == 0):
        break
      u_cur = np.unique(cur_F.ravel())
      fg_raw = (cur_pk == target_pk)
      if (not np.any(fg_raw[u_cur])):
        continue
      if np.all(fg_raw[u_cur]):
        _record_subpatch(target_pk, cur_V, cur_vn, cur_ra, cur_F, cur_orig)
        cur_F = np.zeros((0, 3), dtype=np.int32)
        break

      n_vc = cur_V.shape[0]
      u_sc = np.zeros(n_vc, dtype=np.float64)
      u_sc[u_cur] = fg_raw[u_cur].astype(np.float64)
      eu, ev, _ = _mesh_edge_arrays(cur_F, n_vc)
      elen = np.maximum(np.linalg.norm(cur_V[eu] - cur_V[ev], axis=1), 0.04)
      ew = 1.0 / elen
      wdeg = np.zeros(n_vc, dtype=np.float64)
      np.add.at(wdeg, eu, ew)
      np.add.at(wdeg, ev, ew)
      valid_w = (wdeg > 0.0)
      inv_wdeg = np.where(valid_w, 1.0 / np.maximum(wdeg, 1e-30), 0.0)
      if (target_pk == def_pk):
        upd_m = valid_w & (np.linalg.norm(cur_V - bcp_xyz_si[None, :], axis=1) >= 0.25)
      else:
        upd_m = valid_w

      for _ in range(7):
        acc_u = np.zeros_like(u_sc)
        np.add.at(acc_u, eu, ew * u_sc[ev])
        np.add.at(acc_u, ev, ew * u_sc[eu])
        u_sc[upd_m] = 0.45 * u_sc[upd_m] + 0.55 * (acc_u[upd_m] * inv_wdeg[upd_m])

      fg_s = (u_sc >= 0.5)
      if (not np.any(fg_s[u_cur])):
        continue
      if np.all(fg_s[u_cur]):
        _record_subpatch(target_pk, cur_V, cur_vn, cur_ra, cur_F, cur_orig)
        cur_F = np.zeros((0, 3), dtype=np.int32)
        break

      # Ensure every ~fg_s vertex carries a valid remainder label != target_pk via BFS on cur_F
      rem_pk = cur_pk.copy()
      need_relabel = (~fg_s) & (rem_pk == target_pk)
      if np.any(need_relabel[u_cur]):
        c_adj = {}
        for u_e, v_e in zip(eu, ev):
          ui, vi = int(u_e), int(v_e)
          c_adj.setdefault(ui, []).append(vi)
          c_adj.setdefault(vi, []).append(ui)
        bfs_q = [int(v_i) for v_i in u_cur if (rem_pk[v_i] != target_pk)]
        q_head = 0
        while q_head < len(bfs_q):
          src_v = bfs_q[q_head]
          q_head += 1
          src_k = int(rem_pk[src_v])
          for nb_v in c_adj.get(src_v, ()):
            if rem_pk[nb_v] == target_pk:
              rem_pk[nb_v] = src_k
              bfs_q.append(nb_v)

      ecnt_c = {}
      for i0, i1, i2 in cur_F:
        a0, a1, a2 = int(i0), int(i1), int(i2)
        for u_e, v_e in ((a0, a1), (a1, a2), (a2, a0)):
          ek = (u_e, v_e) if (u_e < v_e) else (v_e, u_e)
          ecnt_c[ek] = ecnt_c.get(ek, 0) + 1
      bnd_edges = {ek for ek, c_e in ecnt_c.items() if (c_e == 1)}

      cnt_fg = fg_s[cur_F[:, 0]].astype(np.int32) + fg_s[cur_F[:, 1]].astype(np.int32) + fg_s[cur_F[:, 2]].astype(np.int32)
      F_fg_list = [cur_F[cnt_fg == 3]] if np.any(cnt_fg == 3) else []
      F_bg_list = [cur_F[cnt_fg == 0]] if np.any(cnt_fg == 0) else []
      mixed_t = np.flatnonzero((cnt_fg == 1) | (cnt_fg == 2))

      edge_mid = {}
      ex_V, ex_vn, ex_ra, ex_pk, ex_bnd = [], [], [], [], []
      seam_edges, all_cut_tris, ex_fg_tris, ex_bg_tris = [], [], [], []

      def _cut_bin_edge(u_e, w_e):
        ek = (u_e, w_e) if (u_e < w_e) else (w_e, u_e)
        mid_id = edge_mid.get(ek)
        if (mid_id is None):
          mid_id = n_vc + len(ex_V)
          edge_mid[ek] = mid_id
          a, b = ek
          fa = float(u_sc[a] - 0.5)
          fb = float(u_sc[b] - 0.5)
          t_ab = float(np.clip(fa / max(fa - fb, 1e-12), 0.03, 0.97)) if (fa * fb < 0.0) else 0.5
          ex_V.append((1.0 - t_ab) * cur_V[a] + t_ab * cur_V[b])
          nm = (1.0 - t_ab) * cur_vn[a] + t_ab * cur_vn[b]
          ex_vn.append(nm / max(float(np.linalg.norm(nm)), 1e-30))
          ex_ra.append((1.0 - t_ab) * cur_ra[a] + t_ab * cur_ra[b])
          bg_end = b if fg_s[a] else a
          pk_c = int(rem_pk[bg_end]) if (int(rem_pk[bg_end]) != target_pk) else int(ordered_pks[-1])
          ex_pk.append(pk_c)
          ex_bnd.append(ek in bnd_edges)
        return mid_id

      for ti in mixed_t:
        i0, i1, i2 = int(cur_F[ti, 0]), int(cur_F[ti, 1]), int(cur_F[ti, 2])
        if (int(cnt_fg[ti]) == 1):
          u, v, w = (i0, i1, i2) if fg_s[i0] else ((i1, i2, i0) if fg_s[i1] else (i2, i0, i1))
          c_uv, c_uw = _cut_bin_edge(u, v), _cut_bin_edge(u, w)
          t_fg = (u, c_uv, c_uw)
          t_bg1, t_bg2 = (c_uv, v, w), (c_uv, w, c_uw)
          ex_fg_tris.append(t_fg)
          ex_bg_tris.extend((t_bg1, t_bg2))
          all_cut_tris.extend((t_fg, t_bg1, t_bg2))
          seam_edges.append((c_uv, c_uw))
        else:
          u, v, w = (i0, i1, i2) if (not fg_s[i2]) else ((i1, i2, i0) if (not fg_s[i0]) else (i2, i0, i1))
          c_vw, c_uw = _cut_bin_edge(v, w), _cut_bin_edge(u, w)
          t_fg1, t_fg2 = (u, v, c_vw), (u, c_vw, c_uw)
          t_bg = (c_uw, c_vw, w)
          ex_fg_tris.extend((t_fg1, t_fg2))
          ex_bg_tris.append(t_bg)
          all_cut_tris.extend((t_fg1, t_fg2, t_bg))
          seam_edges.append((c_vw, c_uw))

      if ex_V:
        V_ext = np.vstack([cur_V, np.array(ex_V, dtype=np.float64)])
        vn_ext = np.vstack([cur_vn, np.array(ex_vn, dtype=np.float64)])
        ra_ext = np.concatenate([cur_ra, np.array(ex_ra, dtype=np.float64)])
        pk_ext = np.concatenate([rem_pk, np.array(ex_pk, dtype=np.int64)])
        orig_ext = np.concatenate([cur_orig, np.full(len(ex_V), -1, dtype=np.int32)])
        _gentle_seam_relax(V_ext, vn_ext, n_vc, seam_edges, all_cut_tris, n_iters=8, alpha=0.25)
        int_cut = np.flatnonzero(~np.array(ex_bnd, dtype=np.bool_))
        if (F_mok is not None) and (int_cut.size > 0):
          q_idx = n_vc + int_cut
          _, m_projs, m_ht = fn_closest(
            V_ext[q_idx], vn_ext[q_idx], -1, V, F_mok, fn_mok, m_dummy_own,
            all_v_min, inv_cell, gnx, gny, gnz, m_offs, m_ctris, 0.25, 0.70
          )
          ok_mp = (m_ht >= 0)
          if np.any(ok_mp):
            hit_q = q_idx[ok_mp]
            V_ext[hit_q] = m_projs[ok_mp]
            i_ra, i_vn = _barycentric_interp_on_tris(m_projs[ok_mp], V, F_mok[m_ht[ok_mp]], ra, vn)
            ra_ext[hit_q] = np.maximum(i_ra, 1e-30)
            n_len = np.maximum(np.linalg.norm(i_vn, axis=1, keepdims=True), 1e-30)
            vn_ext[hit_q] = i_vn / n_len
      else:
        V_ext, vn_ext, ra_ext, pk_ext, orig_ext = cur_V, cur_vn, cur_ra, rem_pk, cur_orig

      if ex_fg_tris:
        F_fg_list.append(np.array(ex_fg_tris, dtype=np.int32))
      if ex_bg_tris:
        F_bg_list.append(np.array(ex_bg_tris, dtype=np.int32))
      F_fg = np.vstack(F_fg_list) if F_fg_list else np.zeros((0, 3), dtype=np.int32)
      F_bg = np.vstack(F_bg_list) if F_bg_list else np.zeros((0, 3), dtype=np.int32)

      _record_subpatch(target_pk, V_ext, vn_ext, ra_ext, F_fg, orig_ext)

      if (F_bg.shape[0] == 0):
        cur_F = F_bg
        break
      u_bg = np.unique(F_bg.ravel())
      rm_bg = np.empty(V_ext.shape[0], dtype=np.int32)
      rm_bg[u_bg] = np.arange(u_bg.size, dtype=np.int32)
      cur_V = V_ext[u_bg]
      cur_vn = vn_ext[u_bg]
      cur_ra = ra_ext[u_bg]
      cur_pk = pk_ext[u_bg]
      cur_orig = orig_ext[u_bg]
      cur_F = rm_bg[F_bg]

    if (cur_F.shape[0] > 0):
      _record_subpatch(int(ordered_pks[-1]), cur_V, cur_vn, cur_ra, cur_F, cur_orig)

    for pk in sorted(subpatches_by_pk.keys()):
      if (pk < 0):
        continue
      sV, svn, sra, sF, sorig = subpatches_by_pk[pk]
      if (sF.shape[0] == 0):
        continue
      final_surfaces.append({
        'bcp_idx': bi,
        'bcp_indices': _subpatch_bcps(bi, sm_arr, sorig),
        'att_indices': (int(pk // 100000), int(pk % 100000)),
        'bcp_rho': bcp_rho,
        'merge_eps': eps_coinc,
        'vertices': sV,
        'normals': svn,
        'triangles': sF,
        'rho': sra,
      })

  return final_surfaces


def _lebedev_26_rule():
  a = 1.0 / math.sqrt(2.0)
  b = 1.0 / math.sqrt(3.0)
  w1 = 4.0 * math.pi * (1.0 / 21.0)
  w2 = 4.0 * math.pi * (4.0 / 105.0)
  w3 = 4.0 * math.pi * (27.0 / 840.0)
  pts = []
  wts = []
  for sg in (-1.0, 1.0):
    pts.extend([[sg, 0.0, 0.0], [0.0, sg, 0.0], [0.0, 0.0, sg]])
    wts.extend([w1, w1, w1])
  for s1 in (-a, a):
    for s2 in (-a, a):
      pts.extend([[s1, s2, 0.0], [s1, 0.0, s2], [0.0, s1, s2]])
      wts.extend([w2, w2, w2])
  for s1 in (-b, b):
    for s2 in (-b, b):
      for s3 in (-b, b):
        pts.append([s1, s2, s3])
        wts.append(w3)
  return (np.array(pts, dtype=np.float64), np.array(wts, dtype=np.float64))


_LEB26_U, _LEB26_W = _lebedev_26_rule()
_GL28_X, _GL28_W = np.polynomial.legendre.leggauss(28)


def build_electron_quadrature(field, rho_3d, box_spec, interrupt_fn=None):
  if (rho_3d is None) or (box_spec is None):
    return None
  rho_arr = np.asarray(rho_3d, dtype=np.float64)
  nx, ny, nz = rho_arr.shape
  dV = abs(float(np.linalg.det(box_spec['A'])))
  wx = np.ones(nx, dtype=np.float64)
  wy = np.ones(ny, dtype=np.float64)
  wz = np.ones(nz, dtype=np.float64)
  if (nx > 1):
    wx[0] = wx[-1] = 0.5
  if (ny > 1):
    wy[0] = wy[-1] = 0.5
  if (nz > 1):
    wz[0] = wz[-1] = 0.5
  W_grid = (wx[:, None, None] * wy[None, :, None] * wz[None, None, :] * dV).ravel()
  rho_flat = np.maximum(rho_arr.ravel(), 0.0)

  nuc_centers = [c['xyz'] for c in (field.centers or []) if int(c.get('Z', 0)) >= 1] if (field is not None) else []
  if (field is None) or (not field.is_analytical) or (not nuc_centers):
    return {
      'tilde_w_rho': W_grid * rho_flat,
      'rho_flat': rho_flat,
      'sph_w_rho': np.zeros(0, dtype=np.float64),
      'sph_rho': np.zeros(0, dtype=np.float64),
      'sph_c_idx': np.zeros(0, dtype=np.int32),
      'c_xyz': np.zeros((0, 3), dtype=np.float64),
      'c_R': np.zeros(0, dtype=np.float64),
    }

  c_xyz = np.array(nuc_centers, dtype=np.float64)
  nc = c_xyz.shape[0]
  if (nc > 1):
    dmat = np.linalg.norm(c_xyz[:, None, :] - c_xyz[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    R_c = np.minimum(1.25, 0.48 * np.min(dmat, axis=1))
  else:
    R_c = np.full(1, 1.25, dtype=np.float64)

  # Grid coordinates r = r0 + i*A[:,0] + j*A[:,1] + k*A[:,2] via local index sub-boxes
  r0 = box_spec['r0']
  A = box_spec['A']
  J_grid = box_spec['J'] if ('J' in box_spec) else np.linalg.inv(A)
  j_norms = np.linalg.norm(J_grid, axis=1)

  u_rad = 0.5 * (_GL28_X + 1.0)
  w_sum_3d = np.zeros((nx, ny, nz), dtype=np.float64)
  sp_list = []
  sw_list = []
  sc_list = []

  for ic in range(nc):
    rc = float(R_c[ic])
    if (rc <= 1e-4):
      continue
    rc2 = rc * rc
    uc = np.dot(J_grid, c_xyz[ic] - r0)
    hw = np.ceil(j_norms * rc).astype(np.int32) + 1
    i0, i1 = max(0, int(math.floor(uc[0])) - int(hw[0])), min(nx, int(math.ceil(uc[0])) + int(hw[0]) + 1)
    j0, j1 = max(0, int(math.floor(uc[1])) - int(hw[1])), min(ny, int(math.ceil(uc[1])) + int(hw[1]) + 1)
    k0, k1 = max(0, int(math.floor(uc[2])) - int(hw[2])), min(nz, int(math.ceil(uc[2])) + int(hw[2]) + 1)
    if (i0 < i1) and (j0 < j1) and (k0 < k1):
      g_sub = r0[None, None, None, :] + (
        np.arange(i0, i1, dtype=np.float64)[:, None, None, None] * A[:, 0][None, None, None, :]
        + np.arange(j0, j1, dtype=np.float64)[None, :, None, None] * A[:, 1][None, None, None, :]
        + np.arange(k0, k1, dtype=np.float64)[None, None, :, None] * A[:, 2][None, None, None, :]
      )
      r2 = np.sum((g_sub - c_xyz[ic][None, None, None, :]) ** 2, axis=3)
      m = (r2 < rc2)
      if np.any(m):
        u2 = r2[m] / rc2
        sub_w = w_sum_3d[i0:i1, j0:j1, k0:k1]
        sub_w[m] += (1.0 - u2 * u2) ** 4

    rn = rc * (u_rad * u_rad)
    rw = rc * u_rad * _GL28_W
    wc = (1.0 - (rn / rc) ** 4) ** 4
    sp = c_xyz[ic][None, None, :] + rn[:, None, None] * _LEB26_U[None, :, :]
    sw = (rw * (rn * rn) * wc)[:, None] * _LEB26_W[None, :]
    sp_pts = sp.reshape(-1, 3)
    sp_list.append(sp_pts)
    sw_list.append(sw.ravel())
    sc_list.append(np.full(sp_pts.shape[0], ic, dtype=np.int32))

  w_sum = w_sum_3d.ravel()

  if sp_list:
    sph_pts = np.vstack(sp_list)
    sph_w = np.concatenate(sw_list)
    sph_c_idx = np.concatenate(sc_list)
    sph_rho = np.maximum(
      field.evaluate_rho_only(sph_pts, interrupt=(interrupt_fn() if interrupt_fn else False)),
      0.0
    )
  else:
    sph_w = np.zeros(0, dtype=np.float64)
    sph_rho = np.zeros(0, dtype=np.float64)
    sph_c_idx = np.zeros(0, dtype=np.int32)

  tilde_w = W_grid * np.maximum(0.0, 1.0 - w_sum)
  tilde_w_rho = tilde_w * rho_flat
  sph_w_rho = sph_w * sph_rho
  return {
    'tilde_w_rho': tilde_w_rho,
    'rho_flat': rho_flat,
    'sph_w_rho': sph_w_rho,
    'sph_rho': sph_rho,
    'sph_c_idx': sph_c_idx,
    'c_xyz': c_xyz,
    'c_R': R_c,
    'total_int': float(np.sum(tilde_w_rho) + np.sum(sph_w_rho)),
  }


def integrate_isosurface_electrons(quad_data, isovalue):
  if (quad_data is None):
    return None
  iso = float(isovalue)
  if (iso <= 0.0) and ('total_int' in quad_data):
    return float(quad_data['total_int'])
  e_grid = float(np.sum(quad_data['tilde_w_rho'][quad_data['rho_flat'] >= iso]))
  if (quad_data['sph_rho'].size > 0):
    e_sph = float(np.sum(quad_data['sph_w_rho'][quad_data['sph_rho'] >= iso]))
  else:
    e_sph = 0.0
  return e_grid + e_sph


def partition_grid_basins(field, rho_3d, box_spec, cps, quad_data=None, progress_fn=None, interrupt_fn=None):
  if (rho_3d is None) or (box_spec is None) or (not cps):
    return (None, {})
  att_ids = np.array([i for i, cp in enumerate(cps) if cp['type'] in ('NCP', 'NNA')], dtype=np.int32)
  nx, ny, nz = rho_3d.shape
  if (att_ids.size == 0):
    return (np.full((nx, ny, nz), -1, dtype=np.int32), {})
  if (att_ids.size == 1):
    only_id = int(att_ids[0])
    ga = np.full((nx, ny, nz), only_id, dtype=np.int32)
    b_map = {}
    if (quad_data is not None):
      b_map[only_id] = float(np.sum(quad_data['tilde_w_rho']) + np.sum(quad_data['sph_w_rho']))
    return (ga, b_map)

  _emit_progress(progress_fn, 'Partitioning atomic basins: 1/{0} ...'.format(att_ids.size))
  any_pbc_p, pbc_p, _, _, _, ushape_p, _ = _field_pbc_info(field, box_spec=box_spec)
  rho_orig_shape = (nx, ny, nz)
  if any_pbc_p:
    ux = int(ushape_p[0]) if pbc_p[0] else nx
    uy = int(ushape_p[1]) if pbc_p[1] else ny
    uz = int(ushape_p[2]) if pbc_p[2] else nz
    rho_work = rho_3d[:ux, :uy, :uz]
    nx, ny, nz = (ux, uy, uz)
  else:
    rho_work = rho_3d

  att_xyz_base = np.array([cps[i]['xyz'] for i in att_ids], dtype=np.float64)
  bcp_xyz_base = np.array([cp['xyz'] for cp in cps if cp['type'] == 'BCP'], dtype=np.float64)
  if any_pbc_p and (bcp_xyz_base.shape[0] > 0):
    bcp_xyz, _ = _expand_periodic_targets(bcp_xyz_base, field=field, max_shell=1, box_spec=box_spec)
  else:
    bcp_xyz = bcp_xyz_base
  if (bcp_xyz.shape[0] > 0):
    d_bcp = np.min(np.linalg.norm(att_xyz_base[:, None, :] - bcp_xyz[None, :, :], axis=2), axis=1)
  else:
    dm_aa = np.linalg.norm(att_xyz_base[:, None, :] - att_xyz_base[None, :, :], axis=2)
    np.fill_diagonal(dm_aa, np.inf)
    d_bcp = 0.45 * np.min(dm_aa, axis=1)
  r_trap_base = np.maximum(0.38, 0.82 * d_bcp)
  if any_pbc_p:
    att_xyz, att_ids_exp, r_trap = _expand_periodic_targets(
      att_xyz_base, att_ids, extras=r_trap_base, field=field, max_shell=1, box_spec=box_spec
    )
    _, _, d_bcp_exp = _expand_periodic_targets(
      att_xyz_base, att_ids, extras=d_bcp, field=field, max_shell=1, box_spec=box_spec
    )
  else:
    att_xyz, att_ids_exp, r_trap, d_bcp_exp = (att_xyz_base, att_ids, r_trap_base, d_bcp)

  r0 = box_spec['r0']
  A = box_spec['A']
  J_grid = box_spec['J']
  ntot = nx * ny * nz

  # Pin grid points strictly inside each attractor's BCP-bounded trap ball in index bounding boxes
  pinned_3d = np.full((nx, ny, nz), -1, dtype=np.int32)
  j_norms = np.linalg.norm(J_grid, axis=1)
  pinned_d2 = {}
  for loc_a in range(att_ids_exp.size):
    aid = int(att_ids_exp[loc_a])
    ac = att_xyz[loc_a]
    rt = float(r_trap[loc_a])
    rt2 = rt * rt
    uc = np.dot(J_grid, ac - r0)
    hw = np.ceil(j_norms * rt).astype(np.int32) + 1
    i0, i1 = max(0, int(math.floor(uc[0])) - int(hw[0])), min(nx, int(math.ceil(uc[0])) + int(hw[0]) + 1)
    j0, j1 = max(0, int(math.floor(uc[1])) - int(hw[1])), min(ny, int(math.ceil(uc[1])) + int(hw[1]) + 1)
    k0, k1 = max(0, int(math.floor(uc[2])) - int(hw[2])), min(nz, int(math.ceil(uc[2])) + int(hw[2]) + 1)
    found_any = False
    if (i0 < i1) and (j0 < j1) and (k0 < k1):
      si, sj, sk = np.meshgrid(
        np.arange(i0, i1, dtype=np.float64),
        np.arange(j0, j1, dtype=np.float64),
        np.arange(k0, k1, dtype=np.float64),
        indexing='ij',
      )
      sub_xyz = r0[None, :] + np.dot(np.column_stack([si.ravel(), sj.ravel(), sk.ravel()]), A.T)
      d2 = np.sum((sub_xyz - ac[None, :]) ** 2, axis=1).reshape(i1 - i0, j1 - j0, k1 - k0)
      mi, mj, mk = np.nonzero(d2 <= rt2)
      for idx_m in range(mi.size):
        gi, gj, gk = i0 + int(mi[idx_m]), j0 + int(mj[idx_m]), k0 + int(mk[idx_m])
        key_g = (gi, gj, gk)
        dv = float(d2[mi[idx_m], mj[idx_m], mk[idx_m]])
        if (pinned_3d[gi, gj, gk] < 0) or (dv < pinned_d2.get(key_g, np.inf)):
          pinned_3d[gi, gj, gk] = aid
          pinned_d2[key_g] = dv
          found_any = True
    if (loc_a < att_ids.size) and (not found_any) and (not np.any(pinned_3d == aid)):
      uc_w = [float(uc[d]) % float(nx_d) if pbc_p[d] else float(uc[d]) for d, nx_d in enumerate((nx, ny, nz))]
      ci0 = int(np.clip(math.floor(uc_w[0]), 0, nx - 1))
      cj0 = int(np.clip(math.floor(uc_w[1]), 0, ny - 1))
      ck0 = int(np.clip(math.floor(uc_w[2]), 0, nz - 1))
      pinned_3d[ci0, cj0, ck0] = aid

  pinned = pinned_3d.ravel()
  is_pinned_3d = (pinned_3d >= 0)

  best_slope = np.zeros((nx, ny, nz), dtype=np.float64)
  idx_3d = np.arange(ntot, dtype=np.int32).reshape(nx, ny, nz)
  parent = idx_3d.copy()
  for di in (-1, 0, 1):
    for dj in (-1, 0, 1):
      for dk in (-1, 0, 1):
        if (di == 0) and (dj == 0) and (dk == 0):
          continue
        if (abs(di) + abs(dj) + abs(dk) > 2):
          continue
        dist = float(np.linalg.norm(np.dot(A, np.array([di, dj, dk], dtype=np.float64))))
        if (dist <= 1e-12):
          continue
        if any_pbc_p:
          rho_nb = rho_work
          idx_nb = idx_3d
          valid_m = ~is_pinned_3d
          for ax_n, d_step, n_ax in ((0, di, nx), (1, dj, ny), (2, dk, nz)):
            if (d_step == 0):
              continue
            rho_nb = np.roll(rho_nb, -d_step, axis=ax_n)
            idx_nb = np.roll(idx_nb, -d_step, axis=ax_n)
            if (not pbc_p[ax_n]):
              sl_inv = [slice(None), slice(None), slice(None)]
              sl_inv[ax_n] = (n_ax - 1) if (d_step > 0) else 0
              valid_m = valid_m.copy()
              valid_m[tuple(sl_inv)] = False
          slope = (rho_nb - rho_work) / dist
          better = (slope > best_slope) & valid_m
          if np.any(better):
            best_slope[better] = slope[better]
            parent[better] = idx_nb[better]
        else:
          si0, si1 = max(0, -di), nx - max(0, di)
          sj0, sj1 = max(0, -dj), ny - max(0, dj)
          sk0, sk1 = max(0, -dk), nz - max(0, dk)
          ti0, ti1 = si0 + di, si1 + di
          tj0, tj1 = sj0 + dj, sj1 + dj
          tk0, tk1 = sk0 + dk, sk1 + dk
          slope = (rho_work[ti0:ti1, tj0:tj1, tk0:tk1] - rho_work[si0:si1, sj0:sj1, sk0:sk1]) / dist
          cur_best = best_slope[si0:si1, sj0:sj1, sk0:sk1]
          better = (slope > cur_best) & (~is_pinned_3d[si0:si1, sj0:sj1, sk0:sk1])
          if np.any(better):
            cur_best[better] = slope[better]
            parent[si0:si1, sj0:sj1, sk0:sk1][better] = idx_3d[ti0:ti1, tj0:tj1, tk0:tk1][better]

  p_flat = parent.ravel()
  for _ in range(14):
    p_next = p_flat[p_flat]
    if np.array_equal(p_next, p_flat):
      break
    p_flat = p_next

  # Build 4th-order grid gradient for fast continuous RK2 basin-boundary refinement
  grad_flat = _build_4th_order_grad_flat(rho_3d, J_grid, pbc=pbc_p)
  gnx_c, gny_c, gnz_c = rho_orig_shape
  s_x = gny_c * gnz_c
  s_y = gnz_c
  s_xy = s_x + s_y
  att_norm2 = np.sum(att_xyz * att_xyz, axis=1)[None, :]
  r_trap_trace = np.clip(0.45 * d_bcp_exp, 0.14, 0.35)
  r_trap_trace2 = r_trap_trace * r_trap_trace
  min_h_p = max(float(np.min(np.linalg.norm(A, axis=0))), 1e-3)
  n_ref_vox = 3 if (min(nx, ny, nz) <= 45) else 2
  safe_disp2 = max(0.32, (n_ref_vox + 0.5) * min_h_p) ** 2

  def _interp_g3d(pts_q):
    sc = np.dot(pts_q - r0[None, :], J_grid.T)
    u = np.mod(sc[:, 0], float(nx)) if pbc_p[0] else np.clip(sc[:, 0], 0.0, max(0.0, gnx_c - 1.000001))
    v = np.mod(sc[:, 1], float(ny)) if pbc_p[1] else np.clip(sc[:, 1], 0.0, max(0.0, gny_c - 1.000001))
    w = np.mod(sc[:, 2], float(nz)) if pbc_p[2] else np.clip(sc[:, 2], 0.0, max(0.0, gnz_c - 1.000001))
    i0 = np.clip(np.floor(u).astype(np.int32), 0, max(0, gnx_c - 2))
    j0 = np.clip(np.floor(v).astype(np.int32), 0, max(0, gny_c - 2))
    k0 = np.clip(np.floor(w).astype(np.int32), 0, max(0, gnz_c - 2))
    base = (i0 * gny_c + j0) * gnz_c + k0
    tx = (u - i0)[:, None]
    ty = (v - j0)[:, None]
    tz = (w - k0)[:, None]
    c00 = grad_flat[base] * (1.0 - tx) + grad_flat[base + s_x] * tx
    c10 = grad_flat[base + s_y] * (1.0 - tx) + grad_flat[base + s_xy] * tx
    c01 = grad_flat[base + 1] * (1.0 - tx) + grad_flat[base + s_x + 1] * tx
    c11 = grad_flat[base + s_y + 1] * (1.0 - tx) + grad_flat[base + s_xy + 1] * tx
    return (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) + (c01 * (1.0 - ty) + c11 * ty) * tz

  def _trace_on_g3d(pts_w0, safe_mask=None, ga_lookup=None, max_steps=42):
    n_pw = pts_w0.shape[0]
    if (n_pw == 0):
      return np.zeros(0, dtype=np.int32)
    hot_g_fns = _get_qtaim_hot_numba_fns()
    if (hot_g_fns is not None):
      nb_g3d = hot_g_fns['trace_on_g3d']
      pts_c = np.ascontiguousarray(pts_w0, dtype=np.float64)
      r0_c = np.ascontiguousarray(r0, dtype=np.float64)
      J_c = np.ascontiguousarray(J_grid, dtype=np.float64)
      att_c = np.ascontiguousarray(att_xyz, dtype=np.float64)
      ids_c = np.ascontiguousarray(att_ids_exp, dtype=np.int32)
      rt2_c = np.ascontiguousarray(r_trap_trace2, dtype=np.float64)
      has_sf = (safe_mask is not None) and (ga_lookup is not None)
      sm_c = np.ascontiguousarray(safe_mask, dtype=np.bool_) if has_sf else np.empty((0, 0, 0), dtype=np.bool_)
      ga_c = np.ascontiguousarray(ga_lookup, dtype=np.int32) if has_sf else np.empty((0, 0, 0), dtype=np.int32)
      out_ass = np.full(n_pw, -1, dtype=np.int32)
      threads = _config['threads']
      if (n_pw <= 1024) or (threads <= 1):
        nb_g3d(
          pts_c, 0, n_pw, grad_flat, r0_c, J_c,
          int(nx), int(ny), int(nz), int(gnx_c), int(gny_c), int(gnz_c),
          bool(pbc_p[0]), bool(pbc_p[1]), bool(pbc_p[2]),
          att_c, ids_c, rt2_c, bool(has_sf), sm_c, ga_c, float(safe_disp2), int(max_steps), out_ass
        )
      else:
        blk = max(1024, (n_pw + max(1, threads) - 1) // max(1, threads))
        _run_numpy_slices(
          n_pw, threads,
          lambda s0, s1: nb_g3d(
            pts_c, int(s0), int(s1), grad_flat, r0_c, J_c,
            int(nx), int(ny), int(nz), int(gnx_c), int(gny_c), int(gnz_c),
            bool(pbc_p[0]), bool(pbc_p[1]), bool(pbc_p[2]),
            att_c, ids_c, rt2_c, bool(has_sf), sm_c, ga_c, float(safe_disp2), int(max_steps), out_ass
          ),
          interrupt=(bool(interrupt_fn()) if (interrupt_fn is not None) else False),
          blk=blk, use_blas=False
        )
      return out_ass

    cur_w = pts_w0.copy()
    ass_w = np.full(pts_w0.shape[0], -1, dtype=np.int32)
    act_w = np.arange(pts_w0.shape[0], dtype=np.int32)
    for st_i in range(max_steps):
      if (act_w.size == 0) or (interrupt_fn and interrupt_fn()):
        break
      c2 = np.sum(cur_w * cur_w, axis=1, keepdims=True)
      dm2 = np.maximum(0.0, c2 + att_norm2 - 2.0 * np.dot(cur_w, att_xyz.T))
      bl = np.argmin(dm2, axis=1)
      md2 = dm2[np.arange(act_w.size), bl]
      hit = (md2 <= r_trap_trace2[bl])
      done = hit.copy()
      if np.any(hit):
        ass_w[act_w[hit]] = att_ids_exp[bl[hit]]
      if (safe_mask is not None) and (st_i >= 4):
        rem = ~hit
        if np.any(rem):
          disp2 = np.sum((cur_w[rem] - pts_w0[act_w[rem]]) ** 2, axis=1)
          sc = np.dot(cur_w[rem] - r0[None, :], J_grid.T)
          ir = (np.rint(sc[:, 0]).astype(np.int32) % nx) if pbc_p[0] else np.clip(np.rint(sc[:, 0]).astype(np.int32), 0, nx - 1)
          jr = (np.rint(sc[:, 1]).astype(np.int32) % ny) if pbc_p[1] else np.clip(np.rint(sc[:, 1]).astype(np.int32), 0, ny - 1)
          kr = (np.rint(sc[:, 2]).astype(np.int32) % nz) if pbc_p[2] else np.clip(np.rint(sc[:, 2]).astype(np.int32), 0, nz - 1)
          ok_s = (disp2 >= safe_disp2) & safe_mask[ir, jr, kr]
          if np.any(ok_s):
            ri = np.flatnonzero(rem)[ok_s]
            ass_w[act_w[ri]] = ga_lookup[ir[ok_s], jr[ok_s], kr[ok_s]]
            done[ri] = True
      if np.any(done):
        keep = ~done
        act_w = act_w[keep]
        cur_w = cur_w[keep]
        md2 = md2[keep]
        if (act_w.size == 0):
          break
      md = np.sqrt(md2)
      ds_cap = 0.08 if (st_i < 6) else (0.20 if (st_i < 18) else 0.30)
      ds = np.minimum(ds_cap, np.maximum(0.03, 0.38 * md))
      g1 = _interp_g3d(cur_w)
      u1 = g1 / np.maximum(np.linalg.norm(g1, axis=1, keepdims=True), 1e-30)
      if (st_i < 10):
        g2 = _interp_g3d(cur_w + (0.5 * ds)[:, None] * u1)
        u2 = g2 / np.maximum(np.linalg.norm(g2, axis=1, keepdims=True), 1e-30)
        cur_w = cur_w + ds[:, None] * u2
      else:
        cur_w = cur_w + ds[:, None] * u1
    if (act_w.size > 0):
      c2 = np.sum(cur_w * cur_w, axis=1, keepdims=True)
      dm2 = np.maximum(0.0, c2 + att_norm2 - 2.0 * np.dot(cur_w, att_xyz.T))
      ass_w[act_w] = att_ids_exp[np.argmin(dm2, axis=1)]
    return ass_w

  roots, inv = np.unique(p_flat, return_inverse=True)
  root_att = pinned[roots].copy()
  unpinned = np.flatnonzero(root_att < 0)
  if (unpinned.size > 0) and (not (interrupt_fn and interrupt_fn())):
    ui, uj, uk = np.unravel_index(roots[unpinned], (nx, ny, nz))
    upts = r0[None, :] + np.dot(np.column_stack([ui, uj, uk]).astype(np.float64), A.T)
    root_att[unpinned] = _trace_on_g3d(upts, max_steps=65)
    if field.is_analytical and (min(nx, ny, nz) <= 45):
      hi_u = (rho_work[ui, uj, uk] > 1e-5)
      if np.any(hi_u):
        root_att[unpinned[hi_u]] = _assign_points_to_attractors(
          field, upts[hi_u], att_xyz, att_ids_exp, max_steps=55, r_trap=r_trap_trace
        )

  grid_att = root_att[inv].reshape(nx, ny, nz)

  # Stage 2: Fast continuous RK2 refinement on 4th-order grid gradient across IAS boundary band
  def _boundary_band(ga_arr, n_layers):
    bm = np.zeros((nx, ny, nz), dtype=np.bool_)
    for ax in range(3):
      if pbc_p[ax]:
        diff_p = (ga_arr != np.roll(ga_arr, -1, axis=ax))
        bm |= diff_p | np.roll(diff_p, 1, axis=ax)
      else:
        sa = [slice(None)] * 3
        sb = [slice(None)] * 3
        sa[ax] = slice(0, -1)
        sb[ax] = slice(1, None)
        diff = (ga_arr[tuple(sa)] != ga_arr[tuple(sb)])
        bm[tuple(sa)] |= diff
        bm[tuple(sb)] |= diff
    out_m = bm.copy()
    for _ in range(n_layers - 1):
      nb = out_m.copy()
      for ax in range(3):
        if pbc_p[ax]:
          nb |= np.roll(out_m, -1, axis=ax) | np.roll(out_m, 1, axis=ax)
        else:
          sa = [slice(None)] * 3
          sb = [slice(None)] * 3
          sa[ax] = slice(0, -1)
          sb[ax] = slice(1, None)
          nb[tuple(sa)] |= out_m[tuple(sb)]
          nb[tuple(sb)] |= out_m[tuple(sa)]
      out_m = nb
    return out_m

  bmask_wide = _boundary_band(grid_att, n_ref_vox)
  safe_interior = (~_boundary_band(grid_att, n_ref_vox + 1)) & (grid_att >= 0)
  bmask_wide &= (rho_work > 1e-6) & (~is_pinned_3d)
  bi, bj, bk = np.nonzero(bmask_wide)
  if (bi.size > 0) and (not (interrupt_fn and interrupt_fn())):
    _emit_progress(progress_fn, 'Refining basin boundaries on grid ({0} pts) ...'.format(bi.size))
    pts_w0 = r0[None, :] + np.dot(np.column_stack([bi, bj, bk]).astype(np.float64), A.T)
    ass_w = _trace_on_g3d(pts_w0, safe_mask=safe_interior, ga_lookup=grid_att, max_steps=42)
    valid_w = (ass_w >= 0)
    grid_att[bi[valid_w], bj[valid_w], bk[valid_w]] = ass_w[valid_w]

    # Stage 3: 2-voxel analytical RK2 polish on coarse grids down to low isodensities (rho > 1e-5)
    if field.is_analytical and (min(nx, ny, nz) <= 45) and (not (interrupt_fn and interrupt_fn())):
      bmask_thin = _boundary_band(grid_att, 2) & (rho_work > 1e-5) & (~is_pinned_3d)
      ti, tj, tk = np.nonzero(bmask_thin)
      if (ti.size > 0):
        tcur = r0[None, :] + np.dot(np.column_stack([ti, tj, tk]).astype(np.float64), A.T)
        grid_att[ti, tj, tk] = _assign_points_to_attractors(
          field, tcur, att_xyz, att_ids_exp, max_steps=65,
          grid_att=grid_att, box_spec=box_spec, r_trap=r_trap_trace
        )

  if any_pbc_p and (grid_att.shape != rho_orig_shape):
    pad_ga = tuple((0, max(0, rho_orig_shape[d] - grid_att.shape[d])) for d in range(3))
    if any((pw[1] > 0) for pw in pad_ga):
      grid_att = np.ascontiguousarray(np.pad(grid_att, pad_ga, mode='wrap'), dtype=np.int32)

  basin_map = compute_basin_electrons_from_partition(quad_data, grid_att, cps) if (quad_data is not None) else {}
  return (grid_att, basin_map)


def compute_basin_electrons_from_partition(quad_data, grid_att, cps):
  if (quad_data is None) or (grid_att is None) or (not cps):
    return {}
  att_ids = [i for i, cp in enumerate(cps) if cp['type'] in ('NCP', 'NNA')]
  if (not att_ids):
    return {}
  att_xyz = np.array([cps[i]['xyz'] for i in att_ids], dtype=np.float64)
  ga_flat = grid_att.ravel()
  twr = quad_data['tilde_w_rho']

  max_id = max(att_ids) + 1
  valid = (ga_flat >= 0) & (ga_flat < max_id)
  sums = np.bincount(ga_flat[valid], weights=twr[valid], minlength=max_id)

  # Add spherical core integrals to their owning attractor
  c_xyz = quad_data['c_xyz']
  sph_c = quad_data['sph_c_idx']
  sph_wr = quad_data['sph_w_rho']
  if (c_xyz.shape[0] > 0) and (sph_wr.size > 0):
    c_sums = np.bincount(sph_c, weights=sph_wr, minlength=c_xyz.shape[0])
    for ic in range(c_xyz.shape[0]):
      dists = np.linalg.norm(att_xyz - c_xyz[ic][None, :], axis=1)
      best_loc = int(np.argmin(dists))
      sums[att_ids[best_loc]] += float(c_sums[ic])

  return {int(cp_i): float(sums[cp_i]) for cp_i in att_ids}


def integrate_basin_electrons(quad_data, grid_att, cps, cp_idx, isovalue=0.0):
  if (quad_data is None) or (grid_att is None) or (not cps) or (cp_idx is None):
    return None
  target = int(cp_idx)
  iso = float(isovalue)
  ga_flat = grid_att.ravel()
  mask_g = (ga_flat == target) & (quad_data['rho_flat'] >= iso)
  e_val = float(np.sum(quad_data['tilde_w_rho'][mask_g]))

  c_xyz = quad_data['c_xyz']
  sph_c = quad_data['sph_c_idx']
  sph_wr = quad_data['sph_w_rho']
  sph_r = quad_data['sph_rho']
  if (c_xyz.shape[0] > 0) and (sph_wr.size > 0):
    att_ids = [i for i, cp in enumerate(cps) if cp['type'] in ('NCP', 'NNA')]
    if att_ids:
      att_xyz = np.array([cps[i]['xyz'] for i in att_ids], dtype=np.float64)
      for ic in range(c_xyz.shape[0]):
        dists = np.linalg.norm(att_xyz - c_xyz[ic][None, :], axis=1)
        if (att_ids[int(np.argmin(dists))] == target):
          mask_s = (sph_c == ic) & (sph_r >= iso)
          e_val += float(np.sum(sph_wr[mask_s]))
  return e_val


def run_qtaim_analysis(field, compute_paths=True, compute_basins=True,
                       bound_mode='box', rho_bound=0.001,
                       grid_info=None, box_spec=None, rho_min=None, accuracy='Medium',
                       merge_ias=True, progress_fn=None, interrupt_fn=None):
  if (box_spec is None):
    box_spec = _fallback_box_spec(field)

  cps, counts, ph = find_critical_points(
    field, grid_info=grid_info, rho_min=rho_min, accuracy=accuracy,
    progress_fn=progress_fn, interrupt_fn=interrupt_fn
  )

  if (interrupt_fn is not None) and interrupt_fn():
    return None

  bond_paths, ring_paths, cage_paths, bcp_seam_info = ([], [], [], {})
  if compute_paths or compute_basins:
    bond_paths, ring_paths, cage_paths, bcp_seam_info = trace_critical_paths(
      field, cps, bound_mode=bound_mode, rho_bound=rho_bound, box_spec=box_spec,
      accuracy=accuracy, progress_fn=progress_fn, interrupt_fn=interrupt_fn
    )

  if (interrupt_fn is not None) and interrupt_fn():
    return None

  basin_surfaces = []
  if compute_basins:
    basin_surfaces = trace_basin_surfaces(
      field, cps, bcp_seam_info=bcp_seam_info, bound_mode=bound_mode, rho_bound=rho_bound,
      box_spec=box_spec, grid_info=grid_info, accuracy=accuracy, merge_ias=merge_ias,
      progress_fn=progress_fn, interrupt_fn=interrupt_fn
    )

  if (interrupt_fn is not None) and interrupt_fn():
    return None

  _emit_progress(progress_fn, 'Ready.', 100)

  return {
    'field_label': field.label,
    'is_analytical': field.is_analytical,
    'has_kinetic_density': field.has_kinetic_density,
    'total_electrons': field.total_electrons,
    'cps': cps,
    'counts': counts,
    'poincare_hopf': ph,
    'bond_paths': bond_paths if compute_paths else [],
    'ring_paths': ring_paths if compute_paths else [],
    'cage_paths': cage_paths if compute_paths else [],
    'bcp_seam_info': bcp_seam_info,
    'basin_surfaces': basin_surfaces,
    'bound_mode': bound_mode,
    'rho_bound': rho_bound,
  }


def run_qtaim_stages(field, state=None, need_cps=False, need_bond_paths=False,
                     need_ring_paths=False, need_cage_paths=False, need_basins=False,
                     grid_info=None, box_spec=None, quad_data=None, rho_min=None, accuracy='Medium',
                     merge_ias=True, progress_fn=None, interrupt_fn=None, stage_cb=None):
  if (box_spec is None):
    box_spec = _fallback_box_spec(field)

  out = {
    'field_label': field.label,
    'is_analytical': field.is_analytical,
    'has_kinetic_density': field.has_kinetic_density,
    'total_electrons': field.total_electrons,
    'cps': None,
    'counts': None,
    'poincare_hopf': None,
    'grid_att': None,
    'basin_electrons': None,
    'bond_paths': None,
    'ring_paths': None,
    'bcp_seam_info': None,
    'cage_paths': None,
    'basin_surfaces': None,
    'basin_surfaces_raw': None,
    'basin_surfaces_merged': None,
  }
  if (state is not None):
    for k in ('cps', 'counts', 'poincare_hopf', 'grid_att', 'basin_electrons',
              'bond_paths', 'ring_paths', 'bcp_seam_info', 'cage_paths',
              'basin_surfaces', 'basin_surfaces_raw', 'basin_surfaces_merged'):
      if (state.get(k) is not None):
        out[k] = state[k]
    if (out['basin_surfaces'] is not None) and (out['basin_surfaces_raw'] is None) and (out['basin_surfaces_merged'] is None):
      if any(('att_indices' in s) for s in out['basin_surfaces']):
        out['basin_surfaces_merged'] = out['basin_surfaces']
      else:
        out['basin_surfaces_raw'] = out['basin_surfaces']

  did_cp_or_part = False
  want_cps = need_cps or need_bond_paths or need_ring_paths or need_cage_paths or need_basins
  if want_cps and (out['cps'] is None):
    cps, counts, ph = find_critical_points(
      field, grid_info=grid_info, rho_min=rho_min, accuracy=accuracy,
      progress_fn=progress_fn, interrupt_fn=interrupt_fn
    )
    if (interrupt_fn is not None) and interrupt_fn():
      return None
    out['cps'] = cps
    out['counts'] = counts
    out['poincare_hopf'] = ph
    did_cp_or_part = True

  cps = out['cps']
  if (cps is None):
    _emit_progress(progress_fn, 'Ready.', 100)
    return out

  if (out['grid_att'] is None) and (grid_info is not None) and (grid_info.get('rho_3d') is not None):
    ga, b_elec = partition_grid_basins(
      field, grid_info['rho_3d'], box_spec, cps, quad_data=quad_data,
      progress_fn=progress_fn, interrupt_fn=interrupt_fn
    )
    if (interrupt_fn is not None) and interrupt_fn():
      return None
    out['grid_att'] = ga
    out['basin_electrons'] = b_elec
    did_cp_or_part = True
  elif (out['basin_electrons'] is None) and (out['grid_att'] is not None) and (quad_data is not None):
    out['basin_electrons'] = compute_basin_electrons_from_partition(quad_data, out['grid_att'], cps)
    did_cp_or_part = True

  want_bp = need_bond_paths or need_basins
  want_rp = need_ring_paths or (need_basins and (out['counts'].get('RCP', 0) > 0))
  want_basins_work = need_basins and (
    (out['basin_surfaces'] is None)
    or (merge_ias and (out['basin_surfaces_merged'] is None))
    or ((not merge_ias) and (out['basin_surfaces_raw'] is None))
  )
  more_stages = (
    (want_bp and (out['bond_paths'] is None))
    or (want_rp and (out['ring_paths'] is None))
    or (need_cage_paths and (out['cage_paths'] is None))
    or want_basins_work
  )
  if (stage_cb is not None) and did_cp_or_part and more_stages:
    snap = dict(out)
    snap['cps'] = [dict(c, connected_cps=list(c.get('connected_cps', ()))) for c in cps]
    stage_cb(snap)

  if want_bp and (out['bond_paths'] is None):
    bp = trace_bond_paths(field, cps, accuracy=accuracy, progress_fn=progress_fn, interrupt_fn=interrupt_fn)
    if (interrupt_fn is not None) and interrupt_fn():
      return None
    out['bond_paths'] = bp

  want_rp = need_ring_paths or (need_basins and (out['counts'].get('RCP', 0) > 0))
  if want_rp and (out['ring_paths'] is None):
    rp, seams = trace_ring_paths(field, cps, box_spec=box_spec, accuracy=accuracy, progress_fn=progress_fn, interrupt_fn=interrupt_fn)
    if (interrupt_fn is not None) and interrupt_fn():
      return None
    out['ring_paths'] = rp
    out['bcp_seam_info'] = seams

  if need_cage_paths and (out['cage_paths'] is None):
    cp_list = trace_cage_paths(field, cps, box_spec=box_spec, accuracy=accuracy, progress_fn=progress_fn, interrupt_fn=interrupt_fn)
    if (interrupt_fn is not None) and interrupt_fn():
      return None
    out['cage_paths'] = cp_list

  if need_basins:
    if (out['basin_surfaces_raw'] is None) and ((not merge_ias) or (out['basin_surfaces_merged'] is None)):
      raw_basins = trace_basin_surfaces(
        field, cps, bcp_seam_info=out['bcp_seam_info'], bound_mode='box',
        box_spec=box_spec, grid_info=grid_info, accuracy=accuracy, merge_ias=False,
        progress_fn=progress_fn, interrupt_fn=interrupt_fn
      )
      if (interrupt_fn is not None) and interrupt_fn():
        return None
      out['basin_surfaces_raw'] = raw_basins
    if merge_ias:
      if (out['basin_surfaces_merged'] is None):
        rho_3d = grid_info.get('rho_3d') if (grid_info is not None) else None
        merged_basins = _merge_coinciding_ias_surfaces(
          field, cps, out['basin_surfaces_raw'], rho_3d=rho_3d, box_spec=box_spec, accuracy=accuracy,
          progress_fn=progress_fn, interrupt_fn=interrupt_fn
        )
        if (interrupt_fn is not None) and interrupt_fn():
          return None
        out['basin_surfaces_merged'] = merged_basins
      out['basin_surfaces'] = out['basin_surfaces_merged']
    else:
      out['basin_surfaces'] = out['basin_surfaces_raw']

  _emit_progress(progress_fn, 'Ready.', 100)
  return out


def compute_molecular_graph(field, grid_info=None, accuracy='Medium', progress_fn=None, interrupt_fn=None):
  cps, counts, ph = find_critical_points(
    field, grid_info=grid_info, accuracy=accuracy, only_attractors_bcps=True,
    progress_fn=progress_fn, interrupt_fn=interrupt_fn
  )
  if (interrupt_fn is not None) and interrupt_fn():
    return None
  bond_paths = trace_bond_paths(
    field, cps, accuracy=accuracy, progress_fn=progress_fn, interrupt_fn=interrupt_fn
  )
  if (interrupt_fn is not None) and interrupt_fn():
    return None
  _emit_progress(progress_fn, 'Ready.', 100)
  return {
    'cps': cps,
    'counts': counts,
    'poincare_hopf': ph,
    'bond_paths': bond_paths,
  }


# ==============================================================================
# 3. QTAIM Analysis Window (QMainWindow + Docks + 3D VTK Viewport)
# ==============================================================================

import csv
import pickle
import shutil
import time
from collections import OrderedDict
from functools import partial

from pegamoid import __appname__
from pegamoid.importqt import (
  Qt, QtCore, QThread, QTimer, QSize, QColor, QBrush, QKeySequence,
  QApplication, QMainWindow, QDialog, QDialogButtonBox, QDockWidget, QFileDialog,
  QHeaderView, QMessageBox, QPushButton, QLabel, QShortcut, QTableWidgetItem,
  QVBoxLayout, QWhatsThis, uic, exec_qt, qt_to_qsize,
)
from pegamoid.functions import background_color, fix_box, parse_size, qt_to_py, qt_to_bool
from pegamoid.vtk_tools import (
  vtk, numpy_support, AOIShader, vtkRenameArrayFilter, set_opacity_wrapper,
  get_input_type, IMAGE_CONTOUR_TYPES, make_image_contour_filter,
  clone_translated_actors, set_actor_group_visibility, vtkPeriodicGradientNormalsFilter,
)
from pegamoid.widgets import SimpleVTK, ScrollMessageBox
from pegamoid.dialogs import TakeScreenshot

_Signal = getattr(QtCore, 'Signal', None) or getattr(QtCore, 'pyqtSignal')


def _dir_nbytes(dirpath):
  if (not dirpath) or (not os.path.isdir(dirpath)):
    return 0
  tot = 0
  for root_d, _, files in os.walk(dirpath):
    for fn in files:
      try:
        tot += os.path.getsize(os.path.join(root_d, fn))
      except OSError:
        pass
  return tot


def _estimate_cache_nbytes(obj, _seen=None):
  if (_seen is None):
    _seen = set()
  if isinstance(obj, np.ndarray):
    base = obj.base if (isinstance(obj.base, np.ndarray)) else obj
    bid = id(base)
    if (bid in _seen):
      return 64
    _seen.add(bid)
    return int(base.nbytes) + 64
  if isinstance(obj, dict):
    oid = id(obj)
    if (oid in _seen):
      return 0
    _seen.add(oid)
    return 64 + sum(_estimate_cache_nbytes(k, _seen) + _estimate_cache_nbytes(v, _seen) for k, v in obj.items())
  if isinstance(obj, (list, tuple)):
    oid = id(obj)
    if (oid in _seen):
      return 0
    _seen.add(oid)
    return 56 + sum(_estimate_cache_nbytes(v, _seen) for v in obj)
  if isinstance(obj, (str, bytes)):
    return len(obj) + 48
  return 28


def _clone_qtaim_state_shallow(st):
  if (st is None):
    return None
  out = dict(st)
  cp_list = st.get('cps')
  if (cp_list is not None):
    out['cps'] = [dict(c, connected_cps=list(c.get('connected_cps', ()))) for c in cp_list]
  if (st.get('counts') is not None):
    out['counts'] = dict(st['counts'])
  if (st.get('basin_electrons') is not None):
    out['basin_electrons'] = dict(st['basin_electrons'])
  return out


def _make_vtk_volume_from_3d(ngrid, origin, spacing, tr_or_mat4, arr_3d):
  img = vtk.vtkImageData()
  img.SetDimensions(*ngrid)
  img.SetOrigin(*origin)
  img.SetSpacing(*spacing)
  flat = np.ascontiguousarray(np.asarray(arr_3d, dtype=np.float64).ravel(order='F'), dtype=np.float64)
  vtk_arr = numpy_support.numpy_to_vtk(flat, deep=True, array_type=vtk.VTK_DOUBLE)
  vtk_arr.SetName('Values')
  img.GetPointData().SetScalars(vtk_arr)
  tr = vtk.vtkTransform()
  if isinstance(tr_or_mat4, np.ndarray):
    mat = vtk.vtkMatrix4x4()
    for r in range(4):
      for c in range(4):
        mat.SetElement(r, c, float(tr_or_mat4[r, c]))
    tr.SetMatrix(mat)
  else:
    tr.DeepCopy(tr_or_mat4)
  return (img, tr)


def _extract_vtk_volume_geometry(img, tr):
  ng = [0, 0, 0]
  img.GetDimensions(ng)
  orig = tuple(float(v) for v in img.GetOrigin())
  spac = tuple(float(v) for v in img.GetSpacing())
  m = tr.GetMatrix()
  mat4 = np.array([[m.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=np.float64)
  return (tuple(int(n) for n in ng), orig, spac, mat4)


class _AnalysisStateCache(object):
  """Two-tier LRU cache (in-memory RAM + scratch disk spillover) for per-state Analysis results."""

  def __init__(self, win):
    self._win = win
    self._orb_token = None
    self._ram = OrderedDict()   # key -> (payload, nbytes)
    self._disk = OrderedDict()  # key -> (filepath, nbytes)
    self._ram_bytes = 0
    self._disk_bytes = 0
    self._seq = 0
    self._test_ram_budget = None
    self._test_disk_budget = None

  def set_test_budgets(self, ram_bytes=None, disk_bytes=None):
    self._test_ram_budget = ram_bytes
    self._test_disk_budget = disk_bytes
    self.enforce_budgets()

  def _cache_dir(self, create=False):
    main = self._win.parent() if (self._win is not None) else None
    tmpdir = getattr(main, '_tmpdir', None) if (main is not None) else None
    if (not tmpdir) or (not os.path.isdir(tmpdir)):
      return None
    cdir = os.path.join(tmpdir, 'analysis_cache')
    if create and (not os.path.isdir(cdir)):
      os.makedirs(cdir, exist_ok=True)
      try:
        os.chmod(cdir, 0o755)
      except OSError:
        pass
    return cdir

  def _ram_budget_bytes(self):
    if (self._test_ram_budget is not None):
      return max(0, int(self._test_ram_budget))
    env_override = os.environ.get('PEGAMOID_ANALYSIS_RAM_CACHE', '').strip()
    if env_override:
      parsed = parse_size(env_override)
      if (parsed is not None):
        return max(0, int(parsed))
    avail = None
    try:
      with open('/proc/meminfo', 'r') as f:
        for line in f:
          if line.startswith('MemAvailable:'):
            avail = int(line.split()[1]) * 1024
            break
    except Exception:
      pass
    if (avail is None):
      try:
        avail = int(os.sysconf('SC_AVPHYS_PAGES')) * int(os.sysconf('SC_PAGE_SIZE'))
      except Exception:
        avail = 1024 * (2 ** 20)
    reserve = 512 * (2 ** 20)
    return min(512 * (2 ** 20), max(0, int(0.20 * max(0, avail - reserve))))

  def _disk_budget_bytes(self):
    if (self._test_disk_budget is not None):
      return max(0, int(self._test_disk_budget))
    main = self._win.parent() if (self._win is not None) else None
    if (main is None) or (not getattr(main, 'use_scratch', False)):
      return 0
    tmpdir = getattr(main, '_tmpdir', None)
    if (not tmpdir) or (not os.path.isdir(tmpdir)):
      return 0
    other_used = 0
    for attr in ('_cache_file', '_mo_cache', '_dens_cache'):
      mm = getattr(main, attr, None)
      if (mm is not None):
        other_used += int(mm.nbytes)
    other_used += _dir_nbytes(os.path.join(tmpdir, 'cupy_cache'))
    max_scratch = (getattr(main, 'scratchsize', None) or {}).get('max')
    if (max_scratch is None):
      return 0
    quota_allow = max(0, int(max_scratch) - other_used)
    try:
      free_fs = int(shutil.disk_usage(tmpdir).free)
      fs_allow = max(0, free_fs - 256 * (2 ** 20))
    except Exception:
      fs_allow = quota_allow
    return min(quota_allow, fs_allow)

  def ensure_orb_token(self, orb_token):
    if (orb_token != self._orb_token):
      self.clear()
      self._orb_token = orb_token

  def clear(self):
    self._ram.clear()
    self._ram_bytes = 0
    self.purge_disk()
    self._orb_token = None

  def purge_disk(self):
    for _, (fpath, _) in list(self._disk.items()):
      try:
        if os.path.isfile(fpath):
          os.remove(fpath)
      except OSError:
        pass
    self._disk.clear()
    self._disk_bytes = 0
    cdir = self._cache_dir(create=False)
    if (cdir is not None) and os.path.isdir(cdir):
      shutil.rmtree(cdir, ignore_errors=True)

  def remove(self, key):
    if (key in self._ram):
      _, nb = self._ram.pop(key)
      self._ram_bytes = max(0, self._ram_bytes - nb)
    if (key in self._disk):
      fpath, fnb = self._disk.pop(key)
      self._disk_bytes = max(0, self._disk_bytes - fnb)
      try:
        if os.path.isfile(fpath):
          os.remove(fpath)
      except OSError:
        pass

  def _spill_to_disk(self, key, payload):
    disk_budget = self._disk_budget_bytes()
    if (disk_budget <= 0):
      return False
    cdir = self._cache_dir(create=True)
    if (cdir is None):
      return False
    try:
      blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
      return False
    fnb = len(blob)
    if (fnb > disk_budget):
      return False
    while self._disk and ((self._disk_bytes + fnb) > disk_budget):
      old_k, (old_p, old_nb) = self._disk.popitem(last=False)
      self._disk_bytes = max(0, self._disk_bytes - old_nb)
      try:
        if os.path.isfile(old_p):
          os.remove(old_p)
      except OSError:
        pass
    self._seq += 1
    fpath = os.path.join(cdir, 'entry_{0}.pkl'.format(self._seq))
    try:
      with open(fpath, 'wb') as f:
        f.write(blob)
      try:
        os.chmod(fpath, 0o644)
      except OSError:
        pass
    except OSError:
      return False
    self._disk[key] = (fpath, fnb)
    self._disk_bytes += fnb
    return True

  def enforce_budgets(self):
    ram_budget = self._ram_budget_bytes()
    while self._ram and (self._ram_bytes > ram_budget):
      old_k, (old_payload, old_nb) = self._ram.popitem(last=False)
      self._ram_bytes = max(0, self._ram_bytes - old_nb)
      self._spill_to_disk(old_k, old_payload)
    disk_budget = self._disk_budget_bytes()
    if (disk_budget <= 0):
      if self._disk:
        self.purge_disk()
    else:
      while self._disk and (self._disk_bytes > disk_budget):
        _, (old_p, old_nb) = self._disk.popitem(last=False)
        self._disk_bytes = max(0, self._disk_bytes - old_nb)
        try:
          if os.path.isfile(old_p):
            os.remove(old_p)
        except OSError:
          pass

  def put(self, key, payload):
    if (key is None) or (payload is None):
      return
    self.remove(key)
    nb = _estimate_cache_nbytes(payload)
    ram_budget = self._ram_budget_bytes()
    if (nb <= ram_budget):
      while self._ram and ((self._ram_bytes + nb) > ram_budget):
        old_k, (old_payload, old_nb) = self._ram.popitem(last=False)
        self._ram_bytes = max(0, self._ram_bytes - old_nb)
        self._spill_to_disk(old_k, old_payload)
      self._ram[key] = (payload, nb)
      self._ram_bytes += nb
      self.enforce_budgets()
    else:
      self._spill_to_disk(key, payload)

  def get(self, key):
    if (key is None):
      return None
    if (key in self._ram):
      self._ram.move_to_end(key)
      return self._ram[key][0]
    if (key in self._disk):
      fpath, fnb = self._disk.pop(key)
      self._disk_bytes = max(0, self._disk_bytes - fnb)
      payload = None
      try:
        with open(fpath, 'rb') as f:
          payload = pickle.load(f)
      except Exception:
        payload = None
      try:
        if os.path.isfile(fpath):
          os.remove(fpath)
      except OSError:
        pass
      if (payload is not None):
        self.put(key, payload)
      return payload
    return None

  def find_any_topology(self, dens_sig, preferred_acc='Medium'):
    if (dens_sig is None):
      return None
    pref_key = ('topo', dens_sig, preferred_acc)
    hit = self.get(pref_key)
    if (hit is not None):
      return hit
    for k in list(reversed(self._ram)) + list(reversed(self._disk)):
      if isinstance(k, tuple) and (len(k) == 3) and (k[0] == 'topo') and (k[1] == dens_sig):
        return self.get(k)
    return None

_CP_COLORS = {
  'NCP': (0.18, 0.38, 0.86),
  'NNA': (0.86, 0.18, 0.76),
  'BCP': (0.92, 0.26, 0.16),
  'RCP': (0.95, 0.78, 0.12),
  'CCP': (0.16, 0.78, 0.34),
}

_CP_BASE_RADII = {
  'NCP': 0.11,
  'NNA': 0.15,
  'BCP': 0.13,
  'RCP': 0.13,
  'CCP': 0.14,
}

_DENSITY_SURF_COLOR = (0.76, 0.79, 0.84)
_IAS_BASE_COLOR = (0.22, 0.56, 0.70)
_BASIN_HIGHLIGHT_COLOR = (0.96, 0.68, 0.18)


def _set_vtk_input(mapper_or_filter, data_obj):
  try:
    mapper_or_filter.SetInputData(data_obj)
  except AttributeError:
    mapper_or_filter.SetInput(data_obj)


def _apply_sheet_material(actor, color, opacity):
  prop = actor.GetProperty()
  prop.SetColor(*color)
  prop.SetAmbient(0.18)
  prop.SetDiffuse(0.75)
  prop.SetSpecular(0.25)
  prop.SetSpecularPower(18.0)
  prop.SetInterpolationToPhong()
  set_opacity_wrapper(actor, opacity)


def _cp_ellipsoid_scales(evals, min_ratio=0.35, max_ratio=2.80):
  w = np.sqrt(np.maximum(np.abs(np.asarray(evals, dtype=np.float64)), 1e-12))
  g = float((w[0] * w[1] * w[2]) ** (1.0 / 3.0))
  if (g <= 0.0) or (not np.isfinite(g)):
    return np.ones(3, dtype=np.float64)
  s = np.clip(w / g, min_ratio, max_ratio)
  g2 = float((s[0] * s[1] * s[2]) ** (1.0 / 3.0))
  if (g2 > 0.0):
    s /= g2
  return s


def _make_ellipsoid_vtk_matrix(center, evecs, semi_axes):
  mat = vtk.vtkMatrix4x4()
  mat.Identity()
  for r in range(3):
    mat.SetElement(r, 3, float(center[r]))
    for c in range(3):
      mat.SetElement(r, c, float(semi_axes[c] * evecs[r, c]))
  return mat


def _polyline_list_to_polydata(polylines):
  pd = vtk.vtkPolyData()
  pts = vtk.vtkPoints()
  lines = vtk.vtkCellArray()
  valid = [np.ascontiguousarray(poly, dtype=np.float64) for poly in polylines if (poly.shape[0] >= 2)]
  if valid:
    all_pts = np.vstack(valid)
    pts.SetData(numpy_support.numpy_to_vtk(all_pts, deep=True))
    if hasattr(lines, 'ImportLegacyFormat'):
      lengths = [p.shape[0] for p in valid]
      total_conn = sum(n + 1 for n in lengths)
      conn = np.empty(total_conn, dtype=np.int64)
      pos = 0
      pt_off = 0
      for n in lengths:
        conn[pos] = n
        conn[pos + 1:pos + 1 + n] = np.arange(pt_off, pt_off + n, dtype=np.int64)
        pos += n + 1
        pt_off += n
      lines.SetCells(len(valid), numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
    else:
      offset = 0
      for poly in valid:
        n = poly.shape[0]
        line = vtk.vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(n)
        for k in range(n):
          line.GetPointIds().SetId(k, offset + k)
        lines.InsertNextCell(line)
        offset += n
  pd.SetPoints(pts)
  pd.SetLines(lines)
  return pd


def _build_polydata_with_normals(vertices, triangles, normals_arr=None, rho=None):
  pd = vtk.vtkPolyData()
  pts = vtk.vtkPoints()
  pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float64), deep=True))
  pd.SetPoints(pts)

  ntri = triangles.shape[0]
  cells = vtk.vtkCellArray()
  if (ntri > 0) and hasattr(cells, 'ImportLegacyFormat'):
    conn = np.empty((ntri, 4), dtype=np.int64)
    conn[:, 0] = 3
    conn[:, 1:] = triangles
    id_arr = numpy_support.numpy_to_vtkIdTypeArray(conn.ravel(), deep=True)
    cells.SetCells(ntri, id_arr)
  elif (ntri > 0):
    for t in triangles:
      tri = vtk.vtkTriangle()
      tri.GetPointIds().SetId(0, int(t[0]))
      tri.GetPointIds().SetId(1, int(t[1]))
      tri.GetPointIds().SetId(2, int(t[2]))
      cells.InsertNextCell(tri)
  pd.SetPolys(cells)

  if (rho is not None):
    rho_clip = np.asarray(rho, dtype=np.float64)
    vtk_sc = numpy_support.numpy_to_vtk(np.ascontiguousarray(rho_clip, dtype=np.float64), deep=True, array_type=vtk.VTK_DOUBLE)
    vtk_sc.SetName('rho_clip')
    pd.GetPointData().SetScalars(vtk_sc)

  if (normals_arr is not None) and (normals_arr.shape == vertices.shape):
    vtk_n = numpy_support.numpy_to_vtk(np.ascontiguousarray(normals_arr, dtype=np.float64), deep=True, array_type=vtk.VTK_DOUBLE)
    vtk_n.SetName('Normals')
    pd.GetPointData().SetNormals(vtk_n)
    return pd

  normals = vtk.vtkPolyDataNormals()
  _set_vtk_input(normals, pd)
  normals.SplittingOff()
  normals.ConsistencyOn()
  normals.AutoOrientNormalsOff()
  normals.ComputePointNormalsOn()
  normals.Update()
  out = vtk.vtkPolyData()
  out.ShallowCopy(normals.GetOutput())
  return out


def _trilinear_interp_grid(vol_3d, box_spec, pts):
  pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
  nx, ny, nz = vol_3d.shape
  if (pts.shape[0] == 0) or (nx < 2) or (ny < 2) or (nz < 2):
    return np.zeros(pts.shape[0], dtype=np.float64)
  sc = np.dot(pts - box_spec['r0'][None, :], box_spec['J'].T)
  pbc_t = box_spec.get('pbc')
  ushape_t = box_spec.get('unique_shape')
  if pbc_t and (ushape_t is not None) and any(pbc_t):
    for d_ax in range(3):
      if pbc_t[d_ax]:
        sc[:, d_ax] = np.mod(sc[:, d_ax], float(ushape_t[d_ax]))
  x = np.clip(sc[:, 0], 0.0, float(nx - 1))
  y = np.clip(sc[:, 1], 0.0, float(ny - 1))
  z = np.clip(sc[:, 2], 0.0, float(nz - 1))
  i0 = np.minimum(np.floor(x).astype(np.int32), nx - 2)
  j0 = np.minimum(np.floor(y).astype(np.int32), ny - 2)
  k0 = np.minimum(np.floor(z).astype(np.int32), nz - 2)
  tx = x - i0
  ty = y - j0
  tz = z - k0
  c00 = vol_3d[i0, j0, k0] * (1.0 - tx) + vol_3d[i0 + 1, j0, k0] * tx
  c01 = vol_3d[i0, j0, k0 + 1] * (1.0 - tx) + vol_3d[i0 + 1, j0, k0 + 1] * tx
  c10 = vol_3d[i0, j0 + 1, k0] * (1.0 - tx) + vol_3d[i0 + 1, j0 + 1, k0] * tx
  c11 = vol_3d[i0, j0 + 1, k0 + 1] * (1.0 - tx) + vol_3d[i0 + 1, j0 + 1, k0 + 1] * tx
  return (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) + (c01 * (1.0 - ty) + c11 * ty) * tz


def _ias_clip_scalars(surf, grid_rho_3d, box_spec):
  r_ana = surf.get('rho')
  if (grid_rho_3d is None) or (box_spec is None):
    return r_ana
  r_grid = _trilinear_interp_grid(grid_rho_3d, box_spec, surf['vertices'])
  if (r_ana is None):
    return r_grid
  if ('bcp_rho' in surf) and (surf['bcp_rho'] is not None):
    r_bcp = float(surf['bcp_rho'])
  else:
    r_bcp = float(np.max(r_ana)) if (r_ana.size > 0) else np.inf
  r_cap = np.minimum(r_bcp, np.maximum(1.35 * r_ana, r_ana + 0.004))
  return np.minimum(r_grid, r_cap)


def _surface_to_polydata(vertices, triangles, rho=None, normals=None):
  return _build_polydata_with_normals(vertices, triangles, normals_arr=normals, rho=rho)


def _append_colored_polydata(colored_items):
  if (not colored_items):
    return None
  append_f = vtk.vtkAppendPolyData()
  n_added = 0
  for pd_src, rgb_f in colored_items:
    if (pd_src is None) or (pd_src.GetNumberOfPoints() == 0):
      continue
    n_pts = pd_src.GetNumberOfPoints()
    pd_copy = vtk.vtkPolyData()
    pd_copy.ShallowCopy(pd_src)
    rgb_u8 = np.array([int(round(max(0.0, min(1.0, c)) * 255.0)) for c in rgb_f], dtype=np.uint8)
    col_arr = np.repeat(rgb_u8[None, :], n_pts, axis=0)
    vtk_col = numpy_support.numpy_to_vtk(np.ascontiguousarray(col_arr), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_col.SetName('Colors')
    pd_copy.GetPointData().SetScalars(vtk_col)
    try:
      append_f.AddInputData(pd_copy)
    except AttributeError:
      append_f.AddInput(pd_copy)
    n_added += 1
  if (n_added == 0):
    return None
  append_f.Update()
  out = vtk.vtkPolyData()
  out.ShallowCopy(append_f.GetOutput())
  return out if (out.GetNumberOfPoints() > 0) else None


def build_qtaim_representation_data(cps, visible_cp_types, bond_paths=None, ring_paths=None,
                                    cage_paths=None, basin_surfaces=None, glyph_scale=1.0,
                                    clip_ias_to_iso=True, ias_isovalue=0.05, basin_opacity=0.40,
                                    grid_rho_3d=None, box_spec=None):
  cps = cps or []
  vis_types = set(visible_cp_types or ())
  scale = float(glyph_scale)

  unit_sphere = vtk.vtkSphereSource()
  unit_sphere.SetCenter(0.0, 0.0, 0.0)
  unit_sphere.SetRadius(1.0)
  unit_sphere.SetThetaResolution(24)
  unit_sphere.SetPhiResolution(24)

  cp_items = []
  attractors = []
  nna_show = {}
  vis_att = ('NCP' in vis_types) or ('NNA' in vis_types)

  for i, cp in enumerate(cps):
    tp = cp['type']
    rel_s = _cp_ellipsoid_scales(cp['evals'])
    semi = (_CP_BASE_RADII[tp] * scale) * rel_s
    if tp in ('NCP', 'NNA'):
      attractors.append({
        'cp_idx': int(i),
        'type': tp,
        'atom_idx': cp.get('atom_idx'),
        'label': cp['label'],
        'xyz': np.asarray(cp['xyz'], dtype=np.float64).copy(),
        'evecs': np.asarray(cp['evecs'], dtype=np.float64).copy(),
        'semi_axes': semi.copy(),
        'visible': bool(vis_att),
      })
      if (tp == 'NNA'):
        nna_show[int(i)] = False

    if (tp in vis_types):
      tr_obj = vtk.vtkTransform()
      tr_obj.SetMatrix(_make_ellipsoid_vtk_matrix(cp['xyz'], cp['evecs'], semi))
      tf = vtk.vtkTransformPolyDataFilter()
      tf.SetTransform(tr_obj)
      tf.SetInputConnection(unit_sphere.GetOutputPort())
      nf = vtk.vtkPolyDataNormals()
      nf.SetInputConnection(tf.GetOutputPort())
      nf.SplittingOff()
      nf.ComputePointNormalsOn()
      nf.Update()
      cp_items.append((nf.GetOutput(), _CP_COLORS[tp]))

  cps_pd = _append_colored_polydata(cp_items)

  path_items = []
  for p_list, rad, sides, col in (
    (bond_paths, 0.030 * scale, 14, (0.86, 0.80, 0.62)),
    (ring_paths, 0.018 * scale, 10, (0.92, 0.72, 0.18)),
    (cage_paths, 0.018 * scale, 10, (0.22, 0.82, 0.42)),
  ):
    if (not p_list):
      continue
    polys = [
      seg
      for p in p_list
      for seg in (p.get('segments') or ([p['points']] if (p.get('points') is not None) else ()))
      if (seg is not None) and (len(seg) >= 2)
    ]
    if (not polys):
      continue
    pd_lines = _polyline_list_to_polydata(polys)
    tf = vtk.vtkTubeFilter()
    _set_vtk_input(tf, pd_lines)
    tf.SetRadius(rad)
    tf.SetNumberOfSides(sides)
    tf.CappingOn()
    nf = vtk.vtkPolyDataNormals()
    nf.SetInputConnection(tf.GetOutputPort())
    nf.SplittingOff()
    nf.ComputePointNormalsOn()
    nf.Update()
    path_items.append((nf.GetOutput(), col))

  paths_pd = _append_colored_polydata(path_items)

  ias_pd = None
  if basin_surfaces:
    append_ias = vtk.vtkAppendPolyData()
    n_ias = 0
    iso_val = float(ias_isovalue)
    use_grid_rho = (grid_rho_3d is not None) and (box_spec is not None)
    for surf in basin_surfaces:
      r_clip = _ias_clip_scalars(surf, grid_rho_3d if use_grid_rho else None, box_spec)
      pd_s = _surface_to_polydata(surf['vertices'], surf['triangles'], r_clip, normals=surf.get('normals'))
      if clip_ias_to_iso:
        clip = vtk.vtkClipPolyData()
        _set_vtk_input(clip, pd_s)
        clip.InsideOutOff()
        clip.SetValue(iso_val)
        clip.Update()
        pd_s = clip.GetOutput()
      if (pd_s is not None) and (pd_s.GetNumberOfPolys() > 0):
        pd_clean = vtk.vtkPolyData()
        pd_clean.ShallowCopy(pd_s)
        pd_clean.GetPointData().SetScalars(None)
        try:
          append_ias.AddInputData(pd_clean)
        except AttributeError:
          append_ias.AddInput(pd_clean)
        n_ias += 1
    if (n_ias > 0):
      append_ias.Update()
      ias_out = vtk.vtkPolyData()
      ias_out.ShallowCopy(append_ias.GetOutput())
      if (ias_out.GetNumberOfPolys() > 0):
        ias_pd = ias_out

  return {
    'cps_pd': cps_pd,
    'paths_pd': paths_pd,
    'ias_pd': ias_pd,
    'basin_opacity': float(basin_opacity),
    'attractors': attractors,
    'nna_show': nna_show,
  }


def make_qtaim_representation_actors(qtaim_mol_data):
  if (qtaim_mol_data is None):
    return []
  actors = []
  cps_pd = qtaim_mol_data.get('cps_pd')
  if (cps_pd is not None) and (cps_pd.GetNumberOfPoints() > 0):
    m = vtk.vtkPolyDataMapper()
    _set_vtk_input(m, cps_pd)
    m.ScalarVisibilityOn()
    m.SetScalarModeToUsePointData()
    m.SetColorModeToDirectScalars()
    act = vtk.vtkActor()
    act.SetMapper(m)
    act.GetProperty().SetAmbient(0.2)
    act.GetProperty().SetDiffuse(0.75)
    act.GetProperty().SetSpecular(0.45)
    act.GetProperty().SetSpecularPower(25.0)
    act.GetProperty().SetInterpolationToPhong()
    actors.append(act)

  paths_pd = qtaim_mol_data.get('paths_pd')
  if (paths_pd is not None) and (paths_pd.GetNumberOfPoints() > 0):
    m = vtk.vtkPolyDataMapper()
    _set_vtk_input(m, paths_pd)
    m.ScalarVisibilityOn()
    m.SetScalarModeToUsePointData()
    m.SetColorModeToDirectScalars()
    act = vtk.vtkActor()
    act.SetMapper(m)
    act.GetProperty().SetSpecular(0.35)
    act.GetProperty().SetSpecularPower(20.0)
    act.GetProperty().SetInterpolationToPhong()
    actors.append(act)

  ias_pd = qtaim_mol_data.get('ias_pd')
  if (ias_pd is not None) and (ias_pd.GetNumberOfPolys() > 0):
    m = vtk.vtkPolyDataMapper()
    _set_vtk_input(m, ias_pd)
    m.ScalarVisibilityOff()
    act = vtk.vtkActor()
    act.SetMapper(m)
    _apply_sheet_material(act, _IAS_BASE_COLOR, float(qtaim_mol_data.get('basin_opacity', 0.40)))
    actors.append(act)

  return actors


def _assign_points_to_attractors(field, pts, att_xyz, att_global_ids, max_steps=65, grid_att=None, box_spec=None, r_trap=None):
  pts0 = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
  n = pts0.shape[0]
  if (n == 0) or (att_xyz.shape[0] == 0):
    return np.full(n, -1, dtype=np.int32)
  if (att_xyz.shape[0] == 1):
    return np.full(n, int(att_global_ids[0]), dtype=np.int32)

  cur = pts0.copy()
  assigned = np.full(n, -1, dtype=np.int32)
  active = np.arange(n, dtype=np.int32)
  if (r_trap is not None):
    cap_r = np.asarray(r_trap, dtype=np.float64)
  else:
    dm_aa = np.linalg.norm(att_xyz[:, None, :] - att_xyz[None, :, :], axis=2)
    np.fill_diagonal(dm_aa, np.inf)
    cap_r = np.clip(0.18 * np.min(dm_aa, axis=1), 0.14, 0.34 if field.is_analytical else 0.40)
  has_ga = (grid_att is not None) and (box_spec is not None)
  if has_ga:
    gnx, gny, gnz = grid_att.shape
    gr0 = box_spec['r0']
    gJ = box_spec['J']
    gpbc = box_spec.get('pbc') or (False, False, False)
    gushape = box_spec.get('unique_shape')
    g_any_pbc = bool(any(gpbc) and (gushape is not None))

  for step_i in range(max_steps):
    if (active.size == 0):
      break
    d_mat = np.linalg.norm(cur[:, None, :] - att_xyz[None, :, :], axis=2)
    best_loc = np.argmin(d_mat, axis=1)
    min_d = d_mat[np.arange(active.size), best_loc]

    hit = (min_d <= cap_r[best_loc])
    done = hit.copy()
    if np.any(hit):
      assigned[active[hit]] = att_global_ids[best_loc[hit]]

    if has_ga and (step_i >= 10):
      rem = ~hit
      if np.any(rem):
        disp = np.linalg.norm(cur[rem] - pts0[active[rem]], axis=1)
        sc = np.dot(cur[rem] - gr0[None, :], gJ.T)
        if g_any_pbc:
          for d_ax in range(3):
            if gpbc[d_ax]:
              sc[:, d_ax] = np.mod(sc[:, d_ax], float(gushape[d_ax]))
        in_b = (
          (sc[:, 0] >= 0.0) & (sc[:, 0] <= gnx - 1.001) &
          (sc[:, 1] >= 0.0) & (sc[:, 1] <= gny - 1.001) &
          (sc[:, 2] >= 0.0) & (sc[:, 2] <= gnz - 1.001)
        )
        i0 = np.clip(np.floor(sc[:, 0]).astype(np.int32), 0, max(0, gnx - 2))
        j0 = np.clip(np.floor(sc[:, 1]).astype(np.int32), 0, max(0, gny - 2))
        k0 = np.clip(np.floor(sc[:, 2]).astype(np.int32), 0, max(0, gnz - 2))
        c000 = grid_att[i0, j0, k0]
        unanim = (
          in_b & (c000 >= 0) & (disp >= 1.10) & (min_d[rem] <= 1.25)
          & (grid_att[i0 + 1, j0, k0] == c000)
          & (grid_att[i0, j0 + 1, k0] == c000)
          & (grid_att[i0 + 1, j0 + 1, k0] == c000)
          & (grid_att[i0, j0, k0 + 1] == c000)
          & (grid_att[i0 + 1, j0, k0 + 1] == c000)
          & (grid_att[i0, j0 + 1, k0 + 1] == c000)
          & (grid_att[i0 + 1, j0 + 1, k0 + 1] == c000)
        )
        if np.any(unanim):
          ri = np.flatnonzero(rem)[unanim]
          assigned[active[ri]] = c000[unanim]
          done[ri] = True

    if np.any(done):
      keep = ~done
      active = active[keep]
      cur = cur[keep]
      min_d = min_d[keep]
      if (active.size == 0):
        break

    if (step_i < 12):
      ds_cap = 0.045
    elif (step_i < 34):
      ds_cap = 0.100
    else:
      ds_cap = 0.18
    ds = np.minimum(ds_cap, np.maximum(0.020, 0.34 * min_d))
    _, g1 = field.evaluate(cur, need_hess=False)
    u1 = g1 / np.maximum(np.linalg.norm(g1, axis=1, keepdims=True), 1e-30)
    if (step_i < 42):
      _, g2 = field.evaluate(cur + (0.5 * ds)[:, None] * u1, need_hess=False)
      u2 = g2 / np.maximum(np.linalg.norm(g2, axis=1, keepdims=True), 1e-30)
      cur = cur + ds[:, None] * u2
    else:
      cur = cur + ds[:, None] * u1

  if (active.size > 0):
    if has_ga:
      sc = np.dot(cur - gr0[None, :], gJ.T)
      if g_any_pbc:
        for d_ax in range(3):
          if gpbc[d_ax]:
            sc[:, d_ax] = np.mod(sc[:, d_ax], float(gushape[d_ax]))
      ir = np.clip(np.rint(sc[:, 0]).astype(np.int32), 0, gnx - 1)
      jr = np.clip(np.rint(sc[:, 1]).astype(np.int32), 0, gny - 1)
      kr = np.clip(np.rint(sc[:, 2]).astype(np.int32), 0, gnz - 1)
      ga_val = grid_att[ir, jr, kr]
      ok_ga = (ga_val >= 0)
      if np.any(ok_ga):
        assigned[active[ok_ga]] = ga_val[ok_ga]
        active = active[~ok_ga]
        cur = cur[~ok_ga]
    if (active.size > 0):
      d_mat = np.linalg.norm(cur[:, None, :] - att_xyz[None, :, :], axis=2)
      best_loc = np.argmin(d_mat, axis=1)
      assigned[active] = att_global_ids[best_loc]

  return assigned


def _red_green_subdivide_band(V, N, F, band_tri_mask, edge_t_overrides=None, return_quads=False):
  if (not np.any(band_tri_mask)):
    empty_b = np.zeros(0, dtype=np.bool_)
    return (V, N, F, [], empty_b, []) if return_quads else (V, N, F, [], empty_b)
  band_idx = np.flatnonzero(band_tri_mask)
  edge_mid = {}
  edge_parents = []
  edge_in_band = []
  u_list = []
  v_list = []
  n_orig = V.shape[0]
  for ti in band_idx:
    i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
    for a, b in ((i0, i1), (i1, i2), (i2, i0)):
      key = (a, b) if (a < b) else (b, a)
      if (key not in edge_mid):
        edge_mid[key] = n_orig + len(u_list)
        edge_parents.append(key)
        edge_in_band.append(True)
        u_list.append(key[0])
        v_list.append(key[1])
  u_arr = np.array(u_list, dtype=np.int32)
  v_arr = np.array(v_list, dtype=np.int32)
  if edge_t_overrides:
    t_arr = np.array([float(edge_t_overrides.get(e, 0.5)) for e in edge_parents], dtype=np.float64)
    V_new = np.vstack([V, (1.0 - t_arr)[:, None] * V[u_arr] + t_arr[:, None] * V[v_arr]])
  else:
    t_arr = None
    V_new = np.vstack([V, 0.5 * (V[u_arr] + V[v_arr])])
  if (N is not None):
    nm = ((1.0 - t_arr)[:, None] * N[u_arr] + t_arr[:, None] * N[v_arr]) if (t_arr is not None) else (N[u_arr] + N[v_arr])
    nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-30)
    N_new = np.vstack([N, nm])
  else:
    N_new = None

  touched_v = np.zeros(n_orig, dtype=np.bool_)
  touched_v[u_arr] = True
  touched_v[v_arr] = True
  cand_mask = (
    (touched_v[F[:, 0]] & touched_v[F[:, 1]])
    | (touched_v[F[:, 1]] & touched_v[F[:, 2]])
    | (touched_v[F[:, 2]] & touched_v[F[:, 0]])
  )
  keep_F = F[~cand_mask]
  k_off = keep_F.shape[0]
  cand_idx = np.flatnonzero(cand_mask)
  sub_tris = []
  quad_records = []
  for ti in cand_idx:
    i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
    m01 = edge_mid.get((i0, i1) if (i0 < i1) else (i1, i0), -1)
    m12 = edge_mid.get((i1, i2) if (i1 < i2) else (i2, i1), -1)
    m20 = edge_mid.get((i2, i0) if (i2 < i0) else (i0, i2), -1)
    ns = (m01 >= 0) + (m12 >= 0) + (m20 >= 0)
    if (ns == 0):
      sub_tris.append((i0, i1, i2))
    elif (ns == 3):
      if return_quads:
        quad_records.append((3, k_off + len(sub_tris), i0, i1, i2, m01, m12, m20))
      sub_tris.append((i0, m01, m20))
      sub_tris.append((i1, m12, m01))
      sub_tris.append((i2, m20, m12))
      sub_tris.append((m01, m12, m20))
    elif (ns == 1):
      if (m01 >= 0):
        sub_tris.append((i0, m01, i2))
        sub_tris.append((m01, i1, i2))
      elif (m12 >= 0):
        sub_tris.append((i1, m12, i0))
        sub_tris.append((m12, i2, i0))
      else:
        sub_tris.append((i2, m20, i1))
        sub_tris.append((m20, i0, i1))
    else:
      if (m01 < 0):
        u, v, w, m_vw, m_wu = i0, i1, i2, m12, m20
      elif (m12 < 0):
        u, v, w, m_vw, m_wu = i1, i2, i0, m20, m01
      else:
        u, v, w, m_vw, m_wu = i2, i0, i1, m01, m12
      sub_tris.append((w, m_wu, m_vw))
      if return_quads:
        quad_records.append((2, k_off + len(sub_tris), u, v, m_vw, m_wu, -1, -1))
      if (np.linalg.norm(V_new[u] - V_new[m_vw]) <= np.linalg.norm(V_new[v] - V_new[m_wu])):
        sub_tris.append((u, v, m_vw))
        sub_tris.append((u, m_vw, m_wu))
      else:
        sub_tris.append((u, v, m_wu))
        sub_tris.append((v, m_vw, m_wu))
  F_new = np.vstack([keep_F, np.array(sub_tris, dtype=np.int32)]) if sub_tris else keep_F
  eb_arr = np.array(edge_in_band, dtype=np.bool_)
  return (V_new, N_new, F_new, edge_parents, eb_arr, quad_records) if return_quads else (V_new, N_new, F_new, edge_parents, eb_arr)


def _build_ias_obb_locator(basin_surfaces):
  if (not basin_surfaces):
    return None
  app = vtk.vtkAppendPolyData()
  n_added = 0
  for s in basin_surfaces:
    pd_s = _surface_to_polydata(s['vertices'], s['triangles'])
    if (pd_s is not None) and (pd_s.GetNumberOfPolys() > 0):
      try:
        app.AddInputData(pd_s)
      except AttributeError:
        app.AddInput(pd_s)
      n_added += 1
  if (n_added == 0):
    return None
  app.Update()
  obb = vtk.vtkOBBTree()
  obb.SetDataSet(app.GetOutput())
  obb.BuildLocator()
  return obb


def _split_isosurface_for_attractor(surf_pd, field, cps, target_cp_idx,
                                    grid_att=None, box_spec=None, cached_vert_att=None,
                                    basin_surfaces=None, ias_obb=None, target_ias_obb=None,
                                    rho_3d=None, accuracy='Medium', rough=False):
  tri_f = vtk.vtkTriangleFilter()
  _set_vtk_input(tri_f, surf_pd)
  tri_f.Update()
  tpd = tri_f.GetOutput()

  n_pts0 = tpd.GetNumberOfPoints()
  n_tris0 = tpd.GetNumberOfPolys()
  if (n_pts0 == 0) or (n_tris0 == 0):
    return (None, None, None)

  V = numpy_support.vtk_to_numpy(tpd.GetPoints().GetData()).astype(np.float64, copy=True)
  norm_vtk = tpd.GetPointData().GetNormals()
  if (norm_vtk is not None) and (norm_vtk.GetNumberOfTuples() == n_pts0):
    N = numpy_support.vtk_to_numpy(norm_vtk).astype(np.float64, copy=True)
  else:
    N = None

  polys = tpd.GetPolys()
  if hasattr(polys, 'GetConnectivityArray') and (polys.GetConnectivityArray() is not None):
    conn_np = numpy_support.vtk_to_numpy(polys.GetConnectivityArray())
    if (conn_np.size == 3 * n_tris0):
      F = conn_np.reshape(n_tris0, 3).astype(np.int32, copy=True)
    else:
      tris_list = []
      id_list = vtk.vtkIdList()
      polys.InitTraversal()
      while polys.GetNextCell(id_list):
        if (id_list.GetNumberOfIds() == 3):
          tris_list.append((id_list.GetId(0), id_list.GetId(1), id_list.GetId(2)))
      F = np.array(tris_list, dtype=np.int32)
  else:
    raw_polys = numpy_support.vtk_to_numpy(polys.GetData())
    if (raw_polys.size == 4 * n_tris0):
      F = raw_polys.reshape(n_tris0, 4)[:, 1:4].astype(np.int32, copy=True)
    else:
      tris_list = []
      id_list = vtk.vtkIdList()
      polys.InitTraversal()
      while polys.GetNextCell(id_list):
        if (id_list.GetNumberOfIds() == 3):
          tris_list.append((id_list.GetId(0), id_list.GetId(1), id_list.GetId(2)))
      F = np.array(tris_list, dtype=np.int32)

  att_entries = [(i, cp['xyz']) for i, cp in enumerate(cps) if cp['type'] in ('NCP', 'NNA')]
  if (not att_entries):
    return (None, None, None)
  t_id = int(target_cp_idx)
  has_ga = (grid_att is not None) and (box_spec is not None)

  # Fast interactive preview mode (smooth trilinear indicator cut on grid_att, zero field evaluations)
  if rough and has_ga:
    ind_3d = (grid_att == t_id).astype(np.float64)
    f_val = _trilinear_interp_grid(ind_3d, box_spec, V)
    inside = (f_val >= 0.5)
    if (not np.any(inside)):
      return (None, tpd, None)
    if np.all(inside):
      return (tpd, None, None)
    cnt = inside[F[:, 0]].astype(np.int32) + inside[F[:, 1]].astype(np.int32) + inside[F[:, 2]].astype(np.int32)
    mixed_idx = np.flatnonzero((cnt == 1) | (cnt == 2))
    edge_map = {}
    a_in_list = []
    b_out_list = []
    for ti in mixed_idx:
      i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
      for u, v in ((i0, i1), (i1, i2), (i2, i0)):
        if (inside[u] != inside[v]):
          key = (u, v) if (u < v) else (v, u)
          if (key not in edge_map):
            edge_map[key] = n_pts0 + len(a_in_list)
            if inside[u]:
              a_in_list.append(u)
              b_out_list.append(v)
            else:
              a_in_list.append(v)
              b_out_list.append(u)
    if a_in_list:
      a_arr = np.array(a_in_list, dtype=np.int32)
      b_arr = np.array(b_out_list, dtype=np.int32)
      fa = f_val[a_arr]
      fb = f_val[b_arr]
      t_star = np.clip((fa - 0.5) / np.maximum(fa - fb, 1e-6), 0.02, 0.98)
      v_cut = (1.0 - t_star)[:, None] * V[a_arr] + t_star[:, None] * V[b_arr]
      V_all = np.vstack([V, v_cut])
      if (N is not None):
        n_cut_vec = (1.0 - t_star)[:, None] * N[a_arr] + t_star[:, None] * N[b_arr]
        N_all = np.vstack([N, n_cut_vec / np.maximum(np.linalg.norm(n_cut_vec, axis=1, keepdims=True), 1e-30)])
      else:
        N_all = None
    else:
      V_all, N_all = V, N
    tris_in = [F[cnt == 3]]
    tris_out = [F[cnt == 0]]
    extra_in = []
    extra_out = []
    for ti in mixed_idx:
      i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
      if (int(cnt[ti]) == 1):
        u, v, w = (i0, i1, i2) if inside[i0] else ((i1, i2, i0) if inside[i1] else (i2, i0, i1))
        c_uv = edge_map[(u, v) if (u < v) else (v, u)]
        c_uw = edge_map[(u, w) if (u < w) else (w, u)]
        extra_in.append((u, c_uv, c_uw))
        extra_out.append((c_uv, v, w))
        extra_out.append((c_uv, w, c_uw))
      else:
        u, v, w = (i0, i1, i2) if (not inside[i2]) else ((i1, i2, i0) if (not inside[i0]) else (i2, i0, i1))
        c_vw = edge_map[(v, w) if (v < w) else (w, v)]
        c_uw = edge_map[(u, w) if (u < w) else (w, u)]
        extra_in.append((u, v, c_vw))
        extra_in.append((u, c_vw, c_uw))
        extra_out.append((c_uw, c_vw, w))
    if extra_in:
      tris_in.append(np.array(extra_in, dtype=np.int32))
    if extra_out:
      tris_out.append(np.array(extra_out, dtype=np.int32))
    F_in = np.vstack([a for a in tris_in if a.shape[0] > 0]) if any(a.shape[0] > 0 for a in tris_in) else np.zeros((0, 3), dtype=np.int32)
    F_out = np.vstack([a for a in tris_out if a.shape[0] > 0]) if any(a.shape[0] > 0 for a in tris_out) else np.zeros((0, 3), dtype=np.int32)
    pd_in = _build_polydata_with_normals(V_all, F_in, normals_arr=N_all) if (F_in.shape[0] > 0) else None
    pd_out = _build_polydata_with_normals(V_all, F_out, normals_arr=N_all) if (F_out.shape[0] > 0) else None
    return (pd_in, pd_out, None)

  any_pbc_sp, pbc_sp, _, _, _, ushape_sp, L_sp = _field_pbc_info(field, box_spec=box_spec)
  att_global_base = np.array([i for i, _ in att_entries], dtype=np.int32)
  att_xyz_base = np.array([xyz for _, xyz in att_entries], dtype=np.float64)
  bcp_xyz_base = np.array([cp['xyz'] for cp in cps if cp['type'] == 'BCP'], dtype=np.float64)
  non_att_xyz_base = np.array([cp['xyz'] for cp in cps if cp['type'] not in ('NCP', 'NNA')], dtype=np.float64)
  if any_pbc_sp:
    bcp_xyz = _expand_periodic_targets(bcp_xyz_base, field=field, max_shell=1, box_spec=box_spec)[0] if (bcp_xyz_base.shape[0] > 0) else bcp_xyz_base
    non_att_xyz = _expand_periodic_targets(non_att_xyz_base, field=field, max_shell=1, box_spec=box_spec)[0] if (non_att_xyz_base.shape[0] > 0) else non_att_xyz_base
  else:
    bcp_xyz = bcp_xyz_base
    non_att_xyz = non_att_xyz_base
  if (bcp_xyz.shape[0] > 0):
    d_min_bcp = np.min(np.linalg.norm(att_xyz_base[:, None, :] - bcp_xyz[None, :, :], axis=2), axis=1)
    r_trap_base = np.clip(0.45 * d_min_bcp, 0.14, 0.35)
  elif (att_xyz_base.shape[0] > 1):
    dm_aa = np.linalg.norm(att_xyz_base[:, None, :] - att_xyz_base[None, :, :], axis=2)
    np.fill_diagonal(dm_aa, np.inf)
    r_trap_base = np.clip(0.18 * np.min(dm_aa, axis=1), 0.14, 0.34 if field.is_analytical else 0.40)
  else:
    r_trap_base = np.full(att_xyz_base.shape[0], 0.30, dtype=np.float64)
  if (non_att_xyz.shape[0] > 0):
    d_min_crit = np.min(np.linalg.norm(att_xyz_base[:, None, :] - non_att_xyz[None, :, :], axis=2), axis=1)
    r_core_base = np.maximum(r_trap_base, np.clip(0.68 * d_min_crit, 0.16, 0.88))
  else:
    r_core_base = r_trap_base.copy()
  if any_pbc_sp:
    att_xyz, att_global_ids, r_trap = _expand_periodic_targets(
      att_xyz_base, att_global_base, extras=r_trap_base, field=field, max_shell=1, box_spec=box_spec
    )
    _, _, r_core = _expand_periodic_targets(
      att_xyz_base, att_global_base, extras=r_core_base, field=field, max_shell=1, box_spec=box_spec
    )
  else:
    att_xyz, att_global_ids, r_trap, r_core = (att_xyz_base, att_global_base, r_trap_base, r_core_base)

  # Build or reuse OBB locator strictly for target_cp_idx's own bounding IAS patches (never unrelated sheets or outer fins)
  med_edge0 = float(np.median(np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1))) if (F.shape[0] > 0) else 0.35
  if has_ga:
    step_norms0 = np.linalg.norm(box_spec['A'], axis=0)
    min_h = max(float(np.min(step_norms0)), 1e-3)
    max_h = max(float(np.max(step_norms0)), 1e-3)
  else:
    min_h = med_edge0
    max_h = med_edge0
  ias_band_rad = max(0.95, 2.2 * med_edge0, 1.25 * max_h)

  def _expand_sheets_periodic_bbox(sheet_list, pad_rad):
    if (not any_pbc_sp) or (L_sp is None) or (not sheet_list):
      return sheet_list
    vmin_p = V.min(axis=0) - pad_rad
    vmax_p = V.max(axis=0) + pad_rad
    s_meta = []
    for s in sheet_list:
      Vs, Fs = s['vertices'], s['triangles']
      if (Vs.shape[0] > 0) and (Fs.shape[0] > 0):
        s_meta.append((s, Vs, Fs, Vs.min(axis=0), Vs.max(axis=0)))
    if (not s_meta):
      return sheet_list
    rx = (-1, 0, 1) if pbc_sp[0] else (0,)
    ry = (-1, 0, 1) if pbc_sp[1] else (0,)
    rz = (-1, 0, 1) if pbc_sp[2] else (0,)
    out_sh = list(sheet_list)
    for sx in rx:
      for sy in ry:
        for sz in rz:
          if (sx == 0) and (sy == 0) and (sz == 0):
            continue
          sh_v = sx * L_sp[:, 0] + sy * L_sp[:, 1] + sz * L_sp[:, 2]
          for _, Vs, Fs, b0, b1 in s_meta:
            if np.all(((b1 + sh_v) >= vmin_p) & ((b0 + sh_v) <= vmax_p)):
              out_sh.append({'vertices': Vs + sh_v[None, :], 'triangles': Fs})
    return out_sh

  t_sheets = None
  other_merged_sheets = None
  merge_eps_eff = None
  has_ias_att = bool(basin_surfaces) and any(('att_indices' in s) for s in basin_surfaces)
  is_merged_ias = has_ias_att and any((s.get('merge_eps') is not None) for s in basin_surfaces)
  if basin_surfaces:
    if has_ias_att:
      t_sheets = [s for s in basin_surfaces if (t_id in s.get('att_indices', ()))]
      if is_merged_ias:
        other_merged_sheets = [s for s in basin_surfaces if (t_id not in s.get('att_indices', ()))]
        for s in basin_surfaces:
          if ('merge_eps' in s) and (s['merge_eps'] is not None):
            merge_eps_eff = float(s['merge_eps'])
            break
        if (merge_eps_eff is None):
          merge_eps_eff = 0.022
    else:
      t_sheets = list(basin_surfaces)

  if any_pbc_sp and t_sheets:
    t_sheets = _expand_sheets_periodic_bbox(t_sheets, ias_band_rad)
  if any_pbc_sp and is_merged_ias and other_merged_sheets:
    other_merged_sheets = _expand_sheets_periodic_bbox(other_merged_sheets, max(2.0 * float(merge_eps_eff or 0.022), 0.12))

  obb_use = None if (any_pbc_sp and t_sheets) else target_ias_obb
  if (obb_use is None) and basin_surfaces:
    if t_sheets:
      obb_use = _build_ias_obb_locator(t_sheets)
    elif (not has_ias_att):
      obb_use = ias_obb if (ias_obb is not None) else _build_ias_obb_locator(basin_surfaces)

  fn_build_ts, fn_closest_ts, _, _ = _get_ias_merge_backends()
  dummy_n = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)

  def _make_sheet_dist_query(sheet_list, max_rad):
    if (not sheet_list):
      return None
    s_Vb, s_Fb, s_fnb = [], [], []
    s_off = 0
    for s in sheet_list:
      Vs, Fs = s['vertices'], s['triangles']
      if (Fs.shape[0] == 0):
        continue
      fns = np.cross(Vs[Fs[:, 1]] - Vs[Fs[:, 0]], Vs[Fs[:, 2]] - Vs[Fs[:, 0]])
      fls = np.linalg.norm(fns, axis=1)
      oks = (fls > 1e-10)
      if np.any(oks):
        s_Vb.append(Vs)
        s_Fb.append(Fs[oks] + s_off)
        s_fnb.append(fns[oks] / fls[oks, None])
        s_off += Vs.shape[0]
    if (not s_Fb):
      return None
    s_V = np.vstack(s_Vb)
    s_F = np.vstack(s_Fb)
    s_fn = np.vstack(s_fnb)
    s_own = np.zeros(s_F.shape[0], dtype=np.int32)
    s_min = np.minimum(s_V.min(axis=0), V.min(axis=0)) - (max_rad + 0.4)
    s_max = np.maximum(s_V.max(axis=0), V.max(axis=0)) + (max_rad + 0.4)
    s_invc = 1.0 / 0.55
    s_nx = max(1, int(math.ceil((s_max[0] - s_min[0]) * s_invc)) + 1)
    s_ny = max(1, int(math.ceil((s_max[1] - s_min[1]) * s_invc)) + 1)
    s_nz = max(1, int(math.ceil((s_max[2] - s_min[2]) * s_invc)) + 1)
    s_offs, s_ctris = fn_build_ts(s_V, s_F, max_rad, s_min, s_invc, s_nx, s_ny, s_nz)

    def _q_dist(pts_q):
      nq_t = pts_q.shape[0]
      if (nq_t == 0):
        return np.zeros(0, dtype=np.float64)
      dn = np.broadcast_to(dummy_n, (nq_t, 3))
      ds_t, _, _ = fn_closest_ts(
        pts_q, dn, -1, s_V, s_F, s_fn, s_own,
        s_min, s_invc, s_nx, s_ny, s_nz, s_offs, s_ctris, max_rad, 0.0
      )
      return ds_t

    return _q_dist

  ts_query_fn = _make_sheet_dist_query(t_sheets, ias_band_rad)
  other_rad = max(2.0 * float(merge_eps_eff or 0.022), 0.12)
  other_query_fn = _make_sheet_dist_query(other_merged_sheets, other_rad) if is_merged_ias else None

  if has_ga:
    nx, ny, nz = grid_att.shape
    n_ero = max(2, min(6, int(math.ceil(0.95 / min_h))))
    m_t = (grid_att == t_id)
    dil = m_t.copy()
    ero = m_t.copy()
    for _ in range(n_ero):
      nd = dil.copy()
      ne = ero.copy()
      for ax in range(3):
        sa = [slice(None)] * 3
        sb = [slice(None)] * 3
        sa[ax] = slice(0, -1)
        sb[ax] = slice(1, None)
        nd[tuple(sa)] |= dil[tuple(sb)]
        nd[tuple(sb)] |= dil[tuple(sa)]
        ne[tuple(sa)] &= ero[tuple(sb)]
        ne[tuple(sb)] &= ero[tuple(sa)]
        if any_pbc_sp and pbc_sp[ax]:
          s0_p, sN_p = [slice(None)] * 3, [slice(None)] * 3
          s0_p[ax], sN_p[ax] = 0, -1
          nd[tuple(s0_p)] |= nd[tuple(sN_p)]
          nd[tuple(sN_p)] = nd[tuple(s0_p)]
          ne[tuple(s0_p)] &= ne[tuple(sN_p)]
          ne[tuple(sN_p)] = ne[tuple(s0_p)]
      dil, ero = nd, ne
    dil_wide = dil.copy()
    for ax in range(3):
      sa = [slice(None)] * 3
      sb = [slice(None)] * 3
      sa[ax] = slice(0, -1)
      sb[ax] = slice(1, None)
      dil_wide[tuple(sa)] |= dil[tuple(sb)]
      dil_wide[tuple(sb)] |= dil[tuple(sa)]
      if any_pbc_sp and pbc_sp[ax]:
        s0_p, sN_p = [slice(None)] * 3, [slice(None)] * 3
        s0_p[ax], sN_p[ax] = 0, -1
        dil_wide[tuple(s0_p)] |= dil_wide[tuple(sN_p)]
        dil_wide[tuple(sN_p)] = dil_wide[tuple(s0_p)]

    has_r3d = (rho_3d is not None) and (rho_3d.shape == grid_att.shape)
    if (nx >= 2) and (ny >= 2) and (nz >= 2):
      g000 = grid_att[:-1, :-1, :-1]
      unanim8 = (
        (g000 >= 0)
        & (grid_att[1:, :-1, :-1] == g000)
        & (grid_att[:-1, 1:, :-1] == g000)
        & (grid_att[1:, 1:, :-1] == g000)
        & (grid_att[:-1, :-1, 1:] == g000)
        & (grid_att[1:, :-1, 1:] == g000)
        & (grid_att[:-1, 1:, 1:] == g000)
        & (grid_att[1:, 1:, 1:] == g000)
      )
      if has_r3d:
        r_min8 = np.minimum.reduce([
          rho_3d[:-1, :-1, :-1], rho_3d[1:, :-1, :-1],
          rho_3d[:-1, 1:, :-1], rho_3d[1:, 1:, :-1],
          rho_3d[:-1, :-1, 1:], rho_3d[1:, :-1, 1:],
          rho_3d[:-1, 1:, 1:], rho_3d[1:, 1:, 1:],
        ])
        c_ok = unanim8 & (r_min8 >= 1.2e-2)
      else:
        v_ero_att = np.full((nx, ny, nz), -1, dtype=np.int32)
        if (nx >= 4) and (ny >= 4) and (nz >= 4):
          center_ga = grid_att[1:-1, 1:-1, 1:-1]
          same27 = (center_ga >= 0)
          for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
              for dk in (-1, 0, 1):
                if (di == 0) and (dj == 0) and (dk == 0):
                  continue
                same27 &= (grid_att[1 + di:nx - 1 + di, 1 + dj:ny - 1 + dj, 1 + dk:nz - 1 + dk] == center_ga)
          v_ero_att[1:-1, 1:-1, 1:-1] = np.where(same27, center_ga, -1)
        c_ok = (
          (v_ero_att[:-1, :-1, :-1] >= 0) & (v_ero_att[1:, :-1, :-1] >= 0)
          & (v_ero_att[:-1, 1:, :-1] >= 0) & (v_ero_att[1:, 1:, :-1] >= 0)
          & (v_ero_att[:-1, :-1, 1:] >= 0) & (v_ero_att[1:, :-1, 1:] >= 0)
          & (v_ero_att[:-1, 1:, 1:] >= 0) & (v_ero_att[1:, 1:, 1:] >= 0)
        )
      cell_cert = np.where(c_ok, g000, -1)
    else:
      cell_cert = None

    def _query_cell_cert(pts):
      if (cell_cert is None):
        return np.full(pts.shape[0], -1, dtype=np.int32)
      sc = np.dot(pts - box_spec['r0'][None, :], box_spec['J'].T)
      if any_pbc_sp:
        for d_ax in range(3):
          if pbc_sp[d_ax]:
            sc[:, d_ax] = np.mod(sc[:, d_ax], float(ushape_sp[d_ax]))
      ib = (
        (sc[:, 0] >= 0.0) & (sc[:, 0] <= nx - 1.001) &
        (sc[:, 1] >= 0.0) & (sc[:, 1] <= ny - 1.001) &
        (sc[:, 2] >= 0.0) & (sc[:, 2] <= nz - 1.001)
      )
      i0 = np.clip(np.floor(sc[:, 0]).astype(np.int32), 0, max(0, nx - 2))
      j0 = np.clip(np.floor(sc[:, 1]).astype(np.int32), 0, max(0, ny - 2))
      k0 = np.clip(np.floor(sc[:, 2]).astype(np.int32), 0, max(0, nz - 2))
      out_c = cell_cert[i0, j0, k0]
      return np.where(ib, out_c, -1)

    def _voxel_masks(pts):
      sc = np.dot(pts - box_spec['r0'][None, :], box_spec['J'].T)
      if any_pbc_sp:
        for d_ax in range(3):
          if pbc_sp[d_ax]:
            sc[:, d_ax] = np.mod(sc[:, d_ax], float(ushape_sp[d_ax]))
      ib = (
        (sc[:, 0] >= 0.0) & (sc[:, 0] <= nx - 1.001) &
        (sc[:, 1] >= 0.0) & (sc[:, 1] <= ny - 1.001) &
        (sc[:, 2] >= 0.0) & (sc[:, 2] <= nz - 1.001)
      )
      i0 = np.clip(np.floor(sc[:, 0]).astype(np.int32), 0, max(0, nx - 2))
      j0 = np.clip(np.floor(sc[:, 1]).astype(np.int32), 0, max(0, ny - 2))
      k0 = np.clip(np.floor(sc[:, 2]).astype(np.int32), 0, max(0, nz - 2))
      din = (
        ib & ero[i0, j0, k0] & ero[i0 + 1, j0, k0] & ero[i0, j0 + 1, k0] & ero[i0 + 1, j0 + 1, k0]
        & ero[i0, j0, k0 + 1] & ero[i0 + 1, j0, k0 + 1] & ero[i0, j0 + 1, k0 + 1] & ero[i0 + 1, j0 + 1, k0 + 1]
      )
      near = (
        (~ib) | dil[i0, j0, k0] | dil[i0 + 1, j0, k0] | dil[i0, j0 + 1, k0] | dil[i0 + 1, j0 + 1, k0]
        | dil[i0, j0, k0 + 1] | dil[i0 + 1, j0, k0 + 1] | dil[i0, j0 + 1, k0 + 1] | dil[i0 + 1, j0 + 1, k0 + 1]
      )
      near_wide = (
        (~ib) | dil_wide[i0, j0, k0] | dil_wide[i0 + 1, j0, k0] | dil_wide[i0, j0 + 1, k0] | dil_wide[i0 + 1, j0 + 1, k0]
        | dil_wide[i0, j0, k0 + 1] | dil_wide[i0 + 1, j0, k0 + 1] | dil_wide[i0, j0 + 1, k0 + 1] | dil_wide[i0 + 1, j0 + 1, k0 + 1]
      )
      return (din, near, near_wide)

  safe_cert_ias = max(0.38, 0.70 * max_h)

  r_trap2 = r_trap * r_trap
  att_xyz_c = np.ascontiguousarray(att_xyz, dtype=np.float64)
  att_norm2_sp = np.sum(att_xyz_c * att_xyz_c, axis=1)[None, :]
  att_ids_c = np.ascontiguousarray(att_global_ids, dtype=np.int32)
  r_trap2_c = np.ascontiguousarray(r_trap2, dtype=np.float64)
  r_core_c = np.ascontiguousarray(r_core, dtype=np.float64)
  hot_sp_fns = _get_qtaim_hot_numba_fns() if isinstance(field, SplineGridDensityField) else None

  def _trace_attractors(pts, max_steps=64):
    pts_in = np.ascontiguousarray(np.asarray(pts, dtype=np.float64).reshape(-1, 3), dtype=np.float64)
    n_p = pts_in.shape[0]
    if (n_p == 0):
      return np.zeros(0, dtype=np.int32)
    if (hot_sp_fns is not None):
      nb_att = hot_sp_fns['trace_spline_attractors']
      r0_c = np.ascontiguousarray(field.r0, dtype=np.float64)
      J_c = np.ascontiguousarray(field.J, dtype=np.float64)
      fnx, fny, fnz = int(field.ngrid[0]), int(field.ngrid[1]), int(field.ngrid[2])
      fpx, fpy, fpz = bool(field.pbc[0]), bool(field.pbc[1]), bool(field.pbc[2])
      out_res = np.full(n_p, -1, dtype=np.int32)
      threads = _config['threads']
      if (n_p <= 256) or (threads <= 1):
        nb_att(
          pts_in, 0, n_p,
          field.coeffs, r0_c, J_c, fnx, fny, fnz, fpx, fpy, fpz, bool(field._use_log), float(field._eps0),
          att_xyz_c, att_ids_c, r_trap2_c, r_core_c, int(max_steps), out_res
        )
      else:
        blk = max(256, (n_p + max(1, threads) - 1) // max(1, threads))
        _run_numpy_slices(
          n_p, threads,
          lambda s0, s1: nb_att(
            pts_in, int(s0), int(s1),
            field.coeffs, r0_c, J_c, fnx, fny, fnz, fpx, fpy, fpz, bool(field._use_log), float(field._eps0),
            att_xyz_c, att_ids_c, r_trap2_c, r_core_c, int(max_steps), out_res
          ),
          blk=blk, use_blas=False
        )
      return out_res

    cur = pts_in.copy()
    res = np.full(n_p, -1, dtype=np.int32)
    act = np.arange(n_p, dtype=np.int32)
    for step_i in range(max_steps):
      if (act.size == 0):
        break
      d2_mat = np.maximum(0.0, np.sum(cur * cur, axis=1, keepdims=True) + att_norm2_sp - 2.0 * np.dot(cur, att_xyz_c.T))
      bl = np.argmin(d2_mat, axis=1)
      md2 = d2_mat[np.arange(act.size), bl]
      hit = (md2 <= r_trap2[bl])
      done = hit.copy()
      if np.any(hit):
        res[act[hit]] = att_global_ids[bl[hit]]
      if has_ga and (step_i >= 20):
        rem_mask = ~done
        if np.any(rem_mask):
          ri_all = np.flatnonzero(rem_mask)
          disp_d = cur[ri_all] - pts_in[act[ri_all]]
          min_disp = max(0.80, 1.35 * min_h)
          far_ok = (np.sum(disp_d * disp_d, axis=1) >= (min_disp * min_disp))
          if np.any(far_ok):
            ci_idx = ri_all[far_ok]
            cc_vals = _query_cell_cert(cur[ci_idx])
            ok_c = (cc_vals >= 0)
            if np.any(ok_c) and (ts_query_fn is not None):
              ok_sub = np.flatnonzero(ok_c)
              dq_c = ts_query_fn(cur[ci_idx[ok_sub]])
              ok_c[ok_sub] = (dq_c >= safe_cert_ias)
            if np.any(ok_c):
              hit_ci = ci_idx[ok_c]
              res[act[hit_ci]] = cc_vals[ok_c]
              done[hit_ci] = True
      if np.any(done):
        keep = ~done
        act = act[keep]
        cur = cur[keep]
        bl = bl[keep]
        md2 = md2[keep]
        if (act.size == 0):
          break
      md = np.sqrt(md2)
      if (step_i < 10):
        ds_cap = 0.036
      elif (step_i < 22):
        ds_cap = 0.080
      elif (step_i < 44):
        ds_cap = 0.145
      else:
        ds_cap = 0.200
      ds = np.minimum(ds_cap, np.maximum(0.018, 0.32 * md))
      _, g1 = field.evaluate(cur, need_hess=False)
      gn1 = np.linalg.norm(g1, axis=1, keepdims=True)
      stall = (gn1[:, 0] < 1e-8)
      if np.any(stall):
        res[act[stall]] = att_global_ids[bl[stall]]
        keep_s = ~stall
        act, cur, bl, md, ds, g1, gn1 = act[keep_s], cur[keep_s], bl[keep_s], md[keep_s], ds[keep_s], g1[keep_s], gn1[keep_s]
        if (act.size == 0):
          break
      u1 = g1 / np.maximum(gn1, 1e-30)
      if (step_i >= 6):
        in_core = (md <= r_core[bl])
        if np.any(in_core):
          ic_idx = np.flatnonzero(in_core)
          to_nuc = att_xyz[bl[ic_idx]] - cur[ic_idx]
          radial_cos = np.sum(u1[ic_idx] * to_nuc, axis=1) / np.maximum(md[ic_idx], 1e-30)
          radial_ok = (radial_cos >= 0.92)
          if np.any(radial_ok):
            hit_rc = ic_idx[radial_ok]
            res[act[hit_rc]] = att_global_ids[bl[hit_rc]]
            keep_rc = np.ones(act.size, dtype=np.bool_)
            keep_rc[hit_rc] = False
            act, cur, ds, u1 = act[keep_rc], cur[keep_rc], ds[keep_rc], u1[keep_rc]
            if (act.size == 0):
              break
      _, g2 = field.evaluate(cur + (0.5 * ds)[:, None] * u1, need_hess=False)
      u2 = g2 / np.maximum(np.linalg.norm(g2, axis=1, keepdims=True), 1e-30)
      cur = cur + ds[:, None] * u2
    if (act.size > 0):
      d2_end = np.maximum(0.0, np.sum(cur * cur, axis=1, keepdims=True) + att_norm2_sp - 2.0 * np.dot(cur, att_xyz_c.T))
      res[act] = att_global_ids[np.argmin(d2_end, axis=1)]
    return res

  def _suppress_merged_tail(pts_chk, in_chk, d_ts_chk):
    if (other_query_fn is None) or (d_ts_chk is None) or (not np.any(in_chk)):
      return in_chk
    eps_m = float(merge_eps_eff or 0.022)
    cand = np.flatnonzero(in_chk & (d_ts_chk > 0.35 * eps_m))
    if (cand.size == 0):
      return in_chk
    d_oth = other_query_fn(pts_chk[cand])
    collapsed = (d_oth <= 1.15 * eps_m) & (d_ts_chk[cand] > (d_oth + 0.30 * eps_m))
    if np.any(collapsed):
      out_in = in_chk.copy()
      out_in[cand[collapsed]] = False
      return out_in
    return in_chk

  def _apply_tail_suppression(pts_chk, att_chk, d_ts_chk):
    in_raw = (att_chk == t_id)
    in_clean = _suppress_merged_tail(pts_chk, in_raw, d_ts_chk)
    if np.any(in_raw & (~in_clean)):
      att_out = att_chk.copy()
      att_out[in_raw & (~in_clean)] = -2
      return (att_out, in_clean)
    return (att_chk, in_clean)

  def _eval_inside_pts(pts_q):
    att_q = _trace_attractors(pts_q)
    in_q = (att_q == t_id)
    if (other_query_fn is not None) and (ts_query_fn is not None) and np.any(in_q):
      in_q = _suppress_merged_tail(pts_q, in_q, ts_query_fn(pts_q))
    return in_q

  d_ias_v = ts_query_fn(V) if (ts_query_fn is not None) else None
  vert_att_out = None
  if (cached_vert_att is not None) and (cached_vert_att.shape[0] == n_pts0):
    vert_att_out = cached_vert_att
    att_v = cached_vert_att.astype(np.int32, copy=True)
  elif has_ga:
    sc0 = np.dot(V - box_spec['r0'][None, :], box_spec['J'].T)
    if any_pbc_sp:
      for d_ax in range(3):
        if pbc_sp[d_ax]:
          sc0[:, d_ax] = np.mod(sc0[:, d_ax], float(ushape_sp[d_ax]))
    gi0 = np.clip(np.rint(sc0[:, 0]).astype(np.int32), 0, nx - 1)
    gj0 = np.clip(np.rint(sc0[:, 1]).astype(np.int32), 0, ny - 1)
    gk0 = np.clip(np.rint(sc0[:, 2]).astype(np.int32), 0, nz - 1)
    att_v = grid_att[gi0, gj0, gk0].astype(np.int32, copy=True)
    din0, _, near_wide0 = _voxel_masks(V)
    if (d_ias_v is not None):
      near_ias0 = (d_ias_v <= max(0.95, 1.75 * max_h, 1.50 * med_edge0))
      din0 = din0 & (~near_ias0)
      near_wide0 = near_wide0 | near_ias0
    att_v[din0] = t_id
    amb_mask = (near_wide0 | (att_v == t_id)) & (~din0)
    in_tmp = (att_v == t_id)
    c0 = in_tmp[F[:, 0]].astype(np.int32) + in_tmp[F[:, 1]].astype(np.int32) + in_tmp[F[:, 2]].astype(np.int32)
    touch_t = amb_mask[F[:, 0]] | amb_mask[F[:, 1]] | amb_mask[F[:, 2]] | (c0 == 1) | (c0 == 2)
    amb_mask[F[touch_t].ravel()] = True
    amb_mask &= (~din0)
    amb_idx = np.flatnonzero(amb_mask)
    if (amb_idx.size > 0):
      att_v[amb_idx] = _trace_attractors(V[amb_idx])
  else:
    vert_att_out = _trace_attractors(V)
    att_v = vert_att_out.copy()

  att_v, inside = _apply_tail_suppression(V, att_v, d_ias_v)

  # Locally refine straddling Marching-Cubes triangles, multi-attractor thin wedges, and saddle quads
  acc_key = str(accuracy or 'Medium').split()[0]
  target_strad_h = {'Low': 0.26, 'Medium': 0.185, 'High': 0.13, 'Ultra': 0.095}.get(acc_key, 0.185)
  n_sub = {'Low': 2, 'Medium': 3, 'High': 4, 'Ultra': 4}.get(acc_key, 3)
  n_ma_bisect = {'Low': 4, 'Medium': 5, 'High': 6, 'Ultra': 6}.get(acc_key, 5)
  tested_empty_ma_edges = set()
  for sub_i in range(n_sub):
    c_tri = inside[F[:, 0]].astype(np.int32) + inside[F[:, 1]].astype(np.int32) + inside[F[:, 2]].astype(np.int32)
    e01_2 = np.sum((V[F[:, 1]] - V[F[:, 0]]) ** 2, axis=1)
    e12_2 = np.sum((V[F[:, 2]] - V[F[:, 1]]) ** 2, axis=1)
    e20_2 = np.sum((V[F[:, 0]] - V[F[:, 2]]) ** 2, axis=1)
    max_e2_tri = np.maximum(e01_2, np.maximum(e12_2, e20_2))
    need_fine = (max_e2_tri > (target_strad_h * target_strad_h))
    strad = ((c_tri == 1) | (c_tri == 2)) & need_fine

    # Mesh proximity around current target vertices for sandwiched multi-attractor thin-wedge discovery
    ring_p_v = inside.copy()
    for _ in range(3 if (sub_i < 2) else 2):
      hit_rv = ring_p_v[F[:, 0]] | ring_p_v[F[:, 1]] | ring_p_v[F[:, 2]]
      ring_p_v[F[hit_rv].ravel()] = True
    prox_tri = ring_p_v[F[:, 0]] | ring_p_v[F[:, 1]] | ring_p_v[F[:, 2]]
    if (sub_i < 2):
      if (d_ias_v is not None):
        prox_tri = (
          prox_tri
          | (d_ias_v[F[:, 0]] <= 1.35 * med_edge0)
          | (d_ias_v[F[:, 1]] <= 1.35 * med_edge0)
          | (d_ias_v[F[:, 2]] <= 1.35 * med_edge0)
        )
      elif has_ga:
        _, _, nw_cur = _voxel_masks(V)
        prox_tri = prox_tri | nw_cur[F[:, 0]] | nw_cur[F[:, 1]] | nw_cur[F[:, 2]]

    edge_t_overrides = {}
    known_edge_att = {}

    # Vectorized interface bisection on multi-attractor non-target edges (e.g. O1|H6, C4|H6, C2|C4)
    cand_ma_tris = np.flatnonzero(prox_tri & (c_tri <= 1))
    if (cand_ma_tris.size > 0):
      ma_edge_tris = {}
      ma_keys = []
      ma_a_list = []
      ma_b_list = []
      for ti in cand_ma_tris:
        i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
        for u_r, v_r in ((i0, i1), (i1, i2), (i2, i0)):
          au, av = int(att_v[u_r]), int(att_v[v_r])
          if (au >= 0) and (av >= 0) and (au != t_id) and (av != t_id) and (au != av):
            key = (u_r, v_r) if (u_r < v_r) else (v_r, u_r)
            if (key in tested_empty_ma_edges):
              continue
            lst = ma_edge_tris.get(key)
            if (lst is None):
              elen_ma = float(np.linalg.norm(V[key[1]] - V[key[0]]))
              if (elen_ma < 0.012):
                tested_empty_ma_edges.add(key)
                continue
              ma_edge_tris[key] = [int(ti)]
              ma_keys.append(key)
              ma_a_list.append(key[0])
              ma_b_list.append(key[1])
            else:
              lst.append(int(ti))
      if ma_keys:
        me_a = np.array(ma_a_list, dtype=np.int32)
        me_b = np.array(ma_b_list, dtype=np.int32)
        me_len = np.linalg.norm(V[me_b] - V[me_a], axis=1)
        n_me = me_a.size
        lo_e = np.zeros(n_me, dtype=np.float64)
        hi_e = np.ones(n_me, dtype=np.float64)
        hit_t = np.full(n_me, -1.0, dtype=np.float64)
        act_e = np.arange(n_me, dtype=np.int32)
        att_a0 = att_v[me_a]
        min_w = 0.006 if (acc_key in ('High', 'Ultra')) else 0.012
        for _ in range(n_ma_bisect):
          if (act_e.size == 0):
            break
          tm = 0.5 * (lo_e[act_e] + hi_e[act_e])
          pm = (1.0 - tm)[:, None] * V[me_a[act_e]] + tm[:, None] * V[me_b[act_e]]
          att_m = _trace_attractors(pm)
          if (other_query_fn is not None) and (ts_query_fn is not None) and np.any(att_m == t_id):
            _, got_t = _apply_tail_suppression(pm, att_m, ts_query_fn(pm))
          else:
            got_t = (att_m == t_id)
          if np.any(got_t):
            hit_t[act_e[got_t]] = tm[got_t]
          keep_e = ~got_t
          if (not np.any(keep_e)):
            break
          rem_idx = act_e[keep_e]
          tm_rem = tm[keep_e]
          same_a = (att_m[keep_e] == att_a0[rem_idx])
          lo_e[rem_idx] = np.where(same_a, tm_rem, lo_e[rem_idx])
          hi_e[rem_idx] = np.where(same_a, hi_e[rem_idx], tm_rem)
          rem_w = (hi_e[rem_idx] - lo_e[rem_idx]) * me_len[rem_idx]
          act_e = rem_idx[rem_w > min_w]
        hit_tris_ma = []
        for mk_i, key in enumerate(ma_keys):
          if (hit_t[mk_i] > 0.0):
            edge_t_overrides[key] = float(hit_t[mk_i])
            known_edge_att[key] = t_id
            hit_tris_ma.extend(ma_edge_tris[key])
          else:
            tested_empty_ma_edges.add(key)
        if hit_tris_ma:
          strad[np.array(hit_tris_ma, dtype=np.int32)] = True

    neck_ring_t = None
    if (sub_i >= 2):
      # Extra local refinement around any secondary detached components (e.g. thin necks on coarse grids)
      true_v = np.flatnonzero(inside)
      if (true_v.size > 1):
        par_in = {int(v_i): int(v_i) for v_i in true_v}
        for a0, a1, a2 in F[c_tri >= 2]:
          in_vs = [int(x) for x in (a0, a1, a2) if inside[x]]
          if (len(in_vs) >= 2):
            r0_u = in_vs[0]
            while par_in[r0_u] != r0_u:
              par_in[r0_u] = par_in[par_in[r0_u]]
              r0_u = par_in[r0_u]
            for w_u in in_vs[1:]:
              rw = w_u
              while par_in[rw] != rw:
                par_in[rw] = par_in[par_in[rw]]
                rw = par_in[rw]
              if (rw != r0_u):
                par_in[rw] = r0_u
        root_cnt = {}
        for v_i in par_in:
          rv = v_i
          while par_in[rv] != rv:
            par_in[rv] = par_in[par_in[rv]]
            rv = par_in[rv]
          root_cnt[rv] = root_cnt.get(rv, 0) + 1
        if (len(root_cnt) > 1):
          main_r = max(root_cnt, key=root_cnt.get)
          ring_v = np.zeros(V.shape[0], dtype=np.bool_)
          for v_i, rv in par_in.items():
            r_cur = rv
            while par_in[r_cur] != r_cur:
              r_cur = par_in[r_cur]
            if (r_cur != main_r):
              ring_v[v_i] = True
          for _ in range(3):
            hit_r = ring_v[F[:, 0]] | ring_v[F[:, 1]] | ring_v[F[:, 2]]
            ring_v[F[hit_r].ravel()] = True
          neck_ring_t = ring_v[F[:, 0]] | ring_v[F[:, 1]] | ring_v[F[:, 2]]
          strad |= (((c_tri == 1) | (c_tri == 2)) & (max_e2_tri > (0.55 * target_strad_h) ** 2) & neck_ring_t)

    if (obb_use is not None) and (d_ias_v is not None):
      near_t = (
        (d_ias_v[F[:, 0]] <= 1.25 * med_edge0)
        | (d_ias_v[F[:, 1]] <= 1.25 * med_edge0)
        | (d_ias_v[F[:, 2]] <= 1.25 * med_edge0)
      )
      if (sub_i >= 2):
        near_t = near_t & (prox_tri | neck_ring_t) if (neck_ring_t is not None) else (near_t & prox_tri)
      sn_tris = np.flatnonzero(near_t)
      if (sn_tris.size > 0):
        pts_w = vtk.vtkPoints()
        checked_edges = {}
        hit_tri_list = []
        for ti in sn_tris:
          i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
          tri_hit = False
          for a_raw, b_raw in ((i0, i1), (i1, i2), (i2, i0)):
            same_sgn = (inside[a_raw] == inside[b_raw])
            if (not same_sgn) and (sub_i < 2):
              continue
            key = (a_raw, b_raw) if (a_raw < b_raw) else (b_raw, a_raw)
            if (key in known_edge_att) or (key in tested_empty_ma_edges):
              if (key in known_edge_att):
                tri_hit = True
              continue
            res_e = checked_edges.get(key)
            if (res_e is None):
              a, b = key
              dseg = V[b] - V[a]
              elen2 = float(np.dot(dseg, dseg))
              elen = math.sqrt(max(elen2, 1e-30))
              if (elen < 0.015) or (min(float(d_ias_v[a]), float(d_ias_v[b])) > elen):
                res_e = False
              else:
                pts_w.Reset()
                if (obb_use.IntersectWithLine(V[a], V[b], pts_w, None) != 0) and (pts_w.GetNumberOfPoints() > 0):
                  ts_h = []
                  for hi in range(pts_w.GetNumberOfPoints()):
                    th = float(np.dot(np.array(pts_w.GetPoint(hi)) - V[a], dseg)) / max(elen2, 1e-30)
                    if (0.008 < th < 0.992) and (not any(abs(th - p_t) < 1e-3 for p_t in ts_h)):
                      ts_h.append(th)
                  ts_h.sort()
                  if same_sgn and (len(ts_h) >= 2):
                    best_mid = 0.5 * (ts_h[0] + ts_h[1])
                    best_w = ts_h[1] - ts_h[0]
                    for hk in range(2, len(ts_h) - 1, 2):
                      w_k = ts_h[hk + 1] - ts_h[hk]
                      if (w_k > best_w):
                        best_w = w_k
                        best_mid = 0.5 * (ts_h[hk] + ts_h[hk + 1])
                    edge_t_overrides[key] = float(np.clip(best_mid, 0.05, 0.95))
                    res_e = True
                  elif (not same_sgn) and (len(ts_h) >= 3):
                    t_bridge = (0.5 * (ts_h[1] + ts_h[2])) if inside[a] else (0.5 * (ts_h[0] + ts_h[1]))
                    edge_t_overrides[key] = float(np.clip(t_bridge, 0.05, 0.95))
                    res_e = True
                  elif same_sgn and (len(ts_h) == 1) and (sub_i == 0):
                    th0 = ts_h[0]
                    t_try = (0.5 * th0) if (float(d_ias_v[a]) <= float(d_ias_v[b])) else (0.5 * (th0 + 1.0))
                    edge_t_overrides[key] = float(np.clip(t_try, 0.10, 0.90))
                    res_e = True
                  else:
                    res_e = False
                else:
                  res_e = False
              checked_edges[key] = res_e
            if res_e:
              tri_hit = True
          if tri_hit:
            hit_tri_list.append(ti)
        if hit_tri_list:
          strad[np.array(hit_tri_list, dtype=np.int32)] = True

    if (not np.any(strad)):
      break
    n_prev = V.shape[0]
    V, N, F, edge_parents, _, quad_records = _red_green_subdivide_band(
      V, N, F, strad,
      edge_t_overrides=edge_t_overrides if edge_t_overrides else None,
      return_quads=True,
    )
    if (V.shape[0] > n_prev):
      new_pts = V[n_prev:]
      p_u = np.array([e[0] for e in edge_parents], dtype=np.int32)
      p_v = np.array([e[1] for e in edge_parents], dtype=np.int32)
      att_new = att_v[p_u].copy()
      need_tr = []
      pts_m = vtk.vtkPoints() if (obb_use is not None) else None
      for mi, e_key in enumerate(edge_parents):
        if (e_key in known_edge_att):
          att_new[mi] = known_edge_att[e_key]
          continue
        u_i, v_i = int(p_u[mi]), int(p_v[mi])
        if (att_v[u_i] != att_v[v_i]) or (e_key in edge_t_overrides):
          need_tr.append(mi)
        elif (obb_use is not None):
          if (d_ias_v is not None):
            elen_m = float(np.linalg.norm(V[v_i] - V[u_i]))
            if (min(float(d_ias_v[u_i]), float(d_ias_v[v_i])) > elen_m):
              continue
          pts_m.Reset()
          if (obb_use.IntersectWithLine(V[u_i], V[v_i], pts_m, None) != 0):
            need_tr.append(mi)
      if need_tr:
        tr_arr = np.array(need_tr, dtype=np.int32)
        att_new[tr_arr] = _trace_attractors(new_pts[tr_arr])
      d_new_ts = ts_query_fn(new_pts) if (ts_query_fn is not None) else None
      att_new, in_new = _apply_tail_suppression(new_pts, att_new, d_new_ts)
      att_v = np.concatenate([att_v, att_new])
      inside = np.concatenate([inside, in_new])
      if (d_new_ts is not None):
        d_ias_v = np.concatenate([d_ias_v, d_new_ts])

      # Resolve topological saddle quads cleanly by testing the 3D intersection of their two diagonals
      if quad_records:
        saddle_quads = []
        for qr in quad_records:
          if (qr[0] == 3):
            _, b_idx, qi0, qi1, qi2, qm01, qm12, qm20 = qr
            b01, b12, b20 = bool(inside[qm01]), bool(inside[qm12]), bool(inside[qm20])
            if (b01 == b20) and (b12 != b01) and (bool(inside[qi0]) == b12):
              saddle_quads.append((b_idx + 0, b_idx + 3, qi0, qm01, qm12, qm20))
            elif (b12 == b01) and (b20 != b12) and (bool(inside[qi1]) == b20):
              saddle_quads.append((b_idx + 1, b_idx + 3, qi1, qm12, qm20, qm01))
            elif (b20 == b12) and (b01 != b20) and (bool(inside[qi2]) == b01):
              saddle_quads.append((b_idx + 2, b_idx + 3, qi2, qm20, qm01, qm12))
          else:
            _, b_idx, qu, qv, qm_vw, qm_wu, _, _ = qr
            if (bool(inside[qu]) == bool(inside[qm_vw])) and (bool(inside[qv]) == bool(inside[qm_wu])) and (bool(inside[qu]) != bool(inside[qv])):
              saddle_quads.append((b_idx, b_idx + 1, qu, qv, qm_vw, qm_wu))
        if saddle_quads:
          sq_arr = np.array(saddle_quads, dtype=np.int32)
          q0_a, q1_a, q2_a, q3_a = sq_arr[:, 2], sq_arr[:, 3], sq_arr[:, 4], sq_arr[:, 5]
          d1_q = V[q2_a] - V[q0_a]
          d2_q = V[q3_a] - V[q1_a]
          nq_v = np.cross(d1_q, d2_q)
          nq_2 = np.sum(nq_v * nq_v, axis=1)
          s_q = np.sum(np.cross(V[q1_a] - V[q0_a], d2_q) * nq_v, axis=1) / np.maximum(nq_2, 1e-30)
          s_q = np.clip(s_q, 0.15, 0.85)
          p_cross = V[q0_a] + s_q[:, None] * d1_q
          in_cross = _eval_inside_pts(p_cross)
          for sk in range(sq_arr.shape[0]):
            ta_i, tb_i = int(sq_arr[sk, 0]), int(sq_arr[sk, 1])
            q0_i, q1_i, q2_i, q3_i = int(q0_a[sk]), int(q1_a[sk]), int(q2_a[sk]), int(q3_a[sk])
            if (bool(in_cross[sk]) == bool(inside[q0_i])):
              F[ta_i] = (q0_i, q1_i, q2_i)
              F[tb_i] = (q0_i, q2_i, q3_i)
            else:
              F[ta_i] = (q0_i, q1_i, q3_i)
              F[tb_i] = (q1_i, q2_i, q3_i)

  if (not np.any(inside)):
    return (None, tpd, vert_att_out)
  if np.all(inside):
    return (tpd, None, vert_att_out)

  n_pts = V.shape[0]
  in0 = inside[F[:, 0]]
  in1 = inside[F[:, 1]]
  in2 = inside[F[:, 2]]
  cnt = in0.astype(np.int32) + in1.astype(np.int32) + in2.astype(np.int32)
  mixed_idx = np.flatnonzero((cnt == 1) | (cnt == 2))

  edge_map = {}
  a_in_list = []
  b_out_list = []
  for ti in mixed_idx:
    i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
    for u, v in ((i0, i1), (i1, i2), (i2, i0)):
      if (inside[u] != inside[v]):
        key = (u, v) if (u < v) else (v, u)
        if (key not in edge_map):
          edge_map[key] = n_pts + len(a_in_list)
          if inside[u]:
            a_in_list.append(u)
            b_out_list.append(v)
          else:
            a_in_list.append(v)
            b_out_list.append(u)

  n_cut = len(a_in_list)
  if (n_cut > 0):
    a_arr = np.array(a_in_list, dtype=np.int32)
    b_arr = np.array(b_out_list, dtype=np.int32)
    va = V[a_arr]
    vb = V[b_arr]
    t_star = np.full(n_cut, -1.0, dtype=np.float64)
    multi_candidates = {}

    if (obb_use is not None):
      pts_hit = vtk.vtkPoints()
      for ei in range(n_cut):
        dseg = vb[ei] - va[ei]
        pts_hit.Reset()
        if (obb_use.IntersectWithLine(va[ei], vb[ei], pts_hit, None) != 0) and (pts_hit.GetNumberOfPoints() > 0):
          denom = max(float(np.dot(dseg, dseg)), 1e-30)
          valid_ts = []
          for hi in range(pts_hit.GetNumberOfPoints()):
            th = float(np.dot(np.array(pts_hit.GetPoint(hi)) - va[ei], dseg)) / denom
            if (0.0005 <= th <= 0.9995):
              if not any(abs(th - prev) < 1e-3 for prev in valid_ts):
                valid_ts.append(th)
          if (len(valid_ts) == 1):
            t_star[ei] = float(np.clip(valid_ts[0], 0.001, 0.999))
          elif (len(valid_ts) > 1):
            multi_candidates[ei] = valid_ts

    need_bi = np.flatnonzero(t_star < 0.0)
    if (need_bi.size > 0):
      lo_list = []
      hi_list = []
      bisect_eis = []
      mc_eis = [int(ei) for ei in need_bi if (int(ei) in multi_candidates)]
      if mc_eis:
        mc_arr = np.array(mc_eis, dtype=np.int32)
        va_mc = va[mc_arr]
        vb_mc = vb[mc_arr]
        t_grid = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float64)
        p_grid = ((1.0 - t_grid)[None, :, None] * va_mc[:, None, :] + t_grid[None, :, None] * vb_mc[:, None, :]).reshape(-1, 3)
        g_in = _eval_inside_pts(p_grid).reshape(mc_arr.size, 4)
        t_ext = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
        for loc_k, ei in enumerate(mc_eis):
          s_row = np.concatenate([[True], g_in[loc_k], [False]])
          trans = np.flatnonzero(s_row[:-1] & (~s_row[1:]))
          mids_k = 0.5 * (t_ext[trans] + t_ext[trans + 1])
          cands = multi_candidates[ei]
          best_idx = min(
            ((ci, ti_k) for ci in range(len(cands)) for ti_k in range(trans.size)),
            key=lambda ct: abs(cands[ct[0]] - mids_k[ct[1]]),
          )
          c_best = float(cands[best_idx[0]])
          tr_best = int(trans[best_idx[1]])
          if (abs(c_best - float(mids_k[best_idx[1]])) <= 0.14):
            t_star[ei] = float(np.clip(c_best, 0.001, 0.999))
            continue
          bisect_eis.append(ei)
          lo_list.append(float(t_ext[tr_best]))
          hi_list.append(float(t_ext[tr_best + 1]))
      plain_eis = [int(ei) for ei in need_bi if (int(ei) not in multi_candidates)]
      if plain_eis:
        bisect_eis.extend(plain_eis)
        lo_list.extend([0.0] * len(plain_eis))
        hi_list.extend([1.0] * len(plain_eis))
      if bisect_eis:
        b_eis = np.array(bisect_eis, dtype=np.int32)
        va_r = va[b_eis]
        vb_r = vb[b_eis]
        lo_b = np.array(lo_list, dtype=np.float64)
        hi_b = np.array(hi_list, dtype=np.float64)
        n_bi_steps = 4 if (acc_key in ('High', 'Ultra')) else 3
        for _ in range(n_bi_steps):
          tm = 0.5 * (lo_b + hi_b)
          pm = (1.0 - tm)[:, None] * va_r + tm[:, None] * vb_r
          in_m = _eval_inside_pts(pm)
          lo_b = np.where(in_m, tm, lo_b)
          hi_b = np.where(in_m, hi_b, tm)
        t_star[b_eis] = np.clip(0.5 * (lo_b + hi_b), 0.001, 0.999)

    v_cut = (1.0 - t_star)[:, None] * va + t_star[:, None] * vb
    V_all = np.vstack([V, v_cut])
    if (N is not None):
      n_cut_vec = (1.0 - t_star)[:, None] * N[a_arr] + t_star[:, None] * N[b_arr]
      n_len = np.maximum(np.linalg.norm(n_cut_vec, axis=1, keepdims=True), 1e-30)
      N_all = np.vstack([N, n_cut_vec / n_len])
    else:
      N_all = None
  else:
    V_all = V
    N_all = N

  tris_in = [F[cnt == 3]]
  tris_out = [F[cnt == 0]]
  extra_in = []
  extra_out = []

  for ti in mixed_idx:
    i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
    c_val = int(cnt[ti])
    if (c_val == 1):
      if inside[i0]:
        u, v, w = i0, i1, i2
      elif inside[i1]:
        u, v, w = i1, i2, i0
      else:
        u, v, w = i2, i0, i1
      c_uv = edge_map[(u, v) if (u < v) else (v, u)]
      c_uw = edge_map[(u, w) if (u < w) else (w, u)]
      extra_in.append((u, c_uv, c_uw))
      extra_out.append((c_uv, v, w))
      extra_out.append((c_uv, w, c_uw))
    else:
      if (not inside[i2]):
        u, v, w = i0, i1, i2
      elif (not inside[i0]):
        u, v, w = i1, i2, i0
      else:
        u, v, w = i2, i0, i1
      c_vw = edge_map[(v, w) if (v < w) else (w, v)]
      c_uw = edge_map[(u, w) if (u < w) else (w, u)]
      extra_in.append((u, v, c_vw))
      extra_in.append((u, c_vw, c_uw))
      extra_out.append((c_uw, c_vw, w))

  if extra_in:
    tris_in.append(np.array(extra_in, dtype=np.int32))
  if extra_out:
    tris_out.append(np.array(extra_out, dtype=np.int32))

  F_in = np.vstack([a for a in tris_in if a.shape[0] > 0]) if any(a.shape[0] > 0 for a in tris_in) else np.zeros((0, 3), dtype=np.int32)
  F_out = np.vstack([a for a in tris_out if a.shape[0] > 0]) if any(a.shape[0] > 0 for a in tris_out) else np.zeros((0, 3), dtype=np.int32)

  # Transfer sub-threshold detached pinch-tip micro-slivers cleanly into F_out so pd_in U pd_out stays watertight
  if (F_in.shape[0] > 1):
    nt_in = F_in.shape[0]
    parent_v = {}
    for ti in range(nt_in):
      a, b, c = int(F_in[ti, 0]), int(F_in[ti, 1]), int(F_in[ti, 2])
      for u in (a, b, c):
        if u not in parent_v:
          parent_v[u] = u
      ra_u = a
      while parent_v[ra_u] != ra_u:
        parent_v[ra_u] = parent_v[parent_v[ra_u]]
        ra_u = parent_v[ra_u]
      for w in (b, c):
        rw = w
        while parent_v[rw] != rw:
          parent_v[rw] = parent_v[parent_v[rw]]
          rw = parent_v[rw]
        if rw != ra_u:
          parent_v[rw] = ra_u
    comp_map = {}
    for ti in range(nt_in):
      r0_u = int(F_in[ti, 0])
      while parent_v[r0_u] != r0_u:
        parent_v[r0_u] = parent_v[parent_v[r0_u]]
        r0_u = parent_v[r0_u]
      comp_map.setdefault(r0_u, []).append(ti)
    if (len(comp_map) >= 2):
      tri_areas = 0.5 * np.linalg.norm(
        np.cross(V_all[F_in[:, 1]] - V_all[F_in[:, 0]], V_all[F_in[:, 2]] - V_all[F_in[:, 0]]),
        axis=1,
      )
      comp_areas = {rk: float(np.sum(tri_areas[idxs])) for rk, idxs in comp_map.items()}
      max_c_area = max(comp_areas.values())
      micro_lim = min(0.008, 0.0005 * max_c_area)
      area_lim = min(0.025, 0.005 * max_c_area)
      eps_m = float(merge_eps_eff or 0.022)
      drop_mask = np.zeros(nt_in, dtype=np.bool_)
      for rk, idxs in comp_map.items():
        if (comp_areas[rk] < micro_lim):
          drop_mask[np.array(idxs, dtype=np.int32)] = True
        elif is_merged_ias and (comp_areas[rk] < area_lim) and (ts_query_fn is not None) and (other_query_fn is not None):
          c_arr = np.array(idxs, dtype=np.int32)
          c_verts = np.unique(F_in[c_arr].ravel())
          d_oth = other_query_fn(V_all[c_verts])
          if (float(np.max(d_oth)) <= 2.2 * eps_m):
            d_ts = ts_query_fn(V_all[c_verts])
            if (float(np.max(d_ts)) <= 2.5 * eps_m):
              drop_mask[c_arr] = True
      if np.any(drop_mask):
        F_out = np.vstack([F_out, F_in[drop_mask]]) if (F_out.shape[0] > 0) else F_in[drop_mask]
        F_in = F_in[~drop_mask]

  pd_in = _build_polydata_with_normals(V_all, F_in, normals_arr=N_all) if (F_in.shape[0] > 0) else None
  pd_out = _build_polydata_with_normals(V_all, F_out, normals_arr=N_all) if (F_out.shape[0] > 0) else None
  return (pd_in, pd_out, vert_att_out)


class _NumericTableItem(QTableWidgetItem):

  def __init__(self, text, sort_val=None):
    super().__init__(text)
    self._sort_val = sort_val

  def __lt__(self, other):
    if isinstance(other, _NumericTableItem) and (self._sort_val is not None) and (other._sort_val is not None):
      return self._sort_val < other._sort_val
    return super().__lt__(other)


class _BoolCancelProxy(object):

  def __init__(self, fn):
    self._fn = fn

  def __bool__(self):
    return bool(self._fn())

  __nonzero__ = __bool__


class QTAIMWorker(QThread):

  progress = _Signal(str)
  partial_result = _Signal(object)
  finished_result = _Signal(object, str)

  def __init__(self, field, state=None, accuracy='Medium',
               need_density_grid=False, grid_points_xyz=None, grid_dims=None,
               ao_cache=None, quad_data=None,
               need_laplacian_grid=False, num_laplacian=False, need_elf_lol_grid=False,
               need_cps=False, need_bond_paths=False, need_ring_paths=False,
               need_cage_paths=False, need_basins=False, merge_ias=True,
               grid_info=None, box_spec=None, parent=None):
    super().__init__(parent)
    self.field = field
    self.state = state
    self.accuracy = accuracy
    self.need_density_grid = need_density_grid
    self.grid_points_xyz = grid_points_xyz
    self.grid_dims = grid_dims
    self.ao_cache = ao_cache
    self.quad_data = quad_data
    self.need_laplacian_grid = need_laplacian_grid
    self.num_laplacian = bool(num_laplacian)
    self.need_elf_lol_grid = bool(need_elf_lol_grid)
    self.need_cps = need_cps
    self.need_bond_paths = need_bond_paths
    self.need_ring_paths = need_ring_paths
    self.need_cage_paths = need_cage_paths
    self.need_basins = need_basins
    self.merge_ias = bool(merge_ias)
    self.grid_info = grid_info
    self.box_spec = box_spec
    self._interrupted = False
    self._last_msg = None

  def _emit_progress_msg(self, msg, *_):
    s = str(msg)
    if (s != self._last_msg):
      self._last_msg = s
      self.progress.emit(s)

  def cancel(self):
    self._interrupted = True

  def is_interrupted(self):
    return self._interrupted

  def _eval_density_volume(self):
    pts = self.grid_points_xyz
    cancel_proxy = _BoolCancelProxy(self.is_interrupted)
    return self.field.evaluate_rho_only(
      pts,
      ao_cache=self.ao_cache,
      progress_fn=self._emit_progress_msg,
      interrupt=cancel_proxy,
    )

  def run(self):
    try:
      rho_flat = None
      quad_data = self.quad_data
      if self.need_density_grid and (self.grid_points_xyz is not None):
        rho_flat = self._eval_density_volume()
        if self._interrupted:
          self.finished_result.emit(None, 'Interrupted.')
          return
        if (self.grid_dims is not None) and (self.box_spec is not None):
          rho_3d_eval = np.reshape(rho_flat, self.grid_dims, order='F')
          if (self.grid_info is None):
            self.grid_info = {
              'rho_3d': rho_3d_eval,
              'r0': self.box_spec['r0'],
              'step_matrix': self.box_spec['A'],
            }
          if (quad_data is None):
            self.progress.emit('Integrating electron density ...')
            quad_data = build_electron_quadrature(self.field, rho_3d_eval, self.box_spec, interrupt_fn=self.is_interrupted)
            if self._interrupted:
              self.finished_result.emit(None, 'Interrupted.')
              return

      if (quad_data is None) and (self.grid_info is not None) and (self.grid_info.get('rho_3d') is not None) and (self.box_spec is not None):
        quad_data = build_electron_quadrature(self.field, self.grid_info['rho_3d'], self.box_spec, interrupt_fn=self.is_interrupted)

      lapl_flat = None
      lapl_is_num = False
      if self.need_laplacian_grid and (self.box_spec is not None):
        if self.num_laplacian and (self.grid_info is not None) and (self.grid_info.get('rho_3d') is not None):
          self._emit_progress_msg('Computing numerical Laplacian ...')
          lapl_3d = compute_numerical_laplacian_3d(
            self.grid_info['rho_3d'],
            self.box_spec['A'],
            pbc=self.box_spec.get('pbc', (False, False, False)),
            unique_shape=self.box_spec.get('unique_shape'),
          )
          lapl_flat = lapl_3d.flatten('F')
          lapl_is_num = True
        else:
          pts_lapl = self.grid_points_xyz if (self.grid_points_xyz is not None) else build_grid_points_from_box_spec(self.box_spec)
          cancel_proxy = _BoolCancelProxy(self.is_interrupted)
          lapl_flat = self.field.evaluate_laplacian(
            pts_lapl, progress_fn=self._emit_progress_msg, interrupt=cancel_proxy
          )
          lapl_is_num = False
        if self._interrupted:
          self.finished_result.emit(None, 'Interrupted.')
          return

      elf_flat = None
      lol_flat = None
      if self.need_elf_lol_grid and (self.box_spec is not None) and getattr(self.field, 'is_analytical', False):
        pts_el = self.grid_points_xyz if (self.grid_points_xyz is not None) else build_grid_points_from_box_spec(self.box_spec)
        cancel_proxy = _BoolCancelProxy(self.is_interrupted)
        elf_flat, lol_flat = self.field.evaluate_elf_and_lol(
          pts_el, progress_fn=self._emit_progress_msg, interrupt=cancel_proxy
        )
        if self._interrupted:
          self.finished_result.emit(None, 'Interrupted.')
          return

      any_qtaim = (
        self.need_cps or self.need_bond_paths or self.need_ring_paths
        or self.need_cage_paths or self.need_basins
      )
      if (rho_flat is not None) and any_qtaim and (not self._interrupted):
        self.partial_result.emit({
          'rho_flat': rho_flat,
          'quad_data': quad_data,
          'state': None,
        })

      def _on_stage_snap(snap_state):
        if (not self._interrupted):
          self.partial_result.emit({
            'rho_flat': None,
            'quad_data': quad_data,
            'state': snap_state,
          })

      stage_res = self.state
      if any_qtaim:
        stage_res = run_qtaim_stages(
          self.field,
          state=self.state,
          need_cps=self.need_cps,
          need_bond_paths=self.need_bond_paths,
          need_ring_paths=self.need_ring_paths,
          need_cage_paths=self.need_cage_paths,
          need_basins=self.need_basins,
          merge_ias=self.merge_ias,
          grid_info=self.grid_info,
          box_spec=self.box_spec,
          quad_data=quad_data,
          accuracy=self.accuracy,
          progress_fn=self._emit_progress_msg,
          interrupt_fn=self.is_interrupted,
          stage_cb=_on_stage_snap,
        )
        if self._interrupted or (stage_res is None):
          self.finished_result.emit(None, 'Interrupted.')
          return

      self.finished_result.emit({
        'rho_flat': rho_flat,
        'quad_data': quad_data,
        'lapl_flat': lapl_flat,
        'lapl_is_num': lapl_is_num,
        'elf_flat': elf_flat,
        'lol_flat': lol_flat,
        'state': stage_res,
      }, '')
    except Exception as exc:
      self.finished_result.emit(None, str(exc))


class QTAIMGraphWorker(QThread):

  progress = _Signal(str)
  finished_result = _Signal(object, str)

  def __init__(self, field, grid_info=None, accuracy='Medium', parent=None):
    super().__init__(parent)
    self.field = field
    self.grid_info = grid_info
    self.accuracy = accuracy
    self._interrupted = False
    self._last_msg = None

  def _emit_progress_msg(self, msg, *_):
    s = str(msg)
    if (s != self._last_msg):
      self._last_msg = s
      self.progress.emit(s)

  def cancel(self):
    self._interrupted = True

  def is_interrupted(self):
    return self._interrupted

  def run(self):
    try:
      res = compute_molecular_graph(
        self.field,
        grid_info=self.grid_info,
        accuracy=self.accuracy,
        progress_fn=self._emit_progress_msg,
        interrupt_fn=self.is_interrupted,
      )
      if self._interrupted or (res is None):
        self.finished_result.emit(None, 'Interrupted.')
        return
      self.finished_result.emit(res, '')
    except Exception as exc:
      self.finished_result.emit(None, str(exc))


class QTAIMMoleculeDialog(QDialog):

  def __init__(self, parent=None, choices=None, need_density_choice=False, preselect_choice=None):
    super().__init__(parent)
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'QTAIMMoleculeDialog.ui'), self)
    self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
    self.choices = list(choices or [])
    self.densityCombo.clear()
    for _, _, lbl in self.choices:
      self.densityCombo.addItem(lbl)
    if (preselect_choice is not None) and (preselect_choice in self.choices):
      self.densityCombo.setCurrentIndex(self.choices.index(preselect_choice))
    if need_density_choice and (len(self.choices) > 1):
      self.densityWidget.show()
    else:
      self.densityWidget.hide()
    self.bbox.accepted.connect(self.accept)
    self.bbox.rejected.connect(self.reject)
    self.adjustSize()

  def selected_choice(self):
    if (not self.choices):
      return None
    idx = self.densityCombo.currentIndex()
    if (0 <= idx < len(self.choices)):
      return self.choices[idx]
    return self.choices[0]


class QTAIMWindow(QMainWindow):

  def __init__(self, parent=None, init_opengl=None):
    super().__init__(parent)
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'QTAIMWindow.ui'), self)
    self.setObjectName('PegamoidQTAIMWindow')
    self.setWindowRole('qtaim')
    self.setCentralWidget(self.frame)
    self.setWindowFlags((self.windowFlags() | Qt.Window | Qt.WindowMinMaxButtonsHint) & ~Qt.WindowContextHelpButtonHint)
    if (parent is not None) and hasattr(parent, 'icon'):
      self.setWindowIcon(parent.icon)

    self._saved_size = None
    self._has_saved_size = False
    self._applying_default_size = False
    if (parent is not None) and hasattr(parent, 'settings'):
      raw_sz = parent.settings.value('Analysis/size')
      if (raw_sz is None):
        raw_sz = parent.settings.value('QTAIM/size')
      sz = qt_to_qsize(raw_sz)
      if (sz is not None):
        self._saved_size = sz
        self._has_saved_size = True
        self.resize(sz)

    if (init_opengl is None):
      init_opengl = (os.environ.get('QT_QPA_PLATFORM', '') != 'offscreen') or ('VTK_DEFAULT_OPENGL_WINDOW' in os.environ)
    self._opengl_enabled = bool(init_opengl)

    self.pos_initialized = False
    self.ready = False
    self._syncing = False
    self._timestamp = time.time()
    self._click_pos = None
    self._vtk_gl_ready = False
    self._shutting_down_vtk = False
    self._saved_camera = None

    # Isovalue & density surface opacity properties (default opacity 0.40 matching IAS)
    self._minval = 1e-6
    self._maxval = 1.0
    self._isovalue = 0.05
    self._opacity = 0.40

    # Independent secondary scalar field (Laplacian / 1-RDM ELF / LOL) isosurface properties
    # (colors & shading synced from MainWindow.textureDock)
    self._sec_field = 'lapl'
    self._sec_values = {'lapl': 0.5, 'elf': 0.75, 'lol': 0.55}
    self._lapl_minval = 1e-6
    self._lapl_maxval = 100.0
    self._lapl_isovalue = 0.5
    self._lapl_opacity = 1.0
    self.num_laplacian = bool(getattr(parent, 'num_laplacian', False)) or bool(os.environ.get('PEGAMOID_NUMERICAL_LAPLACIAN', ''))

    # VTK viewport & compatibility attributes for TakeScreenshot dialog
    self.vtkWidget = None
    self.ren = None
    self.iren = None
    self._panel_actor = None
    self.names = None
    self.surface = None
    self.laplacian_surface = None
    self._lapl_lut = None
    self.gradient = None
    self._grad_built_sig = None
    self.box = None
    self.axisWidget = None
    self.screenshot = None
    self.helpDialog = None

    # State-specific density selector, quadrature & accuracy state
    self._populated_orb_id = None
    self._density_choices = []   # list of (mode, key, label)
    self._density_signature = None
    self._grid_signature = None
    self._camera_file_key = None
    self._density_img = None
    self._density_transform = None
    self._density_rho_3d = None
    self._laplacian_img = None
    self._laplacian_transform = None
    self._laplacian_3d = None
    self._lapl_ana_3d = None
    self._lapl_num_3d = None
    self._laplacian_is_num = False
    self._laplacian_computed_num = None
    self._elf_img = None
    self._elf_transform = None
    self._elf_3d = None
    self._lol_img = None
    self._lol_transform = None
    self._lol_3d = None
    self._built_sec_field_img_id = None
    self._quad_data = None
    self._box_spec = None
    self._field_label = ''
    self._total_electrons = 0.0
    self._state_cache = _AnalysisStateCache(self)

    # Density surface pipeline & selected-attractor surface patch cache
    self._surf_normals_filter = None
    self._surf_highlight_actor = None
    self._surf_rest_actor = None
    self._surf_vert_att_cache = None  # (cache_key, vert_att_array)
    self._surf_split_pd_cache = {}    # want_split_key -> (pd_in, pd_out)
    self._surf_split_built_key = None
    self._ias_obb_cache = None        # (id(basin_surfaces), vtkOBBTree)
    self._target_ias_obb_cache = {}   # (id(basin_surfaces), cp_idx) -> vtkOBBTree
    self._surf_split_needs_refine = False
    self._last_iso_preview_t = 0.0
    self._iso_drag_timer = QTimer(self)
    self._iso_drag_timer.setSingleShot(True)
    self._iso_drag_timer.timeout.connect(self._flush_iso_drag_preview)
    self._surf_split_timer = QTimer(self)
    self._surf_split_timer.setSingleShot(True)
    self._surf_split_timer.timeout.connect(self._refine_surface_attractor_patch)

    self.qtaim_state = None
    self._built_cps_id = None
    self._built_bp_id = None
    self._built_rp_id = None
    self._built_cp_id = None
    self._built_basins_id = None
    self._worker = None

    # VTK actor collections
    self._unit_sphere = vtk.vtkSphereSource()
    self._unit_sphere.SetCenter(0.0, 0.0, 0.0)
    self._unit_sphere.SetRadius(1.0)
    self._unit_sphere.SetThetaResolution(24)
    self._unit_sphere.SetPhiResolution(24)

    self._cp_actors = []         # list of (cp_idx, vtkActor, vtkTransform, rel_scales)
    self._cp_label_actor = None
    self._highlight_actor = None
    self._highlight_transform = None
    self._bond_path_actors = []  # list of (bcp_idx, vtkActor, vtkTubeFilter)
    self._ring_path_actors = []  # list of (bcp_idx, rcp_idx, vtkActor, vtkTubeFilter)
    self._cage_path_actors = []  # list of (rcp_idx, ccp_idx, vtkActor, vtkTubeFilter)
    self._basin_actors = []      # list of (bcp_idx, vtkActor, vtkPolyData, vtkClipPolyData, vtkPolyDataMapper)
    self.selected_cp_idx = None
    self._selected_cp_shift = np.zeros(3, dtype=np.float64)

    # Periodic multi-cell state & shared-mapper clone lists
    self._cell_counts = (1, 1, 1)
    self._built_clone_counts = (1, 1, 1)
    self._surface_clones = []
    self._surf_highlight_clones = []
    self._surf_rest_clones = []
    self._laplacian_clones = []
    self._gradient_clones = []
    self._cp_actor_clones = []   # list of (cp_idx, vtkActor)
    self._bond_path_clones = []
    self._ring_path_clones = []
    self._cage_path_clones = []
    self._basin_actor_clones = []

    # Configure non-collapsible, detachable bottom optionsDock and separate tableDock (off by default)
    self.optionsDock.setObjectName('Options')
    self.optionsDock.setTitleBarWidget(self.optionsTitleBar)
    self.optionsDock.setWidget(self.optionsBody)

    # Stagger CP and Path checkboxes on uniform half-step columns so each path sits strictly between the CPs it joins
    title_w = max(self.cpTitleLabel.sizeHint().width(), self.pathsTitleLabel.sizeHint().width()) + 10
    half_w = max(44, int(math.ceil((self.ncpBox.sizeHint().width() + 12) / 2.0)))
    self.cpPathGridLayout.setColumnMinimumWidth(0, title_w)
    for col_i in range(1, 7):
      self.cpPathGridLayout.setColumnMinimumWidth(col_i, half_w)
    self.cpPathGridLayout.setColumnMinimumWidth(7, max(half_w, self.ccpBox.sizeHint().width() + 18))
    self.cpPathGridLayout.setColumnMinimumWidth(8, self.scaleTitleLabel.sizeHint().width() + 6)
    self.cpPathGridLayout.setColumnMinimumWidth(9, self.glyphScaleSlider.maximumWidth() + 10)

    self.tableDock.setObjectName('CriticalPoints')
    self.tableDock.hide()

    self.cpTable.verticalHeader().setVisible(False)
    hdr = self.cpTable.horizontalHeader()
    hdr.setStretchLastSection(False)
    try:
      hdr.setSectionResizeMode(QHeaderView.Interactive)
      hdr.setSectionResizeMode(2, QHeaderView.Stretch)
    except AttributeError:
      pass
    self.cpTable.setColumnWidth(0, 36)
    self.cpTable.setColumnWidth(1, 48)
    self.cpTable.setColumnWidth(3, 72)
    self.cpTable.setColumnWidth(4, 82)
    self.cpTable.setColumnWidth(5, 68)
    self.cpTable.setColumnWidth(6, 62)
    for col in range(7, 10):
      self.cpTable.setColumnWidth(col, 68)

    # Status bar with live operation count label and Cancel button (Esc), matching MainWindow
    self.statusLabel = QLabel('Ready.')
    self.cancelButton = QPushButton('Cancel')
    self.cancelButton.setEnabled(False)
    self.cancelButton.hide()
    self.cancelButton.setShortcut('Esc')
    self.cancelButton.setToolTip('Interrupt current calculation (Esc)')
    self.statusBar().addWidget(self.statusLabel)
    self.statusBar().addPermanentWidget(self.cancelButton)
    self.statusBar().setStyleSheet('QStatusBar::item{border:0};')

    self.secondaryFieldCombo.setItemData(0, 'lapl')
    self.secondaryFieldCombo.setItemData(1, 'elf')
    self.secondaryFieldCombo.setItemData(2, 'lol')

    self.laplacianSignCombo.addItem('+', (True, False))
    self.laplacianSignCombo.addItem('−', (False, True))
    self.laplacianSignCombo.addItem('+ & −', (True, True))
    self.laplacianSignCombo.setCurrentIndex(1)

    self.gradDirectionGroup.setId(self.gradDownButton, vtk.vtkStreamTracer.BACKWARD)
    self.gradDirectionGroup.setId(self.gradBothButton, vtk.vtkStreamTracer.BOTH)
    self.gradDirectionGroup.setId(self.gradUpButton, vtk.vtkStreamTracer.FORWARD)

    self.cellsGroup.hide()

    self._init_vtk(initialize_gl=False)
    self._connect_signals()
    self._sync_isovalue_widgets()
    self._sync_opacity_widgets()
    self._sync_lapl_value_widgets()
    self._sync_lapl_opacity_widgets()
    self._update_laplacian_mode_label()
    self._update_use_in_main_enabled()

  @property
  def panel(self):
    return self._panel_actor

  @panel.setter
  def panel(self, value):
    if (self._panel_actor is not None) and (self.ren is not None):
      self.ren.RemoveViewProp(self._panel_actor)
    self._panel_actor = value
    if (self._panel_actor is not None) and (self.ren is not None):
      self.ren.AddViewProp(self._panel_actor)

  @property
  def result(self):
    return self.qtaim_state

  def _init_vtk(self, initialize_gl=False):
    framelayout = self.frame.layout()
    if (framelayout is None):
      framelayout = QVBoxLayout()
      framelayout.setContentsMargins(0, 0, 0, 0)
      self.frame.setLayout(framelayout)

    try:
      self.vtkWidget = SimpleVTK(self.frame, stereo=1)
    except Exception:
      self.vtkWidget = SimpleVTK(self.frame, Qt.WindowFlags(), stereo=1)
    self.vtkWidget.setWhatsThis(
      'Render window displaying the electron density isosurface and QTAIM topological elements. '
      'Click on a visible critical point ellipsoid to highlight its paths, basin boundaries, and density surface section.'
    )
    framelayout.addWidget(self.vtkWidget)

    rw = self.vtkWidget.GetRenderWindow()
    rw.SetAlphaBitPlanes(1)
    rw.SetMultiSamples(0)
    self.ren = vtk.vtkRenderer()
    self.ren.UseDepthPeelingOn()
    self.ren.SetMaximumNumberOfPeels(24)
    self.ren.SetOcclusionRatio(0.05)
    self.ren.SetUseFXAA(bool(self.antialiasAction.isChecked()))
    rw.AddRenderer(self.ren)

    self.iren = rw.GetInteractor()
    style = vtk.vtkInteractorStyleTrackballCamera()
    style.AddObserver(vtk.vtkCommand.LeftButtonPressEvent, self._on_left_press)
    style.AddObserver(vtk.vtkCommand.LeftButtonReleaseEvent, self._on_left_release)
    self.iren.SetInteractorStyle(style)

    # 3-point camera lights (synced from MainWindow) — set BEFORE enabling axisWidget
    self.ren.AutomaticLightCreationOff()
    self.ren.RemoveAllLights()
    for intens, pos in [(1.0, (0.5, 0.70710678, 0.5)), (0.6, (-0.75, -0.5, 0.4330127)), (0.5, (0.75, -0.5, 0.4330127))]:
      lt = vtk.vtkLight()
      lt.SetColor(1.0, 1.0, 1.0)
      lt.SetIntensity(intens)
      lt.SetPosition(*pos)
      lt.SetLightTypeToCameraLight()
      self.ren.AddLight(lt)
    self.ren.SetBackground(*background_color['?'])

    # Independent interactive axis orientation widget (enabled in finish_vtk_show once GL is active)
    try:
      self.axisWidget = vtk.vtkCameraOrientationWidget()
      self.axisWidget.SetParentRenderer(self.ren)
      rep = self.axisWidget.GetRepresentation()
      col = vtk.vtkPropCollection()
      rep.GetActors(col)
      if (col.GetNumberOfItems() > 0):
        container = col.GetItemAsObject(0)
        container.ForceOpaqueOn()
        container.SetPosition(0.0, 0.0, -1.5)
    except AttributeError:
      axes = vtk.vtkAxesActor()
      self.axisWidget = vtk.vtkOrientationMarkerWidget()
      self.axisWidget.SetOrientationMarker(axes)
      self.axisWidget.SetInteractor(self.iren)
      self.axisWidget.SetViewport(0.8, 0.8, 1.0, 1.0)

    # Bottom-left text panel matching MainWindow
    p_act = vtk.vtkTextActor()
    main = self.parent()
    if (main is not None) and (getattr(main, 'monoFont', None) is not None) and os.path.exists('/usr/share/fonts/truetype/droid/DroidSansMono.ttf'):
      p_act.GetTextProperty().SetFontFamily(vtk.VTK_FONT_FILE)
      p_act.GetTextProperty().SetFontFile('/usr/share/fonts/truetype/droid/DroidSansMono.ttf')
    p_act.GetTextProperty().SetFontSize(12)
    p_act.GetTextProperty().SetLineSpacing(1.2)
    p_act.GetTextProperty().SetBackgroundOpacity(0.1)
    p_act.SetPosition(5, 5)
    p_act.SetWidth(300)
    p_act.SetHeight(300)
    self.panel = p_act

    self._vtk_gl_ready = False
    self.ready = True
    if initialize_gl:
      self.finish_vtk_show()

  def prepare_for_show(self):
    if (not self.isVisible()) and (self._saved_size is not None):
      self.resize(self._saved_size)
    if (self.vtkWidget is None):
      if self._opengl_enabled:
        _ = self.winId()
        _ = self.frame.winId()
      self._init_vtk(initialize_gl=False)

  def finish_vtk_show(self):
    if (self.vtkWidget is None) or self._vtk_gl_ready:
      return
    self._vtk_gl_ready = True
    if self._opengl_enabled:
      if (self.iren is not None):
        self.iren.Initialize()
      if (self.axisWidget is not None):
        self.axisWidget.SetEnabled(bool(self.axisWidgetAction.isChecked()))
        if self.axisWidgetAction.isChecked():
          try:
            self.axisWidget.InteractiveOff()
          except AttributeError:
            pass

    if (self._saved_camera is not None) and (self.ren is not None):
      pos, fp, vup, pproj, pscale, vang = self._saved_camera
      cam = self.ren.GetActiveCamera()
      cam.SetPosition(*pos)
      cam.SetFocalPoint(*fp)
      cam.SetViewUp(*vup)
      cam.SetParallelProjection(int(bool(pproj)))
      cam.SetParallelScale(float(pscale))
      cam.SetViewAngle(float(vang))

    if (self._density_img is not None) and (self.surface is None):
      self._build_density_surface_actor()
    if (self._active_secondary_volume()[0] is not None) and (self.laplacian_surface is None):
      self._build_laplacian_surface_actor()
    if self.gradientBox.isChecked() and (self._density_img is not None) and (self.gradient is None):
      self._rebuild_or_update_gradient(render=False)
    if (self.qtaim_state is not None):
      self._sync_qtaim_actors_and_visibility()
    if (self._cell_counts != self._built_clone_counts):
      self._rebuild_periodic_clones()
    self._update_periodic_ui_state()
    self._update_summary_labels()

    if self.tableButton.isChecked() and (not self.tableDock.isVisible()):
      self.tableDock.show()

    self.sync_scene_from_main()

  def _shutdown_for_hide(self):
    if self._shutting_down_vtk:
      return
    if self.isVisible() and (not self.isMinimized()):
      self._saved_size = self.window_size_for_save()
    self.save_window_settings()
    self._shutting_down_vtk = True
    try:
      self._iso_drag_timer.stop()
      self._surf_split_timer.stop()
      if (self._worker is not None):
        try:
          self._worker.progress.disconnect(self._on_worker_progress)
        except Exception:
          pass
        try:
          self._worker.partial_result.disconnect(self._on_worker_partial)
        except Exception:
          pass
        try:
          self._worker.finished_result.disconnect(self._on_worker_finished)
        except Exception:
          pass
        if self._worker.isRunning():
          self._worker.cancel()
          self._worker.quit()
          self._worker.wait(2000)
        self._worker = None
        self.cancelButton.setEnabled(False)
        self.cancelButton.hide()
        self.recomputeButton.setEnabled(True)
        self.setStatus('Ready.', force=True)

      for dlg in (self.screenshot, self.helpDialog):
        if (dlg is not None) and dlg.isVisible():
          dlg.hide()

      if (self.vtkWidget is not None):
        if (self.ren is not None):
          cam = self.ren.GetActiveCamera()
          self._saved_camera = (
            tuple(cam.GetPosition()),
            tuple(cam.GetFocalPoint()),
            tuple(cam.GetViewUp()),
            bool(cam.GetParallelProjection()),
            float(cam.GetParallelScale()),
            float(cam.GetViewAngle()),
          )

        if (self.axisWidget is not None):
          try:
            self.axisWidget.SetEnabled(0)
          except Exception:
            pass
          try:
            self.axisWidget.SetParentRenderer(None)
          except Exception:
            pass
          try:
            self.axisWidget.SetInteractor(None)
          except Exception:
            pass
          self.axisWidget = None

        self._cp_actors = []
        self._cp_actor_clones = []
        self._cp_label_actor = None
        self._highlight_actor = None
        self._highlight_transform = None
        self._bond_path_actors = []
        self._bond_path_clones = []
        self._ring_path_actors = []
        self._ring_path_clones = []
        self._cage_path_actors = []
        self._cage_path_clones = []
        self._basin_actors = []
        self._basin_actor_clones = []
        self._surf_highlight_actor = None
        self._surf_highlight_clones = []
        self._surf_rest_actor = None
        self._surf_rest_clones = []
        self._surf_split_built_key = None
        self._surf_normals_filter = None
        self.surface = None
        self._surface_clones = []
        self.laplacian_surface = None
        self._laplacian_clones = []
        self._lapl_lut = None
        self._built_sec_field_img_id = None
        self.gradient = None
        self._gradient_clones = []
        self._grad_built_sig = None
        self._panel_actor = None
        self._built_cps_id = None
        self._built_bp_id = None
        self._built_rp_id = None
        self._built_cp_id = None
        self._built_basins_id = None
        self._built_clone_counts = (1, 1, 1)

        w = self.vtkWidget
        self.vtkWidget = None
        ren = self.ren
        self.ren = None
        self.iren = None
        self._vtk_gl_ready = False

        if (ren is not None):
          ren.RemoveAllViewProps()
          ren.RemoveAllLights()
        try:
          rw = w.GetRenderWindow()
          if (rw is not None):
            if (ren is not None):
              rw.RemoveRenderer(ren)
            iren = rw.GetInteractor()
            if (iren is not None):
              iren.SetInteractorStyle(None)
            rw.Finalize()
        except Exception:
          pass

        w.hide()
        lay = self.frame.layout()
        if (lay is not None):
          lay.removeWidget(w)
        w.deleteLater()

        main = self.parent()
        if self._opengl_enabled and (main is not None) and (getattr(main, 'vtkWidget', None) is not None):
          try:
            main.vtkWidget.GetRenderWindow().MakeCurrent()
          except Exception:
            pass
    finally:
      self._shutting_down_vtk = False

  def _connect_signals(self):
    # Menu & window actions
    self.helpAction.setShortcut(QKeySequence(QKeySequence.HelpContents))
    self.closeWShortcut = QShortcut(QKeySequence(QKeySequence.Close), self)
    self.closeWShortcut.activated.connect(self.close)

    self.useInMainAction.triggered.connect(self.apply_to_main_window)
    self.exportCsvAction.triggered.connect(self.export_csv)
    self.saveCubeAction.triggered.connect(self.save_cube)
    self.screenshotAction.triggered.connect(self.show_screenshot)
    self.closeAction.triggered.connect(self.close)
    self.orthographicAction.triggered.connect(self._toggle_orthographic)
    self.fitViewAction.triggered.connect(partial(self.reset_camera, False, False))
    self.resetCameraAction.triggered.connect(self._on_reset_camera_action)
    self.antialiasAction.triggered.connect(self._toggle_antialias)
    self.axisWidgetAction.triggered.connect(self._toggle_axis_widget)
    self.helpAction.triggered.connect(self.show_help)
    self.widgetHelpAction.triggered.connect(QWhatsThis.enterWhatsThisMode)

    # Keyboard shortcuts matching MainWindow for isovalue & opacity
    self.incIsoShortcut = QShortcut(QKeySequence('+'), self)
    self.incIsoShortcut.activated.connect(partial(self.step_isovalue, +1, False))
    self.decIsoShortcut = QShortcut(QKeySequence('-'), self)
    self.decIsoShortcut.activated.connect(partial(self.step_isovalue, -1, False))
    self.incMoreIsoShortcut = QShortcut(QKeySequence('Shift++'), self)
    self.incMoreIsoShortcut.activated.connect(partial(self.step_isovalue, +1, True))
    self.decMoreIsoShortcut = QShortcut(QKeySequence('Shift+-'), self)
    self.decMoreIsoShortcut.activated.connect(partial(self.step_isovalue, -1, True))

    self.incOpacShortcut = QShortcut(QKeySequence('O'), self)
    self.incOpacShortcut.activated.connect(partial(self.step_opacity, +1, False))
    self.decOpacShortcut = QShortcut(QKeySequence('T'), self)
    self.decOpacShortcut.activated.connect(partial(self.step_opacity, -1, False))
    self.incMoreOpacShortcut = QShortcut(QKeySequence('Shift+O'), self)
    self.incMoreOpacShortcut.activated.connect(partial(self.step_opacity, +1, True))
    self.decMoreOpacShortcut = QShortcut(QKeySequence('Shift+T'), self)
    self.decMoreOpacShortcut.activated.connect(partial(self.step_opacity, -1, True))

    # Top bar: state-specific density selector, accuracy preset, periodic cells, recompute, CP table
    self.densityCombo.currentIndexChanged.connect(self._on_density_combo_changed)
    self.accuracyCombo.currentIndexChanged.connect(self._on_accuracy_combo_changed)
    self.cellsABox.valueChanged.connect(self._on_cells_spin_changed)
    self.cellsBBox.valueChanged.connect(self._on_cells_spin_changed)
    self.cellsCBox.valueChanged.connect(self._on_cells_spin_changed)
    self.cellsResetButton.clicked.connect(self.reset_cells)
    self.useInMainButton.clicked.connect(self.apply_to_main_window)
    self.recomputeButton.clicked.connect(self.recompute_enabled)
    self.cancelButton.clicked.connect(self.cancel_computation)
    self.tableButton.clicked.connect(self._on_table_button_clicked)
    self.tableDock.visibilityChanged.connect(self._on_table_dock_visibility)

    # Density surface & isovalue / opacity controls
    self.surfaceBox.toggled.connect(self._on_surface_toggled)
    self.isovalueSlider.valueChanged.connect(self._on_isovalue_slider_changed)
    self.isovalueSlider.sliderReleased.connect(self._on_isovalue_slider_released)
    self.isovalueBox.textChanged.connect(partial(self._on_isovalue_box_changed, False))
    self.isovalueBox.editingFinished.connect(partial(self._on_isovalue_box_changed, True))
    self.opacitySlider.valueChanged.connect(self._on_opacity_slider_changed)
    self.opacityBox.textChanged.connect(partial(self._on_opacity_box_changed, False))
    self.opacityBox.editingFinished.connect(partial(self._on_opacity_box_changed, True))

    # Independent secondary scalar field (Laplacian / 1-RDM ELF / LOL) controls & shortcuts
    self.laplacianShortcut = QShortcut(QKeySequence('Ctrl+Shift+L'), self)
    self.laplacianShortcut.activated.connect(self.toggle_numerical_laplacian)
    self.prevSecFieldShortcut = QShortcut(QKeySequence('Alt+PgUp'), self)
    self.prevSecFieldShortcut.activated.connect(partial(self._cycle_secondary_field, -1))
    self.nextSecFieldShortcut = QShortcut(QKeySequence('Alt+PgDown'), self)
    self.nextSecFieldShortcut.activated.connect(partial(self._cycle_secondary_field, +1))
    self.prevLaplSignShortcut = QShortcut(QKeySequence('Ctrl+Shift+PgUp'), self)
    self.prevLaplSignShortcut.activated.connect(partial(self._cycle_laplacian_sign, -1))
    self.nextLaplSignShortcut = QShortcut(QKeySequence('Ctrl+Shift+PgDown'), self)
    self.nextLaplSignShortcut.activated.connect(partial(self._cycle_laplacian_sign, +1))
    self.secondaryFieldCombo.currentIndexChanged.connect(self._on_secondary_field_changed)
    self.laplacianBox.toggled.connect(self._on_laplacian_toggled)
    self.laplacianSignCombo.currentIndexChanged.connect(self._on_laplacian_sign_changed)
    self.laplacianValueSlider.valueChanged.connect(self._on_lapl_value_slider_changed)
    self.laplacianValueBox.textChanged.connect(partial(self._on_lapl_value_box_changed, False))
    self.laplacianValueBox.editingFinished.connect(partial(self._on_lapl_value_box_changed, True))
    self.laplacianOpacitySlider.valueChanged.connect(self._on_lapl_opacity_slider_changed)
    self.laplacianOpacityBox.textChanged.connect(partial(self._on_lapl_opacity_box_changed, False))
    self.laplacianOpacityBox.editingFinished.connect(partial(self._on_lapl_opacity_box_changed, True))

    # Accuracy-driven Gradient stream lines controls
    self.gradientBox.toggled.connect(self._on_gradient_toggled)
    self.gradDirectionGroup.buttonClicked.connect(self._on_grad_direction_changed)

    # QTAIM element selectors (on-demand computation)
    for box in (self.ncpBox, self.bcpBox, self.rcpBox, self.ccpBox, self.cpLabelsBox):
      box.toggled.connect(self._on_cp_selector_toggled)
    for box in (self.bondPathsBox, self.ringPathsBox, self.cagePathsBox):
      box.toggled.connect(self._on_path_selector_toggled)

    self.glyphScaleSlider.valueChanged.connect(self._update_glyph_scale)
    self.basinsBox.toggled.connect(self._on_basins_toggled)
    self.mergeBasinsBox.toggled.connect(self._on_merge_basins_toggled)
    self.boundModeCombo.currentIndexChanged.connect(self._on_bound_mode_changed)
    self.basinOpacitySlider.valueChanged.connect(self._on_basin_opacity_slider_changed)
    self.basinOpacityBox.textChanged.connect(partial(self._on_basin_opacity_box_changed, False))
    self.basinOpacityBox.editingFinished.connect(partial(self._on_basin_opacity_box_changed, True))

    # CP table dock controls
    self.filterCombo.currentIndexChanged.connect(self._populate_table)
    self.clearSelButton.clicked.connect(self.clear_cp_selection)
    self.exportCsvButton.clicked.connect(self.export_csv)
    self.cpTable.itemSelectionChanged.connect(self._on_table_selection_changed)

  def contextMenuEvent(self, event):
    if (getattr(self, 'iren', None) is not None):
      try:
        self.iren.RightButtonReleaseEvent()
      except Exception:
        pass
    menu = self.createPopupMenu()
    if (menu is None):
      return
    for act in menu.actions():
      if (act.text() == self.optionsDock.windowTitle()):
        if act.isChecked():
          self.optionsDock.setFeatures(self.optionsDock.features() & ~QDockWidget.DockWidgetClosable)
        else:
          self.optionsDock.setFeatures(self.optionsDock.features() | QDockWidget.DockWidgetClosable)
    exec_qt(menu, event.globalPos())

  def _on_table_button_clicked(self, checked):
    if checked:
      was_vis = self.tableDock.isVisible()
      self.tableDock.show()
      self.tableDock.raise_()
      if (not was_vis) and self.isVisible() and (not self.isMinimized()):
        pass
      else:
        self._ensure_needed_stages()
      if self.is_computing() and ((self.qtaim_state is None) or (self.qtaim_state.get('cps') is None)):
        self.detailLabel.setText('Computing critical points and basin populations...')
    else:
      self.tableDock.hide()

  def _on_table_dock_visibility(self, visible):
    if (not self._shutting_down_vtk) and (not self.isMinimized()) and self.isVisible():
      self.tableButton.blockSignals(True)
      self.tableButton.setChecked(bool(visible))
      self.tableButton.blockSignals(False)
      if visible:
        self._ensure_needed_stages()
        if self.is_computing() and ((self.qtaim_state is None) or (self.qtaim_state.get('cps') is None)):
          self.detailLabel.setText('Computing critical points and basin populations...')

  def _apply_default_size_from_main(self, lock=False):
    if self._has_saved_size or (self.parent() is None):
      return
    p = self.parent()
    p_frame = getattr(p, 'frame', None)
    if (p_frame is None) or (p_frame.width() < 50) or (p_frame.height() < 50):
      return
    list_dock = getattr(p, 'listDock', None)
    if (list_dock is not None) and list_dock.isVisible() and (not list_dock.isFloating()):
      mw_vtk = max(50, p.width())
    else:
      mw_vtk = max(50, p_frame.width())
    collapse_btn = getattr(p, 'collapseButton', None)
    if (collapse_btn is not None) and collapse_btn.isChecked() and hasattr(p, 'optionsBody'):
      mh_vtk = max(50, p_frame.height() - p.optionsBody.sizeHint().height())
    else:
      mh_vtk = max(50, p_frame.height())
    main_ar = float(np.clip(float(mw_vtk) / float(mh_vtk), 0.75, 2.5))

    min_hint = self.minimumSizeHint()
    target_w = max(self.width(), min_hint.width())
    if self.isVisible() and (self.frame.height() > 50) and (self.frame.width() > 50):
      q_chrome = max(0, self.height() - self.frame.height())
      q_vtk_w = self.frame.width()
    else:
      q_chrome = (
        self.mainMenu.sizeHint().height()
        + self.optionsTitleBar.sizeHint().height()
        + self.optionsBody.sizeHint().height()
        + self.statusBar().sizeHint().height()
        + 6
      )
      q_vtk_w = target_w
    target_h = max(min_hint.height(), int(round(float(q_vtk_w) / main_ar)) + q_chrome)

    if (os.environ.get('QT_QPA_PLATFORM', '') != 'offscreen'):
      try:
        ps = QApplication.primaryScreen()
        scr = ps.virtualSiblingAt(p.frameGeometry().center()) if (ps is not None) else None
        if (scr is None):
          scr = ps
        if (scr is not None):
          avail_h = scr.availableGeometry().height()
          if (avail_h >= 400):
            target_h = min(target_h, avail_h)
      except Exception:
        pass

    self._applying_default_size = True
    try:
      self.resize(target_w, target_h)
    finally:
      self._applying_default_size = False
    if lock:
      self._saved_size = QSize(self.size())
      self._has_saved_size = True

  def set_pos(self):
    if ((not self.pos_initialized) and (self.parent() is not None)):
      self._apply_default_size_from_main(lock=False)
      p = self.parent()
      self.move(p.frameGeometry().topLeft() + p.rect().center() - self.rect().center())
      self.pos_initialized = True

  def setStatus(self, text, force=False):
    now = time.time()
    if force or (now - self._timestamp >= 0.04):
      self.statusLabel.setText(str(text))
      self._timestamp = now

  def show_error(self, error):
    msg = QMessageBox(self)
    msg.setIcon(QMessageBox.Critical)
    msg.setWindowTitle('Analysis Error')
    msg.setText(str(error))
    msg.setStandardButtons(QMessageBox.Ok)
    exec_qt(msg)

  def is_computing(self):
    return (self._worker is not None) and self._worker.isRunning()

  def cancel_computation(self):
    if self.is_computing():
      self._worker.cancel()
      self.setStatus('Cancelling...', force=True)

  def current_accuracy(self):
    return self.accuracyCombo.currentText().split()[0]

  def _is_periodic_grid(self):
    main = self.parent()
    return bool((main is not None) and getattr(main, 'isPeriodicGrid', False) and (getattr(main, 'orbitals', None) is not None))

  def _current_cell_translations(self):
    if (not self._is_periodic_grid()):
      return [np.zeros(3, dtype=np.float64)]
    _, t_vecs = self.parent().orbitals.cell_translations(self._cell_counts)
    return t_vecs

  def _remove_clone_list(self, attr_name):
    items = getattr(self, attr_name, None) or []
    if (self.ren is not None):
      for it in items:
        act = it[1] if isinstance(it, tuple) else it
        if (act is not None):
          self.ren.RemoveActor(act)
    setattr(self, attr_name, [])

  def _rebuild_single_actor_clones(self, base_actor, attr_name):
    self._remove_clone_list(attr_name)
    if (self.ren is None) or (base_actor is None) or (not self._is_periodic_grid()) or (self._cell_counts == (1, 1, 1)):
      return
    clones = clone_translated_actors(base_actor, self._current_cell_translations())
    for act in clones:
      self.ren.AddActor(act)
    setattr(self, attr_name, clones)

  def _rebuild_qtaim_topo_clones(self):
    self._remove_clone_list('_cp_actor_clones')
    self._remove_clone_list('_bond_path_clones')
    self._remove_clone_list('_ring_path_clones')
    self._remove_clone_list('_cage_path_clones')
    self._remove_clone_list('_basin_actor_clones')
    self._built_clone_counts = self._cell_counts
    if (self.ren is None) or (not self._is_periodic_grid()) or (self._cell_counts == (1, 1, 1)):
      return
    t_vecs = self._current_cell_translations()
    for cp_idx, act, _, _ in self._cp_actors:
      for c_act in clone_translated_actors(act, t_vecs):
        self.ren.AddActor(c_act)
        self._cp_actor_clones.append((cp_idx, c_act))
    for _, act, _ in self._bond_path_actors:
      for c_act in clone_translated_actors(act, t_vecs):
        self.ren.AddActor(c_act)
        self._bond_path_clones.append(c_act)
    for _, _, act, _ in self._ring_path_actors:
      for c_act in clone_translated_actors(act, t_vecs):
        self.ren.AddActor(c_act)
        self._ring_path_clones.append(c_act)
    for _, _, act, _ in self._cage_path_actors:
      for c_act in clone_translated_actors(act, t_vecs):
        self.ren.AddActor(c_act)
        self._cage_path_clones.append(c_act)
    for _, act, _, _, _ in self._basin_actors:
      for c_act in clone_translated_actors(act, t_vecs):
        self.ren.AddActor(c_act)
        self._basin_actor_clones.append(c_act)

  def _rebuild_periodic_clones(self):
    self._rebuild_single_actor_clones(self.surface, '_surface_clones')
    self._rebuild_single_actor_clones(self._surf_highlight_actor, '_surf_highlight_clones')
    self._rebuild_single_actor_clones(self._surf_rest_actor, '_surf_rest_clones')
    self._rebuild_single_actor_clones(self.laplacian_surface, '_laplacian_clones')
    self._rebuild_single_actor_clones(self.gradient, '_gradient_clones')
    self._rebuild_qtaim_topo_clones()

  def _update_periodic_ui_state(self):
    is_per = self._is_periodic_grid()
    if is_per:
      pbc = self.parent().orbitals.pbc
      self.cellsGroup.show()
      for box, idx, flag in (
        (self.cellsABox, 0, pbc[0]),
        (self.cellsBBox, 1, pbc[1]),
        (self.cellsCBox, 2, pbc[2]),
      ):
        box.blockSignals(True)
        box.setValue(int(self._cell_counts[idx]) if flag else 1)
        box.setEnabled(bool(flag))
        box.blockSignals(False)
      self.cellsResetButton.setEnabled(self._cell_counts != (1, 1, 1))
    else:
      self.cellsGroup.hide()

  def _on_cells_spin_changed(self, _val=None):
    if (not self.ready):
      return
    self.set_cell_counts(
      (self.cellsABox.value(), self.cellsBBox.value(), self.cellsCBox.value()),
      fit_view=True,
      sync_main=True,
    )

  def reset_cells(self):
    self.set_cell_counts((1, 1, 1), fit_view=True, sync_main=True)

  def set_cell_counts(self, counts, fit_view=True, sync_main=True):
    if (not self._is_periodic_grid()):
      norm_counts = (1, 1, 1)
    else:
      pbc = self.parent().orbitals.pbc
      norm_counts = (
        max(1, min(9, int(counts[0]))) if pbc[0] else 1,
        max(1, min(9, int(counts[1]))) if pbc[1] else 1,
        max(1, min(9, int(counts[2]))) if pbc[2] else 1,
      )
    changed = (norm_counts != self._cell_counts)
    self._cell_counts = norm_counts
    self._update_periodic_ui_state()
    if (not changed) and (self._built_clone_counts == self._cell_counts):
      return
    t_vecs = self._current_cell_translations()
    if not any(np.allclose(self._selected_cp_shift, tv, atol=1e-6) for tv in t_vecs):
      self._selected_cp_shift = np.zeros(3, dtype=np.float64)
    self._rebuild_periodic_clones()
    self._update_cp_visibility(render=False)
    self._apply_selection_highlight(render=False, rebuild_surface_patch=False)
    self._update_summary_labels()
    if (self.ren is not None) and self.ready:
      if fit_view:
        self.reset_camera(restore=False, align=False)
      else:
        self.vtk_update()
    main = self.parent()
    if sync_main and (main is not None) and hasattr(main, 'set_cell_counts'):
      main.set_cell_counts(self._cell_counts, fit_view=True, sync_qtaim=False)

  def _current_density_choice(self):
    idx = self.densityCombo.currentIndex()
    if (0 <= idx < len(self._density_choices)):
      return self._density_choices[idx]
    return None

  def _populate_density_combo_for_file(self):
    main = self.parent()
    orb = getattr(main, 'orbitals', None) if (main is not None) else None
    src = getattr(orb, 'source', None) if (orb is not None) else None
    orb_token = (id(orb), getattr(orb, 'file', ''), getattr(src, 'is_overlay', False)) if (orb is not None) else None
    self._state_cache.ensure_orb_token(orb_token)
    if (orb_token == self._populated_orb_id):
      return

    self._populated_orb_id = orb_token
    is_grid = bool(getattr(main, 'isGrid', False)) if (main is not None) else False
    choices = list_state_densities(orb, is_grid=is_grid) if (orb is not None) else []
    self._density_choices = choices

    self.densityCombo.blockSignals(True)
    self.densityCombo.clear()
    default_idx = 0
    dens_mode = getattr(main, 'dens', '') if (main is not None) else ''
    main_root = getattr(main, 'root', None) if (main is not None) else None
    main_orb_idx = (getattr(main, 'orbital', 1) - 1) if (main is not None and getattr(main, 'orbital', None)) else 0
    for i, (mode, key, lbl) in enumerate(choices):
      self.densityCombo.addItem(lbl)
      if is_grid and (key == main_orb_idx):
        default_idx = i
      elif (not is_grid) and (mode == dens_mode) and (key == main_root):
        default_idx = i
    if choices:
      self.densityCombo.setCurrentIndex(default_idx)
    self.densityCombo.setEnabled(len(choices) > 1)
    self.densityCombo.blockSignals(False)

  def _on_density_combo_changed(self, _idx):
    if (not self.ready):
      return
    self.sync(force_recompute=False)

  def _on_accuracy_combo_changed(self, _idx):
    if (not self.ready):
      return
    self._cancel_active_worker()
    self._clear_qtaim_actors()
    self._clear_surface_split_actors(restore_full=True)
    self.qtaim_state = None
    self._surf_vert_att_cache = None
    self._surf_split_pd_cache = {}
    self.selected_cp_idx = None
    self._restore_topology_from_cache(self._density_signature, self._box_spec)
    self._populate_table()
    self._update_summary_labels()
    self._update_surface_visibility_state(render=False)
    if self.gradientBox.isChecked():
      self._rebuild_or_update_gradient(render=True)
    self._ensure_needed_stages()

  # --- Isovalue & Opacity Properties (shared between density surface and IAS clipping) ---

  @property
  def isovalue(self):
    return self._isovalue

  @isovalue.setter
  def isovalue(self, value):
    val = float(np.clip(value, self._minval, max(self._maxval, self._minval * 1.1)))
    self._isovalue = val
    self._iso_drag_timer.stop()
    self._surf_split_timer.stop()
    self._surf_split_needs_refine = False
    self._sync_isovalue_widgets()
    self._apply_isovalue_to_actors(render=True, rough_split=False)

  def _sync_isovalue_widgets(self):
    logrange = math.log(max(self._maxval / max(self._minval, 1e-30), 1.000001))
    reldist = np.clip(math.log(max(self._isovalue, self._minval) / max(self._minval, 1e-30)) / logrange, 0.0, 1.0)
    smin = self.isovalueSlider.minimum()
    smax = self.isovalueSlider.maximum()
    sval = int(round(smin + reldist * (smax - smin)))
    self.isovalueSlider.blockSignals(True)
    self.isovalueSlider.setValue(sval)
    self.isovalueSlider.blockSignals(False)
    if (not self.isovalueBox.hasFocus()):
      fix_box(self.isovalueBox, '{0:.4g}'.format(self._isovalue))

  def _apply_isovalue_to_actors(self, render=True, rough_split=False):
    if (self.surface is not None):
      contour = get_input_type(self.surface.GetMapper(), IMAGE_CONTOUR_TYPES)
      if (contour is not None):
        contour.SetNumberOfContours(1)
        contour.SetValue(0, self._isovalue)
    iso_val = float(self._isovalue)
    for _, _, _, clip, _ in self._basin_actors:
      clip.SetValue(iso_val)

    self._update_summary_labels()
    if self._is_attractor_selected() and self.tableDock.isVisible():
      self._update_detail_panel()

    if self._is_attractor_selected() and self.surfaceBox.isChecked():
      if rough_split:
        self._refresh_surface_attractor_patch(render=False, rough=True, stop_timer=False)
      else:
        self._refresh_surface_attractor_patch(render=False, rough=False, stop_timer=True)

    if render:
      self.vtk_update()

  def _flush_iso_drag_preview(self):
    self._last_iso_preview_t = time.time()
    self._apply_isovalue_to_actors(render=True, rough_split=True)

  def _refine_surface_attractor_patch(self):
    if self.isovalueSlider.isSliderDown():
      self._surf_split_needs_refine = True
      self._surf_split_timer.start(220)
      return
    if self._iso_drag_timer.isActive():
      self._iso_drag_timer.stop()
      self._apply_isovalue_to_actors(render=False, rough_split=False)
      self._surf_split_needs_refine = False
      self.vtk_update()
      return
    self._surf_split_needs_refine = False
    if self._is_attractor_selected():
      if self.tableDock.isVisible():
        self._update_detail_panel()
      if self.surfaceBox.isChecked():
        self._refresh_surface_attractor_patch(render=True, rough=False, stop_timer=True)

  def _on_isovalue_slider_released(self):
    if self._iso_drag_timer.isActive():
      self._iso_drag_timer.stop()
      self._surf_split_timer.stop()
      self._surf_split_needs_refine = False
      self._apply_isovalue_to_actors(render=True, rough_split=False)
    elif self._surf_split_needs_refine or self._surf_split_timer.isActive():
      self._surf_split_timer.stop()
      self._surf_split_needs_refine = False
      if self._is_attractor_selected():
        if self.tableDock.isVisible():
          self._update_detail_panel()
        if self.surfaceBox.isChecked():
          self._refresh_surface_attractor_patch(render=True, rough=False, stop_timer=True)

  def _set_isovalue_interactive(self, value, sync_slider=False):
    val = float(np.clip(value, self._minval, max(self._maxval, self._minval * 1.1)))
    self._isovalue = val
    if sync_slider:
      logrange = math.log(max(self._maxval / max(self._minval, 1e-30), 1.000001))
      reldist = np.clip(math.log(max(val, self._minval) / max(self._minval, 1e-30)) / logrange, 0.0, 1.0)
      smin = self.isovalueSlider.minimum()
      smax = self.isovalueSlider.maximum()
      self.isovalueSlider.blockSignals(True)
      self.isovalueSlider.setValue(int(round(smin + reldist * (smax - smin))))
      self.isovalueSlider.blockSignals(False)
    if (not self.isovalueBox.hasFocus()):
      fix_box(self.isovalueBox, '{0:.4g}'.format(self._isovalue))

    need_split = self._is_attractor_selected() and self.surfaceBox.isChecked()
    if need_split:
      self._surf_split_needs_refine = True
      self._surf_split_timer.start(220)

    if self.isovalueSlider.isSliderDown():
      now = time.time()
      if (now - self._last_iso_preview_t >= 0.025) and (not self._iso_drag_timer.isActive()):
        self._flush_iso_drag_preview()
      elif (not self._iso_drag_timer.isActive()):
        rem_ms = max(8, int(round(25.0 - 1000.0 * (now - self._last_iso_preview_t))))
        self._iso_drag_timer.start(rem_ms)
    else:
      self._apply_isovalue_to_actors(render=True, rough_split=need_split)

  def _on_isovalue_slider_changed(self, value):
    smin = self.isovalueSlider.minimum()
    smax = self.isovalueSlider.maximum()
    logrange = math.log(max(self._maxval / max(self._minval, 1e-30), 1.000001))
    reldist = float(value - smin) / max(1, smax - smin)
    self._set_isovalue_interactive(self._minval * math.exp(reldist * logrange), sync_slider=False)

  def _on_isovalue_box_changed(self, fix=False, _txt=None):
    try:
      val = float(self.isovalueBox.text())
      if (val > 0.0) and (not fix):
        self._set_isovalue_interactive(val, sync_slider=True)
    except Exception:
      pass
    if fix:
      fix_box(self.isovalueBox, '{0:.4g}'.format(self._isovalue))
      if self._surf_split_needs_refine or self._surf_split_timer.isActive():
        self._surf_split_timer.stop()
        self._refine_surface_attractor_patch()

  def step_isovalue(self, sign, more=False):
    if (not self.isovalueSlider.isEnabled()):
      return
    step = self.isovalueSlider.pageStep() if more else self.isovalueSlider.singleStep()
    self.isovalueSlider.setValue(self.isovalueSlider.value() + sign * step)

  @property
  def opacity(self):
    return self._opacity

  @opacity.setter
  def opacity(self, value):
    val = float(np.clip(value, 0.0, 1.0))
    self._opacity = val
    self._sync_opacity_widgets()
    self._apply_density_surface_opacities()
    self.vtk_update()

  def _apply_density_surface_opacities(self):
    if (self.surface is not None):
      set_opacity_wrapper(self.surface, self._opacity)
    if (self._surf_highlight_actor is not None):
      set_opacity_wrapper(self._surf_highlight_actor, min(0.95, self._opacity + 0.30))
    if (self._surf_rest_actor is not None):
      set_opacity_wrapper(self._surf_rest_actor, max(0.08, 0.45 * self._opacity))

  def _sync_opacity_widgets(self):
    smin = self.opacitySlider.minimum()
    smax = self.opacitySlider.maximum()
    sval = int(round(smin + self._opacity * (smax - smin)))
    self.opacitySlider.blockSignals(True)
    self.opacitySlider.setValue(sval)
    self.opacitySlider.blockSignals(False)
    if (not self.opacityBox.hasFocus()):
      fix_box(self.opacityBox, '{0:.2f}'.format(self._opacity))

  def _on_opacity_slider_changed(self, value):
    smin = self.opacitySlider.minimum()
    smax = self.opacitySlider.maximum()
    self.opacity = float(value - smin) / max(1, smax - smin)

  def _on_opacity_box_changed(self, fix=False, _txt=None):
    try:
      val = float(self.opacityBox.text())
      if (0.0 <= val <= 1.0) and (not fix):
        self.opacity = val
    except Exception:
      pass
    if fix:
      fix_box(self.opacityBox, '{0:.2f}'.format(self._opacity))

  def step_opacity(self, sign, more=False):
    if (not self.opacitySlider.isEnabled()):
      return
    step = self.opacitySlider.pageStep() if more else self.opacitySlider.singleStep()
    self.opacitySlider.setValue(self.opacitySlider.value() + sign * step)

  def _on_surface_toggled(self, _checked):
    if self.surfaceBox.isChecked() and self._is_attractor_selected() and (self._surf_highlight_actor is None):
      self._refresh_surface_attractor_patch(render=True)
    else:
      self._update_surface_visibility_state(render=True)

  def _update_surface_visibility_state(self, render=True):
    show_surf = bool(self.surfaceBox.isChecked())
    has_split = show_surf and self._is_attractor_selected() and (
      (self._surf_highlight_actor is not None) or (self._surf_rest_actor is not None)
    )
    set_actor_group_visibility(self.surface, self._surface_clones, show_surf and (not has_split))
    set_actor_group_visibility(self._surf_highlight_actor, self._surf_highlight_clones, has_split)
    set_actor_group_visibility(self._surf_rest_actor, self._surf_rest_clones, has_split)
    if render:
      self.vtk_update()

  # --- Secondary Scalar Field (Laplacian / 1-RDM ELF / LOL) & Gradient Streamlines ---

  def _current_secondary_field(self):
    idx = self.secondaryFieldCombo.currentIndex()
    if (idx == 1):
      return 'elf'
    if (idx == 2):
      return 'lol'
    return 'lapl'

  def _active_secondary_volume(self):
    sec = self._current_secondary_field()
    if (sec == 'elf'):
      return (self._elf_img, self._elf_transform, self._elf_3d, False)
    if (sec == 'lol'):
      return (self._lol_img, self._lol_transform, self._lol_3d, False)
    return (self._laplacian_img, self._laplacian_transform, self._laplacian_3d, self._laplacian_is_num)

  def _update_secondary_field_availability(self, is_analytical):
    allow_kin = bool(is_analytical)
    model = self.secondaryFieldCombo.model()
    for idx, base_tip in (
      (1, '1-RDM Electron Localization Function (Savin / Kohout–Savin kinetic formulation)'),
      (2, 'Localized-Orbital Locator (Schmider–Becke 1-RDM kinetic formulation)'),
    ):
      it = model.item(idx) if (model is not None) else None
      if (it is not None):
        it.setEnabled(allow_kin)
      tip = base_tip if allow_kin else (base_tip + ' — unavailable for precomputed grid files')
      self.secondaryFieldCombo.setItemData(idx, tip, Qt.ToolTipRole)
    if (not allow_kin) and (self.secondaryFieldCombo.currentIndex() != 0):
      self.secondaryFieldCombo.setCurrentIndex(0)

  def _cycle_secondary_field(self, step):
    cnt = self.secondaryFieldCombo.count()
    if (cnt <= 1) or (not self.secondaryFieldCombo.isEnabled()):
      return
    model = self.secondaryFieldCombo.model()
    cur = self.secondaryFieldCombo.currentIndex()
    for k in range(1, cnt + 1):
      nxt = (cur + step * k) % cnt
      it = model.item(nxt) if (model is not None) else None
      if (it is None) or it.isEnabled():
        if (nxt != cur):
          self.secondaryFieldCombo.setCurrentIndex(nxt)
        break

  def _update_laplacian_mode_label(self):
    lapl_txt = 'Laplacian (num.)' if self.num_laplacian else 'Laplacian'
    if (self.secondaryFieldCombo.itemText(0) != lapl_txt):
      self.secondaryFieldCombo.setItemText(0, lapl_txt)
    sec = self._current_secondary_field()
    self._sec_field = sec
    is_lapl = (sec == 'lapl')
    self.laplacianSignCombo.setEnabled(is_lapl)
    self.laplacianValueSlider.setInvertedAppearance(is_lapl)
    self.laplacianValueSlider.setInvertedControls(is_lapl)
    if is_lapl:
      if self.num_laplacian:
        self.laplacianBox.setToolTip('Compute and display numerical Laplacian (∇²ρ) isosurface (Ctrl+Shift+L for analytical)')
        self.saveCubeAction.setToolTip('Save numerical Laplacian volume in cube format')
      else:
        self.laplacianBox.setToolTip('Compute and display analytical Laplacian (∇²ρ) isosurface (Ctrl+Shift+L for numerical)')
        self.saveCubeAction.setToolTip('Save analytical Laplacian volume in cube format')
      self.saveCubeAction.setText('Save Laplacian c&ube...')
      self.laplacianValueSlider.setToolTip('Set magnitude for the Laplacian isosurface (inverse log scale)')
      self.laplacianValueBox.setToolTip('Laplacian isovalue |∇²ρ| (a.u.)')
    elif (sec == 'elf'):
      self.laplacianBox.setToolTip('Compute and display 1-RDM Electron Localization Function (1-RDM ELF) isosurface')
      self.saveCubeAction.setText('Save 1-RDM ELF c&ube...')
      self.saveCubeAction.setToolTip('Save 1-RDM ELF volume in cube format')
      self.laplacianValueSlider.setToolTip('Set 1-RDM ELF isovalue in [0, 1] (linear scale)')
      self.laplacianValueBox.setToolTip('1-RDM ELF isovalue (0–1)')
    else:
      self.laplacianBox.setToolTip('Compute and display Localized-Orbital Locator (LOL) isosurface')
      self.saveCubeAction.setText('Save LOL c&ube...')
      self.saveCubeAction.setToolTip('Save LOL volume in cube format')
      self.laplacianValueSlider.setToolTip('Set LOL isovalue in [0, 1] (linear scale)')
      self.laplacianValueBox.setToolTip('LOL isovalue (0–1)')
    self._update_save_cube_enabled()

  def _on_secondary_field_changed(self, _idx):
    self._sec_field = self._current_secondary_field()
    self._update_laplacian_mode_label()
    self._sync_lapl_value_widgets()
    if (not self.ready):
      return
    act_img, _, _, _ = self._active_secondary_volume()
    need_recompute = (act_img is None) or (
      (self._sec_field == 'lapl') and (self._laplacian_computed_num != bool(self.num_laplacian))
    )
    if self.laplacianBox.isChecked():
      if need_recompute:
        if (self.laplacian_surface is not None):
          set_actor_group_visibility(self.laplacian_surface, self._laplacian_clones, False)
          self.vtk_update()
        self._ensure_needed_stages()
        return
      if (self.laplacian_surface is None) or (self._built_sec_field_img_id != id(act_img)):
        self._build_laplacian_surface_actor()
      else:
        self._apply_laplacian_contours(render=False)
        set_actor_group_visibility(self.laplacian_surface, self._laplacian_clones, True)
      self.vtk_update()
    else:
      if (self.laplacian_surface is not None) and ((act_img is None) or (self._built_sec_field_img_id != id(act_img))):
        self._remove_clone_list('_laplacian_clones')
        if (self.ren is not None):
          self.ren.RemoveActor(self.laplacian_surface)
        self.laplacian_surface = None
        self._built_sec_field_img_id = None

  def toggle_numerical_laplacian(self):
    self.num_laplacian = not self.num_laplacian
    main = self.parent()
    if (main is not None) and hasattr(main, 'num_laplacian'):
      main.num_laplacian = self.num_laplacian
    self._update_laplacian_mode_label()
    mode_txt = 'numerical' if self.num_laplacian else 'analytical'
    self.setStatus('Switched to {0} Laplacian.'.format(mode_txt), force=True)
    want_num = bool(self.num_laplacian)
    cached_l3d = self._lapl_num_3d if want_num else self._lapl_ana_3d
    if (cached_l3d is not None) and (self._density_img is not None) and (self._density_transform is not None):
      ng, orig, spac, mat4 = _extract_vtk_volume_geometry(self._density_img, self._density_transform)
      l_img, l_tr = _make_vtk_volume_from_3d(ng, orig, spac, mat4, cached_l3d)
      self._install_laplacian_volume(l_img, l_tr, cached_l3d, is_numerical=want_num, save_cache=False)
      return
    if self.laplacianBox.isChecked() and (self._current_secondary_field() == 'lapl'):
      self._ensure_needed_stages()

  def _cycle_laplacian_sign(self, step):
    cnt = self.laplacianSignCombo.count()
    if (cnt > 0) and self.laplacianSignCombo.isEnabled():
      self.laplacianSignCombo.setCurrentIndex((self.laplacianSignCombo.currentIndex() + step) % cnt)

  def _laplacian_sign_flags(self):
    idx = self.laplacianSignCombo.currentIndex()
    if (idx == 0):
      return (True, False)
    if (idx == 1):
      return (False, True)
    return (True, True)

  @property
  def lapl_isovalue(self):
    sec = self._current_secondary_field()
    return float(self._sec_values.get(sec, self._lapl_isovalue))

  @lapl_isovalue.setter
  def lapl_isovalue(self, value):
    sec = self._current_secondary_field()
    if (sec == 'lapl'):
      val = float(np.clip(value, self._lapl_minval, max(self._lapl_maxval, self._lapl_minval * 1.1)))
      self._lapl_isovalue = val
    else:
      val = float(np.clip(value, 0.0, 1.0))
    self._sec_values[sec] = val
    self._sync_lapl_value_widgets()
    self._apply_laplacian_contours(render=True)

  def _sync_lapl_value_widgets(self):
    sec = self._current_secondary_field()
    cur_val = float(self._sec_values.get(sec, self._lapl_isovalue))
    smin = self.laplacianValueSlider.minimum()
    smax = self.laplacianValueSlider.maximum()
    if (sec == 'lapl'):
      logrange = math.log(max(self._lapl_maxval / max(self._lapl_minval, 1e-30), 1.000001))
      reldist = np.clip(math.log(max(cur_val, self._lapl_minval) / max(self._lapl_minval, 1e-30)) / logrange, 0.0, 1.0)
    else:
      reldist = float(np.clip(cur_val, 0.0, 1.0))
    sval = int(round(smin + reldist * (smax - smin)))
    self.laplacianValueSlider.blockSignals(True)
    self.laplacianValueSlider.setValue(sval)
    self.laplacianValueSlider.blockSignals(False)
    if (not self.laplacianValueBox.hasFocus()):
      fix_box(self.laplacianValueBox, '{0:.4g}'.format(cur_val))

  def _apply_laplacian_contours(self, render=True):
    if (self.laplacian_surface is not None):
      contour = get_input_type(self.laplacian_surface.GetMapper(), IMAGE_CONTOUR_TYPES)
      if (contour is not None):
        sec = self._current_secondary_field()
        cur_val = float(self._sec_values.get(sec, self._lapl_isovalue))
        if (sec == 'lapl'):
          show_pos, show_neg = self._laplacian_sign_flags()
          vals = []
          if show_pos:
            vals.append(+cur_val)
          if show_neg:
            vals.append(-cur_val)
        else:
          vals = [+cur_val]
        contour.SetNumberOfContours(len(vals))
        for i, v in enumerate(vals):
          contour.SetValue(i, v)
    if render and self.laplacianBox.isChecked():
      self.vtk_update()

  def _on_lapl_value_slider_changed(self, value):
    smin = self.laplacianValueSlider.minimum()
    smax = self.laplacianValueSlider.maximum()
    reldist = float(value - smin) / max(1, smax - smin)
    if (self._current_secondary_field() == 'lapl'):
      logrange = math.log(max(self._lapl_maxval / max(self._lapl_minval, 1e-30), 1.000001))
      self.lapl_isovalue = self._lapl_minval * math.exp(reldist * logrange)
    else:
      self.lapl_isovalue = float(np.clip(reldist, 0.0, 1.0))

  def _on_lapl_value_box_changed(self, fix=False, _txt=None):
    sec = self._current_secondary_field()
    try:
      val = float(self.laplacianValueBox.text())
      valid = (val > 0.0) if (sec == 'lapl') else (0.0 <= val <= 1.0)
      if valid and (not fix):
        self._sec_values[sec] = val
        if (sec == 'lapl'):
          self._lapl_isovalue = val
          logrange = math.log(max(self._lapl_maxval / max(self._lapl_minval, 1e-30), 1.000001))
          reldist = np.clip(math.log(max(val, self._lapl_minval) / max(self._lapl_minval, 1e-30)) / logrange, 0.0, 1.0)
        else:
          reldist = float(np.clip(val, 0.0, 1.0))
        smin = self.laplacianValueSlider.minimum()
        smax = self.laplacianValueSlider.maximum()
        self.laplacianValueSlider.blockSignals(True)
        self.laplacianValueSlider.setValue(int(round(smin + reldist * (smax - smin))))
        self.laplacianValueSlider.blockSignals(False)
        self._apply_laplacian_contours(render=True)
    except Exception:
      pass
    if fix:
      fix_box(self.laplacianValueBox, '{0:.4g}'.format(self.lapl_isovalue))

  @property
  def lapl_opacity(self):
    return self._lapl_opacity

  @lapl_opacity.setter
  def lapl_opacity(self, value):
    val = float(np.clip(value, 0.0, 1.0))
    self._lapl_opacity = val
    self._sync_lapl_opacity_widgets()
    if (self.laplacian_surface is not None):
      set_opacity_wrapper(self.laplacian_surface, self._lapl_opacity)
    if self.laplacianBox.isChecked():
      self.vtk_update()

  def _sync_lapl_opacity_widgets(self):
    smin = self.laplacianOpacitySlider.minimum()
    smax = self.laplacianOpacitySlider.maximum()
    sval = int(round(smin + self._lapl_opacity * (smax - smin)))
    self.laplacianOpacitySlider.blockSignals(True)
    self.laplacianOpacitySlider.setValue(sval)
    self.laplacianOpacitySlider.blockSignals(False)
    if (not self.laplacianOpacityBox.hasFocus()):
      fix_box(self.laplacianOpacityBox, '{0:.2f}'.format(self._lapl_opacity))

  def _on_lapl_opacity_slider_changed(self, value):
    smin = self.laplacianOpacitySlider.minimum()
    smax = self.laplacianOpacitySlider.maximum()
    self.lapl_opacity = float(value - smin) / max(1, smax - smin)

  def _on_lapl_opacity_box_changed(self, fix=False, _txt=None):
    try:
      val = float(self.laplacianOpacityBox.text())
      if (0.0 <= val <= 1.0) and (not fix):
        self.lapl_opacity = val
    except Exception:
      pass
    if fix:
      fix_box(self.laplacianOpacityBox, '{0:.2f}'.format(self._lapl_opacity))

  def _on_laplacian_sign_changed(self, _idx):
    self._apply_laplacian_contours(render=True)

  def _on_laplacian_toggled(self, checked):
    if checked:
      sec = self._current_secondary_field()
      act_img, _, _, _ = self._active_secondary_volume()
      need_recompute = (act_img is None) or (
        (sec == 'lapl') and (self._laplacian_computed_num != bool(self.num_laplacian))
      )
      if need_recompute:
        self._ensure_needed_stages()
        return
      if (self.laplacian_surface is None) or (self._built_sec_field_img_id != id(act_img)):
        self._build_laplacian_surface_actor()
    if (self.laplacian_surface is not None):
      set_actor_group_visibility(self.laplacian_surface, self._laplacian_clones, bool(checked))
    self.vtk_update()

  def sync_laplacian_texture_from_main(self, render=True):
    main = self.parent()
    tex = getattr(main, 'textureDock', None) if (main is not None) else None
    if (tex is None):
      return
    if (self._lapl_lut is not None):
      self._lapl_lut.SetTableValue(0, *tex.negcolor)
      self._lapl_lut.SetTableValue(1, *tex.zerocolor)
      self._lapl_lut.SetTableValue(2, *tex.poscolor)
    if (self.laplacian_surface is not None):
      prop = self.laplacian_surface.GetProperty()
      prop.SetColor(tex.zerocolor)
      prop.SetAmbientColor(tex.zerocolor)
      prop.SetDiffuseColor(tex.zerocolor)
      prop.SetAmbient(tex.ambient)
      prop.SetDiffuse(tex.diffuse)
      prop.SetSpecular(tex.specular)
      prop.SetSpecularPower(tex.power)
      prop.SetSpecularColor(tex.specularcolor)
      prop.SetInterpolation(tex.interpolation)
      prop.SetRepresentation(tex.representation)
      prop.SetLineWidth(tex.size)
      prop.SetPointSize(tex.size)
      set_opacity_wrapper(self.laplacian_surface, self._lapl_opacity)
    if render and self.laplacianBox.isChecked():
      self.vtk_update()
      if self._opengl_enabled and (getattr(main, 'vtkWidget', None) is not None):
        try:
          main.vtkWidget.GetRenderWindow().MakeCurrent()
        except Exception:
          pass

  def _clear_laplacian_data(self):
    self._remove_clone_list('_laplacian_clones')
    if (self.laplacian_surface is not None):
      if (self.ren is not None):
        self.ren.RemoveActor(self.laplacian_surface)
      self.laplacian_surface = None
    self._lapl_lut = None
    self._laplacian_img = None
    self._laplacian_transform = None
    self._laplacian_3d = None
    self._lapl_ana_3d = None
    self._lapl_num_3d = None
    self._laplacian_is_num = False
    self._laplacian_computed_num = None
    self._elf_img = None
    self._elf_transform = None
    self._elf_3d = None
    self._lol_img = None
    self._lol_transform = None
    self._lol_3d = None
    self._built_sec_field_img_id = None
    self._update_save_cube_enabled()

  def _install_laplacian_volume(self, img, tr, lapl_3d, is_numerical=False, save_cache=True):
    self._laplacian_img = img
    self._laplacian_transform = tr
    self._laplacian_3d = lapl_3d
    is_num = bool(is_numerical)
    self._laplacian_is_num = is_num
    self._laplacian_computed_num = is_num
    if is_num:
      self._lapl_num_3d = lapl_3d
    else:
      self._lapl_ana_3d = lapl_3d

    arr = np.asarray(lapl_3d, dtype=np.float64)
    abs_vals = np.abs(arr[np.isfinite(arr)])
    abs_pos = abs_vals[abs_vals > 0.0]
    maxval = float(np.max(abs_pos)) if (abs_pos.size > 0) else 10.0
    if (maxval <= 0.0) or (not np.isfinite(maxval)):
      maxval = 10.0
    min_raw = float(np.min(abs_pos)) if (abs_pos.size > 0) else 1e-6
    if (min_raw < 100.0):
      maxval = min(maxval, 100.0)
    minval = max(min_raw, 1e-6 * maxval)
    if (maxval <= minval):
      maxval = minval * 10.0
    self._lapl_minval = minval
    self._lapl_maxval = maxval
    self._lapl_isovalue = float(np.clip(self._sec_values['lapl'], self._lapl_minval, self._lapl_maxval))
    self._sec_values['lapl'] = self._lapl_isovalue
    if save_cache:
      self._save_current_volumes_to_cache()
    self._update_save_cube_enabled()
    if (self._current_secondary_field() == 'lapl'):
      self._sync_lapl_value_widgets()
      self._build_laplacian_surface_actor()
      self.vtk_update()

  def _install_elf_lol_volumes(self, elf_img, elf_tr, elf_3d, lol_img, lol_tr, lol_3d, save_cache=True):
    self._elf_img = elf_img
    self._elf_transform = elf_tr
    self._elf_3d = elf_3d
    self._lol_img = lol_img
    self._lol_transform = lol_tr
    self._lol_3d = lol_3d
    if save_cache:
      self._save_current_volumes_to_cache()
    self._update_save_cube_enabled()
    if (self._current_secondary_field() in ('elf', 'lol')):
      self._sync_lapl_value_widgets()
      self._build_laplacian_surface_actor()
      self.vtk_update()

  def _build_laplacian_surface_actor(self):
    act_img, act_tr, _, act_is_num = self._active_secondary_volume()
    if (self.ren is None) or (act_img is None) or (act_tr is None):
      return
    self._remove_clone_list('_laplacian_clones')
    if (self.laplacian_surface is not None):
      self.ren.RemoveActor(self.laplacian_surface)
      self.laplacian_surface = None
    self._built_sec_field_img_id = id(act_img)

    main = self.parent()
    tex = getattr(main, 'textureDock', None) if (main is not None) else None

    self._lapl_lut = vtk.vtkLookupTable()
    self._lapl_lut.SetNumberOfTableValues(3)
    if (tex is not None):
      self._lapl_lut.SetTableValue(0, *tex.negcolor)
      self._lapl_lut.SetTableValue(1, *tex.zerocolor)
      self._lapl_lut.SetTableValue(2, *tex.poscolor)
    else:
      self._lapl_lut.SetTableValue(0, 0.87, 0.47, 0.24)
      self._lapl_lut.SetTableValue(1, 0.67, 0.74, 0.82)
      self._lapl_lut.SetTableValue(2, 0.80, 0.87, 0.24)
    eps_f = float(np.finfo(float).eps)
    is_nonneg = (self._current_secondary_field() in ('elf', 'lol'))
    if is_nonneg:
      self._lapl_lut.SetTableRange(-3.0 * eps_f, -eps_f)
    else:
      self._lapl_lut.SetTableRange(-eps_f, eps_f)
    self._lapl_lut.SetNanColor(1, 1, 1, 1)

    is_per = self._is_periodic_grid()
    orb_l = getattr(main, 'orbitals', None) if is_per else None
    pbc_l = orb_l.pbc if (orb_l is not None) else (False, False, False)
    ushape_l = orb_l.unique_shape if (orb_l is not None) else None
    c = make_image_contour_filter()
    ext = list(act_img.GetExtent())
    if act_is_num and ((ext[1] - ext[0]) >= 2) and ((ext[3] - ext[2]) >= 2) and ((ext[5] - ext[4]) >= 2) and (not all(pbc_l)):
      voi = vtk.vtkExtractVOI()
      _set_vtk_input(voi, act_img)
      voi.SetVOI([
        ext[0] if pbc_l[0] else (ext[0] + 1), ext[1] if pbc_l[0] else (ext[1] - 1),
        ext[2] if pbc_l[1] else (ext[2] + 1), ext[3] if pbc_l[1] else (ext[3] - 1),
        ext[4] if pbc_l[2] else (ext[4] + 1), ext[5] if pbc_l[2] else (ext[5] - 1),
      ])
      voi.Update()
      img_for_norm = voi.GetOutput()
      c.SetInputConnection(voi.GetOutputPort())
    else:
      img_for_norm = act_img
      _set_vtk_input(c, act_img)

    if is_per:
      pnf = vtkPeriodicGradientNormalsFilter()
      pnf.SetInputConnection(c.GetOutputPort())
      pnf.configure(img_for_norm, pbc_l, ushape_l)
      geom_port = pnf.GetOutputPort()
    else:
      geom_port = c.GetOutputPort()

    t = vtk.vtkTransformPolyDataFilter()
    t.SetTransform(act_tr)
    t.SetInputConnection(geom_port)

    if is_nonneg:
      rv = vtk.vtkReverseSense()
      rv.SetInputConnection(t.GetOutputPort())
      rv.SetReverseCells(act_tr.GetMatrix().Determinant() < 0)
    else:
      pos = vtk.vtkClipPolyData()
      pos.SetInputConnection(t.GetOutputPort())
      neg = vtk.vtkClipPolyData()
      neg.InsideOutOn()
      neg.SetInputConnection(t.GetOutputPort())
      rvneg = vtk.vtkReverseSense()
      rvneg.SetInputConnection(neg.GetOutputPort())
      rvneg.ReverseCellsOn()
      rvneg.ReverseNormalsOn()
      fix_normals = vtkRenameArrayFilter()
      fix_normals.SetInputConnection(rvneg.GetOutputPort())
      fix_normals.SetIndex(1)
      fix_normals.SetName('Normals')
      tot = vtk.vtkAppendPolyData()
      tot.AddInputConnection(pos.GetOutputPort())
      tot.AddInputConnection(fix_normals.GetOutputPort())
      rv = vtk.vtkReverseSense()
      rv.SetInputConnection(tot.GetOutputPort())
      rv.SetReverseCells(act_tr.GetMatrix().Determinant() < 0)

    self.laplacian_surface = vtk.vtkActor()
    sh = AOIShader(texture=tex)
    if isinstance(sh, vtk.vtkOpenGLPolyDataMapper):
      m = sh
    else:
      m = vtk.vtkOpenGLPolyDataMapper()
      self.laplacian_surface.SetShaderProperty(sh)
    m.AddObserver(vtk.vtkCommand.UpdateShaderEvent, sh.update_shader)
    m.SetInputConnection(rv.GetOutputPort())
    m.UseLookupTableScalarRangeOn()
    m.SetLookupTable(self._lapl_lut)
    m.SetScalarVisibility(True)
    self.laplacian_surface.SetMapper(m)

    self.sync_laplacian_texture_from_main(render=False)
    self._apply_laplacian_contours(render=False)
    self.laplacian_surface.SetVisibility(bool(self.laplacianBox.isChecked()))
    self.ren.AddActor(self.laplacian_surface)
    self._rebuild_single_actor_clones(self.laplacian_surface, '_laplacian_clones')

  def _clear_gradient_actor(self):
    self._remove_clone_list('_gradient_clones')
    if (self.gradient is not None):
      if (self.ren is not None):
        self.ren.RemoveActor(self.gradient)
      self.gradient = None
    self._grad_built_sig = None

  def _rebuild_or_update_gradient(self, render=True):
    if (self.ren is None) or (self._density_img is None) or (self._density_transform is None):
      return
    main = self.parent()
    orb = getattr(main, 'orbitals', None) if (main is not None) else None
    centers = getattr(orb, 'centers', None) or []
    if (not centers):
      return

    params = get_accuracy_params(self.current_accuracy())
    line_dens = int(params['grad_line_density'])
    start_rad = float(params['grad_start_radius'])
    init_step = float(params['grad_init_step'])
    max_steps = int(params['grad_max_steps'])
    dir_id = self.gradDirectionGroup.checkedId()
    if (dir_id < 0):
      dir_id = vtk.vtkStreamTracer.BOTH

    grid_key = (id(self._density_img), id(self._density_transform))
    if (self.gradient is None) or (self._grad_built_sig is None) or (self._grad_built_sig[0] != grid_key):
      self._clear_gradient_actor()
      tf = vtk.vtkTransformFilter()
      tf.SetTransform(self._density_transform)
      _set_vtk_input(tf, self._density_img)
      g = vtk.vtkGradientFilter()
      g.SetInputConnection(tf.GetOutputPort())
      a = vtk.vtkAssignAttribute()
      a.SetInputConnection(g.GetOutputPort())
      a.Assign('Gradients', 'VECTORS', 'POINT_DATA')
      b = vtk.vtkArrayCalculator()
      b.SetInputConnection(a.GetOutputPort())
      b.AddScalarArrayName('Values')
      b.SetFunction('abs(Values)')
      b.SetResultArrayName('Values')
      b.ReplaceInvalidValuesOn()
      b.SetReplacementValue(0.0)
      b.Update()

      sl = vtk.vtkStreamTracer()
      sl.SetInputConnection(b.GetOutputPort())
      sl.SetIntegratorTypeToRungeKutta45()
      sl.SetMinimumIntegrationStep(1e-6)
      sl.SetTerminalSpeed(1e-8)
      sl.SetMaximumPropagation(100.0)
      sl.SetComputeVorticity(False)

      lut = vtk.vtkLookupTable()
      lut.SetAlphaRange(0.2, 0.8)
      lut.SetHueRange(0.75, 0.0)
      lut.SetScaleToLog10()
      lut.Build()

      slm = vtk.vtkPolyDataMapper()
      slm.SetInputConnection(sl.GetOutputPort())
      slm.InterpolateScalarsBeforeMappingOn()
      slm.SetLookupTable(lut)
      sr_min, sr_max = b.GetOutput().GetScalarRange()
      if (sr_max <= 0.0):
        sr_min, sr_max = (1e-5, 2.0)
      else:
        sr_min = max(1e-6, sr_min)
        if (sr_max <= sr_min):
          sr_max = sr_min * 10.0
      slm.SetScalarRange(sr_min, sr_max)

      self.gradient = vtk.vtkActor()
      self.gradient.SetMapper(slm)
      set_opacity_wrapper(self.gradient, 0.1)
      self.gradient.GetProperty().SetLineWidth(3)
      self.ren.AddActor(self.gradient)

    seeds = vtk.vtkAppendPolyData()
    for c_item in centers:
      s = vtk.vtkSphereSource()
      s.SetCenter(c_item['xyz'])
      s.SetThetaResolution(line_dens)
      s.SetPhiResolution(line_dens)
      s.SetRadius(start_rad)
      seeds.AddInputConnection(s.GetOutputPort())

    sl = get_input_type(self.gradient.GetMapper(), vtk.vtkStreamTracer)
    sl.SetSourceConnection(seeds.GetOutputPort())
    sl.SetInitialIntegrationStep(init_step)
    sl.SetMaximumNumberOfSteps(max_steps)
    sl.SetIntegrationDirection(dir_id)
    self._grad_built_sig = (grid_key, line_dens, start_rad, init_step, max_steps, dir_id)
    vis_g = bool(self.gradientBox.isChecked())
    self.gradient.SetVisibility(vis_g)
    self._rebuild_single_actor_clones(self.gradient, '_gradient_clones')
    if render:
      self.vtk_update()

  def _on_gradient_toggled(self, checked):
    if checked:
      if (self._density_img is None):
        self._ensure_needed_stages()
        return
      self._rebuild_or_update_gradient(render=True)
    else:
      set_actor_group_visibility(self.gradient, self._gradient_clones, False)
      self.vtk_update()

  def _on_grad_direction_changed(self, _btn=None):
    if (self.gradient is not None):
      dir_id = self.gradDirectionGroup.checkedId()
      if (dir_id >= 0):
        sl = get_input_type(self.gradient.GetMapper(), vtk.vtkStreamTracer)
        sl.SetIntegrationDirection(dir_id)
        if self.gradientBox.isChecked():
          self.vtk_update()

  # --- Camera, Projection, AA, Axis Widget & Scene Sync ---

  def _toggle_orthographic(self, checked):
    if (self.ren is None):
      return
    cam = self.ren.GetActiveCamera()
    if checked:
      cam.ParallelProjectionOn()
    else:
      cam.ParallelProjectionOff()
    self.vtk_update()

  def _on_reset_camera_action(self):
    self.reset_camera(restore=True, align=bool(self.autoAlignAction.isChecked()))

  def reset_camera(self, restore=False, align=False):
    if (self.ren is None):
      return
    if restore:
      cam = self.ren.GetActiveCamera()
      cam.SetFocalPoint(0.0, 0.0, 0.0)
      main = self.parent()
      if align and (main is not None) and (getattr(main, 'transform', None) is not None):
        vec = np.reshape(main.transform, (4, 4))[0:3, 0:3]
        nrm = np.linalg.norm(vec, axis=0)
        nrm = np.where(nrm > 1e-12, nrm, 1.0)
        vec = vec / nrm
        cam.SetPosition(*vec[:, 2])
        cam.SetViewUp(*vec[:, 1])
      else:
        cam.SetPosition(0.0, 0.0, 10.0)
        cam.SetViewUp(0.0, 1.0, 0.0)
    self.ren.ResetCamera()
    self.vtk_update()

  def _toggle_antialias(self, checked):
    if (self.ren is None):
      return
    self.ren.SetUseFXAA(bool(checked))
    self.vtk_update()

  def _toggle_axis_widget(self, checked):
    if (self.axisWidget is not None) and self._opengl_enabled and self._vtk_gl_ready:
      self.axisWidget.SetEnabled(bool(checked))
      if checked:
        try:
          self.axisWidget.InteractiveOff()
        except AttributeError:
          pass
    self.vtk_update()

  def sync_scene_from_main(self):
    main = self.parent()
    if (main is None) or (self.ren is None):
      return
    self.ren.SetBackground(*background_color['?'])
    if (getattr(main, 'ren', None) is not None):
      src_lights = main.ren.GetLights()
      dst_lights = self.ren.GetLights()
      if (src_lights.GetNumberOfItems() != dst_lights.GetNumberOfItems()):
        self.ren.RemoveAllLights()
        for _ in range(src_lights.GetNumberOfItems()):
          lt = vtk.vtkLight()
          lt.SetLightTypeToCameraLight()
          self.ren.AddLight(lt)
        dst_lights = self.ren.GetLights()
      for i in range(src_lights.GetNumberOfItems()):
        s_lt = src_lights.GetItemAsObject(i)
        d_lt = dst_lights.GetItemAsObject(i)
        d_lt.SetDiffuseColor(*s_lt.GetDiffuseColor())
        d_lt.SetAmbientColor(*s_lt.GetAmbientColor())
        d_lt.SetSpecularColor(*s_lt.GetSpecularColor())
        d_lt.SetIntensity(s_lt.GetIntensity())
        d_lt.SetPosition(*s_lt.GetPosition())
        d_lt.SetFocalPoint(*s_lt.GetFocalPoint())
        d_lt.SetLightTypeToCameraLight()
    self.sync_laplacian_texture_from_main(render=False)
    self.vtk_update()
    if self._opengl_enabled and (getattr(main, 'vtkWidget', None) is not None):
      try:
        main.vtkWidget.GetRenderWindow().MakeCurrent()
      except Exception:
        pass

  # --- Signatures, Grid Extraction & Lazy Computation ---

  def _effective_main_mask(self, mode, key):
    main = self.parent()
    if (main is None):
      return None
    if (mode == 'SCF') or ((mode == getattr(main, 'dens', '')) and (key == getattr(main, 'root', None))):
      notes = getattr(main, 'notes', None)
      if notes:
        m = tuple(bool(o.get('density', True)) for o in notes)
        if not all(m):
          return m
    return None

  def _compute_density_signature(self):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None):
      return None
    choice = self._current_density_choice()
    if (choice is None):
      return None
    orb = main.orbitals
    mode, key, _ = choice
    if (mode == 'Grid'):
      return ('grid', getattr(orb, 'file', ''), id(orb), int(key))
    return ('wf', getattr(orb, 'file', ''), id(orb), mode, int(key), self._effective_main_mask(mode, key))

  def _extract_main_box_and_grid(self):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None):
      return (None, None, None)

    choice = self._current_density_choice()
    if (choice is None):
      return (None, None, None)
    mode, key, _ = choice
    orb = main.orbitals

    if (mode == 'Grid'):
      sf_tmp = SplineGridDensityField.from_grid_object(orb, selected_idx=int(key))
      vol_disp = sf_tmp.closed_volume()
      nx, ny, nz = vol_disp.shape
      box_spec = {
        'r0': sf_tmp.r0,
        'A': sf_tmp.A,
        'J': sf_tmp.J,
        'ngrid': (nx, ny, nz),
        'unique_shape': sf_tmp.ngrid,
        'pbc': sf_tmp.pbc,
        'lattice': sf_tmp.lattice,
      }
      img = vtk.vtkImageData()
      img.SetDimensions(nx, ny, nz)
      img.SetOrigin(0.0, 0.0, 0.0)
      img.SetSpacing(1.0, 1.0, 1.0)
      vtk_arr = numpy_support.numpy_to_vtk(vol_disp.flatten('F'), deep=True, array_type=vtk.VTK_DOUBLE)
      vtk_arr.SetName('Values')
      img.GetPointData().SetScalars(vtk_arr)
      mat = vtk.vtkMatrix4x4()
      mat.Identity()
      for r in range(3):
        mat.SetElement(r, 3, float(sf_tmp.r0[r]))
        for c in range(3):
          mat.SetElement(r, c, float(sf_tmp.A[r, c]))
      tr = vtk.vtkTransform()
      tr.SetMatrix(mat)
      return (box_spec, (img, tr, vol_disp), None)

    if (getattr(main, 'xyz', None) is None):
      return (None, None, None)

    img_src = main.xyz.GetInput()
    ngrid = [0, 0, 0]
    img_src.GetDimensions(ngrid)
    ngrid = tuple(int(n) for n in ngrid)
    orig = np.array(img_src.GetOrigin(), dtype=np.float64)
    spacing = np.array(img_src.GetSpacing(), dtype=np.float64)
    mat_src = main.xyz.GetTransform().GetMatrix()
    T = np.array([[mat_src.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=np.float64)
    r0 = T[0:3, 3] + np.dot(T[0:3, 0:3], orig)
    A = T[0:3, 0:3] * spacing[None, :]
    J = np.linalg.inv(A)
    box_spec = {'r0': r0, 'A': A, 'J': J, 'ngrid': ngrid}

    # Reuse MainWindow's scalar volume directly when MainWindow is displaying this exact state's Density
    busy = (getattr(main, '_computeVolumeThread', None) is not None) and main._computeVolumeThread.isRunning()
    scalars = img_src.GetPointData().GetScalars()
    matches_main_state = (
      (mode == 'SCF')
      or ((mode == 'State') and (getattr(main, 'dens', '') == 'State') and (getattr(main, 'root', None) == key))
      or ((mode == 'WFA') and (getattr(main, 'dens', '') == 'WFA') and (getattr(main, 'root', None) == key))
    )
    can_reuse = (
      (not busy)
      and matches_main_state
      and (getattr(main, 'orbital', None) == 0)
      and (scalars is not None)
      and (scalars.GetNumberOfTuples() == int(np.prod(ngrid)))
    )
    if can_reuse:
      arr = numpy_support.vtk_to_numpy(scalars).astype(np.float64, copy=True)
      img = vtk.vtkImageData()
      img.SetDimensions(*ngrid)
      img.SetOrigin(*orig)
      img.SetSpacing(*spacing)
      vtk_arr = numpy_support.numpy_to_vtk(arr, deep=True, array_type=vtk.VTK_DOUBLE)
      vtk_arr.SetName('Values')
      img.GetPointData().SetScalars(vtk_arr)
      tr = vtk.vtkTransform()
      tr.DeepCopy(main.xyz.GetTransform())
      rho_3d = np.reshape(arr, ngrid, order='F')
      return (box_spec, (img, tr, rho_3d), None)

    pts_xyz = numpy_support.vtk_to_numpy(main.xyz.GetOutput().GetPoints().GetData()).astype(np.float64, copy=True)
    grid_template = (ngrid, orig, spacing, main.xyz.GetTransform())
    return (box_spec, None, (pts_xyz, grid_template))

  def _compute_box_only_signature(self, box_spec):
    if (box_spec is None):
      return None
    return (
      box_spec['ngrid'],
      tuple(np.round(box_spec['r0'], 8)),
      tuple(np.round(box_spec['A'].ravel(), 8)),
    )

  def _compute_grid_signature(self, dens_sig, box_spec):
    if (dens_sig is None) or (box_spec is None):
      return None
    return (dens_sig, *self._compute_box_only_signature(box_spec))

  def clear_state_cache(self):
    self._state_cache.clear()
    self._populated_orb_id = None
    self._density_signature = None
    self._grid_signature = None
    self._cell_counts = (1, 1, 1)
    self._built_clone_counts = (1, 1, 1)
    self._selected_cp_shift = np.zeros(3, dtype=np.float64)
    self._update_periodic_ui_state()

  def purge_disk_cache(self):
    self._state_cache.purge_disk()

  def enforce_disk_budget(self):
    self._state_cache.enforce_budgets()

  def get_cached_qtaim_state(self, dens_sig):
    if (dens_sig is None):
      return None
    if (dens_sig == self._density_signature) and (self.qtaim_state is not None):
      return self.qtaim_state
    hit = self._state_cache.find_any_topology(dens_sig, preferred_acc=self.current_accuracy())
    if (hit is not None):
      return hit.get('qtaim_state')
    return None

  def _save_current_volumes_to_cache(self):
    if (self._grid_signature is None) or (self._density_img is None) or (self._density_transform is None) or (self._density_rho_3d is None):
      return
    ng, orig, spac, mat4 = _extract_vtk_volume_geometry(self._density_img, self._density_transform)
    self._state_cache.put(('vol', self._grid_signature), {
      'ngrid': ng,
      'origin': orig,
      'spacing': spac,
      'matrix4x4': mat4,
      'rho_3d': self._density_rho_3d,
      'quad_data': self._quad_data,
      'lapl_ana_3d': self._lapl_ana_3d,
      'lapl_num_3d': self._lapl_num_3d,
      'elf_3d': self._elf_3d,
      'lol_3d': self._lol_3d,
    })

  def _save_current_topology_to_cache(self):
    if (self._density_signature is None) or (self.qtaim_state is None) or (self.qtaim_state.get('cps') is None):
      return
    self._state_cache.put(
      ('topo', self._density_signature, self.current_accuracy()),
      {
        'qtaim_state': _clone_qtaim_state_shallow(self.qtaim_state),
        'box_only_sig': self._compute_box_only_signature(self._box_spec),
      },
    )

  def _restore_volumes_from_cache(self, grid_sig):
    cached_vol = self._state_cache.get(('vol', grid_sig))
    if (cached_vol is None) or (cached_vol.get('rho_3d') is None):
      return False
    ng = cached_vol['ngrid']
    orig = cached_vol['origin']
    spac = cached_vol['spacing']
    mat4 = cached_vol['matrix4x4']
    d_img, d_tr = _make_vtk_volume_from_3d(ng, orig, spac, mat4, cached_vol['rho_3d'])
    self._install_density_volume(d_img, d_tr, cached_vol['rho_3d'], quad_data=cached_vol.get('quad_data'), save_cache=False)

    self._lapl_ana_3d = cached_vol.get('lapl_ana_3d')
    self._lapl_num_3d = cached_vol.get('lapl_num_3d')
    want_num = bool(self.num_laplacian)
    l3d = self._lapl_num_3d if want_num else self._lapl_ana_3d
    if (l3d is not None):
      l_img, l_tr = _make_vtk_volume_from_3d(ng, orig, spac, mat4, l3d)
      self._install_laplacian_volume(l_img, l_tr, l3d, is_numerical=want_num, save_cache=False)

    elf_3d = cached_vol.get('elf_3d')
    lol_3d = cached_vol.get('lol_3d')
    if (elf_3d is not None) and (lol_3d is not None):
      e_img, e_tr = _make_vtk_volume_from_3d(ng, orig, spac, mat4, elf_3d)
      o_img, o_tr = _make_vtk_volume_from_3d(ng, orig, spac, mat4, lol_3d)
      self._install_elf_lol_volumes(e_img, e_tr, elf_3d, o_img, o_tr, lol_3d, save_cache=False)
    return True

  def _restore_topology_from_cache(self, dens_sig, box_spec):
    if (dens_sig is None):
      return False
    cached_topo = self._state_cache.get(('topo', dens_sig, self.current_accuracy()))
    if (cached_topo is None) or (cached_topo.get('qtaim_state') is None):
      return False
    st = _clone_qtaim_state_shallow(cached_topo['qtaim_state'])
    box_only_sig = self._compute_box_only_signature(box_spec)
    if (cached_topo.get('box_only_sig') != box_only_sig):
      st['basin_surfaces'] = None
      st['basin_surfaces_raw'] = None
      st['basin_surfaces_merged'] = None
      st['grid_att'] = None
      st['basin_electrons'] = None
    self.qtaim_state = st
    return True

  def _build_field(self):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None):
      return None
    choice = self._current_density_choice()
    if (choice is None):
      return None
    mode, key, lbl = choice
    if (mode == 'Grid'):
      return SplineGridDensityField.from_grid_object(main.orbitals, selected_idx=int(key))

    eff_mask = self._effective_main_mask(mode, key)
    return AnalyticalDensityField.from_state_choice(
      main.orbitals, mode, key, label=lbl, mask=list(eff_mask) if (eff_mask is not None) else None
    )

  def _requested_stages(self):
    want_cps = (
      self.ncpBox.isChecked()
      or self.bcpBox.isChecked()
      or self.rcpBox.isChecked()
      or self.ccpBox.isChecked()
      or self.tableButton.isChecked()
      or self.tableDock.isVisible()
    )
    want_bp = self.bondPathsBox.isChecked()
    want_rp = self.ringPathsBox.isChecked()
    want_cp = self.cagePathsBox.isChecked()
    want_basins = self.basinsBox.isChecked()
    return (want_cps, want_bp, want_rp, want_cp, want_basins)

  def _ensure_basin_population_map(self, allow_compute=True):
    st = self.qtaim_state
    if (st is None) or (st.get('cps') is None):
      return None
    b_map = st.get('basin_electrons')
    if (b_map is not None):
      return b_map
    if (self._density_rho_3d is None) or (self._box_spec is None):
      return None
    field = self._build_field()
    if (field is None):
      return None
    if (self._quad_data is None):
      self._quad_data = build_electron_quadrature(field, self._density_rho_3d, self._box_spec)
    ga = st.get('grid_att')
    if (ga is None):
      if (not allow_compute):
        return None
      ga, b_map = partition_grid_basins(
        field, self._density_rho_3d, self._box_spec, st['cps'], quad_data=self._quad_data
      )
      st['grid_att'] = ga
      st['basin_electrons'] = b_map
    else:
      b_map = compute_basin_electrons_from_partition(self._quad_data, ga, st['cps'])
      st['basin_electrons'] = b_map
    self._save_current_topology_to_cache()
    return b_map

  def _update_summary_labels(self):
    if (not self._field_label):
      self.phLabel.setText('')
      self.phLabel.setToolTip('')
      if (self.panel is not None):
        self.panel.SetInput('')
      return

    tot_int_e = integrate_isosurface_electrons(self._quad_data, 0.0) if (self._quad_data is not None) else None
    iso_e = integrate_isosurface_electrons(self._quad_data, self._isovalue) if (self._quad_data is not None) else None
    if (iso_e is not None):
      iso_html = u'Isosurface: <b>{0:.2f}</b> e'.format(iso_e)
    else:
      iso_html = u'Isosurface: <b>—</b>'

    st = self.qtaim_state
    basin_html = u'Basin: <b>—</b>'
    if self._is_attractor_selected():
      cp = st['cps'][self.selected_cp_idx]
      b_map = self._ensure_basin_population_map(allow_compute=(not self.is_computing()))
      b_tot = b_map.get(int(self.selected_cp_idx)) if (b_map is not None) else None
      b_iso = integrate_basin_electrons(
        self._quad_data, st.get('grid_att'), st['cps'], self.selected_cp_idx, isovalue=self._isovalue
      )
      if (b_iso is not None) and (b_tot is not None):
        basin_html = u'Basin ({0}): <b>{1:.2f}</b> e &nbsp;(N(Ω) = <b>{2:.2f}</b> e)'.format(cp['label'], b_iso, b_tot)
      elif (b_tot is not None):
        basin_html = u'Basin ({0}): N(Ω) = <b>{1:.2f}</b> e'.format(cp['label'], b_tot)
      elif (b_iso is not None):
        basin_html = u'Basin ({0}): <b>{1:.2f}</b> e'.format(cp['label'], b_iso)

    tip_txt = u'{0} — Total electrons: {1:.4f} e'.format(self._field_label, self._total_electrons)
    if (st is not None) and st.get('basin_electrons'):
      tip_txt += u' (∑ N(Ω) = {0:.4f} e)'.format(sum(st['basin_electrons'].values()))
    self.phLabel.setToolTip(tip_txt)

    is_per = self._is_periodic_grid()
    if (st is not None) and (st.get('cps') is not None):
      c = st['counts']
      ph = st['poincare_hopf']
      nna_str = '+{0} NNA'.format(c['NNA']) if (c['NNA'] > 0) else ''
      if is_per:
        inv_html = u'(Morse = <b>{0}</b>{1})'.format(ph, u' \u2713' if (ph == 0) else '')
      else:
        inv_html = u'(PH = <b>{0}</b>{1})'.format(ph, u' \u2713' if (ph == 1) else '')
      cp_html = u'NCP: <b>{0}</b>{1} &nbsp; BCP: <b>{2}</b> &nbsp; RCP: <b>{3}</b> &nbsp; CCP: <b>{4}</b> &nbsp; {5}'.format(
        c['NCP'], nna_str, c['BCP'], c['RCP'], c['CCP'], inv_html
      )
      self.phLabel.setText(u'{0} &nbsp;&bull;&nbsp; {1} &nbsp;&bull;&nbsp; {2}'.format(cp_html, iso_html, basin_html))
    else:
      self.phLabel.setText(u'{0} &nbsp;&bull;&nbsp; {1}'.format(iso_html, basin_html))

    # Keep the 3D VTK text panel simple: state & energy, total electrons (from occupations), and integrated total electrons
    if (self.panel is not None):
      int_str = '{0:.4f}'.format(tot_int_e) if (tot_int_e is not None) else '--'
      if (self._total_electrons > 0.0):
        elec_line = 'Electrons: {0:.4f} (integrated: {1})'.format(self._total_electrons, int_str)
      else:
        elec_line = 'Electrons (integrated): {0}'.format(int_str)
      hdr_lbl = self._field_label
      if is_per and (self._cell_counts != (1, 1, 1)):
        hdr_lbl = u'{0} [{1}\u00d7{2}\u00d7{3} cells]'.format(
          hdr_lbl, self._cell_counts[0], self._cell_counts[1], self._cell_counts[2]
        )
      self.panel.SetInput(u'{0}\n{1}'.format(hdr_lbl, elec_line))

  def _cancel_active_worker(self):
    if (self._worker is not None):
      try:
        self._worker.progress.disconnect(self._on_worker_progress)
      except Exception:
        pass
      try:
        self._worker.partial_result.disconnect(self._on_worker_partial)
      except Exception:
        pass
      try:
        self._worker.finished_result.disconnect(self._on_worker_finished)
      except Exception:
        pass
      if self._worker.isRunning():
        self._worker.cancel()
        self._worker.quit()
        self._worker.wait(2000)
      self._worker = None

  def clear_results(self):
    self._cancel_active_worker()
    self._clear_qtaim_actors()
    self._clear_surface_split_actors(restore_full=False)
    self._clear_laplacian_data()
    self._clear_gradient_actor()
    self._remove_clone_list('_surface_clones')
    if (self.surface is not None):
      if (self.ren is not None):
        self.ren.RemoveActor(self.surface)
      self.surface = None
    self._cell_counts = (1, 1, 1)
    self._built_clone_counts = (1, 1, 1)
    self._selected_cp_shift = np.zeros(3, dtype=np.float64)
    self._update_periodic_ui_state()
    self._surf_normals_filter = None
    self._surf_vert_att_cache = None
    self._surf_split_pd_cache = {}
    self.qtaim_state = None
    self._state_cache.clear()
    self._populated_orb_id = None
    self._density_choices = []
    self.densityCombo.blockSignals(True)
    self.densityCombo.clear()
    self.densityCombo.setEnabled(False)
    self.densityCombo.blockSignals(False)
    self._density_signature = None
    self._grid_signature = None
    self._camera_file_key = None
    self._saved_camera = None
    self._density_img = None
    self._density_transform = None
    self._density_rho_3d = None
    self._quad_data = None
    self._box_spec = None
    self._field_label = ''
    self._total_electrons = 0.0
    self.selected_cp_idx = None
    self.cpTable.setRowCount(0)
    self.detailLabel.setText('Select a critical point to view coordinates, path length, and energy densities.')
    self._update_summary_labels()
    self._update_use_in_main_enabled()
    self.setStatus('Ready.', force=True)
    self.vtk_update()

  def sync(self, force_recompute=False):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None):
      self.clear_results()
      return

    self._populate_density_combo_for_file()
    if (not self._density_choices):
      self.clear_results()
      self.setStatus('No state-specific electron density available in this file.', force=True)
      return

    self.sync_scene_from_main()

    want_cells = tuple(getattr(main, 'cell_counts', (1, 1, 1))) if self._is_periodic_grid() else (1, 1, 1)
    cells_changed = (want_cells != self._cell_counts)
    self._cell_counts = want_cells
    self._update_periodic_ui_state()

    dens_sig = self._compute_density_signature()
    box_spec, ready_grid, pending_eval = self._extract_main_box_and_grid()
    if (box_spec is None):
      return
    grid_sig = self._compute_grid_signature(dens_sig, box_spec)

    dens_changed = force_recompute or (dens_sig != self._density_signature)
    grid_changed = dens_changed or (grid_sig != self._grid_signature)

    if dens_changed or grid_changed:
      self._cancel_active_worker()

    if dens_changed:
      self._clear_qtaim_actors()
      self._clear_surface_split_actors(restore_full=True)
      self._surf_vert_att_cache = None
      self._surf_split_pd_cache = {}
      self.qtaim_state = None
      self.selected_cp_idx = None
      self._populate_table()
    elif grid_changed and (self.qtaim_state is not None):
      self._remove_clone_list('_basin_actor_clones')
      if (self.ren is not None):
        for _, act, _, _, _ in self._basin_actors:
          self.ren.RemoveActor(act)
      self._basin_actors = []
      self._built_basins_id = None
      self._ias_obb_cache = None
      self._target_ias_obb_cache = {}
      self.qtaim_state['basin_surfaces'] = None
      self.qtaim_state['basin_surfaces_raw'] = None
      self.qtaim_state['basin_surfaces_merged'] = None
      self.qtaim_state['grid_att'] = None
      self.qtaim_state['basin_electrons'] = None
      self._clear_surface_split_actors(restore_full=True)
      self._surf_vert_att_cache = None
      self._surf_split_pd_cache = {}

    self._density_signature = dens_sig
    self._grid_signature = grid_sig
    self._box_spec = box_spec

    field = self._build_field()
    if (field is not None):
      self._field_label = field.label
      self._total_electrons = field.total_electrons
    self._update_secondary_field_availability((field is not None) and field.is_analytical)

    if grid_changed:
      self._clear_laplacian_data()
      self._clear_gradient_actor()
      self._density_img = None
      self._density_transform = None
      self._density_rho_3d = None
      self._quad_data = None
      restored_vol = False
      if (not force_recompute):
        restored_vol = self._restore_volumes_from_cache(grid_sig)
      if (not restored_vol) and (ready_grid is not None):
        img, tr, rho_3d = ready_grid
        self._install_density_volume(img, tr, rho_3d)

    if dens_changed and (not force_recompute):
      if self._restore_topology_from_cache(dens_sig, box_spec):
        self._populate_table()

    if cells_changed or (self._cell_counts != self._built_clone_counts):
      self._rebuild_periodic_clones()
      self._update_cp_visibility(render=False)

    self._update_summary_labels()
    self._ensure_needed_stages(pending_eval=pending_eval if (self._density_img is None) else None)

  def recompute_enabled(self):
    self._cancel_active_worker()
    if (self._grid_signature is not None):
      self._state_cache.remove(('vol', self._grid_signature))
    if (self._density_signature is not None):
      self._state_cache.remove(('topo', self._density_signature, self.current_accuracy()))
    self._clear_qtaim_actors()
    self._clear_surface_split_actors(restore_full=True)
    self._clear_laplacian_data()
    self._clear_gradient_actor()
    self._surf_vert_att_cache = None
    self._surf_split_pd_cache = {}
    self.qtaim_state = None
    self.selected_cp_idx = None
    self._populate_table()
    self._update_summary_labels()
    _, ready_grid, pending_eval = self._extract_main_box_and_grid()
    if (ready_grid is not None):
      img, tr, rho_3d = ready_grid
      self._install_density_volume(img, tr, rho_3d)
      pending_eval = None
    else:
      self._density_img = None
      self._quad_data = None
    self._ensure_needed_stages(pending_eval=pending_eval)

  def _install_density_volume(self, img, tr, rho_3d, quad_data=None, save_cache=True):
    self._density_img = img
    self._density_transform = tr
    self._density_rho_3d = rho_3d
    self._surf_vert_att_cache = None
    self._surf_split_pd_cache = {}

    if (quad_data is not None):
      self._quad_data = quad_data
    else:
      field = self._build_field()
      if (field is not None) and (self._box_spec is not None):
        self._quad_data = build_electron_quadrature(field, rho_3d, self._box_spec)
      else:
        self._quad_data = None

    if save_cache:
      self._save_current_volumes_to_cache()

    arr = np.asarray(rho_3d, dtype=np.float64)
    pos_vals = arr[arr > 0.0]
    maxval = float(np.nanmax(pos_vals)) if (pos_vals.size > 0) else 1.0
    if (maxval <= 0.0) or (not np.isfinite(maxval)):
      maxval = 1.0
    maxval = min(maxval, 100.0)
    minval = float(np.nanmin(pos_vals)) if (pos_vals.size > 0) else 1e-6 * maxval
    minval = max(minval, 1e-6 * maxval)
    if (maxval <= minval):
      maxval = minval * 10.0
    self._minval = minval
    self._maxval = maxval
    self._isovalue = float(np.clip(self._isovalue, self._minval, self._maxval))
    self._sync_isovalue_widgets()

    self._build_density_surface_actor()
    if self.gradientBox.isChecked():
      self._rebuild_or_update_gradient(render=False)
    self._update_summary_labels()

    main = self.parent()
    file_key = id(getattr(main, 'orbitals', None)) if (main is not None) else None
    if (file_key is not None) and (file_key != self._camera_file_key):
      self._camera_file_key = file_key
      self.reset_camera(restore=True, align=bool(self.autoAlignAction.isChecked()))
    else:
      self.vtk_update()

  def _build_density_surface_actor(self):
    if (self.ren is None) or (self._density_img is None) or (self._density_transform is None):
      return
    self._clear_surface_split_actors(restore_full=False)
    self._remove_clone_list('_surface_clones')
    if (self.surface is not None):
      self.ren.RemoveActor(self.surface)
      self.surface = None

    c = make_image_contour_filter()
    _set_vtk_input(c, self._density_img)
    c.SetNumberOfContours(1)
    c.SetValue(0, self._isovalue)

    is_per = self._is_periodic_grid()
    if is_per:
      orb = self.parent().orbitals
      pnf = vtkPeriodicGradientNormalsFilter()
      pnf.SetInputConnection(c.GetOutputPort())
      pnf.configure(self._density_img, orb.pbc, orb.unique_shape)
      geom_port = pnf.GetOutputPort()
    else:
      geom_port = c.GetOutputPort()

    t = vtk.vtkTransformPolyDataFilter()
    t.SetTransform(self._density_transform)
    t.SetInputConnection(geom_port)

    rv = vtk.vtkReverseSense()
    rv.SetInputConnection(t.GetOutputPort())
    rv.SetReverseCells(self._density_transform.GetMatrix().Determinant() < 0)

    if is_per:
      self._surf_normals_filter = rv
      out_port = rv.GetOutputPort()
    else:
      nf = vtk.vtkPolyDataNormals()
      nf.SetInputConnection(rv.GetOutputPort())
      nf.SplittingOff()
      nf.ComputePointNormalsOn()
      self._surf_normals_filter = nf
      out_port = nf.GetOutputPort()

    m = vtk.vtkPolyDataMapper()
    m.SetInputConnection(out_port)
    m.ScalarVisibilityOff()

    self.surface = vtk.vtkActor()
    self.surface.SetMapper(m)
    _apply_sheet_material(self.surface, _DENSITY_SURF_COLOR, self._opacity)
    self.surface.SetVisibility(bool(self.surfaceBox.isChecked()))
    self.ren.AddActor(self.surface)
    self._rebuild_single_actor_clones(self.surface, '_surface_clones')

  def _ensure_needed_stages(self, pending_eval=None):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None):
      return
    choice = self._current_density_choice()
    if (choice is None):
      return

    need_grid = (self._density_img is None)
    if need_grid and (pending_eval is None):
      _, ready_grid, pending_eval = self._extract_main_box_and_grid()
      if (ready_grid is not None):
        img, tr, rho_3d = ready_grid
        self._install_density_volume(img, tr, rho_3d)
        need_grid = False

    want_cps, want_bp, want_rp, want_cp, want_basins = self._requested_stages()
    want_merge = self._want_merge_ias()
    st = self.qtaim_state or {}
    if self.qtaim_state is not None:
      if want_merge:
        if (st.get('basin_surfaces_merged') is not None):
          self.qtaim_state['basin_surfaces'] = st['basin_surfaces_merged']
        elif (st.get('basin_surfaces_raw') is not None):
          self.qtaim_state['basin_surfaces'] = None
      elif (st.get('basin_surfaces_raw') is not None):
        self.qtaim_state['basin_surfaces'] = st['basin_surfaces_raw']

    sec_field = self._current_secondary_field()
    need_lapl = self.laplacianBox.isChecked() and (sec_field == 'lapl') and (
      (self._laplacian_img is None) or (self._laplacian_computed_num != bool(self.num_laplacian))
    )
    need_elf_lol = self.laplacianBox.isChecked() and (sec_field in ('elf', 'lol')) and (
      (self._elf_img is None) or (self._lol_img is None)
    )
    any_elem = (want_cps or want_bp or want_rp or want_cp or want_basins)
    miss_cps = any_elem and (st.get('cps') is None)
    miss_partition = any_elem and (not miss_cps) and (st.get('grid_att') is None) and (self._density_rho_3d is not None)
    miss_bp = (want_bp or want_basins) and (st.get('bond_paths') is None)
    miss_rp = want_rp and (st.get('ring_paths') is None)
    miss_cp = want_cp and (st.get('cage_paths') is None)
    miss_basins = want_basins and (
      (st.get('basin_surfaces') is None)
      or (want_merge and (st.get('basin_surfaces_merged') is None))
      or ((not want_merge) and (st.get('basin_surfaces_raw') is None))
    )

    if (not need_grid) and (not need_lapl) and (not need_elf_lol) and (not (miss_cps or miss_partition or miss_bp or miss_rp or miss_cp or miss_basins)):
      self._sync_qtaim_actors_and_visibility()
      self._update_use_in_main_enabled()
      return

    req_cps = (miss_cps or miss_partition)
    if self.is_computing():
      w = self._worker
      if (w.accuracy == self.current_accuracy()) and ((not (w.need_basins or miss_basins)) or (w.merge_ias == want_merge)):
        if need_lapl:
          w.need_laplacian_grid = True
          w.num_laplacian = self.num_laplacian
        if need_elf_lol:
          w.need_elf_lol_grid = True
        if req_cps:
          w.need_cps = True
        if miss_bp:
          w.need_bond_paths = True
        if miss_rp:
          w.need_ring_paths = True
        if miss_cp:
          w.need_cage_paths = True
        if miss_basins:
          w.need_basins = True
          w.merge_ias = want_merge
        return
      self._cancel_active_worker()

    field = self._build_field()
    if (field is None):
      return
    if field.is_analytical and (field.occups.size == 0):
      self.setStatus('No occupied orbitals in selected state.', force=True)
      return

    pts_xyz = None
    grid_dims = None
    main_busy = (getattr(main, '_computeVolumeThread', None) is not None) and main._computeVolumeThread.isRunning()
    ao_cache = None if main_busy else getattr(main, '_cache_file', None)
    if need_grid and (pending_eval is not None):
      pts_xyz, grid_template = pending_eval
      self._pending_grid_template = grid_template
      grid_dims = grid_template[0]

    grid_info = None
    if (self._density_rho_3d is not None) and (self._box_spec is not None):
      grid_info = {
        'rho_3d': self._density_rho_3d,
        'r0': self._box_spec['r0'],
        'step_matrix': self._box_spec['A'],
      }

    self.recomputeButton.setEnabled(False)
    self._update_use_in_main_enabled(force_disable=True)
    self.cancelButton.setEnabled(True)
    self.cancelButton.show()
    self.setStatus('Computing...', force=True)

    self._worker = QTAIMWorker(
      field,
      state=_clone_qtaim_state_shallow(self.qtaim_state),
      accuracy=self.current_accuracy(),
      need_density_grid=need_grid,
      grid_points_xyz=pts_xyz,
      grid_dims=grid_dims,
      ao_cache=ao_cache,
      quad_data=self._quad_data,
      need_laplacian_grid=need_lapl,
      num_laplacian=self.num_laplacian,
      need_elf_lol_grid=need_elf_lol,
      need_cps=(miss_cps or miss_partition),
      need_bond_paths=miss_bp,
      need_ring_paths=miss_rp,
      need_cage_paths=miss_cp,
      need_basins=miss_basins,
      merge_ias=want_merge,
      grid_info=grid_info,
      box_spec=self._box_spec,
      parent=self,
    )
    self._worker.progress.connect(self._on_worker_progress)
    self._worker.partial_result.connect(self._on_worker_partial)
    self._worker.finished_result.connect(self._on_worker_finished)
    self._worker.start()

  def _on_worker_progress(self, msg):
    self.setStatus(msg)

  def _on_worker_partial(self, payload):
    sender = self.sender()
    if (payload is None) or ((sender is not None) and (sender is not self._worker)):
      return
    q_data = payload.get('quad_data')
    if (q_data is not None):
      self._quad_data = q_data
    rho_flat = payload.get('rho_flat')
    if (rho_flat is not None) and hasattr(self, '_pending_grid_template') and (self._pending_grid_template is not None):
      ngrid, orig, spacing, src_tr = self._pending_grid_template
      self._pending_grid_template = None
      img = vtk.vtkImageData()
      img.SetDimensions(*ngrid)
      img.SetOrigin(*orig)
      img.SetSpacing(*spacing)
      vtk_arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(rho_flat, dtype=np.float64), deep=True, array_type=vtk.VTK_DOUBLE)
      vtk_arr.SetName('Values')
      img.GetPointData().SetScalars(vtk_arr)
      tr = vtk.vtkTransform()
      tr.DeepCopy(src_tr)
      rho_3d = np.reshape(rho_flat, ngrid, order='F')
      self._install_density_volume(img, tr, rho_3d, quad_data=self._quad_data)
    snap_state = payload.get('state')
    if (snap_state is not None):
      self.qtaim_state = snap_state
      self._save_current_topology_to_cache()
      if (self.selected_cp_idx is None) and self.detailLabel.text().startswith('Computing'):
        self.detailLabel.setText('Select a critical point to view coordinates, path length, and energy densities.')
      self._update_summary_labels()
      self._populate_table()
      self._sync_qtaim_actors_and_visibility()

  def _on_worker_finished(self, payload, err_msg):
    sender = self.sender()
    if (sender is not None) and (sender is not self._worker):
      return
    self.cancelButton.setEnabled(False)
    self.cancelButton.hide()
    self.recomputeButton.setEnabled(True)
    if (self._worker is not None):
      self._worker.quit()
      self._worker.wait()
      self._worker = None

    if (payload is None):
      self._update_use_in_main_enabled()
      if (err_msg == 'Interrupted.'):
        self.setStatus('Interrupted.', force=True)
      elif err_msg:
        self.setStatus('Error.', force=True)
        self.show_error(err_msg)
      return

    q_data = payload.get('quad_data')
    if (q_data is not None):
      self._quad_data = q_data

    rho_flat = payload.get('rho_flat')
    if (rho_flat is not None) and hasattr(self, '_pending_grid_template') and (self._pending_grid_template is not None):
      ngrid, orig, spacing, src_tr = self._pending_grid_template
      self._pending_grid_template = None
      img = vtk.vtkImageData()
      img.SetDimensions(*ngrid)
      img.SetOrigin(*orig)
      img.SetSpacing(*spacing)
      vtk_arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(rho_flat, dtype=np.float64), deep=True, array_type=vtk.VTK_DOUBLE)
      vtk_arr.SetName('Values')
      img.GetPointData().SetScalars(vtk_arr)
      tr = vtk.vtkTransform()
      tr.DeepCopy(src_tr)
      rho_3d = np.reshape(rho_flat, ngrid, order='F')
      self._install_density_volume(img, tr, rho_3d, quad_data=self._quad_data)

    lapl_flat = payload.get('lapl_flat')
    if (lapl_flat is not None) and (self._density_img is not None) and (self._density_transform is not None):
      ng_l = [0, 0, 0]
      self._density_img.GetDimensions(ng_l)
      ng_l = tuple(int(n) for n in ng_l)
      l_img = vtk.vtkImageData()
      l_img.SetDimensions(*ng_l)
      l_img.SetOrigin(*self._density_img.GetOrigin())
      l_img.SetSpacing(*self._density_img.GetSpacing())
      vtk_l = numpy_support.numpy_to_vtk(np.ascontiguousarray(lapl_flat, dtype=np.float64), deep=True, array_type=vtk.VTK_DOUBLE)
      vtk_l.SetName('Values')
      l_img.GetPointData().SetScalars(vtk_l)
      l_tr = vtk.vtkTransform()
      l_tr.DeepCopy(self._density_transform)
      lapl_3d = np.reshape(lapl_flat, ng_l, order='F')
      self._install_laplacian_volume(l_img, l_tr, lapl_3d, is_numerical=bool(payload.get('lapl_is_num', False)))

    elf_flat = payload.get('elf_flat')
    lol_flat = payload.get('lol_flat')
    if (elf_flat is not None) and (lol_flat is not None) and (self._density_img is not None) and (self._density_transform is not None):
      ng_e = [0, 0, 0]
      self._density_img.GetDimensions(ng_e)
      ng_e = tuple(int(n) for n in ng_e)
      e_img = vtk.vtkImageData()
      e_img.SetDimensions(*ng_e)
      e_img.SetOrigin(*self._density_img.GetOrigin())
      e_img.SetSpacing(*self._density_img.GetSpacing())
      vtk_e = numpy_support.numpy_to_vtk(np.ascontiguousarray(elf_flat, dtype=np.float64), deep=True, array_type=vtk.VTK_DOUBLE)
      vtk_e.SetName('Values')
      e_img.GetPointData().SetScalars(vtk_e)
      e_tr = vtk.vtkTransform()
      e_tr.DeepCopy(self._density_transform)

      o_img = vtk.vtkImageData()
      o_img.SetDimensions(*ng_e)
      o_img.SetOrigin(*self._density_img.GetOrigin())
      o_img.SetSpacing(*self._density_img.GetSpacing())
      vtk_o = numpy_support.numpy_to_vtk(np.ascontiguousarray(lol_flat, dtype=np.float64), deep=True, array_type=vtk.VTK_DOUBLE)
      vtk_o.SetName('Values')
      o_img.GetPointData().SetScalars(vtk_o)
      o_tr = vtk.vtkTransform()
      o_tr.DeepCopy(self._density_transform)

      elf_3d = np.reshape(elf_flat, ng_e, order='F')
      lol_3d = np.reshape(lol_flat, ng_e, order='F')
      self._install_elf_lol_volumes(e_img, e_tr, elf_3d, o_img, o_tr, lol_3d)

    new_state = payload.get('state')
    if (new_state is not None):
      self.qtaim_state = new_state
      self._save_current_topology_to_cache()
      if (self.selected_cp_idx is None) and self.detailLabel.text().startswith('Computing'):
        self.detailLabel.setText('Select a critical point to view coordinates, path length, and energy densities.')

    self._update_summary_labels()
    self._populate_table()
    self._sync_qtaim_actors_and_visibility()
    self._update_use_in_main_enabled()
    self.setStatus('Ready.', force=True)

    want_cps, want_bp, want_rp, want_cp, want_basins = self._requested_stages()
    want_merge = self._want_merge_ias()
    st = self.qtaim_state or {}
    any_elem = (want_cps or want_bp or want_rp or want_cp or want_basins)
    sec_now = self._current_secondary_field()
    still_missing_lapl = self.laplacianBox.isChecked() and (sec_now == 'lapl') and (
      (self._laplacian_img is None) or (self._laplacian_computed_num != bool(self.num_laplacian))
    )
    still_missing_elf_lol = self.laplacianBox.isChecked() and (sec_now in ('elf', 'lol')) and (
      (self._elf_img is None) or (self._lol_img is None)
    )
    still_missing = (
      still_missing_lapl
      or still_missing_elf_lol
      or (any_elem and (st.get('cps') is None))
      or (any_elem and (st.get('grid_att') is None) and (self._density_rho_3d is not None))
      or ((want_bp or want_basins) and (st.get('bond_paths') is None))
      or (want_rp and (st.get('ring_paths') is None))
      or (want_cp and (st.get('cage_paths') is None))
      or (want_basins and (
        (st.get('basin_surfaces') is None)
        or (want_merge and (st.get('basin_surfaces_merged') is None))
        or ((not want_merge) and (st.get('basin_surfaces_raw') is None))
      ))
    )
    if still_missing:
      self._ensure_needed_stages()

  # --- Incremental VTK Actor Construction & Visibility ---

  def _clear_surface_split_actors(self, restore_full=True, stop_timer=True):
    if stop_timer:
      self._iso_drag_timer.stop()
      self._surf_split_timer.stop()
      self._surf_split_needs_refine = False
    self._surf_split_built_key = None
    self._remove_clone_list('_surf_highlight_clones')
    self._remove_clone_list('_surf_rest_clones')
    if (self._surf_highlight_actor is not None):
      if (self.ren is not None):
        self.ren.RemoveActor(self._surf_highlight_actor)
      self._surf_highlight_actor = None
    if (self._surf_rest_actor is not None):
      if (self.ren is not None):
        self.ren.RemoveActor(self._surf_rest_actor)
      self._surf_rest_actor = None
    if restore_full and (self.surface is not None):
      set_actor_group_visibility(self.surface, self._surface_clones, bool(self.surfaceBox.isChecked()))

  def _is_attractor_selected(self):
    st = self.qtaim_state
    if (st is None) or (st.get('cps') is None) or (self.selected_cp_idx is None):
      return False
    cps = st['cps']
    if not (0 <= self.selected_cp_idx < len(cps)):
      return False
    return cps[self.selected_cp_idx]['type'] in ('NCP', 'NNA')

  def _refresh_surface_attractor_patch(self, render=True, rough=False, stop_timer=True):
    if (self.ren is None) or (not self._is_attractor_selected()) or (not self.surfaceBox.isChecked()) or (self._surf_normals_filter is None):
      self._clear_surface_split_actors(restore_full=False, stop_timer=stop_timer)
      self._update_surface_visibility_state(render=render)
      return

    cps = self.qtaim_state['cps']
    if self._want_merge_ias():
      basins = self.qtaim_state.get('basin_surfaces_merged') or self.qtaim_state.get('basin_surfaces')
    else:
      basins = self.qtaim_state.get('basin_surfaces_raw') or self.qtaim_state.get('basin_surfaces')
    acc_name = self.current_accuracy()
    want_split_key = (
      self._grid_signature,
      round(float(self._isovalue), 9),
      id(cps),
      id(basins) if (basins and (not rough)) else None,
      acc_name if (not rough) else None,
      int(self.selected_cp_idx),
      bool(rough),
    )
    if (self._surf_split_built_key == want_split_key) and ((self._surf_highlight_actor is not None) or (self._surf_rest_actor is not None)):
      if stop_timer:
        self._iso_drag_timer.stop()
        self._surf_split_timer.stop()
        self._surf_split_needs_refine = False
      if (self._surf_highlight_actor is not None):
        _apply_sheet_material(self._surf_highlight_actor, _BASIN_HIGHLIGHT_COLOR, min(0.95, self._opacity + 0.30))
      if (self._surf_rest_actor is not None):
        _apply_sheet_material(self._surf_rest_actor, _DENSITY_SURF_COLOR, max(0.08, 0.45 * self._opacity))
      self._update_surface_visibility_state(render=render)
      return

    self._clear_surface_split_actors(restore_full=False, stop_timer=stop_timer)
    cached_pds = self._surf_split_pd_cache.get(want_split_key) if (not rough) else None
    if (cached_pds is not None):
      pd_in, pd_out = cached_pds
      if (pd_in is not None) and (pd_in.GetNumberOfPolys() > 0):
        m_in = vtk.vtkPolyDataMapper()
        _set_vtk_input(m_in, pd_in)
        m_in.ScalarVisibilityOff()
        act_in = vtk.vtkActor()
        act_in.SetMapper(m_in)
        _apply_sheet_material(act_in, _BASIN_HIGHLIGHT_COLOR, min(0.95, self._opacity + 0.30))
        self.ren.AddActor(act_in)
        self._surf_highlight_actor = act_in
      if (pd_out is not None) and (pd_out.GetNumberOfPolys() > 0):
        m_out = vtk.vtkPolyDataMapper()
        _set_vtk_input(m_out, pd_out)
        m_out.ScalarVisibilityOff()
        act_out = vtk.vtkActor()
        act_out.SetMapper(m_out)
        _apply_sheet_material(act_out, _DENSITY_SURF_COLOR, max(0.08, 0.45 * self._opacity))
        self.ren.AddActor(act_out)
        self._surf_rest_actor = act_out
      self._rebuild_single_actor_clones(self._surf_highlight_actor, '_surf_highlight_clones')
      self._rebuild_single_actor_clones(self._surf_rest_actor, '_surf_rest_clones')
      self._surf_split_built_key = want_split_key
      self._update_surface_visibility_state(render=render)
      return

    field = self._build_field()
    if (field is None) or (not cps):
      self._update_surface_visibility_state(render=render)
      return

    if (not rough):
      QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
      self._surf_normals_filter.Update()
      surf_pd = self._surf_normals_filter.GetOutput()
      if (surf_pd is None) or (surf_pd.GetNumberOfPoints() == 0):
        self._update_surface_visibility_state(render=render)
        return

      cache_key = (self._grid_signature, round(float(self._isovalue), 9), id(cps))
      cached_att = None
      if (self._surf_vert_att_cache is not None) and (self._surf_vert_att_cache[0] == cache_key):
        cached_att = self._surf_vert_att_cache[1]

      grid_att = self.qtaim_state.get('grid_att')
      if (grid_att is None) and (self._density_rho_3d is not None) and (self._box_spec is not None):
        self._ensure_basin_population_map()
        grid_att = self.qtaim_state.get('grid_att')

      ias_obb = None
      target_ias_obb = None
      if basins and (not rough):
        t_key = (id(basins), int(self.selected_cp_idx))
        if (t_key in self._target_ias_obb_cache):
          target_ias_obb = self._target_ias_obb_cache[t_key]
        else:
          t_id = int(self.selected_cp_idx)
          if any(('att_indices' in s) for s in basins):
            t_sheets = [s for s in basins if (t_id in s.get('att_indices', ()))]
            target_ias_obb = _build_ias_obb_locator(t_sheets) if t_sheets else None
          else:
            if (self._ias_obb_cache is not None) and (self._ias_obb_cache[0] == id(basins)):
              ias_obb = self._ias_obb_cache[1]
            else:
              ias_obb = _build_ias_obb_locator(basins)
              self._ias_obb_cache = (id(basins), ias_obb)
            target_ias_obb = ias_obb
          self._target_ias_obb_cache[t_key] = target_ias_obb

      pd_in, pd_out, vert_att = _split_isosurface_for_attractor(
        surf_pd, field, cps, self.selected_cp_idx,
        grid_att=grid_att, box_spec=self._box_spec, cached_vert_att=cached_att,
        basin_surfaces=basins, ias_obb=ias_obb, target_ias_obb=target_ias_obb,
        rho_3d=self._density_rho_3d, accuracy=acc_name, rough=rough
      )
      if (vert_att is not None):
        self._surf_vert_att_cache = (cache_key, vert_att)
      if (not rough):
        if (len(self._surf_split_pd_cache) >= 24):
          self._surf_split_pd_cache.pop(next(iter(self._surf_split_pd_cache)))
        self._surf_split_pd_cache[want_split_key] = (pd_in, pd_out)

      if (pd_in is not None) and (pd_in.GetNumberOfPolys() > 0):
        m_in = vtk.vtkPolyDataMapper()
        _set_vtk_input(m_in, pd_in)
        m_in.ScalarVisibilityOff()
        act_in = vtk.vtkActor()
        act_in.SetMapper(m_in)
        _apply_sheet_material(act_in, _BASIN_HIGHLIGHT_COLOR, min(0.95, self._opacity + 0.30))
        self.ren.AddActor(act_in)
        self._surf_highlight_actor = act_in

      if (pd_out is not None) and (pd_out.GetNumberOfPolys() > 0):
        m_out = vtk.vtkPolyDataMapper()
        _set_vtk_input(m_out, pd_out)
        m_out.ScalarVisibilityOff()
        act_out = vtk.vtkActor()
        act_out.SetMapper(m_out)
        _apply_sheet_material(act_out, _DENSITY_SURF_COLOR, max(0.08, 0.45 * self._opacity))
        self.ren.AddActor(act_out)
        self._surf_rest_actor = act_out

      self._rebuild_single_actor_clones(self._surf_highlight_actor, '_surf_highlight_clones')
      self._rebuild_single_actor_clones(self._surf_rest_actor, '_surf_rest_clones')
      self._surf_split_built_key = want_split_key
      self._update_surface_visibility_state(render=render)
    finally:
      if (not rough):
        QApplication.restoreOverrideCursor()

  def _clear_qtaim_actors(self):
    self._remove_clone_list('_cp_actor_clones')
    self._remove_clone_list('_bond_path_clones')
    self._remove_clone_list('_ring_path_clones')
    self._remove_clone_list('_cage_path_clones')
    self._remove_clone_list('_basin_actor_clones')
    if (self.ren is not None):
      for _, act, _, _ in self._cp_actors:
        self.ren.RemoveActor(act)
      if (self._cp_label_actor is not None):
        self.ren.RemoveActor(self._cp_label_actor)
      if (self._highlight_actor is not None):
        self.ren.RemoveActor(self._highlight_actor)
      for _, act, _ in self._bond_path_actors:
        self.ren.RemoveActor(act)
      for _, _, act, _ in self._ring_path_actors:
        self.ren.RemoveActor(act)
      for _, _, act, _ in self._cage_path_actors:
        self.ren.RemoveActor(act)
      for _, act, _, _, _ in self._basin_actors:
        self.ren.RemoveActor(act)
    self._cp_actors = []
    self._cp_label_actor = None
    self._highlight_actor = None
    self._highlight_transform = None
    self._bond_path_actors = []
    self._ring_path_actors = []
    self._cage_path_actors = []
    self._basin_actors = []
    self._built_cps_id = None
    self._built_bp_id = None
    self._built_rp_id = None
    self._built_cp_id = None
    self._built_basins_id = None
    self._ias_obb_cache = None
    self._target_ias_obb_cache = {}

  def _glyph_scale(self):
    return float(self.glyphScaleSlider.value()) / 100.0

  def _basin_opacity(self):
    return float(self.basinOpacitySlider.value()) / 100.0

  def _sync_qtaim_actors_and_visibility(self):
    if (self.ren is None):
      return
    st = self.qtaim_state
    if (st is None):
      self.vtk_update()
      return

    scale = self._glyph_scale()
    cps = st.get('cps')
    topo_rebuilt = False

    # 1. Critical point ellipsoids (shaped by |lambda_k|^1/2 along Hessian eigenvectors)
    if (cps is not None) and (id(cps) != self._built_cps_id):
      topo_rebuilt = True
      for _, act, _, _ in self._cp_actors:
        self.ren.RemoveActor(act)
      self._cp_actors = []
      if (self._cp_label_actor is not None):
        self.ren.RemoveActor(self._cp_label_actor)
      if (self._highlight_actor is not None):
        self.ren.RemoveActor(self._highlight_actor)

      for i, cp in enumerate(cps):
        tp = cp['type']
        rel_s = _cp_ellipsoid_scales(cp['evals'])
        semi = (_CP_BASE_RADII[tp] * scale) * rel_s
        tr_obj = vtk.vtkTransform()
        tr_obj.SetMatrix(_make_ellipsoid_vtk_matrix(cp['xyz'], cp['evecs'], semi))
        tf = vtk.vtkTransformPolyDataFilter()
        tf.SetTransform(tr_obj)
        tf.SetInputConnection(self._unit_sphere.GetOutputPort())
        nf = vtk.vtkPolyDataNormals()
        nf.SetInputConnection(tf.GetOutputPort())
        nf.SplittingOff()
        nf.ComputePointNormalsOn()
        m = vtk.vtkPolyDataMapper()
        m.SetInputConnection(nf.GetOutputPort())
        act = vtk.vtkActor()
        act.SetMapper(m)
        act.GetProperty().SetColor(*_CP_COLORS[tp])
        act.GetProperty().SetAmbient(0.2)
        act.GetProperty().SetDiffuse(0.75)
        act.GetProperty().SetSpecular(0.45)
        act.GetProperty().SetSpecularPower(25.0)
        self.ren.AddActor(act)
        self._cp_actors.append((i, act, tr_obj, rel_s))

      # Matching ellipsoid selection halo
      self._highlight_transform = vtk.vtkTransform()
      htf = vtk.vtkTransformPolyDataFilter()
      htf.SetTransform(self._highlight_transform)
      htf.SetInputConnection(self._unit_sphere.GetOutputPort())
      hnf = vtk.vtkPolyDataNormals()
      hnf.SetInputConnection(htf.GetOutputPort())
      hnf.SplittingOff()
      hm = vtk.vtkPolyDataMapper()
      hm.SetInputConnection(hnf.GetOutputPort())
      self._highlight_actor = vtk.vtkActor()
      self._highlight_actor.SetMapper(hm)
      self._highlight_actor.GetProperty().SetColor(0.10, 0.95, 0.98)
      self._highlight_actor.GetProperty().SetAmbient(0.6)
      set_opacity_wrapper(self._highlight_actor, 0.48)
      self._highlight_actor.VisibilityOff()
      self.ren.AddActor(self._highlight_actor)

      # CP 2D labels actor
      lm = vtk.vtkLabeledDataMapper()
      lm.SetLabelModeToLabelFieldData()
      lm.SetFieldDataName('cp_labels')
      lm.GetLabelTextProperty().SetColor(0.05, 0.05, 0.15)
      main = self.parent()
      if (main is not None) and (getattr(main, 'sansBoldFont', None) is not None):
        lm.GetLabelTextProperty().SetFontFamily(vtk.VTK_FONT_FILE)
        lm.GetLabelTextProperty().SetFontFile(main.sansBoldFont)
      else:
        lm.GetLabelTextProperty().BoldOn()
        lm.GetLabelTextProperty().ItalicOff()
      lm.GetLabelTextProperty().SetFontSize(11)
      lm.GetLabelTextProperty().ShadowOff()
      lm.GetLabelTextProperty().SetJustificationToCentered()
      lm.GetLabelTextProperty().SetVerticalJustificationToBottom()
      self._cp_label_actor = vtk.vtkActor2D()
      self._cp_label_actor.SetMapper(lm)
      self.ren.AddActor(self._cp_label_actor)
      self._built_cps_id = id(cps)

    # 2. Bond paths
    bps = st.get('bond_paths')
    if (bps is not None) and (id(bps) != self._built_bp_id):
      topo_rebuilt = True
      for _, act, _ in self._bond_path_actors:
        self.ren.RemoveActor(act)
      self._bond_path_actors = []
      for bp in bps:
        pd = _polyline_list_to_polydata(bp.get('segments') or [bp['points']])
        tf = vtk.vtkTubeFilter()
        _set_vtk_input(tf, pd)
        tf.SetRadius(0.030 * scale)
        tf.SetNumberOfSides(14)
        tf.CappingOn()
        m = vtk.vtkPolyDataMapper()
        m.SetInputConnection(tf.GetOutputPort())
        act = vtk.vtkActor()
        act.SetMapper(m)
        act.GetProperty().SetColor(0.86, 0.80, 0.62)
        act.GetProperty().SetSpecular(0.35)
        act.GetProperty().SetSpecularPower(20.0)
        self.ren.AddActor(act)
        self._bond_path_actors.append((bp['bcp_idx'], act, tf))
      self._built_bp_id = id(bps)

    # 3. Ring paths
    rps = st.get('ring_paths')
    if (rps is not None) and (id(rps) != self._built_rp_id):
      topo_rebuilt = True
      for _, _, act, _ in self._ring_path_actors:
        self.ren.RemoveActor(act)
      self._ring_path_actors = []
      for rp in rps:
        pd = _polyline_list_to_polydata(rp.get('segments') or [rp['points']])
        tf = vtk.vtkTubeFilter()
        _set_vtk_input(tf, pd)
        tf.SetRadius(0.018 * scale)
        tf.SetNumberOfSides(10)
        tf.CappingOn()
        m = vtk.vtkPolyDataMapper()
        m.SetInputConnection(tf.GetOutputPort())
        act = vtk.vtkActor()
        act.SetMapper(m)
        act.GetProperty().SetColor(0.92, 0.72, 0.18)
        act.GetProperty().SetSpecular(0.3)
        self.ren.AddActor(act)
        self._ring_path_actors.append((rp['bcp_idx'], rp['rcp_idx'], act, tf))
      self._built_rp_id = id(rps)

    # 4. Cage paths
    cgs = st.get('cage_paths')
    if (cgs is not None) and (id(cgs) != self._built_cp_id):
      topo_rebuilt = True
      for _, _, act, _ in self._cage_path_actors:
        self.ren.RemoveActor(act)
      self._cage_path_actors = []
      for cg in cgs:
        pd = _polyline_list_to_polydata(cg.get('segments') or [cg['points']])
        tf = vtk.vtkTubeFilter()
        _set_vtk_input(tf, pd)
        tf.SetRadius(0.018 * scale)
        tf.SetNumberOfSides(10)
        tf.CappingOn()
        m = vtk.vtkPolyDataMapper()
        m.SetInputConnection(tf.GetOutputPort())
        act = vtk.vtkActor()
        act.SetMapper(m)
        act.GetProperty().SetColor(0.22, 0.82, 0.42)
        act.GetProperty().SetSpecular(0.3)
        self.ren.AddActor(act)
        self._cage_path_actors.append((cg['rcp_idx'], cg['ccp_idx'], act, tf))
      self._built_cp_id = id(cgs)

    # 5. Basin boundary zero-flux surfaces (full box mesh + dynamic grid-consistent rho vtkClipPolyData)
    basins = st.get('basin_surfaces')
    if (basins is not None) and (id(basins) != self._built_basins_id):
      topo_rebuilt = True
      for _, act, _, _, _ in self._basin_actors:
        self.ren.RemoveActor(act)
      self._basin_actors = []
      self._ias_obb_cache = None
      self._target_ias_obb_cache = {}
      opac = self._basin_opacity()
      iso_val = float(self._isovalue)
      clip_to_iso = (self.boundModeCombo.currentIndex() == 0)
      has_grid_rho = (self._density_rho_3d is not None) and (self._box_spec is not None)
      for surf in basins:
        r_clip = _ias_clip_scalars(surf, self._density_rho_3d if has_grid_rho else None, self._box_spec)
        pd = _surface_to_polydata(surf['vertices'], surf['triangles'], r_clip, normals=surf.get('normals'))
        clip = vtk.vtkClipPolyData()
        _set_vtk_input(clip, pd)
        clip.InsideOutOff()
        clip.SetValue(iso_val)
        m = vtk.vtkPolyDataMapper()
        if clip_to_iso:
          m.SetInputConnection(clip.GetOutputPort())
        else:
          _set_vtk_input(m, pd)
        m.ScalarVisibilityOff()
        act = vtk.vtkActor()
        act.SetMapper(m)
        _apply_sheet_material(act, _IAS_BASE_COLOR, opac)
        self.ren.AddActor(act)
        b_primary = int(surf['bcp_idx'])
        b_set = frozenset(int(x) for x in surf.get('bcp_indices', (b_primary,)))
        a_set = frozenset(int(x) for x in surf.get('att_indices', ()))
        self._basin_actors.append(((b_primary, b_set, a_set), act, pd, clip, m))
      self._built_basins_id = id(basins)

    if topo_rebuilt or (self._cell_counts != self._built_clone_counts):
      self._rebuild_qtaim_topo_clones()

    self._update_cp_visibility(render=False)
    self._update_path_visibility(render=False)
    self._update_basin_visibility(render=False)
    self._apply_selection_highlight(render=True)

  def _is_cp_type_visible(self, tp):
    if tp in ('NCP', 'NNA'):
      return self.ncpBox.isChecked()
    if (tp == 'BCP'):
      return self.bcpBox.isChecked()
    if (tp == 'RCP'):
      return self.rcpBox.isChecked()
    if (tp == 'CCP'):
      return self.ccpBox.isChecked()
    return False

  def _on_cp_selector_toggled(self, _checked):
    self._ensure_needed_stages()

  def _on_path_selector_toggled(self, _checked):
    self._ensure_needed_stages()

  def _want_merge_ias(self):
    return bool(self.mergeBasinsBox.isChecked())

  def _on_basins_toggled(self, _checked):
    self._ensure_needed_stages()

  def _on_merge_basins_toggled(self, _checked):
    if (not self.ready):
      return
    st = self.qtaim_state
    if (st is not None):
      if self._want_merge_ias():
        st['basin_surfaces'] = st.get('basin_surfaces_merged')
      else:
        st['basin_surfaces'] = st.get('basin_surfaces_raw')
    self._ensure_needed_stages()

  def _update_cp_visibility(self, render=True):
    st = self.qtaim_state
    if (st is None) or (st.get('cps') is None):
      return
    cps = st['cps']
    pts = vtk.vtkPoints()
    lbls = vtk.vtkStringArray()
    lbls.SetName('cp_labels')
    show_lbl = self.cpLabelsBox.isChecked()

    t_vecs = self._current_cell_translations()
    for cp_idx, act, _, _ in self._cp_actors:
      cp = cps[cp_idx]
      vis = self._is_cp_type_visible(cp['type'])
      act.SetVisibility(vis)
      if vis and show_lbl:
        for t_vec in t_vecs:
          pts.InsertNextPoint(*(cp['xyz'] + t_vec))
          lbls.InsertNextValue(cp['label'])
    for cp_idx, c_act in self._cp_actor_clones:
      c_act.SetVisibility(self._is_cp_type_visible(cps[cp_idx]['type']))

    if (self._cp_label_actor is not None):
      pd = vtk.vtkPolyData()
      pd.SetPoints(pts)
      pd.GetPointData().AddArray(lbls)
      _set_vtk_input(self._cp_label_actor.GetMapper(), pd)
      self._cp_label_actor.SetVisibility(show_lbl and (pts.GetNumberOfPoints() > 0))

    if render:
      self.vtk_update()

  def _update_path_visibility(self, render=True):
    show_b = self.bondPathsBox.isChecked()
    show_r = self.ringPathsBox.isChecked()
    show_c = self.cagePathsBox.isChecked()
    for _, act, _ in self._bond_path_actors:
      act.SetVisibility(show_b)
    for c_act in self._bond_path_clones:
      c_act.SetVisibility(show_b)
    for _, _, act, _ in self._ring_path_actors:
      act.SetVisibility(show_r)
    for c_act in self._ring_path_clones:
      c_act.SetVisibility(show_r)
    for _, _, act, _ in self._cage_path_actors:
      act.SetVisibility(show_c)
    for c_act in self._cage_path_clones:
      c_act.SetVisibility(show_c)
    if render:
      self.vtk_update()

  def _update_basin_visibility(self, render=True):
    show = self.basinsBox.isChecked()
    for _, act, _, _, _ in self._basin_actors:
      act.SetVisibility(show)
    for c_act in self._basin_actor_clones:
      c_act.SetVisibility(show)
    if render:
      self.vtk_update()

  def _update_glyph_scale(self, _val=None):
    st = self.qtaim_state
    if (st is None) or (st.get('cps') is None):
      return
    scale = self._glyph_scale()
    cps = st['cps']
    for cp_idx, _, tr_obj, rel_s in self._cp_actors:
      cp = cps[cp_idx]
      semi = (_CP_BASE_RADII[cp['type']] * scale) * rel_s
      tr_obj.SetMatrix(_make_ellipsoid_vtk_matrix(cp['xyz'], cp['evecs'], semi))
    for _, _, tf in self._bond_path_actors:
      tf.SetRadius(0.030 * scale)
    for _, _, _, tf in self._ring_path_actors:
      tf.SetRadius(0.018 * scale)
    for _, _, _, tf in self._cage_path_actors:
      tf.SetRadius(0.018 * scale)
    self._apply_selection_highlight(render=True, rebuild_surface_patch=False)

  def _on_bound_mode_changed(self, idx):
    clip_to_iso = (idx == 0)
    iso_val = float(self._isovalue)
    for _, _, pd, clip, m in self._basin_actors:
      clip.SetValue(iso_val)
      if clip_to_iso:
        m.SetInputConnection(clip.GetOutputPort())
      else:
        _set_vtk_input(m, pd)
    self.vtk_update()

  def _on_basin_opacity_slider_changed(self, _val):
    opac = self._basin_opacity()
    if (not self.basinOpacityBox.hasFocus()):
      fix_box(self.basinOpacityBox, '{0:.2f}'.format(opac))
    self._apply_selection_highlight(render=True, rebuild_surface_patch=False)

  def _on_basin_opacity_box_changed(self, fix=False, _txt=None):
    try:
      val = float(self.basinOpacityBox.text())
      if (0.05 <= val <= 1.0) and (not fix):
        self.basinOpacitySlider.blockSignals(True)
        self.basinOpacitySlider.setValue(int(round(val * 100.0)))
        self.basinOpacitySlider.blockSignals(False)
        self._apply_selection_highlight(render=True, rebuild_surface_patch=False)
    except Exception:
      pass
    if fix:
      fix_box(self.basinOpacityBox, '{0:.2f}'.format(self._basin_opacity()))

  # --- CP Table Dock & Selection Highlighting ---

  def _populate_table(self, _unused=None):
    self.cpTable.setSortingEnabled(False)
    self.cpTable.blockSignals(True)
    self.cpTable.setRowCount(0)

    st = self.qtaim_state
    if (st is None) or (st.get('cps') is None):
      self.cpTable.blockSignals(False)
      self.cpTable.setSortingEnabled(True)
      return

    f_idx = self.filterCombo.currentIndex()
    allowed = None
    if (f_idx == 1):
      allowed = ('NCP', 'NNA')
    elif (f_idx == 2):
      allowed = ('BCP',)
    elif (f_idx == 3):
      allowed = ('RCP',)
    elif (f_idx == 4):
      allowed = ('CCP',)

    cps = st['cps']
    b_map = self._ensure_basin_population_map(allow_compute=(not self.is_computing())) or {}
    rows = [i for i, cp in enumerate(cps) if (allowed is None) or (cp['type'] in allowed)]
    self.cpTable.setRowCount(len(rows))

    row_to_select = None
    for row_i, cp_i in enumerate(rows):
      cp = cps[cp_i]
      tp = cp['type']
      col_rgb = _CP_COLORS[tp]
      fg_brush = QBrush(QColor.fromRgbF(col_rgb[0] * 0.75, col_rgb[1] * 0.75, col_rgb[2] * 0.75))

      it_id = _NumericTableItem(str(cp['index']), sort_val=int(cp['index']))
      it_id.setData(Qt.UserRole, int(cp_i))
      it_id.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

      it_tp = _NumericTableItem(tp, sort_val=int(cp['signature']))
      it_tp.setForeground(fg_brush)
      it_tp.setTextAlignment(Qt.AlignCenter)

      conn_text = cp['connectivity'] or cp['label']
      it_conn = QTableWidgetItem(conn_text)

      it_rho = _NumericTableItem('{0:.5f}'.format(cp['rho']), sort_val=float(cp['rho']))
      it_rho.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

      it_lap = _NumericTableItem('{0:+.5f}'.format(cp['laplacian']), sort_val=float(cp['laplacian']))
      it_lap.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

      b_val = b_map.get(int(cp_i)) if tp in ('NCP', 'NNA') else None
      if (b_val is not None):
        it_n = _NumericTableItem('{0:.4f}'.format(b_val), sort_val=float(b_val))
      else:
        it_n = _NumericTableItem(u'—', sort_val=-1e30)
      it_n.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

      if (cp['ellipticity'] is not None):
        it_ell = _NumericTableItem('{0:.4f}'.format(cp['ellipticity']), sort_val=float(cp['ellipticity']))
      else:
        it_ell = _NumericTableItem(u'—', sort_val=-1e30)
      it_ell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

      ev = cp['evals']
      it_l1 = _NumericTableItem('{0:+.4f}'.format(ev[0]), sort_val=float(ev[0]))
      it_l2 = _NumericTableItem('{0:+.4f}'.format(ev[1]), sort_val=float(ev[1]))
      it_l3 = _NumericTableItem('{0:+.4f}'.format(ev[2]), sort_val=float(ev[2]))
      for it in (it_l1, it_l2, it_l3):
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

      for c_i, item in enumerate((it_id, it_tp, it_conn, it_rho, it_lap, it_n, it_ell, it_l1, it_l2, it_l3)):
        self.cpTable.setItem(row_i, c_i, item)

      if (self.selected_cp_idx == cp_i):
        row_to_select = row_i

    self.cpTable.blockSignals(False)
    self.cpTable.setSortingEnabled(True)
    if (row_to_select is not None):
      self.cpTable.blockSignals(True)
      self.cpTable.selectRow(row_to_select)
      self.cpTable.blockSignals(False)

  def clear_cp_selection(self):
    self.selected_cp_idx = None
    self._selected_cp_shift = np.zeros(3, dtype=np.float64)
    self.cpTable.blockSignals(True)
    self.cpTable.clearSelection()
    self.cpTable.blockSignals(False)
    self.detailLabel.setText('Select a critical point to view coordinates, path length, and energy densities.')
    self._update_summary_labels()
    self._apply_selection_highlight(render=True, rebuild_surface_patch=True)

  def select_cp_by_index(self, cp_idx, cp_shift=None):
    st = self.qtaim_state
    if (st is None) or (st.get('cps') is None) or (cp_idx is None) or (cp_idx < 0) or (cp_idx >= len(st['cps'])):
      self.clear_cp_selection()
      return
    self.selected_cp_idx = int(cp_idx)
    if (cp_shift is None):
      self._selected_cp_shift = np.zeros(3, dtype=np.float64)
    else:
      self._selected_cp_shift = np.asarray(cp_shift, dtype=np.float64).reshape(3).copy()
    found_row = None
    for row_i in range(self.cpTable.rowCount()):
      it = self.cpTable.item(row_i, 0)
      if (it is not None) and (it.data(Qt.UserRole) == self.selected_cp_idx):
        found_row = row_i
        break
    if (found_row is None) and (self.filterCombo.currentIndex() != 0):
      self.filterCombo.setCurrentIndex(0)
      for row_i in range(self.cpTable.rowCount()):
        it = self.cpTable.item(row_i, 0)
        if (it is not None) and (it.data(Qt.UserRole) == self.selected_cp_idx):
          found_row = row_i
          break
    self.cpTable.blockSignals(True)
    if (found_row is not None):
      self.cpTable.selectRow(found_row)
      self.cpTable.scrollToItem(self.cpTable.item(found_row, 0))
    else:
      self.cpTable.clearSelection()
    self.cpTable.blockSignals(False)
    self._update_detail_panel()
    self._update_summary_labels()
    self._apply_selection_highlight(render=True, rebuild_surface_patch=True)

  def _on_table_selection_changed(self):
    items = self.cpTable.selectedItems()
    st = self.qtaim_state
    if (not items) or (st is None) or (st.get('cps') is None):
      self.selected_cp_idx = None
      self.detailLabel.setText('Select a critical point to view coordinates, path length, and energy densities.')
      self._update_summary_labels()
      self._apply_selection_highlight(render=True, rebuild_surface_patch=True)
      return
    row = items[0].row()
    id_item = self.cpTable.item(row, 0)
    cp_idx = id_item.data(Qt.UserRole) if (id_item is not None) else None
    self.selected_cp_idx = int(cp_idx) if (cp_idx is not None) else None
    self._selected_cp_shift = np.zeros(3, dtype=np.float64)
    self._update_detail_panel()
    self._update_summary_labels()
    self._apply_selection_highlight(render=True, rebuild_surface_patch=True)

  def _update_detail_panel(self):
    st = self.qtaim_state
    if (st is None) or (st.get('cps') is None) or (self.selected_cp_idx is None):
      return
    cp = st['cps'][self.selected_cp_idx]
    xyz_b = cp['xyz']
    xyz_a = xyz_b / _ANGSTROM_TO_BOHR
    lines = [
      u'<b>#{0} {1} ({2}, {3:+d}) — {4}</b> &nbsp; |∇ρ| = {5:.2e} a.u.'.format(
        cp['index'], cp['type'], cp['rank'], cp['signature'],
        cp['connectivity'] or cp['label'], cp['grad_norm']
      ),
      u'r = ({0:+.4f}, {1:+.4f}, {2:+.4f}) bohr &nbsp; [{3:+.4f}, {4:+.4f}, {5:+.4f} Å]'.format(
        xyz_b[0], xyz_b[1], xyz_b[2], xyz_a[0], xyz_a[1], xyz_a[2]
      ),
    ]
    if cp['type'] in ('NCP', 'NNA'):
      b_map = self._ensure_basin_population_map(allow_compute=(not self.is_computing()))
      b_tot = b_map.get(int(self.selected_cp_idx)) if (b_map is not None) else None
      b_iso = integrate_basin_electrons(
        self._quad_data, st.get('grid_att'), st['cps'], self.selected_cp_idx, isovalue=self._isovalue
      )
      if (b_iso is not None) and (b_tot is not None):
        lines.append(u'Basin electrons (ρ ≥ {0:.4g}): <b>{1:.4f}</b> e &nbsp; (N(Ω) = <b>{2:.4f}</b> e)'.format(
          self._isovalue, b_iso, b_tot
        ))
      elif (b_tot is not None):
        lines.append(u'Basin population: N(Ω) = <b>{0:.4f}</b> e'.format(b_tot))
    if (cp['type'] == 'BCP') and (cp['path_length'] is not None):
      ratio_txt = ''
      if cp['geom_length'] and (cp['geom_length'] > 1e-6):
        ratio_txt = u' &nbsp; (L<sub>BP</sub>/R = {0:.4f})'.format(cp['path_length'] / cp['geom_length'])
      lines.append(
        u'Bond path length: {0:.4f} bohr ({1:.4f} Å){2} &nbsp; ε = {3:.4f}'.format(
          cp['path_length'], cp['path_length'] / _ANGSTROM_TO_BOHR, ratio_txt, cp['ellipticity'] or 0.0
        )
      )
    if (cp['G'] is not None):
      v_over_g = abs(cp['V']) / cp['G'] if (cp['G'] > 1e-12) else 0.0
      lines.append(
        u'G(r<sub>c</sub>) = {0:.5f} &nbsp; V(r<sub>c</sub>) = {1:+.5f} &nbsp; '
        u'H(r<sub>c</sub>) = {2:+.5f} a.u. &nbsp; (|V|/G = {3:.3f})'.format(
          cp['G'], cp['V'], cp['H'], v_over_g
        )
      )
    self.detailLabel.setText('<br>'.join(lines))

  def _apply_selection_highlight(self, render=True, rebuild_surface_patch=True):
    st = self.qtaim_state
    if (st is None) or (st.get('cps') is None):
      self._clear_surface_split_actors(restore_full=True)
      if render:
        self.vtk_update()
      return
    cps = st['cps']
    sel = self.selected_cp_idx
    base_opac = self._basin_opacity()

    sel_bcps = set()
    sel_rcps = set()
    sel_ccps = set()
    if (sel is not None) and (0 <= sel < len(cps)):
      cp = cps[sel]
      tp = cp['type']
      if (self._highlight_actor is not None) and (self._highlight_transform is not None) and self._is_cp_type_visible(tp):
        scale = self._glyph_scale()
        rel_s = _cp_ellipsoid_scales(cp['evals'])
        semi_halo = (_CP_BASE_RADII[tp] * scale * 1.48) * rel_s
        halo_xyz = cp['xyz'] + self._selected_cp_shift
        self._highlight_transform.SetMatrix(_make_ellipsoid_vtk_matrix(halo_xyz, cp['evecs'], semi_halo))
        self._highlight_actor.VisibilityOn()
      elif (self._highlight_actor is not None):
        self._highlight_actor.VisibilityOff()

      if (tp == 'BCP'):
        sel_bcps.add(sel)
      elif tp in ('NCP', 'NNA'):
        # If bond paths were computed, use exact topological connectivity; otherwise match BCPs within 4.5 bohr whose +v3 points toward this attractor
        has_bp_conn = any(bool(b.get('connected_cps')) for b in cps if b['type'] == 'BCP')
        for b_i, bcp in enumerate(cps):
          if (bcp['type'] != 'BCP'):
            continue
          if has_bp_conn:
            if (sel in bcp['connected_cps']):
              sel_bcps.add(b_i)
          else:
            dv = cp['xyz'] - bcp['xyz']
            if self._is_periodic_grid() and (self._box_spec is not None):
              _, dv_mat = _min_image_dist2_and_vec(
                bcp['xyz'][None, :],
                cp['xyz'][None, :],
                self._box_spec.get('pbc', (False, False, False)),
                self._box_spec.get('lattice'),
              )
              dv = dv_mat[0]
            dist = float(np.linalg.norm(dv))
            if (0.05 < dist < 4.5) and (abs(float(np.dot(dv / dist, bcp['evecs'][:, 2]))) > 0.7):
              sel_bcps.add(b_i)
      elif (tp == 'RCP'):
        sel_rcps.add(sel)
        sel_bcps.update(cp['connected_cps'])
      elif (tp == 'CCP'):
        sel_ccps.add(sel)
        sel_rcps.update(cp['connected_cps'])
    else:
      if (self._highlight_actor is not None):
        self._highlight_actor.VisibilityOff()

    for b_idx, act, _ in self._bond_path_actors:
      if (b_idx in sel_bcps):
        act.GetProperty().SetColor(1.0, 0.42, 0.12)
      else:
        act.GetProperty().SetColor(0.86, 0.80, 0.62)

    for b_idx, r_idx, act, _ in self._ring_path_actors:
      if (r_idx in sel_rcps) or ((sel == b_idx) and (b_idx in sel_bcps)):
        act.GetProperty().SetColor(0.10, 0.95, 0.98)
      else:
        act.GetProperty().SetColor(0.92, 0.72, 0.18)

    for r_idx, c_idx, act, _ in self._cage_path_actors:
      if (c_idx in sel_ccps) or (r_idx in sel_rcps):
        act.GetProperty().SetColor(0.10, 0.95, 0.98)
      else:
        act.GetProperty().SetColor(0.22, 0.82, 0.42)

    sel_tp = cps[sel]['type'] if ((sel is not None) and (0 <= sel < len(cps))) else None
    is_att_sel = sel_tp in ('NCP', 'NNA')
    any_basin_hl = False
    basin_hl_flags = []
    for b_meta, _, _, _, _ in self._basin_actors:
      b_idx, b_set, a_set = b_meta
      if is_att_sel:
        is_hl = (sel in a_set) if a_set else bool(b_set & sel_bcps)
      else:
        is_hl = bool(b_set & sel_bcps) or (b_idx in sel_bcps)
      basin_hl_flags.append(is_hl)
      if is_hl:
        any_basin_hl = True

    dim_opac = max(0.08, 0.45 * base_opac) if (any_basin_hl or bool(sel_bcps)) else base_opac
    for (_, act, _, _, _), is_hl in zip(self._basin_actors, basin_hl_flags):
      if is_hl:
        _apply_sheet_material(act, _BASIN_HIGHLIGHT_COLOR, min(0.95, base_opac + 0.30))
      else:
        _apply_sheet_material(act, _IAS_BASE_COLOR, dim_opac)

    if rebuild_surface_patch:
      if self._is_attractor_selected() and self.surfaceBox.isChecked():
        self._refresh_surface_attractor_patch(render=render)
        return
      else:
        self._clear_surface_split_actors(restore_full=True)
        self._update_surface_visibility_state(render=False)

    if render:
      self.vtk_update()

  # --- 3D Ray-Ellipsoid Picking ---

  def _on_left_press(self, obj, event):
    if (self.iren is None):
      return
    if (self.iren.GetShiftKey() or self.iren.GetControlKey() or self.iren.GetAltKey()):
      self._click_pos = None
    else:
      self._click_pos = self.iren.GetEventPosition()
    obj.OnLeftButtonDown()

  def _on_left_release(self, obj, event):
    obj.OnLeftButtonUp()
    if (self._click_pos is None) or (self.iren is None):
      return
    pos = self.iren.GetEventPosition()
    cpos = self._click_pos
    self._click_pos = None
    if ((pos[0] - cpos[0]) ** 2 + (pos[1] - cpos[1]) ** 2 <= 9):
      self._pick_scene(*pos)

  def _pick_scene(self, x, y):
    if (self.ren is None):
      return
    st = self.qtaim_state
    if (st is None) or (st.get('cps') is None) or (not self._cp_actors):
      return

    self.ren.SetDisplayPoint(x, y, 0.0)
    self.ren.DisplayToWorld()
    p0 = np.array(self.ren.GetWorldPoint())
    if (p0[3] == 0.0):
      return
    p0 = p0[:3] / p0[3]
    self.ren.SetDisplayPoint(x, y, 1.0)
    self.ren.DisplayToWorld()
    p1 = np.array(self.ren.GetWorldPoint())
    if (p1[3] == 0.0):
      return
    p1 = p1[:3] / p1[3]
    d = p1 - p0
    norm = np.linalg.norm(d)
    if (norm == 0.0):
      return
    d /= norm

    cps = st['cps']
    scale = self._glyph_scale()
    t_vecs = self._current_cell_translations()
    best_t = np.inf
    best_cp = None
    best_shift = None
    for cp_idx, act, _, rel_s in self._cp_actors:
      if (not act.GetVisibility()):
        continue
      cp = cps[cp_idx]
      semi = np.maximum((_CP_BASE_RADII[cp['type']] * scale * 1.25) * rel_s, 1e-6)
      vec = cp['evecs']
      d_loc = np.dot(vec.T, d) / semi
      qa = float(np.dot(d_loc, d_loc))
      if (qa <= 0.0):
        continue
      for t_vec in t_vecs:
        o_loc = np.dot(vec.T, p0 - (cp['xyz'] + t_vec)) / semi
        qb = float(np.dot(o_loc, d_loc))
        qc = float(np.dot(o_loc, o_loc)) - 1.0
        disc = qb * qb - qa * qc
        if (disc >= 0.0):
          t_hit = (-qb - math.sqrt(disc)) / qa
          if (t_hit < 0.0):
            t_hit = (-qb + math.sqrt(disc)) / qa
          if (0.0 <= t_hit < best_t):
            best_t = t_hit
            best_cp = cp_idx
            best_shift = t_vec

    if (best_cp is not None):
      if (self.selected_cp_idx == best_cp) and np.allclose(self._selected_cp_shift, best_shift, atol=1e-6):
        self.clear_cp_selection()
      else:
        self.select_cp_by_index(best_cp, cp_shift=best_shift)

  def vtk_update(self):
    if (not self.ready) or (not self._opengl_enabled) or (self.vtkWidget is None) or (self.ren is None):
      return
    rw = self.vtkWidget.GetRenderWindow()
    if (rw is None):
      return
    if self._vtk_gl_ready or bool(rw.GetOffScreenRendering()):
      self.ren.ResetCameraClippingRange()
      rw.Render()

  # --- Export, Screenshot, Help & Window Lifecycle ---

  def _has_visible_graph_elements(self):
    if self.is_computing():
      return False
    st = self.qtaim_state
    if (st is None) or (st.get('cps') is None):
      return False
    cps = st['cps']
    return bool(
      (self.ncpBox.isChecked() and any(c['type'] in ('NCP', 'NNA') for c in cps))
      or (self.bcpBox.isChecked() and any(c['type'] == 'BCP' for c in cps))
      or (self.rcpBox.isChecked() and any(c['type'] == 'RCP' for c in cps))
      or (self.ccpBox.isChecked() and any(c['type'] == 'CCP' for c in cps))
      or (self.bondPathsBox.isChecked() and bool(st.get('bond_paths')))
      or (self.ringPathsBox.isChecked() and bool(st.get('ring_paths')))
      or (self.cagePathsBox.isChecked() and bool(st.get('cage_paths')))
      or (self.basinsBox.isChecked() and bool(st.get('basin_surfaces')))
    )

  def _computed_secondary_volume(self, sec=None):
    sec = sec if (sec in ('lapl', 'elf', 'lol')) else self._current_secondary_field()
    if (sec == 'elf'):
      return (self._elf_3d, False)
    if (sec == 'lol'):
      return (self._lol_3d, False)
    want_num = bool(self.num_laplacian)
    vol = self._lapl_num_3d if want_num else self._lapl_ana_3d
    return (vol, want_num)

  def _has_computed_secondary_volume(self, sec=None):
    if self.is_computing() or (self._box_spec is None) or (not self._density_choices):
      return False
    vol, _ = self._computed_secondary_volume(sec)
    return (vol is not None)

  def _update_save_cube_enabled(self, force_disable=False):
    can_cube = (not force_disable) and self._has_computed_secondary_volume()
    self.saveCubeAction.setEnabled(can_cube)

  def _update_use_in_main_enabled(self, force_disable=False):
    ok = (not force_disable) and self._has_visible_graph_elements()
    self.useInMainButton.setEnabled(ok)
    self.useInMainAction.setEnabled(ok)
    self._update_save_cube_enabled(force_disable=force_disable)

  def apply_to_main_window(self):
    main = self.parent()
    st = self.qtaim_state
    if (main is None) or (st is None) or (st.get('cps') is None) or (not self._has_visible_graph_elements()):
      return
    vis_cp_types = set()
    if self.ncpBox.isChecked():
      vis_cp_types.update(('NCP', 'NNA'))
    if self.bcpBox.isChecked():
      vis_cp_types.add('BCP')
    if self.rcpBox.isChecked():
      vis_cp_types.add('RCP')
    if self.ccpBox.isChecked():
      vis_cp_types.add('CCP')
    mol_data = build_qtaim_representation_data(
      st['cps'],
      visible_cp_types=vis_cp_types,
      bond_paths=(st.get('bond_paths') if self.bondPathsBox.isChecked() else None),
      ring_paths=(st.get('ring_paths') if self.ringPathsBox.isChecked() else None),
      cage_paths=(st.get('cage_paths') if self.cagePathsBox.isChecked() else None),
      basin_surfaces=(st.get('basin_surfaces') if self.basinsBox.isChecked() else None),
      glyph_scale=self._glyph_scale(),
      clip_ias_to_iso=(self.boundModeCombo.currentIndex() == 0),
      ias_isovalue=self._isovalue,
      basin_opacity=self._basin_opacity(),
      grid_rho_3d=self._density_rho_3d,
      box_spec=self._box_spec,
    )
    main.set_qtaim_representation(mol_data)
    self.setStatus('Set current QTAIM graph in main view.', force=True)

  def export_csv(self):
    st = self.qtaim_state
    if (st is None) or (not st.get('cps')):
      return
    res_dlg = QFileDialog.getSaveFileName(self, 'Export QTAIM Critical Points CSV', '', 'CSV files (*.csv);;All files (*)')
    try:
      filename, _ = res_dlg
    except ValueError:
      filename = res_dlg
    if (not filename):
      return
    self.write_csv_file(filename)

  def write_csv_file(self, filename):
    st = self.qtaim_state
    if (st is None) or (not st.get('cps')):
      return
    b_map = self._ensure_basin_population_map() or {}
    with open(filename, 'w', newline='') as f:
      writer = csv.writer(f)
      writer.writerow([
        'Index', 'Label', 'Type', 'Rank', 'Signature', 'Connectivity',
        'X_bohr', 'Y_bohr', 'Z_bohr', 'X_Ang', 'Y_Ang', 'Z_Ang',
        'rho_au', 'grad_norm_au', 'laplacian_au', 'N_Omega_e', 'ellipticity',
        'lambda1_au', 'lambda2_au', 'lambda3_au',
        'bond_path_bohr', 'G_au', 'V_au', 'H_au',
      ])
      for cp_i, cp in enumerate(st['cps']):
        xb, yb, zb = cp['xyz']
        xa, ya, za = cp['xyz'] / _ANGSTROM_TO_BOHR
        ev = cp['evals']
        b_elec = b_map.get(cp_i) if cp['type'] in ('NCP', 'NNA') else None
        writer.writerow([
          cp['index'], cp['label'], cp['type'], cp['rank'], cp['signature'], cp['connectivity'],
          '{0:.8f}'.format(xb), '{0:.8f}'.format(yb), '{0:.8f}'.format(zb),
          '{0:.8f}'.format(xa), '{0:.8f}'.format(ya), '{0:.8f}'.format(za),
          '{0:.8e}'.format(cp['rho']), '{0:.4e}'.format(cp['grad_norm']),
          '{0:.8e}'.format(cp['laplacian']),
          '' if (b_elec is None) else '{0:.6f}'.format(b_elec),
          '' if (cp['ellipticity'] is None) else '{0:.6f}'.format(cp['ellipticity']),
          '{0:.8e}'.format(ev[0]), '{0:.8e}'.format(ev[1]), '{0:.8e}'.format(ev[2]),
          '' if (cp['path_length'] is None) else '{0:.6f}'.format(cp['path_length']),
          '' if (cp['G'] is None) else '{0:.8e}'.format(cp['G']),
          '' if (cp['V'] is None) else '{0:.8e}'.format(cp['V']),
          '' if (cp['H'] is None) else '{0:.8e}'.format(cp['H']),
        ])

  def save_cube(self):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None) or (not self._has_computed_secondary_volume()):
      return
    sec = self._current_secondary_field()
    dlg_titles = {
      'lapl': 'Save Laplacian cube',
      'elf': 'Save 1-RDM ELF cube',
      'lol': 'Save LOL cube',
    }
    res_dlg = QFileDialog.getSaveFileName(
      self, dlg_titles.get(sec, 'Save cube'), '', 'Cube files (*.cube *.cub);;All files (*)'
    )
    try:
      filename, _ = res_dlg
    except ValueError:
      filename = res_dlg
    if (not filename):
      return
    try:
      self.write_secondary_cube_file(filename, sec_field=sec)
    except Exception as e:
      self.show_error('Error writing cube file {0}:\n{1}'.format(filename, e))

  def write_secondary_cube_file(self, filename, sec_field=None):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None) or (self._box_spec is None):
      return
    sec = sec_field if (sec_field in ('lapl', 'elf', 'lol')) else self._current_secondary_field()
    vol_3d, is_num = self._computed_secondary_volume(sec)
    if (vol_3d is None):
      raise RuntimeError('Selected secondary field has not been computed yet.')

    r0_w = np.array(self._box_spec['r0'], dtype=np.float64)
    A_w = np.array(self._box_spec['A'], dtype=np.float64)
    vol_w = np.asarray(vol_3d, dtype=np.float64)
    pbc_w = self._box_spec.get('pbc') or (False, False, False)
    if self._is_periodic_grid() and hasattr(main.orbitals, 'native_volume'):
      vol_w = main.orbitals.native_volume(vol_w)
    if is_num:
      sl = []
      for d in range(3):
        if (not pbc_w[d]) and (vol_w.shape[d] >= 3):
          sl.append(slice(1, -1))
          r0_w = r0_w + A_w[:, d]
        else:
          sl.append(slice(None))
      vol_w = vol_w[tuple(sl)]
    vol_w = np.nan_to_num(vol_w, nan=0.0, posinf=0.0, neginf=0.0)
    ng_w = vol_w.shape

    src_file = getattr(main, 'filename', None) or getattr(main.orbitals, 'file', '')
    if (sec == 'lapl'):
      field_title = 'Laplacian (numerical)' if is_num else 'Laplacian'
    elif (sec == 'elf'):
      field_title = '1-RDM ELF'
    else:
      field_title = 'LOL'
    desc = '{0} [{1}]'.format(field_title, self._field_label) if self._field_label else field_title
    centers = getattr(main.orbitals, 'centers', None) or []

    from pegamoid.fileio import write_cube_file
    write_cube_file(
      filename,
      centers=centers,
      origin=r0_w,
      step_matrix=A_w,
      volume=vol_w,
      comment1='File generated by {0} from {1}'.format(__appname__, src_file),
      comment2=desc,
    )
    self.setStatus('Saved {0} cube: {1}'.format(field_title, os.path.basename(str(filename))), force=True)

  def show_screenshot(self):
    if (self.vtkWidget is None):
      return
    if (self.screenshot is None):
      self.screenshot = TakeScreenshot(self)
      main = self.parent()
      if (main is not None) and hasattr(main, 'settings'):
        self.screenshot.set_custom_width(qt_to_py(main.settings.value('Screenshots/width', ''), str))
        self.screenshot.set_custom_height(qt_to_py(main.settings.value('Screenshots/height', ''), str))
        self.screenshot.transparentBox.setChecked(qt_to_bool(main.settings.value('Screenshots/transparent', 'true')))
        self.screenshot.panelBox.setChecked(qt_to_bool(main.settings.value('Screenshots/panel', 'false')))
    self.screenshot.sync_default_size(force=True)
    self.screenshot.show()
    self.screenshot.raise_()
    self.screenshot.activateWindow()

  def show_help(self):
    if (self.helpDialog is None):
      html = u'''
      <h3>Electron Density Analysis</h3>
      <p>Computes real-space localization descriptors (<b>Laplacian</b>, <b>1-RDM ELF</b>, and <b>LOL</b>) and Bader's
      <b>Quantum Theory of Atoms in Molecules (QTAIM)</b> topology of state-specific electron densities ρ(<b>r</b>)
      on demand as elements are enabled, using analytical density, gradient ∇ρ, and Hessian <b>H</b><sub>ρ</sub> evaluations
      (or <i>C</i><sup>2</sup> cubic B-spline interpolation for precomputed density grid files).</p>
      <p><b>Density, Accuracy &amp; Integrated Electrons</b>:<br>
      &nbsp;&nbsp;• <b>Density</b>: Selects among state-specific electron densities in the loaded file (average, spin, difference, and transition densities are excluded). Computed volumes and QTAIM results are cached automatically across electronic states when memory/scratch allow.<br>
      &nbsp;&nbsp;• <b>Accuracy</b>: Adjusts seed density, Newton–Raphson convergence tolerances, RK4 integration step sizes, and IAS mesh resolution (<i>Low</i>, <i>Medium</i>, <i>High</i>, <i>Ultra</i>).<br>
      &nbsp;&nbsp;• <b>Cells (periodic grids)</b>: Replicates unit-cell isosurfaces, critical points, folded paths, and zero-flux basin sheets across <i>N<sub>a</sub></i> × <i>N<sub>b</sub></i> × <i>N<sub>c</sub></i> cells using referenced clones (synchronized with the main window) and reports the periodic Morse invariant (<i>Morse</i> = 0).<br>
      &nbsp;&nbsp;• <b>Density surface &amp; Basin electrons</b>: Controls the electron density isosurface ρ(<b>r</b>) = ρ<sub>iso</sub> and reports the integrated electron count inside ρ(<b>r</b>) ≥ ρ<sub>iso</sub> and inside the currently selected atomic/NNA basin Ω (both bounded by ρ<sub>iso</sub> and unbounded total <i>N</i>(Ω); <i>N</i>(Ω) is also listed in the critical-point table).</p>
      <p><b>Laplacian, 1-RDM ELF &amp; LOL</b> (<b>Alt+PgUp</b>/<b>PgDown</b> to switch, <b>Ctrl+N</b> to toggle):<br>
      &nbsp;&nbsp;• <b>Laplacian (∇²ρ)</b>: Displays ∇²ρ isosurfaces (+, −, or + &amp; −; <b>Ctrl+Shift+PgUp</b>/<b>PgDown</b>) on an inverse log scale. Evaluated analytically by default (or via cubic B-spline on grid files); press <b>Ctrl+Shift+L</b> (or set <code>PEGAMOID_NUMERICAL_LAPLACIAN=1</code>) to toggle numerical finite-difference evaluation.<br>
      &nbsp;&nbsp;• <b>1-RDM ELF</b>: Electron Localization Function evaluated from 1-RDM natural/canonical orbitals and occupations using the Savin / Kohout–Savin Pauli kinetic-energy formulation (exact for single-determinant wavefunctions, and a 1-RDM approximation for multiconfigurational wavefunctions where exact ELF requires the 2-RDM). Bounded in [0, 1] on a linear slider.<br>
      &nbsp;&nbsp;• <b>LOL</b>: Schmider–Becke Localized-Orbital Locator, an exact 1-RDM kinetic-energy descriptor bounded in [0, 1] (0.5 corresponds to the uniform electron gas).<br>
      Colors and shading of the selected secondary field are synced from the main window's <i>Texture</i> settings, and the selected secondary field volume can be exported via <b>File → Save ... cube...</b>.</p>
      <p><b>QTAIM Critical Points (ω, σ)</b>:<br>
      &nbsp;&nbsp;• <b>NCP / NNA (3, −3)</b> (blue / magenta): Local maxima of ρ.<br>
      &nbsp;&nbsp;• <b>BCP (3, −1)</b> (red-orange): Bond critical points.<br>
      &nbsp;&nbsp;• <b>RCP (3, +1)</b> (yellow): Ring critical points.<br>
      &nbsp;&nbsp;• <b>CCP (3, +3)</b> (green): Cage critical points.<br>
      Each critical point is rendered as an ellipsoid oriented along its Hessian eigenvectors <b>v</b><sub><i>k</i></sub> with
      volume-normalized semi-axes proportional to |λ<sub><i>k</i></sub>|<sup>1/2</sup>.</p>
      <p><b>Critical Paths, Basin Boundaries &amp; Highlighting</b>:<br>
      &nbsp;&nbsp;• <b>Bond / Ring / Cage paths</b>: Gradient paths connecting BCP → NCP/NNA, BCP → RCP, and RCP → CCP.<br>
      &nbsp;&nbsp;• <b>Basin boundaries (IAS)</b>: Zero-flux interatomic surfaces (∇ρ · <b>n</b> = 0) computed up to the grid box limit
      and dynamically clipped to the displayed isodensity surface (<b>Value</b>) when <i>Isodensity surface</i> is selected.
      When <b>Merge coincident</b> is checked, coincident outer IAS sheets are merged into smooth single-sheet patches without 2D extensions.<br>
      &nbsp;&nbsp;• Clicking an <b>NCP / NNA</b> maximum highlights its bounding IAS sheets together with the corresponding atomic basin section of the displayed density isosurface.<br>
      &nbsp;&nbsp;• <b>Set in main view</b> (or <b>File → Set as main molecule</b>): Uses the currently displayed QTAIM critical points, paths, and basin boundaries as the <i>QTAIM</i> molecule representation in the main window.</p>
      <p><b>Gradient Lines</b>:<br>
      &nbsp;&nbsp;• <b>Gradient</b> (<b>Ctrl+G</b>): Displays ∇ρ stream lines (<i>Down</i> <b>Ctrl+Shift+D</b>, <i>Both</i> <b>Ctrl+Shift+B</b>, <i>Up</i> <b>Ctrl+Shift+U</b>), with seed density and RK45 integration parameters controlled by <b>Accuracy</b>.</p>
      '''
      self.helpDialog = ScrollMessageBox(self, title='Electron Density Analysis Help', html=html, min_size=(540, 420))
    self.helpDialog.show()
    self.helpDialog.raise_()
    self.helpDialog.activateWindow()

  def window_size_for_save(self):
    if self.isVisible() and (not self.isMinimized()):
      if self.isMaximized():
        return qt_to_qsize(self.normalGeometry().size()) or self._saved_size or QSize(self.size())
      return QSize(self.size())
    return self._saved_size or QSize(self.size())

  def save_window_settings(self):
    main = self.parent()
    if (main is not None) and hasattr(main, 'settings'):
      sz = self.window_size_for_save()
      if (sz is not None) and sz.isValid():
        main.settings.beginGroup('Analysis')
        main.settings.setValue('size', sz)
        main.settings.endGroup()

  def resizeEvent(self, event):
    super().resizeEvent(event)
    if self.ready and (not self._applying_default_size) and (not self._shutting_down_vtk) and (not self.isMinimized()) and (not self.isMaximized()):
      if self.isVisible() or (event.size() != event.oldSize()):
        self._saved_size = QSize(self.size())
        self._has_saved_size = True

  def showEvent(self, event):
    was_uninitialized = (not self._has_saved_size)
    self.prepare_for_show()
    main = self.parent()
    if (main is not None) and hasattr(main, 'qtaimButton'):
      main.qtaimButton.blockSignals(True)
      main.qtaimButton.setChecked(True)
      main.qtaimButton.blockSignals(False)
    super().showEvent(event)
    if was_uninitialized:
      self._has_saved_size = False
      self._apply_default_size_from_main(lock=True)
    self.finish_vtk_show()

  def closeEvent(self, event):
    self._shutdown_for_hide()
    main = self.parent()
    if (main is not None) and hasattr(main, 'qtaimButton'):
      main.qtaimButton.blockSignals(True)
      main.qtaimButton.setChecked(False)
      main.qtaimButton.blockSignals(False)
    super().closeEvent(event)

  def hideEvent(self, event):
    if (not self.isMinimized()):
      self._shutdown_for_hide()
      main = self.parent()
      if (main is not None) and hasattr(main, 'qtaimButton'):
        main.qtaimButton.blockSignals(True)
        main.qtaimButton.setChecked(False)
        main.qtaimButton.blockSignals(False)
    super().hideEvent(event)


AnalysisWindow = QTAIMWindow
