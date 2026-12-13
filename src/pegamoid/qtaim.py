################################################################################
# QTAIM (Quantum Theory of Atoms in Molecules) analysis window
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import math
import numpy as np

# The Qt-free analysis engine lives in pegamoid.analysis (re-exported here)
from pegamoid.analysis import *
from pegamoid.analysis import (
  _ANGSTROM_TO_BOHR, _NCI_SENTINEL, _config, _expand_periodic_targets, _field_pbc_info, _get_ias_merge_backends,
  _get_qtaim_hot_numba_fns, _min_image_dist2_and_vec, _run_numpy_slices, _assign_points_to_attractors,
  _wrap_points_pbc, _fold_polyline_pbc, _fold_ias_surface_pbc,
)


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
  vtk, numpy_support, AOIShader, vtkRenameArrayFilter, vtkPointScalarEvalFilter, set_opacity_wrapper,
  get_input_type, IMAGE_CONTOUR_TYPES, make_image_contour_filter,
  clone_translated_actors, set_actor_group_visibility, vtkPeriodicGradientNormalsFilter,
)
from pegamoid.render import (
  format_camera, apply_camera_to_vtk, esp_palette_stops, fill_continuous_lut,
  update_scalar_bar_labels, make_scalar_bar_actor, sync_scalar_bar_position, resolve_fonts,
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
    out['cps'] = [
      dict(c, xyz=np.asarray(c['xyz'], dtype=np.float64).copy(), connected_cps=list(c.get('connected_cps', ())))
      for c in cp_list
    ]
  for pk in ('bond_paths', 'ring_paths', 'cage_paths'):
    if (st.get(pk) is not None):
      out[pk] = [dict(p) for p in st[pk]]
  if (st.get('counts') is not None):
    out['counts'] = dict(st['counts'])
  if (st.get('basin_electrons') is not None):
    out['basin_electrons'] = dict(st['basin_electrons'])
  if (st.get('_periodic_base') is not None):
    out['_periodic_base'] = dict(st['_periodic_base'])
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

_SEC_LINEAR_RANGES = {
  'elf': (0.0, 1.0),
  'lol': (0.0, 1.0),
  'nci': (0.05, 2.0),
  'iri': (0.10, 3.0),
}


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
                                    grid_rho_3d=None, box_spec=None, shift_steps=None):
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
    'source_spec': {
      'cps': [dict(c, xyz=np.asarray(c['xyz'], dtype=np.float64).copy()) for c in cps],
      'visible_cp_types': tuple(vis_types),
      'bond_paths': ([dict(p) for p in bond_paths] if (bond_paths is not None) else None),
      'ring_paths': ([dict(p) for p in ring_paths] if (ring_paths is not None) else None),
      'cage_paths': ([dict(p) for p in cage_paths] if (cage_paths is not None) else None),
      'basin_surfaces': ([dict(s) for s in basin_surfaces] if (basin_surfaces is not None) else None),
      'glyph_scale': float(glyph_scale),
      'clip_ias_to_iso': bool(clip_ias_to_iso),
      'ias_isovalue': float(ias_isovalue),
      'basin_opacity': float(basin_opacity),
      'grid_rho_3d': (np.array(grid_rho_3d, copy=True) if (grid_rho_3d is not None) else None),
      'box_spec': (dict(box_spec) if (box_spec is not None) else None),
      'shift_steps': (tuple(int(k) for k in shift_steps) if (shift_steps is not None) else None),
    },
  }


def shift_qtaim_representation_data(mol_data, grid_orb):
  if (mol_data is None) or (grid_orb is None) or (not getattr(grid_orb, 'is_periodic', False)):
    return mol_data
  src = mol_data.get('source_spec')
  if (src is None):
    return mol_data
  A = np.asarray(grid_orb.step_matrix, dtype=np.float64)
  if (abs(float(np.linalg.det(A))) < 1.0e-18):
    return mol_data
  J = np.linalg.inv(A)
  new_box_spec = {
    'r0': grid_orb.origin.copy(),
    'A': A,
    'J': J,
    'ngrid': tuple(int(n) for n in grid_orb.ngrid),
    'unique_shape': tuple(int(n) for n in grid_orb.unique_shape),
    'pbc': tuple(bool(b) for b in grid_orb.pbc),
    'lattice': (grid_orb.lattice.copy() if (grid_orb.lattice is not None) else None),
  }
  base_cps = src['cps']
  if base_cps:
    base_xyz = np.array([c['xyz'] for c in base_cps], dtype=np.float64)
    w_xyz = _wrap_points_pbc(base_xyz, None, box_spec=new_box_spec)
    shifted_cps = [dict(c, xyz=w_xyz[i].copy()) for i, c in enumerate(base_cps)]
  else:
    shifted_cps = []

  def _refold_paths(plist):
    if (plist is None):
      return None
    out_p = []
    for p in plist:
      p_new = dict(p)
      pts = p.get('points')
      if (pts is not None) and (len(pts) >= 2):
        p_new['segments'] = _fold_polyline_pbc(pts, None, box_spec=new_box_spec)
      out_p.append(p_new)
    return out_p

  shifted_basins = None
  if (src['basin_surfaces'] is not None):
    shifted_basins = []
    for s in src['basin_surfaces']:
      shifted_basins.extend(_fold_ias_surface_pbc(s, None, box_spec=new_box_spec))

  shifted_rho = src['grid_rho_3d']
  if (shifted_rho is not None) and (src['shift_steps'] is not None):
    dk = tuple(int(grid_orb.cell_shift_steps[d]) - int(src['shift_steps'][d]) for d in range(3))
    shifted_rho = roll_periodic_closed_volume(shifted_rho, grid_orb.pbc, grid_orb.unique_shape, dk)

  out_data = build_qtaim_representation_data(
    shifted_cps,
    visible_cp_types=src['visible_cp_types'],
    bond_paths=_refold_paths(src['bond_paths']),
    ring_paths=_refold_paths(src['ring_paths']),
    cage_paths=_refold_paths(src['cage_paths']),
    basin_surfaces=shifted_basins,
    glyph_scale=src['glyph_scale'],
    clip_ias_to_iso=src['clip_ias_to_iso'],
    ias_isovalue=src['ias_isovalue'],
    basin_opacity=src['basin_opacity'],
    grid_rho_3d=shifted_rho,
    box_spec=new_box_spec,
    shift_steps=grid_orb.cell_shift_steps,
  )
  out_data['source_spec'] = src
  if (mol_data.get('nna_show') is not None):
    out_data['nna_show'] = dict(mol_data['nna_show'])
  return out_data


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
               need_nci_iri_grid=False, nci_rho_cutoff=0.05,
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
    self.need_nci_iri_grid = bool(need_nci_iri_grid)
    self.nci_rho_cutoff = nci_rho_cutoff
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

      nci_flat = None
      iri_flat = None
      nci_raw_flat = None
      nci_rho_flat = None
      if self.need_nci_iri_grid and (self.box_spec is not None):
        pts_ni = self.grid_points_xyz if (self.grid_points_xyz is not None) else build_grid_points_from_box_spec(self.box_spec)
        cancel_proxy = _BoolCancelProxy(self.is_interrupted)
        nci_flat, iri_flat, nci_raw_flat, nci_rho_flat = self.field.evaluate_nci_and_iri(
          pts_ni, rho_cutoff=self.nci_rho_cutoff, iri_a=1.1, return_raw_nci=True,
          progress_fn=self._emit_progress_msg, interrupt=cancel_proxy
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
        'nci_flat': nci_flat,
        'iri_flat': iri_flat,
        'nci_raw_flat': nci_raw_flat,
        'nci_rho_flat': nci_rho_flat,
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

    # Independent secondary scalar field (Laplacian / 1-RDM ELF / LOL / NCI / IRI) isosurface properties
    # (colors & shading synced from MainWindow.textureDock; NCI/IRI colored by sign(lambda2)*rho BGR by default)
    self._sec_field = 'lapl'
    self._sec_values = {'lapl': 0.5, 'elf': 0.75, 'lol': 0.55, 'nci': 0.5, 'iri': 1.0}
    self._lapl_minval = 1e-6
    self._lapl_maxval = 100.0
    self._lapl_isovalue = 0.5
    self._lapl_opacity = 1.0
    self.num_laplacian = bool(getattr(parent, 'num_laplacian', False)) or bool(os.environ.get('PEGAMOID_NUMERICAL_LAPLACIAN', ''))
    self._nci_color_range = (-0.05, 0.05)
    self._nci_rho_cutoff = 0.05
    self._nci_lut = None
    self._nci_bar_lut = None
    self._nci_bar = None
    self._sec_color_filter = None
    self._color_eval_field = None
    self._color_eval_sig = None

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
    self._nci_img = None
    self._nci_transform = None
    self._nci_3d = None
    self._nci_raw_3d = None
    self._nci_rho_3d = None
    self._iri_img = None
    self._iri_transform = None
    self._iri_3d = None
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
    self.secondaryFieldCombo.setItemData(3, 'nci')
    self.secondaryFieldCombo.setItemData(4, 'iri')
    self.nciOptionsWidget.hide()

    self.laplacianSignCombo.addItem('+', (True, False))
    self.laplacianSignCombo.addItem('−', (False, True))
    self.laplacianSignCombo.addItem('+ & −', (True, True))
    self.laplacianSignCombo.setCurrentIndex(1)

    self.gradDirectionGroup.setId(self.gradDownButton, vtk.vtkStreamTracer.BACKWARD)
    self.gradDirectionGroup.setId(self.gradBothButton, vtk.vtkStreamTracer.BOTH)
    self.gradDirectionGroup.setId(self.gradUpButton, vtk.vtkStreamTracer.FORWARD)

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
  def esp_bar(self):
    return self._nci_bar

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
    except TypeError:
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
    mono_font = getattr(main, 'monoFont', None) if (main is not None) else None
    if (mono_font is None):
      mono_font = resolve_fonts()[2]
    if (mono_font is not None) and os.path.isfile(mono_font):
      p_act.GetTextProperty().SetFontFamily(vtk.VTK_FONT_FILE)
      p_act.GetTextProperty().SetFontFile(mono_font)
    p_act.GetTextProperty().SetFontSize(12)
    p_act.GetTextProperty().SetLineSpacing(1.2)
    p_act.GetTextProperty().SetBackgroundOpacity(0.1)
    p_act.SetPosition(5, 5)
    p_act.SetWidth(300)
    p_act.SetHeight(300)
    self.panel = p_act

    # Continuous Blue-Green-Red lookup table & legend bar for sign(lambda2)*rho on NCI/IRI isosurfaces
    self._nci_lut = vtk.vtkLookupTable()
    self._nci_lut.SetNumberOfTableValues(256)
    self._nci_lut.SetNanColor(0.5, 0.5, 0.5, 1.0)
    self._nci_bar_lut = vtk.vtkLookupTable()
    self._nci_bar_lut.SetNumberOfTableValues(256)
    self._nci_bar_lut.SetNanColor(0.5, 0.5, 0.5, 1.0)
    self._rebuild_nci_lut()

    bold_font = getattr(main, 'sansBoldFont', None) if (main is not None) else None
    if (bold_font is None):
      bold_font = resolve_fonts()[1]
    self._nci_bar = make_scalar_bar_actor(self._nci_bar_lut, u'sign(λ₂)ρ (a.u.)', bold_font=bold_font)
    rw.AddObserver(vtk.vtkCommand.StartEvent, self._sync_nci_bar_position)
    self._sync_nci_bar_position()
    self._nci_bar.VisibilityOff()
    self.ren.AddViewProp(self._nci_bar)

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
        self._nci_lut = None
        self._nci_bar_lut = None
        self._nci_bar = None
        self._sec_color_filter = None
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
    self.saveSignLambda2CubeAction.triggered.connect(self.save_sign_lambda2_cube)
    self.screenshotAction.triggered.connect(self.show_screenshot)
    self.closeAction.triggered.connect(self.close)
    self.orthographicAction.triggered.connect(self._toggle_orthographic)
    self.fitViewAction.triggered.connect(partial(self.reset_camera, False, False))
    self.resetCameraAction.triggered.connect(self._on_reset_camera_action)
    self.copyCameraAction.triggered.connect(self.copy_camera)
    self.pasteCameraAction.triggered.connect(self.paste_camera)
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

    # Top bar: state-specific density selector, accuracy preset, recompute, CP table
    self.densityCombo.currentIndexChanged.connect(self._on_density_combo_changed)
    self.accuracyCombo.currentIndexChanged.connect(self._on_accuracy_combo_changed)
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
    self.nciColorBox.toggled.connect(self._on_nci_color_toggled)
    self.nciMinBox.editingFinished.connect(self._on_nci_range_edited)
    self.nciMaxBox.editingFinished.connect(self._on_nci_range_edited)
    self.nciLegendBox.toggled.connect(self._on_nci_legend_toggled)
    self.nciCutoffBox.toggled.connect(self._on_nci_cutoff_toggled)
    self.nciCutoffEdit.editingFinished.connect(self._on_nci_cutoff_edited)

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

  def set_cell_counts(self, counts, fit_view=True, sync_main=False):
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

  def finalize_periodic_shift(self):
    if (not self._is_periodic_grid()):
      return
    self._save_current_volumes_to_cache()
    self._save_current_topology_to_cache()
    self._populate_table()
    if self._is_attractor_selected():
      self._update_detail_panel()
    if self.isVisible() and (self._density_img is not None):
      self._ensure_needed_stages()

  def on_periodic_shift_changed(self, old_steps, new_steps, delta_r, is_dragging=False):
    if (not self._is_periodic_grid()):
      return
    main = self.parent()
    orb = main.orbitals
    dk = tuple(int(new_steps[d]) - int(old_steps[d]) for d in range(3))
    if (dk == (0, 0, 0)):
      return

    was_computing = self.is_computing()
    if was_computing:
      self._cancel_active_worker()
      self.cancelButton.setEnabled(False)
      self.cancelButton.hide()
      self.recomputeButton.setEnabled(True)

    if (float(np.dot(delta_r, delta_r)) > 1.0e-24):
      if (self.ren is not None):
        cam = self.ren.GetActiveCamera()
        cam.SetFocalPoint(*(np.asarray(cam.GetFocalPoint(), dtype=np.float64) + delta_r))
        cam.SetPosition(*(np.asarray(cam.GetPosition(), dtype=np.float64) + delta_r))
      elif (self._saved_camera is not None):
        pos, fp, vup, pproj, pscale, vang = self._saved_camera
        self._saved_camera = (
          tuple(np.asarray(pos, dtype=np.float64) + delta_r),
          tuple(np.asarray(fp, dtype=np.float64) + delta_r),
          vup, pproj, pscale, vang,
        )

    if (self._box_spec is None):
      if self.isVisible() and (not is_dragging):
        self.sync()
      return

    self._box_spec = dict(self._box_spec)
    self._box_spec['r0'] = orb.origin.copy()
    if (self._density_signature is not None):
      self._grid_signature = self._compute_grid_signature(self._density_signature, self._box_spec)

    if (self._density_rho_3d is not None):
      self._density_rho_3d = roll_periodic_closed_volume(self._density_rho_3d, orb.pbc, orb.unique_shape, dk)
      if (self._density_img is not None):
        flat_d = np.ascontiguousarray(self._density_rho_3d.ravel(order='F'), dtype=np.float64)
        vtk_d = numpy_support.numpy_to_vtk(flat_d, deep=True, array_type=vtk.VTK_DOUBLE)
        vtk_d.SetName('Values')
        self._density_img.GetPointData().SetScalars(vtk_d)
        self._density_img.Modified()
      if (self._density_transform is not None):
        mat_d = vtk.vtkMatrix4x4()
        mat_d.DeepCopy(self._density_transform.GetMatrix())
        for r in range(3):
          mat_d.SetElement(r, 3, float(orb.origin[r]))
        self._density_transform.SetMatrix(mat_d)
      self._quad_data = build_electron_quadrature(None, self._density_rho_3d, self._box_spec)

    if (self._lapl_ana_3d is not None):
      self._lapl_ana_3d = roll_periodic_closed_volume(self._lapl_ana_3d, orb.pbc, orb.unique_shape, dk)
    if (self._lapl_num_3d is not None):
      self._lapl_num_3d = roll_periodic_closed_volume(self._lapl_num_3d, orb.pbc, orb.unique_shape, dk)
    l3d = self._lapl_num_3d if self._laplacian_is_num else self._lapl_ana_3d
    if (l3d is not None):
      self._laplacian_3d = l3d
      if (self._laplacian_img is not None):
        flat_l = np.ascontiguousarray(l3d.ravel(order='F'), dtype=np.float64)
        vtk_l = numpy_support.numpy_to_vtk(flat_l, deep=True, array_type=vtk.VTK_DOUBLE)
        vtk_l.SetName('Values')
        self._laplacian_img.GetPointData().SetScalars(vtk_l)
        self._laplacian_img.Modified()
      if (self._laplacian_transform is not None):
        mat_l = vtk.vtkMatrix4x4()
        mat_l.DeepCopy(self._laplacian_transform.GetMatrix())
        for r in range(3):
          mat_l.SetElement(r, 3, float(orb.origin[r]))
        self._laplacian_transform.SetMatrix(mat_l)

    if (self._nci_raw_3d is not None):
      self._nci_raw_3d = roll_periodic_closed_volume(self._nci_raw_3d, orb.pbc, orb.unique_shape, dk)
    if (self._nci_rho_3d is not None):
      self._nci_rho_3d = roll_periodic_closed_volume(self._nci_rho_3d, orb.pbc, orb.unique_shape, dk)
    if (self._nci_3d is not None):
      self._nci_3d = roll_periodic_closed_volume(self._nci_3d, orb.pbc, orb.unique_shape, dk)
      if (self._nci_img is not None):
        flat_n = np.ascontiguousarray(self._nci_3d.ravel(order='F'), dtype=np.float64)
        vtk_n = numpy_support.numpy_to_vtk(flat_n, deep=True, array_type=vtk.VTK_DOUBLE)
        vtk_n.SetName('Values')
        self._nci_img.GetPointData().SetScalars(vtk_n)
        self._nci_img.Modified()
      if (self._nci_transform is not None):
        mat_n = vtk.vtkMatrix4x4()
        mat_n.DeepCopy(self._nci_transform.GetMatrix())
        for r in range(3):
          mat_n.SetElement(r, 3, float(orb.origin[r]))
        self._nci_transform.SetMatrix(mat_n)

    if (self._iri_3d is not None):
      self._iri_3d = roll_periodic_closed_volume(self._iri_3d, orb.pbc, orb.unique_shape, dk)
      if (self._iri_img is not None):
        flat_i = np.ascontiguousarray(self._iri_3d.ravel(order='F'), dtype=np.float64)
        vtk_i = numpy_support.numpy_to_vtk(flat_i, deep=True, array_type=vtk.VTK_DOUBLE)
        vtk_i.SetName('Values')
        self._iri_img.GetPointData().SetScalars(vtk_i)
        self._iri_img.Modified()
      if (self._iri_transform is not None):
        mat_i = vtk.vtkMatrix4x4()
        mat_i.DeepCopy(self._iri_transform.GetMatrix())
        for r in range(3):
          mat_i.SetElement(r, 3, float(orb.origin[r]))
        self._iri_transform.SetMatrix(mat_i)

    self._surf_vert_att_cache = None
    self._surf_split_pd_cache = {}
    self._ias_obb_cache = None
    self._target_ias_obb_cache = {}

    if (self.qtaim_state is not None):
      shift_periodic_qtaim_state(
        self.qtaim_state, self._box_spec, old_steps, new_steps, merge_ias=self._want_merge_ias()
      )
      self._built_cps_id = None
      self._built_bp_id = None
      self._built_rp_id = None
      self._built_cp_id = None
      self._built_basins_id = None
      if (self.ren is not None):
        self._sync_qtaim_actors_and_visibility()
      if (not is_dragging) or self.tableDock.isVisible():
        self._populate_table()
        if self._is_attractor_selected():
          self._update_detail_panel()

    if self.gradientBox.isChecked() and (self.ren is not None):
      self._grad_built_sig = None
      self._rebuild_or_update_gradient(render=False)

    self._update_summary_labels()
    if (not is_dragging):
      self._save_current_volumes_to_cache()
      self._save_current_topology_to_cache()
      if was_computing and self.isVisible():
        self._ensure_needed_stages()
    if (self.ren is not None):
      self.vtk_update()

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

  # --- Secondary Scalar Field (Laplacian / 1-RDM ELF / LOL / NCI / IRI) & Gradient Streamlines ---

  def _current_secondary_field(self):
    idx = self.secondaryFieldCombo.currentIndex()
    if (idx == 1):
      return 'elf'
    if (idx == 2):
      return 'lol'
    if (idx == 3):
      return 'nci'
    if (idx == 4):
      return 'iri'
    return 'lapl'

  def _active_secondary_volume(self):
    sec = self._current_secondary_field()
    if (sec == 'elf'):
      return (self._elf_img, self._elf_transform, self._elf_3d, False)
    if (sec == 'lol'):
      return (self._lol_img, self._lol_transform, self._lol_3d, False)
    if (sec == 'nci'):
      return (self._nci_img, self._nci_transform, self._nci_3d, False)
    if (sec == 'iri'):
      return (self._iri_img, self._iri_transform, self._iri_3d, False)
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
    for idx, tip in (
      (3, 'Non-Covalent Interactions / Reduced Density Gradient s(r) (Johnson et al. 2010)'),
      (4, 'Interaction Region Indicator IRI(r) = |∇ρ| / ρ^1.1 (Lu & Chen 2021)'),
    ):
      it = model.item(idx) if (model is not None) else None
      if (it is not None):
        it.setEnabled(True)
      self.secondaryFieldCombo.setItemData(idx, tip, Qt.ToolTipRole)
    if (not allow_kin) and (self.secondaryFieldCombo.currentIndex() in (1, 2)):
      self.secondaryFieldCombo.setCurrentIndex(0)

  def _effective_nci_cutoff(self):
    if self.nciCutoffBox.isChecked() and (self._nci_rho_cutoff > 0.0):
      return float(self._nci_rho_cutoff)
    return None

  def _sync_nci_bar_position(self, obj=None, event=None):
    if (self._nci_bar is None):
      return
    if (obj is not None) and hasattr(obj, 'GetSize'):
      rw = obj
    elif (getattr(self, 'vtkWidget', None) is not None):
      rw = self.vtkWidget.GetRenderWindow()
    else:
      return
    sync_scalar_bar_position(self._nci_bar, rw)

  def _rebuild_nci_lut(self):
    stops, cols = esp_palette_stops('Blue-Green-Red')
    vmin, vmax = self._nci_color_range
    if (not np.isfinite(vmin)) or (not np.isfinite(vmax)) or (vmax <= vmin):
      vmin, vmax = (-0.05, 0.05)
    if (self._nci_lut is not None):
      fill_continuous_lut(self._nci_lut, stops, cols, vmin, vmax)
    if (self._nci_bar_lut is not None):
      fill_continuous_lut(self._nci_bar_lut, stops, cols, vmin, vmax)
      update_scalar_bar_labels(self._nci_bar_lut, vmin, vmax, n_labels=5)

  def _update_nci_bar_visibility(self):
    if (self._nci_bar is None):
      return
    sec = self._current_secondary_field()
    show_bar = (
      (sec in ('nci', 'iri'))
      and (self.laplacian_surface is not None)
      and bool(self.laplacianBox.isChecked())
      and bool(self.nciColorBox.isChecked())
      and bool(self.nciLegendBox.isChecked())
      and (self._active_secondary_volume()[0] is not None)
    )
    self._nci_bar.SetVisibility(bool(show_bar))

  def _get_color_eval_field(self):
    if (self._color_eval_field is None) or (self._color_eval_sig != self._density_signature):
      self._color_eval_field = self._build_field()
      self._color_eval_sig = self._density_signature
    return self._color_eval_field

  def _eval_sign_lambda2_at_vertices(self, pts):
    field = self._get_color_eval_field()
    if (field is None):
      return np.zeros(len(pts), dtype=np.float64)
    return field.evaluate_sign_lambda2_rho(pts)

  def _apply_secondary_surface_coloring(self):
    sec = self._current_secondary_field()
    use_bgr = (sec in ('nci', 'iri')) and bool(self.nciColorBox.isChecked())
    if (self.laplacian_surface is not None) and (self._sec_color_filter is not None):
      m = self.laplacian_surface.GetMapper()
      if use_bgr:
        self._sec_color_filter.set_evaluator(self._eval_sign_lambda2_at_vertices, array_name='SignLambda2Rho')
        if (self._nci_lut is not None):
          m.SetLookupTable(self._nci_lut)
        m.UseLookupTableScalarRangeOn()
        m.SetScalarModeToUsePointFieldData()
        m.SelectColorArray('SignLambda2Rho')
        m.InterpolateScalarsBeforeMappingOn()
        m.SetScalarVisibility(True)
      else:
        self._sec_color_filter.set_evaluator(None, array_name='SignLambda2Rho')
        if (self._lapl_lut is not None):
          m.SetLookupTable(self._lapl_lut)
        m.UseLookupTableScalarRangeOn()
        m.SetScalarModeToDefault()
        m.InterpolateScalarsBeforeMappingOff()
        m.SetScalarVisibility(True)
    self._update_nci_bar_visibility()

  def _on_nci_color_toggled(self, checked):
    en = bool(checked)
    self.nciRangeLabel.setEnabled(en)
    self.nciMinBox.setEnabled(en)
    self.nciRangeDashLabel.setEnabled(en)
    self.nciMaxBox.setEnabled(en)
    self.nciLegendBox.setEnabled(en)
    self._apply_secondary_surface_coloring()
    self.vtk_update()

  def _on_nci_range_edited(self):
    try:
      vmin = float(self.nciMinBox.text())
      vmax = float(self.nciMaxBox.text())
      if np.isfinite(vmin) and np.isfinite(vmax) and (vmax > vmin):
        self._nci_color_range = (vmin, vmax)
        fix_box(self.nciMinBox, '{0:.4g}'.format(vmin))
        fix_box(self.nciMaxBox, '{0:.4g}'.format(vmax))
        self._rebuild_nci_lut()
        self.vtk_update()
        return
    except Exception:
      pass
    fix_box(self.nciMinBox, '{0:.4g}'.format(self._nci_color_range[0]))
    fix_box(self.nciMaxBox, '{0:.4g}'.format(self._nci_color_range[1]))

  def _on_nci_legend_toggled(self, _checked):
    self._update_nci_bar_visibility()
    self.vtk_update()

  def _apply_nci_cutoff_to_volume(self, render=True):
    if (self._nci_raw_3d is None):
      return
    rho_ref = self._nci_rho_3d if (self._nci_rho_3d is not None) else self._density_rho_3d
    cut = self._effective_nci_cutoff()
    if (cut is not None) and (rho_ref is not None):
      new_nci = np.where(rho_ref > cut, _NCI_SENTINEL, self._nci_raw_3d)
    else:
      new_nci = self._nci_raw_3d.copy()
    self._nci_3d = new_nci
    if (self._nci_img is not None):
      flat_n = np.ascontiguousarray(new_nci.ravel(order='F'), dtype=np.float64)
      vtk_n = numpy_support.numpy_to_vtk(flat_n, deep=True, array_type=vtk.VTK_DOUBLE)
      vtk_n.SetName('Values')
      self._nci_img.GetPointData().SetScalars(vtk_n)
      self._nci_img.Modified()
    self._save_current_volumes_to_cache()
    if render and self.laplacianBox.isChecked() and (self._current_secondary_field() == 'nci'):
      self.vtk_update()

  def _on_nci_cutoff_toggled(self, checked):
    self.nciCutoffEdit.setEnabled(bool(checked) and (self._current_secondary_field() == 'nci'))
    self._apply_nci_cutoff_to_volume(render=True)

  def _on_nci_cutoff_edited(self):
    try:
      val = float(self.nciCutoffEdit.text())
      if np.isfinite(val):
        if (val > 0.0):
          self._nci_rho_cutoff = val
          fix_box(self.nciCutoffEdit, '{0:.4g}'.format(val))
          self._apply_nci_cutoff_to_volume(render=True)
          return
        self.nciCutoffBox.setChecked(False)
    except Exception:
      pass
    fix_box(self.nciCutoffEdit, '{0:.4g}'.format(self._nci_rho_cutoff))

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
    is_nci_iri = (sec in ('nci', 'iri'))
    is_nci = (sec == 'nci')
    self.laplacianSignCombo.setEnabled(is_lapl)
    self.laplacianValueSlider.setInvertedAppearance(is_lapl)
    self.laplacianValueSlider.setInvertedControls(is_lapl)
    self.nciOptionsWidget.setVisible(is_nci_iri)
    en_col = bool(self.nciColorBox.isChecked())
    self.nciRangeLabel.setEnabled(en_col)
    self.nciMinBox.setEnabled(en_col)
    self.nciRangeDashLabel.setEnabled(en_col)
    self.nciMaxBox.setEnabled(en_col)
    self.nciLegendBox.setEnabled(en_col)
    self.nciCutoffBox.setVisible(is_nci)
    self.nciCutoffEdit.setVisible(is_nci)
    self.nciCutoffEdit.setEnabled(is_nci and bool(self.nciCutoffBox.isChecked()))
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
    elif (sec == 'lol'):
      self.laplacianBox.setToolTip('Compute and display Localized-Orbital Locator (LOL) isosurface')
      self.saveCubeAction.setText('Save LOL c&ube...')
      self.saveCubeAction.setToolTip('Save LOL volume in cube format')
      self.laplacianValueSlider.setToolTip('Set LOL isovalue in [0, 1] (linear scale)')
      self.laplacianValueBox.setToolTip('LOL isovalue (0–1)')
    elif (sec == 'nci'):
      self.laplacianBox.setToolTip('Compute and display Non-Covalent Interactions (Reduced Density Gradient s) isosurface')
      self.saveCubeAction.setText('Save NCI (RDG) c&ube...')
      self.saveCubeAction.setToolTip('Save NCI (RDG) volume in cube format')
      self.laplacianValueSlider.setToolTip('Set RDG isovalue s (standard default: 0.5)')
      self.laplacianValueBox.setToolTip('Reduced density gradient s isovalue (default 0.5)')
    else:
      self.laplacianBox.setToolTip('Compute and display Interaction Region Indicator (IRI) isosurface')
      self.saveCubeAction.setText('Save IRI c&ube...')
      self.saveCubeAction.setToolTip('Save IRI volume in cube format')
      self.laplacianValueSlider.setToolTip('Set IRI isovalue (standard default: 1.0)')
      self.laplacianValueBox.setToolTip('Interaction Region Indicator IRI isovalue (default 1.0)')
    self._update_nci_bar_visibility()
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
        self._update_nci_bar_visibility()
        self.vtk_update()
        self._ensure_needed_stages()
        return
      if (self.laplacian_surface is None) or (self._built_sec_field_img_id != id(act_img)):
        self._build_laplacian_surface_actor()
      else:
        self._apply_secondary_surface_coloring()
        self._apply_laplacian_contours(render=False)
        set_actor_group_visibility(self.laplacian_surface, self._laplacian_clones, True)
      self._update_nci_bar_visibility()
      self.vtk_update()
    else:
      if (self.laplacian_surface is not None) and ((act_img is None) or (self._built_sec_field_img_id != id(act_img))):
        self._remove_clone_list('_laplacian_clones')
        if (self.ren is not None):
          self.ren.RemoveActor(self.laplacian_surface)
        self.laplacian_surface = None
        self._sec_color_filter = None
        self._built_sec_field_img_id = None
      self._update_nci_bar_visibility()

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
    elif (sec in ('nci', 'iri')):
      val = float(max(1e-4, min(float(_NCI_SENTINEL - 1e-4), float(value))))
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
      lo, hi = _SEC_LINEAR_RANGES.get(sec, (0.0, 1.0))
      reldist = float(np.clip((cur_val - lo) / max(1e-12, hi - lo), 0.0, 1.0))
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
    sec = self._current_secondary_field()
    if (sec == 'lapl'):
      logrange = math.log(max(self._lapl_maxval / max(self._lapl_minval, 1e-30), 1.000001))
      self.lapl_isovalue = self._lapl_minval * math.exp(reldist * logrange)
    else:
      lo, hi = _SEC_LINEAR_RANGES.get(sec, (0.0, 1.0))
      self.lapl_isovalue = float(lo + np.clip(reldist, 0.0, 1.0) * (hi - lo))

  def _on_lapl_value_box_changed(self, fix=False, _txt=None):
    sec = self._current_secondary_field()
    try:
      val = float(self.laplacianValueBox.text())
      if (sec == 'lapl'):
        valid = (val > 0.0)
      elif (sec in ('nci', 'iri')):
        valid = (0.0 < val < float(_NCI_SENTINEL))
      else:
        valid = (0.0 <= val <= 1.0)
      if valid and (not fix):
        self._sec_values[sec] = val
        if (sec == 'lapl'):
          self._lapl_isovalue = val
          logrange = math.log(max(self._lapl_maxval / max(self._lapl_minval, 1e-30), 1.000001))
          reldist = np.clip(math.log(max(val, self._lapl_minval) / max(self._lapl_minval, 1e-30)) / logrange, 0.0, 1.0)
        else:
          lo, hi = _SEC_LINEAR_RANGES.get(sec, (0.0, 1.0))
          reldist = float(np.clip((val - lo) / max(1e-12, hi - lo), 0.0, 1.0))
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
    self._update_nci_bar_visibility()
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
    self._sec_color_filter = None
    self._color_eval_field = None
    self._color_eval_sig = None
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
    self._nci_img = None
    self._nci_transform = None
    self._nci_3d = None
    self._nci_raw_3d = None
    self._nci_rho_3d = None
    self._iri_img = None
    self._iri_transform = None
    self._iri_3d = None
    self._built_sec_field_img_id = None
    self._update_nci_bar_visibility()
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

  def _install_nci_iri_volumes(self, nci_img, nci_tr, nci_3d, iri_img, iri_tr, iri_3d,
                               nci_raw_3d=None, nci_rho_3d=None, save_cache=True):
    self._nci_img = nci_img
    self._nci_transform = nci_tr
    self._nci_3d = nci_3d
    self._nci_raw_3d = nci_raw_3d if (nci_raw_3d is not None) else nci_3d
    self._nci_rho_3d = nci_rho_3d
    self._iri_img = iri_img
    self._iri_transform = iri_tr
    self._iri_3d = iri_3d
    if save_cache:
      self._save_current_volumes_to_cache()
    self._update_save_cube_enabled()
    if (self._current_secondary_field() in ('nci', 'iri')):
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
    sec_now = self._current_secondary_field()
    is_nonneg = (sec_now in ('elf', 'lol', 'nci', 'iri'))
    is_low_inside = (sec_now in ('nci', 'iri'))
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

    det_neg = (act_tr.GetMatrix().Determinant() < 0)
    if is_low_inside:
      rv_inv = vtk.vtkReverseSense()
      rv_inv.SetInputConnection(t.GetOutputPort())
      rv_inv.ReverseCellsOn()
      rv_inv.ReverseNormalsOn()
      fix_inv = vtkRenameArrayFilter()
      fix_inv.SetInputConnection(rv_inv.GetOutputPort())
      fix_inv.SetIndex(1)
      fix_inv.SetName('Normals')
      rv = vtk.vtkReverseSense()
      rv.SetInputConnection(fix_inv.GetOutputPort())
      rv.SetReverseCells(det_neg)
    elif is_nonneg:
      rv = vtk.vtkReverseSense()
      rv.SetInputConnection(t.GetOutputPort())
      rv.SetReverseCells(det_neg)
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
      rv.SetReverseCells(det_neg)

    self._sec_color_filter = vtkPointScalarEvalFilter()
    self._sec_color_filter.SetInputConnection(rv.GetOutputPort())

    self.laplacian_surface = vtk.vtkActor()
    sh = AOIShader(texture=tex)
    if isinstance(sh, vtk.vtkOpenGLPolyDataMapper):
      m = sh
    else:
      m = vtk.vtkOpenGLPolyDataMapper()
      self.laplacian_surface.SetShaderProperty(sh)
    m.AddObserver(vtk.vtkCommand.UpdateShaderEvent, sh.update_shader)
    m.SetInputConnection(self._sec_color_filter.GetOutputPort())
    m.UseLookupTableScalarRangeOn()
    m.SetLookupTable(self._lapl_lut)
    m.SetScalarVisibility(True)
    self.laplacian_surface.SetMapper(m)

    self.sync_laplacian_texture_from_main(render=False)
    self._apply_laplacian_contours(render=False)
    self._apply_secondary_surface_coloring()
    self.laplacian_surface.SetVisibility(bool(self.laplacianBox.isChecked()))
    self.ren.AddActor(self.laplacian_surface)
    self._rebuild_single_actor_clones(self.laplacian_surface, '_laplacian_clones')
    self._update_nci_bar_visibility()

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

  def copy_camera(self):
    if (self.ren is None):
      return None
    cam_str = format_camera(self.ren.GetActiveCamera())
    cb = QApplication.clipboard()
    if (cb is not None):
      cb.setText(cam_str)
    self.setStatus('Camera view copied to clipboard.', force=True)
    return cam_str

  def paste_camera(self, text=None):
    if (self.ren is None):
      return False
    if (not isinstance(text, str)):
      cb = QApplication.clipboard()
      text = cb.text() if (cb is not None) else ''
    text = str(text or '').strip()
    if (not text):
      self.show_error('Clipboard does not contain a camera view.')
      return False
    try:
      cam_dict = apply_camera_to_vtk(
        self.ren.GetActiveCamera(), text,
        default_orthographic=bool(self.orthographicAction.isChecked()),
      )
    except ValueError as e:
      self.show_error('Invalid camera view in clipboard:\n{0}'.format(e))
      return False
    self.orthographicAction.blockSignals(True)
    self.orthographicAction.setChecked(bool(cam_dict['orthographic']))
    self.orthographicAction.blockSignals(False)
    self.vtk_update()
    self.setStatus('Camera view applied.', force=True)
    return True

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
      'nci_raw_3d': self._nci_raw_3d,
      'nci_rho_3d': self._nci_rho_3d,
      'iri_3d': self._iri_3d,
    })

  def _save_current_topology_to_cache(self):
    if (self._density_signature is None) or (self.qtaim_state is None) or (self.qtaim_state.get('cps') is None):
      return
    main = self.parent()
    sh_steps = (
      tuple(main.orbitals.cell_shift_steps)
      if (self._is_periodic_grid() and (main is not None) and (main.orbitals is not None))
      else None
    )
    self._state_cache.put(
      ('topo', self._density_signature, self.current_accuracy()),
      {
        'qtaim_state': _clone_qtaim_state_shallow(self.qtaim_state),
        'box_only_sig': self._compute_box_only_signature(self._box_spec),
        'shift_steps': sh_steps,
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

    nci_raw_3d = cached_vol.get('nci_raw_3d')
    nci_rho_3d = cached_vol.get('nci_rho_3d')
    iri_3d = cached_vol.get('iri_3d')
    if (nci_raw_3d is not None) and (iri_3d is not None):
      rho_ref = nci_rho_3d if (nci_rho_3d is not None) else cached_vol['rho_3d']
      cut = self._effective_nci_cutoff()
      nci_3d = np.where(rho_ref > cut, _NCI_SENTINEL, nci_raw_3d) if ((cut is not None) and (rho_ref is not None)) else nci_raw_3d.copy()
      n_img, n_tr = _make_vtk_volume_from_3d(ng, orig, spac, mat4, nci_3d)
      i_img, i_tr = _make_vtk_volume_from_3d(ng, orig, spac, mat4, iri_3d)
      self._install_nci_iri_volumes(
        n_img, n_tr, nci_3d, i_img, i_tr, iri_3d,
        nci_raw_3d=nci_raw_3d, nci_rho_3d=nci_rho_3d, save_cache=False,
      )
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
      main = self.parent()
      cached_steps = cached_topo.get('shift_steps')
      if self._is_periodic_grid() and (cached_steps is not None) and (main is not None) and (main.orbitals is not None):
        shift_periodic_qtaim_state(
          st, box_spec, cached_steps, main.orbitals.cell_shift_steps, merge_ias=self._want_merge_ias()
        )
      else:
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
    need_nci_iri = self.laplacianBox.isChecked() and (sec_field in ('nci', 'iri')) and (
      (self._nci_img is None) or (self._iri_img is None)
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

    if (not need_grid) and (not need_lapl) and (not need_elf_lol) and (not need_nci_iri) and (not (miss_cps or miss_partition or miss_bp or miss_rp or miss_cp or miss_basins)):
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
        if need_nci_iri:
          w.need_nci_iri_grid = True
          w.nci_rho_cutoff = self._effective_nci_cutoff()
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
      need_nci_iri_grid=need_nci_iri,
      nci_rho_cutoff=self._effective_nci_cutoff(),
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

    nci_flat = payload.get('nci_flat')
    iri_flat = payload.get('iri_flat')
    if (nci_flat is not None) and (iri_flat is not None) and (self._density_img is not None) and (self._density_transform is not None):
      ng_n = [0, 0, 0]
      self._density_img.GetDimensions(ng_n)
      ng_n = tuple(int(n) for n in ng_n)
      nci_raw_flat = payload.get('nci_raw_flat')
      nci_rho_flat = payload.get('nci_rho_flat')
      nci_raw_3d = np.reshape(nci_raw_flat, ng_n, order='F') if (nci_raw_flat is not None) else np.reshape(nci_flat, ng_n, order='F')
      nci_rho_3d = np.reshape(nci_rho_flat, ng_n, order='F') if (nci_rho_flat is not None) else self._density_rho_3d
      cut = self._effective_nci_cutoff()
      if (cut is not None) and (nci_rho_3d is not None):
        nci_3d = np.where(nci_rho_3d > cut, _NCI_SENTINEL, nci_raw_3d)
      else:
        nci_3d = nci_raw_3d.copy()
      iri_3d = np.reshape(iri_flat, ng_n, order='F')

      n_img = vtk.vtkImageData()
      n_img.SetDimensions(*ng_n)
      n_img.SetOrigin(*self._density_img.GetOrigin())
      n_img.SetSpacing(*self._density_img.GetSpacing())
      vtk_n = numpy_support.numpy_to_vtk(np.ascontiguousarray(nci_3d.ravel(order='F'), dtype=np.float64), deep=True, array_type=vtk.VTK_DOUBLE)
      vtk_n.SetName('Values')
      n_img.GetPointData().SetScalars(vtk_n)
      n_tr = vtk.vtkTransform()
      n_tr.DeepCopy(self._density_transform)

      i_img = vtk.vtkImageData()
      i_img.SetDimensions(*ng_n)
      i_img.SetOrigin(*self._density_img.GetOrigin())
      i_img.SetSpacing(*self._density_img.GetSpacing())
      vtk_i = numpy_support.numpy_to_vtk(np.ascontiguousarray(iri_flat, dtype=np.float64), deep=True, array_type=vtk.VTK_DOUBLE)
      vtk_i.SetName('Values')
      i_img.GetPointData().SetScalars(vtk_i)
      i_tr = vtk.vtkTransform()
      i_tr.DeepCopy(self._density_transform)

      self._install_nci_iri_volumes(
        n_img, n_tr, nci_3d, i_img, i_tr, iri_3d,
        nci_raw_3d=nci_raw_3d, nci_rho_3d=nci_rho_3d,
      )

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
    still_missing_nci_iri = self.laplacianBox.isChecked() and (sec_now in ('nci', 'iri')) and (
      (self._nci_img is None) or (self._iri_img is None)
    )
    still_missing = (
      still_missing_lapl
      or still_missing_elf_lol
      or still_missing_nci_iri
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
    sec = sec if (sec in ('lapl', 'elf', 'lol', 'nci', 'iri')) else self._current_secondary_field()
    if (sec == 'elf'):
      return (self._elf_3d, False)
    if (sec == 'lol'):
      return (self._lol_3d, False)
    if (sec == 'nci'):
      return (self._nci_3d, False)
    if (sec == 'iri'):
      return (self._iri_3d, False)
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
    can_sl2 = (not force_disable) and (not self.is_computing()) and (self._box_spec is not None) and bool(self._density_choices)
    self.saveSignLambda2CubeAction.setEnabled(can_sl2)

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
      shift_steps=(main.orbitals.cell_shift_steps if self._is_periodic_grid() else None),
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
      'nci': 'Save NCI (RDG) cube',
      'iri': 'Save IRI cube',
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

  def save_sign_lambda2_cube(self):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None) or (self._box_spec is None) or self.is_computing():
      return
    res_dlg = QFileDialog.getSaveFileName(
      self, u'Save sign(λ₂)ρ cube', '', 'Cube files (*.cube *.cub);;All files (*)'
    )
    try:
      filename, _ = res_dlg
    except ValueError:
      filename = res_dlg
    if (not filename):
      return
    try:
      self.write_sign_lambda2_cube_file(filename)
    except Exception as e:
      self.show_error('Error writing cube file {0}:\n{1}'.format(filename, e))

  def write_sign_lambda2_cube_file(self, filename):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None) or (self._box_spec is None):
      return
    field = self._build_field()
    if (field is None):
      raise RuntimeError('No electron density field available.')
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
      pts = build_grid_points_from_box_spec(self._box_spec)
      sl2_flat = field.evaluate_sign_lambda2_rho(pts)
      vol_w = np.reshape(sl2_flat, self._box_spec['ngrid'], order='F')
      if self._is_periodic_grid() and hasattr(main.orbitals, 'native_volume'):
        vol_w = main.orbitals.native_volume(vol_w)
      vol_w = np.nan_to_num(vol_w, nan=0.0, posinf=0.0, neginf=0.0)
      src_file = getattr(main, 'filename', None) or getattr(main.orbitals, 'file', '')
      field_title = 'sign(lambda2)*rho'
      desc = '{0} [{1}]'.format(field_title, self._field_label) if self._field_label else field_title
      centers = getattr(main.orbitals, 'centers', None) or []
      from pegamoid.fileio import write_cube_file
      write_cube_file(
        filename,
        centers=centers,
        origin=np.array(self._box_spec['r0'], dtype=np.float64),
        step_matrix=np.array(self._box_spec['A'], dtype=np.float64),
        volume=vol_w,
        comment1='File generated by {0} from {1}'.format(__appname__, src_file),
        comment2=desc,
      )
    finally:
      QApplication.restoreOverrideCursor()
    self.setStatus(u'Saved sign(λ₂)ρ cube: {0}'.format(os.path.basename(str(filename))), force=True)

  def write_secondary_cube_file(self, filename, sec_field=None):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None) or (self._box_spec is None):
      return
    sec = sec_field if (sec_field in ('lapl', 'elf', 'lol', 'nci', 'iri')) else self._current_secondary_field()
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
    elif (sec == 'lol'):
      field_title = 'LOL'
    elif (sec == 'nci'):
      field_title = 'NCI (RDG)'
    else:
      field_title = 'IRI'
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
      <p>Computes real-space localization and interaction descriptors (<b>Laplacian</b>, <b>1-RDM ELF</b>, <b>LOL</b>,
      <b>NCI (RDG)</b>, and <b>IRI</b>) and Bader's
      <b>Quantum Theory of Atoms in Molecules (QTAIM)</b> topology of state-specific electron densities ρ(<b>r</b>)
      on demand as elements are enabled, using analytical density, gradient ∇ρ, and Hessian <b>H</b><sub>ρ</sub> evaluations
      (or <i>C</i><sup>2</sup> cubic B-spline interpolation for precomputed density grid files).</p>
      <p><b>Density, Accuracy &amp; Integrated Electrons</b>:<br>
      &nbsp;&nbsp;• <b>Density</b>: Selects among state-specific electron densities in the loaded file (average, spin, difference, and transition densities are excluded). Computed volumes and QTAIM results are cached automatically across electronic states when memory/scratch allow.<br>
      &nbsp;&nbsp;• <b>Accuracy</b>: Adjusts seed density, Newton–Raphson convergence tolerances, RK4 integration step sizes, and IAS mesh resolution (<i>Low</i>, <i>Medium</i>, <i>High</i>, <i>Ultra</i>).<br>
      &nbsp;&nbsp;• <b>Periodic grids</b>: Replicates unit-cell isosurfaces, critical points, folded paths, and zero-flux basin sheets across <i>N<sub>a</sub></i> × <i>N<sub>b</sub></i> × <i>N<sub>c</sub></i> cells using referenced clones, follows unit-cell repetitions and shifts along lattice vectors <b>a</b>, <b>b</b>, <b>c</b> from the main window, and reports the periodic Morse invariant (<i>Morse</i> = 0).<br>
      &nbsp;&nbsp;• <b>Density surface &amp; Basin electrons</b>: Controls the electron density isosurface ρ(<b>r</b>) = ρ<sub>iso</sub> and reports the integrated electron count inside ρ(<b>r</b>) ≥ ρ<sub>iso</sub> and inside the currently selected atomic/NNA basin Ω (both bounded by ρ<sub>iso</sub> and unbounded total <i>N</i>(Ω); <i>N</i>(Ω) is also listed in the critical-point table).</p>
      <p><b>Laplacian, 1-RDM ELF, LOL, NCI &amp; IRI</b> (<b>Alt+PgUp</b>/<b>PgDown</b> to switch, <b>Ctrl+N</b> to toggle):<br>
      &nbsp;&nbsp;• <b>Laplacian (∇²ρ)</b>: Displays ∇²ρ isosurfaces (+, −, or + &amp; −; <b>Ctrl+Shift+PgUp</b>/<b>PgDown</b>) on an inverse log scale. Evaluated analytically by default (or via cubic B-spline on grid files); press <b>Ctrl+Shift+L</b> (or set <code>PEGAMOID_NUMERICAL_LAPLACIAN=1</code>) to toggle numerical finite-difference evaluation.<br>
      &nbsp;&nbsp;• <b>1-RDM ELF</b>: Electron Localization Function evaluated from 1-RDM natural/canonical orbitals and occupations using the Savin / Kohout–Savin Pauli kinetic-energy formulation (exact for single-determinant wavefunctions, and a 1-RDM approximation for multiconfigurational wavefunctions where exact ELF requires the 2-RDM). Bounded in [0, 1] on a linear slider.<br>
      &nbsp;&nbsp;• <b>LOL</b>: Schmider–Becke Localized-Orbital Locator, an exact 1-RDM kinetic-energy descriptor bounded in [0, 1] (0.5 corresponds to the uniform electron gas).<br>
      &nbsp;&nbsp;• <b>NCI (RDG)</b>: Johnson–Yang Non-Covalent Interactions reduced density gradient <i>s</i>(<b>r</b>) = |∇ρ| / (2(3π²)<sup>1/3</sup> ρ<sup>4/3</sup>) (default isovalue 0.5). Available for both analytical wavefunctions and precomputed grid files. The optional <b>ρ max</b> cutoff (default 0.05 a.u.) masks covalent bond cores.<br>
      &nbsp;&nbsp;• <b>IRI</b>: Lu–Chen Interaction Region Indicator IRI(<b>r</b>) = |∇ρ| / ρ<sup>1.1</sup> (default isovalue 1.0), revealing covalent and non-covalent interactions simultaneously on both wavefunctions and grid files.<br>
      &nbsp;&nbsp;• <b>Color by sign(λ₂)ρ</b>: Colors NCI and IRI isosurfaces on a Blue–Green–Red scale (default [−0.05, +0.05] a.u.; blue: λ₂ &lt; 0 attractive H-bonds / covalent bonds; green: ρ ≈ 0 van der Waals; red: λ₂ &gt; 0 steric repulsion / ring strain), or with a flat uniform color when unchecked. Both the active secondary field and sign(λ₂)ρ volumes can be exported via <b>File → Save ... cube...</b>.</p>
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
      <p><b>Camera View</b>:<br>
      &nbsp;&nbsp;• <b>Copy / Paste camera</b> (<b>Ctrl+Shift+C</b> / <b>Ctrl+Shift+V</b>): Copies or applies the exact camera view via the clipboard (interchangeable with the main window and the <code>--camera</code> CLI option).</p>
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
