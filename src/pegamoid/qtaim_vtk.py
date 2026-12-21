################################################################################
# Qt-free VTK 3D geometry builders and offscreen renderer for QTAIM analysis
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import csv
import math
import numpy as np

from pegamoid.analysis import (
  AnalyticalDensityField, SplineGridDensityField, get_accuracy_params, integrate_isosurface_electrons,
  roll_periodic_closed_volume, _ANGSTROM_TO_BOHR, _config, _expand_periodic_targets,
  _field_pbc_info, _fold_ias_surface_pbc, _fold_polyline_pbc, _get_ias_merge_backends,
  _get_qtaim_hot_numba_fns, _run_numpy_slices, _wrap_points_pbc,
)
from pegamoid.compute import trace_analytical_attractors_numba
from pegamoid.vtk_tools import (
  vtk, numpy_support, set_opacity_wrapper, make_image_contour_filter,
  clone_translated_actors, vtkPeriodicGradientNormalsFilter,
)
from pegamoid.render import (
  Appearance, resolve_fonts, make_lights, set_renderer_lights,
  make_panel_actor, compute_periodic_translations, make_box_outline_filter,
  make_box_outline_actor, configure_offscreen_camera, capture_renderer_to_png,
  _image_from_grid, _set_scalars,
)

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
_BASIN_SEAM_WIDTH = 1.5
_PERIODIC_TABLE = None


def _basin_seam_color(rgb):
  """Return a slightly darker (or lighter for dark hues) shade of a basin RGB for seam lines."""
  r = max(0.0, min(1.0, float(rgb[0])))
  g = max(0.0, min(1.0, float(rgb[1])))
  b = max(0.0, min(1.0, float(rgb[2])))
  luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
  if (luma < 0.22):
    mix = 0.36
    scale = 0.92
    return (
      scale * (r + mix * (1.0 - r)),
      scale * (g + mix * (1.0 - g)),
      scale * (b + mix * (1.0 - b)),
    )
  scale = 0.58
  return (r * scale, g * scale, b * scale)


def _basin_seam_opacity(surf_opacity):
  op = float(surf_opacity)
  return 0.0 if (op <= 1e-6) else min(0.95, op + 0.35)


def attractor_basin_color(cp, centers=None):
  """Return the default RGB color tuple (0..1) for a QTAIM attractor basin."""
  global _PERIODIC_TABLE
  if (cp is None):
    return _DENSITY_SURF_COLOR
  tp = cp.get('type')
  if (tp == 'NNA'):
    return _CP_COLORS['NNA']
  if (tp == 'NCP') and (centers is not None):
    a_idx = cp.get('atom_idx')
    if (a_idx is not None):
      try:
        a_i = int(a_idx)
        if (0 <= a_i < len(centers)):
          z_val = int(centers[a_i].get('Z', 0))
          if (z_val >= 1):
            if (_PERIODIC_TABLE is None):
              _PERIODIC_TABLE = vtk.vtkPeriodicTable()
            if (z_val <= _PERIODIC_TABLE.GetNumberOfElements()):
              rgb = [0.0, 0.0, 0.0]
              _PERIODIC_TABLE.GetDefaultRGBTuple(z_val, rgb)
              return (float(rgb[0]), float(rgb[1]), float(rgb[2]))
      except (TypeError, ValueError):
        pass
  return _DENSITY_SURF_COLOR


def build_attractor_color_table(cps, centers=None):
  """Return dict mapping 0-based attractor cp_idx to its default RGB color tuple."""
  out = {}
  for i, cp in enumerate(cps or ()):
    if cp.get('type') in ('NCP', 'NNA'):
      out[int(i)] = attractor_basin_color(cp, centers)
  return out


def _same_basin_color(rgb_a, rgb_b, atol=1e-3):
  return (
    (abs(float(rgb_a[0]) - float(rgb_b[0])) <= atol)
    and (abs(float(rgb_a[1]) - float(rgb_b[1])) <= atol)
    and (abs(float(rgb_a[2]) - float(rgb_b[2])) <= atol)
  )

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
      lines.ImportLegacyFormat(numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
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
    cells.ImportLegacyFormat(id_arr)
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


class _SplitInterrupted(Exception):
  pass


def _split_isosurface_for_attractor(surf_pd, field, cps, target_cp_idx,
                                    grid_att=None, box_spec=None, cached_vert_att=None,
                                    basin_surfaces=None, ias_obb=None, target_ias_obb=None,
                                    rho_3d=None, accuracy='Medium', rough=False,
                                    sheet_query_cache=None, progress_fn=None, interrupt_fn=None):
  try:
    return _split_isosurface_for_attractor_impl(
      surf_pd, field, cps, target_cp_idx,
      grid_att=grid_att, box_spec=box_spec, cached_vert_att=cached_vert_att,
      basin_surfaces=basin_surfaces, ias_obb=ias_obb, target_ias_obb=target_ias_obb,
      rho_3d=rho_3d, accuracy=accuracy, rough=rough,
      sheet_query_cache=sheet_query_cache, progress_fn=progress_fn, interrupt_fn=interrupt_fn,
    )
  except _SplitInterrupted:
    return (None, None, None)


def _collect_mixed_edges(F, inside, mixed_idx, n_pts):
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
  return edge_map, a_in_list, b_out_list


def _assemble_split_triangles(V, N, F, inside, cnt, mixed_idx, edge_map,
                              a_arr=None, b_arr=None, t_star=None):
  if (t_star is not None) and (len(t_star) > 0):
    v_cut = (1.0 - t_star)[:, None] * V[a_arr] + t_star[:, None] * V[b_arr]
    V_all = np.vstack([V, v_cut])
    if (N is not None):
      n_cut_vec = (1.0 - t_star)[:, None] * N[a_arr] + t_star[:, None] * N[b_arr]
      n_len = np.maximum(np.linalg.norm(n_cut_vec, axis=1, keepdims=True), 1e-30)
      N_all = np.vstack([N, n_cut_vec / n_len])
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
  return V_all, N_all, F_in, F_out


def _triangulate_polydata_arrays(surf_pd):
  tri_f = vtk.vtkTriangleFilter()
  _set_vtk_input(tri_f, surf_pd)
  tri_f.Update()
  tpd = tri_f.GetOutput()

  n_pts0 = tpd.GetNumberOfPoints()
  n_tris0 = tpd.GetNumberOfPolys()
  if (n_pts0 == 0) or (n_tris0 == 0):
    return (tpd, None, None, None)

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
  return (tpd, V, N, F)


def _build_cell_cert_query(grid_att, box_spec, rho_3d=None, any_pbc=False, pbc=(False, False, False), ushape=None):
  if (grid_att is None) or (box_spec is None):
    return None
  nx, ny, nz = grid_att.shape
  has_r3d = (rho_3d is not None) and (rho_3d.shape == grid_att.shape)
  _cell_cert_box = [False, None]

  def _get_cell_cert():
    if _cell_cert_box[0]:
      return _cell_cert_box[1]
    _cell_cert_box[0] = True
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
      _cell_cert_box[1] = np.where(c_ok, g000, -1)
    return _cell_cert_box[1]

  def _query_cell_cert(pts):
    cell_cert = _get_cell_cert()
    if (cell_cert is None):
      return np.full(pts.shape[0], -1, dtype=np.int32)
    sc = np.dot(pts - box_spec['r0'][None, :], box_spec['J'].T)
    if any_pbc:
      for d_ax in range(3):
        if pbc[d_ax]:
          sc[:, d_ax] = np.mod(sc[:, d_ax], float(ushape[d_ax]))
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

  return _query_cell_cert


def _make_surface_attractor_tracer(field, cps, att_entries, box_spec=None, grid_att=None,
                                   rho_3d=None, ts_query_fn=None, min_h=0.35, max_h=0.35,
                                   pbc_info=None, query_cell_cert=None, interrupt_fn=None):
  def _check_interrupt():
    if (interrupt_fn is not None) and interrupt_fn():
      raise _SplitInterrupted()

  if (pbc_info is None):
    any_pbc_sp, pbc_sp, _, _, _, ushape_sp, _ = _field_pbc_info(field, box_spec=box_spec)
  else:
    any_pbc_sp, pbc_sp, ushape_sp = pbc_info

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

  has_ga = (grid_att is not None) and (box_spec is not None)
  if (query_cell_cert is None) and has_ga:
    query_cell_cert = _build_cell_cert_query(
      grid_att, box_spec, rho_3d=rho_3d, any_pbc=any_pbc_sp, pbc=pbc_sp, ushape=ushape_sp
    )
  safe_cert_ias = max(0.38, 0.70 * max_h)

  r_trap2 = r_trap * r_trap
  att_xyz_c = np.ascontiguousarray(att_xyz, dtype=np.float64)
  att_norm2_sp = np.sum(att_xyz_c * att_xyz_c, axis=1)[None, :]
  att_ids_c = np.ascontiguousarray(att_global_ids, dtype=np.int32)
  r_trap2_c = np.ascontiguousarray(r_trap2, dtype=np.float64)
  r_core_c = np.ascontiguousarray(r_core, dtype=np.float64)
  hot_sp_fns = _get_qtaim_hot_numba_fns() if isinstance(field, SplineGridDensityField) else None

  def _trace_attractors(pts, max_steps=64):
    _check_interrupt()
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

      def _run_sp_range(s0, s1):
        nb_att(
          pts_in, int(s0), int(s1),
          field.coeffs, r0_c, J_c, fnx, fny, fnz, fpx, fpy, fpz, bool(field._use_log), float(field._eps0),
          att_xyz_c, att_ids_c, r_trap2_c, r_core_c, int(max_steps), out_res
        )

      if (interrupt_fn is not None):
        wave = max(256, max(1, threads) * 128)
        for w0 in range(0, n_p, wave):
          _check_interrupt()
          w1 = min(n_p, w0 + wave)
          nw = w1 - w0
          if (nw <= 256) or (threads <= 1):
            _run_sp_range(w0, w1)
          else:
            blk = max(256, (nw + max(1, threads) - 1) // max(1, threads))
            _run_numpy_slices(nw, threads, lambda s0, s1, _off=w0: _run_sp_range(_off + s0, _off + s1), blk=blk, use_blas=False)
        _check_interrupt()
      elif (n_p <= 256) or (threads <= 1):
        _run_sp_range(0, n_p)
      else:
        blk = max(256, (n_p + max(1, threads) - 1) // max(1, threads))
        _run_numpy_slices(n_p, threads, _run_sp_range, blk=blk, use_blas=False)
      return out_res

    if isinstance(field, AnalyticalDensityField) and (field.occups.size > 0) and (field.active_idx.size > 0):
      nb_att_res = trace_analytical_attractors_numba(
        field.orb, field.active_bf, field.coeffs_nz, field.occups, pts_in,
        att_xyz_c, att_ids_c, r_trap2_c, r_core_c, int(max_steps),
        interrupt_fn=interrupt_fn,
      )
      _check_interrupt()
      if (nb_att_res is not None):
        return nb_att_res

    cur = pts_in.copy()
    res = np.full(n_p, -1, dtype=np.int32)
    act = np.arange(n_p, dtype=np.int32)
    for step_i in range(max_steps):
      _check_interrupt()
      if (act.size == 0):
        break
      d2_mat = np.maximum(0.0, np.sum(cur * cur, axis=1, keepdims=True) + att_norm2_sp - 2.0 * np.dot(cur, att_xyz_c.T))
      bl = np.argmin(d2_mat, axis=1)
      md2 = d2_mat[np.arange(act.size), bl]
      hit = (md2 <= r_trap2[bl])
      done = hit.copy()
      if np.any(hit):
        res[act[hit]] = att_global_ids[bl[hit]]
      if (query_cell_cert is not None) and (step_i >= 20):
        rem_mask = ~done
        if np.any(rem_mask):
          ri_all = np.flatnonzero(rem_mask)
          disp_d = cur[ri_all] - pts_in[act[ri_all]]
          min_disp = max(0.80, 1.35 * min_h)
          far_ok = (np.sum(disp_d * disp_d, axis=1) >= (min_disp * min_disp))
          if np.any(far_ok):
            ci_idx = ri_all[far_ok]
            cc_vals = query_cell_cert(cur[ci_idx])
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

  return _trace_attractors


def _split_isosurface_for_attractor_impl(surf_pd, field, cps, target_cp_idx,
                                         grid_att=None, box_spec=None, cached_vert_att=None,
                                         basin_surfaces=None, ias_obb=None, target_ias_obb=None,
                                         rho_3d=None, accuracy='Medium', rough=False,
                                         sheet_query_cache=None, progress_fn=None, interrupt_fn=None):
  def _check_interrupt():
    if (interrupt_fn is not None) and interrupt_fn():
      raise _SplitInterrupted()

  _check_interrupt()
  tpd, V, N, F = _triangulate_polydata_arrays(surf_pd)
  if (V is None) or (F is None):
    return (None, None, None)
  n_pts0 = V.shape[0]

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
    edge_map, a_in_list, b_out_list = _collect_mixed_edges(F, inside, mixed_idx, n_pts0)
    if a_in_list:
      a_arr = np.array(a_in_list, dtype=np.int32)
      b_arr = np.array(b_out_list, dtype=np.int32)
      fa = f_val[a_arr]
      fb = f_val[b_arr]
      t_star = np.clip((fa - 0.5) / np.maximum(fa - fb, 1e-6), 0.02, 0.98)
    else:
      a_arr = b_arr = t_star = None
    V_all, N_all, F_in, F_out = _assemble_split_triangles(
      V, N, F, inside, cnt, mixed_idx, edge_map, a_arr=a_arr, b_arr=b_arr, t_star=t_star,
    )
    pd_in = _build_polydata_with_normals(V_all, F_in, normals_arr=N_all) if (F_in.shape[0] > 0) else None
    pd_out = _build_polydata_with_normals(V_all, F_out, normals_arr=N_all) if (F_out.shape[0] > 0) else None
    return (pd_in, pd_out, None)

  any_pbc_sp, pbc_sp, _, _, _, ushape_sp, L_sp = _field_pbc_info(field, box_spec=box_spec)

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

  def _make_sheet_dist_query(sheet_list, max_rad, cache_key=None):
    if (not sheet_list):
      return None
    if (sheet_query_cache is not None) and (cache_key is not None) and (cache_key in sheet_query_cache):
      return sheet_query_cache[cache_key]
    _check_interrupt()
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
    s_min = s_V.min(axis=0) - (max_rad + 0.4)
    s_max = s_V.max(axis=0) + (max_rad + 0.4)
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

    if (sheet_query_cache is not None) and (cache_key is not None):
      sheet_query_cache[cache_key] = _q_dist
    return _q_dist

  can_cache_sq = (sheet_query_cache is not None) and bool(basin_surfaces) and (not any_pbc_sp)
  ts_ck = (id(basin_surfaces), t_id, 'ts', round(float(ias_band_rad), 3)) if can_cache_sq else None
  ts_query_fn = _make_sheet_dist_query(t_sheets, ias_band_rad, cache_key=ts_ck)
  other_rad = max(2.0 * float(merge_eps_eff or 0.022), 0.12)
  oth_ck = (id(basin_surfaces), t_id, 'oth', round(float(other_rad), 3)) if (can_cache_sq and is_merged_ias) else None
  other_query_fn = _make_sheet_dist_query(other_merged_sheets, other_rad, cache_key=oth_ck) if is_merged_ias else None

  query_cell_cert = None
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

    query_cell_cert = _build_cell_cert_query(
      grid_att, box_spec, rho_3d=rho_3d, any_pbc=any_pbc_sp, pbc=pbc_sp, ushape=ushape_sp
    )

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

  _trace_attractors = _make_surface_attractor_tracer(
    field, cps, att_entries, box_spec=box_spec, grid_att=grid_att, rho_3d=rho_3d,
    ts_query_fn=ts_query_fn, min_h=min_h, max_h=max_h,
    pbc_info=(any_pbc_sp, pbc_sp, ushape_sp), query_cell_cert=query_cell_cert,
    interrupt_fn=interrupt_fn,
  )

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

  if (progress_fn is not None):
    progress_fn('tracing surface')
  d_ias_v = ts_query_fn(V) if (ts_query_fn is not None) else None
  if (cached_vert_att is not None) and (cached_vert_att.shape[0] == n_pts0):
    vert_att_out = cached_vert_att.astype(np.int32, copy=True)
  else:
    vert_att_out = np.full(n_pts0, -1, dtype=np.int32)

  if has_ga:
    sc0 = np.dot(V - box_spec['r0'][None, :], box_spec['J'].T)
    if any_pbc_sp:
      for d_ax in range(3):
        if pbc_sp[d_ax]:
          sc0[:, d_ax] = np.mod(sc0[:, d_ax], float(ushape_sp[d_ax]))
    gi0 = np.clip(np.rint(sc0[:, 0]).astype(np.int32), 0, nx - 1)
    gj0 = np.clip(np.rint(sc0[:, 1]).astype(np.int32), 0, ny - 1)
    gk0 = np.clip(np.rint(sc0[:, 2]).astype(np.int32), 0, nz - 1)
    att_v = grid_att[gi0, gj0, gk0].astype(np.int32, copy=True)
    known_v = (vert_att_out >= 0)
    if np.any(known_v):
      att_v[known_v] = vert_att_out[known_v]
    din0, _, near_wide0 = _voxel_masks(V)
    if (d_ias_v is not None):
      near_ias0 = (d_ias_v <= max(0.95, 1.75 * max_h, 1.50 * med_edge0))
      din0 = din0 & (~near_ias0)
      near_wide0 = near_wide0 | near_ias0
    att_v[din0 & (~known_v)] = t_id
    amb_mask = (near_wide0 | (att_v == t_id)) & (~din0)
    in_tmp = (att_v == t_id)
    c0 = in_tmp[F[:, 0]].astype(np.int32) + in_tmp[F[:, 1]].astype(np.int32) + in_tmp[F[:, 2]].astype(np.int32)
    touch_t = amb_mask[F[:, 0]] | amb_mask[F[:, 1]] | amb_mask[F[:, 2]] | (c0 == 1) | (c0 == 2)
    amb_mask[F[touch_t].ravel()] = True
    amb_mask &= (~din0)
    need_tr_idx = np.flatnonzero(amb_mask & (~known_v))
    if (need_tr_idx.size > 0):
      traced_v = _trace_attractors(V[need_tr_idx])
      att_v[need_tr_idx] = traced_v
      vert_att_out[need_tr_idx] = traced_v
  else:
    need_tr_idx = np.flatnonzero(vert_att_out < 0)
    if (need_tr_idx.size > 0):
      vert_att_out[need_tr_idx] = _trace_attractors(V[need_tr_idx])
    att_v = vert_att_out.copy()

  att_v, inside = _apply_tail_suppression(V, att_v, d_ias_v)

  # Locally refine straddling Marching-Cubes triangles, multi-attractor thin wedges, and saddle quads
  acc_key = str(accuracy or 'Medium').split()[0]
  target_strad_h = {'Low': 0.26, 'Medium': 0.185, 'High': 0.13, 'Ultra': 0.095}.get(acc_key, 0.185)
  n_sub = {'Low': 2, 'Medium': 3, 'High': 4, 'Ultra': 4}.get(acc_key, 3)
  n_ma_bisect = {'Low': 4, 'Medium': 5, 'High': 6, 'Ultra': 6}.get(acc_key, 5)
  tested_empty_ma_edges = set()
  for sub_i in range(n_sub):
    _check_interrupt()
    if (progress_fn is not None):
      progress_fn('refining boundary {0}/{1}'.format(sub_i + 1, n_sub))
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

  edge_map, a_in_list, b_out_list = _collect_mixed_edges(F, inside, mixed_idx, n_pts)

  n_cut = len(a_in_list)
  a_arr = b_arr = t_star = None
  if (n_cut > 0):
    _check_interrupt()
    if (progress_fn is not None):
      progress_fn('cutting basin boundary')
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

  V_all, N_all, F_in, F_out = _assemble_split_triangles(
    V, N, F, inside, cnt, mixed_idx, edge_map, a_arr=a_arr, b_arr=b_arr, t_star=t_star,
  )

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


def _compute_unanimous_27_grid(grid_att, pbc_sp=(False, False, False), ushape_sp=None):
  nx, ny, nz = grid_att.shape
  if (nx < 3) or (ny < 3) or (nz < 3):
    return np.zeros((nx, ny, nz), dtype=np.bool_)
  ux = int(ushape_sp[0]) if (pbc_sp[0] and (ushape_sp is not None) and (int(ushape_sp[0]) <= nx)) else nx
  uy = int(ushape_sp[1]) if (pbc_sp[1] and (ushape_sp is not None) and (int(ushape_sp[1]) <= ny)) else ny
  uz = int(ushape_sp[2]) if (pbc_sp[2] and (ushape_sp is not None) and (int(ushape_sp[2]) <= nz)) else nz
  if (ux < 3) or (uy < 3) or (uz < 3):
    return np.zeros((nx, ny, nz), dtype=np.bool_)
  core = grid_att[:ux, :uy, :uz]
  same = (core >= 0)
  for ax in range(3):
    if pbc_sp[ax]:
      c_prev = np.roll(core, 1, axis=ax)
      c_next = np.roll(core, -1, axis=ax)
      s_prev = np.roll(same, 1, axis=ax)
      s_next = np.roll(same, -1, axis=ax)
      same = same & s_prev & s_next & (c_prev == core) & (c_next == core)
    else:
      sl_c = [slice(None)] * 3
      sl_p = [slice(None)] * 3
      sl_n = [slice(None)] * 3
      sl_c[ax] = slice(1, -1)
      sl_p[ax] = slice(0, -2)
      sl_n[ax] = slice(2, None)
      nxt = np.zeros_like(same)
      t_c, t_p, t_n = tuple(sl_c), tuple(sl_p), tuple(sl_n)
      nxt[t_c] = same[t_c] & same[t_p] & same[t_n] & (core[t_p] == core[t_c]) & (core[t_n] == core[t_c])
      same = nxt
  if (ux == nx) and (uy == ny) and (uz == nz):
    return same
  out = np.zeros((nx, ny, nz), dtype=np.bool_)
  out[:ux, :uy, :uz] = same
  if (ux < nx):
    out[ux:, :uy, :uz] = out[0:1, :uy, :uz]
  if (uy < ny):
    out[:, uy:, :uz] = out[:, 0:1, :uz]
  if (uz < nz):
    out[:, :, uz:] = out[:, :, 0:1]
  return out


def _assemble_multibasin_triangles(V, N, F, att_v, edge_map, cut_u=None, cut_v=None, t_star=None):
  if (t_star is not None) and (len(t_star) > 0):
    v_cut = (1.0 - t_star)[:, None] * V[cut_u] + t_star[:, None] * V[cut_v]
    V_base = np.vstack([V, v_cut])
    if (N is not None):
      n_cut = (1.0 - t_star)[:, None] * N[cut_u] + t_star[:, None] * N[cut_v]
      n_len = np.maximum(np.linalg.norm(n_cut, axis=1, keepdims=True), 1e-30)
      N_base = np.vstack([N, n_cut / n_len])
    else:
      N_base = None
  else:
    V_base, N_base = V, N

  a0 = att_v[F[:, 0]]
  a1 = att_v[F[:, 1]]
  a2 = att_v[F[:, 2]]
  unif_mask = (a0 == a1) & (a1 == a2)
  mixed_idx = np.flatnonzero(~unif_mask)

  tris_list = []
  att_list = []
  if np.any(unif_mask):
    tris_list.append(F[unif_mask])
    att_list.append(a0[unif_mask].astype(np.int32, copy=False))

  extra_tris = []
  extra_att = []
  extra_V = []
  extra_N = []
  seam_edges = []
  seam_pairs = []
  next_pt = V_base.shape[0]

  for ti in mixed_idx:
    i0, i1, i2 = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
    b0, b1, b2 = int(att_v[i0]), int(att_v[i1]), int(att_v[i2])
    if (b1 == b2) or (b2 == b0) or (b0 == b1):
      if (b1 == b2):
        u, v, w = i0, i1, i2
        ba, bb = b0, b1
      elif (b2 == b0):
        u, v, w = i1, i2, i0
        ba, bb = b1, b2
      else:
        u, v, w = i2, i0, i1
        ba, bb = b2, b0
      c_uv = edge_map[(u, v) if (u < v) else (v, u)]
      c_uw = edge_map[(u, w) if (u < w) else (w, u)]
      extra_tris.append((u, c_uv, c_uw))
      extra_att.append(ba)
      extra_tris.append((c_uv, v, w))
      extra_att.append(bb)
      extra_tris.append((c_uv, w, c_uw))
      extra_att.append(bb)
      seam_edges.append((c_uv, c_uw))
      seam_pairs.append((ba, bb) if (ba < bb) else (bb, ba))
    else:
      c01 = edge_map[(i0, i1) if (i0 < i1) else (i1, i0)]
      c12 = edge_map[(i1, i2) if (i1 < i2) else (i2, i1)]
      c20 = edge_map[(i2, i0) if (i2 < i0) else (i0, i2)]
      p_tri = next_pt
      next_pt += 1
      extra_V.append((V_base[c01] + V_base[c12] + V_base[c20]) / 3.0)
      if (N_base is not None):
        nt = N_base[c01] + N_base[c12] + N_base[c20]
        nl = float(np.linalg.norm(nt))
        if (nl < 1e-12):
          nt = N_base[i0] + N_base[i1] + N_base[i2]
          nl = float(np.linalg.norm(nt))
        extra_N.append(nt / max(nl, 1e-30))
      extra_tris.append((i0, c01, p_tri))
      extra_att.append(b0)
      extra_tris.append((i0, p_tri, c20))
      extra_att.append(b0)
      extra_tris.append((i1, c12, p_tri))
      extra_att.append(b1)
      extra_tris.append((i1, p_tri, c01))
      extra_att.append(b1)
      extra_tris.append((i2, c20, p_tri))
      extra_att.append(b2)
      extra_tris.append((i2, p_tri, c12))
      extra_att.append(b2)
      seam_edges.append((c01, p_tri))
      seam_pairs.append((b0, b1) if (b0 < b1) else (b1, b0))
      seam_edges.append((c12, p_tri))
      seam_pairs.append((b1, b2) if (b1 < b2) else (b2, b1))
      seam_edges.append((c20, p_tri))
      seam_pairs.append((b2, b0) if (b2 < b0) else (b0, b2))

  if extra_V:
    V_all = np.vstack([V_base, np.asarray(extra_V, dtype=np.float64)])
    N_all = np.vstack([N_base, np.asarray(extra_N, dtype=np.float64)]) if (N_base is not None) else None
  else:
    V_all, N_all = V_base, N_base

  if extra_tris:
    tris_list.append(np.array(extra_tris, dtype=np.int32))
    att_list.append(np.array(extra_att, dtype=np.int32))

  if tris_list:
    F_all = np.vstack(tris_list)
    F_att = np.concatenate(att_list)
  else:
    F_all = np.zeros((0, 3), dtype=np.int32)
    F_att = np.zeros(0, dtype=np.int32)

  if seam_edges:
    seam_edge_arr = np.array(seam_edges, dtype=np.int32)
    seam_pair_arr = np.array(seam_pairs, dtype=np.int32)
  else:
    seam_edge_arr = np.zeros((0, 2), dtype=np.int32)
    seam_pair_arr = np.zeros((0, 2), dtype=np.int32)

  return (V_all, N_all, F_all, F_att, seam_edge_arr, seam_pair_arr)


def _partition_isosurface_by_basins(surf_pd, field, cps, grid_att=None, box_spec=None,
                                    cached_vert_att=None, rho_3d=None, accuracy='Medium',
                                    rough=False, progress_fn=None, interrupt_fn=None):
  try:
    return _partition_isosurface_by_basins_impl(
      surf_pd, field, cps, grid_att=grid_att, box_spec=box_spec,
      cached_vert_att=cached_vert_att, rho_3d=rho_3d, accuracy=accuracy,
      rough=rough, progress_fn=progress_fn, interrupt_fn=interrupt_fn,
    )
  except _SplitInterrupted:
    return (None, None)


def _partition_isosurface_by_basins_impl(surf_pd, field, cps, grid_att=None, box_spec=None,
                                         cached_vert_att=None, rho_3d=None, accuracy='Medium',
                                         rough=False, progress_fn=None, interrupt_fn=None):
  def _check_interrupt():
    if (interrupt_fn is not None) and interrupt_fn():
      raise _SplitInterrupted()

  _check_interrupt()
  _, V, N, F = _triangulate_polydata_arrays(surf_pd)
  if (V is None) or (F is None):
    return (None, None)
  n_pts0 = V.shape[0]

  att_entries = [(i, cp['xyz']) for i, cp in enumerate(cps) if cp['type'] in ('NCP', 'NNA')]
  if (not att_entries):
    return (None, None)

  has_ga = (grid_att is not None) and (box_spec is not None)
  any_pbc_sp, pbc_sp, _, _, _, ushape_sp, _ = _field_pbc_info(field, box_spec=box_spec)

  # Fast interactive preview mode: vectorized 8-corner trilinear grid_att weights (zero field evaluations)
  if rough:
    if (not has_ga):
      return (None, None)
    nx, ny, nz = grid_att.shape
    if (nx < 2) or (ny < 2) or (nz < 2):
      return (None, None)
    sc = np.dot(V - box_spec['r0'][None, :], box_spec['J'].T)
    if any_pbc_sp:
      for d_ax in range(3):
        if pbc_sp[d_ax]:
          sc[:, d_ax] = np.mod(sc[:, d_ax], float(ushape_sp[d_ax]))
    x = np.clip(sc[:, 0], 0.0, float(nx - 1))
    y = np.clip(sc[:, 1], 0.0, float(ny - 1))
    z = np.clip(sc[:, 2], 0.0, float(nz - 1))
    i0 = np.minimum(np.floor(x).astype(np.int32), nx - 2)
    j0 = np.minimum(np.floor(y).astype(np.int32), ny - 2)
    k0 = np.minimum(np.floor(z).astype(np.int32), nz - 2)
    tx = x - i0
    ty = y - j0
    tz = z - k0
    wx0, wx1 = 1.0 - tx, tx
    wy0, wy1 = 1.0 - ty, ty
    wz0, wz1 = 1.0 - tz, tz
    G8 = np.stack([
      grid_att[i0,     j0,     k0    ],
      grid_att[i0 + 1, j0,     k0    ],
      grid_att[i0,     j0 + 1, k0    ],
      grid_att[i0 + 1, j0 + 1, k0    ],
      grid_att[i0,     j0,     k0 + 1],
      grid_att[i0 + 1, j0,     k0 + 1],
      grid_att[i0,     j0 + 1, k0 + 1],
      grid_att[i0 + 1, j0 + 1, k0 + 1],
    ], axis=1).astype(np.int32)
    W8 = np.stack([
      wx0 * wy0 * wz0, wx1 * wy0 * wz0,
      wx0 * wy1 * wz0, wx1 * wy1 * wz0,
      wx0 * wy0 * wz1, wx1 * wy0 * wz1,
      wx0 * wy1 * wz1, wx1 * wy1 * wz1,
    ], axis=1)
    W8_eff = np.where(G8 >= 0, W8, 0.0)
    all_same = np.all(G8 == G8[:, :1], axis=1) & (G8[:, 0] >= 0)
    att_v = np.where(all_same, G8[:, 0], -1).astype(np.int32)
    mix_v = np.flatnonzero(~all_same)
    if (mix_v.size > 0):
      gm = G8[mix_v]
      wm = W8_eff[mix_v]
      eq_m = (gm[:, :, None] == gm[:, None, :]) & (gm[:, :, None] >= 0)
      s8 = np.sum(wm[:, None, :] * eq_m, axis=2)
      best_c = np.argmax(s8, axis=1)
      best_w = s8[np.arange(mix_v.size), best_c]
      att_v[mix_v] = np.where(best_w > 0.0, gm[np.arange(mix_v.size), best_c], -1)
    bad_v = np.flatnonzero(att_v < 0)
    if (bad_v.size > 0):
      att_xyz_b = np.array([xyz for _, xyz in att_entries], dtype=np.float64)
      att_ids_b = np.array([i for i, _ in att_entries], dtype=np.int32)
      if any_pbc_sp:
        att_xyz_b, att_ids_b = _expand_periodic_targets(att_xyz_b, att_ids_b, field=field, max_shell=1, box_spec=box_spec)[:2]
      vb = V[bad_v]
      d2 = np.sum((vb[:, None, :] - att_xyz_b[None, :, :]) ** 2, axis=2)
      att_v[bad_v] = att_ids_b[np.argmin(d2, axis=1)]

    a0, a1, a2 = att_v[F[:, 0]], att_v[F[:, 1]], att_v[F[:, 2]]
    mixed_idx = np.flatnonzero((a0 != a1) | (a1 != a2))
    edge_map = {}
    u_list = []
    v_list = []
    for ti in mixed_idx:
      i0_t, i1_t, i2_t = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
      for u, v in ((i0_t, i1_t), (i1_t, i2_t), (i2_t, i0_t)):
        if (att_v[u] != att_v[v]):
          key = (u, v) if (u < v) else (v, u)
          if (key not in edge_map):
            edge_map[key] = n_pts0 + len(u_list)
            u_list.append(key[0])
            v_list.append(key[1])
    if u_list:
      cut_u = np.array(u_list, dtype=np.int32)
      cut_v = np.array(v_list, dtype=np.int32)
      au = att_v[cut_u]
      av = att_v[cut_v]
      w_au_u = np.sum(np.where(G8[cut_u] == au[:, None], W8_eff[cut_u], 0.0), axis=1)
      w_av_u = np.sum(np.where(G8[cut_u] == av[:, None], W8_eff[cut_u], 0.0), axis=1)
      w_au_v = np.sum(np.where(G8[cut_v] == au[:, None], W8_eff[cut_v], 0.0), axis=1)
      w_av_v = np.sum(np.where(G8[cut_v] == av[:, None], W8_eff[cut_v], 0.0), axis=1)
      du = w_au_u - w_av_u
      dv = w_au_v - w_av_v
      t_star = np.clip(du / np.maximum(du - dv, 1e-6), 0.02, 0.98)
    else:
      cut_u = cut_v = t_star = None
    mesh_data = _assemble_multibasin_triangles(V, N, F, att_v, edge_map, cut_u=cut_u, cut_v=cut_v, t_star=t_star)
    return (mesh_data, None)

  # Exact mode: reuse cached_vert_att, trace boundary band, red-green refine mixed triangles, bisect mixed edges
  med_edge0 = float(np.median(np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1))) if (F.shape[0] > 0) else 0.35
  if has_ga:
    step_norms0 = np.linalg.norm(box_spec['A'], axis=0)
    min_h = max(float(np.min(step_norms0)), 1e-3)
    max_h = max(float(np.max(step_norms0)), 1e-3)
  else:
    min_h = med_edge0
    max_h = med_edge0

  _trace_attractors = _make_surface_attractor_tracer(
    field, cps, att_entries, box_spec=box_spec, grid_att=grid_att, rho_3d=rho_3d,
    ts_query_fn=None, min_h=min_h, max_h=max_h,
    pbc_info=(any_pbc_sp, pbc_sp, ushape_sp), interrupt_fn=interrupt_fn,
  )

  if (progress_fn is not None):
    progress_fn('tracing surface')

  if (cached_vert_att is not None) and (cached_vert_att.shape[0] == n_pts0):
    vert_att_out = cached_vert_att.astype(np.int32, copy=True)
  else:
    vert_att_out = np.full(n_pts0, -1, dtype=np.int32)

  if has_ga:
    nx, ny, nz = grid_att.shape
    sc0 = np.dot(V - box_spec['r0'][None, :], box_spec['J'].T)
    if any_pbc_sp:
      for d_ax in range(3):
        if pbc_sp[d_ax]:
          sc0[:, d_ax] = np.mod(sc0[:, d_ax], float(ushape_sp[d_ax]))
    gi0 = np.clip(np.rint(sc0[:, 0]).astype(np.int32), 0, nx - 1)
    gj0 = np.clip(np.rint(sc0[:, 1]).astype(np.int32), 0, ny - 1)
    gk0 = np.clip(np.rint(sc0[:, 2]).astype(np.int32), 0, nz - 1)
    att_v = grid_att[gi0, gj0, gk0].astype(np.int32, copy=True)
    known_v = (vert_att_out >= 0)
    if np.any(known_v):
      att_v[known_v] = vert_att_out[known_v]

    same27 = _compute_unanimous_27_grid(grid_att, pbc_sp=pbc_sp, ushape_sp=ushape_sp)
    if (rho_3d is not None) and (rho_3d.shape == grid_att.shape):
      same27 = same27 & (rho_3d >= 1.2e-2)
    ib = (
      (sc0[:, 0] >= 0.0) & (sc0[:, 0] <= nx - 1.001) &
      (sc0[:, 1] >= 0.0) & (sc0[:, 1] <= ny - 1.001) &
      (sc0[:, 2] >= 0.0) & (sc0[:, 2] <= nz - 1.001)
    )
    i0 = np.clip(np.floor(sc0[:, 0]).astype(np.int32), 0, max(0, nx - 2))
    j0 = np.clip(np.floor(sc0[:, 1]).astype(np.int32), 0, max(0, ny - 2))
    k0 = np.clip(np.floor(sc0[:, 2]).astype(np.int32), 0, max(0, nz - 2))
    deep_int = (
      ib
      & same27[i0, j0, k0] & same27[i0 + 1, j0, k0]
      & same27[i0, j0 + 1, k0] & same27[i0 + 1, j0 + 1, k0]
      & same27[i0, j0, k0 + 1] & same27[i0 + 1, j0, k0 + 1]
      & same27[i0, j0 + 1, k0 + 1] & same27[i0 + 1, j0 + 1, k0 + 1]
    )
    a0_i, a1_i, a2_i = att_v[F[:, 0]], att_v[F[:, 1]], att_v[F[:, 2]]
    mix_t0 = (a0_i != a1_i) | (a1_i != a2_i)
    if np.any(mix_t0):
      deep_int[F[mix_t0].ravel()] = False
    need_tr_idx = np.flatnonzero((~deep_int) & (~known_v))
    if (need_tr_idx.size > 0):
      traced_v = _trace_attractors(V[need_tr_idx])
      att_v[need_tr_idx] = traced_v
      vert_att_out[need_tr_idx] = traced_v

    # Ensure every vertex touching any newly-discovered mixed triangle is also traced
    a0_i, a1_i, a2_i = att_v[F[:, 0]], att_v[F[:, 1]], att_v[F[:, 2]]
    mix_t1 = (a0_i != a1_i) | (a1_i != a2_i)
    if np.any(mix_t1):
      touch_mix = np.zeros(n_pts0, dtype=np.bool_)
      touch_mix[F[mix_t1].ravel()] = True
      extra_idx = np.flatnonzero(touch_mix & (vert_att_out < 0))
      if (extra_idx.size > 0):
        traced_e = _trace_attractors(V[extra_idx])
        att_v[extra_idx] = traced_e
        vert_att_out[extra_idx] = traced_e
  else:
    need_tr_idx = np.flatnonzero(vert_att_out < 0)
    if (need_tr_idx.size > 0):
      vert_att_out[need_tr_idx] = _trace_attractors(V[need_tr_idx])
    att_v = vert_att_out.copy()

  # Adaptive red-green subdivision on all mixed triangles
  acc_key = str(accuracy or 'Medium').split()[0]
  target_strad_h = {'Low': 0.26, 'Medium': 0.185, 'High': 0.13, 'Ultra': 0.095}.get(acc_key, 0.185)
  n_sub = {'Low': 1, 'Medium': 2, 'High': 3, 'Ultra': 3}.get(acc_key, 2)
  for sub_i in range(n_sub):
    _check_interrupt()
    if (progress_fn is not None):
      progress_fn('refining boundaries {0}/{1}'.format(sub_i + 1, n_sub))
    a0_s, a1_s, a2_s = att_v[F[:, 0]], att_v[F[:, 1]], att_v[F[:, 2]]
    is_mixed = (a0_s != a1_s) | (a1_s != a2_s)
    if (not np.any(is_mixed)):
      break
    e01_2 = np.sum((V[F[:, 1]] - V[F[:, 0]]) ** 2, axis=1)
    e12_2 = np.sum((V[F[:, 2]] - V[F[:, 1]]) ** 2, axis=1)
    e20_2 = np.sum((V[F[:, 0]] - V[F[:, 2]]) ** 2, axis=1)
    max_e2_tri = np.maximum(e01_2, np.maximum(e12_2, e20_2))
    band = is_mixed & (max_e2_tri > (target_strad_h * target_strad_h))
    if (not np.any(band)):
      break
    n_prev = V.shape[0]
    V, N, F, edge_parents, _ = _red_green_subdivide_band(V, N, F, band)
    if (V.shape[0] > n_prev):
      att_new = _trace_attractors(V[n_prev:])
      att_v = np.concatenate([att_v, att_new])

  # Cut all remaining mixed edges via vectorized batched bisection
  a0, a1, a2 = att_v[F[:, 0]], att_v[F[:, 1]], att_v[F[:, 2]]
  mixed_idx = np.flatnonzero((a0 != a1) | (a1 != a2))
  n_pts = V.shape[0]
  edge_map = {}
  u_list = []
  v_list = []
  for ti in mixed_idx:
    i0_t, i1_t, i2_t = int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])
    for u, v in ((i0_t, i1_t), (i1_t, i2_t), (i2_t, i0_t)):
      if (att_v[u] != att_v[v]):
        key = (u, v) if (u < v) else (v, u)
        if (key not in edge_map):
          edge_map[key] = n_pts + len(u_list)
          u_list.append(key[0])
          v_list.append(key[1])

  cut_u = cut_v = t_star = None
  if u_list:
    _check_interrupt()
    if (progress_fn is not None):
      progress_fn('cutting basin boundaries')
    cut_u = np.array(u_list, dtype=np.int32)
    cut_v = np.array(v_list, dtype=np.int32)
    va = V[cut_u]
    vb = V[cut_v]
    att_u = att_v[cut_u]
    lo_b = np.zeros(cut_u.size, dtype=np.float64)
    hi_b = np.ones(cut_u.size, dtype=np.float64)
    n_bi_steps = 4 if (acc_key in ('High', 'Ultra')) else 3
    for _ in range(n_bi_steps):
      tm = 0.5 * (lo_b + hi_b)
      pm = (1.0 - tm)[:, None] * va + tm[:, None] * vb
      att_m = _trace_attractors(pm)
      same_u = (att_m == att_u)
      lo_b = np.where(same_u, tm, lo_b)
      hi_b = np.where(same_u, hi_b, tm)
    t_star = np.clip(0.5 * (lo_b + hi_b), 0.001, 0.999)

  mesh_data = _assemble_multibasin_triangles(V, N, F, att_v, edge_map, cut_u=cut_u, cut_v=cut_v, t_star=t_star)
  return (mesh_data, vert_att_out)


def _attach_point_rgb_colors(pd, pt_att, color_map):
  if (pd is None) or (pt_att.shape[0] == 0):
    return pd
  max_id = max(int(np.max(pt_att)), max(color_map.keys()) if color_map else 0)
  lut_u8 = np.empty((max_id + 1, 3), dtype=np.uint8)
  def_u8 = np.array([int(round(max(0.0, min(1.0, c)) * 255.0)) for c in _DENSITY_SURF_COLOR], dtype=np.uint8)
  lut_u8[:] = def_u8
  for cid, rgb in color_map.items():
    if (0 <= int(cid) <= max_id):
      lut_u8[int(cid)] = [int(round(max(0.0, min(1.0, c)) * 255.0)) for c in rgb]
  safe_att = np.where((pt_att >= 0) & (pt_att <= max_id), pt_att, -1)
  rgb_arr = np.where(safe_att[:, None] >= 0, lut_u8[np.maximum(safe_att, 0)], def_u8[None, :])
  vtk_col = numpy_support.numpy_to_vtk(np.ascontiguousarray(rgb_arr, dtype=np.uint8), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
  vtk_col.SetName('BasinColors')
  pd.GetPointData().SetScalars(vtk_col)
  return pd


def _build_colored_basin_polydata(V_all, N_all, F_sub, F_att_sub, color_map):
  if (F_sub is None) or (F_sub.shape[0] == 0):
    return None
  # Duplicate only vertices lying on basin boundaries so each basin patch gets crisp
  # per-vertex RGB colors (PointData direct scalars, avoiding OpenGL CellData TBO issues)
  # while keeping interior vertices shared and normals smooth across seams.
  n_v = V_all.shape[0]
  v_flat = F_sub.ravel().astype(np.int64)
  a_flat = np.repeat(F_att_sub.astype(np.int64), 3)
  keys = (a_flat + 1) * np.int64(n_v) + v_flat
  uniq_keys, inv = np.unique(keys, return_inverse=True)
  uniq_v = (uniq_keys % np.int64(n_v)).astype(np.int32)
  uniq_a = (uniq_keys // np.int64(n_v) - 1).astype(np.int32)
  V_out = V_all[uniq_v]
  N_out = N_all[uniq_v] if (N_all is not None) else None
  F_out = inv.reshape(-1, 3).astype(np.int32)
  pd = _build_polydata_with_normals(V_out, F_out, normals_arr=N_out)
  _attach_point_rgb_colors(pd, uniq_a, color_map)
  return pd


def _build_seam_polydata(V_all, seam_edges, seam_rgbs=None):
  if (seam_edges is None) or (seam_edges.shape[0] == 0):
    return None
  n_seg = seam_edges.shape[0]
  if (seam_rgbs is not None):
    rgb_u8 = np.clip(np.rint(np.asarray(seam_rgbs, dtype=np.float64) * 255.0), 0.0, 255.0).astype(np.int64)
    col_code = (rgb_u8[:, 0] << 16) | (rgb_u8[:, 1] << 8) | rgb_u8[:, 2]
    n_v = V_all.shape[0]
    keys = np.repeat(col_code, 2) * np.int64(n_v) + seam_edges.ravel().astype(np.int64)
    uniq_k, inv = np.unique(keys, return_inverse=True)
    uniq_ids = (uniq_k % np.int64(n_v)).astype(np.int32)
    uniq_c = uniq_k // np.int64(n_v)
    pt_rgb_u8 = np.column_stack([(uniq_c >> 16) & 255, (uniq_c >> 8) & 255, uniq_c & 255]).astype(np.uint8)
  else:
    uniq_ids, inv = np.unique(seam_edges.ravel(), return_inverse=True)
    pt_rgb_u8 = None
  pts_s = np.ascontiguousarray(V_all[uniq_ids], dtype=np.float64)
  edges_c = inv.reshape(-1, 2)
  pd = vtk.vtkPolyData()
  pts = vtk.vtkPoints()
  pts.SetData(numpy_support.numpy_to_vtk(pts_s, deep=True))
  pd.SetPoints(pts)
  lines = vtk.vtkCellArray()
  if hasattr(lines, 'ImportLegacyFormat'):
    conn = np.empty((n_seg, 3), dtype=np.int64)
    conn[:, 0] = 2
    conn[:, 1:] = edges_c
    lines.ImportLegacyFormat(numpy_support.numpy_to_vtkIdTypeArray(conn.ravel(), deep=True))
  else:
    for u, v in edges_c:
      ln = vtk.vtkLine()
      ln.GetPointIds().SetId(0, int(u))
      ln.GetPointIds().SetId(1, int(v))
      lines.InsertNextCell(ln)
  pd.SetLines(lines)
  if (pt_rgb_u8 is not None):
    vtk_col = numpy_support.numpy_to_vtk(np.ascontiguousarray(pt_rgb_u8, dtype=np.uint8), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_col.SetName('SeamColors')
    pd.GetPointData().SetScalars(vtk_col)
  return pd


def _build_basin_colored_surface_polydatas(mesh_data, color_map, highlight_cp_idx=None):
  """Build colored VTK surface and same-color seam PolyData from cached partition mesh_data.

  Returns ``(pd_main, pd_rest, pd_seam_main, pd_seam_rest)``.
  When ``highlight_cp_idx`` is None, ``pd_main`` holds the entire colored surface,
  ``pd_rest`` is None, ``pd_seam_main`` holds all same-color seams, and ``pd_seam_rest`` is None.
  When ``highlight_cp_idx`` is set, ``pd_main``/``pd_seam_main`` hold the selected basin
  (and its touching same-color seams) while ``pd_rest``/``pd_seam_rest`` hold all other basins.
  """
  if (mesh_data is None):
    return (None, None, None, None)
  V_all, N_all, F_all, F_att, seam_edge_idx, seam_pairs = mesh_data
  if (F_all.shape[0] == 0):
    return (None, None, None, None)

  # Keep only seam segments separating two distinct basins with identical RGB colors
  same_col_edges = None
  same_col_pairs = None
  same_col_rgbs = None
  if (seam_edge_idx is not None) and (seam_edge_idx.shape[0] > 0):
    pair_cache = {}
    keep_s = np.zeros(seam_pairs.shape[0], dtype=np.bool_)
    rgb_list = []
    for k in range(seam_pairs.shape[0]):
      pa = int(seam_pairs[k, 0])
      pb = int(seam_pairs[k, 1])
      if (pa == pb):
        continue
      pkey = (pa, pb) if (pa < pb) else (pb, pa)
      s_rgb = pair_cache.get(pkey)
      if (s_rgb is None):
        ca = color_map.get(pa, _DENSITY_SURF_COLOR)
        cb = color_map.get(pb, _DENSITY_SURF_COLOR)
        s_rgb = _basin_seam_color(ca) if _same_basin_color(ca, cb) else False
        pair_cache[pkey] = s_rgb
      if s_rgb:
        keep_s[k] = True
        rgb_list.append(s_rgb)
    if np.any(keep_s):
      same_col_edges = seam_edge_idx[keep_s]
      same_col_pairs = seam_pairs[keep_s]
      same_col_rgbs = np.asarray(rgb_list, dtype=np.float64)

  if (highlight_cp_idx is None):
    pd_main = _build_colored_basin_polydata(V_all, N_all, F_all, F_att, color_map)
    pd_seam_main = _build_seam_polydata(V_all, same_col_edges, seam_rgbs=same_col_rgbs)
    return (pd_main, None, pd_seam_main, None)

  hl = int(highlight_cp_idx)
  in_mask = (F_att == hl)
  out_mask = ~in_mask
  pd_main = _build_colored_basin_polydata(V_all, N_all, F_all[in_mask], F_att[in_mask], color_map) if np.any(in_mask) else None
  pd_rest = _build_colored_basin_polydata(V_all, N_all, F_all[out_mask], F_att[out_mask], color_map) if np.any(out_mask) else None

  pd_seam_main = None
  pd_seam_rest = None
  if (same_col_edges is not None) and (same_col_edges.shape[0] > 0):
    touch_hl = (same_col_pairs[:, 0] == hl) | (same_col_pairs[:, 1] == hl)
    if np.any(touch_hl):
      pd_seam_main = _build_seam_polydata(V_all, same_col_edges[touch_hl], seam_rgbs=same_col_rgbs[touch_hl])
    if np.any(~touch_hl):
      pd_seam_rest = _build_seam_polydata(V_all, same_col_edges[~touch_hl], seam_rgbs=same_col_rgbs[~touch_hl])
  return (pd_main, pd_rest, pd_seam_main, pd_seam_rest)


def _make_colored_surface_actor(pd, opacity):
  m = vtk.vtkPolyDataMapper()
  _set_vtk_input(m, pd)
  m.ScalarVisibilityOn()
  m.SetScalarModeToUsePointData()
  m.SetColorModeToDirectScalars()
  act = vtk.vtkActor()
  act.SetMapper(m)
  _apply_sheet_material(act, (1.0, 1.0, 1.0), opacity)
  return act


def _make_basin_seam_actor(pd_seams, opacity, line_scale=1.0):
  m = vtk.vtkPolyDataMapper()
  _set_vtk_input(m, pd_seams)
  has_sc = (pd_seams is not None) and (pd_seams.GetPointData().GetScalars() is not None)
  if has_sc:
    m.ScalarVisibilityOn()
    m.SetScalarModeToUsePointData()
    m.SetColorModeToDirectScalars()
  else:
    m.ScalarVisibilityOff()
  m.SetResolveCoincidentTopologyToPolygonOffset()
  m.SetRelativeCoincidentTopologyLineOffsetParameters(-2.0, -4.0)
  act = vtk.vtkActor()
  act.SetMapper(m)
  prop = act.GetProperty()
  if has_sc:
    prop.SetColor(1.0, 1.0, 1.0)
  else:
    prop.SetColor(*_basin_seam_color(_DENSITY_SURF_COLOR))
  prop.LightingOff()
  prop.SetLineWidth(max(1.0, _BASIN_SEAM_WIDTH * float(line_scale)))
  set_opacity_wrapper(act, opacity)
  return act



def write_qtaim_csv(filename, cps, basin_electrons=None):
  """Write critical points and attractor basin populations to a CSV file."""
  cps = list(cps or ())
  b_map = basin_electrons or {}
  with open(str(filename), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([
      'Index', 'Label', 'Type', 'Rank', 'Signature', 'Connectivity',
      'X_bohr', 'Y_bohr', 'Z_bohr', 'X_Ang', 'Y_Ang', 'Z_Ang',
      'rho_au', 'grad_norm_au', 'laplacian_au', 'N_Omega_e', 'ellipticity',
      'lambda1_au', 'lambda2_au', 'lambda3_au',
      'bond_path_bohr', 'G_au', 'V_au', 'H_au',
    ])
    for cp_i, cp in enumerate(cps):
      xb, yb, zb = cp['xyz']
      xa, ya, za = cp['xyz'] / _ANGSTROM_TO_BOHR
      ev = cp['evals']
      b_elec = None
      if cp['type'] in ('NCP', 'NNA'):
        if isinstance(b_map, dict):
          b_elec = b_map.get(cp_i)
        elif isinstance(b_map, (list, tuple, np.ndarray)) and (cp_i < len(b_map)):
          b_elec = b_map[cp_i]
      writer.writerow([
        cp['index'], cp['label'], cp['type'], cp['rank'], cp['signature'], cp['connectivity'],
        '{0:.8f}'.format(xb), '{0:.8f}'.format(yb), '{0:.8f}'.format(zb),
        '{0:.8f}'.format(xa), '{0:.8f}'.format(ya), '{0:.8f}'.format(za),
        '{0:.8e}'.format(cp['rho']), '{0:.4e}'.format(cp['grad_norm']),
        '{0:.8e}'.format(cp['laplacian']),
        '' if (b_elec is None) else '{0:.6f}'.format(float(b_elec)),
        '' if (cp.get('ellipticity') is None) else '{0:.6f}'.format(float(cp['ellipticity'])),
        '{0:.8e}'.format(ev[0]), '{0:.8e}'.format(ev[1]), '{0:.8e}'.format(ev[2]),
        '' if (cp.get('path_length') is None) else '{0:.6f}'.format(float(cp['path_length'])),
        '' if (cp.get('G') is None) else '{0:.8e}'.format(float(cp['G'])),
        '' if (cp.get('V') is None) else '{0:.8e}'.format(float(cp['V'])),
        '' if (cp.get('H') is None) else '{0:.8e}'.format(float(cp['H'])),
      ])
  return filename


_ALL_QTAIM_CP_TYPES = ('NCP', 'NNA', 'BCP', 'RCP', 'CCP')
_ALL_QTAIM_PATH_TYPES = ('bond', 'ring', 'cage')


def normalize_qtaim_cp_types(spec):
  """Normalize a CP-type filter (bool, comma-separated string, or iterable) into a tuple."""
  if (spec is None) or (spec is True):
    return _ALL_QTAIM_CP_TYPES
  if (spec is False):
    return ()
  if isinstance(spec, str):
    txt = spec.strip()
    low = txt.lower()
    if (low in ('all', 'true', 'yes', '1')):
      return _ALL_QTAIM_CP_TYPES
    if (low in ('none', 'false', 'no', '0', '')):
      return ()
    tokens = [t.strip().upper() for t in txt.replace('/', ',').split(',') if t.strip()]
  else:
    tokens = []
    for item in spec:
      for sub in str(item).replace('/', ',').split(','):
        if sub.strip():
          tokens.append(sub.strip().upper())
  out = []
  for tok in tokens:
    if (tok in ('NCP', 'ATTRACTOR', 'ATTRACTORS')):
      for tp in ('NCP', 'NNA'):
        if (tp not in out):
          out.append(tp)
    elif (tok in _ALL_QTAIM_CP_TYPES):
      if (tok not in out):
        out.append(tok)
    else:
      raise ValueError('Unknown QTAIM critical point type {0!r} (expected ncp, nna, bcp, rcp, ccp, all, or none)'.format(tok))
  return tuple(out)


def normalize_qtaim_path_types(spec):
  """Normalize a critical-path filter (bool, comma-separated string, or iterable) into a tuple."""
  if (spec is None) or (spec is True):
    return _ALL_QTAIM_PATH_TYPES
  if (spec is False):
    return ()
  if isinstance(spec, str):
    txt = spec.strip()
    low = txt.lower()
    if (low in ('all', 'true', 'yes', '1')):
      return _ALL_QTAIM_PATH_TYPES
    if (low in ('none', 'false', 'no', '0', '')):
      return ()
    tokens = [t.strip().lower() for t in txt.split(',') if t.strip()]
  else:
    tokens = [str(t).strip().lower() for t in spec if str(t).strip()]
  alias = {
    'bond': 'bond', 'bonds': 'bond', 'bp': 'bond', 'bond_paths': 'bond', 'bond-paths': 'bond',
    'ring': 'ring', 'rings': 'ring', 'rp': 'ring', 'ring_paths': 'ring', 'ring-paths': 'ring',
    'cage': 'cage', 'cages': 'cage', 'cp': 'cage', 'cage_paths': 'cage', 'cage-paths': 'cage',
  }
  out = []
  for tok in tokens:
    if (tok not in alias):
      raise ValueError('Unknown QTAIM path type {0!r} (expected bond, ring, cage, all, or none)'.format(tok))
    canon = alias[tok]
    if (canon not in out):
      out.append(canon)
  return tuple(out)


def resolve_qtaim_attractor_index(cps, target):
  """Resolve a 1-based CP index or CP/atom label (e.g. ``10``, ``'C3'``, ``'C3:xz'``, ``'NNA1'``) to 0-based ``cp_idx``."""
  if (target is None):
    return None
  cps = list(cps or ())
  if isinstance(target, (int, np.integer)):
    idx1 = int(target)
    for i, cp in enumerate(cps):
      if (int(cp.get('index', i + 1)) == idx1):
        if (cp['type'] not in ('NCP', 'NNA')):
          raise ValueError('Critical point #{0} ({1}, {2}) is not an attractor (NCP/NNA)'.format(idx1, cp['type'], cp['label']))
        return i
    raise ValueError('Critical point #{0} not found (valid range: 1..{1})'.format(idx1, len(cps)))

  txt = str(target).strip()
  if txt.startswith('#'):
    txt = txt[1:].strip()
  if txt.isdigit():
    return resolve_qtaim_attractor_index(cps, int(txt))

  low = txt.lower()
  # 1) Exact CP label match on attractors
  for i, cp in enumerate(cps):
    if (cp['type'] in ('NCP', 'NNA')) and (str(cp.get('label', '')).lower() == low):
      return i
  # 2) Atom base-name match before symmetry suffix ':' (e.g. 'C3' matches 'C3:E' or 'C3:xz')
  for i, cp in enumerate(cps):
    if (cp['type'] in ('NCP', 'NNA')):
      base = str(cp.get('label', '')).split(':', 1)[0].strip().lower()
      if (base == low):
        return i
  avail = [cp.get('label', '') for cp in cps if cp.get('type') in ('NCP', 'NNA')]
  raise ValueError('Attractor basin {0!r} not found (available attractors: {1})'.format(target, ', '.join(avail) or 'none'))


def make_qtaim_cp_labels_actor(cps, visible_cp_types, bold_font=None, scale=1.0, t_vecs=()):
  vis = set(visible_cp_types or ())
  pts_list = []
  lbl_list = []
  offsets = [np.zeros(3, dtype=np.float64)] + [np.asarray(v, dtype=np.float64) for v in (t_vecs or ())]
  for v_off in offsets:
    for cp in (cps or ()):
      if (cp['type'] in vis):
        pts_list.append(np.asarray(cp['xyz'], dtype=np.float64) + v_off)
        lbl_list.append(str(cp.get('label') or cp['type']))
  if (not pts_list):
    return None
  pd = vtk.vtkPolyData()
  pts = vtk.vtkPoints()
  pts.SetData(numpy_support.numpy_to_vtk(np.asarray(pts_list, dtype=np.float64), deep=True))
  pd.SetPoints(pts)
  sa = vtk.vtkStringArray()
  sa.SetName('cp_labels')
  sa.SetNumberOfValues(len(lbl_list))
  for i, txt in enumerate(lbl_list):
    sa.SetValue(i, txt)
  pd.GetPointData().AddArray(sa)

  lm = vtk.vtkLabeledDataMapper()
  _set_vtk_input(lm, pd)
  lm.SetLabelModeToLabelFieldData()
  lm.SetFieldDataName('cp_labels')
  tp = lm.GetLabelTextProperty()
  tp.SetColor(0.05, 0.05, 0.15)
  if bold_font:
    tp.SetFontFamily(vtk.VTK_FONT_FILE)
    tp.SetFontFile(bold_font)
  else:
    tp.BoldOn()
    tp.ItalicOff()
  tp.SetFontSize(max(6, int(round(11.0 * float(scale)))))
  tp.ShadowOff()
  tp.SetJustificationToCentered()
  tp.SetVerticalJustificationToBottom()
  act = vtk.vtkActor2D()
  act.SetMapper(lm)
  return act


def build_qtaim_gradient_seeds(centers, line_dens, start_rad):
  """Build spherical streamline seed points around each atomic center."""
  seeds = vtk.vtkAppendPolyData()
  for c_item in centers:
    s = vtk.vtkSphereSource()
    s.SetCenter(c_item['xyz'])
    s.SetThetaResolution(int(line_dens))
    s.SetPhiResolution(int(line_dens))
    s.SetRadius(float(start_rad))
    seeds.AddInputConnection(s.GetOutputPort())
  return seeds


def build_qtaim_gradient_actor(img, tr, line_scale=1.0):
  """Build the base VTK gradient streamline actor and stream tracer for a density image."""
  tf = vtk.vtkTransformFilter()
  tf.SetTransform(tr)
  _set_vtk_input(tf, img)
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

  act = vtk.vtkActor()
  act.SetMapper(slm)
  set_opacity_wrapper(act, 0.1)
  act.GetProperty().SetLineWidth(max(1.0, 3.0 * float(line_scale)))
  return act, sl


def make_qtaim_gradient_actor(img, tr, centers, accuracy='Medium', direction='both', line_scale=1.0):
  if (not centers):
    return None
  dir_low = 'both' if (direction is True) else str(direction or 'both').strip().lower()
  if (dir_low in ('false', 'none', '0', '')):
    return None
  dir_map = {
    'both': vtk.vtkStreamTracer.BOTH,
    'down': vtk.vtkStreamTracer.BACKWARD,
    'backward': vtk.vtkStreamTracer.BACKWARD,
    'up': vtk.vtkStreamTracer.FORWARD,
    'forward': vtk.vtkStreamTracer.FORWARD,
  }
  if (dir_low not in dir_map):
    raise ValueError("Invalid gradient direction {0!r} (expected 'both', 'down', 'up', or False)".format(direction))

  params = get_accuracy_params(accuracy)
  line_dens = int(params['grad_line_density'])
  start_rad = float(params['grad_start_radius'])
  init_step = float(params['grad_init_step'])
  max_steps = int(params['grad_max_steps'])

  act, sl = build_qtaim_gradient_actor(img, tr, line_scale=line_scale)
  seeds = build_qtaim_gradient_seeds(centers, line_dens, start_rad)
  sl.SetSourceConnection(seeds.GetOutputPort())
  sl.SetInitialIntegrationStep(init_step)
  sl.SetMaximumNumberOfSteps(max_steps)
  sl.SetIntegrationDirection(dir_map[dir_low])
  sl.Update()
  return act


def render_qtaim_scene(qtaim_raw, rho_3d, grid, centers, filename, field=None, box_spec=None,
                       quad_data=None, accuracy='Medium', cps=True, paths=True, basins=False,
                       clip_basins=True, basin_opacity=0.40, highlight_basin=None,
                       color_by_basin=False, cp_labels=False, glyph_scale=1.0, surface=True,
                       isovalue=0.05, opacity=0.40, gradient=False, appearance=None,
                       size=(800, 600), transparent=False, view='z', rotate=None, zoom=1.0,
                       camera=None, box=None, cells=(1, 1, 1), pbc=(False, False, False),
                       lattice=None, unique_shape=None, panel=False):
  """Render a 3D QTAIM scene offscreen to a PNG file (matching ``QTAIMWindow``)."""
  app = appearance if (appearance is not None) else Appearance()
  fonts = resolve_fonts()
  width, height = int(size[0]), int(size[1])
  scale_px = min(width, height) / 600.0

  vis_cp_types = normalize_qtaim_cp_types(cps)
  vis_paths = normalize_qtaim_path_types(paths)
  cp_list = list((qtaim_raw or {}).get('cps') or ())
  hl_cp_idx = resolve_qtaim_attractor_index(cp_list, highlight_basin) if (highlight_basin is not None) else None
  show_basins = bool(basins) or (hl_cp_idx is not None)
  if isinstance(clip_basins, str):
    c_low = clip_basins.strip().lower()
    if (c_low in ('iso', 'isosurface', 'isodensity', 'true', '1', 'yes')):
      clip_to_iso = True
    elif (c_low in ('box', 'false', '0', 'no', 'none')):
      clip_to_iso = False
    else:
      raise ValueError("Invalid clip_basins={0!r} (expected 'isosurface' or 'box')".format(clip_basins))
  else:
    clip_to_iso = bool(clip_basins)

  vol = np.asarray(rho_3d, dtype=np.float64)
  if (vol.shape != tuple(grid.shape)):
    vol = np.reshape(vol, grid.shape, order='F')
  img, tr = _image_from_grid(vol, grid)
  _set_scalars(img, vol.ravel(order='F'))
  _, t_vecs = compute_periodic_translations(cells, pbc, lattice)

  ren = vtk.vtkRenderer()
  ren.UseDepthPeelingOn()
  ren.SetMaximumNumberOfPeels(20)
  set_renderer_lights(ren, make_lights(app.lights))
  ren.SetBackground(*app.background('?'))
  ren.SetUseFXAA(bool(app.antialias))

  def _add_with_clones(act):
    if (act is None):
      return
    ren.AddActor(act)
    for cl in clone_translated_actors(act, t_vecs):
      ren.AddActor(cl)

  iso_val = float(0.05 if (isovalue is None) else isovalue)
  surf_opac = float(0.40 if (opacity is None) else opacity)
  b_opac = float(0.40 if (basin_opacity is None) else basin_opacity)

  # 1. Critical point ellipsoids and critical paths
  rep_data = build_qtaim_representation_data(
    cp_list,
    visible_cp_types=vis_cp_types,
    bond_paths=(qtaim_raw.get('bond_paths') if ('bond' in vis_paths) else None),
    ring_paths=(qtaim_raw.get('ring_paths') if ('ring' in vis_paths) else None),
    cage_paths=(qtaim_raw.get('cage_paths') if ('cage' in vis_paths) else None),
    basin_surfaces=None,
    glyph_scale=float(glyph_scale),
  )
  for act in make_qtaim_representation_actors(rep_data):
    _add_with_clones(act)

  # 2. Zero-flux IAS basin boundary surfaces (with optional single-basin highlight)
  basin_surfs = qtaim_raw.get('basin_surfaces') if show_basins else None
  if basin_surfs:
    sel_bcps = set(int(x) for x in cp_list[hl_cp_idx].get('connected_cps', ())) if (hl_cp_idx is not None) else set()
    hl_flags = []
    for s in basin_surfs:
      if (hl_cp_idx is None):
        hl_flags.append(False)
      else:
        a_set = frozenset(int(x) for x in s.get('att_indices', ()))
        b_primary = int(s['bcp_idx'])
        b_set = frozenset(int(x) for x in s.get('bcp_indices', (b_primary,)))
        hl_flags.append((hl_cp_idx in a_set) if a_set else bool(b_set & sel_bcps))
    any_hl = any(hl_flags)
    dim_b_opac = max(0.08, 0.45 * b_opac) if any_hl else b_opac
    hl_ias_color = attractor_basin_color(cp_list[hl_cp_idx], centers) if (color_by_basin and (hl_cp_idx is not None)) else _BASIN_HIGHLIGHT_COLOR
    has_grid_rho = (vol is not None) and (box_spec is not None)
    for s, is_hl in zip(basin_surfs, hl_flags):
      r_clip = _ias_clip_scalars(s, vol if has_grid_rho else None, box_spec)
      pd_s = _surface_to_polydata(s['vertices'], s['triangles'], r_clip, normals=s.get('normals'))
      if clip_to_iso:
        clip_f = vtk.vtkClipPolyData()
        _set_vtk_input(clip_f, pd_s)
        clip_f.InsideOutOff()
        clip_f.SetValue(iso_val)
        clip_f.Update()
        pd_s = clip_f.GetOutput()
      if (pd_s is not None) and (pd_s.GetNumberOfPolys() > 0):
        m_b = vtk.vtkPolyDataMapper()
        _set_vtk_input(m_b, pd_s)
        m_b.ScalarVisibilityOff()
        act_b = vtk.vtkActor()
        act_b.SetMapper(m_b)
        if is_hl:
          _apply_sheet_material(act_b, hl_ias_color, min(0.95, b_opac + 0.30))
        else:
          _apply_sheet_material(act_b, _IAS_BASE_COLOR, dim_b_opac)
        _add_with_clones(act_b)

  # 3. Outer electron-density isosurface (or basin-colored / basin-highlighted patches)
  if surface and (surf_opac > 0.0):
    cf = make_image_contour_filter()
    cf.SetInputData(img)
    cf.SetValue(0, iso_val)
    pnf = vtkPeriodicGradientNormalsFilter()
    pnf.SetInputConnection(cf.GetOutputPort())
    pnf.configure(img, pbc, unique_shape)
    tpf = vtk.vtkTransformPolyDataFilter()
    tpf.SetTransform(tr)
    tpf.SetInputConnection(pnf.GetOutputPort())
    nf = vtk.vtkPolyDataNormals()
    nf.SetInputConnection(tpf.GetOutputPort())
    nf.SplittingOff()
    nf.ComputePointNormalsOn()
    nf.Update()
    surf_pd = nf.GetOutput()
    if (surf_pd is not None) and (surf_pd.GetNumberOfPolys() > 0):
      if color_by_basin and (field is not None) and cp_list:
        mesh_data, _ = _partition_isosurface_by_basins(
          surf_pd, field, cp_list,
          grid_att=qtaim_raw.get('grid_att'), box_spec=box_spec,
          rho_3d=vol, accuracy=accuracy, rough=False,
        )
        color_map = build_attractor_color_table(cp_list, centers)
        pd_main, pd_rest, pd_seam_main, pd_seam_rest = _build_basin_colored_surface_polydatas(
          mesh_data, color_map, highlight_cp_idx=hl_cp_idx,
        )
        if (hl_cp_idx is None):
          if (pd_main is not None) and (pd_main.GetNumberOfPolys() > 0):
            _add_with_clones(_make_colored_surface_actor(pd_main, surf_opac))
          if (pd_seam_main is not None) and (pd_seam_main.GetNumberOfLines() > 0):
            _add_with_clones(_make_basin_seam_actor(pd_seam_main, _basin_seam_opacity(surf_opac), line_scale=scale_px))
        else:
          hl_opac = min(0.95, surf_opac + 0.30)
          rest_opac = max(0.08, 0.45 * surf_opac)
          base_seam_opac = _basin_seam_opacity(surf_opac)
          hl_seam_opac = _basin_seam_opacity(hl_opac)
          rest_seam_opac = 0.0 if (base_seam_opac <= 1e-6) else max(0.12, 0.45 * base_seam_opac)
          if (pd_main is not None) and (pd_main.GetNumberOfPolys() > 0):
            _add_with_clones(_make_colored_surface_actor(pd_main, hl_opac))
          if (pd_rest is not None) and (pd_rest.GetNumberOfPolys() > 0):
            _add_with_clones(_make_colored_surface_actor(pd_rest, rest_opac))
          if (pd_seam_main is not None) and (pd_seam_main.GetNumberOfLines() > 0):
            _add_with_clones(_make_basin_seam_actor(pd_seam_main, hl_seam_opac, line_scale=scale_px))
          if (pd_seam_rest is not None) and (pd_seam_rest.GetNumberOfLines() > 0):
            _add_with_clones(_make_basin_seam_actor(pd_seam_rest, rest_seam_opac, line_scale=scale_px))
      elif (hl_cp_idx is not None) and (field is not None):
        ias_obb = None
        target_ias_obb = None
        all_bs = qtaim_raw.get('basin_surfaces')
        if all_bs:
          if any(('att_indices' in s) for s in all_bs):
            t_sheets = [s for s in all_bs if (hl_cp_idx in s.get('att_indices', ()))]
            target_ias_obb = _build_ias_obb_locator(t_sheets) if t_sheets else None
          else:
            ias_obb = _build_ias_obb_locator(all_bs)
            target_ias_obb = ias_obb
        pd_in, pd_out, _ = _split_isosurface_for_attractor(
          surf_pd, field, cp_list, hl_cp_idx,
          grid_att=qtaim_raw.get('grid_att'), box_spec=box_spec,
          basin_surfaces=all_bs, ias_obb=ias_obb, target_ias_obb=target_ias_obb,
          rho_3d=vol, accuracy=accuracy, rough=False,
        )
        if (pd_in is not None) and (pd_in.GetNumberOfPolys() > 0):
          m_in = vtk.vtkPolyDataMapper()
          _set_vtk_input(m_in, pd_in)
          m_in.ScalarVisibilityOff()
          a_in = vtk.vtkActor()
          a_in.SetMapper(m_in)
          _apply_sheet_material(a_in, _BASIN_HIGHLIGHT_COLOR, min(0.95, surf_opac + 0.30))
          _add_with_clones(a_in)
        if (pd_out is not None) and (pd_out.GetNumberOfPolys() > 0):
          m_out = vtk.vtkPolyDataMapper()
          _set_vtk_input(m_out, pd_out)
          m_out.ScalarVisibilityOff()
          a_out = vtk.vtkActor()
          a_out.SetMapper(m_out)
          _apply_sheet_material(a_out, _DENSITY_SURF_COLOR, max(0.08, 0.45 * surf_opac))
          _add_with_clones(a_out)
      else:
        m_s = vtk.vtkPolyDataMapper()
        _set_vtk_input(m_s, surf_pd)
        m_s.ScalarVisibilityOff()
        a_s = vtk.vtkActor()
        a_s.SetMapper(m_s)
        _apply_sheet_material(a_s, _DENSITY_SURF_COLOR, surf_opac)
        _add_with_clones(a_s)

  # 4. Optional gradient stream lines, CP 2D labels, box outline, and text panel
  if gradient and (str(gradient).strip().lower() not in ('false', 'none', '0')):
    g_act = make_qtaim_gradient_actor(img, tr, centers, accuracy=accuracy, direction=gradient, line_scale=scale_px)
    _add_with_clones(g_act)

  if cp_labels and vis_cp_types:
    lbl_act = make_qtaim_cp_labels_actor(cp_list, vis_cp_types, bold_font=fonts[1], scale=scale_px, t_vecs=t_vecs)
    if (lbl_act is not None):
      ren.AddViewProp(lbl_act)

  if (box if (box is not None) else app.box):
    _add_with_clones(make_box_outline_actor(img, tr, line_width=max(1.0, float(scale_px))))

  if panel:
    if (panel is True):
      flbl = str(qtaim_raw.get('field_label') or 'Electron density')
      n_occ = float(qtaim_raw.get('total_electrons') or 0.0)
      if (quad_data is not None):
        n_int = float(integrate_isosurface_electrons(quad_data, 0.0))
        panel_txt = '{0}\nElectrons: {1:.4f} (integrated: {2:.4f})'.format(flbl, n_occ, n_int)
      else:
        panel_txt = '{0}\nElectrons: {1:.4f}'.format(flbl, n_occ)
    else:
      panel_txt = str(panel)
    ren.AddViewProp(make_panel_actor(panel_txt, fonts[2], scale=scale_px))

  # 5. Camera framing (always ensure non-empty scene bounds even when all actors are hidden)
  reset_bounds = None
  if (camera is None) and (ren.GetActors().GetNumberOfItems() == 0):
    to_tmp = make_box_outline_filter(img, tr)
    to_tmp.Update()
    reset_bounds = to_tmp.GetOutput().GetBounds()
  configure_offscreen_camera(
    ren, camera=camera, view=view, rotate=rotate, zoom=zoom,
    orthographic=app.orthographic, reset_bounds=reset_bounds,
  )
  return capture_renderer_to_png(ren, filename, (width, height), transparent=transparent)
