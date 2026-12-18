################################################################################
# Regular grid definitions shared by the GUI and the headless API
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import json
import math
import re
import numpy as np

from pegamoid.functions import isEmpty


# Coordinates (relative to the geometric center) of the centers with basis functions
def _basis_center_xyz(orbitals):
  return np.array([c['xyz'] for c in orbitals.centers if (not isEmpty(c.get('basis', [0])))]) - orbitals.geomcenter


# Transformation (4x4) aligning the box with the principal axes of the molecule
def align_transform(orbitals):
  xyz = _basis_center_xyz(orbitals)
  if (xyz.shape[0] > 1):
    ev, vec = np.linalg.eigh(np.cov(xyz.T))
    vec = vec[:, np.argsort(ev)[::-1]]
    if (np.linalg.det(vec) < 0):
      vec[:, 2] *= -1
  else:
    vec = np.eye(3)
  xyz = np.dot(xyz, vec)
  center = (np.amin(xyz, axis=0) + np.amax(xyz, axis=0)) / 2
  value = np.eye(4)
  value[0:3, 0:3] = vec
  value[0:3, 3] = np.dot(vec, center)
  return value


# Default box size enclosing the molecule with some clearance (bohr), in the
# frame of `transform` (flat or 4x4); returns (size, center)
def default_box(orbitals, transform=None, clearance=4.0):
  vec = np.eye(3) if (transform is None) else np.reshape(transform, (4, 4))[0:3, 0:3]
  xyz = _basis_center_xyz(orbitals)
  xyz = np.dot(xyz, np.linalg.inv(vec).T)
  extent = np.array([np.amin(xyz, axis=0), np.amax(xyz, axis=0)])
  center = (np.amin(xyz, axis=0) + np.amax(xyz, axis=0)) / 2
  center = np.dot(vec, center)
  # To add correct clearance, normalize edges and find angles
  norm = np.linalg.norm(vec, axis=0)
  vec = vec / norm
  ang = np.zeros_like(norm)
  for i in range(len(ang)):
    plane = np.cross(vec[:, (i + 1) % 3], vec[:, (i + 2) % 3])
    plane /= np.linalg.norm(plane)
    ang[i] = abs(np.dot(vec[:, i], plane))
  size = extent[1] - extent[0] + 2 * clearance / ang / norm
  return (np.ceil(size).tolist(), center)


# Number of points along each axis for a box, given the maximum number of points
def box_grid_shape(box_size, points):
  dim = [abs(float(x)) for x in box_size]
  size = max(dim) / (points - 1)
  if (size == 0.0):
    size = 1.0
  return [min(max(1, int(np.ceil(x / size - 1e-12))) + 1, points) for x in dim]


class GridSpec(object):
  """Regular grid: point (i, j, k) is at ``origin + axes @ (i, j, k)``.

  ``axes`` is a 3x3 array whose columns are the step vectors (bohr), and
  ``shape`` the number of points along each axis. Points are ordered with the
  first index running fastest (as in VTK image data).
  """

  def __init__(self, origin, axes, shape):
    self.origin = np.asarray(origin, dtype=np.float64).reshape(3).copy()
    self.axes = np.asarray(axes, dtype=np.float64).reshape(3, 3).copy()
    self.shape = tuple(int(n) for n in shape)
    if (len(self.shape) != 3) or any(n < 1 for n in self.shape):
      raise ValueError('Invalid grid shape {0}'.format(shape))
    self._points_cache = None

  def __repr__(self):
    return 'GridSpec(origin={0}, shape={1})'.format(np.round(self.origin, 6).tolist(), self.shape)

  @property
  def npoints(self):
    return int(np.prod(self.shape))

  @property
  def box_size(self):
    return [float(np.linalg.norm(self.axes[:, d])) * (self.shape[d] - 1) for d in range(3)]

  # Box of size `box_size` (in the frame given by `transform`, relative to
  # `center`) with at most `points` points along each axis, as built by the GUI
  @classmethod
  def from_box(cls, box_size, points, transform=None, center=(0.0, 0.0, 0.0)):
    box_size = [float(x) for x in box_size]
    shape = box_grid_shape(box_size, int(points))
    m = np.eye(4) if (transform is None) else np.array(transform, dtype=np.float64).reshape(4, 4).copy()
    m[0:3, 3] += np.asarray(center, dtype=np.float64)
    lims0 = np.array([-0.5 * x for x in box_size])
    spacing = np.array([b / (n - 1) if (n > 1) else 1.0 for b, n in zip(box_size, shape)])
    origin = np.dot(m[0:3, 0:3], lims0) + m[0:3, 3]
    axes = m[0:3, 0:3] * spacing[np.newaxis, :]
    grid = cls(origin, axes, shape)
    grid.vtk_geometry = (lims0, spacing, m)
    return grid

  # Flat (x, y, z) coordinate arrays, first index running fastest
  def points(self):
    if (self._points_cache is not None):
      return self._points_cache
    n0, n1, n2 = self.shape
    i0 = np.arange(n0, dtype=np.float64)
    i1 = np.arange(n1, dtype=np.float64)
    i2 = np.arange(n2, dtype=np.float64)
    out = []
    for d in range(3):
      v0 = self.origin[d] + self.axes[d, 0] * i0
      v01 = v0[:, np.newaxis] + (self.axes[d, 1] * i1)[np.newaxis, :]
      v3d = v01[:, :, np.newaxis] + (self.axes[d, 2] * i2)[np.newaxis, np.newaxis, :]
      arr = np.ascontiguousarray(v3d.ravel(order='F'), dtype=np.float64)
      out.append(arr)
    pts = (out[0], out[1], out[2])
    if (self.npoints <= 2000000):
      for arr in pts:
        arr.setflags(write=False)
      self._points_cache = pts
    return pts

  # Image-data description for VTK: (origin, spacing, 4x4 matrix) such that the
  # transformed image reproduces this grid
  def vtk_geometry_info(self):
    geom = getattr(self, 'vtk_geometry', None)
    if (geom is not None):
      return geom
    norms = np.linalg.norm(self.axes, axis=0)
    norms[norms == 0.0] = 1.0
    m = np.eye(4)
    m[0:3, 0:3] = self.axes / norms[np.newaxis, :]
    m[0:3, 3] = self.origin
    return (np.zeros(3), norms, m)


def _fmt_grid_float(val):
  f = float(val)
  if (abs(f) < 1e-14):
    f = 0.0
  return '{0:.10g}'.format(f)


def parse_grid(spec):
  """Parse a grid specification (``GridSpec``, string, dict, or 15 numbers) into a ``GridSpec``.

  Accepted string forms:
  - ``origin=ox,oy,oz:ax=v0x,v0y,v0z:ay=v1x,v1y,v1z:az=v2x,v2y,v2z:shape=n0,n1,n2``
    (separators ``:``, ``;`` or whitespace; step vectors ``ax``, ``ay``, ``az`` are in bohr)
  - 15 comma/semicolon/whitespace-separated numbers:
    ``ox,oy,oz, ax0,ax1,ax2, ay0,ay1,ay2, az0,az1,az2, n0,n1,n2``
  - JSON object with ``origin``, ``ax``/``ay``/``az`` (or ``axes`` 3x3), and ``shape``/``ngrid``.
  """
  if (spec is None):
    raise ValueError('Empty grid specification')
  if isinstance(spec, GridSpec):
    origin = np.asarray(spec.origin, dtype=np.float64).reshape(3)
    axes = np.asarray(spec.axes, dtype=np.float64).reshape(3, 3)
    shape = tuple(int(n) for n in spec.shape)
    if (not np.all(np.isfinite(origin))) or (not np.all(np.isfinite(axes))):
      raise ValueError('Grid origin and axes must be finite')
    if (len(shape) != 3) or any(n < 2 for n in shape):
      raise ValueError('Grid shape must have 3 integers >= 2 (got {0})'.format(shape))
    if (abs(float(np.linalg.det(axes))) <= 1e-15):
      raise ValueError('Grid step vectors are singular (coplanar or zero)')
    return GridSpec(origin, axes, shape)

  if isinstance(spec, dict):
    raw = dict(spec)
  elif isinstance(spec, (list, tuple, np.ndarray)):
    vals = [float(x) for x in np.asarray(spec, dtype=np.float64).reshape(-1)]
    if (len(vals) != 15):
      raise ValueError('Grid sequence must have 15 numbers: origin(3), ax(3), ay(3), az(3), shape(3) (got {0})'.format(len(vals)))
    raw = {
      'origin': vals[0:3],
      'ax': vals[3:6],
      'ay': vals[6:9],
      'az': vals[9:12],
      'shape': vals[12:15],
    }
  elif isinstance(spec, str):
    txt = spec.strip()
    if txt.startswith('--grid'):
      txt = txt[len('--grid'):].lstrip()
      if txt.startswith('='):
        txt = txt[1:].lstrip()
    if (len(txt) >= 2) and (txt[0] == txt[-1]) and (txt[0] in ("'", '"')):
      txt = txt[1:-1].strip()
    if (not txt):
      raise ValueError('Empty grid specification')
    if txt.startswith('{'):
      try:
        obj = json.loads(txt)
      except Exception as e:
        raise ValueError('Invalid grid JSON: {0}'.format(e))
      if (not isinstance(obj, dict)):
        raise ValueError('Grid JSON must be an object')
      raw = obj
    elif ('=' in txt):
      raw = {}
      for tok in re.split(r'[:;\s]+', txt):
        if (not tok):
          continue
        if ('=' not in tok):
          raise ValueError('Invalid grid token {0!r} (expected key=value)'.format(tok))
        k, v = tok.split('=', 1)
        raw[k.strip()] = v.strip()
    else:
      parts = [p for p in re.split(r'[,:;\s]+', txt) if p]
      try:
        vals = [float(p) for p in parts]
      except ValueError:
        raise ValueError('Invalid numeric grid specification: {0!r}'.format(spec))
      return parse_grid(vals)
  else:
    raise ValueError('Unsupported grid specification type: {0}'.format(type(spec).__name__))

  def _vec3(val, name):
    if isinstance(val, str):
      parts = [p for p in re.split(r'[,\s]+', val.strip()) if p]
      if (len(parts) != 3):
        raise ValueError('Grid {0} requires 3 numbers (got {1!r})'.format(name, val))
      try:
        arr = np.array([float(p) for p in parts], dtype=np.float64)
      except ValueError:
        raise ValueError('Invalid grid {0}: {1!r}'.format(name, val))
    else:
      try:
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
      except Exception:
        raise ValueError('Invalid grid {0}: {1!r}'.format(name, val))
      if (arr.size != 3):
        raise ValueError('Grid {0} requires 3 numbers (got {1})'.format(name, arr.size))
    if (not np.all(np.isfinite(arr))):
      raise ValueError('Grid {0} must be finite'.format(name))
    return arr

  def _shape3(val):
    if isinstance(val, str):
      parts = [p for p in re.split(r'[,\sxX×]+', val.strip()) if p]
      if (len(parts) != 3):
        raise ValueError('Grid shape requires 3 integers (got {0!r})'.format(val))
      try:
        fvals = [float(p) for p in parts]
      except ValueError:
        raise ValueError('Invalid grid shape: {0!r}'.format(val))
    else:
      try:
        fvals = [float(x) for x in np.asarray(val, dtype=np.float64).reshape(-1)]
      except Exception:
        raise ValueError('Invalid grid shape: {0!r}'.format(val))
      if (len(fvals) != 3):
        raise ValueError('Grid shape requires 3 integers (got {0})'.format(len(fvals)))
    out = []
    for fv in fvals:
      if (not math.isfinite(fv)) or (abs(fv - round(fv)) > 1e-9):
        raise ValueError('Grid shape values must be integers (got {0!r})'.format(val))
      iv = int(round(fv))
      if (iv < 2):
        raise ValueError('Grid shape values must be >= 2 (got {0})'.format(iv))
      out.append(iv)
    return tuple(out)

  origin = None
  ax = ay = az = None
  axes_mat = None
  shape = None

  for k_raw, v in raw.items():
    k = str(k_raw).strip().lower().replace('-', '_')
    if (v is None):
      continue
    if (k in ('origin', 'orig', 'o')):
      origin = _vec3(v, 'origin')
    elif (k in ('ax', 'vx', 'step_x', 'a')):
      ax = _vec3(v, 'ax')
    elif (k in ('ay', 'vy', 'step_y', 'b')):
      ay = _vec3(v, 'ay')
    elif (k in ('az', 'vz', 'step_z', 'c')):
      az = _vec3(v, 'az')
    elif (k in ('axes', 'step', 'step_matrix')):
      if isinstance(v, str):
        parts = [p for p in re.split(r'[,\s]+', v.strip()) if p]
        if (len(parts) != 9):
          raise ValueError('Grid axes requires 9 numbers (got {0})'.format(len(parts)))
        try:
          arr9 = np.array([float(p) for p in parts], dtype=np.float64).reshape(3, 3)
        except ValueError:
          raise ValueError('Invalid grid axes: {0!r}'.format(v))
      else:
        try:
          arr9 = np.asarray(v, dtype=np.float64).reshape(3, 3)
        except Exception:
          raise ValueError('Invalid grid axes: {0!r}'.format(v))
      if (not np.all(np.isfinite(arr9))):
        raise ValueError('Grid axes must be finite')
      axes_mat = arr9
    elif (k in ('shape', 'ngrid', 'dims', 'n', 'points')):
      shape = _shape3(v)
    else:
      raise ValueError('Unknown grid parameter {0!r}'.format(k_raw))

  if (origin is None):
    raise ValueError("Grid specification requires 'origin'")
  if (axes_mat is not None):
    if any(vec is not None for vec in (ax, ay, az)):
      raise ValueError("Grid specification cannot combine 'axes' with 'ax'/'ay'/'az'")
    axes = axes_mat
  else:
    if any(vec is None for vec in (ax, ay, az)):
      raise ValueError("Grid specification requires step vectors 'ax', 'ay', and 'az'")
    axes = np.column_stack([ax, ay, az])
  if (shape is None):
    raise ValueError("Grid specification requires 'shape'")
  if (abs(float(np.linalg.det(axes))) <= 1e-15):
    raise ValueError('Grid step vectors are singular (coplanar or zero)')

  return GridSpec(origin, axes, shape)


def format_grid(grid):
  """Serialize a ``GridSpec`` (or grid dict/string) into a compact CLI-ready string."""
  gs = parse_grid(grid)
  return 'origin={0}:ax={1}:ay={2}:az={3}:shape={4}'.format(
    ','.join(_fmt_grid_float(v) for v in gs.origin),
    ','.join(_fmt_grid_float(v) for v in gs.axes[:, 0]),
    ','.join(_fmt_grid_float(v) for v in gs.axes[:, 1]),
    ','.join(_fmt_grid_float(v) for v in gs.axes[:, 2]),
    ','.join(str(int(n)) for n in gs.shape),
  )


def grid_to_box_transform(grid, geomcenter=(0.0, 0.0, 0.0)):
  """Convert a ``GridSpec`` to GUI ``(box_size, points, transform_16)`` relative to ``geomcenter``.

  Passing the returned values to ``GridSpec.from_box(box_size, points, transform=transform_16,
  center=geomcenter)`` reproduces the exact same world-space grid points ``(origin, axes, shape)``.
  """
  gs = parse_grid(grid)
  ng = [int(n) - 1 for n in gs.shape]
  points = max(int(n) for n in gs.shape)
  det_abs = abs(float(np.linalg.det(gs.axes)))
  f_raw = float(np.cbrt(det_abs))
  f = float('{0:.4g}'.format(f_raw))
  if (f <= 0.0):
    f = f_raw
  box_size = [round(f * g, 10) for g in ng]

  m = np.eye(4, dtype=np.float64)
  for d in range(3):
    m[0:3, d] = gs.axes[:, d] / f
  midpoint = gs.origin + 0.5 * (
    ng[0] * gs.axes[:, 0] + ng[1] * gs.axes[:, 1] + ng[2] * gs.axes[:, 2]
  )
  m[0:3, 3] = midpoint - np.asarray(geomcenter, dtype=np.float64).reshape(3)
  m_int = np.round(m)
  m = np.where(np.abs(m - m_int) < 1e-12, m_int, m)
  m = np.where(m == 0.0, 0.0, m)
  return (box_size, points, m.flatten().tolist())
