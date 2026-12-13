################################################################################
# Regular grid definitions shared by the GUI and the headless API
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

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
  return [min(int(np.ceil(x / size)) + 1, points) for x in dim]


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
