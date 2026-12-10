################################################################################
# Gaussian Cube volumetric reader and writer for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import numpy as np

from pegamoid.functions import fortran_float
from pegamoid.orbitals import Grid, SourceInfo, maxZ
from pegamoid.fileio.base import (
  D_TO_E_BYTES, to_single_line_ascii,
  BaseVolumeProvider, VolumePayload, ReaderSpec, WriterSpec,
)


def detect_cube(filepath, head_bytes):
  lines = head_bytes.splitlines()
  if (len(lines) < 6):
    return False
  try:
    line3 = lines[2].decode('ascii', errors='replace').split()
    if (len(line3) < 4):
      return False
    int(line3[0])
    for tok in line3[1:4]:
      fortran_float(tok)
    for ax in range(3):
      ax_toks = lines[3 + ax].decode('ascii', errors='replace').split()
      if (len(ax_toks) < 4) or (int(ax_toks[0]) == 0):
        return False
      for tok in ax_toks[1:4]:
        fortran_float(tok)
    return True
  except Exception:
    return False


class CubeVolumeProvider(BaseVolumeProvider):

  random_access = False

  def __init__(self, filepath, header_offset, ngrid, nvol):
    self.filepath = filepath
    self.header_offset = int(header_offset)
    self.ngrid = tuple(int(n) for n in ngrid)
    self.nvol = int(nvol)

  def _read_all(self, interrupt=False):
    total_vals = self.ngrid[0] * self.ngrid[1] * self.ngrid[2] * self.nvol
    chunks = []
    chunk_bytes = 4 * 1024 * 1024
    with open(self.filepath, 'rb') as f:
      f.seek(self.header_offset)
      while True:
        if interrupt:
          return None
        buf = f.read(chunk_bytes)
        if (not buf):
          break
        chunks.append(buf)
    raw = b''.join(chunks)
    try:
      arr = np.fromstring(raw.translate(D_TO_E_BYTES).decode('ascii', errors='ignore'), dtype=np.float64, sep=' ')
    except ValueError:
      arr = None
    if (arr is not None) and (arr.size >= total_vals):
      return arr[:total_vals].reshape(self.ngrid + (self.nvol,))
    toks = raw.split()
    vals = np.array([fortran_float(k) for k in toks[:total_vals]], dtype=np.float64)
    if (vals.size < total_vals):
      vals = np.resize(vals, total_vals)
    return vals.reshape(self.ngrid + (self.nvol,))

  def read_volume(self, index, interrupt=False):
    arr4 = self._read_all(interrupt=interrupt)
    if (arr4 is None):
      return np.empty(self.ngrid, dtype=np.float64)
    return np.ascontiguousarray(arr4[:, :, :, int(index)], dtype=np.float64)

  def read_volumes(self, indices, interrupt=False):
    indices = [int(i) for i in indices]
    if (not indices):
      return []
    arr4 = self._read_all(interrupt=interrupt)
    if (arr4 is None):
      return [np.empty(self.ngrid, dtype=np.float64) for _ in indices]
    return [np.ascontiguousarray(arr4[:, :, :, n], dtype=np.float64) for n in indices]


def read_cube(filepath, target=None):
  with open(filepath, 'rb') as f:
    title1 = str(f.readline().decode('ascii', errors='replace')).strip()
    title2 = str(f.readline().decode('ascii', errors='replace')).strip()
    nums = f.readline().split()
    n_s, x_s, y_s, z_s = nums[0:4]
    num = int(n_s)
    origin = np.array([fortran_float(x_s), fortran_float(y_s), fortran_float(z_s)], dtype=np.float64)
    ncomp = int(nums[4]) if (len(nums) > 4) else 1

    ngrid = []
    step_matrix = np.zeros((3, 3), dtype=np.float64)
    for ax in range(3):
      n_ax, vx, vy, vz = f.readline().split()
      n_i = int(n_ax)
      step_vec = np.array([fortran_float(vx), fortran_float(vy), fortran_float(vz)], dtype=np.float64)
      if (n_i < 0):
        # Negative voxel count in Gaussian cube indicates step vector is in Angstrom
        from pegamoid.orbitals import angstrom
        n_i = abs(n_i)
        step_vec *= angstrom
      ngrid.append(n_i)
      step_matrix[:, ax] = step_vec

    raw_atoms = []
    for i in range(abs(num)):
      q_s, qc_s, x, y, z = str(f.readline().decode('ascii', errors='replace')).split()
      q = min(maxZ, max(0, int(round(fortran_float(q_s)))))
      qc_raw = fortran_float(qc_s)
      raw_atoms.append((i, q, qc_raw, np.array([fortran_float(x), fortran_float(y), fortran_float(z)], dtype=np.float64)))
    has_col2_chg = any(abs(item[2]) > 1e-12 for item in raw_atoms)
    centers = [
      {
        'name': '{0}'.format(idx_a),
        'Z': q,
        'charge': (float(qc_raw) if has_col2_chg else float(q)),
        'xyz': xyz_a,
      }
      for idx_a, q, qc_raw, xyz_a in raw_atoms
    ]

    if (num < 0):
      data = str(f.readline().decode('ascii', errors='replace')).split()
      nMO = int(data[0])
      data = data[1:]
      while (len(data) < nMO):
        data.extend(str(f.readline().decode('ascii', errors='replace')).split())
      volumes = [
        {'label': '{0}: {1}'.format(i, title2), 'ene': 0.0, 'occup': 0.0, 'type': '?', 'sym': 'z'}
        for i in data[:nMO]
      ]
    else:
      nMO = ncomp
      if (ncomp == 1):
        volumes = [{'label': title2, 'ene': 0.0, 'occup': 0.0, 'type': '?', 'sym': 'z'}]
      else:
        volumes = [
          {'label': '{0} (comp. {1})'.format(title2, i + 1), 'ene': 0.0, 'occup': 0.0, 'type': '?', 'sym': 'z'}
          for i in range(ncomp)
        ]

    header_offset = f.tell()

  provider = CubeVolumeProvider(filepath, header_offset, ngrid, nMO)
  src = SourceInfo(filepath=filepath, format_id='cube')
  return Grid(
    centers=centers,
    ngrid=ngrid,
    origin=origin,
    step_matrix=step_matrix,
    volumes=volumes,
    volume_provider=provider,
    title=title1,
    irrep=['z'],
    source=src,
  )


def write_cube_file(filepath, centers, origin, step_matrix, volume, comment1='', comment2=''):
  r0 = np.asarray(origin, dtype=np.float64).reshape(3)
  A = np.asarray(step_matrix, dtype=np.float64).reshape(3, 3)
  vol = np.asarray(volume, dtype=np.float64)
  if (vol.ndim != 3):
    raise ValueError('Cube writer expects a 3D volume array, got shape {0}'.format(vol.shape))
  ngrid = vol.shape
  centers_list = list(centers or ())
  existed = os.path.exists(filepath)

  with open(filepath, 'w') as f:
    f.write(to_single_line_ascii(comment1) + '\n')
    f.write(to_single_line_ascii(comment2) + '\n')
    f.write('{0:5d} {1:11.6f} {2:11.6f} {3:11.6f}\n'.format(
      len(centers_list), float(r0[0]), float(r0[1]), float(r0[2])
    ))
    for i in range(3):
      f.write('{0:5d} {1:11.6f} {2:11.6f} {3:11.6f}\n'.format(
        int(ngrid[i]), float(A[0, i]), float(A[1, i]), float(A[2, i])
      ))
    for c in centers_list:
      z_int = int(c.get('Z', 0))
      q_eff = float(c.get('charge', z_int))
      cx, cy, cz = c['xyz']
      f.write('{0:5d} {1:11.6f} {2:11.6f} {3:11.6f} {4:11.6f}\n'.format(
        z_int, q_eff, float(cx), float(cy), float(cz)
      ))
    nz = int(ngrid[2])
    full_end = (nz // 6) * 6
    full_fmt = ('{:13.5E}' * 6 + '\n').format
    rem_fmt = ('{:13.5E}' * (nz - full_end) + '\n').format if (full_end < nz) else None
    out_chunks = []
    append = out_chunks.append
    for x_plane in vol.tolist():
      for y_row in x_plane:
        for k in range(0, full_end, 6):
          append(full_fmt(*y_row[k:k + 6]))
        if (rem_fmt is not None):
          append(rem_fmt(*y_row[full_end:nz]))
      if (len(out_chunks) >= 4096):
        f.write(''.join(out_chunks))
        out_chunks.clear()
    if out_chunks:
      f.write(''.join(out_chunks))

  if (not existed):
    try:
      os.chmod(filepath, 0o644)
    except OSError:
      pass


def can_write_cube(data, context):
  return bool(context.has_volume)


def write_cube(filepath, payload, **kwargs):
  if (not isinstance(payload, VolumePayload)):
    raise TypeError('Cube writer expects a VolumePayload instance')
  write_cube_file(
    filepath,
    centers=payload.centers,
    origin=payload.origin,
    step_matrix=payload.step_matrix,
    volume=payload.volume,
    comment1=payload.comment1,
    comment2=payload.comment2,
  )


CUBE_READER = ReaderSpec(
  format_id='cube',
  display_name='Gaussian Cube',
  kind='grid',
  detect=detect_cube,
  read=read_cube,
  extensions=('*.cube', '*.cub'),
  priority=60,
)

CUBE_WRITER = WriterSpec(
  format_id='cube',
  display_name='cube',
  menu_text='Save &cube...',
  tooltip='Save current volume in cube format',
  dialog_title='Save cube',
  target_kind='volume',
  can_write=can_write_cube,
  write=write_cube,
  extensions=('*.cube', '*.cub'),
  shortcut='Ctrl+C',
  supports_overwrite=False,
  legacy_action_attr='saveCubeAction',
)
