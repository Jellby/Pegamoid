################################################################################
# Gaussian Cube volumetric reader and writer for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import struct
import numpy as np

from pegamoid.functions import fortran_float
from pegamoid.orbitals import Grid, SourceInfo, angstrom, maxZ
from pegamoid.fileio.base import (
  D_TO_E_BYTES, FormatError, to_single_line_ascii,
  BaseVolumeProvider, VolumePayload, ReaderSpec, WriterSpec,
)

# Axis record payload byte-length (1 int + 3 floats) -> (int_sz, i_code, float_sz, f_code)
_BINARY_CUBE_AXIS_LAYOUTS = {
  32: (8, 'q', 8, 'd'),
  28: (4, 'i', 8, 'd'),
  20: (8, 'q', 4, 'f'),
  16: (4, 'i', 4, 'f'),
}


def _is_text_record(buf):
  for b in buf:
    if ((1 <= b <= 8) or (11 <= b <= 12) or (14 <= b <= 31)):
      return False
  return True


def _detect_binary_cube_header(head_bytes):
  if (not head_bytes) or (len(head_bytes) < 64):
    return None
  n_head = len(head_bytes)
  for endian, marker_sz, m_code in (('<', 4, 'I'), ('<', 8, 'Q'), ('>', 4, 'I'), ('>', 8, 'Q')):
    m_fmt = endian + m_code
    pos = 0
    recs = []
    ok = True
    for k in range(6):
      if (pos + marker_sz > n_head):
        ok = False
        break
      rlen = int(struct.unpack_from(m_fmt, head_bytes, pos)[0])
      if (k < 2):
        if (rlen > 512):
          ok = False
          break
      else:
        if (rlen < 16) or (rlen > 48):
          ok = False
          break
      end_off = pos + marker_sz + rlen
      if (end_off + marker_sz > n_head):
        ok = False
        break
      end_len = int(struct.unpack_from(m_fmt, head_bytes, end_off)[0])
      if (end_len != rlen):
        ok = False
        break
      payload = head_bytes[pos + marker_sz:end_off]
      if (k < 2) and (not _is_text_record(payload)):
        ok = False
        break
      recs.append(payload)
      pos = end_off + marker_sz

    if (not ok) or (len(recs) != 6):
      continue

    ax_len = len(recs[3])
    if (ax_len not in _BINARY_CUBE_AXIS_LAYOUTS) or (len(recs[4]) != ax_len) or (len(recs[5]) != ax_len):
      continue
    int_sz, i_code, float_sz, f_code = _BINARY_CUBE_AXIS_LAYOUTS[ax_len]
    if (len(recs[2]) not in (ax_len, ax_len + int_sz)):
      continue

    try:
      if (len(recs[2]) == ax_len + int_sz):
        num, x0, y0, z0, ncomp = struct.unpack(endian + i_code + '3' + f_code + i_code, recs[2])
      else:
        num, x0, y0, z0 = struct.unpack(endian + i_code + '3' + f_code, recs[2])
        ncomp = 1
      num = int(num)
      ncomp = int(ncomp)
      if (abs(num) > 1000000) or (ncomp < 1) or (ncomp > 100000):
        continue
      if (not np.all(np.isfinite([x0, y0, z0]))):
        continue

      ax_fmt = endian + i_code + '3' + f_code
      step_mat = np.zeros((3, 3), dtype=np.float64)
      ngrid = []
      axes_ok = True
      for ax in range(3):
        n_i, vx, vy, vz = struct.unpack(ax_fmt, recs[3 + ax])
        n_i = int(n_i)
        if (n_i == 0) or (abs(n_i) > 100000) or (not np.all(np.isfinite([vx, vy, vz]))):
          axes_ok = False
          break
        ngrid.append(abs(n_i))
        step_mat[:, ax] = [vx, vy, vz]
      if (not axes_ok):
        continue
      det = float(np.linalg.det(step_mat))
      if (not np.isfinite(det)) or (abs(det) <= 1e-20):
        continue

      if (pos + marker_sz <= n_head):
        rec6_len = int(struct.unpack_from(m_fmt, head_bytes, pos)[0])
        atom_sz = int_sz + 4 * float_sz
        if (abs(num) > 0):
          if (rec6_len not in (atom_sz, abs(num) * atom_sz)):
            continue
        else:
          row_vals = ngrid[2] * ncomp
          if (rec6_len not in (0, row_vals * 8, row_vals * 4)):
            continue
    except Exception:
      continue

    return (endian, marker_sz, m_fmt, int_sz, i_code, float_sz, f_code)
  return None


def _read_fortran_record(f, m_fmt, marker_sz):
  hdr = f.read(marker_sz)
  if (not hdr):
    return None
  if (len(hdr) != marker_sz):
    raise FormatError('Truncated Fortran record header in unformatted cube file')
  nbytes = int(struct.unpack(m_fmt, hdr)[0])
  payload = f.read(nbytes)
  if (len(payload) != nbytes):
    raise FormatError('Truncated Fortran record payload in unformatted cube file')
  ftr = f.read(marker_sz)
  if (len(ftr) != marker_sz) or (int(struct.unpack(m_fmt, ftr)[0]) != nbytes):
    raise FormatError('Mismatched Fortran record trailer in unformatted cube file')
  return payload


def detect_cube(filepath, head_bytes):
  if (_detect_binary_cube_header(head_bytes) is not None):
    return True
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


class BinaryCubeVolumeProvider(BaseVolumeProvider):

  random_access = True

  def __init__(self, filepath, data_offset, ngrid, nvol, marker_sz, m_fmt, val_sz, val_fmt):
    self.filepath = filepath
    self.data_offset = int(data_offset)
    self.ngrid = tuple(int(n) for n in ngrid)
    self.nvol = int(nvol)
    self.marker_sz = int(marker_sz)
    self.m_fmt = str(m_fmt)
    self.val_sz = int(val_sz)
    self.val_fmt = str(val_fmt)

  def _open_rows_buffer(self):
    n1, n2, n3 = self.ngrid
    nrows = n1 * n2
    payload_bytes = n3 * self.nvol * self.val_sz
    rec_stride = 2 * self.marker_sz + payload_bytes
    total_bytes = nrows * rec_stride
    rows = None
    try:
      rows = np.memmap(
        self.filepath, dtype=np.uint8, mode='r',
        offset=self.data_offset, shape=(nrows, rec_stride),
      )
    except OSError:
      with open(self.filepath, 'rb') as f:
        f.seek(self.data_offset)
        raw = f.read(total_bytes)
      if (len(raw) < total_bytes):
        raise FormatError('Truncated volumetric records in unformatted cube file')
      rows = np.frombuffer(raw, dtype=np.uint8).reshape((nrows, rec_stride))

    m_dt = np.dtype(self.m_fmt)
    hdrs = np.ascontiguousarray(rows[:, :self.marker_sz]).view(m_dt).reshape(nrows)
    ftrs = np.ascontiguousarray(rows[:, self.marker_sz + payload_bytes:]).view(m_dt).reshape(nrows)
    if bool(np.any(hdrs != payload_bytes)) or bool(np.any(ftrs != payload_bytes)):
      raise FormatError('Mismatched Fortran record markers in unformatted cube volumetric data')

    arr4 = rows[:, self.marker_sz:self.marker_sz + payload_bytes].view(np.dtype(self.val_fmt)).reshape(
      (n1, n2, n3, self.nvol)
    )
    return (rows, arr4)

  def read_volume(self, index, interrupt=False):
    if interrupt:
      return np.empty(self.ngrid, dtype=np.float64)
    rows, arr4 = self._open_rows_buffer()
    try:
      out = np.array(arr4[:, :, :, int(index)], dtype=np.float64, copy=True, order='C')
    finally:
      del arr4, rows
    return out

  def read_volumes(self, indices, interrupt=False):
    indices = [int(i) for i in indices]
    if (not indices):
      return []
    if interrupt:
      return [np.empty(self.ngrid, dtype=np.float64) for _ in indices]
    rows, arr4 = self._open_rows_buffer()
    try:
      out = []
      for idx in indices:
        if interrupt:
          out.append(np.empty(self.ngrid, dtype=np.float64))
        else:
          out.append(np.array(arr4[:, :, :, idx], dtype=np.float64, copy=True, order='C'))
    finally:
      del arr4, rows
    return out


def _read_binary_cube(filepath, layout):
  endian, marker_sz, m_fmt, int_sz, i_code, float_sz, f_code = layout
  ax_len = int_sz + 3 * float_sz
  ax_fmt = endian + i_code + '3' + f_code
  atom_sz = int_sz + 4 * float_sz
  atom_fmt = endian + i_code + '4' + f_code

  with open(filepath, 'rb') as f:
    rec0 = _read_fortran_record(f, m_fmt, marker_sz)
    rec1 = _read_fortran_record(f, m_fmt, marker_sz)
    rec2 = _read_fortran_record(f, m_fmt, marker_sz)
    if (rec0 is None) or (rec1 is None) or (rec2 is None):
      raise FormatError('Truncated header in unformatted cube file {0}'.format(filepath))

    title1 = rec0.rstrip(b'\x00').decode('ascii', errors='replace').strip()
    title2 = rec1.rstrip(b'\x00').decode('ascii', errors='replace').strip()
    if (len(rec2) == ax_len + int_sz):
      num, x0, y0, z0, ncomp = struct.unpack(endian + i_code + '3' + f_code + i_code, rec2)
    elif (len(rec2) == ax_len):
      num, x0, y0, z0 = struct.unpack(ax_fmt, rec2)
      ncomp = 1
    else:
      raise FormatError('Unexpected origin record length ({0} bytes) in {1}'.format(len(rec2), filepath))
    num = int(num)
    ncomp = int(ncomp)
    origin = np.array([float(x0), float(y0), float(z0)], dtype=np.float64)

    ngrid = []
    step_matrix = np.zeros((3, 3), dtype=np.float64)
    for ax in range(3):
      rec_ax = _read_fortran_record(f, m_fmt, marker_sz)
      if (rec_ax is None) or (len(rec_ax) != ax_len):
        raise FormatError('Invalid grid axis record in unformatted cube file {0}'.format(filepath))
      n_i, vx, vy, vz = struct.unpack(ax_fmt, rec_ax)
      n_i = int(n_i)
      step_vec = np.array([float(vx), float(vy), float(vz)], dtype=np.float64)
      if (n_i < 0):
        n_i = abs(n_i)
        step_vec *= angstrom
      ngrid.append(n_i)
      step_matrix[:, ax] = step_vec

    natoms = abs(num)
    raw_atoms = []
    if (natoms > 0):
      rec_at = _read_fortran_record(f, m_fmt, marker_sz)
      if (rec_at is None):
        raise FormatError('Missing atom coordinates record in unformatted cube file {0}'.format(filepath))
      if (len(rec_at) == natoms * atom_sz):
        for idx_a, (q_raw, qc_raw, ax_x, ax_y, ax_z) in enumerate(struct.iter_unpack(atom_fmt, rec_at)):
          q = min(maxZ, max(0, int(q_raw)))
          raw_atoms.append((idx_a, q, float(qc_raw), np.array([float(ax_x), float(ax_y), float(ax_z)], dtype=np.float64)))
      elif (len(rec_at) == atom_sz):
        q_raw, qc_raw, ax_x, ax_y, ax_z = struct.unpack(atom_fmt, rec_at)
        raw_atoms.append((0, min(maxZ, max(0, int(q_raw))), float(qc_raw), np.array([float(ax_x), float(ax_y), float(ax_z)], dtype=np.float64)))
        for idx_a in range(1, natoms):
          rec_i = _read_fortran_record(f, m_fmt, marker_sz)
          if (rec_i is None) or (len(rec_i) != atom_sz):
            raise FormatError('Truncated per-atom record in unformatted cube file {0}'.format(filepath))
          q_raw, qc_raw, ax_x, ax_y, ax_z = struct.unpack(atom_fmt, rec_i)
          raw_atoms.append((idx_a, min(maxZ, max(0, int(q_raw))), float(qc_raw), np.array([float(ax_x), float(ax_y), float(ax_z)], dtype=np.float64)))
      else:
        raise FormatError('Unexpected atom record size ({0} bytes) in {1}'.format(len(rec_at), filepath))
    else:
      pos_peek = f.tell()
      hdr_peek = f.read(marker_sz)
      if (len(hdr_peek) == marker_sz) and (int(struct.unpack(m_fmt, hdr_peek)[0]) == 0):
        f.read(marker_sz)
      else:
        f.seek(pos_peek)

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
      rec_mo = _read_fortran_record(f, m_fmt, marker_sz)
      if (rec_mo is None) or (len(rec_mo) < int_sz) or ((len(rec_mo) % int_sz) != 0):
        raise FormatError('Invalid MO index record in unformatted cube file {0}'.format(filepath))
      n_ints = len(rec_mo) // int_sz
      ints = struct.unpack('{0}{1}{2}'.format(endian, n_ints, i_code), rec_mo)
      nMO = int(ints[0])
      if (nMO < 1):
        raise FormatError('Invalid MO count ({0}) in unformatted cube file {1}'.format(nMO, filepath))
      if (n_ints == nMO + 1):
        mo_ids = ints[1:]
      elif (n_ints == 1):
        rec_mo2 = _read_fortran_record(f, m_fmt, marker_sz)
        if (rec_mo2 is None) or (len(rec_mo2) != nMO * int_sz):
          raise FormatError('Truncated MO index list in unformatted cube file {0}'.format(filepath))
        mo_ids = struct.unpack('{0}{1}{2}'.format(endian, nMO, i_code), rec_mo2)
      else:
        raise FormatError('Mismatched MO index record length in unformatted cube file {0}'.format(filepath))
      volumes = [
        {'label': '{0}: {1}'.format(m_id, title2), 'ene': 0.0, 'occup': 0.0, 'type': '?', 'sym': 'z'}
        for m_id in mo_ids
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

    data_offset = f.tell()
    hdr0 = f.read(marker_sz)
    if (len(hdr0) != marker_sz):
      raise FormatError('Missing volumetric records in unformatted cube file {0}'.format(filepath))
    row_bytes = int(struct.unpack(m_fmt, hdr0)[0])
    row_vals = int(ngrid[2]) * int(nMO)
    if (row_bytes == row_vals * 8):
      val_sz = 8
      val_fmt = endian + 'f8'
    elif (row_bytes == row_vals * 4):
      val_sz = 4
      val_fmt = endian + 'f4'
    else:
      raise FormatError(
        'Unexpected volumetric record size ({0} bytes for {1} values) in {2}'.format(row_bytes, row_vals, filepath)
      )
    f.seek(0, os.SEEK_END)
    file_size = f.tell()

  expected_data_bytes = int(ngrid[0]) * int(ngrid[1]) * (2 * marker_sz + row_bytes)
  if (file_size < data_offset + expected_data_bytes):
    raise FormatError(
      'Truncated volumetric data in unformatted cube file {0} (got {1} of {2} bytes)'.format(
        filepath, file_size - data_offset, expected_data_bytes
      )
    )

  provider = BinaryCubeVolumeProvider(filepath, data_offset, ngrid, nMO, marker_sz, m_fmt, val_sz, val_fmt)
  cube_details = [('Encoding', 'binary')]
  if title2:
    cube_details.append(('Comment', title2))
  src = SourceInfo(
    filepath=filepath,
    format_id='cube',
    extras={'binary': True, 'file_info': {'details': cube_details}},
  )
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


def read_cube(filepath, target=None):
  with open(filepath, 'rb') as f:
    head = f.read(2048)
  bin_layout = _detect_binary_cube_header(head)
  if (bin_layout is not None):
    return _read_binary_cube(filepath, bin_layout)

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
  cube_details = [('Encoding', 'ASCII')]
  if title2:
    cube_details.append(('Comment', title2))
  src = SourceInfo(filepath=filepath, format_id='cube', extras={'file_info': {'details': cube_details}})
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
