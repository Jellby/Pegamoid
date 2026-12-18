################################################################################
# OpenMolcas GRID_IT (.grid, ASCII & binary) and Luscus (.lus) readers
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import re
import struct
from itertools import islice
import numpy as np

from pegamoid.functions import fortran_float
from pegamoid.orbitals import Grid, SourceInfo, angstrom, name_to_Z
from pegamoid.fileio.base import (
  D_TO_E_BYTES, FormatError, find_inporb_offset, BaseVolumeProvider, ReaderSpec,
)

_GRIDNAME_RE = re.compile(r'\s*GridName=\s+(\d+)\s+(\d+)\s+(.+)\s+\((.+)\)\s+(\w)\s*')
_GRIDNAME_NOENE_RE = re.compile(r'\s*GridName=\s+(\d+)\s+(\d+)\s+\((.+)\)\s+(\w)\s*')


def _detect_binary_grid_marker(head_bytes):
  if (not head_bytes) or (len(head_bytes) < 25):
    return None
  for endian, marker_sz, m_code in (('<', 4, 'I'), ('<', 8, 'Q'), ('>', 4, 'I'), ('>', 8, 'Q')):
    need = 4 * marker_sz + 9
    if (len(head_bytes) < need):
      continue
    m_fmt = endian + m_code
    len1 = struct.unpack_from(m_fmt, head_bytes, 0)[0]
    if (len1 != 1) or (head_bytes[marker_sz:marker_sz + 1] != b'a'):
      continue
    end1 = struct.unpack_from(m_fmt, head_bytes, marker_sz + 1)[0]
    if (end1 != 1):
      continue
    off2 = 2 * marker_sz + 1
    len2 = struct.unpack_from(m_fmt, head_bytes, off2)[0]
    if (len2 != 8):
      continue
    end2 = struct.unpack_from(m_fmt, head_bytes, off2 + marker_sz + 8)[0]
    if (end2 != 8):
      continue
    g_val = struct.unpack_from(endian + 'd', head_bytes, off2 + marker_sz)[0]
    if (abs(g_val - 1999.0) < 0.1) or (abs(g_val - 2003.9) < 0.1):
      return (endian, marker_sz, m_fmt, float(g_val))
  return None


def _read_fortran_record(f, m_fmt, marker_sz):
  hdr = f.read(marker_sz)
  if (not hdr):
    return None
  if (len(hdr) != marker_sz):
    raise FormatError('Truncated Fortran record header in binary .grid file')
  nbytes = int(struct.unpack(m_fmt, hdr)[0])
  payload = f.read(nbytes)
  if (len(payload) != nbytes):
    raise FormatError('Truncated Fortran record payload in binary .grid file')
  ftr = f.read(marker_sz)
  if (len(ftr) != marker_sz) or (int(struct.unpack(m_fmt, ftr)[0]) != nbytes):
    raise FormatError('Mismatched Fortran record trailer in binary .grid file')
  return payload


def detect_luscus(filepath, head_bytes):
  lines = head_bytes.splitlines()
  if (len(lines) < 3):
    return False
  try:
    natoms = int(lines[0].decode('ascii', errors='replace').strip())
    if (natoms < 0):
      return False
  except Exception:
    return False
  if (len(lines) > natoms + 2):
    return (lines[natoms + 2].decode('ascii', errors='replace').strip() == '<GRID>')
  try:
    with open(filepath, 'rb') as f:
      f.readline()
      f.readline()
      for _ in range(natoms):
        if (not f.readline()):
          return False
      tag = f.readline().decode('ascii', errors='replace').strip()
      return (tag == '<GRID>')
  except Exception:
    return False


def detect_molcas_grid(filepath, head_bytes):
  if (_detect_binary_grid_marker(head_bytes) is not None):
    return True
  lines = head_bytes.splitlines()
  if (len(lines) < 3):
    return False
  line3 = lines[2].decode('ascii', errors='replace')
  return line3.startswith('Natom=')


class MolcasGridVolumeProvider(BaseVolumeProvider):

  random_access = False

  def __init__(self, filepath, header_offset, ngrid, nvol, bsize, file_indices, cutoff_mask=None):
    self.filepath = filepath
    self.header_offset = int(header_offset)
    self.ngrid = tuple(int(n) for n in ngrid)
    self.nvol = int(nvol)
    self.bsize = int(bsize)
    self.file_indices = [int(i) for i in file_indices]
    self.cutoff_mask = cutoff_mask

  def read_volume(self, index, interrupt=False):
    norb = self.file_indices[int(index)]
    num = int(np.prod(self.ngrid))
    flat = np.zeros(num, dtype=np.float64) if (self.cutoff_mask is not None) else np.empty(num, dtype=np.float64)
    pos = 0
    with open(self.filepath, 'rb') as f:
      f.seek(self.header_offset)
      while (pos < num):
        if interrupt:
          return np.reshape(flat, self.ngrid)
        lb = min(self.bsize, num - pos)
        blk_mask = self.cutoff_mask[pos:pos + lb] if (self.cutoff_mask is not None) else None
        n_read = int(np.count_nonzero(blk_mask)) if (blk_mask is not None) else lb
        for o in range(self.nvol):
          hdr_line = f.readline()
          # Sphere (-1) and Color (-10) blocks in GRID_IT are uncompressed even when CUTOFF is active
          is_unpacked_aux = False
          if (blk_mask is not None):
            toks = hdr_line.split()
            if (len(toks) >= 2) and (toks[1] in (b'-1', b'-10')):
              is_unpacked_aux = True
          cur_n = lb if is_unpacked_aux else n_read
          if (o == norb):
            lines = list(islice(f, cur_n))
            if interrupt:
              return np.reshape(flat, self.ngrid)
            if (cur_n > 0):
              raw_blk = b''.join(lines)
              try:
                vals = np.fromstring(raw_blk.translate(D_TO_E_BYTES).decode('ascii'), dtype=np.float64, sep=' ')
              except ValueError:
                vals = None
              if (vals is None) or (vals.size != cur_n):
                vals = np.array([fortran_float(ln) for ln in lines], dtype=np.float64)
              if (blk_mask is not None) and (not is_unpacked_aux):
                flat[pos:pos + lb][blk_mask] = vals
              else:
                flat[pos:pos + lb] = vals
          else:
            for _ in islice(f, cur_n):
              pass
            if interrupt:
              return np.reshape(flat, self.ngrid)
        pos += lb
    return np.reshape(flat, self.ngrid)

  def read_volumes(self, indices, interrupt=False):
    indices = [int(i) for i in indices]
    if (not indices):
      return []
    norb_to_slots = {}
    for m, n in enumerate(indices):
      norb_to_slots.setdefault(self.file_indices[n], []).append(m)
    num = int(np.prod(self.ngrid))
    if (self.cutoff_mask is not None):
      flats = [np.zeros(num, dtype=np.float64) for _ in indices]
    else:
      flats = [np.empty(num, dtype=np.float64) for _ in indices]
    read_pts = 0
    with open(self.filepath, 'rb') as f:
      f.seek(self.header_offset)
      while (read_pts < num):
        lb = min(self.bsize, num - read_pts)
        blk_mask = self.cutoff_mask[read_pts:read_pts + lb] if (self.cutoff_mask is not None) else None
        n_read = int(np.count_nonzero(blk_mask)) if (blk_mask is not None) else lb
        for o in range(self.nvol):
          if interrupt:
            return [np.reshape(fl, self.ngrid) for fl in flats]
          hdr_line = f.readline()
          is_unpacked_aux = False
          if (blk_mask is not None):
            toks = hdr_line.split()
            if (len(toks) >= 2) and (toks[1] in (b'-1', b'-10')):
              is_unpacked_aux = True
          cur_n = lb if is_unpacked_aux else n_read
          slots = norb_to_slots.get(o)
          if (slots is not None):
            lines = list(islice(f, cur_n))
            if (cur_n > 0):
              raw_blk = b''.join(lines)
              try:
                vals = np.fromstring(raw_blk.translate(D_TO_E_BYTES).decode('ascii'), dtype=np.float64, sep=' ')
              except ValueError:
                vals = None
              if (vals is None) or (vals.size != cur_n):
                vals = np.array([fortran_float(ln) for ln in lines], dtype=np.float64)
              for m in slots:
                if (blk_mask is not None) and (not is_unpacked_aux):
                  flats[m][read_pts:read_pts + lb][blk_mask] = vals
                else:
                  flats[m][read_pts:read_pts + lb] = vals
          else:
            for _ in islice(f, cur_n):
              pass
        read_pts += lb
    return [np.reshape(fl, self.ngrid) for fl in flats]


class BinaryMolcasGridVolumeProvider(BaseVolumeProvider):

  random_access = True

  def __init__(self, filepath, header_offset, ngrid, nvol, bsize, file_indices,
               endian, marker_sz, m_fmt, title_rec_bytes, cutoff_mask=None, aux_unpacked_orbs=()):
    self.filepath = filepath
    self.header_offset = int(header_offset)
    self.ngrid = tuple(int(n) for n in ngrid)
    self.nvol = int(nvol)
    self.bsize = int(bsize)
    self.file_indices = [int(i) for i in file_indices]
    self.endian = str(endian)
    self.marker_sz = int(marker_sz)
    self.m_fmt = str(m_fmt)
    self.title_rec_bytes = int(title_rec_bytes)
    self.cutoff_mask = cutoff_mask
    self.aux_unpacked_orbs = set(int(i) for i in aux_unpacked_orbs)
    self._dtype = np.dtype(self.endian + 'f8')
    self._blocks = self._build_block_table()

  def _build_block_table(self):
    num = int(np.prod(self.ngrid))
    t_total = 2 * self.marker_sz + self.title_rec_bytes
    blocks = []
    pos = 0
    file_off = self.header_offset
    while (pos < num):
      lb = min(self.bsize, num - pos)
      if (self.cutoff_mask is not None):
        blk_mask = self.cutoff_mask[pos:pos + lb]
        n_cut = int(np.count_nonzero(blk_mask))
      else:
        n_cut = lb
      orb_offsets = []
      orb_counts = []
      cur_off = file_off
      for o in range(self.nvol):
        cnt = lb if ((self.cutoff_mask is not None) and (o in self.aux_unpacked_orbs)) else n_cut
        orb_offsets.append(cur_off)
        orb_counts.append(cnt)
        cur_off += t_total + (2 * self.marker_sz + 8 * cnt)
      blocks.append((pos, lb, orb_offsets, orb_counts))
      file_off = cur_off
      pos += lb
    return blocks

  def read_volume(self, index, interrupt=False):
    norb = self.file_indices[int(index)]
    num = int(np.prod(self.ngrid))
    flat = np.zeros(num, dtype=np.float64) if (self.cutoff_mask is not None) else np.empty(num, dtype=np.float64)
    is_aux = (norb in self.aux_unpacked_orbs)
    with open(self.filepath, 'rb') as f:
      for pos, lb, orb_offsets, orb_counts in self._blocks:
        if interrupt:
          return np.reshape(flat, self.ngrid)
        f.seek(orb_offsets[norb])
        t_rec = _read_fortran_record(f, self.m_fmt, self.marker_sz)
        if (t_rec is None):
          raise FormatError('Unexpected end of binary .grid file while reading block title')
        d_rec = _read_fortran_record(f, self.m_fmt, self.marker_sz)
        cnt = orb_counts[norb]
        if (d_rec is None) or (len(d_rec) != 8 * cnt):
          raise FormatError('Unexpected binary .grid data record size (expected {0} bytes)'.format(8 * cnt))
        if (cnt > 0):
          vals = np.frombuffer(d_rec, dtype=self._dtype, count=cnt).astype(np.float64, copy=False)
          if (self.cutoff_mask is not None) and (not is_aux):
            flat[pos:pos + lb][self.cutoff_mask[pos:pos + lb]] = vals
          else:
            flat[pos:pos + lb] = vals
    return np.reshape(flat, self.ngrid)


class LuscusVolumeProvider(BaseVolumeProvider):

  random_access = True

  def __init__(self, filepath, header_offset, ngrid, nvol, bsize, file_indices):
    self.filepath = filepath
    self.header_offset = int(header_offset)
    self.ngrid = tuple(int(n) for n in ngrid)
    self.nvol = int(nvol)
    self.bsize = int(bsize)
    self.file_indices = [int(i) for i in file_indices]

  def read_volume(self, index, interrupt=False):
    norb = self.file_indices[int(index)]
    num = int(np.prod(self.ngrid))
    flat = np.empty(num, dtype=np.float64)
    item_sz = struct.calcsize('d')
    pos = 0
    with open(self.filepath, 'rb') as f:
      f.seek(self.header_offset)
      while (pos < num):
        if interrupt:
          return np.reshape(flat, self.ngrid)
        lb = min(self.bsize, num - pos)
        lbb = lb * item_sz
        if (norb > 0):
          f.seek(norb * lbb, 1)
        buf = f.read(lbb)
        flat[pos:pos + lb] = np.frombuffer(buf, dtype='d', count=lb)
        rem_orbs = self.nvol - norb - 1
        if (rem_orbs > 0):
          f.seek(rem_orbs * lbb, 1)
        pos += lb
    return np.reshape(flat, self.ngrid)


def _edge_vectors_to_step_matrix(edge_matrix, ngrid):
  scales = np.array([1.0 / float(max(1, int(n) - 1)) for n in ngrid], dtype=np.float64)
  return np.asarray(edge_matrix, dtype=np.float64) * scales[np.newaxis, :]


def _parse_gridname_entry(name, idx):
  match = _GRIDNAME_RE.match(name)
  if match:
    return {
      'ene': fortran_float(match.group(3)),
      'occup': fortran_float(match.group(4)),
      'type': match.group(5).upper(),
      'sym': match.group(1),
      'num': int(match.group(2)),
      'idx': idx,
    }
  match_noene = _GRIDNAME_NOENE_RE.match(name)
  if match_noene:
    return {
      'ene': 0.0,
      'occup': fortran_float(match_noene.group(3)),
      'type': match_noene.group(4).upper(),
      'sym': match_noene.group(1),
      'num': int(match_noene.group(2)),
      'idx': idx,
    }
  parts = name.split()
  lbl_str = ' '.join(parts[1:]) if (len(parts) > 1) else name.strip()
  return {
    'label': lbl_str, 'ene': -np.inf, 'occup': 0.0,
    'type': '?', 'sym': 'z', 'num': 0, 'idx': idx,
  }


def _reconstruct_cutoff_mask(atom_coords, origin, edges, ngrid, cutoff_val, expected_np):
  ie1 = max(int(ngrid[0]) - 1, 1)
  ie2 = max(int(ngrid[1]) - 1, 1)
  ie3 = max(int(ngrid[2]) - 1, 1)
  g1 = np.arange(int(ngrid[0]), dtype=np.float64) / float(ie1)
  g2 = np.arange(int(ngrid[1]), dtype=np.float64) / float(ie2)
  g3 = np.arange(int(ngrid[2]), dtype=np.float64) / float(ie3)
  pp = (
    origin[np.newaxis, np.newaxis, np.newaxis, :]
    + g1[:, np.newaxis, np.newaxis, np.newaxis] * edges[:, 0][np.newaxis, np.newaxis, np.newaxis, :]
    + g2[np.newaxis, :, np.newaxis, np.newaxis] * edges[:, 1][np.newaxis, np.newaxis, np.newaxis, :]
    + g3[np.newaxis, np.newaxis, :, np.newaxis] * edges[:, 2][np.newaxis, np.newaxis, np.newaxis, :]
  ).reshape(-1, 3)
  keep = np.zeros(pp.shape[0], dtype=bool)
  for c_xyz in atom_coords:
    keep |= np.all(np.abs(pp - c_xyz[np.newaxis, :]) < float(cutoff_val), axis=1)
  if (expected_np is not None) and (int(np.count_nonzero(keep)) != int(expected_np)):
    raise FormatError(
      'Could not reconstruct GRID_IT CUTOFF mask (got {0} points, header N_P={1})'.format(
        int(np.count_nonzero(keep)), int(expected_np)
      )
    )
  return keep


def _read_binary_molcas_grid(filepath, marker_info):
  endian, marker_sz, m_fmt, g_val = marker_info
  if (abs(g_val - 2003.9) < 0.1):
    raise FormatError('Packed binary OpenMolcas .grid (v2003.9) is not supported; re-run GRID_IT without PACK')

  with open(filepath, 'rb') as f:
    _read_fortran_record(f, m_fmt, marker_sz) # 'a'
    _read_fortran_record(f, m_fmt, marker_sz) # 1999.0
    rec_title = _read_fortran_record(f, m_fmt, marker_sz)
    title = rec_title.decode('ascii', errors='replace').strip() if (rec_title is not None) else ''

    rec_natom = _read_fortran_record(f, m_fmt, marker_sz)
    if (rec_natom is None):
      raise FormatError('Missing Natom record in binary .grid file')
    natom_decl = int(rec_natom.decode('ascii', errors='replace').split()[1])

    centers = []
    atom_coords = []
    pending_rec = None
    while True:
      rec = _read_fortran_record(f, m_fmt, marker_sz)
      if (rec is None):
        raise FormatError('Unexpected end of binary .grid header')
      txt = rec.decode('ascii', errors='replace').strip()
      if txt.startswith('VERSION='):
        pending_rec = txt
        break
      toks = txt.split()
      if (len(toks) >= 4):
        lbl, x, y, z = toks[0], toks[1], toks[2], toks[3]
        xyz = np.array([fortran_float(x), fortran_float(y), fortran_float(z)], dtype=np.float64)
        atom_coords.append(xyz)
        if ('ori' not in lbl.lower()) and (len(centers) < natom_decl or natom_decl == 0):
          z_val = name_to_Z(lbl)
          centers.append({'name': lbl, 'Z': z_val, 'charge': float(z_val), 'xyz': xyz})

    hdr_kv = {}
    while True:
      if (pending_rec is not None):
        txt = pending_rec
        pending_rec = None
      else:
        rec = _read_fortran_record(f, m_fmt, marker_sz)
        if (rec is None):
          raise FormatError('Unexpected end of binary .grid metadata header')
        txt = rec.decode('ascii', errors='replace').strip()
      if ('=' not in txt):
        raise FormatError('Unexpected header record in binary .grid file: {0}'.format(txt))
      k_raw, v_raw = txt.split('=', 1)
      key = k_raw.strip()
      hdr_kv[key] = v_raw.strip()
      if (key == 'Axis_3'):
        break

    nMO = int(hdr_kv['N_of_Grids'])
    bsize = int(hdr_kv['Block_Size'])
    is_cutoff = (int(hdr_kv.get('Is_cutoff', '0')) != 0)
    cutoff_val = fortran_float(hdr_kv.get('CutOff', '0.0'))
    expected_np = int(hdr_kv['N_P']) if ('N_P' in hdr_kv) else None
    ngrid = [int(x) + 1 for x in hdr_kv['Net'].split()]
    origin = np.array([fortran_float(x) for x in hdr_kv['Origin'].split()], dtype=np.float64)
    edges = np.zeros((3, 3), dtype=np.float64)
    for ax, ax_key in enumerate(('Axis_1', 'Axis_2', 'Axis_3')):
      edges[:, ax] = [fortran_float(x) for x in hdr_kv[ax_key].split()]
    step_matrix = _edge_vectors_to_step_matrix(edges, ngrid)

    volumes = []
    irrep = []
    aux_unpacked_orbs = []
    for i in range(nMO):
      rec = _read_fortran_record(f, m_fmt, marker_sz)
      if (rec is None):
        raise FormatError('Missing GridName record in binary .grid file')
      name = rec.decode('ascii', errors='replace')
      entry = _parse_gridname_entry(name, i)
      if (entry.get('label') in ('Sphere', '0 Color', 'Color')):
        aux_unpacked_orbs.append(i)
      volumes.append(entry)
      if (entry['sym'] not in irrep):
        irrep.append(entry['sym'])

    volumes.sort(key=lambda x: (x['sym'], x['num']))
    header_offset = f.tell()

    # Measure exact character length of the first block's Title record (nominally 12 bytes)
    first_hdr = f.read(marker_sz)
    title_rec_bytes = int(struct.unpack(m_fmt, first_hdr)[0]) if (len(first_hdr) == marker_sz) else 12

  cutoff_mask = None
  if is_cutoff:
    cutoff_mask = _reconstruct_cutoff_mask(atom_coords, origin, edges, ngrid, cutoff_val, expected_np)

  file_indices = [v['idx'] for v in volumes]
  provider = BinaryMolcasGridVolumeProvider(
    filepath, header_offset, ngrid, nMO, bsize, file_indices,
    endian=endian, marker_sz=marker_sz, m_fmt=m_fmt,
    title_rec_bytes=title_rec_bytes, cutoff_mask=cutoff_mask,
    aux_unpacked_orbs=aux_unpacked_orbs,
  )
  src = SourceInfo(
    filepath=filepath,
    format_id='grid',
    extras={
      'binary': True,
      'file_info': {'program': 'OpenMolcas (GRID_IT)', 'details': [('Encoding', 'binary')]},
    },
  )
  return Grid(
    centers=centers,
    ngrid=ngrid,
    origin=origin,
    step_matrix=step_matrix,
    volumes=volumes,
    volume_provider=provider,
    title=title,
    irrep=irrep if irrep else ['z'],
    source=src,
  )


def read_molcas_grid(filepath, target=None):
  with open(filepath, 'rb') as f:
    head_bytes = f.read(64)
  marker_info = _detect_binary_grid_marker(head_bytes)
  if (marker_info is not None):
    return _read_binary_molcas_grid(filepath, marker_info)

  with open(filepath, 'rb') as f:
    f.readline()
    title = str(f.readline().decode('ascii', errors='replace')).strip()
    num = int(f.readline().split()[1])
    centers = []
    atom_coords = []
    while True:
      pos_line = f.tell()
      raw_ln = f.readline()
      if (not raw_ln):
        break
      txt = str(raw_ln.decode('ascii', errors='replace')).strip()
      if txt.startswith('VERSION='):
        f.seek(pos_line)
        break
      toks = txt.split()
      if (len(toks) >= 4):
        lbl, x, y, z = toks[0], toks[1], toks[2], toks[3]
        xyz = np.array([fortran_float(x), fortran_float(y), fortran_float(z)], dtype=np.float64)
        atom_coords.append(xyz)
        if ('ori' not in lbl.lower()) and (len(centers) < num or num == 0):
          z_val = name_to_Z(lbl)
          centers.append({'name': lbl, 'Z': z_val, 'charge': float(z_val), 'xyz': xyz})

    f.readline() # VERSION
    f.readline() # N_of_MO
    nMO = int(f.readline().split()[1]) # N_of_Grids
    f.readline() # N_of_Points
    bsize = int(f.readline().split()[1]) # Block_Size
    f.readline() # N_Blocks
    is_cutoff = (int(f.readline().split()[1]) != 0) # Is_cutoff
    cutoff_val = fortran_float(f.readline().split()[1]) # CutOff
    expected_np = int(f.readline().split()[1]) # N_P
    f.readline() # N_INDEX
    ngrid = [int(i) + 1 for i in f.readline().split()[1:]]
    origin = np.array([fortran_float(i) for i in f.readline().split()[1:]], dtype=np.float64)
    edges = np.zeros((3, 3), dtype=np.float64)
    for ax in range(3):
      edges[:, ax] = [fortran_float(i) for i in f.readline().split()[1:]]
    step_matrix = _edge_vectors_to_step_matrix(edges, ngrid)

    volumes = []
    irrep = []
    for i in range(nMO):
      name = str(f.readline().decode('ascii', errors='replace'))
      entry = _parse_gridname_entry(name, i)
      volumes.append(entry)
      if (entry['sym'] not in irrep):
        irrep.append(entry['sym'])
    volumes.sort(key=lambda x: (x['sym'], x['num']))
    header_offset = f.tell()
    inporb_offset = find_inporb_offset(f, header_offset)

  cutoff_mask = None
  if is_cutoff:
    cutoff_mask = _reconstruct_cutoff_mask(atom_coords, origin, edges, ngrid, cutoff_val, expected_np)

  file_indices = [v['idx'] for v in volumes]
  provider = MolcasGridVolumeProvider(filepath, header_offset, ngrid, nMO, bsize, file_indices, cutoff_mask=cutoff_mask)
  extras = {'file_info': {'program': 'OpenMolcas (GRID_IT)', 'details': [('Encoding', 'ASCII')]}}
  if (inporb_offset is not None):
    extras['inporb_patch_source'] = (filepath, inporb_offset)
  src = SourceInfo(filepath=filepath, format_id='grid', extras=extras)
  return Grid(
    centers=centers,
    ngrid=ngrid,
    origin=origin,
    step_matrix=step_matrix,
    volumes=volumes,
    volume_provider=provider,
    title=title,
    irrep=irrep if irrep else ['z'],
    source=src,
  )


def read_luscus(filepath, target=None):
  with open(filepath, 'rb') as f:
    num = int(f.readline())
    f.readline()
    centers = []
    for _ in range(num):
      lbl, x, y, z = str(f.readline().decode('ascii', errors='replace')).split()
      z_val = name_to_Z(lbl)
      centers.append({
        'name': lbl, 'Z': z_val, 'charge': float(z_val),
        'xyz': np.array([fortran_float(x), fortran_float(y), fortran_float(z)], dtype=np.float64) * angstrom,
      })
    f.readline()
    data = f.readline().split()
    nMO = int(data[3])
    bsize = int(data[7])
    f.readline()
    ngrid = [int(i) for i in f.readline().split()[1:]]
    origin = np.array([fortran_float(i) for i in f.readline().split()[1:]], dtype=np.float64)
    edges = np.zeros((3, 3), dtype=np.float64)
    for ax in range(3):
      edges[:, ax] = [fortran_float(i) for i in f.readline().split()[1:]]
    step_matrix = _edge_vectors_to_step_matrix(edges, ngrid)
    f.readline() # ORBOFF

    volumes = []
    irrep = []
    for i in range(nMO):
      name = str(f.readline().decode('ascii', errors='replace'))
      match = re.match(r'\s*GridName=\s*(.+)\s*sym=\s*(\d+)\s*index=\s*(\d+)\s*Energ=\s*(.+)\s*occ=\s*(.+)\s*type=\s*(\w)\s*', name)
      if match:
        sym_lbl = match.group(2)
        volumes.append({
          'ene': fortran_float(match.group(4)),
          'occup': fortran_float(match.group(5)),
          'type': match.group(6).upper(),
          'sym': sym_lbl,
          'num': int(match.group(3)),
          'idx': i,
        })
        if (sym_lbl not in irrep):
          irrep.append(sym_lbl)
      else:
        lbl_str = ' '.join(name.split()[1:])
        volumes.append({
          'label': lbl_str, 'ene': -np.inf, 'occup': 0.0,
          'type': '?', 'sym': 'z', 'num': 0, 'idx': i,
        })
        if ('z' not in irrep):
          irrep.append('z')
    volumes.sort(key=lambda x: (x['sym'], x['num']))
    f.readline()
    header_offset = f.tell()

    f.seek(0, os.SEEK_END)
    fsize = f.tell()
    skip_to = header_offset + int(np.prod(ngrid)) * int(nMO) * struct.calcsize('d')
    inporb_offset = find_inporb_offset(f, skip_to if (skip_to <= fsize) else header_offset)

  file_indices = [v['idx'] for v in volumes]
  provider = LuscusVolumeProvider(filepath, header_offset, ngrid, nMO, bsize, file_indices)
  extras = {'file_info': {'program': 'OpenMolcas / Luscus'}}
  if (inporb_offset is not None):
    extras['inporb_patch_source'] = (filepath, inporb_offset)
  src = SourceInfo(filepath=filepath, format_id='luscus', extras=extras)
  return Grid(
    centers=centers,
    ngrid=ngrid,
    origin=origin,
    step_matrix=step_matrix,
    volumes=volumes,
    volume_provider=provider,
    title='',
    irrep=irrep if irrep else ['z'],
    source=src,
  )


LUSCUS_READER = ReaderSpec(
  format_id='luscus',
  display_name='Luscus',
  kind='grid',
  detect=detect_luscus,
  read=read_luscus,
  extensions=('*.lus',),
  priority=40,
)

MOLCAS_GRID_READER = ReaderSpec(
  format_id='grid',
  display_name='OpenMolcas Grid',
  kind='grid',
  detect=detect_molcas_grid,
  read=read_molcas_grid,
  extensions=('*.grid',),
  priority=50,
)
