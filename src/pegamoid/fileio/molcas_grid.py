################################################################################
# OpenMolcas GRID_IT ASCII (.grid) and Luscus binary (.lus) readers for Pegamoid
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
  D_TO_E_BYTES, find_inporb_offset, BaseVolumeProvider, ReaderSpec,
)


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
  lines = head_bytes.splitlines()
  if (len(lines) < 3):
    return False
  line3 = lines[2].decode('ascii', errors='replace')
  return line3.startswith('Natom=')


class MolcasGridVolumeProvider(BaseVolumeProvider):

  random_access = False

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
    pos = 0
    with open(self.filepath, 'rb') as f:
      f.seek(self.header_offset)
      while (pos < num):
        if interrupt:
          return np.reshape(flat, self.ngrid)
        lb = min(self.bsize, num - pos)
        for o in range(self.nvol):
          f.readline()
          if (o == norb):
            lines = list(islice(f, lb))
            if interrupt:
              return np.reshape(flat, self.ngrid)
            raw_blk = b''.join(lines)
            try:
              vals = np.fromstring(raw_blk.translate(D_TO_E_BYTES).decode('ascii'), dtype=np.float64, sep=' ')
            except ValueError:
              vals = None
            if (vals is None) or (vals.size != lb):
              vals = np.array([fortran_float(ln) for ln in lines], dtype=np.float64)
            flat[pos:pos + lb] = vals
          else:
            for _ in islice(f, lb):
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
    flats = [np.empty(num, dtype=np.float64) for _ in indices]
    read_pts = 0
    with open(self.filepath, 'rb') as f:
      f.seek(self.header_offset)
      while (read_pts < num):
        lb = min(self.bsize, num - read_pts)
        for o in range(self.nvol):
          if interrupt:
            return [np.reshape(fl, self.ngrid) for fl in flats]
          f.readline()
          slots = norb_to_slots.get(o)
          if (slots is not None):
            lines = list(islice(f, lb))
            raw_blk = b''.join(lines)
            try:
              vals = np.fromstring(raw_blk.translate(D_TO_E_BYTES).decode('ascii'), dtype=np.float64, sep=' ')
            except ValueError:
              vals = None
            if (vals is None) or (vals.size != lb):
              vals = np.array([fortran_float(ln) for ln in lines], dtype=np.float64)
            for m in slots:
              flats[m][read_pts:read_pts + lb] = vals
          else:
            for _ in islice(f, lb):
              pass
        read_pts += lb
    return [np.reshape(fl, self.ngrid) for fl in flats]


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


def read_molcas_grid(filepath, target=None):
  with open(filepath, 'rb') as f:
    f.readline()
    title = str(f.readline().decode('ascii', errors='replace')).strip()
    num = int(f.readline().split()[1])
    centers = []
    for _ in range(num):
      lbl, x, y, z = str(f.readline().decode('ascii', errors='replace')).split()
      z_val = name_to_Z(lbl)
      centers.append({
        'name': lbl, 'Z': z_val, 'charge': float(z_val),
        'xyz': np.array([fortran_float(x), fortran_float(y), fortran_float(z)], dtype=np.float64),
      })
    f.readline()
    f.readline()
    nMO = int(f.readline().split()[1])
    f.readline()
    bsize = int(f.readline().split()[1])
    for _ in range(5):
      f.readline()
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
      match = re.match(r'\s*GridName=\s+(\d+)\s+(\d+)\s+(.+)\s+\((.+)\)\s+(\w)s*', name)
      if match:
        sym_lbl = match.group(1)
        volumes.append({
          'ene': fortran_float(match.group(3)),
          'occup': fortran_float(match.group(4)),
          'type': match.group(5).upper(),
          'sym': sym_lbl,
          'num': int(match.group(2)),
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
    header_offset = f.tell()
    inporb_offset = find_inporb_offset(f, header_offset)

  file_indices = [v['idx'] for v in volumes]
  provider = MolcasGridVolumeProvider(filepath, header_offset, ngrid, nMO, bsize, file_indices)
  extras = {}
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
    irrep=irrep,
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
  extras = {}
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
