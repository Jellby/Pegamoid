################################################################################
# VASP volumetric grid reader (CHGCAR, CHG, PARCHG, ELFCAR, LOCPOT) for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import re
import numpy as np

from pegamoid.functions import fortran_float
from pegamoid.orbitals import Grid, SourceInfo, angstrom, maxZ, name_to_Z
from pegamoid.fileio.base import (
  D_TO_E_BYTES, FormatError, BaseVolumeProvider, ReaderSpec,
)

_EV_PER_HARTREE = 27.211386245988
_SPECIES_TOKEN_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_.-]*$')


def _parse_vasp_header_from_stream(f):
  title_raw = f.readline()
  if (not title_raw):
    return None
  title = title_raw.decode('ascii', errors='replace').strip()

  scale_raw = f.readline()
  if (not scale_raw):
    return None
  s_toks = scale_raw.decode('ascii', errors='replace').split()
  if (len(s_toks) != 1):
    return None
  scale = fortran_float(s_toks[0])
  if (not np.isfinite(scale)) or (abs(scale) < 1e-12):
    return None

  lat_rows = np.zeros((3, 3), dtype=np.float64)
  for i in range(3):
    l_raw = f.readline()
    if (not l_raw):
      return None
    l_toks = l_raw.decode('ascii', errors='replace').split()
    if (len(l_toks) != 3):
      return None
    lat_rows[i, :] = [fortran_float(t) for t in l_toks]

  A_ang = lat_rows.T.copy()
  det_raw = float(np.linalg.det(A_ang))
  if (not np.isfinite(det_raw)) or (abs(det_raw) < 1e-10):
    return None
  if (scale > 0.0):
    eff_scale = scale
  else:
    eff_scale = (abs(scale) / abs(det_raw)) ** (1.0 / 3.0)
  A_ang *= eff_scale
  A_bohr = A_ang * angstrom

  line6_raw = f.readline()
  if (not line6_raw):
    return None
  toks6 = line6_raw.decode('ascii', errors='replace').split()
  if (not toks6):
    return None

  if all(t.isdigit() and (int(t) > 0) for t in toks6):
    species = ['X{0}'.format(i + 1) for i in range(len(toks6))]
    counts = [int(t) for t in toks6]
  else:
    if (not all(_SPECIES_TOKEN_RE.match(t) for t in toks6)):
      return None
    species = toks6
    line7_raw = f.readline()
    if (not line7_raw):
      return None
    toks7 = line7_raw.decode('ascii', errors='replace').split()
    if (len(toks7) != len(species)) or (not all(t.isdigit() and (int(t) > 0) for t in toks7)):
      return None
    counts = [int(t) for t in toks7]

  natoms = int(sum(counts))
  if (natoms <= 0):
    return None

  mode_raw = f.readline()
  if (not mode_raw):
    return None
  mode_str = mode_raw.decode('ascii', errors='replace').strip()
  if (not mode_str):
    return None
  if (mode_str[0] in ('S', 's')):
    mode_raw = f.readline()
    if (not mode_raw):
      return None
    mode_str = mode_raw.decode('ascii', errors='replace').strip()
    if (not mode_str):
      return None
  if (mode_str[0] not in ('D', 'd', 'C', 'c', 'K', 'k')):
    return None
  is_direct = (mode_str[0] in ('D', 'd'))

  centers = []
  at_idx = 0
  for sp_lbl, sp_cnt in zip(species, counts):
    clean_sp = re.split(r'[_./-]', sp_lbl)[0]
    z_val = min(maxZ, name_to_Z(clean_sp))
    for _ in range(sp_cnt):
      c_raw = f.readline()
      if (not c_raw):
        return None
      c_toks = c_raw.decode('ascii', errors='replace').split()
      if (len(c_toks) < 3):
        return None
      vec = np.array([fortran_float(c_toks[0]), fortran_float(c_toks[1]), fortran_float(c_toks[2])], dtype=np.float64)
      if is_direct:
        xyz_bohr = np.dot(A_bohr, vec)
      else:
        xyz_bohr = vec * eff_scale * angstrom
      at_idx += 1
      centers.append({
        'name': '{0}{1}'.format(clean_sp, at_idx),
        'Z': z_val,
        'charge': float(z_val),
        'xyz': xyz_bohr,
      })

  # After the coordinate block, a volumetric VASP file has an optional blank line and "NGX NGY NGZ"
  ngrid = None
  for _ in range(8):
    g_raw = f.readline()
    if (not g_raw):
      return None
    g_str = g_raw.decode('ascii', errors='replace').strip()
    if (not g_str):
      continue
    g_toks = g_str.split()
    if (len(g_toks) == 3) and all(t.isdigit() and (int(t) >= 1) for t in g_toks):
      ngrid = [int(t) for t in g_toks]
      break
    return None

  if (ngrid is None):
    return None

  first_block_offset = f.tell()
  return {
    'title': title,
    'A_bohr': A_bohr,
    'centers': centers,
    'ngrid': ngrid,
    'first_block_offset': first_block_offset,
  }


def detect_vasp(filepath, head_bytes):
  if (not head_bytes) or (not filepath) or (not os.path.isfile(filepath)):
    return False
  lines = head_bytes.splitlines()
  if (len(lines) < 9):
    return False
  try:
    # Fast reject on lines 2..5 before opening file
    s_toks = lines[1].decode('ascii', errors='replace').split()
    if (len(s_toks) != 1):
      return False
    scale = fortran_float(s_toks[0])
    if (not np.isfinite(scale)) or (abs(scale) < 1e-12):
      return False
    for k in (2, 3, 4):
      lt = lines[k].decode('ascii', errors='replace').split()
      if (len(lt) != 3):
        return False
      for tok in lt:
        fortran_float(tok)
    with open(filepath, 'rb') as f:
      hdr = _parse_vasp_header_from_stream(f)
    return (hdr is not None)
  except Exception:
    return False


def _scan_vasp_grid_blocks(filepath, first_offset, ngrid):
  npts = int(ngrid[0]) * int(ngrid[1]) * int(ngrid[2])
  target_dim_bytes = [str(n).encode('ascii') for n in ngrid]
  spans = []
  has_aug = False

  with open(filepath, 'rb') as f:
    f.seek(first_offset)
    cur_start = first_offset
    rem = npts
    skip_aug = 0

    while True:
      pos_line = f.tell()
      ln = f.readline()
      if (not ln):
        if (cur_start is not None) and (rem <= 0):
          spans.append((cur_start, pos_line))
        break
      toks = ln.split()
      if (not toks):
        continue

      if (cur_start is not None):
        rem -= len(toks)
        if (rem <= 0):
          spans.append((cur_start, f.tell()))
          cur_start = None
        continue

      if (skip_aug > 0):
        skip_aug -= len(toks)
        continue

      low0 = toks[0].lower()
      if (low0 == b'augmentation') and (len(toks) >= 4):
        has_aug = True
        try:
          skip_aug = int(toks[-1])
        except ValueError:
          skip_aug = 0
        continue

      if (len(toks) == 3) and (toks == target_dim_bytes):
        cur_start = f.tell()
        rem = npts

  return (spans, has_aug)


def _classify_vasp_kind(filepath, has_aug):
  bname = os.path.basename(filepath).upper()
  if ('ELF' in bname):
    return 'elf'
  if ('LOCPOT' in bname) or ('POT' in bname):
    return 'locpot'
  if ('CHG' in bname) or ('AECCAR' in bname) or has_aug:
    return 'chg'
  return 'generic'


class VaspVolumeProvider(BaseVolumeProvider):

  random_access = True

  def __init__(self, filepath, ngrid, block_spans, scale_factor, recipe_list):
    self.filepath = filepath
    self.ngrid = tuple(int(n) for n in ngrid)
    self.block_spans = [(int(s), int(e)) for s, e in block_spans]
    self.scale_factor = float(scale_factor)
    # Each entry in recipe_list is [(blk_idx, weight), ...]
    self.recipe_list = list(recipe_list)
    self._block_cache = {}

  def _read_raw_block(self, blk_idx, interrupt=False):
    if (blk_idx in self._block_cache):
      return self._block_cache[blk_idx]
    start_off, end_off = self.block_spans[int(blk_idx)]
    total_vals = self.ngrid[0] * self.ngrid[1] * self.ngrid[2]
    with open(self.filepath, 'rb') as f:
      f.seek(start_off)
      raw = f.read(max(0, end_off - start_off))
    if interrupt:
      return np.zeros(self.ngrid, dtype=np.float64)
    try:
      arr = np.fromstring(raw.translate(D_TO_E_BYTES).decode('ascii', errors='ignore'), dtype=np.float64, sep=' ')
    except ValueError:
      arr = None
    if (arr is None) or (arr.size < total_vals):
      toks = raw.split()
      arr = np.array([fortran_float(t) for t in toks[:total_vals]], dtype=np.float64)
    if (arr.size < total_vals):
      raise FormatError('Truncated volumetric block in VASP file (got {0} of {1} values)'.format(arr.size, total_vals))
    # VASP FFT grids are stored in Fortran column-major order (x fastest, z slowest)
    vol = np.ascontiguousarray(arr[:total_vals].reshape(self.ngrid, order='F'), dtype=np.float64)
    if (len(self._block_cache) < 4):
      self._block_cache[blk_idx] = vol
    return vol

  def read_volume(self, index, interrupt=False):
    recipe = self.recipe_list[int(index)]
    acc = None
    for blk_idx, weight in recipe:
      blk = self._read_raw_block(blk_idx, interrupt=interrupt)
      if interrupt:
        return np.zeros(self.ngrid, dtype=np.float64)
      coeff = float(weight) * self.scale_factor
      if (acc is None):
        acc = blk * coeff
      else:
        acc = acc + blk * coeff
    return acc if (acc is not None) else np.zeros(self.ngrid, dtype=np.float64)


def read_vasp(filepath, target=None):
  with open(filepath, 'rb') as f:
    hdr = _parse_vasp_header_from_stream(f)
  if (hdr is None):
    raise FormatError('Invalid VASP volumetric header in {0}'.format(filepath))

  title = hdr['title']
  A_bohr = hdr['A_bohr']
  centers = hdr['centers']
  ngrid = hdr['ngrid']
  vol_bohr3 = abs(float(np.linalg.det(A_bohr)))

  # Periodic FFT grid step: r(i,j,k) = (i/NGX)*a1 + (j/NGY)*a2 + (k/NGZ)*a3
  origin = np.zeros(3, dtype=np.float64)
  step_matrix = np.zeros((3, 3), dtype=np.float64)
  for ax in range(3):
    step_matrix[:, ax] = A_bohr[:, ax] / float(ngrid[ax])

  spans, has_aug = _scan_vasp_grid_blocks(filepath, hdr['first_block_offset'], ngrid)
  if (not spans):
    raise FormatError('Truncated volumetric grid data in VASP file {0}'.format(filepath))

  kind = _classify_vasp_kind(filepath, has_aug)
  nblk = len(spans)
  labels = []
  recipes = []

  if (kind == 'chg'):
    scale_factor = 1.0 / vol_bohr3
    if (nblk == 1):
      labels = ['Electron density']
      recipes = [[(0, 1.0)]]
    elif (nblk == 2):
      labels = [
        'Electron density',
        'Spin density',
        'Alpha electron density (partial)',
        'Beta electron density (partial)',
      ]
      recipes = [
        [(0, 1.0)],
        [(1, 1.0)],
        [(0, 0.5), (1, 0.5)],
        [(0, 0.5), (1, -0.5)],
      ]
    elif (nblk >= 4):
      labels = [
        'Electron density',
        'Magnetization density (x)',
        'Magnetization density (y)',
        'Magnetization density (z)',
      ]
      recipes = [[(0, 1.0)], [(1, 1.0)], [(2, 1.0)], [(3, 1.0)]]
    else:
      labels = ['Electron density ({0})'.format(i + 1) for i in range(nblk)]
      recipes = [[(i, 1.0)] for i in range(nblk)]
  elif (kind == 'elf'):
    scale_factor = 1.0
    if (nblk == 1):
      labels = ['ELF']
      recipes = [[(0, 1.0)]]
    elif (nblk == 2):
      labels = ['ELF (alpha)', 'ELF (beta)']
      recipes = [[(0, 1.0)], [(1, 1.0)]]
    else:
      labels = ['ELF ({0})'.format(i + 1) for i in range(nblk)]
      recipes = [[(i, 1.0)] for i in range(nblk)]
  elif (kind == 'locpot'):
    # Convert VASP electron potential energy (-e*V in eV) to standard ESP V in Hartree/e (a.u.)
    scale_factor = -1.0 / _EV_PER_HARTREE
    if (nblk == 1):
      labels = ['Local potential (a.u.)']
      recipes = [[(0, 1.0)]]
    else:
      labels = ['Local potential, component {0} (a.u.)'.format(i + 1) for i in range(nblk)]
      recipes = [[(i, 1.0)] for i in range(nblk)]
  else:
    scale_factor = 1.0
    labels = ['{0} ({1})'.format(title or 'Volume', i + 1) if (nblk > 1) else (title or 'Volume') for i in range(nblk)]
    recipes = [[(i, 1.0)] for i in range(nblk)]

  volumes = [
    {'label': lbl, 'ene': 0.0, 'occup': 0.0, 'type': '?', 'sym': 'z'}
    for lbl in labels
  ]
  provider = VaspVolumeProvider(filepath, ngrid, spans, scale_factor, recipes)
  vasp_kind_names = {
    'chg': 'Charge density (CHGCAR / CHG / PARCHG)',
    'elf': 'Electron localization function (ELFCAR)',
    'locpot': 'Local potential (LOCPOT)',
  }
  vasp_details = [('File kind', vasp_kind_names.get(kind, kind))]
  if (kind in ('chg', 'elf')) and (nblk == 2):
    vasp_details.append(('Spin', 'Spin-polarized (ISPIN=2)'))
  elif (kind == 'chg') and (nblk >= 4):
    vasp_details.append(('Spin', 'Non-collinear magnetization'))
  src = SourceInfo(
    filepath=filepath,
    format_id='vasp',
    extras={
      'vasp_kind': kind,
      'file_info': {'program': 'VASP', 'details': vasp_details},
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
    irrep=['z'],
    source=src,
    pbc=(True, True, True),
    lattice=A_bohr,
    periodic_endpoints=(False, False, False),
  )


VASP_READER = ReaderSpec(
  format_id='vasp',
  display_name='VASP Grid',
  kind='grid',
  detect=detect_vasp,
  read=read_vasp,
  extensions=('CHGCAR*', 'CHG*', 'ELFCAR*', 'LOCPOT*', 'PARCHG*', '*.vasp'),
  priority=55,
)
