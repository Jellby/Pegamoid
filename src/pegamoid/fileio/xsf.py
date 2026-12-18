################################################################################
# XCrySDen Structure File (.xsf) 3D volumetric grid reader for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import re
import numpy as np

from pegamoid.functions import fortran_float
from pegamoid.orbitals import Grid, SourceInfo, angstrom, maxZ, name_to_Z, _SYMBOL_TO_Z
from pegamoid.fileio.base import (
  D_TO_E_BYTES, FormatError, BaseVolumeProvider, ReaderSpec,
)

_Z_TO_SYMBOL = {z: (sym[0] + sym[1:].lower()) for sym, z in _SYMBOL_TO_Z.items() if (z > 0)}

_XSF_KEYWORDS = frozenset((
  'CRYSTAL', 'SLAB', 'POLYMER', 'MOLECULE', 'ANIMSTEPS',
  'PRIMVEC', 'CONVVEC', 'PRIMCOORD', 'CONVCOORD', 'ATOMS',
  'BEGIN_BLOCK_DATAGRID_3D', 'BEGIN_BLOCK_DATAGRID3D',
  'BEGIN_BLOCK_DATAGRID_2D', 'BEGIN_BLOCK_DATAGRID2D',
  'BEGIN_INFO',
))

_XSF_DETECT_RE = re.compile(
  r'^\s*(?:CRYSTAL|SLAB|POLYMER|MOLECULE|PRIMVEC|PRIMCOORD|ATOMS|'
  r'BEGIN_BLOCK_DATAGRID_?3D|BEGIN_DATAGRID_?3D|DATAGRID_?3D_)\b',
  re.IGNORECASE | re.MULTILINE,
)


def detect_xsf(filepath, head_bytes):
  if (not head_bytes):
    return False
  lines = []
  for raw_ln in head_bytes.decode('ascii', errors='replace').splitlines():
    s = raw_ln.strip()
    if (not s) or s.startswith('#'):
      continue
    lines.append(s)
  if (not lines):
    return False
  sample = '\n'.join(lines[:40])
  return bool(_XSF_DETECT_RE.search(sample))


class XsfVolumeProvider(BaseVolumeProvider):

  random_access = True

  def __init__(self, filepath, ngrid, block_spans):
    self.filepath = filepath
    self.ngrid = tuple(int(n) for n in ngrid)
    self.block_spans = [(int(s), int(e)) for s, e in block_spans]

  def read_volume(self, index, interrupt=False):
    start_off, end_off = self.block_spans[int(index)]
    total_vals = self.ngrid[0] * self.ngrid[1] * self.ngrid[2]
    nbytes = max(0, end_off - start_off)
    with open(self.filepath, 'rb') as f:
      f.seek(start_off)
      raw = f.read(nbytes)
    if interrupt:
      return np.zeros(self.ngrid, dtype=np.float64)
    if (b'#' in raw):
      raw = b'\n'.join(ln for ln in raw.splitlines() if (not ln.lstrip().startswith(b'#')))
    try:
      arr = np.fromstring(raw.translate(D_TO_E_BYTES).decode('ascii', errors='ignore'), dtype=np.float64, sep=' ')
    except ValueError:
      arr = None
    if (arr is None) or (arr.size < total_vals):
      toks = raw.split()
      arr = np.array([fortran_float(t) for t in toks[:total_vals]], dtype=np.float64)
    if (arr.size < total_vals):
      raise FormatError('Truncated BEGIN_DATAGRID_3D block in .xsf file (got {0} of {1} values)'.format(arr.size, total_vals))
    # XSF stores 3D datagrids in Fortran order (x fastest, y middle, z slowest)
    return np.ascontiguousarray(arr[:total_vals].reshape(self.ngrid, order='F'), dtype=np.float64)


def _parse_xsf_atom_line(toks, idx):
  sp_tok = toks[0]
  xyz = np.array([fortran_float(toks[1]), fortran_float(toks[2]), fortran_float(toks[3])], dtype=np.float64) * angstrom
  if sp_tok.lstrip('+-').isdigit():
    z_val = min(maxZ, max(0, int(sp_tok)))
    sym = '{0}{1}'.format(_Z_TO_SYMBOL.get(z_val, 'X'), idx + 1)
  else:
    z_val = min(maxZ, name_to_Z(sp_tok))
    sym = sp_tok if any(ch.isdigit() for ch in sp_tok) else '{0}{1}'.format(sp_tok, idx + 1)
  return {'name': sym, 'Z': z_val, 'charge': float(z_val), 'xyz': xyz}


def read_xsf(filepath, target=None):
  prim_centers = []
  conv_centers = []
  mol_centers = []
  prim_vec_bohr = None
  conv_vec_bohr = None
  dim_keyword = None
  title = ''
  grid_blocks = []

  with open(filepath, 'rb') as f:
    def _next_noncomment():
      while True:
        pos = f.tell()
        raw_ln = f.readline()
        if (not raw_ln):
          return (None, pos)
        s = raw_ln.decode('ascii', errors='replace').strip()
        if (not s) or s.startswith('#'):
          continue
        return (s, pos)

    while True:
      line, _ = _next_noncomment()
      if (line is None):
        break
      toks = line.split()
      kw = toks[0].upper()

      if (kw in ('CRYSTAL', 'SLAB', 'POLYMER', 'MOLECULE')):
        dim_keyword = kw

      elif (kw in ('PRIMVEC', 'CONVVEC')):
        vecs = np.zeros((3, 3), dtype=np.float64)
        ok_vec = True
        for ax in range(3):
          v_ln, _ = _next_noncomment()
          if (v_ln is None) or (len(v_ln.split()) < 3):
            ok_vec = False
            break
          vecs[:, ax] = np.array([fortran_float(x) for x in v_ln.split()[0:3]], dtype=np.float64) * angstrom
        if ok_vec:
          if (kw == 'PRIMVEC'):
            prim_vec_bohr = vecs
          elif (conv_vec_bohr is None):
            conv_vec_bohr = vecs

      elif (kw in ('PRIMCOORD', 'CONVCOORD')):
        cnt_line, _ = _next_noncomment()
        if (cnt_line is None):
          break
        natoms = int(cnt_line.split()[0])
        target_list = []
        for idx in range(natoms):
          at_line, _ = _next_noncomment()
          if (at_line is None):
            break
          at_toks = at_line.split()
          if (len(at_toks) >= 4):
            target_list.append(_parse_xsf_atom_line(at_toks, idx))
        if (kw == 'PRIMCOORD'):
          prim_centers = target_list
        elif (not conv_centers):
          conv_centers = target_list

      elif (kw == 'ATOMS'):
        mol_centers = []
        idx = 0
        while True:
          at_line, at_pos = _next_noncomment()
          if (at_line is None):
            break
          at_toks = at_line.split()
          first_up = at_toks[0].upper()
          if (first_up in _XSF_KEYWORDS) or first_up.startswith('BEGIN_') or first_up.startswith('DATAGRID_'):
            f.seek(at_pos)
            break
          if (len(at_toks) < 4):
            f.seek(at_pos)
            break
          try:
            fortran_float(at_toks[1])
            fortran_float(at_toks[2])
            fortran_float(at_toks[3])
          except Exception:
            f.seek(at_pos)
            break
          mol_centers.append(_parse_xsf_atom_line(at_toks, idx))
          idx += 1

      elif (kw in ('BEGIN_BLOCK_DATAGRID_3D', 'BEGIN_BLOCK_DATAGRID3D')):
        sub_line, sub_pos = _next_noncomment()
        if (sub_line is None):
          break
        sub_up = sub_line.split()[0].upper()
        if sub_up.startswith('BEGIN_DATAGRID') or sub_up.startswith('DATAGRID_'):
          f.seek(sub_pos)
        elif (not title):
          title = sub_line

      elif kw.startswith('BEGIN_DATAGRID_3D') or kw.startswith('BEGIN_DATAGRID3D') or kw.startswith('DATAGRID_3D_'):
        if ('3D_' in toks[0]):
          lbl = toks[0].split('3D_', 1)[1].strip()
        else:
          lbl = ''
        if (not lbl):
          lbl = title or 'Grid {0}'.format(len(grid_blocks) + 1)

        dim_line, _ = _next_noncomment()
        orig_line, _ = _next_noncomment()
        v1_line, _ = _next_noncomment()
        v2_line, _ = _next_noncomment()
        v3_line, _ = _next_noncomment()
        if (v3_line is None):
          raise FormatError('Truncated BEGIN_DATAGRID_3D header in {0}'.format(filepath))

        ngrid = [int(x) for x in dim_line.split()[0:3]]
        if any((n < 1) for n in ngrid):
          raise FormatError('Invalid 3D grid dimensions {0} in .xsf file'.format(ngrid))
        origin = np.array([fortran_float(x) for x in orig_line.split()[0:3]], dtype=np.float64) * angstrom
        step_matrix = np.zeros((3, 3), dtype=np.float64)
        for ax, v_ln in enumerate((v1_line, v2_line, v3_line)):
          span_bohr = np.array([fortran_float(x) for x in v_ln.split()[0:3]], dtype=np.float64) * angstrom
          step_matrix[:, ax] = span_bohr / float(max(1, ngrid[ax] - 1))

        data_start = f.tell()
        data_end = None
        while True:
          pos_cur = f.tell()
          raw_ln = f.readline()
          if (not raw_ln):
            data_end = f.tell()
            break
          s_up = raw_ln.strip().upper()
          if s_up.startswith(b'END_DATAGRID_3D') or s_up.startswith(b'END_DATAGRID3D') or (s_up == b'END'):
            data_end = pos_cur
            break
        grid_blocks.append((lbl, ngrid, origin, step_matrix, data_start, data_end))

  if (not grid_blocks):
    raise FormatError('XSF file {0} contains no 3D volumetric datagrid (BEGIN_DATAGRID_3D)'.format(filepath))

  centers = prim_centers or mol_centers or conv_centers
  _, ref_ngrid, ref_origin, ref_step, _, _ = grid_blocks[0]

  volumes = []
  spans = []
  for lbl, ng, orig, step, d_start, d_end in grid_blocks:
    if (ng == ref_ngrid) and np.allclose(orig, ref_origin, atol=1e-4) and np.allclose(step, ref_step, atol=1e-4):
      volumes.append({'label': lbl, 'ene': 0.0, 'occup': 0.0, 'type': '?', 'sym': 'z'})
      spans.append((d_start, d_end))

  provider = XsfVolumeProvider(filepath, ref_ngrid, spans)
  xsf_fi = {}
  if dim_keyword:
    xsf_fi['details'] = [('Structure type', dim_keyword)]
  src = SourceInfo(filepath=filepath, format_id='xsf', extras=({'file_info': xsf_fi} if xsf_fi else {}))

  if (dim_keyword == 'CRYSTAL'):
    struct_pbc = (True, True, True)
  elif (dim_keyword == 'SLAB'):
    struct_pbc = (True, True, False)
  elif (dim_keyword == 'POLYMER'):
    struct_pbc = (True, False, False)
  elif (dim_keyword == 'MOLECULE'):
    struct_pbc = (False, False, False)
  elif (prim_vec_bohr is not None) or (conv_vec_bohr is not None):
    struct_pbc = (True, True, True)
  else:
    struct_pbc = (False, False, False)

  grid_spans_bohr = np.column_stack([
    ref_step[:, ax] * float(max(1, ref_ngrid[ax] - 1))
    for ax in range(3)
  ])
  cell_ref = prim_vec_bohr if (prim_vec_bohr is not None) else conv_vec_bohr
  pbc = [False, False, False]
  lattice = grid_spans_bohr.copy()
  for ax in range(3):
    if (not struct_pbc[ax]) or (ref_ngrid[ax] <= 2):
      continue
    if (cell_ref is not None):
      if np.allclose(grid_spans_bohr[:, ax], cell_ref[:, ax], rtol=1.0e-3, atol=1.0e-2):
        pbc[ax] = True
        lattice[:, ax] = cell_ref[:, ax]
    else:
      pbc[ax] = True
  pbc = tuple(pbc)
  # XCrySDen periodic 3D datagrids are "general grids" that include the upper periodic face
  periodic_endpoints = tuple(bool(b) for b in pbc)

  return Grid(
    centers=centers,
    ngrid=ref_ngrid,
    origin=ref_origin,
    step_matrix=ref_step,
    volumes=volumes,
    volume_provider=provider,
    title=title,
    irrep=['z'],
    source=src,
    pbc=pbc,
    lattice=(lattice if any(pbc) else None),
    periodic_endpoints=periodic_endpoints,
  )


XSF_READER = ReaderSpec(
  format_id='xsf',
  display_name='XCrySDen XSF',
  kind='grid',
  detect=detect_xsf,
  read=read_xsf,
  extensions=('*.xsf',),
  priority=52,
)
