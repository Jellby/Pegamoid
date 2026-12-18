################################################################################
# Gaussian Formatted Checkpoint (.fchk / .fch) reader and lazy state provider
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import re
import numpy as np

from pegamoid.functions import fortran_float
from pegamoid.orbitals import (
  Orbitals, SourceInfo, maxZ, _SYMBOL_TO_Z,
  cartesian_m, cartesian_norm_factor, normalize_density_label,
)
from pegamoid.fileio.base import (
  FormatError, BaseStateProvider, ReaderSpec, parse_float_text_fast,
)

_Z_TO_SYMBOL = {z: (sym[0] + sym[1:].lower()) for sym, z in _SYMBOL_TO_Z.items() if (z > 0)}

_FCHK_HDR_TAIL_RE = re.compile(r'^\s+([IRCL])\s+(?:N=\s*(\d+)|(\S+))\s*$')
_DENS_KEY_RE = re.compile(r'^(Total|Spin)\s+(.+?)\s+Density$')

_FCHK_CART_D = [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
_FCHK_CART_F = [
  (3, 0, 0), (0, 3, 0), (0, 0, 3), (1, 2, 0), (2, 1, 0),
  (2, 0, 1), (1, 0, 2), (0, 1, 2), (0, 2, 1), (1, 1, 1),
]
_FCHK_CART_P = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]

_FCHK_KNOWN_KEYS = frozenset((
  'Number of atoms',
  'Number of electrons',
  'Number of alpha electrons',
  'Number of beta electrons',
  'Number of basis functions',
  'Number of independent functions',
  'Atomic numbers',
  'Nuclear charges',
  'Current cartesian coordinates',
  'Shell types',
  'Number of primitives per shell',
  'Shell to atom map',
  'Primitive exponents',
  'Contraction coefficients',
))

_WANTED_ARRAYS = frozenset((
  'Atomic numbers',
  'Nuclear charges',
  'Current cartesian coordinates',
  'Shell types',
  'Number of primitives per shell',
  'Shell to atom map',
  'Primitive exponents',
  'Contraction coefficients',
  'P(S=P) Contraction coefficients',
  'Alpha Orbital Energies',
  'Beta Orbital Energies',
  'Alpha MO coefficients',
  'Beta MO coefficients',
  'Dipole Moment',
  'Route',
))

_LEVEL_ORDER = ('SCF', 'MP2', 'MP3', 'MP4', 'CI', 'CIS', 'TD', 'QCI', 'CC')


def _parse_fchk_header_line(line):
  if (len(line) < 44):
    return None
  m = _FCHK_HDR_TAIL_RE.match(line[40:])
  if (m is None):
    return None
  key = line[:40].strip()
  if (not key):
    return None
  dtype = m.group(1)
  if (m.group(2) is not None):
    return (key, dtype, True, int(m.group(2)))
  return (key, dtype, False, m.group(3))


def _fchk_cart_exponents(l):
  if (l == 0):
    return [(0, 0, 0)]
  if (l == 1):
    return _FCHK_CART_P
  if (l == 2):
    return _FCHK_CART_D
  if (l == 3):
    return _FCHK_CART_F
  return [(lx, ly, l - lx - ly) for lx in range(l + 1) for ly in range(l - lx + 1)]


def detect_fchk(filepath, head_bytes):
  if (not head_bytes):
    return False
  lines = head_bytes.decode('ascii', errors='replace').splitlines()
  if (len(lines) < 4):
    return False
  matched_headers = 0
  matched_known = False
  for ln in lines[2:]:
    hdr = _parse_fchk_header_line(ln)
    if (hdr is not None):
      matched_headers += 1
      if (hdr[0] in _FCHK_KNOWN_KEYS):
        matched_known = True
      if (matched_headers >= 2) and matched_known:
        return True
  return False


def _read_packed_symmetric_matrix(filepath, offset, count, nbas):
  expected = nbas * (nbas + 1) // 2
  if (count != expected):
    raise FormatError('Unexpected packed density size {0} (expected {1})'.format(count, expected))
  lines = []
  with open(filepath, 'r', errors='replace') as f:
    f.seek(offset)
    while True:
      ln = f.readline()
      if (ln == '') or (_parse_fchk_header_line(ln) is not None):
        break
      lines.append(ln)
  vals = parse_float_text_fast(''.join(lines), expected_n=expected)
  if (vals.size != expected):
    raise FormatError('Truncated packed density matrix in .fchk file')
  mat = np.zeros((nbas, nbas), dtype=np.float64)
  mat[np.tril_indices(nbas, 0)] = vals
  mat = mat + np.tril(mat, -1).T
  return mat


class FchkStateProvider(BaseStateProvider):

  def __init__(self, filepath, nbas, levels, total_offsets, spin_offsets,
               ref_dm=None, ref_sdm=None, file_dipole=None, dipole_level=None):
    self.filepath = filepath
    self.nbas = int(nbas)
    self.levels = list(levels)
    self.total_offsets = dict(total_offsets)
    self.spin_offsets = dict(spin_offsets)
    self._ref_dm = ref_dm
    self._ref_sdm = ref_sdm
    self._file_dipole = file_dipole
    self._dipole_level = dipole_level
    self._cache_dm = {}
    self._cache_sdm = {}

  def _get_dm(self, level):
    if (level in self._cache_dm):
      return self._cache_dm[level]
    if (level == 'Reference') and (self._ref_dm is not None):
      self._cache_dm[level] = self._ref_dm
      return self._ref_dm
    off, cnt = self.total_offsets[level]
    mat = _read_packed_symmetric_matrix(self.filepath, off, cnt, self.nbas)
    self._cache_dm[level] = mat
    return mat

  def _get_sdm(self, level):
    if (level in self._cache_sdm):
      return self._cache_sdm[level]
    if (level == 'Reference'):
      self._cache_sdm[level] = self._ref_sdm
      return self._ref_sdm
    if (level not in self.spin_offsets):
      self._cache_sdm[level] = None
      return None
    off, cnt = self.spin_offsets[level]
    mat = _read_packed_symmetric_matrix(self.filepath, off, cnt, self.nbas)
    self._cache_sdm[level] = mat
    return mat

  def get_state_matrices(self, density, root, wf='SCF', roots=(),
                         base_MO=None, tp_act=(), sdm_available=False, _ctx=None):
    if (density == 'State'):
      if (root == 0) or (not self.levels):
        return {'algo': 'non'}
      lvl = self.levels[int(root) - 1]
      dm = self._get_dm(lvl).ravel()
      s_mat = self._get_sdm(lvl)
      sdm = s_mat.ravel() if (s_mat is not None) else False
      return {'algo': 'eigsort', 'dm': dm, 'sdm': sdm, 'ao_basis': True}

    if (density == 'Spin'):
      if (not self.levels):
        if ('SCF' in self.spin_offsets):
          s_mat = self._get_sdm('SCF')
          return {'algo': 'eigsort', 'dm': s_mat.ravel(), 'sdm': False, 'ao_basis': True}
        return {'algo': 'non'}
      idx = 0 if (int(root) <= 0) else (int(root) - 1)
      lvl = self.levels[min(idx, len(self.levels) - 1)]
      s_mat = self._get_sdm(lvl)
      if (s_mat is None):
        return {'algo': 'non'}
      return {'algo': 'eigsort', 'dm': s_mat.ravel(), 'sdm': False, 'ao_basis': True}

    if (density == 'Difference') and isinstance(root, (tuple, list)) and (len(root) == 2):
      lvl1 = self.levels[int(root[0]) - 1]
      lvl2 = self.levels[int(root[1]) - 1]
      dm = (self._get_dm(lvl2) - self._get_dm(lvl1)).ravel()
      s1 = self._get_sdm(lvl1)
      s2 = self._get_sdm(lvl2)
      sdm = (s2 - s1).ravel() if ((s1 is not None) and (s2 is not None)) else False
      return {'algo': 'eigsort', 'dm': dm, 'sdm': sdm, 'ao_basis': True}

    return {'algo': 'non'}

  def get_file_dipole(self, density, root, roots=(), _ctx=None):
    if (self._file_dipole is None) or (normalize_density_label(density) != 'State'):
      return None
    r = int(root)
    if (not self.levels):
      if (r == 0):
        return ('permanent', self._file_dipole.copy())
      return None
    if (1 <= r <= len(self.levels)) and (self.levels[r - 1] == self._dipole_level):
      return ('permanent', self._file_dipole.copy())
    return None


def read_fchk(filepath, target=None):
  scalars = {}
  arrays = {}
  total_dens_offsets = {}
  spin_dens_offsets = {}
  last_total_dens_level = None

  with open(filepath, 'r', errors='replace') as f:
    title = f.readline().strip()
    job_line = f.readline().strip()
    pending_line = None
    while True:
      if (pending_line is not None):
        line = pending_line
        pending_line = None
      else:
        line = f.readline()
      if (line == ''):
        break
      hdr = _parse_fchk_header_line(line)
      if (hdr is None):
        continue
      key, dtype, is_arr, val_or_cnt = hdr
      if (not is_arr):
        if (dtype == 'I'):
          scalars[key] = int(val_or_cnt)
        elif (dtype == 'R'):
          scalars[key] = fortran_float(val_or_cnt)
        elif (dtype == 'L'):
          scalars[key] = (val_or_cnt.upper().startswith('T'))
        else:
          scalars[key] = val_or_cnt
        continue

      cnt = int(val_or_cnt)
      m_dens = _DENS_KEY_RE.match(key)
      if (m_dens is not None) and (dtype == 'R'):
        kind_d, lvl_d = (m_dens.group(1), m_dens.group(2).strip())
        arr_offset = f.tell()
        if (kind_d == 'Total'):
          total_dens_offsets[lvl_d] = (arr_offset, cnt)
          last_total_dens_level = lvl_d
        else:
          spin_dens_offsets[lvl_d] = (arr_offset, cnt)
        while True:
          ln = f.readline()
          if (ln == ''):
            break
          if (_parse_fchk_header_line(ln) is not None):
            pending_line = ln
            break
        continue

      if (key in _WANTED_ARRAYS) and (cnt > 0):
        buf_lines = []
        while True:
          ln = f.readline()
          if (ln == ''):
            break
          if (_parse_fchk_header_line(ln) is not None):
            pending_line = ln
            break
          buf_lines.append(ln)
        raw_txt = ''.join(buf_lines)
        if (dtype == 'I'):
          arrays[key] = np.fromstring(raw_txt, dtype=np.int64, sep=' ')
        elif (dtype == 'R'):
          arrays[key] = parse_float_text_fast(raw_txt, expected_n=cnt)
        else:
          arrays[key] = raw_txt
      else:
        while True:
          ln = f.readline()
          if (ln == ''):
            break
          if (_parse_fchk_header_line(ln) is not None):
            pending_line = ln
            break

  for req in ('Atomic numbers', 'Current cartesian coordinates', 'Shell types',
              'Number of primitives per shell', 'Shell to atom map',
              'Primitive exponents', 'Contraction coefficients'):
    if (req not in arrays):
      raise FormatError('Missing required section "{0}" in .fchk file {1}'.format(req, filepath))

  at_nums = arrays['Atomic numbers']
  natoms = int(at_nums.size)
  nuc_chg = arrays.get('Nuclear charges', at_nums.astype(np.float64))
  coords = arrays['Current cartesian coordinates'].reshape((natoms, 3))

  centers = []
  atom_bases = [{} for _ in range(natoms)]
  for i in range(natoms):
    z_raw = int(at_nums[i])
    z_clamped = min(maxZ, max(0, z_raw))
    sym = _Z_TO_SYMBOL.get(z_clamped, 'X')
    centers.append({
      'name': '{0}{1}'.format(sym, i + 1),
      'Z': z_clamped,
      'charge': float(nuc_chg[i]),
      'xyz': coords[i].copy(),
      'cart': set(),
      'basis': [],
    })

  sh_types = arrays['Shell types']
  sh_nprims = arrays['Number of primitives per shell']
  sh_atoms = arrays['Shell to atom map']
  exps = arrays['Primitive exponents']
  c_coeffs = arrays['Contraction coefficients']
  sp_coeffs = arrays.get('P(S=P) Contraction coefficients')

  bf_meta = []
  bf_scale_list = []
  p_cursor = 0

  for st_val, nprim_val, at_1_val in zip(sh_types, sh_nprims, sh_atoms):
    st = int(st_val)
    nprim = int(nprim_val)
    at_1 = int(at_1_val)
    if (at_1 < 1) or (at_1 > natoms):
      raise FormatError('Invalid atom index {0} in Shell to atom map'.format(at_1))
    at_idx = at_1 - 1
    b_dict = atom_bases[at_idx]
    sh_exp = exps[p_cursor:p_cursor + nprim]
    sh_c = c_coeffs[p_cursor:p_cursor + nprim]

    if (st == -1):
      if (sp_coeffs is None):
        raise FormatError('Shell type -1 (SP) present without "P(S=P) Contraction coefficients"')
      sh_cp = sp_coeffs[p_cursor:p_cursor + nprim]
      b_dict.setdefault(0, []).append([0, [[float(e), float(c)] for e, c in zip(sh_exp, sh_c)]])
      b_dict.setdefault(1, []).append([0, [[float(e), float(c)] for e, c in zip(sh_exp, sh_cp)]])
      s0 = len(b_dict[0])
      s1 = len(b_dict[1])
      bf_meta.append((at_1, s0, 0, 0, 0, False))
      bf_scale_list.append(1.0)
      centers[at_idx]['cart'].add((1, s1 - 1))
      for lx, ly, lz in _FCHK_CART_P:
        bf_meta.append((at_1, s1, 1, cartesian_m(lx, ly, lz), 1, True))
        bf_scale_list.append(cartesian_norm_factor(lx, ly, lz))
    elif (st == 0):
      b_dict.setdefault(0, []).append([0, [[float(e), float(c)] for e, c in zip(sh_exp, sh_c)]])
      s0 = len(b_dict[0])
      bf_meta.append((at_1, s0, 0, 0, 0, False))
      bf_scale_list.append(1.0)
    elif (st >= 1):
      l = st
      b_dict.setdefault(l, []).append([0, [[float(e), float(c)] for e, c in zip(sh_exp, sh_c)]])
      s_num = len(b_dict[l])
      centers[at_idx]['cart'].add((l, s_num - 1))
      for lx, ly, lz in _fchk_cart_exponents(l):
        bf_meta.append((at_1, s_num, l, cartesian_m(lx, ly, lz), l, True))
        bf_scale_list.append(cartesian_norm_factor(lx, ly, lz))
    else:
      l = -st
      b_dict.setdefault(l, []).append([0, [[float(e), float(c)] for e, c in zip(sh_exp, sh_c)]])
      s_num = len(b_dict[l])
      for m_abs in range(l + 1):
        bf_meta.append((at_1, s_num, l, m_abs, l, False))
        bf_scale_list.append(1.0)
        if (m_abs > 0):
          bf_meta.append((at_1, s_num, l, -m_abs, l, False))
          bf_scale_list.append(1.0)

    p_cursor += nprim

  for i in range(natoms):
    b_dict = atom_bases[i]
    nl = max(b_dict.keys()) if b_dict else -1
    centers[i]['basis'] = [b_dict.get(l_i, [])[:] for l_i in range(nl + 1)]

  tot_bas = len(bf_meta)
  decl_nbas = scalars.get('Number of basis functions')
  if (decl_nbas is not None) and (int(decl_nbas) != tot_bas):
    raise FormatError('Reconstructed {0} basis functions, but .fchk declares {1}'.format(tot_bas, decl_nbas))

  bf_scale = np.asarray(bf_scale_list, dtype=np.float64)
  n_alpha = int(scalars.get('Number of alpha electrons', 0))
  n_beta = int(scalars.get('Number of beta electrons', 0))
  energy = scalars.get('Total Energy')

  alpha_raw = arrays.get('Alpha MO coefficients')
  beta_raw = arrays.get('Beta MO coefficients')
  alpha_ene = arrays.get('Alpha Orbital Energies')
  beta_ene = arrays.get('Beta Orbital Energies')

  MO_0 = []
  MO_a = []
  MO_b = []
  ref_dm_ao = None
  ref_sdm_ao = None

  if (alpha_raw is not None) and (tot_bas > 0):
    n_mo_a = int(alpha_raw.size) // tot_bas
    C_a_file = alpha_raw.reshape((n_mo_a, tot_bas))
    C_a_peg = C_a_file * bf_scale[np.newaxis, :]
    ene_a = alpha_ene if ((alpha_ene is not None) and (alpha_ene.size >= n_mo_a)) else np.zeros(n_mo_a)

    if (beta_raw is not None) or (n_alpha != n_beta):
      if (beta_raw is not None):
        n_mo_b = int(beta_raw.size) // tot_bas
        C_b_file = beta_raw.reshape((n_mo_b, tot_bas))
        ene_b = beta_ene if ((beta_ene is not None) and (beta_ene.size >= n_mo_b)) else np.zeros(n_mo_b)
      else:
        # ROHF: share spatial orbitals between alpha and beta channels
        n_mo_b = n_mo_a
        C_b_file = C_a_file
        ene_b = ene_a
      C_b_peg = C_b_file * bf_scale[np.newaxis, :]
      for i in range(n_mo_a):
        occ = 1.0 if (i < n_alpha) else 0.0
        MO_a.append({'ene': float(ene_a[i]), 'occup': occ, 'sym': 'a', 'type': '?', 'coeff': C_a_peg[i].copy()})
      for i in range(n_mo_b):
        occ = 1.0 if (i < n_beta) else 0.0
        MO_b.append({'ene': float(ene_b[i]), 'occup': occ, 'sym': 'a', 'type': '?', 'coeff': C_b_peg[i].copy()})
      ka = min(n_alpha, n_mo_a)
      kb = min(n_beta, n_mo_b)
      Pa = np.dot(C_a_file[:ka].T, C_a_file[:ka]) if (ka > 0) else np.zeros((tot_bas, tot_bas))
      Pb = np.dot(C_b_file[:kb].T, C_b_file[:kb]) if (kb > 0) else np.zeros((tot_bas, tot_bas))
      ref_dm_ao = Pa + Pb
      ref_sdm_ao = Pa - Pb
    else:
      for i in range(n_mo_a):
        occ = 2.0 if (i < n_alpha) else 0.0
        MO_0.append({'ene': float(ene_a[i]), 'occup': occ, 'sym': 'a', 'type': '?', 'coeff': C_a_peg[i].copy()})
      ka = min(n_alpha, n_mo_a)
      ref_dm_ao = 2.0 * np.dot(C_a_file[:ka].T, C_a_file[:ka]) if (ka > 0) else np.zeros((tot_bas, tot_bas))

  # Order any post-SCF density levels stored in the file
  ordered_levels = [lvl for lvl in _LEVEL_ORDER if (lvl in total_dens_offsets)]
  for lvl in total_dens_offsets:
    if (lvl not in ordered_levels):
      ordered_levels.append(lvl)

  non_scf_levels = [lvl for lvl in ordered_levels if (lvl != 'SCF')]
  has_mos = bool(MO_0 or MO_a)
  provider = None
  roots = [(0, 'SCF')]
  has_sdm = bool(MO_b) or bool(spin_dens_offsets)
  select_initial = True
  raw_dip = arrays.get('Dipole Moment')
  file_dip = (
    np.ascontiguousarray(raw_dip, dtype=np.float64)
    if ((raw_dip is not None) and (raw_dip.size == 3) and np.all(np.isfinite(raw_dip)))
    else None
  )
  single_state_dip = None

  if non_scf_levels or ((not has_mos) and ordered_levels):
    state_levels = list(ordered_levels)
    if has_mos and ('SCF' not in state_levels) and (ref_dm_ao is not None):
      state_levels.insert(0, 'Reference')
    dip_lvl = last_total_dens_level if (last_total_dens_level in state_levels) else (state_levels[-1] if state_levels else None)
    provider = FchkStateProvider(
      filepath, tot_bas, state_levels,
      total_dens_offsets, spin_dens_offsets,
      ref_dm=ref_dm_ao, ref_sdm=ref_sdm_ao,
      file_dipole=file_dip, dipole_level=dip_lvl,
    )
    if has_mos:
      roots = [(0, 'Canonical MOs')] + [
        (idx, '{0}: {1}'.format(idx, lvl)) for idx, lvl in enumerate(state_levels, start=1)
      ]
    else:
      roots = [(idx, '{0}: {1}'.format(idx, lvl)) for idx, lvl in enumerate(state_levels, start=1)]
      select_initial = False
  elif ('SCF' in spin_dens_offsets) and (not MO_b):
    provider = FchkStateProvider(
      filepath, tot_bas, [], total_dens_offsets, spin_dens_offsets,
      file_dipole=file_dip, dipole_level='SCF',
    )
  else:
    single_state_dip = file_dip

  job_toks = job_line.split()
  wf_lbl = job_toks[1] if (len(job_toks) >= 2) else 'SCF'

  file_info = {}
  fi_details = []
  if (len(job_toks) >= 1):
    fi_details.append(('Job type', job_toks[0]))
  if (len(job_toks) >= 2):
    file_info['method'] = job_toks[1]
  if (len(job_toks) >= 3):
    file_info['basis_name'] = ' '.join(job_toks[2:])
  if ('Charge' in scalars):
    file_info['charge'] = int(scalars['Charge'])
  if ('Multiplicity' in scalars):
    file_info['multiplicity'] = int(scalars['Multiplicity'])
  if ('Number of independent functions' in scalars):
    n_indep = int(scalars['Number of independent functions'])
    if (n_indep > 0) and (n_indep != tot_bas):
      file_info['n_mo'] = [n_indep]
  if ordered_levels:
    fi_details.append(('Density levels', ', '.join(ordered_levels)))
  route_raw = arrays.get('Route')
  if isinstance(route_raw, str):
    route_str = ' '.join(route_raw.split())
    if route_str:
      fi_details.append(('Route', route_str))
      r_low = route_str.lower()
      if ('gaussian' in r_low):
        file_info['program'] = 'Gaussian'
  if (file_dip is not None):
    fi_details.append(('Stored dipoles', 'permanent'))
  if fi_details:
    file_info['details'] = fi_details

  src = SourceInfo(filepath=filepath, format_id='fchk', extras={'file_info': file_info})
  orb = Orbitals(
    centers=centers,
    bf_meta=bf_meta,
    source=src,
    N_bas=[tot_bas],
    irrep=['a'],
    bf_scale=bf_scale,
  )
  orb.set_wavefunction(
    base_MO={0: MO_0, 'a': MO_a, 'b': MO_b},
    wf=wf_lbl,
    title=title,
    energy=energy,
    roots=roots,
    sdm=has_sdm,
    state_provider=provider,
    file_dipole=single_state_dip,
    select_initial=select_initial,
  )
  if (not select_initial) and roots:
    orb.get_orbitals('State', roots[0][0])
  return orb


FCHK_READER = ReaderSpec(
  format_id='fchk',
  display_name='Gaussian FCHK',
  kind='orbitals',
  detect=detect_fchk,
  read=read_fchk,
  extensions=('*.fchk', '*.fch'),
  priority=18,
)
