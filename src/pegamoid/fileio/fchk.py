################################################################################
# Gaussian Formatted Checkpoint (.fchk / .fch) reader and lazy state provider
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import math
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
from pegamoid.fileio.orca_json import OrcaNtoStateProvider

_Z_TO_SYMBOL = {z: (sym[0] + sym[1:].lower()) for sym, z in _SYMBOL_TO_Z.items() if (z > 0)}

_FCHK_HDR_TAIL_RE = re.compile(r'^\s+([IRCL])\s+(?:N=\s*(\d+)|(\S+))\s*$')
_DENS_KEY_RE = re.compile(r'^(Total|Spin)\s+(.+?)\s+Density$')
_QCHEM_TDM_RKS_RE = re.compile(r'^(Singlet|Triplet)\s+(\d+)\s+Transition\s+DM$')
_QCHEM_TDM_UKS_RE = re.compile(r'^(Alpha|Beta)\s+Excited\s+State\s+(\d+)\s+Transition\s+DM$')
_QCHEM_ST_RKS_RE = re.compile(r'^(Singlet|Triplet)\s+State\s+Density$')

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
  'ETran scalars',
  'ETran spin',
  'ETran state values',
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


def _read_fchk_float_array(filepath, offset, expected):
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
    raise FormatError('Truncated array in .fchk file (got {0}, expected {1})'.format(vals.size, expected))
  return vals


def _unpack_symmetric_matrix(vals, nbas):
  mat = np.zeros((nbas, nbas), dtype=np.float64)
  mat[np.tril_indices(nbas, 0)] = vals
  mat = mat + np.tril(mat, -1).T
  return mat


def _read_packed_symmetric_matrix(filepath, offset, count, nbas):
  expected = nbas * (nbas + 1) // 2
  if (count != expected):
    raise FormatError('Unexpected packed density size {0} (expected {1})'.format(count, expected))
  vals = _read_fchk_float_array(filepath, offset, expected)
  return _unpack_symmetric_matrix(vals, nbas)


def _detect_fchk_savento(ene_a, ene_b, n_alpha, n_beta, c_a_peg, c_b_peg=None):
  """Detect Gaussian Pop=(NTO,SaveNTO) eigenvalues stored in Alpha/Beta Orbital Energies.

  Returns None if canonical/regular orbitals; otherwise returns a dict with paired
  hole/particle NTOs (phase-uncorrelated) and UKS 2x-normalization correction if needed.
  """
  if (ene_a is None) or (len(ene_a) < 2) or (n_alpha < 1) or (n_alpha >= len(ene_a)):
    return None

  is_uhf = (ene_b is not None) and (c_b_peg is not None)
  channels = [('a', ene_a, n_alpha, c_a_peg)]
  if is_uhf:
    if (len(ene_b) < 2) or (n_beta < 1) or (n_beta >= len(ene_b)):
      return None
    channels.append(('b', ene_b, n_beta, c_b_peg))

  tol = 2e-5
  hole_sums = {}
  for ch_key, ene, n_occ, _ in channels:
    if np.any(ene < -1e-4):
      return None
    if (np.max(ene) <= 1e-4):
      hole_sums[ch_key] = 0.0
      continue
    # Non-decreasing up to n_occ - 1, non-increasing from n_occ
    if any((ene[i] > ene[i + 1] + tol) for i in range(n_occ - 1)):
      return None
    if any((ene[i] + tol < ene[i + 1]) for i in range(n_occ, len(ene) - 1)):
      return None
    if (n_occ > 1) and (ene[0] >= ene[n_occ - 1] - 1e-4):
      return None
    # Exact mirror symmetry across HOMO/LUMO boundary (ene[n_occ-1-k] == ene[n_occ+k])
    n_chk = min(n_occ, len(ene) - n_occ)
    for k in range(n_chk):
      eh = float(ene[n_occ - 1 - k])
      ep = float(ene[n_occ + k])
      if (abs(eh - ep) > max(tol, 2e-3 * max(abs(eh), abs(ep)))):
        return None
    hole_sums[ch_key] = float(np.sum(ene[:n_occ]))

  tot_hole = sum(hole_sums.values())
  if is_uhf:
    if not (0.5 <= tot_hole <= 3.0):
      return None
    # Gaussian 16 scales unrestricted SaveNTO eigenvalues by 2x (alpha+beta hole sum ~ 2.0)
    scale = 0.5 if (tot_hole >= 1.5) else 1.0
  else:
    if not (0.5 <= tot_hole <= 2.0):
      return None
    scale = 1.0

  parsed = {}
  for ch_key, ene, n_occ, c_peg in channels:
    n_pairs = min(n_occ, len(ene) - n_occ)
    part_l = []
    hole_l = []
    for k in range(n_pairs):
      wh = float(ene[n_occ - 1 - k]) * scale
      wp = float(ene[n_occ + k]) * scale
      hide = (max(abs(wh), abs(wp)) < 1e-6)
      hole_l.append({'ene': 0.0, 'occup': wh, 'sym': 'a', 'type': '?', 'coeff': c_peg[n_occ - 1 - k].copy(), 'hide': hide})
      part_l.append({'ene': 0.0, 'occup': wp, 'sym': 'a', 'type': '?', 'coeff': c_peg[n_occ + k].copy(), 'hide': hide})
    parsed[ch_key] = (part_l, hole_l)

  if is_uhf:
    part_a, hole_a = parsed['a']
    part_b, hole_b = parsed['b']
    merged = []
    for p, h in zip(part_a, hole_a):
      merged.append((max(abs(p['occup']), abs(h['occup'])), p, h))
    for p, h in zip(part_b, hole_b):
      merged.append((max(abs(p['occup']), abs(h['occup'])), p, h))
    merged.sort(key=lambda item: item[0], reverse=True)
    return {
      'unrestricted': True,
      'part_tot': [dict(p) for _, p, _ in merged],
      'hole_tot': [dict(h) for _, _, h in merged],
      'part_a': part_a,
      'hole_a': hole_a,
      'part_b': part_b,
      'hole_b': hole_b,
      'uks_scaled': (scale != 1.0),
    }

  part_0, hole_0 = parsed['a']
  return {
    'unrestricted': False,
    'part_tot': part_0,
    'hole_tot': hole_0,
    'part_a': None,
    'hole_a': None,
    'part_b': None,
    'hole_b': None,
    'uks_scaled': False,
  }


class FchkStateProvider(BaseStateProvider):

  def __init__(self, filepath, nbas, levels, total_offsets, spin_offsets,
               ref_dm=None, ref_sdm=None, file_dipole=None, dipole_level=None,
               ex_dens_source=None, tdm_source=None):
    self.filepath = filepath
    self.nbas = int(nbas)
    self.levels = list(levels)
    self.total_offsets = dict(total_offsets)
    self.spin_offsets = dict(spin_offsets)
    self._ref_dm = ref_dm
    self._ref_sdm = ref_sdm
    self._file_dipole = file_dipole
    self._dipole_level = dipole_level
    # Optional lazy excited-state density and transition DM descriptors:
    # ex_dens_source: dict level_name -> ('g16_ex', idx) or ('qchem_rks', off, cnt) or ('qchem_uks', off_a, cnt_a, off_b, cnt_b)
    # tdm_source: dict (r1, r2) -> ('g16_tdm', idx) or ('qchem_rks_tdm', off, cnt) or ('qchem_uks_tdm', off_a, cnt_a, off_b, cnt_b)
    self._ex_dens_source = dict(ex_dens_source or {})
    self._tdm_source = dict(tdm_source or {})
    self._g16_esd_offset = None
    self._g16_esd_count = 0
    self._g16_g2e_offset = None
    self._g16_g2e_count = 0
    self._g16_nstates = 0
    self._g16_esd_arr = None
    self._g16_g2e_arr = None
    self._cache_dm = {}
    self._cache_sdm = {}
    self._cache_tdm = {}

  def _load_g16_esd(self):
    if (self._g16_esd_arr is None) and (self._g16_esd_offset is not None):
      ntri = self.nbas * (self.nbas + 1) // 2
      raw = _read_fchk_float_array(self.filepath, self._g16_esd_offset, self._g16_esd_count)
      self._g16_esd_arr = raw.reshape((self._g16_nstates, 2, ntri))
    return self._g16_esd_arr

  def _load_g16_g2e(self):
    if (self._g16_g2e_arr is None) and (self._g16_g2e_offset is not None):
      raw = _read_fchk_float_array(self.filepath, self._g16_g2e_offset, self._g16_g2e_count)
      self._g16_g2e_arr = raw.reshape((self._g16_nstates, 2, self.nbas, self.nbas))
    return self._g16_g2e_arr

  def _get_dm(self, level):
    if (level in self._cache_dm):
      return self._cache_dm[level]
    if (level == 'Reference') and (self._ref_dm is not None):
      self._cache_dm[level] = self._ref_dm
      return self._ref_dm
    if (level in self._ex_dens_source):
      src = self._ex_dens_source[level]
      kind = src[0]
      if (kind == 'g16_ex'):
        esd = self._load_g16_esd()
        idx = src[1]
        dm_a = _unpack_symmetric_matrix(esd[idx, 0], self.nbas)
        dm_b = _unpack_symmetric_matrix(esd[idx, 1], self.nbas)
        mat = dm_a + dm_b
        self._cache_dm[level] = mat
        sdm = dm_a - dm_b
        self._cache_sdm[level] = None if np.allclose(sdm, 0.0, atol=1e-10) else sdm
        return mat
      if (kind == 'qchem_rks'):
        mat = _read_packed_symmetric_matrix(self.filepath, src[1], src[2], self.nbas)
        self._cache_dm[level] = mat
        self._cache_sdm[level] = None
        return mat
      if (kind == 'qchem_uks'):
        dm_a = _read_packed_symmetric_matrix(self.filepath, src[1], src[2], self.nbas)
        dm_b = _read_packed_symmetric_matrix(self.filepath, src[3], src[4], self.nbas)
        mat = dm_a + dm_b
        self._cache_dm[level] = mat
        sdm = dm_a - dm_b
        self._cache_sdm[level] = None if np.allclose(sdm, 0.0, atol=1e-10) else sdm
        return mat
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
    if (level in self._ex_dens_source):
      self._get_dm(level)
      return self._cache_sdm.get(level)
    if (level not in self.spin_offsets):
      self._cache_sdm[level] = None
      return None
    off, cnt = self.spin_offsets[level]
    mat = _read_packed_symmetric_matrix(self.filepath, off, cnt, self.nbas)
    self._cache_sdm[level] = mat
    return mat

  def _get_tdm_pair(self, pair):
    if (pair in self._cache_tdm):
      return self._cache_tdm[pair]
    src = self._tdm_source.get(pair)
    if (src is None):
      return (None, None)
    kind = src[0]
    if (kind == 'g16_tdm'):
      g2e = self._load_g16_g2e()
      idx = src[1]
      inv_s2 = 1.0 / math.sqrt(2.0)
      ta = g2e[idx, 0] * inv_s2
      tb = g2e[idx, 1] * inv_s2
      tdm = ta + tb
      tsdm = ta - tb
      if np.allclose(tsdm, 0.0, atol=1e-10):
        tsdm = None
      res = (tdm, tsdm)
    elif (kind == 'qchem_rks_tdm'):
      raw = _read_fchk_float_array(self.filepath, src[1], src[2]).reshape((self.nbas, self.nbas))
      # Q-Chem stores Transition DM as (particle, hole); transpose to Pegamoid (hole, particle)
      res = (raw.T.copy(), None)
    elif (kind == 'qchem_uks_tdm'):
      ta = _read_fchk_float_array(self.filepath, src[1], src[2]).reshape((self.nbas, self.nbas)).T
      tb = _read_fchk_float_array(self.filepath, src[3], src[4]).reshape((self.nbas, self.nbas)).T
      tdm = (ta + tb).copy()
      tsdm = (ta - tb).copy()
      if np.allclose(tsdm, 0.0, atol=1e-10):
        tsdm = None
      res = (tdm, tsdm)
    else:
      res = (None, None)
    self._cache_tdm[pair] = res
    return res

  def get_state_matrices(self, density, root, wf='SCF', roots=(),
                         base_MO=None, tp_act=(), sdm_available=False, _ctx=None):
    base_density = normalize_density_label(density)
    if (base_density == 'State'):
      if (root == 0) or (not self.levels):
        return {'algo': 'non'}
      lvl = self.levels[int(root) - 1]
      dm = self._get_dm(lvl).ravel()
      s_mat = self._get_sdm(lvl)
      sdm = s_mat.ravel() if (s_mat is not None) else False
      return {'algo': 'eigsort', 'dm': dm, 'sdm': sdm, 'ao_basis': True}

    if (base_density == 'Spin'):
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

    if (base_density == 'Difference') and isinstance(root, (tuple, list)) and (len(root) == 2):
      lvl1 = self.levels[int(root[0]) - 1]
      lvl2 = self.levels[int(root[1]) - 1]
      dm = (self._get_dm(lvl2) - self._get_dm(lvl1)).ravel()
      s1 = self._get_sdm(lvl1)
      s2 = self._get_sdm(lvl2)
      sdm = (s2 - s1).ravel() if ((s1 is not None) and (s2 is not None)) else False
      return {'algo': 'eigsort', 'dm': dm, 'sdm': sdm, 'ao_basis': True}

    if base_density.startswith('Transition') and isinstance(root, (tuple, list)) and (len(root) == 2):
      r1, r2 = int(root[0]), int(root[1])
      transpose = False
      if (r1 > r2):
        r1, r2 = r2, r1
        transpose = True
      tdm, tsdm = self._get_tdm_pair((r1, r2))
      fact = 0
      if ('(alpha)' in base_density):
        fact = 1
      elif ('(beta)' in base_density):
        fact = -1
      if (fact == 0):
        if (tdm is None):
          return {'algo': 'non'}
        mat = tdm
      else:
        if (tdm is None) and (tsdm is None):
          return {'algo': 'non'}
        z = np.zeros_like(tdm if (tdm is not None) else tsdm)
        mat = ((tdm if (tdm is not None) else z) + fact * (tsdm if (tsdm is not None) else z)) / math.sqrt(2.0)
      return {'algo': 'svd', 'dm': mat, 'sdm': False, 'transpose': transpose, 'ao_basis': True}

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
  g16_esd_loc = None
  g16_g2e_loc = None
  qchem_gs_rks = None
  qchem_gs_uks = [None, None]  # [alpha, beta]
  qchem_ex_rks = []            # list of (kind, offset, count)
  qchem_ex_uks_a = []          # list of (offset, count)
  qchem_ex_uks_b = []          # list of (offset, count)
  qchem_tdm_rks = []           # list of (kind, state_num, offset, count)
  qchem_tdm_uks = {}           # state_num -> [alpha_loc, beta_loc]
  is_qchem_fchk = False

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
      arr_offset = f.tell()

      def _skip_block():
        nonlocal pending_line
        while True:
          ln = f.readline()
          if (ln == ''):
            break
          if (_parse_fchk_header_line(ln) is not None):
            pending_line = ln
            break

      m_dens = _DENS_KEY_RE.match(key)
      if (m_dens is not None) and (dtype == 'R'):
        kind_d, lvl_d = (m_dens.group(1), m_dens.group(2).strip())
        if (kind_d == 'Total'):
          total_dens_offsets[lvl_d] = (arr_offset, cnt)
          last_total_dens_level = lvl_d
        else:
          spin_dens_offsets[lvl_d] = (arr_offset, cnt)
        _skip_block()
        continue

      if (key == 'Excited state densities') and (dtype == 'R') and (cnt > 0):
        g16_esd_loc = (arr_offset, cnt)
        _skip_block()
        continue
      if (key == 'G to E trans densities') and (dtype == 'R') and (cnt > 0):
        g16_g2e_loc = (arr_offset, cnt)
        _skip_block()
        continue
      if (key == 'Ground State Density') and (dtype == 'R') and (cnt > 0):
        qchem_gs_rks = (arr_offset, cnt)
        is_qchem_fchk = True
        _skip_block()
        continue
      if (key == 'Alpha Ground State Density') and (dtype == 'R') and (cnt > 0):
        qchem_gs_uks[0] = (arr_offset, cnt)
        is_qchem_fchk = True
        _skip_block()
        continue
      if (key == 'Beta Ground State Density') and (dtype == 'R') and (cnt > 0):
        qchem_gs_uks[1] = (arr_offset, cnt)
        is_qchem_fchk = True
        _skip_block()
        continue
      if (key == 'Alpha Excited State Density') and (dtype == 'R') and (cnt > 0):
        qchem_ex_uks_a.append((arr_offset, cnt))
        is_qchem_fchk = True
        _skip_block()
        continue
      if (key == 'Beta Excited State Density') and (dtype == 'R') and (cnt > 0):
        qchem_ex_uks_b.append((arr_offset, cnt))
        is_qchem_fchk = True
        _skip_block()
        continue
      m_qst = _QCHEM_ST_RKS_RE.match(key)
      if (m_qst is not None) and (dtype == 'R') and (cnt > 0):
        qchem_ex_rks.append((m_qst.group(1), arr_offset, cnt))
        is_qchem_fchk = True
        _skip_block()
        continue
      m_qtd_r = _QCHEM_TDM_RKS_RE.match(key)
      if (m_qtd_r is not None) and (dtype == 'R') and (cnt > 0):
        qchem_tdm_rks.append((m_qtd_r.group(1), int(m_qtd_r.group(2)), arr_offset, cnt))
        is_qchem_fchk = True
        _skip_block()
        continue
      m_qtd_u = _QCHEM_TDM_UKS_RE.match(key)
      if (m_qtd_u is not None) and (dtype == 'R') and (cnt > 0):
        sp_idx = 0 if (m_qtd_u.group(1) == 'Alpha') else 1
        st_num = int(m_qtd_u.group(2))
        qchem_tdm_uks.setdefault(st_num, [None, None])[sp_idx] = (arr_offset, cnt)
        is_qchem_fchk = True
        _skip_block()
        continue
      if (key in ('Dipole_Data', 'Alpha NTO coefficients', 'Beta NTO coefficients')):
        is_qchem_fchk = True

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
        _skip_block()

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
  C_a_peg = None
  C_b_peg = None
  ene_a = None
  ene_b = None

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

  # Detect Gaussian Pop=(NTO,SaveNTO) eigenvalues in Alpha/Beta Orbital Energies
  savento_info = _detect_fchk_savento(
    ene_a, (ene_b if (beta_raw is not None) else None),
    n_alpha, n_beta, C_a_peg, (C_b_peg if (beta_raw is not None) else None),
  )

  # Check for Gaussian 16 excited-state / transition densities or Q-Chem excited-state / transition DMs
  ntri = tot_bas * (tot_bas + 1) // 2
  n_g16_ex = int(scalars.get('Number of excited states', 0))
  has_g16_tdm = (
    (n_g16_ex >= 1) and (tot_bas > 0)
    and (g16_g2e_loc is not None) and (g16_g2e_loc[1] == n_g16_ex * 2 * tot_bas * tot_bas)
    and (g16_esd_loc is not None) and (g16_esd_loc[1] == n_g16_ex * 2 * ntri)
  )
  has_qchem_td = (
    (tot_bas > 0) and (
      bool(qchem_tdm_rks)
      or any((v[0] is not None and v[1] is not None) for v in qchem_tdm_uks.values())
    )
  )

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
  has_tdm = False
  has_tsdm = False
  have_tdm_mat = None
  select_initial = True
  nto_only = False
  nto_phase_consistent = True
  raw_dip = arrays.get('Dipole Moment')
  file_dip = (
    np.ascontiguousarray(raw_dip, dtype=np.float64)
    if ((raw_dip is not None) and (raw_dip.size == 3) and np.all(np.isfinite(raw_dip)))
    else None
  )
  single_state_dip = None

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

  if has_g16_tdm:
    # Gaussian 16 TD-DFT/CIS with Excited state densities + G to E trans densities
    e_scf = scalars.get('SCF Energy')
    etran_vals = arrays.get('ETran state values')
    etran_mat = None
    if (etran_vals is not None) and (etran_vals.size >= n_g16_ex) and ((etran_vals.size % n_g16_ex) == 0):
      etran_mat = etran_vals.reshape((n_g16_ex, etran_vals.size // n_g16_ex))
    state_levels = []
    ex_dens_src = {}
    tdm_src = {}
    gs_lvl = 'SCF' if ('SCF' in total_dens_offsets) else 'Reference'
    state_levels.append(gs_lvl)
    gs_lbl = '1: SCF: {0:.6f}'.format(float(e_scf)) if (e_scf is not None) else '1: SCF'
    state_roots = [(1, gs_lbl)]
    for k in range(n_g16_ex):
      lvl_k = 'TD {0}'.format(k + 1)
      idx_r = k + 2
      state_levels.append(lvl_k)
      ex_dens_src[lvl_k] = ('g16_ex', k)
      tdm_src[(1, idx_r)] = ('g16_tdm', k)
      if (etran_mat is not None):
        lbl_k = '{0}: TD {1}: {2:.6f}'.format(idx_r, k + 1, float(etran_mat[k, 0]))
      else:
        lbl_k = '{0}: TD {1}'.format(idx_r, k + 1)
      state_roots.append((idx_r, lbl_k))
    # Preserve relaxed / post-SCF density levels (e.g. 'CI' from Density=Current)
    # alongside the unrelaxed excited-state densities ('CI Rho(1)' duplicates the target root).
    for extra_lvl in ordered_levels:
      if extra_lvl in ('SCF', 'CI Rho(1)'):
        continue
      idx_r = len(state_levels) + 1
      state_levels.append(extra_lvl)
      state_roots.append((idx_r, '{0}: {1}'.format(idx_r, extra_lvl)))
    n_rt = len(state_levels)
    have_tdm_mat = np.zeros((n_rt, n_rt), dtype=bool)
    for (r1, r2) in tdm_src:
      have_tdm_mat[r1 - 1, r2 - 1] = True
      have_tdm_mat[r2 - 1, r1 - 1] = True
    has_tdm = True
    has_tsdm = bool(MO_b)
    dip_lvl = last_total_dens_level if (last_total_dens_level in state_levels) else None
    provider = FchkStateProvider(
      filepath, tot_bas, state_levels,
      total_dens_offsets, spin_dens_offsets,
      ref_dm=ref_dm_ao, ref_sdm=ref_sdm_ao,
      file_dipole=file_dip, dipole_level=dip_lvl,
      ex_dens_source=ex_dens_src, tdm_source=tdm_src,
    )
    provider._g16_esd_offset, provider._g16_esd_count = g16_esd_loc
    provider._g16_g2e_offset, provider._g16_g2e_count = g16_g2e_loc
    provider._g16_nstates = n_g16_ex
    if (savento_info is not None):
      # Alpha MO coefficients were overwritten by Pop=SaveNTO; start cleanly on 1: SCF
      roots = state_roots
      select_initial = False
      fi_details.append(('Saved NTOs', 'Present in MOs (using exact G-to-E transition densities)'))
    else:
      roots = [(0, 'Canonical MOs')] + state_roots
  elif has_qchem_td:
    # Q-Chem 7 GUI=2 fchk with Excited State Densities and Transition DMs
    state_levels = []
    ex_dens_src = {}
    tdm_src = {}
    if (qchem_gs_uks[0] is not None) and (qchem_gs_uks[1] is not None):
      state_levels.append('GS')
      ex_dens_src['GS'] = ('qchem_uks', qchem_gs_uks[0][0], qchem_gs_uks[0][1], qchem_gs_uks[1][0], qchem_gs_uks[1][1])
      has_sdm = True
    elif (qchem_gs_rks is not None):
      state_levels.append('GS')
      ex_dens_src['GS'] = ('qchem_rks', qchem_gs_rks[0], qchem_gs_rks[1])
    elif ('SCF' in total_dens_offsets):
      state_levels.append('SCF')
    else:
      state_levels.append('Reference')
    state_roots = [(1, '1: SCF')]

    if qchem_tdm_rks:
      ex_by_kind = {}
      for kind_k, off_k, cnt_k in qchem_ex_rks:
        ex_by_kind.setdefault(kind_k, []).append((off_k, cnt_k))
      for kind_k, st_num, off_t, cnt_t in qchem_tdm_rks:
        idx_r = len(state_levels) + 1
        lvl_k = '{0} {1}'.format(kind_k, st_num)
        state_levels.append(lvl_k)
        ex_list = ex_by_kind.get(kind_k, [])
        if (1 <= st_num <= len(ex_list)):
          ex_dens_src[lvl_k] = ('qchem_rks', ex_list[st_num - 1][0], ex_list[st_num - 1][1])
        else:
          ex_dens_src[lvl_k] = ex_dens_src.get('GS') or ('qchem_rks', qchem_gs_rks[0], qchem_gs_rks[1])
        tdm_src[(1, idx_r)] = ('qchem_rks_tdm', off_t, cnt_t)
        state_roots.append((idx_r, '{0}: {1}'.format(idx_r, lvl_k)))
    else:
      for st_num in sorted(qchem_tdm_uks.keys()):
        la, lb = qchem_tdm_uks[st_num]
        if (la is None) or (lb is None):
          continue
        idx_r = len(state_levels) + 1
        lvl_k = 'TD {0}'.format(st_num)
        state_levels.append(lvl_k)
        if (1 <= st_num <= min(len(qchem_ex_uks_a), len(qchem_ex_uks_b))):
          oa, ca = qchem_ex_uks_a[st_num - 1]
          ob, cb = qchem_ex_uks_b[st_num - 1]
          ex_dens_src[lvl_k] = ('qchem_uks', oa, ca, ob, cb)
        tdm_src[(1, idx_r)] = ('qchem_uks_tdm', la[0], la[1], lb[0], lb[1])
        state_roots.append((idx_r, '{0}: {1}'.format(idx_r, lvl_k)))
      has_tsdm = True
      has_sdm = True

    n_rt = len(state_levels)
    have_tdm_mat = np.zeros((n_rt, n_rt), dtype=bool)
    for (r1, r2) in tdm_src:
      have_tdm_mat[r1 - 1, r2 - 1] = True
      have_tdm_mat[r2 - 1, r1 - 1] = True
    has_tdm = bool(tdm_src)
    provider = FchkStateProvider(
      filepath, tot_bas, state_levels,
      total_dens_offsets, spin_dens_offsets,
      ref_dm=ref_dm_ao, ref_sdm=ref_sdm_ao,
      file_dipole=file_dip, dipole_level=None,
      ex_dens_source=ex_dens_src, tdm_source=tdm_src,
    )
    roots = ([(0, 'Canonical MOs')] + state_roots) if has_mos else state_roots
    if (not has_mos):
      select_initial = False
  elif (savento_info is not None):
    # Standalone Gaussian Pop=(NTO,SaveNTO) .fchk (no G-to-E transition densities)
    nto_only = True
    nto_phase_consistent = False
    has_tdm = True
    has_tsdm = bool(savento_info['unrestricted'])
    has_sdm = False
    wf_lbl = 'NTO'
    file_info['method'] = 'NTO ({0})'.format(job_toks[1]) if (len(job_toks) >= 2) else 'NTO'
    roots = [(0, 'Saved NTO')]
    provider = OrcaNtoStateProvider(
      part_tot=savento_info['part_tot'],
      hole_tot=savento_info['hole_tot'],
      part_a=savento_info['part_a'],
      hole_a=savento_info['hole_a'],
      part_b=savento_info['part_b'],
      hole_b=savento_info['hole_b'],
    )
    MO_0 = []
    MO_a = savento_info['part_tot']
    MO_b = savento_info['hole_tot']
  elif non_scf_levels or ((not has_mos) and ordered_levels):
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

  if ordered_levels and (not nto_only):
    fi_details.append(('Density levels', ', '.join(ordered_levels)))
  route_raw = arrays.get('Route')
  if isinstance(route_raw, str):
    route_str = ' '.join(route_raw.split())
    if route_str:
      fi_details.append(('Route', route_str))
      r_low = route_str.lower()
      if ('gaussian' in r_low):
        file_info['program'] = 'Gaussian'
  if is_qchem_fchk and ('program' not in file_info):
    file_info['program'] = 'Q-Chem'
  elif has_g16_tdm and ('program' not in file_info):
    file_info['program'] = 'Gaussian'
  has_stored_dip = (
    (file_dip is not None) and (not nto_only)
    and ((single_state_dip is not None) or ((provider is not None) and (getattr(provider, '_dipole_level', None) is not None)))
  )
  if has_stored_dip:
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
    tdm=has_tdm,
    tsdm=has_tsdm,
    have_tdm=have_tdm_mat,
    state_provider=provider,
    file_dipole=single_state_dip,
    nto_only=nto_only,
    nto_phase_consistent=nto_phase_consistent,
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
