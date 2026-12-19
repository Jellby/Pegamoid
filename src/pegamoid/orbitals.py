################################################################################
# Format-agnostic orbital and volumetric grid data classes for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import csv
import re
import math
import hashlib
from collections import OrderedDict
from fractions import Fraction
from itertools import zip_longest
import numpy as np

from pegamoid.functions import isEmpty
from pegamoid.compute import (
  eval_ao, eval_mo_coeffs, eval_dens,
  eval_esp, build_esp_hermite_data, eval_grid_esp_fft, eval_grid_esp_periodic,
)

_SPH_C_CACHE = {}

angstrom = 1.88972612590 # = 1 / 0.529177210544
au_to_debye = 2.5417464739297717 # CODATA-2022: e * a_0 * c * 10^21

# Atomic radii are only available up to Z=109 in VTK, apparently
maxZ = 109

# Symmetry multiplication table
symmult = np.array([
  [0, 1, 2, 3, 4, 5, 6, 7],
  [1, 0, 3, 2, 5, 4, 7, 6],
  [2, 3, 0, 1, 6, 7, 4, 5],
  [3, 2, 1, 0, 7, 6, 5, 4],
  [4, 5, 6, 7, 0, 1, 2, 3],
  [5, 4, 7, 6, 1, 0, 3, 2],
  [6, 7, 4, 5, 2, 3, 0, 1],
  [7, 6, 5, 4, 3, 2, 1, 0],
])

_ANG_LETTERS = 'spdfghiklmnoqrtuvwxyz'


def _ang_letter(l):
  if (0 <= l < len(_ANG_LETTERS)):
    return _ANG_LETTERS[l]
  return '({0})'.format(l)


def cartesian_m(lx, ly, lz):
  lx_i = int(lx)
  ly_i = int(ly)
  lz_i = int(lz)
  l = lx_i + ly_i + lz_i
  t = ly_i + lz_i
  return (t * (t + 1)) // 2 + lz_i - l


def m_to_cartesian_exponents(l, m):
  l_i = int(l)
  m_i = int(m)
  ly_t = int(np.floor((np.sqrt(8 * (m_i + l_i) + 1) - 1) / 2))
  lz = m_i + l_i - (ly_t * (ly_t + 1)) // 2
  lx = l_i - ly_t
  ly = ly_t - lz
  return (lx, ly, lz)


def _double_fact_odd(k):
  k_i = int(k)
  if (k_i <= 1):
    return 1
  return math.factorial(2 * k_i) // ((2 ** k_i) * math.factorial(k_i))


def cartesian_norm_factor(lx, ly, lz):
  nx = _double_fact_odd(lx)
  ny = _double_fact_odd(ly)
  nz = _double_fact_odd(lz)
  return 1.0 / math.sqrt(float(nx * ny * nz))


def _format_basis_shell_comp(s_1, l, m, tl, is_cart):
  if (l == 0):
    comp = ''
  elif is_cart:
    lx, ly, lz = m_to_cartesian_exponents(l, m)
    comp = ('x' * lx) + ('y' * ly) + ('z' * lz)
  elif (l == 1):
    comp = {-1: 'y', 0: 'z', 1: 'x'}.get(m, str(m))
  else:
    sgn = '+' if (m > 0) else ('-' if (m < 0) else '')
    comp = '{0}{1}'.format(abs(m), sgn)
  l_let = _ang_letter(l)
  if (tl != l):
    return '{0}{1}{2} ({0}{3})'.format(s_1 + tl, l_let, comp, _ang_letter(tl))
  return '{0}{1}{2}'.format(s_1 + l, l_let, comp)


def clean_center_label(name):
  return re.sub(r'\s*:\s*', ':', ' '.join(str(name).split()))


_clean_center_label = clean_center_label


def normalize_coeff_dtype(coeff, eps=0.0):
  arr = np.asarray(coeff)
  if np.iscomplexobj(arr):
    if np.any(np.abs(arr.imag) > float(eps)):
      return np.ascontiguousarray(arr, dtype=np.complex128)
    return np.ascontiguousarray(arr.real, dtype=np.float64)
  return np.ascontiguousarray(arr, dtype=np.float64)


def _normalize_coeff_rows(mat, eps=0.0):
  arr = np.asarray(mat)
  n_rows = arr.shape[0]
  if (n_rows == 0):
    return []
  if np.iscomplexobj(arr):
    has_im = (np.max(np.abs(arr.imag), axis=1) > float(eps)) if (arr.shape[1] > 0) else np.zeros(n_rows, dtype=bool)
    c_mat = np.ascontiguousarray(arr, dtype=np.complex128) if np.any(has_im) else None
    r_mat = np.ascontiguousarray(arr.real, dtype=np.float64) if (not np.all(has_im)) else None
    return [(c_mat[i].copy() if has_im[i] else r_mat[i].copy()) for i in range(n_rows)]
  r_mat = np.ascontiguousarray(arr, dtype=np.float64)
  return [r_mat[i].copy() for i in range(n_rows)]


def is_complex_orbital(orb_entry, eps=0.0):
  if (not isinstance(orb_entry, dict)):
    return False
  if ('coeff' in orb_entry) and (orb_entry['coeff'] is not None):
    c = np.asarray(orb_entry['coeff'])
    return bool(np.iscomplexobj(c) and np.any(np.abs(c.imag) > float(eps)))
  return bool(orb_entry.get('complex', False))


_DENSITY_LABEL_MAP = {
  'State (SF)': ('State', False),
  'Spin (SF)': ('Spin', False),
  'Difference (SF)': ('Difference', False),
  'Transition (SF)': ('Transition', False),
  'Transition (SF, alpha)': ('Transition (alpha)', False),
  'Transition (SF, beta)': ('Transition (beta)', False),
  'State (SO)': ('State', True),
  'Difference (SO)': ('Difference', True),
  'Transition (SO)': ('Transition', True),
}


def parse_density_label(density):
  s = str(density or '')
  if (s in _DENSITY_LABEL_MAP):
    return _DENSITY_LABEL_MAP[s]
  return (s, False)


def normalize_density_label(density):
  return parse_density_label(density)[0]


def is_so_density_label(density):
  return parse_density_label(density)[1]


def _matrix_inv_sqrt(S, rcond=1e-10):
  S_sym = 0.5 * (S + S.T)
  if (S_sym.shape[0] == 0):
    return np.zeros((0, 0), dtype=np.float64)
  w, v = np.linalg.eigh(S_sym)
  max_w = float(np.max(w))
  if (max_w <= 0.0):
    return np.zeros_like(S_sym)
  thr = rcond * max_w
  inv_sqrt_w = np.where(w > thr, 1.0 / np.sqrt(np.maximum(w, thr)), 0.0)
  X = np.dot(v * inv_sqrt_w[np.newaxis, :], v.T)
  return 0.5 * (X + X.T)


def _matrix_sqrt(S, rcond=1e-10):
  S_sym = 0.5 * (S + S.T)
  if (S_sym.shape[0] == 0):
    return np.zeros((0, 0), dtype=np.float64)
  w, v = np.linalg.eigh(S_sym)
  max_w = float(np.max(w))
  if (max_w <= 0.0):
    return np.zeros_like(S_sym)
  thr = rcond * max_w
  sqrt_w = np.where(w > thr, np.sqrt(np.maximum(w, 0.0)), 0.0)
  X = np.dot(v * sqrt_w[np.newaxis, :], v.T)
  return 0.5 * (X + X.T)


def _expand_r2_power(p):
  if (p <= 0):
    return [(1.0, 0, 0, 0)]
  terms = []
  p_fact = math.factorial(p)
  for kx in range(p + 1):
    fx = math.factorial(kx)
    for ky in range(p - kx + 1):
      kz = p - kx - ky
      mult = float(p_fact // (fx * math.factorial(ky) * math.factorial(kz)))
      terms.append((mult, 2 * kx, 2 * ky, 2 * kz))
  return terms


def nuclear_charge_center(centers, geomcenter=None):
  all_q = []
  pos_q_sum = 0.0
  pos_r_sum = np.zeros(3, dtype=np.float64)
  tot_q = 0.0
  for c in (centers or ()):
    q = float(c.get('charge', c.get('Z', 0.0)))
    xyz = np.asarray(c['xyz'], dtype=np.float64)
    all_q.append((q, xyz))
    tot_q += q
    if (q > 0.0):
      pos_q_sum += q
      pos_r_sum += q * xyz
  if (pos_q_sum > 1e-12):
    r0 = pos_r_sum / pos_q_sum
  elif (geomcenter is not None):
    r0 = np.asarray(geomcenter, dtype=np.float64).copy()
  elif centers:
    coords = np.array([c['xyz'] for c in centers], dtype=np.float64)
    r0 = 0.5 * (np.amin(coords, axis=0) + np.amax(coords, axis=0))
  else:
    r0 = np.zeros(3, dtype=np.float64)
  nuc_dip = np.zeros(3, dtype=np.float64)
  for q, xyz in all_q:
    if (q != 0.0):
      nuc_dip += q * (xyz - r0)
  return (r0, nuc_dip, float(tot_q))


def signed_charge_center(r0, nuc_dip, tot_q, nelec, r_exp, charge_tol=0.05):
  """Return (is_charged, net_charge, center_of_charge) including nuclei and electrons."""
  q_net = float(tot_q) - float(nelec)
  if (abs(q_net) <= charge_tol):
    return (False, 0.0, np.ascontiguousarray(r0, dtype=np.float64))
  el_dip = -(np.asarray(r_exp, dtype=np.float64) - float(nelec) * np.asarray(r0, dtype=np.float64))
  r_coc = np.asarray(r0, dtype=np.float64) + (np.asarray(nuc_dip, dtype=np.float64) + el_dip) / q_net
  return (True, float(q_net), np.ascontiguousarray(r_coc, dtype=np.float64))


def decompose_complex_dipole(vec_au, tol=1e-3):
  v = np.asarray(vec_au)
  if (not np.iscomplexobj(v)) or (float(np.max(np.abs(v.imag))) <= 1e-12):
    vr = np.ascontiguousarray(v.real, dtype=np.float64)
    return {
      'is_complex': False,
      'is_elliptical': False,
      'phase': 0.0,
      'major_au': vr.copy(),
      'minor_au': np.zeros(3, dtype=np.float64),
      'norm_au': float(np.linalg.norm(vr)),
    }
  a = np.asarray(v.real, dtype=np.float64)
  b = np.asarray(v.imag, dtype=np.float64)
  aa = float(np.dot(a, a))
  bb = float(np.dot(b, b))
  ab = float(np.dot(a, b))
  mag = math.sqrt(max(0.0, aa + bb))
  if (mag <= 1e-15):
    return {
      'is_complex': True,
      'is_elliptical': False,
      'phase': 0.0,
      'major_au': np.zeros(3, dtype=np.float64),
      'minor_au': np.zeros(3, dtype=np.float64),
      'norm_au': 0.0,
    }
  theta = 0.5 * math.atan2(2.0 * ab, aa - bb)
  u1 = a * math.cos(theta) + b * math.sin(theta)
  u2 = -a * math.sin(theta) + b * math.cos(theta)
  if (float(np.dot(u1, u1)) < float(np.dot(u2, u2))):
    theta += 0.5 * math.pi
    u1, u2 = u2, -u1
  if (theta <= -0.5 * math.pi):
    theta += math.pi
    u1, u2 = -u1, -u2
  elif (theta > 0.5 * math.pi):
    theta -= math.pi
    u1, u2 = -u1, -u2
  n1 = float(np.linalg.norm(u1))
  n2 = float(np.linalg.norm(u2))
  is_ellip = bool(n2 > float(tol) * max(n1, 1e-15))
  if (not is_ellip):
    u2 = np.zeros(3, dtype=np.float64)
  return {
    'is_complex': True,
    'is_elliptical': is_ellip,
    'phase': float(theta),
    'major_au': np.ascontiguousarray(u1, dtype=np.float64),
    'minor_au': np.ascontiguousarray(u2, dtype=np.float64),
    'norm_au': mag,
  }


def normalize_dipole_mode(mode):
  if (mode is None) or (mode is False):
    return 'none'
  if (mode is True):
    return 'auto'
  s = str(mode).strip().lower().replace('-', '_')
  if (s in ('', 'none', 'off', 'false', '0')):
    return 'none'
  if (s in ('auto', 'true', '1')):
    return 'auto'
  if (s in ('file', 'from_file', 'from file', 'stored')):
    return 'file'
  if (s in ('computed', 'analytical', 'grid', 'calc')):
    return 'computed'
  raise ValueError('Unknown dipole mode {0!r} (choose from none, file, computed, auto)'.format(mode))


def _build_dipole_dict(kind, r0, vec_au, nuc_au=None, el_au=None, method='computed',
                       charge=0.0, is_charged=False):
  v = np.asarray(vec_au)
  if np.iscomplexobj(v) and (float(np.max(np.abs(v.imag))) <= 1e-12):
    v = np.ascontiguousarray(v.real, dtype=np.float64)
  elif np.iscomplexobj(v):
    v = np.ascontiguousarray(v, dtype=np.complex128)
  else:
    v = np.ascontiguousarray(v, dtype=np.float64)
  dec = decompose_complex_dipole(v)
  if (el_au is None):
    el_v = None if (str(method) == 'file') else v.copy()
  else:
    el_v = np.asarray(el_au).copy()
    if np.iscomplexobj(el_v) and (float(np.max(np.abs(el_v.imag))) <= 1e-12):
      el_v = np.ascontiguousarray(el_v.real, dtype=np.float64)
  return {
    'kind': str(kind),
    'method': str(method),
    'origin': np.ascontiguousarray(r0, dtype=np.float64),
    'vector_au': v,
    'vector_debye': v * au_to_debye,
    'magnitude_au': dec['norm_au'],
    'magnitude_debye': dec['norm_au'] * au_to_debye,
    'is_complex': dec['is_complex'],
    'is_elliptical': dec['is_elliptical'],
    'phase': dec['phase'],
    'major_au': dec['major_au'],
    'minor_au': dec['minor_au'],
    'nuclear_au': (None if (nuc_au is None) else np.ascontiguousarray(nuc_au, dtype=np.float64)),
    'electronic_au': el_v,
    'charge': float(charge),
    'is_charged': bool(is_charged),
  }


def format_dipole_summary(dip):
  if (dip is None):
    return ''
  kind = dip['kind']
  lbl = {'permanent': 'Dipole', 'difference': u'ΔDipole', 'transition': 'Trans. dipole'}.get(kind, 'Dipole')
  tags = []
  if dip.get('is_elliptical'):
    n1 = float(np.linalg.norm(dip['major_au']))
    n2 = float(np.linalg.norm(dip['minor_au']))
    tags.append('circular' if (n1 > 0.0 and abs(n1 - n2) <= 0.05 * n1) else 'elliptical')
  if (dip.get('method') == 'computed'):
    tags.append('computed')
  sfx = (', ' + ', '.join(tags)) if tags else ''
  return '{0}: {1:.3f} D ({2:.4f} a.u.{3})'.format(lbl, dip['magnitude_debye'], dip['magnitude_au'], sfx)


def format_dipole_tooltip(dip):
  if (dip is None):
    return 'Select dipole or transition dipole moment display'
  hdr = format_dipole_summary(dip)
  v_au = np.asarray(dip['vector_au'])
  v_d = np.asarray(dip['vector_debye'])
  if dip.get('is_complex'):
    lines = [
      hdr,
      'Re: ({0:+.3f}, {1:+.3f}, {2:+.3f}) D  |  ({3:+.4f}, {4:+.4f}, {5:+.4f}) a.u.'.format(
        float(v_d.real[0]), float(v_d.real[1]), float(v_d.real[2]),
        float(v_au.real[0]), float(v_au.real[1]), float(v_au.real[2]),
      ),
      'Im: ({0:+.3f}, {1:+.3f}, {2:+.3f}) D  |  ({3:+.4f}, {4:+.4f}, {5:+.4f}) a.u.'.format(
        float(v_d.imag[0]), float(v_d.imag[1]), float(v_d.imag[2]),
        float(v_au.imag[0]), float(v_au.imag[1]), float(v_au.imag[2]),
      ),
    ]
  else:
    vr_d = np.real(v_d)
    vr_au = np.real(v_au)
    lines = [
      hdr,
      '({0:+.3f}, {1:+.3f}, {2:+.3f}) D  |  ({3:+.4f}, {4:+.4f}, {5:+.4f}) a.u.'.format(
        float(vr_d[0]), float(vr_d[1]), float(vr_d[2]),
        float(vr_au[0]), float(vr_au[1]), float(vr_au[2]),
      ),
    ]
  return '\n'.join(lines)


#===============================================================================
# Provenance metadata linking an internal dataset to its source file(s), if any.

class SourceInfo(object):

  def __init__(self, filepath=None, format_id=None, basis_filepath=None,
               basis_format_id=None, is_overlay=False, extras=None):
    self.filepath = filepath
    self.format_id = format_id
    self.basis_filepath = basis_filepath if (basis_filepath is not None) else filepath
    self.basis_format_id = basis_format_id if (basis_format_id is not None) else format_id
    self.is_overlay = bool(is_overlay)
    self.extras = dict(extras) if (extras is not None) else {}


#===============================================================================
# Class for orbitals defined in terms of Gaussian basis functions, evaluated
# analytically at arbitrary points in space.

class Orbitals(object):

  def __init__(self, centers=None, bf_meta=None, source=None, **basis_kwargs):
    self.source = source if (source is not None) else SourceInfo()
    self.eps = np.finfo(float).eps
    self.wf = 'SCF'
    self.title = ''
    self.energy = None
    self.centers = []
    self.geomcenter = np.zeros(3, dtype=np.float64)
    self.N_bas = [0]
    self.irrep = []
    self.mat = None
    self.sph_c = []
    self.bf_meta = []
    self.sbf_meta = None
    self.unique_center_names = []
    self.bf_sort = np.zeros(0, dtype=np.intp)
    self.fact = None
    self.base_MO = None
    self.MO = []
    self.MO_a = []
    self.MO_b = []
    self.roots = [(0, 'Average')]
    self.msroots = None
    self.sdm = None
    self.tdm = None
    self.tsdm = None
    self.have_tdm = None
    self.has_so = False
    self.so_roots = None
    self.so_tdm = False
    self.have_so_tdm = None
    self.nto_only = False
    self.nto_phase_consistent = True
    self.wfa_orbs = []
    self.notes = None
    self.total_occup = 0.0
    self.current_orbs = None
    self.state_provider = None
    self._file_dipole = None
    self._atom_groups_cache = None
    self._qm_bf_views_cache = None
    self._overlap_cache = None
    self._ao_dipole_cache = None
    self._dipole_cache = {}
    self._charge_center_cache = {}
    self._desym_eigs_cache = None
    self._s_half_cache = None
    self._sym_lowdin_cache = None
    self._ao_sets_cache = {}
    self._saved_non_ao = None
    self._esp_hermite_cache = OrderedDict()
    self._cond_proj_cache = None
    self._cond_nto_grid_cache = OrderedDict()
    self._cond_nto_grid_bytes = 0
    self._unpaired_cache = None
    self._comp_cache = OrderedDict()
    self._omega_sel_cache = OrderedDict()
    if (centers is not None) and (bf_meta is not None):
      self.set_basis(centers, bf_meta, **basis_kwargs)

  @property
  def file(self):
    return self.source.filepath

  @file.setter
  def file(self, value):
    self.source.filepath = value

  @property
  def type(self):
    return self.source.format_id

  # Populate basis set, symmetry transformation, radial normalization, and internal AO sort
  def set_basis(self, centers, bf_meta, N_bas=None, irrep=None, mat=None,
                sbf_meta=None, unique_center_names=None, bf_scale=None,
                normalize_primitives=True):
    norm_centers = []
    for c in centers:
      c_copy = dict(c)
      c_copy['xyz'] = np.asarray(c_copy['xyz'], dtype=np.float64)
      c_copy['Z'] = int(c_copy['Z'])
      c_copy['charge'] = float(c_copy.get('charge', c_copy['Z']))
      c_copy['basis'] = [
        [[int(sh[0]), [[float(p[0]), float(p[1])] for p in sh[1]]] for sh in ll]
        for ll in c_copy.get('basis', [])
      ]
      raw_cart = c_copy.get('cart', ())
      if isinstance(raw_cart, dict):
        c_copy['cart'] = set(k for k, v in raw_cart.items() if v)
      else:
        c_copy['cart'] = set(raw_cart)
      norm_centers.append(c_copy)
    self.centers = norm_centers

    self.bf_meta = [
      (int(m[0]), int(m[1]), int(m[2]), int(m[3]), int(m[4]), bool(m[5]))
      for m in bf_meta
    ]
    tot_bas = len(self.bf_meta)
    self.N_bas = [int(n) for n in N_bas] if (N_bas is not None) else [tot_bas]
    self.irrep = [str(s) for s in irrep] if (irrep is not None) else []
    self.mat = np.asarray(mat, dtype=np.float64) if (mat is not None) else None
    self.sbf_meta = list(sbf_meta) if (sbf_meta is not None) else None
    if (unique_center_names is not None):
      self.unique_center_names = [clean_center_label(nm) for nm in unique_center_names]
    else:
      self.unique_center_names = [clean_center_label(c['name']) for c in self.centers]

    if (bf_scale is None):
      self.fact = np.ones(tot_bas, dtype=np.float64)
    else:
      self.fact = np.asarray(bf_scale, dtype=np.float64).copy()

    bf_by_center = [[] for _ in range(len(self.centers))]
    sort_records = []
    for idx_b, (c_1, s_1, l, m, tl, is_cart) in enumerate(self.bf_meta):
      if (1 <= c_1 <= len(self.centers)):
        bf_by_center[c_1 - 1].append(idx_b)
      is_cont = 1 if ((not is_cart) and (tl != l)) else 0
      sort_records.append((c_1, l, m, is_cont, tl, s_1))
    for i, c in enumerate(self.centers):
      c['bf_ids'] = bf_by_center[i]

    if (tot_bas > 0):
      dt = np.dtype([('c', 'i4'), ('l', 'i4'), ('m', 'i4'), ('cont', 'i4'), ('tl', 'i4'), ('s', 'i4')])
      rec_arr = np.array(sort_records, dtype=dt)
      self.bf_sort = np.argsort(rec_arr, order=('c', 'l', 'm', 'cont', 'tl', 's'))
    else:
      self.bf_sort = np.zeros(0, dtype=np.intp)

    maxl = max((len(c['basis']) - 1 for c in self.centers if c['basis']), default=0)
    self.set_sph_c(max(0, maxl))
    if normalize_primitives:
      self.normalize_rad()

    if self.centers:
      nb = [isEmpty(c['basis']) for c in self.centers]
      if (any(nb) and (not all(nb))):
        xyz = [c['xyz'] for i, c in enumerate(self.centers) if (not nb[i])]
      else:
        xyz = [c['xyz'] for c in self.centers]
      self.geomcenter = 0.5 * (np.amin(xyz, axis=0) + np.amax(xyz, axis=0))
    else:
      self.geomcenter = np.zeros(3, dtype=np.float64)

    self._atom_groups_cache = None
    self._qm_bf_views_cache = None
    self._overlap_cache = None
    self._ao_dipole_cache = None
    self._dipole_cache = {}
    self._charge_center_cache = {}
    self._file_dipole = None
    self._desym_eigs_cache = None
    self._s_half_cache = None
    self._sym_lowdin_cache = None
    self._ao_sets_cache = {}
    if hasattr(self, '_desym_col_norm2_cache'):
      delattr(self, '_desym_col_norm2_cache')
    if hasattr(self, '_compiled_basis'):
      delattr(self, '_compiled_basis')
    if hasattr(self, '_compiled_centers_id'):
      delattr(self, '_compiled_centers_id')

    # Updating the basis set invalidates loaded orbitals
    self.base_MO = None
    self.MO = []
    self.MO_a = []
    self.MO_b = []
    self.current_orbs = None
    self.state_provider = None
    self._saved_non_ao = None
    self._esp_hermite_cache = OrderedDict()
    self._cond_proj_cache = None
    self._cond_nto_grid_cache = OrderedDict()
    self._cond_nto_grid_bytes = 0
    self._unpaired_cache = None
    self._comp_cache = OrderedDict()
    self._omega_sel_cache = OrderedDict()

  # Populate wavefunction metadata, base MOs, and optional lazy state provider
  def set_wavefunction(self, base_MO=None, wf='SCF', title=None, energy=None,
                       roots=None, msroots=None, sdm=None, tdm=None, tsdm=None,
                       have_tdm=None, has_so=False, so_roots=None, so_tdm=False,
                       have_so_tdm=None, wfa_orbs=None, notes=None,
                       state_provider=None, file_dipole=None,
                       nto_only=False, nto_phase_consistent=True,
                       select_initial=True, _ctx=None):
    self.wf = wf
    if (title is not None):
      self.title = title
    self.energy = float(energy) if (energy is not None) else None
    if (base_MO is None):
      self.base_MO = {0: [], 'a': [], 'b': []}
    else:
      def _norm_list(lst):
        out = []
        for o in lst:
          oc = dict(o)
          if ('coeff' in oc) and (oc['coeff'] is not None):
            oc['coeff'] = normalize_coeff_dtype(oc['coeff'], self.eps)
          out.append(oc)
        return out
      self.base_MO = {
        0: _norm_list(base_MO.get(0, [])),
        'a': _norm_list(base_MO.get('a', [])),
        'b': _norm_list(base_MO.get('b', [])),
      }
    if (not self.irrep):
      irreps = []
      for o in (self.base_MO[0] + self.base_MO['a'] + self.base_MO['b']):
        sym_lbl = o.get('sym', '?')
        if (sym_lbl not in irreps):
          irreps.append(sym_lbl)
      self.irrep = irreps
    self.roots = list(roots) if (roots is not None) else [(0, 'Average')]
    self.msroots = list(msroots) if (msroots is not None) else None
    self.sdm = sdm
    self.tdm = tdm
    self.tsdm = tsdm
    self.have_tdm = have_tdm
    self.has_so = bool(has_so)
    self.so_roots = list(so_roots) if (so_roots is not None) else None
    self.so_tdm = bool(so_tdm)
    self.have_so_tdm = have_so_tdm
    self.nto_only = bool(nto_only)
    self.nto_phase_consistent = bool(nto_phase_consistent)
    self.wfa_orbs = list(wfa_orbs) if (wfa_orbs is not None) else []
    self.notes = list(notes) if (notes is not None) else None
    self.state_provider = state_provider
    self._file_dipole = (
      np.ascontiguousarray(file_dipole, dtype=np.float64).copy()
      if (file_dipole is not None) else None
    )
    self.current_orbs = None
    self._saved_non_ao = None
    self._esp_hermite_cache = OrderedDict()
    self._cond_proj_cache = None
    self._cond_nto_grid_cache = OrderedDict()
    self._cond_nto_grid_bytes = 0
    self._unpaired_cache = None
    self._comp_cache = OrderedDict()
    self._omega_sel_cache = OrderedDict()
    self._dipole_cache = {}
    if select_initial:
      init_dens = 'Transition' if self.nto_only else 'State'
      self.get_orbitals(init_dens, 0, _ctx=_ctx)

  # Overlay new molecular orbitals onto the existing basis set
  def apply_mo_overlay(self, MO=None, MO_a=None, MO_b=None, title='', energy=None,
                       root_label='InpOrb', filepath=None, format_id=None, extras_update=None):
    def _norm_overlay_list(lst):
      if (lst is None):
        return []
      out = []
      for o in lst:
        oc = dict(o)
        if ('coeff' in oc) and (oc['coeff'] is not None):
          oc['coeff'] = normalize_coeff_dtype(oc['coeff'], self.eps)
        out.append(oc)
      return out
    mo_0 = _norm_overlay_list(MO)
    mo_a = _norm_overlay_list(MO_a)
    mo_b = _norm_overlay_list(MO_b)
    self.title = title
    self.energy = float(energy) if (energy is not None) else None
    self.MO = mo_0
    self.MO_a = mo_a
    self.MO_b = mo_b
    self.base_MO = {0: self.MO, 'a': self.MO_a, 'b': self.MO_b}
    self.roots = [(0, root_label)]
    self.msroots = None
    self.sdm = None
    self.tdm = None
    self.tsdm = None
    self.have_tdm = None
    self.has_so = False
    self.so_roots = None
    self.so_tdm = False
    self.have_so_tdm = None
    self.nto_only = False
    self.nto_phase_consistent = True
    self.wfa_orbs = []
    self.state_provider = None
    self._file_dipole = None
    self.current_orbs = ('State', 0)
    self._saved_non_ao = None
    self._esp_hermite_cache = OrderedDict()
    self._cond_proj_cache = None
    self._cond_nto_grid_cache = OrderedDict()
    self._cond_nto_grid_bytes = 0
    self._unpaired_cache = None
    self._comp_cache = OrderedDict()
    self._omega_sel_cache = OrderedDict()
    self._dipole_cache = {}
    if (filepath is not None):
      self.source.filepath = filepath
    if (format_id is not None):
      self.source.format_id = format_id
    self.source.is_overlay = True
    if extras_update:
      self.source.extras.update(extras_update)

  def has_complex_mos(self):
    for o in (self.MO + self.MO_a + self.MO_b):
      if is_complex_orbital(o, self.eps):
        return True
    return False

  def _disambiguated_center_labels(self, names):
    cleaned = [clean_center_label(nm) for nm in names]
    counts = {}
    for nm in cleaned:
      counts[nm] = counts.get(nm, 0) + 1
    out = []
    for idx, nm in enumerate(cleaned):
      if (counts[nm] > 1):
        out.append('{0}({1})'.format(nm, idx + 1))
      else:
        out.append(nm)
    return out

  def _build_analytical_atom_groups(self):
    if (self._atom_groups_cache is not None):
      return self._atom_groups_cache
    atom_groups = []
    f = 0
    for c in self.centers:
      c_xyz = np.asarray(c['xyz'], dtype=np.float64)
      subs = []
      atom_exp_list = []
      atom_exp_map = {}
      for l, ll in enumerate(c['basis']):
        nshells = len(ll)
        if (nshells == 0):
          continue
        f0 = f
        bf_entries = []
        poly_list = []
        poly_map = {}
        mono_list = []
        mono_map = {}
        for m in range(-l, l * (l + 1) // 2 + 1):
          for s, sh in enumerate(ll):
            if ((l, s) in c['cart']):
              cart = True
            else:
              cart = False
              if (m > l):
                continue
            p_pow = int(sh[0])
            pkey = (m, cart, p_pow)
            if (pkey not in poly_map):
              if cart:
                lx, ly, lz = m_to_cartesian_exponents(l, m)
                ang_terms = [(math.sqrt(float(2 ** l)), lx, ly, lz)]
              else:
                ang_terms = [(float(ca), int(ex[0]), int(ex[1]), int(ex[2])) for ca, ex in self.sph_c[l][m]]
              r2_terms = _expand_r2_power(p_pow)
              comb = {}
              for ca, ax, ay, az in ang_terms:
                for cr, dx, dy, dz in r2_terms:
                  k_exp = (ax + dx, ay + dy, az + dz)
                  comb[k_exp] = comb.get(k_exp, 0.0) + ca * cr
              terms_nz = []
              for (kx, ky, kz), val in comb.items():
                if (val != 0.0):
                  mk = (kx, ky, kz)
                  if (mk not in mono_map):
                    mono_map[mk] = len(mono_list)
                    mono_list.append(mk)
                  terms_nz.append((val, mono_map[mk]))
              poly_map[pkey] = len(poly_list)
              poly_list.append(terms_nz)
            bf_entries.append((s, poly_map[pkey]))
            f += 1
        f1 = f
        if (not bf_entries):
          continue
        exp_list = []
        exp_map = {}
        for sh in ll:
          for e, coeff in sh[1]:
            if (coeff != 0.0):
              ef = float(e)
              if (ef not in exp_map):
                exp_map[ef] = len(exp_list)
                exp_list.append(ef)
              if (ef not in atom_exp_map):
                atom_exp_map[ef] = len(atom_exp_list)
                atom_exp_list.append(ef)
        if (not exp_list):
          continue
        e_arr = np.array(exp_list, dtype=np.float64)
        C_rad = np.zeros((nshells, len(exp_list)), dtype=np.float64)
        for s, sh in enumerate(ll):
          p_pow = int(sh[0])
          if (p_pow > 0):
            m_frac = Fraction(2 * l + 1, 2 * l + 4 * p_pow + 1)
            for ii_odd in range(2 * l + 1, 2 * l + 4 * p_pow, 2):
              m_frac /= ii_odd
            m_cont = math.sqrt(float(m_frac))
          else:
            m_cont = 1.0
          for e, coeff in sh[1]:
            if (coeff != 0.0):
              ef = float(e)
              norm = (((2.0 * ef) ** (3 + 2 * l)) / (np.pi ** 3)) ** 0.25
              if (p_pow > 0):
                norm *= m_cont * ((4.0 * ef) ** p_pow)
              C_rad[s, exp_map[ef]] += float(coeff) * norm
        nmono = len(mono_list)
        nbf_g = f1 - f0
        T_bf = np.zeros((nbf_g, nshells * nmono), dtype=np.float64)
        for b_loc, (s_idx, p_idx) in enumerate(bf_entries):
          base = s_idx * nmono
          for val, m_idx in poly_list[p_idx]:
            T_bf[b_loc, base + m_idx] += val
        mono_arr = np.array(mono_list, dtype=np.intp).reshape(nmono, 3)
        max_deg = max(l + 2 * int(sh[0]) for sh in ll)
        e_idx = np.array([atom_exp_map[ef] for ef in exp_list], dtype=np.intp)
        subs.append({
          'e': e_arr, 'e_idx': e_idx, 'C': C_rad,
          'f0': f0, 'f1': f1, 'ns': nshells, 'nmono': nmono,
          'mx': mono_arr[:, 0], 'my': mono_arr[:, 1], 'mz': mono_arr[:, 2],
          'T_bf': T_bf, 'deg': max_deg,
        })
      if subs and atom_exp_list:
        n_ae = len(atom_exp_list)
        for g in subs:
          a2l = np.full(n_ae, -1, dtype=np.intp)
          a2l[g['e_idx']] = np.arange(g['e'].size, dtype=np.intp)
          g['atom_to_loc'] = a2l
          g['e_sorted'] = bool(np.all(g['e_idx'][1:] > g['e_idx'][:-1]))
          g['full_exp'] = (g['e'].size == n_ae) and g['e_sorted']
        atom_groups.append({
          'xyz': c_xyz,
          'e': np.array(atom_exp_list, dtype=np.float64),
          'max_deg': max(g['deg'] for g in subs),
          'subs': subs,
        })
    self._atom_groups_cache = atom_groups
    return atom_groups

  # Compute exact closed-form 3D Gaussian overlap matrix in internal AO basis order
  def _compute_analytical_overlap(self):
    nbas = int(sum(self.N_bas))
    if (nbas == 0):
      return np.zeros((0, 0), dtype=np.float64)
    S_sorted = np.zeros((nbas, nbas), dtype=np.float64)
    atom_groups = self._build_analytical_atom_groups()

    for ia_at, atA in enumerate(atom_groups):
      A = atA['xyz']
      eA = atA['e']
      nEA = eA.size
      degA = atA['max_deg']
      subsA = atA['subs']
      for ib_at in range(ia_at, len(atom_groups)):
        atB = atom_groups[ib_at]
        B = atB['xyz']
        eB = atB['e']
        nEB = eB.size
        degB = atB['max_deg']
        subsB = atB['subs']
        same_atom_entry = (ia_at == ib_at)
        AB = A - B
        AB2 = 0.0 if same_atom_entry else float(AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2])
        zeta_2d = eA[:, np.newaxis] + eB[np.newaxis, :]

        if (AB2 == 0.0):
          # Same center: PA == PB == 0, build shared 1D overlap table once for all subshell pairs on this center
          inv_2z = 0.5 / zeta_2d
          I1 = np.zeros((nEA, nEB, degA + 1, degB + 1), dtype=np.float64)
          I1[:, :, 0, 0] = np.sqrt(np.pi / zeta_2d)
          for a in range(2, degA + 1, 2):
            I1[:, :, a, 0] = (float(a - 1) * inv_2z) * I1[:, :, a - 2, 0]
          for b in range(1, degB + 1):
            for a in range((b & 1), degA + 1, 2):
              val = 0.0
              if (a > 0):
                val = (float(a) * inv_2z) * I1[:, :, a - 1, b - 1]
              if (b > 1):
                val = val + (float(b - 1) * inv_2z) * I1[:, :, a, b - 2]
              I1[:, :, a, b] = val

          for idx_sa, gA in enumerate(subsA):
            nsA = gA['ns']
            nmonoA = gA['nmono']
            f0A, f1A = gA['f0'], gA['f1']
            ax_c = gA['mx'][:, np.newaxis]
            ay_c = gA['my'][:, np.newaxis]
            az_c = gA['mz'][:, np.newaxis]
            CA = gA['C']
            I1_a = I1 if gA['full_exp'] else I1[gA['e_idx']]
            b_start = idx_sa if same_atom_entry else 0
            for idx_sb in range(b_start, len(subsB)):
              gB = subsB[idx_sb]
              nsB = gB['ns']
              nmonoB = gB['nmono']
              I1_ab = I1_a if gB['full_exp'] else I1_a[:, gB['e_idx']]
              nmonoAB = nmonoA * nmonoB
              I_mono = (
                I1_ab[:, :, ax_c, gB['mx'][np.newaxis, :]]
                * I1_ab[:, :, ay_c, gB['my'][np.newaxis, :]]
                * I1_ab[:, :, az_c, gB['mz'][np.newaxis, :]]
              ).reshape(CA.shape[1], gB['C'].shape[1] * nmonoAB)
              T1 = np.dot(CA, I_mono).reshape(nsA, gB['C'].shape[1], nmonoAB)
              T2 = np.matmul(gB['C'], T1).reshape(nsA, nsB, nmonoA, nmonoB)
              G_2d = np.ascontiguousarray(np.swapaxes(T2, 1, 2)).reshape(nsA * nmonoA, nsB * nmonoB)
              S_blk = np.dot(np.dot(gA['T_bf'], G_2d), gB['T_bf'].T)
              f0B, f1B = gB['f0'], gB['f1']
              S_sorted[f0A:f1A, f0B:f1B] = S_blk
              if (not same_atom_entry) or (idx_sa < idx_sb):
                S_sorted[f0B:f1B, f0A:f1A] = S_blk.T
        else:
          # Distinct centers: screen primitive pairs and build 1D Obara-Saika table once for the atom pair
          zeta_all = zeta_2d.ravel()
          mu_ab2 = ((eA[:, np.newaxis] * eB[np.newaxis, :]).ravel() / zeta_all) * AB2
          keep = np.flatnonzero(mu_ab2 < 56.0)
          if (keep.size == 0):
            continue
          ka = keep // nEB
          kb = keep - ka * nEB
          zeta = zeta_all[keep]
          pref_exp = np.exp(-mu_ab2[keep])
          a_k = eA[ka]
          b_k = eB[kb]
          Px = (a_k * A[0] + b_k * B[0]) / zeta
          Py = (a_k * A[1] + b_k * B[1]) / zeta
          Pz = (a_k * A[2] + b_k * B[2]) / zeta
          PA = np.stack([Px - A[0], Py - A[1], Pz - A[2]], axis=0)
          PB = np.stack([Px - B[0], Py - B[1], Pz - B[2]], axis=0)

          P = zeta.size
          inv_2z = 0.5 / zeta
          I1d = np.zeros((3, P, degA + 1, degB + 1), dtype=np.float64)
          I1d[:, :, 0, 0] = np.sqrt(np.pi / zeta)[np.newaxis, :]
          for a in range(1, degA + 1):
            val = PA * I1d[:, :, a - 1, 0]
            if (a > 1):
              val = val + (float(a - 1) * inv_2z[np.newaxis, :]) * I1d[:, :, a - 2, 0]
            I1d[:, :, a, 0] = val
          if (degB > 0):
            a_factors = (
              np.arange(1, degA + 1, dtype=np.float64)[np.newaxis, np.newaxis, :]
              * inv_2z[np.newaxis, :, np.newaxis]
            ) if (degA > 0) else None
            for b in range(1, degB + 1):
              I1d[:, :, :, b] = PB[:, :, np.newaxis] * I1d[:, :, :, b - 1]
              if (degA > 0):
                I1d[:, :, 1:, b] += a_factors * I1d[:, :, :-1, b - 1]
              if (b > 1):
                I1d[:, :, :, b] += (float(b - 1) * inv_2z[np.newaxis, :, np.newaxis]) * I1d[:, :, :, b - 2]

          all_full_pair = (keep.size == nEA * nEB)
          for gA in subsA:
            nsA = gA['ns']
            nmonoA = gA['nmono']
            f0A, f1A = gA['f0'], gA['f1']
            ax_c = gA['mx'][:, np.newaxis]
            ay_c = gA['my'][:, np.newaxis]
            az_c = gA['mz'][:, np.newaxis]
            CA = gA['C']
            loc_a_all = ka if gA['full_exp'] else gA['atom_to_loc'][ka]
            for gB in subsB:
              nsB = gB['ns']
              nmonoB = gB['nmono']
              CB = gB['C']
              loc_b_all = kb if gB['full_exp'] else gB['atom_to_loc'][kb]
              if gA['full_exp'] and gB['full_exp']:
                I1x, I1y, I1z = I1d[0], I1d[1], I1d[2]
                la, lb, p_sub = ka, kb, pref_exp
                dense_grid = all_full_pair
              else:
                sub_k = np.flatnonzero((loc_a_all >= 0) & (loc_b_all >= 0))
                if (sub_k.size == 0):
                  continue
                I1x, I1y, I1z = I1d[0, sub_k], I1d[1, sub_k], I1d[2, sub_k]
                la = loc_a_all[sub_k]
                lb = loc_b_all[sub_k]
                p_sub = pref_exp[sub_k]
                dense_grid = (sub_k.size == CA.shape[1] * CB.shape[1]) and gA['e_sorted'] and gB['e_sorted']

              P_sub = p_sub.size
              nmonoAB = nmonoA * nmonoB
              I_mono = (
                I1x[:, ax_c, gB['mx'][np.newaxis, :]]
                * I1y[:, ay_c, gB['my'][np.newaxis, :]]
                * I1z[:, az_c, gB['mz'][np.newaxis, :]]
              ).reshape(P_sub, nmonoAB) * p_sub[:, np.newaxis]

              n_exp_grid = CA.shape[1] * CB.shape[1]
              if (nsA * nsB > 4) and (P_sub >= max(8, n_exp_grid // 3)):
                if dense_grid:
                  J_2d = I_mono.reshape(CA.shape[1], CB.shape[1] * nmonoAB)
                else:
                  J_3d = np.zeros((CA.shape[1], CB.shape[1], nmonoAB), dtype=np.float64)
                  J_3d[la, lb] = I_mono
                  J_2d = J_3d.reshape(CA.shape[1], CB.shape[1] * nmonoAB)
                T1 = np.dot(CA, J_2d).reshape(nsA, CB.shape[1], nmonoAB)
                T2 = np.matmul(CB, T1).reshape(nsA, nsB, nmonoA, nmonoB)
                G_2d = np.ascontiguousarray(np.swapaxes(T2, 1, 2)).reshape(nsA * nmonoA, nsB * nmonoB)
              else:
                W_sh = (CA[:, la][:, np.newaxis, :] * CB[:, lb][np.newaxis, :, :]).reshape(nsA * nsB, P_sub)
                G_sm = np.dot(W_sh, I_mono).reshape(nsA, nsB, nmonoA, nmonoB)
                G_2d = np.ascontiguousarray(np.swapaxes(G_sm, 1, 2)).reshape(nsA * nmonoA, nsB * nmonoB)

              S_blk = np.dot(np.dot(gA['T_bf'], G_2d), gB['T_bf'].T)
              f0B, f1B = gB['f0'], gB['f1']
              S_sorted[f0A:f1A, f0B:f1B] = S_blk
              S_sorted[f0B:f1B, f0A:f1A] = S_blk.T

    S_int = np.empty((nbas, nbas), dtype=np.float64)
    S_int[np.ix_(self.bf_sort, self.bf_sort)] = S_sorted
    return 0.5 * (S_int + S_int.T)

  # Compute exact closed-form 3D Gaussian overlap and dipole moment matrices (S_int, D_int[3, nbas, nbas])
  def _compute_analytical_dipole(self):
    nbas = int(sum(self.N_bas))
    if (nbas == 0):
      return (np.zeros((0, 0), dtype=np.float64), np.zeros((3, 0, 0), dtype=np.float64))
    S_sorted = np.zeros((nbas, nbas), dtype=np.float64)
    D_sorted = np.zeros((3, nbas, nbas), dtype=np.float64)
    atom_groups = self._build_analytical_atom_groups()

    for ia_at, atA in enumerate(atom_groups):
      A = atA['xyz']
      eA = atA['e']
      nEA = eA.size
      degA = atA['max_deg']
      subsA = atA['subs']
      for ib_at in range(ia_at, len(atom_groups)):
        atB = atom_groups[ib_at]
        B = atB['xyz']
        eB = atB['e']
        nEB = eB.size
        degB1 = atB['max_deg'] + 1
        subsB = atB['subs']
        same_atom_entry = (ia_at == ib_at)
        AB = A - B
        AB2 = 0.0 if same_atom_entry else float(AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2])
        zeta_2d = eA[:, np.newaxis] + eB[np.newaxis, :]

        if (AB2 == 0.0):
          inv_2z = 0.5 / zeta_2d
          I1 = np.zeros((nEA, nEB, degA + 1, degB1 + 1), dtype=np.float64)
          I1[:, :, 0, 0] = np.sqrt(np.pi / zeta_2d)
          for a in range(2, degA + 1, 2):
            I1[:, :, a, 0] = (float(a - 1) * inv_2z) * I1[:, :, a - 2, 0]
          for b in range(1, degB1 + 1):
            for a in range((b & 1), degA + 1, 2):
              val = 0.0
              if (a > 0):
                val = (float(a) * inv_2z) * I1[:, :, a - 1, b - 1]
              if (b > 1):
                val = val + (float(b - 1) * inv_2z) * I1[:, :, a, b - 2]
              I1[:, :, a, b] = val

          for idx_sa, gA in enumerate(subsA):
            nsA = gA['ns']
            nmonoA = gA['nmono']
            f0A, f1A = gA['f0'], gA['f1']
            ax_c = gA['mx'][:, np.newaxis]
            ay_c = gA['my'][:, np.newaxis]
            az_c = gA['mz'][:, np.newaxis]
            CA = gA['C']
            TA = gA['T_bf']
            I1_a = I1 if gA['full_exp'] else I1[gA['e_idx']]
            b_start = idx_sa if same_atom_entry else 0
            for idx_sb in range(b_start, len(subsB)):
              gB = subsB[idx_sb]
              nsB = gB['ns']
              nmonoB = gB['nmono']
              CB = gB['C']
              TB_T = gB['T_bf'].T
              I1_ab = I1_a if gB['full_exp'] else I1_a[:, gB['e_idx']]
              bx_r = gB['mx'][np.newaxis, :]
              by_r = gB['my'][np.newaxis, :]
              bz_r = gB['mz'][np.newaxis, :]
              ix0 = I1_ab[:, :, ax_c, bx_r]
              iy0 = I1_ab[:, :, ay_c, by_r]
              iz0 = I1_ab[:, :, az_c, bz_r]
              ix1 = I1_ab[:, :, ax_c, bx_r + 1]
              iy1 = I1_ab[:, :, ay_c, by_r + 1]
              iz1 = I1_ab[:, :, az_c, bz_r + 1]
              yz0 = iy0 * iz0
              nmonoAB = nmonoA * nmonoB
              mA = nsA * nmonoA
              mB = nsB * nmonoB
              f0B, f1B = gB['f0'], gB['f1']
              fB = f1B - f0B
              I_4 = np.stack([ix0 * yz0, ix1 * yz0, (ix0 * iy1) * iz0, (ix0 * iz1) * iy0], axis=2).reshape(
                CA.shape[1], CB.shape[1] * 4 * nmonoAB
              )
              T1 = np.dot(CA, I_4).reshape(nsA, CB.shape[1], 4 * nmonoAB)
              T2 = np.matmul(CB, T1).reshape(nsA, nsB, 4, nmonoA, nmonoB)
              G_4 = np.ascontiguousarray(np.transpose(T2, (2, 0, 3, 1, 4))).reshape(4 * mA, mB)
              GT = np.dot(G_4, TB_T).reshape(4, mA, fB)
              All_4 = np.matmul(TA, GT)
              S_blk = All_4[0]
              D_blk = All_4[1:] + B[:, np.newaxis, np.newaxis] * S_blk[np.newaxis, :, :]
              S_sorted[f0A:f1A, f0B:f1B] = S_blk
              D_sorted[:, f0A:f1A, f0B:f1B] = D_blk
              if (not same_atom_entry) or (idx_sa < idx_sb):
                S_sorted[f0B:f1B, f0A:f1A] = S_blk.T
                D_sorted[:, f0B:f1B, f0A:f1A] = np.swapaxes(D_blk, 1, 2)
        else:
          zeta_all = zeta_2d.ravel()
          mu_ab2 = ((eA[:, np.newaxis] * eB[np.newaxis, :]).ravel() / zeta_all) * AB2
          keep = np.flatnonzero(mu_ab2 < 56.0)
          if (keep.size == 0):
            continue
          ka = keep // nEB
          kb = keep - ka * nEB
          zeta = zeta_all[keep]
          pref_exp = np.exp(-mu_ab2[keep])
          a_k = eA[ka]
          b_k = eB[kb]
          Px = (a_k * A[0] + b_k * B[0]) / zeta
          Py = (a_k * A[1] + b_k * B[1]) / zeta
          Pz = (a_k * A[2] + b_k * B[2]) / zeta
          PA = np.stack([Px - A[0], Py - A[1], Pz - A[2]], axis=0)
          PB = np.stack([Px - B[0], Py - B[1], Pz - B[2]], axis=0)

          P = zeta.size
          inv_2z = 0.5 / zeta
          I1d = np.zeros((3, P, degA + 1, degB1 + 1), dtype=np.float64)
          I1d[:, :, 0, 0] = np.sqrt(np.pi / zeta)[np.newaxis, :]
          for a in range(1, degA + 1):
            val = PA * I1d[:, :, a - 1, 0]
            if (a > 1):
              val = val + (float(a - 1) * inv_2z[np.newaxis, :]) * I1d[:, :, a - 2, 0]
            I1d[:, :, a, 0] = val
          a_factors = (
            np.arange(1, degA + 1, dtype=np.float64)[np.newaxis, np.newaxis, :]
            * inv_2z[np.newaxis, :, np.newaxis]
          ) if (degA > 0) else None
          for b in range(1, degB1 + 1):
            I1d[:, :, :, b] = PB[:, :, np.newaxis] * I1d[:, :, :, b - 1]
            if (degA > 0):
              I1d[:, :, 1:, b] += a_factors * I1d[:, :, :-1, b - 1]
            if (b > 1):
              I1d[:, :, :, b] += (float(b - 1) * inv_2z[np.newaxis, :, np.newaxis]) * I1d[:, :, :, b - 2]

          all_full_pair = (keep.size == nEA * nEB)
          for gA in subsA:
            nsA = gA['ns']
            nmonoA = gA['nmono']
            f0A, f1A = gA['f0'], gA['f1']
            ax_c = gA['mx'][:, np.newaxis]
            ay_c = gA['my'][:, np.newaxis]
            az_c = gA['mz'][:, np.newaxis]
            CA = gA['C']
            TA = gA['T_bf']
            loc_a_all = ka if gA['full_exp'] else gA['atom_to_loc'][ka]
            for gB in subsB:
              nsB = gB['ns']
              nmonoB = gB['nmono']
              CB = gB['C']
              TB_T = gB['T_bf'].T
              loc_b_all = kb if gB['full_exp'] else gB['atom_to_loc'][kb]
              if gA['full_exp'] and gB['full_exp']:
                I1x, I1y, I1z = I1d[0], I1d[1], I1d[2]
                la, lb, p_sub = ka, kb, pref_exp
                dense_grid = all_full_pair
              else:
                sub_k = np.flatnonzero((loc_a_all >= 0) & (loc_b_all >= 0))
                if (sub_k.size == 0):
                  continue
                I1x, I1y, I1z = I1d[0, sub_k], I1d[1, sub_k], I1d[2, sub_k]
                la = loc_a_all[sub_k]
                lb = loc_b_all[sub_k]
                p_sub = pref_exp[sub_k]
                dense_grid = (sub_k.size == CA.shape[1] * CB.shape[1]) and gA['e_sorted'] and gB['e_sorted']

              P_sub = p_sub.size
              nmonoAB = nmonoA * nmonoB
              bx_r = gB['mx'][np.newaxis, :]
              by_r = gB['my'][np.newaxis, :]
              bz_r = gB['mz'][np.newaxis, :]
              ix0 = I1x[:, ax_c, bx_r]
              iy0 = I1y[:, ay_c, by_r]
              iz0 = I1z[:, az_c, bz_r]
              ix1 = I1x[:, ax_c, bx_r + 1]
              iy1 = I1y[:, ay_c, by_r + 1]
              iz1 = I1z[:, az_c, bz_r + 1]
              yz0 = iy0 * iz0
              I_4 = (
                np.stack([ix0 * yz0, ix1 * yz0, (ix0 * iy1) * iz0, (ix0 * iz1) * iy0], axis=1).reshape(P_sub, 4 * nmonoAB)
                * p_sub[:, np.newaxis]
              )

              mA = nsA * nmonoA
              mB = nsB * nmonoB
              f0B, f1B = gB['f0'], gB['f1']
              fB = f1B - f0B
              n_exp_grid = CA.shape[1] * CB.shape[1]
              if (nsA * nsB > 4) and (P_sub >= max(8, n_exp_grid // 3)):
                if dense_grid:
                  J_2d = I_4.reshape(CA.shape[1], CB.shape[1] * 4 * nmonoAB)
                else:
                  J_3d = np.zeros((CA.shape[1], CB.shape[1], 4 * nmonoAB), dtype=np.float64)
                  J_3d[la, lb] = I_4
                  J_2d = J_3d.reshape(CA.shape[1], CB.shape[1] * 4 * nmonoAB)
                T1 = np.dot(CA, J_2d).reshape(nsA, CB.shape[1], 4 * nmonoAB)
                T2 = np.matmul(CB, T1).reshape(nsA, nsB, 4, nmonoA, nmonoB)
                G_4 = np.ascontiguousarray(np.transpose(T2, (2, 0, 3, 1, 4))).reshape(4 * mA, mB)
              else:
                W_sh = (CA[:, la][:, np.newaxis, :] * CB[:, lb][np.newaxis, :, :]).reshape(nsA * nsB, P_sub)
                G_sm = np.dot(W_sh, I_4).reshape(nsA, nsB, 4, nmonoA, nmonoB)
                G_4 = np.ascontiguousarray(np.transpose(G_sm, (2, 0, 3, 1, 4))).reshape(4 * mA, mB)

              GT = np.dot(G_4, TB_T).reshape(4, mA, fB)
              All_4 = np.matmul(TA, GT)
              S_blk = All_4[0]
              D_blk = All_4[1:] + B[:, np.newaxis, np.newaxis] * S_blk[np.newaxis, :, :]
              S_sorted[f0A:f1A, f0B:f1B] = S_blk
              S_sorted[f0B:f1B, f0A:f1A] = S_blk.T
              D_sorted[:, f0A:f1A, f0B:f1B] = D_blk
              D_sorted[:, f0B:f1B, f0A:f1A] = np.swapaxes(D_blk, 1, 2)

    S_int = np.empty((nbas, nbas), dtype=np.float64)
    S_int[np.ix_(self.bf_sort, self.bf_sort)] = S_sorted
    S_int = 0.5 * (S_int + S_int.T)
    D_int = np.empty((3, nbas, nbas), dtype=np.float64)
    D_int[:, self.bf_sort[:, np.newaxis], self.bf_sort[np.newaxis, :]] = D_sorted
    D_int = 0.5 * (D_int + np.swapaxes(D_int, 1, 2))
    return (S_int, D_int)

  def _get_ao_dipole_matrices(self):
    if (self._ao_dipole_cache is None):
      self._ao_dipole_cache = self._compute_analytical_dipole()
    return self._ao_dipole_cache

  def _get_raw_file_dipole(self):
    cur_dens, cur_root = self.current_orbs if (self.current_orbs is not None) else ('State', 0)
    if (cur_dens in ('AO', 'Löwdin AO')):
      return None
    base_density, is_so = parse_density_label(cur_dens)
    if (self.state_provider is not None):
      active_roots = self.so_roots if (is_so and (self.so_roots is not None)) else self.roots
      return self.state_provider.get_file_dipole(cur_dens, cur_root, roots=active_roots)
    if (self._file_dipole is not None) and (base_density == 'State') and (not is_so) and (int(cur_root) == 0):
      return ('permanent', self._file_dipole.copy())
    return None

  def has_file_dipole_available(self):
    return (self._get_raw_file_dipole() is not None)

  # Fast check whether the current orbital set supports analytical dipole / transition dipole evaluation
  def has_computed_dipole_available(self):
    if (int(sum(self.N_bas)) == 0):
      return False
    cur_dens, cur_root = self.current_orbs if (self.current_orbs is not None) else ('State', 0)
    if (cur_dens in ('AO', 'Löwdin AO')):
      return False
    base_density, is_so = parse_density_label(cur_dens)
    if (base_density == 'Spin'):
      return False
    if base_density.startswith('Transition') and (not self.has_transition_phase()):
      return False
    if (base_density == 'WFA'):
      wfa_lbl = str(self.wfa_orbs[cur_root]) if (isinstance(cur_root, int) and (0 <= cur_root < len(self.wfa_orbs))) else str(cur_root)
      return ('_NDO' in wfa_lbl)
    if (base_density == 'State'):
      mos = (self.MO_a + self.MO_b) if self.MO_b else self.MO
      is_spin_only = (not is_so) and (not bool(self.MO_b)) and any((float(o['occup']) < -1e-4) for o in self.MO)
      if is_spin_only or (not any((abs(float(o['occup'])) > self.eps) for o in mos)):
        return False
    return True

  def available_dipole_modes(self):
    modes = []
    if self.has_file_dipole_available():
      modes.append('file')
    if self.has_computed_dipole_available():
      modes.append('computed')
    return tuple(modes)

  def has_dipole_available(self, mode='auto'):
    m = normalize_dipole_mode(mode)
    if (m == 'none'):
      return False
    if (m == 'file'):
      return self.has_file_dipole_available()
    if (m == 'computed'):
      return self.has_computed_dipole_available()
    return self.has_file_dipole_available() or self.has_computed_dipole_available()

  def _compute_mos_r_exp(self, mos):
    S_int, D_int = self._get_ao_dipole_matrices()
    occ_list = []
    c_list = []
    for o in mos:
      occ = float(o['occup'])
      if (abs(occ) > self.eps):
        occ_list.append(occ)
        c_list.append(o['coeff'])
    if (not occ_list):
      return (0.0, np.zeros(3, dtype=np.float64))
    is_cplx = any(np.iscomplexobj(c) for c in c_list)
    dt = np.complex128 if is_cplx else np.float64
    C_act = np.asarray(c_list, dtype=dt)
    occ_arr = np.asarray(occ_list, dtype=np.float64)
    norms = np.real(np.sum(C_act.conj() * np.dot(C_act, S_int.T), axis=1))
    nelec = float(np.dot(occ_arr, norms))
    r_exp = np.array([
      float(np.dot(occ_arr, np.real(np.sum(C_act.conj() * np.dot(C_act, D_int[d_ax].T), axis=1))))
      for d_ax in range(3)
    ], dtype=np.float64)
    return (nelec, r_exp)

  def _get_state_charge_center(self, state_dens, state_root):
    key = (state_dens, state_root)
    if (key in self._charge_center_cache):
      return self._charge_center_cache[key]
    r0, nuc_dip, tot_q = nuclear_charge_center(self.centers, self.geomcenter)
    if (int(sum(self.N_bas)) == 0) or getattr(self, 'nto_only', False):
      res = (False, 0.0, r0)
      self._charge_center_cache[key] = res
      return res
    if (self.current_orbs == key):
      mos = (self.MO_a + self.MO_b) if self.MO_b else self.MO
      nelec, r_exp = self._compute_mos_r_exp(mos)
    elif (self.state_provider is None):
      if self.base_MO['a'] or self.base_MO['b']:
        mos = list(self.base_MO['a']) + list(self.base_MO['b'])
      else:
        mos = self.base_MO[0]
      nelec, r_exp = self._compute_mos_r_exp(mos)
    else:
      saved = (
        self.MO, self.MO_a, self.MO_b, self.current_orbs,
        self._dipole_cache, self._cond_proj_cache, self._unpaired_cache,
        dict(self._comp_cache),
      )
      try:
        self.get_orbitals(state_dens, state_root)
        mos = (self.MO_a + self.MO_b) if self.MO_b else self.MO
        nelec, r_exp = self._compute_mos_r_exp(mos)
      finally:
        (
          self.MO, self.MO_a, self.MO_b, self.current_orbs,
          self._dipole_cache, self._cond_proj_cache, self._unpaired_cache,
          saved_comp,
        ) = saved
        self._comp_cache.clear()
        self._comp_cache.update(saved_comp)
    res = signed_charge_center(r0, nuc_dip, tot_q, nelec, r_exp)
    self._charge_center_cache[key] = res
    return res

  # Obtain permanent, difference, or transition electric dipole moment for the current orbital set
  def compute_dipole(self, mode='auto'):
    m = normalize_dipole_mode(mode)
    if (m == 'none'):
      return None
    if (m == 'auto'):
      m = 'file' if self.has_file_dipole_available() else 'computed'
    if (m in self._dipole_cache):
      return self._dipole_cache[m]

    cur_dens, cur_root = self.current_orbs if (self.current_orbs is not None) else ('State', 0)
    base_density, is_so = parse_density_label(cur_dens)
    state_dens = 'State (SO)' if is_so else 'State'
    if (base_density == 'State'):
      state_root = cur_root
    elif isinstance(cur_root, (tuple, list)) and (len(cur_root) >= 1):
      state_root = cur_root[0]
    else:
      state_root = 0

    if (m == 'file'):
      raw = self._get_raw_file_dipole()
      if (raw is None):
        self._dipole_cache['file'] = None
        return None
      if (len(raw) >= 3) and (raw[2] is not None):
        kind, vec_au, origin = raw[0], raw[1], np.asarray(raw[2], dtype=np.float64)
        is_charged, q_net = (False, 0.0)
      else:
        kind, vec_au = raw[0], raw[1]
        r0, _, tot_q = nuclear_charge_center(self.centers, self.geomcenter)
        mos_cur = (self.MO_a + self.MO_b) if (base_density == 'State' and (self.MO or self.MO_a or self.MO_b)) else (
          (list(self.base_MO['a']) + list(self.base_MO['b'])) if (self.base_MO['a'] or self.base_MO['b']) else self.base_MO[0]
        )
        nelec_est = sum(float(o['occup']) for o in mos_cur)
        if (self.wf == 'SI') or (nelec_est <= 0.0 and tot_q > 0.0):
          is_charged, q_net, origin = self._get_state_charge_center(state_dens, state_root)
        elif (abs(float(tot_q) - nelec_est) > 0.05):
          is_charged, q_net, origin = self._get_state_charge_center(state_dens, state_root)
        else:
          is_charged, q_net, origin = (False, 0.0, r0)
      dip = _build_dipole_dict(kind, origin, vec_au, nuc_au=None, el_au=None, method='file',
                               charge=q_net, is_charged=is_charged)
      self._dipole_cache['file'] = dip
      return dip

    nbas = int(sum(self.N_bas))
    if (nbas == 0):
      self._dipole_cache['computed'] = None
      return None

    if (cur_dens in ('AO', 'Löwdin AO')):
      self._dipole_cache['computed'] = None
      return None
    if (base_density == 'Spin'):
      self._dipole_cache['computed'] = None
      return None

    is_wfa_ndo = False
    if (base_density == 'WFA'):
      wfa_lbl = str(self.wfa_orbs[cur_root]) if (isinstance(cur_root, int) and (0 <= cur_root < len(self.wfa_orbs))) else str(cur_root)
      if ('_NDO' in wfa_lbl):
        is_wfa_ndo = True
      else:
        self._dipole_cache['computed'] = None
        return None

    r0, nuc_dip, tot_q = nuclear_charge_center(self.centers, self.geomcenter)
    S_int, D_int = self._get_ao_dipole_matrices()

    if base_density.startswith('Transition'):
      if (not self.has_transition_phase()):
        self._dipole_cache['computed'] = None
        return None
      is_charged, q_net, origin = self._get_state_charge_center(state_dens, state_root)
      n_pairs = min(len(self.MO_a), len(self.MO_b))
      sig_scale = 1.0 if (('(alpha)' in base_density) or ('(beta)' in base_density)) else 2.0
      sig_list = []
      ch_list = []
      cp_list = []
      for ii in range(n_pairs):
        w_val = float(self.MO_a[ii]['occup'])
        if (w_val > self.eps):
          sig_list.append(math.sqrt(sig_scale * w_val))
          ch_list.append(self.MO_b[ii]['coeff'])
          cp_list.append(self.MO_a[ii]['coeff'])
      if (not sig_list):
        dip = _build_dipole_dict('transition', origin, np.zeros(3, dtype=np.float64),
                                 method='computed', charge=q_net, is_charged=is_charged)
      else:
        is_cplx = any(np.iscomplexobj(c) for c in ch_list) or any(np.iscomplexobj(c) for c in cp_list)
        dt = np.complex128 if is_cplx else np.float64
        Ch = np.asarray(ch_list, dtype=dt)
        Cp = np.asarray(cp_list, dtype=dt)
        sig = np.asarray(sig_list, dtype=np.float64)
        ovl_tr = np.sum(sig * np.sum(Ch.conj() * np.dot(Cp, S_int.T), axis=1))
        r_tr = np.array([
          np.sum(sig * np.sum(Ch.conj() * np.dot(Cp, D_int[d_ax].T), axis=1))
          for d_ax in range(3)
        ], dtype=dt)
        vec_au = -(r_tr - ovl_tr * origin)
        dip = _build_dipole_dict('transition', origin, vec_au, nuc_au=None, el_au=vec_au,
                                 method='computed', charge=q_net, is_charged=is_charged)
      self._dipole_cache['computed'] = dip
      return dip

    mos = (self.MO_a + self.MO_b) if self.MO_b else self.MO
    if (base_density == 'State'):
      is_spin_only = (not is_so) and (not bool(self.MO_b)) and any((float(o['occup']) < -1e-4) for o in self.MO)
      if is_spin_only or (not any((abs(float(o['occup'])) > self.eps) for o in mos)):
        self._dipole_cache['computed'] = None
        return None

    nelec, r_exp = self._compute_mos_r_exp(mos)
    if (base_density == 'Difference') or is_wfa_ndo:
      is_charged, q_net, origin = self._get_state_charge_center(state_dens, state_root)
      el_dip = -(r_exp - nelec * origin)
      dip = _build_dipole_dict('difference', origin, el_dip, nuc_au=None, el_au=el_dip,
                               method='computed', charge=q_net, is_charged=is_charged)
    else:
      is_charged, q_net, origin = signed_charge_center(r0, nuc_dip, tot_q, nelec, r_exp)
      self._charge_center_cache[(cur_dens, cur_root)] = (is_charged, q_net, origin)
      if is_charged:
        nuc_au = nuc_dip - tot_q * (origin - r0)
        el_au = -(r_exp - nelec * origin)
        tot_dip = np.zeros(3, dtype=np.float64)
      else:
        nuc_au = nuc_dip
        el_au = -(r_exp - nelec * r0)
        tot_dip = nuc_au + el_au
      dip = _build_dipole_dict('permanent', origin, tot_dip, nuc_au=nuc_au, el_au=el_au,
                               method='computed', charge=q_net, is_charged=is_charged)
    self._dipole_cache['computed'] = dip
    return dip

  # Check whether self.mat has mutually orthogonal columns (M^T M = diag(d))
  def _get_desym_col_norm2(self):
    if hasattr(self, '_desym_col_norm2_cache'):
      return self._desym_col_norm2_cache
    if (len(self.N_bas) <= 1) or (getattr(self, 'mat', None) is None):
      self._desym_col_norm2_cache = None
      return None
    M = np.asarray(self.mat, dtype=np.float64)
    d = np.sum(M * M, axis=0)
    if np.all(d > 1e-12):
      gram = np.dot(M.T, M)
      if np.allclose(gram, np.diag(d), rtol=0.0, atol=1e-12):
        self._desym_col_norm2_cache = d
        return d
    self._desym_col_norm2_cache = None
    return None

  # Obtain symmetry-block and desymmetrized AO overlap matrices
  def _get_overlap_matrices(self, _ctx=None):
    if (self._overlap_cache is not None):
      return self._overlap_cache
    tot = int(sum(self.N_bas))
    has_sym = (len(self.N_bas) > 1) and (self.mat is not None)
    S_sym_blocks = None
    S_desym = None
    if (self.state_provider is not None):
      S_sym_blocks = self.state_provider.get_ao_overlap_blocks(_ctx=_ctx)
    elif ('ao_overlap_provider' in self.source.extras):
      S_sym_blocks = self.source.extras['ao_overlap_provider'](_ctx=_ctx)

    if (S_sym_blocks is not None):
      if has_sym:
        col_d = self._get_desym_col_norm2()
        if (col_d is not None):
          # M^{-1} = diag(1/col_d) @ M^T; exploit block-diagonality of S_sym
          inv_d = 1.0 / col_d
          S_desym = np.zeros((tot, tot), dtype=np.float64)
          p0 = 0
          for blk in S_sym_blocks:
            nb_i = blk.shape[0]
            if (nb_i > 0):
              U_blk = self.mat[:, p0:p0 + nb_i] * inv_d[np.newaxis, p0:p0 + nb_i]
              S_desym += np.dot(U_blk, np.dot(blk, U_blk.T))
            p0 += nb_i
        else:
          S_sym_full = np.zeros((tot, tot), dtype=np.float64)
          p0 = 0
          for blk in S_sym_blocks:
            nb_i = blk.shape[0]
            S_sym_full[p0:p0 + nb_i, p0:p0 + nb_i] = blk
            p0 += nb_i
          inv_mat = np.linalg.inv(self.mat)
          S_desym = np.dot(inv_mat.T, np.dot(S_sym_full, inv_mat))
        S_desym = 0.5 * (S_desym + S_desym.T)
      else:
        S_desym = S_sym_blocks[0].copy()
    else:
      S_int = self._ao_dipole_cache[0] if (self._ao_dipole_cache is not None) else self._compute_analytical_overlap()
      if (self.fact is not None) and (not np.all(self.fact == 1.0)):
        f_vec = self.fact
        S_desym = (f_vec[:, np.newaxis] * S_int) * f_vec[np.newaxis, :]
        S_desym = 0.5 * (S_desym + S_desym.T)
      else:
        S_desym = S_int
      if has_sym:
        S_sym_blocks = []
        p0 = 0
        for nb in self.N_bas:
          nb_i = int(nb)
          M_blk = self.mat[:, p0:p0 + nb_i]
          blk = np.dot(M_blk.T, np.dot(S_desym, M_blk)) if (nb_i > 0) else np.zeros((0, 0), dtype=np.float64)
          S_sym_blocks.append(0.5 * (blk + blk.T))
          p0 += nb_i
      else:
        S_sym_blocks = [S_desym.copy()]
    self._overlap_cache = (S_sym_blocks, S_desym)
    return self._overlap_cache

  # Shared spectral decomposition of S_desym for S_desym^(1/2) and S_desym^(-1/2)
  def _get_desym_overlap_eigs(self, _ctx=None):
    if (self._desym_eigs_cache is not None):
      return self._desym_eigs_cache
    S_sym_blocks, S_desym = self._get_overlap_matrices(_ctx=_ctx)
    has_sym = (len(self.N_bas) > 1) and (self.mat is not None)
    col_d = self._get_desym_col_norm2() if has_sym else None
    if (col_d is not None) and (S_sym_blocks is not None):
      inv_sd = 1.0 / np.sqrt(col_d)
      uv_blocks = []
      max_w = 0.0
      p0 = 0
      for blk in S_sym_blocks:
        nb_i = blk.shape[0]
        if (nb_i > 0):
          sc = inv_sd[p0:p0 + nb_i]
          s_tilde = (sc[:, np.newaxis] * blk) * sc[np.newaxis, :]
          w_b, v_b = np.linalg.eigh(0.5 * (s_tilde + s_tilde.T))
          mw = float(np.max(w_b))
          if (mw > max_w):
            max_w = mw
          U_blk = self.mat[:, p0:p0 + nb_i] * sc[np.newaxis, :]
          uv_blocks.append((w_b, np.dot(U_blk, v_b)))
        p0 += nb_i
      self._desym_eigs_cache = ('blocks', uv_blocks, max_w)
    else:
      S_sym = 0.5 * (S_desym + S_desym.T)
      if (S_sym.shape[0] == 0):
        self._desym_eigs_cache = ('full', np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64), 0.0)
      else:
        w, v = np.linalg.eigh(S_sym)
        self._desym_eigs_cache = ('full', w, v, float(np.max(w)))
    return self._desym_eigs_cache

  # Obtain symmetric square root S_desym^(1/2) of the desymmetrized AO overlap matrix
  def _get_desym_sqrt_overlap(self, _ctx=None):
    if (self._s_half_cache is not None):
      return self._s_half_cache
    tot = int(sum(self.N_bas))
    if (tot == 0):
      return np.zeros((0, 0), dtype=np.float64)
    mode, d1, d2 = self._get_desym_overlap_eigs(_ctx=_ctx)[:3]
    if (mode == 'blocks'):
      uv_blocks, max_w = d1, d2
      S_half = np.zeros((tot, tot), dtype=np.float64)
      if (max_w > 0.0):
        thr = 1e-10 * max_w
        for w_b, UV in uv_blocks:
          sw = np.where(w_b > thr, np.sqrt(np.maximum(w_b, 0.0)), 0.0)
          S_half += np.dot(UV * sw[np.newaxis, :], UV.T)
      S_half = 0.5 * (S_half + S_half.T)
    else:
      w, v, max_w = self._desym_eigs_cache[1:]
      if (max_w <= 0.0):
        S_half = np.zeros((tot, tot), dtype=np.float64)
      else:
        thr = 1e-10 * max_w
        sw = np.where(w > thr, np.sqrt(np.maximum(w, 0.0)), 0.0)
        X = np.dot(v * sw[np.newaxis, :], v.T)
        S_half = 0.5 * (X + X.T)
    self._s_half_cache = S_half
    return S_half

  # Obtain cached symmetry-block Löwdin factors (sqrtS_blocks, X_blocks, X_ao) for AO-basis DMs
  def _get_sym_lowdin_factors(self, _ctx=None):
    if (self._sym_lowdin_cache is not None):
      return self._sym_lowdin_cache
    S_blocks, _ = self._get_overlap_matrices(_ctx=_ctx)
    tot = int(sum(self.N_bas))
    blk_eigs = []
    max_s = 0.0
    for blk in S_blocks:
      nb_i = blk.shape[0]
      if (nb_i > 0):
        w_b, v_b = np.linalg.eigh(0.5 * (blk + blk.T))
        mw = float(np.max(w_b))
        if (mw > max_s):
          max_s = mw
        blk_eigs.append((nb_i, w_b, v_b))
      else:
        blk_eigs.append((0, None, None))
    thr = 1e-10 * max_s if (max_s > 0.0) else 0.0
    sqrtS_blocks = []
    X_blocks = []
    X_ao = np.zeros((tot, tot), dtype=np.float64)
    has_sym_mat = (len(self.N_bas) > 1) and (self.mat is not None)
    scale_fact = (not has_sym_mat) and (self.fact is not None) and (not np.all(self.fact == 1.0))
    p0 = 0
    for nb_i, w_b, v_b in blk_eigs:
      if (nb_i > 0):
        if (max_s > 0.0):
          sw = np.where(w_b > thr, np.sqrt(np.maximum(w_b, 0.0)), 0.0)
          inv_sw = np.where(w_b > thr, 1.0 / np.sqrt(np.maximum(w_b, thr)), 0.0)
        else:
          sw = np.zeros_like(w_b)
          inv_sw = np.zeros_like(w_b)
        sq_b = np.dot(v_b * sw[np.newaxis, :], v_b.T)
        sq_b = 0.5 * (sq_b + sq_b.T)
        xb = np.dot(v_b * inv_sw[np.newaxis, :], v_b.T)
        xb = 0.5 * (xb + xb.T)
        sqrtS_blocks.append(sq_b)
        X_blocks.append(xb)
        if has_sym_mat:
          X_ao[p0:p0 + nb_i, :] = np.dot(xb.T, self.mat[:, p0:p0 + nb_i].T)
        elif scale_fact:
          X_ao[p0:p0 + nb_i, :] = xb.T * self.fact[np.newaxis, :]
        else:
          X_ao[p0:p0 + nb_i, :] = xb.T
        p0 += nb_i
      else:
        sqrtS_blocks.append(np.zeros((0, 0), dtype=np.float64))
        X_blocks.append(np.zeros((0, 0), dtype=np.float64))
    self._sym_lowdin_cache = (sqrtS_blocks, X_blocks, np.ascontiguousarray(X_ao, dtype=np.float64))
    return self._sym_lowdin_cache

  # Prepare and cache active NTO pairs, pre-sorted response MOs, and per-atom Löwdin Gram blocks
  def _get_cond_proj_data(self, mask=None, _ctx=None):
    n_pairs = min(len(self.MO_a), len(self.MO_b))
    interleaved_mask = (mask is not None) and (len(mask) == 2 * n_pairs)
    if (mask is None):
      pair_mask = None
    elif interleaved_mask:
      pair_mask = tuple(bool(mask[2 * ii]) and bool(mask[2 * ii + 1]) for ii in range(n_pairs))
    else:
      pair_mask = tuple(((ii >= len(mask)) or bool(mask[ii])) for ii in range(n_pairs))

    cache_key = (
      id(self.MO_a), id(self.MO_b),
      tuple(id(self.MO_a[ii]['coeff']) for ii in range(n_pairs)),
      tuple(id(self.MO_b[ii]['coeff']) for ii in range(n_pairs)),
      pair_mask,
    )
    if (self._cond_proj_cache is not None) and (self._cond_proj_cache['key'] == cache_key):
      return self._cond_proj_cache

    self._cond_nto_grid_cache.clear()
    self._cond_nto_grid_bytes = 0

    active_pairs = []
    w_list = []
    for ii in range(n_pairs):
      if (pair_mask is not None) and (not pair_mask[ii]):
        continue
      w_val = float(self.MO_a[ii]['occup'])
      if (w_val > self.eps):
        active_pairs.append(ii)
        w_list.append(w_val)

    tot_bas = int(sum(self.N_bas))
    if (not active_pairs) or (tot_bas == 0):
      data = {'key': cache_key, 'M': 0}
      self._cond_proj_cache = data
      return data

    w_vals = np.asarray(w_list, dtype=np.float64)
    hole_mos = [self.MO_b[ii]['coeff'] for ii in active_pairs]
    part_mos = [self.MO_a[ii]['coeff'] for ii in active_pairs]
    is_cplx = any(np.iscomplexobj(c) for c in hole_mos) or any(np.iscomplexobj(c) for c in part_mos)
    dt = np.complex128 if is_cplx else np.float64

    C_hole = np.asarray(hole_mos, dtype=dt)
    C_part = np.asarray(part_mos, dtype=dt)

    def _thresh(arr):
      if np.iscomplexobj(arr):
        cr = arr.real.copy()
        ci = arr.imag.copy()
        cr[np.abs(cr) <= self.eps] = 0.0
        ci[np.abs(ci) <= self.eps] = 0.0
        return np.ascontiguousarray((cr + 1j * ci) if np.any(ci != 0.0) else cr)
      out = arr.copy()
      out[np.abs(out) <= self.eps] = 0.0
      return np.ascontiguousarray(out, dtype=np.float64)

    qm_atoms = [i for i, c in enumerate(self.centers) if c.get('bf_ids')]
    qm_set = frozenset(qm_atoms)
    qm_slot = {a_idx: slot for slot, a_idx in enumerate(qm_atoms)}

    data = {
      'key': cache_key,
      'M': int(w_vals.size),
      'w_vals': w_vals,
      's_vals': np.sqrt(w_vals),
      'dt': dt,
      'C_hole': C_hole,
      'C_part': C_part,
      'C_hole_sorted': _thresh(C_hole[:, self.bf_sort]),
      'C_part_sorted': _thresh(C_part[:, self.bf_sort]),
      'qm_atoms': qm_atoms,
      'qm_set': qm_set,
      'qm_slot': qm_slot,
      'Q_hole': None,
      'Q_part': None,
      'G_hole': None,
      'G_part': None,
      'omega_atom': None,
    }
    self._cond_proj_cache = data
    return data

  def is_transition_nto_mode(self):
    if (not self.MO_a) or (not self.MO_b):
      return False
    if (self.current_orbs is not None):
      base_d = normalize_density_label(self.current_orbs[0])
      return base_d.startswith('Transition') or (base_d == 'WFA')
    return False

  def has_transition_phase(self):
    return bool(getattr(self, 'nto_phase_consistent', True))

  def has_charge_transfer_matrix(self, mask=None):
    if (not self.is_transition_nto_mode()) or (not self.has_transition_phase()) or (int(sum(self.N_bas)) == 0):
      return False
    if not any(c.get('bf_ids') for c in self.centers):
      return False
    n_pairs = min(len(self.MO_a), len(self.MO_b))
    if (n_pairs == 0):
      return False
    interleaved_mask = (mask is not None) and (len(mask) == 2 * n_pairs)
    for ii in range(n_pairs):
      if (mask is not None):
        if interleaved_mask:
          if not (bool(mask[2 * ii]) and bool(mask[2 * ii + 1])):
            continue
        elif (ii < len(mask)) and (not bool(mask[ii])):
          continue
      if (float(self.MO_a[ii]['occup']) > self.eps):
        return True
    return False

  def _clean_atom_and_element_labels(self):
    n_atoms = len(self.centers)
    raw_atom_labels = self._disambiguated_center_labels([c.get('name', '') for c in self.centers])
    base_names = [nm.split(':', 1)[0].strip() for nm in raw_atom_labels]
    base_counts = {}
    for bn in base_names:
      base_counts[bn] = base_counts.get(bn, 0) + 1
    atom_labels = [
      (base_names[i] if (raw_atom_labels[i].endswith(':E') and (base_counts[base_names[i]] == 1)) else raw_atom_labels[i])
      for i in range(n_atoms)
    ]
    elem_labels = []
    for i, c in enumerate(self.centers):
      zv = int(c.get('Z', 0))
      sym = _Z_TO_SYMBOL.get(zv, '').capitalize()
      if (not sym):
        raw_s = re.sub(r'[^A-Za-z]+', '', clean_center_label(c.get('name', '')).split(':', 1)[0])
        sym = raw_s.capitalize() if raw_s else atom_labels[i]
      elem_labels.append(sym)
    return (atom_labels, elem_labels)

  def _get_qm_bf_views(self, qm_atoms):
    tot_bas = int(sum(self.N_bas))
    key = tuple(qm_atoms)
    if (self._qm_bf_views_cache is not None) and (self._qm_bf_views_cache[0] == key):
      return self._qm_bf_views_cache[1:]
    views = []
    P_qm = np.zeros((len(qm_atoms), tot_bas), dtype=np.float64)
    for slot, a_idx in enumerate(qm_atoms):
      bfs = self.centers[a_idx]['bf_ids']
      if bfs:
        b0, b1 = int(bfs[0]), int(bfs[-1]) + 1
        if (len(bfs) == (b1 - b0)) and (bfs == list(range(b0, b1))):
          sl = slice(b0, b1)
        else:
          sl = np.asarray(bfs, dtype=np.intp)
        views.append(sl)
        P_qm[slot, sl] = 1.0
      else:
        views.append(slice(0, 0))
    self._qm_bf_views_cache = (key, views, P_qm)
    return (views, P_qm)

  def _ensure_pdata_omega_atom(self, pdata, _ctx=None):
    qm_atoms = list(pdata.get('qm_atoms') or [i for i, c in enumerate(self.centers) if c.get('bf_ids')])
    if (not qm_atoms):
      raise ValueError('No basis-bearing atoms are present in the structure')
    n_qm = len(qm_atoms)
    M = int(pdata['M'])
    if (M == 0):
      return (qm_atoms, np.zeros((n_qm, n_qm), dtype=np.float64), np.zeros(0, dtype=np.float64))
    w_vals = pdata['w_vals']
    omega_atom = pdata.get('omega_atom')
    if (omega_atom is None):
      tot_bas = int(sum(self.N_bas))
      has_fact = (self.fact is not None) and (not np.all(self.fact == 1.0))
      S_half = self._get_desym_sqrt_overlap(_ctx=_ctx)
      s_vals = pdata['s_vals']
      Q_hole = pdata['Q_hole']
      if (Q_hole is None):
        ch_in = (pdata['C_hole'] / self.fact[np.newaxis, :]) if has_fact else pdata['C_hole']
        Q_hole = np.dot(S_half, ch_in.T) * s_vals[np.newaxis, :]
        pdata['Q_hole'] = Q_hole
      cp_in = (pdata['C_part'] / self.fact[np.newaxis, :]) if has_fact else pdata['C_part']
      U_part = np.dot(S_half, cp_in.T)
      if (pdata['Q_part'] is None):
        pdata['Q_part'] = U_part * s_vals[np.newaxis, :]

      bf_views, P_qm = self._get_qm_bf_views(qm_atoms)
      dt_item = np.dtype(pdata['dt']).itemsize
      can_cache_g = (n_qm * M * M * dt_item <= 32 * (2 ** 20))
      prefer_t_lowdin = (pdata['G_hole'] is None) and (
        (M > tot_bas)
        or (not can_cache_g)
        or ((2 * tot_bas + n_qm * n_qm) * M * M > tot_bas * tot_bas * (M + n_qm))
      )
      if (not prefer_t_lowdin) and (M <= tot_bas) and can_cache_g:
        G_hole = pdata['G_hole']
        if (G_hole is None):
          G_hole = np.empty((n_qm, M, M), dtype=pdata['dt'])
          for slot, sl in enumerate(bf_views):
            Qa = Q_hole[sl, :]
            G_hole[slot] = np.dot(Qa.T, Qa.conj())
          pdata['G_hole'] = G_hole
        P_part = np.empty((n_qm, M, M), dtype=pdata['dt'])
        for slot, sl in enumerate(bf_views):
          Ub = U_part[sl, :]
          P_part[slot] = np.dot(Ub.T, Ub.conj())
        if (pdata['G_part'] is None):
          pdata['G_part'] = P_part * (s_vals[:, np.newaxis] * s_vals[np.newaxis, :])
        Fh = G_hole.reshape((n_qm, M * M))
        Fp = P_part.reshape((n_qm, M * M))
        omega_atom = np.ascontiguousarray(np.real(np.dot(Fh, Fp.conj().T)), dtype=np.float64)
      else:
        T_lowdin = np.dot(Q_hole, U_part.conj().T)
        if np.iscomplexobj(T_lowdin):
          T2 = T_lowdin.real * T_lowdin.real + T_lowdin.imag * T_lowdin.imag
        else:
          T2 = T_lowdin * T_lowdin
        omega_atom = np.ascontiguousarray(np.dot(P_qm, np.dot(T2, P_qm.T)), dtype=np.float64)
      np.maximum(omega_atom, 0.0, out=omega_atom)
      pdata['omega_atom'] = omega_atom
    return (qm_atoms, omega_atom, w_vals)

  def _aggregate_ct_from_pdata(self, pdata, fragments=None, _ctx=None):
    qm_atoms, omega_atom, w_vals = self._ensure_pdata_omega_atom(pdata, _ctx=_ctx)
    atom_labels, elem_labels = self._clean_atom_and_element_labels()
    grouping, frag_defs = resolve_ct_fragments(self.centers, qm_atoms, atom_labels, elem_labels, fragments=fragments)
    n_qm = len(qm_atoms)
    n_frag = len(frag_defs)
    M = int(pdata['M'])

    qm_slot = pdata.get('qm_slot') or {a_idx: slot for slot, a_idx in enumerate(qm_atoms)}
    frag_slots = [[qm_slot[a] for a in fd['atoms'] if (a in qm_slot)] for fd in frag_defs]
    if (grouping == 'atoms') and (n_frag == n_qm) and all((len(sl) == 1) and (sl[0] == idx) for idx, sl in enumerate(frag_slots)):
      om_mat = omega_atom.copy()
    else:
      P_frag = np.zeros((n_frag, n_qm), dtype=np.float64)
      for f_i, slots in enumerate(frag_slots):
        if slots:
          P_frag[f_i, slots] = 1.0
      om_mat = np.ascontiguousarray(np.dot(P_frag, np.dot(omega_atom, P_frag.T)), dtype=np.float64)
      np.maximum(om_mat, 0.0, out=om_mat)

    omega_tot = float(np.sum(w_vals)) if (w_vals.size > 0) else 0.0
    inv_om = (1.0 / omega_tot) if (omega_tot > self.eps) else 0.0
    norm_mat = np.ascontiguousarray(om_mat * inv_om, dtype=np.float64)

    q_h = np.ascontiguousarray(np.sum(om_mat, axis=1), dtype=np.float64)
    q_p = np.ascontiguousarray(np.sum(om_mat, axis=0), dtype=np.float64)
    f_h = np.ascontiguousarray(q_h * inv_om, dtype=np.float64)
    f_p = np.ascontiguousarray(q_p * inv_om, dtype=np.float64)

    q_h_atom = np.sum(omega_atom, axis=1)
    q_p_atom = np.sum(omega_atom, axis=0)

    if (omega_tot > self.eps):
      om2 = omega_tot * omega_tot
      ct_val = float(max(0.0, min(1.0, (omega_tot - float(np.trace(om_mat))) * inv_om)))
      ct_atom = float(max(0.0, min(1.0, (omega_tot - float(np.trace(omega_atom))) * inv_om)))
      ct_net = float(max(0.0, min(1.0, 0.5 * float(np.sum(np.abs(q_p - q_h))) * inv_om)))
      sum_w2 = float(np.dot(w_vals, w_vals))
      pr_nto = (om2 / sum_w2) if (sum_w2 > 0.0) else 0.0
      sum_qh2 = float(np.dot(q_h, q_h))
      sum_qp2 = float(np.dot(q_p, q_p))
      pr_h = (om2 / sum_qh2) if (sum_qh2 > 0.0) else 0.0
      pr_p = (om2 / sum_qp2) if (sum_qp2 > 0.0) else 0.0
      pr_avg = 0.5 * (pr_h + pr_p)
      sum_om2 = float(np.sum(om_mat * om_mat))
      coh_val = (om2 / (pr_avg * sum_om2)) if ((pr_avg > 0.0) and (sum_om2 > 0.0)) else 0.0
      idx_1based = np.arange(1, n_frag + 1, dtype=np.float64)
      pos_h = float(np.dot(idx_1based, f_h))
      pos_p = float(np.dot(idx_1based, f_p))
      pos_avg = 0.5 * (pos_h + pos_p)

      R_qm = np.array([self.centers[a_idx]['xyz'] for a_idx in qm_atoms], dtype=np.float64)
      fh_atom = q_h_atom * inv_om
      fp_atom = q_p_atom * inv_om
      r_h = np.dot(fh_atom, R_qm)
      r_p = np.dot(fp_atom, R_qm)
      d_he_bohr = float(np.linalg.norm(r_p - r_h))
      diff_R = R_qm[:, np.newaxis, :] - R_qm[np.newaxis, :, :]
      dist2_mat = np.sum(diff_R * diff_R, axis=2)
      d_exc_bohr = math.sqrt(max(0.0, float(np.sum(omega_atom * dist2_mat)) * inv_om))
      sig_h_bohr = math.sqrt(max(0.0, float(np.dot(fh_atom, np.sum((R_qm - r_h[np.newaxis, :]) ** 2, axis=1)))))
      sig_p_bohr = math.sqrt(max(0.0, float(np.dot(fp_atom, np.sum((R_qm - r_p[np.newaxis, :]) ** 2, axis=1)))))
    else:
      ct_val = 0.0
      ct_atom = 0.0
      ct_net = 0.0
      pr_nto = 0.0
      pr_h = 0.0
      pr_p = 0.0
      pr_avg = 0.0
      coh_val = 0.0
      pos_h = 0.0
      pos_p = 0.0
      pos_avg = 0.0
      r_h = np.zeros(3, dtype=np.float64)
      r_p = np.zeros(3, dtype=np.float64)
      d_he_bohr = 0.0
      d_exc_bohr = 0.0
      sig_h_bohr = 0.0
      sig_p_bohr = 0.0

    inv_ang = 1.0 / angstrom
    return {
      'omega': omega_tot,
      'n_pairs': M,
      'nto_weights': w_vals.copy(),
      'grouping': grouping,
      'labels': tuple(fd['label'] for fd in frag_defs),
      'fragments': tuple(frag_defs),
      'qm_atoms': tuple(qm_atoms),
      'atom_labels': tuple(atom_labels[a_idx] for a_idx in qm_atoms),
      'atom_matrix': omega_atom.copy(),
      'matrix': om_mat,
      'normalized': norm_mat,
      'hole_populations': q_h,
      'particle_populations': q_p,
      'hole_fractions': f_h,
      'particle_fractions': f_p,
      'ct': ct_val,
      'ct_atomic': ct_atom,
      'ct_net': ct_net,
      'pr_nto': pr_nto,
      'pr_hole': pr_h,
      'pr_particle': pr_p,
      'pr': pr_avg,
      'coh': coh_val,
      'pos_hole': pos_h,
      'pos_particle': pos_p,
      'pos': pos_avg,
      'hole_centroid_bohr': np.ascontiguousarray(r_h, dtype=np.float64),
      'particle_centroid_bohr': np.ascontiguousarray(r_p, dtype=np.float64),
      'd_he_bohr': d_he_bohr,
      'd_he_angstrom': d_he_bohr * inv_ang,
      'd_exc_bohr': d_exc_bohr,
      'd_exc_angstrom': d_exc_bohr * inv_ang,
      'sigma_hole_bohr': sig_h_bohr,
      'sigma_hole_angstrom': sig_h_bohr * inv_ang,
      'sigma_particle_bohr': sig_p_bohr,
      'sigma_particle_angstrom': sig_p_bohr * inv_ang,
    }

  # Compute Löwdin electron-hole correlation matrix Omega_{AB} (Om_formula == 2;
  # Plasser & Lischka, J. Chem. Theory Comput. 2012, 8, 2777; Plasser, J. Chem. Phys.
  # 2020, 152, 084108) and charge-transfer / exciton descriptors across atoms or fragments.
  def compute_charge_transfer_matrix(self, fragments=None, mask=None, _ctx=None):
    if (not self.is_transition_nto_mode()):
      raise ValueError('Charge-transfer matrix requires paired hole/particle transition orbitals (Transition or WFA *_NTO)')
    if (int(sum(self.N_bas)) == 0):
      raise ValueError('Charge-transfer matrix requires an analytical basis set')
    pdata = self._get_cond_proj_data(mask=mask, _ctx=_ctx)
    return self._aggregate_ct_from_pdata(pdata, fragments=fragments, _ctx=_ctx)

  # Evaluate Omega_{AB} for an explicit (density, root) transition selection without
  # mutating the active self.MO / self.current_orbs state when it differs.
  def compute_charge_transfer_for_selection(self, density=None, root=None, fragments=None, mask=None, _ctx=None):
    if (density is None):
      return self.compute_charge_transfer_matrix(fragments=fragments, mask=mask, _ctx=_ctx)
    base_density, is_so = parse_density_label(density)
    canon_density = '{0} (SO)'.format(base_density) if is_so else base_density
    if ((canon_density, root) == self.current_orbs):
      return self.compute_charge_transfer_matrix(fragments=fragments, mask=mask, _ctx=_ctx)
    if (int(sum(self.N_bas)) == 0):
      raise ValueError('Charge-transfer matrix requires an analytical basis set')

    mask_key = tuple(bool(x) for x in mask) if (mask is not None) else None
    sel_key = (canon_density, root, mask_key)
    pdata = self._omega_sel_cache.get(sel_key)
    if (pdata is not None):
      self._omega_sel_cache.move_to_end(sel_key)
      return self._aggregate_ct_from_pdata(pdata, fragments=fragments, _ctx=_ctx)

    saved_state = (
      self.current_orbs, self.MO, self.MO_a, self.MO_b, self._saved_non_ao,
      self._cond_proj_cache, OrderedDict(self._cond_nto_grid_cache), self._cond_nto_grid_bytes,
      self._unpaired_cache, OrderedDict(self._comp_cache), dict(self._dipole_cache),
    )
    try:
      self.get_orbitals(density, root, _ctx=_ctx)
      if (not self.is_transition_nto_mode()):
        raise ValueError('Charge-transfer matrix requires paired hole/particle transition orbitals (Transition or WFA *_NTO)')
      pdata = self._get_cond_proj_data(mask=mask, _ctx=_ctx)
      self._ensure_pdata_omega_atom(pdata, _ctx=_ctx)
      self._omega_sel_cache[sel_key] = pdata
      while (len(self._omega_sel_cache) > 8):
        self._omega_sel_cache.popitem(last=False)
      return self._aggregate_ct_from_pdata(pdata, fragments=fragments, _ctx=_ctx)
    finally:
      (
        self.current_orbs, self.MO, self.MO_a, self.MO_b, self._saved_non_ao,
        self._cond_proj_cache, self._cond_nto_grid_cache, self._cond_nto_grid_bytes,
        self._unpaired_cache, self._comp_cache, self._dipole_cache,
      ) = saved_state

  # Compute Löwdin-projected conditional subspace (occups, W_keep, C_resp_sorted).
  # W_keep is None when all basis-bearing atoms are selected (identity rotation on C_resp_sorted).
  def conditional_transition_subspace(self, kind, atoms, mask=None, _ctx=None):
    if (kind not in ('conditional_hole', 'conditional_particle')):
      raise ValueError('Unknown conditional density kind: {0!r}'.format(kind))
    if (not self.MO_a) or (not self.MO_b):
      raise ValueError('Conditional electron-hole densities require paired hole/particle transition orbitals')

    tot_bas = int(sum(self.N_bas))
    empty_c = np.zeros((0, tot_bas), dtype=np.float64)
    if (tot_bas == 0) or (not atoms):
      return (np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64), empty_c)

    pdata = self._get_cond_proj_data(mask=mask, _ctx=_ctx)
    M = pdata['M']
    if (M == 0):
      return (np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64), empty_c)

    qm_set = pdata['qm_set']
    sel_qm = [a for a in set(int(x) for x in atoms) if (a in qm_set)]
    if (not sel_qm):
      return (np.zeros(0, dtype=np.float64), np.zeros((M, 0), dtype=pdata['dt']), empty_c)

    is_cp = (kind == 'conditional_particle')
    sign = 1.0 if is_cp else -1.0
    C_resp_sorted = pdata['C_part_sorted'] if is_cp else pdata['C_hole_sorted']

    if (len(sel_qm) == len(qm_set)):
      return (np.ascontiguousarray(sign * pdata['w_vals'], dtype=np.float64), None, C_resp_sorted)

    q_key = 'Q_hole' if is_cp else 'Q_part'
    g_key = 'G_hole' if is_cp else 'G_part'
    Q_scaled = pdata[q_key]
    if (Q_scaled is None):
      C_probe = pdata['C_hole'] if is_cp else pdata['C_part']
      f_vec = self.fact if (self.fact is not None) else np.ones(tot_bas, dtype=np.float64)
      S_half = self._get_desym_sqrt_overlap(_ctx=_ctx)
      Q_scaled = np.dot(S_half, (C_probe / f_vec[np.newaxis, :]).T) * pdata['s_vals'][np.newaxis, :]
      pdata[q_key] = Q_scaled
      qm_atoms = pdata['qm_atoms']
      if (len(qm_atoms) * M * M * np.dtype(pdata['dt']).itemsize <= 32 * (2 ** 20)):
        G_arr = np.empty((len(qm_atoms), M, M), dtype=pdata['dt'])
        for slot, a_idx in enumerate(qm_atoms):
          Qa = Q_scaled[self.centers[a_idx]['bf_ids'], :]
          G_arr[slot] = np.dot(Qa.T, Qa.conj())
        pdata[g_key] = G_arr

    G_arr = pdata[g_key]
    if (G_arr is not None):
      qm_slot = pdata['qm_slot']
      slots = [qm_slot[a] for a in sel_qm]
      n_qm = len(pdata['qm_atoms'])
      if (len(slots) == 1):
        M_mat = G_arr[slots[0]]
      elif (len(slots) * 2 <= n_qm):
        M_mat = np.sum(G_arr[slots], axis=0)
      else:
        comp_slots = [s for s in range(n_qm) if (s not in set(slots))]
        M_mat = np.diag(pdata['w_vals']).astype(pdata['dt']) - np.sum(G_arr[comp_slots], axis=0)
    else:
      bf_ids = [b for a in sel_qm for b in self.centers[a]['bf_ids']]
      QA = Q_scaled[bf_ids, :]
      M_mat = np.dot(QA.T, QA.conj())

    lam, W = np.linalg.eigh(0.5 * (M_mat + M_mat.conj().T))
    keep = np.flatnonzero(lam > self.eps)[::-1]
    if (keep.size == 0):
      return (np.zeros(0, dtype=np.float64), np.zeros((M, 0), dtype=pdata['dt']), C_resp_sorted)
    occups = np.ascontiguousarray(sign * lam[keep], dtype=np.float64)
    W_keep = np.ascontiguousarray(W[:, keep])
    return (occups, W_keep, C_resp_sorted)

  # Compute Löwdin-projected conditional hole or conditional particle orbitals
  # (Plasser, ChemPhotoChem 2019, 3, 702-706; TheoDORE Om_formula == 2).
  # Returns (occups, coeffs_sorted) in Pegamoid's bf_sort AO order.
  def conditional_transition_mos(self, kind, atoms, mask=None, _ctx=None):
    occups, W_keep, C_resp_sorted = self.conditional_transition_subspace(kind, atoms, mask=mask, _ctx=_ctx)
    tot_bas = int(sum(self.N_bas))
    if (occups.size == 0):
      return (np.zeros(0, dtype=np.float64), np.zeros((0, tot_bas), dtype=np.float64))
    if (W_keep is None):
      return (occups, C_resp_sorted.copy())
    coeffs_sorted = np.dot(W_keep.conj().T, C_resp_sorted)
    if np.iscomplexobj(coeffs_sorted):
      cr = coeffs_sorted.real.copy()
      ci = coeffs_sorted.imag.copy()
      cr[np.abs(cr) <= self.eps] = 0.0
      ci[np.abs(ci) <= self.eps] = 0.0
      coeffs_sorted = (cr + 1j * ci) if np.any(ci != 0.0) else cr
    else:
      coeffs_sorted[np.abs(coeffs_sorted) <= self.eps] = 0.0
    return (occups, np.ascontiguousarray(coeffs_sorted))

  # Compute spin-traced charge natural orbitals weighted by Head-Gordon's non-linear
  # unpaired-electron weight u_i = n_i^2 * (2 - n_i)^2 (Chem. Phys. Lett. 2003, 372, 508).
  # Returns (u_weights, coeffs_sorted, n_u_nl) in Pegamoid's bf_sort AO order.
  def unpaired_density_mos(self, mask=None, _ctx=None):
    tot_bas = int(sum(self.N_bas))
    if (tot_bas == 0):
      return (np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64), 0.0)

    use_ab = bool(self.MO_b) and ((not self.MO) or self.has_masked_occupied_mos(mask))
    MO_list = [j for i in zip_longest(self.MO_a, self.MO_b) for j in i] if use_ab else self.MO

    w_list = []
    c_list = []
    mask_bits = []
    has_false = False
    j = 0
    for mo_item in MO_list:
      if (mo_item is None):
        continue
      on = (mask is None) or (j >= len(mask)) or bool(mask[j])
      mask_bits.append(on)
      if (not on):
        has_false = True
      else:
        occ = float(mo_item['occup'])
        if (abs(occ) > self.eps):
          w_list.append(occ)
          c_list.append(mo_item['coeff'])
      j += 1

    eff_mask = tuple(mask_bits) if has_false else None
    cache_key = (
      use_ab,
      id(self.MO_a) if use_ab else id(self.MO),
      id(self.MO_b) if use_ab else 0,
      eff_mask,
      tuple(id(c) for c in c_list),
      tuple(w_list),
    )
    if (self._unpaired_cache is not None) and (self._unpaired_cache[0] == cache_key):
      return self._unpaired_cache[1]

    empty_res = (np.zeros(0, dtype=np.float64), np.zeros((0, tot_bas), dtype=np.float64), 0.0)
    if (not w_list):
      self._unpaired_cache = (cache_key, empty_res)
      return empty_res

    w_arr = np.asarray(w_list, dtype=np.float64)
    is_cplx = any(np.iscomplexobj(c) for c in c_list)
    dt = np.complex128 if is_cplx else np.float64
    C_act = np.asarray(c_list, dtype=dt)

    need_proj = (
      use_ab
      or bool(getattr(self.source, 'is_overlay', False))
      or (self.type in ('wfn', 'molden', 'inporb', None))
    )
    if need_proj:
      f_vec = self.fact if (self.fact is not None) else np.ones(tot_bas, dtype=np.float64)
      S_half = self._get_desym_sqrt_overlap(_ctx=_ctx)
      Q = np.dot(S_half, (C_act / f_vec[np.newaxis, :]).T)
      O_raw = np.dot(Q.conj().T, Q)
      O_mat = 0.5 * (O_raw + O_raw.conj().T)
      if np.allclose(O_mat, np.eye(w_arr.size), atol=1e-5):
        n_occ = w_arr
        C_no = C_act
      else:
        sig, Uo = np.linalg.eigh(O_mat)
        max_sig = float(np.max(sig)) if sig.size else 0.0
        if (max_sig <= 0.0):
          self._unpaired_cache = (cache_key, empty_res)
          return empty_res
        keep_s = sig > (1e-10 * max(1.0, max_sig))
        sig_k = sig[keep_s]
        Uo_k = Uo[:, keep_s]
        Xo = Uo_k / np.sqrt(sig_k)[np.newaxis, :]
        B = np.sqrt(sig_k)[:, np.newaxis] * Uo_k.conj().T
        G_eta = np.dot(B, w_arr[:, np.newaxis] * B.conj().T)
        n_occ, V = np.linalg.eigh(0.5 * (G_eta + G_eta.conj().T))
        T = np.dot(Xo, V)
        C_no = np.dot(T.T, C_act)
    else:
      n_occ = w_arr
      C_no = C_act

    u_all = (n_occ ** 2) * ((2.0 - n_occ) ** 2)
    u_thr = max(self.eps, 1e-12)
    keep_u = np.flatnonzero(u_all > u_thr)
    if (keep_u.size == 0):
      self._unpaired_cache = (cache_key, empty_res)
      return empty_res

    order_u = keep_u[np.argsort(u_all[keep_u])[::-1]]
    u_keep = np.ascontiguousarray(u_all[order_u], dtype=np.float64)
    C_sorted = C_no[order_u][:, self.bf_sort].copy()
    if np.iscomplexobj(C_sorted):
      cr = C_sorted.real
      ci = C_sorted.imag
      cr[np.abs(cr) <= self.eps] = 0.0
      ci[np.abs(ci) <= self.eps] = 0.0
      C_sorted = np.ascontiguousarray((cr + 1j * ci) if np.any(ci != 0.0) else cr)
    else:
      C_sorted[np.abs(C_sorted) <= self.eps] = 0.0
      C_sorted = np.ascontiguousarray(C_sorted, dtype=np.float64)

    res = (u_keep, C_sorted, float(np.sum(u_keep)))
    self._unpaired_cache = (cache_key, res)
    return res

  # Fast check whether the current orbital set has non-zero unpaired-electron density (N_{u,nl} > tol)
  def has_unpaired_density(self, tol=1e-4, _ctx=None):
    tol = float(tol)
    if (int(sum(self.N_bas)) == 0):
      return False
    if self.MO:
      w_nz = [float(o['occup']) for o in self.MO if (abs(float(o['occup'])) > self.eps)]
      if (not w_nz):
        return False
      if all(abs(w - 2.0) <= 1e-5 for w in w_nz):
        return False
      is_ovl_or_nonorth = (
        bool(getattr(self.source, 'is_overlay', False))
        or (self.type in ('wfn', 'molden', 'inporb', None))
      )
      if (not is_ovl_or_nonorth):
        u_sum = sum((w * w) * ((2.0 - w) ** 2) for w in w_nz)
        return bool(u_sum > tol)
      if (self.type == 'wfn'):
        tot_w = sum(w_nz)
        if (abs(tot_w - 2.0 * round(0.5 * tot_w)) > max(tol, 1e-3)):
          return True
      return bool(self.unpaired_density_mos(_ctx=_ctx)[2] > tol)
    if self.MO_a or self.MO_b:
      sum_a = sum(float(o['occup']) for o in self.MO_a if (abs(float(o['occup'])) > self.eps))
      sum_b = sum(float(o['occup']) for o in self.MO_b if (abs(float(o['occup'])) > self.eps))
      if ((abs(sum_a) + abs(sum_b)) <= tol):
        return False
      if (abs(sum_a - sum_b) > tol):
        return True
      act_a = [o for o in self.MO_a if (abs(float(o['occup'])) > self.eps)]
      act_b = [o for o in self.MO_b if (abs(float(o['occup'])) > self.eps)]
      if (
        (len(act_a) == len(act_b))
        and all((abs(float(oa['occup']) - 1.0) <= 1e-5) and (abs(float(ob['occup']) - 1.0) <= 1e-5) for oa, ob in zip(act_a, act_b))
        and all(np.allclose(oa['coeff'], ob['coeff'], atol=1e-5) for oa, ob in zip(act_a, act_b))
      ):
        return False
      return bool(self.unpaired_density_mos(_ctx=_ctx)[2] > tol)
    return False

  # Compute and cache per-orbital Löwdin (atom, l-shell) composition weights for mo_list
  def compute_mo_compositions(self, mo_list=None, _ctx=None):
    if (mo_list is None):
      mo_list = self.MO
    n_mo = len(mo_list)
    n_atoms = len(self.centers)
    tot_bas = int(sum(self.N_bas))

    coeff_ids = tuple(id(o.get('coeff')) for o in mo_list)
    ckey = (id(mo_list), n_mo, coeff_ids)
    cached = self._comp_cache.get(ckey)
    if (cached is not None):
      self._comp_cache.move_to_end(ckey)
      return cached

    raw_atom_labels = self._disambiguated_center_labels([c.get('name', '') for c in self.centers])
    base_names = [nm.split(':', 1)[0].strip() for nm in raw_atom_labels]
    base_counts = {}
    for bn in base_names:
      base_counts[bn] = base_counts.get(bn, 0) + 1
    atom_labels = [
      (base_names[i] if (raw_atom_labels[i].endswith(':E') and (base_counts[base_names[i]] == 1)) else raw_atom_labels[i])
      for i in range(n_atoms)
    ]
    elem_labels = []
    for i, c in enumerate(self.centers):
      zv = int(c.get('Z', 0))
      sym = _Z_TO_SYMBOL.get(zv, '')
      if (not sym):
        sym = re.sub(r'[^A-Za-z]+', '', clean_center_label(c.get('name', '')).split(':', 1)[0]) or atom_labels[i]
      elem_labels.append(sym)

    if (tot_bas == 0) or (n_atoms == 0) or (not self.bf_meta):
      empty_data = {
        'atom_l': np.zeros((n_mo, n_atoms, 0), dtype=np.float64),
        'atom': np.zeros((n_mo, n_atoms), dtype=np.float64),
        'l': np.zeros((n_mo, 0), dtype=np.float64),
        'norms': np.zeros(n_mo, dtype=np.float64),
        'atom_labels': atom_labels,
        'elem_labels': elem_labels,
        'l_labels': [],
        'summaries': [''] * n_mo,
        'tooltips': [''] * n_mo,
      }
      self._comp_cache[ckey] = empty_data
      return empty_data

    c_of_bf = np.array([int(m[0]) - 1 for m in self.bf_meta], dtype=np.int32)
    l_of_bf = np.array([int(m[2]) for m in self.bf_meta], dtype=np.int32)
    valid_bf = (c_of_bf >= 0) & (c_of_bf < n_atoms) & (l_of_bf >= 0)
    n_l = (int(np.max(l_of_bf[valid_bf])) + 1) if np.any(valid_bf) else 0
    l_labels = [_ang_letter(l) for l in range(n_l)]

    if (n_mo == 0) or (n_l == 0):
      empty_data = {
        'atom_l': np.zeros((n_mo, n_atoms, n_l), dtype=np.float64),
        'atom': np.zeros((n_mo, n_atoms), dtype=np.float64),
        'l': np.zeros((n_mo, n_l), dtype=np.float64),
        'norms': np.zeros(n_mo, dtype=np.float64),
        'atom_labels': atom_labels,
        'elem_labels': elem_labels,
        'l_labels': l_labels,
        'summaries': [''] * n_mo,
        'tooltips': [''] * n_mo,
      }
      self._comp_cache[ckey] = empty_data
      return empty_data

    c_rows = [o['coeff'] for o in mo_list]
    is_cplx = any(np.iscomplexobj(c) for c in c_rows)
    C_mat = np.asarray(c_rows, dtype=(np.complex128 if is_cplx else np.float64))
    has_fact = (self.fact is not None) and (not np.all(self.fact == 1.0))
    C_in = (C_mat / self.fact[np.newaxis, :]) if has_fact else C_mat
    S_half = self._get_desym_sqrt_overlap(_ctx=_ctx)
    Q_row = np.dot(C_in, S_half)
    if np.iscomplexobj(Q_row):
      W_bf = np.ascontiguousarray(Q_row.real * Q_row.real + Q_row.imag * Q_row.imag, dtype=np.float64)
    else:
      W_bf = np.ascontiguousarray(Q_row * Q_row, dtype=np.float64)

    if (not np.all(valid_bf)):
      W_bf[:, ~valid_bf] = 0.0
    norms = np.sum(W_bf, axis=1)
    inv_norms = np.where(norms > 1e-12, 1.0 / np.maximum(norms, 1e-12), 0.0)
    W_bf *= inv_norms[:, np.newaxis]

    # Fast sparse bucket projection into (n_mo, n_atoms, n_l)
    valid_idx = np.flatnonzero(valid_bf)
    flat_bins = c_of_bf[valid_idx] * n_l + l_of_bf[valid_idx]
    uniq_bins, inv_bins = np.unique(flat_bins, return_inverse=True)
    P_mat = np.zeros((valid_idx.size, uniq_bins.size), dtype=np.float64)
    P_mat[np.arange(valid_idx.size), inv_bins] = 1.0
    W_uniq = np.dot(W_bf[:, valid_idx], P_mat) if (valid_idx.size < tot_bas) else np.dot(W_bf, P_mat)

    W_flat = np.zeros((n_mo, n_atoms * n_l), dtype=np.float64)
    W_flat[:, uniq_bins] = W_uniq
    W_atom_l = W_flat.reshape((n_mo, n_atoms, n_l))
    W_atom = np.sum(W_atom_l, axis=2)
    W_l = np.sum(W_atom_l, axis=1)

    # Group atoms by element symbol and precompute vectorized group totals/maxima across all MOs
    uniq_elems = []
    elem_atom_map = {}
    for a_i, esym in enumerate(elem_labels):
      if (esym not in elem_atom_map):
        uniq_elems.append(esym)
        elem_atom_map[esym] = []
      elem_atom_map[esym].append(a_i)

    al_lbl_grid = [['{0} {1}'.format(atom_labels[a_i], l_labels[l_i]) for l_i in range(n_l)] for a_i in range(n_atoms)]
    elem_group_plans = []
    for esym in uniq_elems:
      a_list = elem_atom_map[esym]
      if (len(a_list) == 1):
        a0 = int(a_list[0])
        elem_group_plans.append((True, a0, al_lbl_grid[a0], None, None, None))
      else:
        a_idxs = np.array(a_list, dtype=np.int32)
        sub_all = W_atom_l[:, a_idxs, :]
        tot_all = np.sum(sub_all, axis=1).tolist()
        max_all = np.max(sub_all, axis=1).tolist()
        es_lbls = ['{0} {1}'.format(esym, l_labels[l_i]) for l_i in range(n_l)]
        elem_group_plans.append((False, tuple(int(x) for x in a_list), es_lbls, sub_all.tolist(), tot_all, max_all))

    W_al_list = W_atom_l.tolist()
    W_at_list = W_atom.tolist()
    W_l_list = W_l.tolist()
    norms_list = norms.tolist()
    best_flat_all = np.argmax(W_flat, axis=1).tolist()

    summaries = []
    tooltips = []
    for m_i in range(n_mo):
      if (norms_list[m_i] <= 1e-12):
        summaries.append('')
        tooltips.append('')
        continue
      mat_al = W_al_list[m_i]

      # Concise summary: keep individual atom label when single-atom or >=75% localized,
      # otherwise aggregate across atoms of the same element
      cand_items = []
      for is_single, a_info, grp_lbls, sub_m, tot_m, max_m in elem_group_plans:
        if is_single:
          row_a0 = mat_al[a_info]
          for l_i in range(n_l):
            w_val = row_a0[l_i]
            if (w_val >= 0.045):
              cand_items.append((w_val, grp_lbls[l_i]))
        else:
          tot_el = tot_m[m_i]
          max_el = max_m[m_i]
          sub_el = sub_m[m_i]
          for l_i in range(n_l):
            tw = tot_el[l_i]
            if (tw < 0.045):
              continue
            if (max_el[l_i] >= 0.75 * tw):
              for k_loc, a_idx_k in enumerate(a_info):
                w_a = sub_el[k_loc][l_i]
                if (w_a >= 0.045):
                  cand_items.append((w_a, al_lbl_grid[a_idx_k][l_i]))
            else:
              cand_items.append((tw, grp_lbls[l_i]))
      cand_items.sort(key=lambda x: (-x[0], x[1]))
      if (not cand_items):
        ba, bl = divmod(best_flat_all[m_i], n_l)
        bw = mat_al[ba][bl]
        if (bw > 0.0):
          cand_items.append((bw, al_lbl_grid[ba][bl]))
      top_parts = [
        '{0} {1:.0f}%'.format(lbl, 100.0 * wv) if (wv >= 0.095) else '{0} {1:.1f}%'.format(lbl, 100.0 * wv)
        for wv, lbl in cand_items[:4]
      ]
      summaries.append(', '.join(top_parts))

      # Detailed multi-line tooltip breakdown
      al_pairs = [
        (mat_al[a_i][l_i], atom_labels[a_i], l_labels[l_i])
        for a_i in range(n_atoms) for l_i in range(n_l)
        if (mat_al[a_i][l_i] >= 0.01)
      ]
      al_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
      row_at = W_at_list[m_i]
      at_pairs = [
        (row_at[a_i], atom_labels[a_i])
        for a_i in range(n_atoms) if (row_at[a_i] >= 0.01)
      ]
      at_pairs.sort(key=lambda x: (-x[0], x[1]))
      row_l = W_l_list[m_i]
      l_pairs = [
        (row_l[l_i], l_labels[l_i])
        for l_i in range(n_l) if (row_l[l_i] >= 0.01)
      ]
      l_pairs.sort(key=lambda x: (-x[0], x[1]))

      lines = [u'Löwdin composition:']
      if al_pairs:
        al_str = ', '.join('{0} {1} {2:.1f}%'.format(a_nm, l_nm, 100.0 * wv) for wv, a_nm, l_nm in al_pairs[:10])
        if (len(al_pairs) > 10):
          al_str += ', ...'
        lines.append('  Atom/shell: ' + al_str)
      if at_pairs:
        at_str = ', '.join('{0} {1:.1f}%'.format(a_nm, 100.0 * wv) for wv, a_nm in at_pairs[:8])
        if (len(at_pairs) > 8):
          at_str += ', ...'
        lines.append('  By atom: ' + at_str)
      if l_pairs:
        lines.append('  By l-shell: ' + ', '.join('{0} {1:.1f}%'.format(l_nm, 100.0 * wv) for wv, l_nm in l_pairs))
      tooltips.append('\n'.join(lines))

    data = {
      'atom_l': W_atom_l,
      'atom': W_atom,
      'l': W_l,
      'norms': norms,
      'atom_labels': atom_labels,
      'elem_labels': elem_labels,
      'l_labels': l_labels,
      'summaries': summaries,
      'tooltips': tooltips,
    }
    self._comp_cache[ckey] = data
    while (len(self._comp_cache) > 4):
      self._comp_cache.popitem(last=False)
    return data

  # Evaluate a composition filter query on mo_list; returns (matched_bool_array, first_clause_weights)
  def evaluate_composition_filter(self, spec, min_weight=0.20, mo_list=None, _ctx=None):
    if (mo_list is None):
      mo_list = self.MO
    n_mo = len(mo_list)
    if (spec is None) or (not str(spec).strip()):
      return (np.ones(n_mo, dtype=bool), np.ones(n_mo, dtype=np.float64))
    comp = self.compute_mo_compositions(mo_list=mo_list, _ctx=_ctx)
    W_atom_l = comp['atom_l']
    n_l = W_atom_l.shape[2]
    clauses = parse_composition_filter(self.centers, n_l, spec, default_min=min_weight)
    if (n_mo == 0):
      return (np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64))
    matched = np.ones(n_mo, dtype=bool)
    first_w = None
    for mask_2d, op_str, thr in clauses:
      if (n_l == 0) or (not np.any(mask_2d)):
        w_vec = np.zeros(n_mo, dtype=np.float64)
      else:
        a_idx, l_idx = np.nonzero(mask_2d)
        w_vec = np.sum(W_atom_l[:, a_idx, l_idx], axis=1)
      if (first_w is None):
        first_w = w_vec
      if (op_str == '>='):
        ok = (w_vec >= thr - 1e-12)
      elif (op_str == '>'):
        ok = (w_vec > thr + 1e-12)
      elif (op_str == '<='):
        ok = (w_vec <= thr + 1e-12)
      elif (op_str == '<'):
        ok = (w_vec < thr - 1e-12)
      else:
        ok = np.isclose(w_vec, thr, atol=5e-3)
      matched &= (ok & (comp['norms'] > 1e-12))
    if (first_w is None):
      first_w = np.ones(n_mo, dtype=np.float64)
    return (matched, first_w)

  # Construct raw AO or Löwdin-orthonormalized AO orbital entries
  def _build_ao_orbitals(self, lowdin=False, sym_adapted=True, _ctx=None):
    has_sym = (len(self.N_bas) > 1)
    use_sym = bool(sym_adapted) and has_sym and (self.sbf_meta is not None)
    key = (bool(lowdin), use_sym)
    if (key in self._ao_sets_cache):
      return [dict(o, coeff=o['coeff']) for o in self._ao_sets_cache[key]]

    tot = int(sum(self.N_bas))
    f_vec = self.fact if (self.fact is not None) else np.ones(tot, dtype=np.float64)
    orbs = []

    if use_sym:
      uniq_names = self._disambiguated_center_labels(self.unique_center_names)
      if lowdin:
        _, _, C_eval = self._get_sym_lowdin_factors(_ctx=_ctx)
      else:
        C_eval = np.ascontiguousarray(self.mat.T, dtype=np.float64)
      for idx_0, meta in enumerate(self.sbf_meta):
        s_idx, loc_idx, c_1, s_1, l, m, tl, is_cart = meta
        irrep_lbl = self.irrep[s_idx]
        cname = uniq_names[c_1 - 1] if (1 <= c_1 <= len(uniq_names)) else str(c_1)
        sh_str = _format_basis_shell_comp(s_1, l, m, tl, is_cart)
        lbl = '{0} [{1}, {2}]: {3} {4}'.format(idx_0 + 1, irrep_lbl, loc_idx, cname, sh_str)
        orbs.append({
          'ene': 0.0, 'occup': 0.0, 'sym': irrep_lbl, 'type': '?',
          'label': lbl, 'coeff': C_eval[idx_0].copy(),
        })
    else:
      atom_names = self._disambiguated_center_labels([c['name'] for c in self.centers])
      order = np.argsort([m[0] for m in self.bf_meta], kind='mergesort')
      if lowdin:
        mode = self._get_desym_overlap_eigs(_ctx=_ctx)[0]
        if (mode == 'blocks'):
          _, uv_blocks, max_w = self._desym_eigs_cache
          X_desym = np.zeros((tot, tot), dtype=np.float64)
          if (max_w > 0.0):
            thr = 1e-10 * max_w
            for w_b, UV in uv_blocks:
              inv_sw = np.where(w_b > thr, 1.0 / np.sqrt(np.maximum(w_b, thr)), 0.0)
              X_desym += np.dot(UV * inv_sw[np.newaxis, :], UV.T)
          X_desym = 0.5 * (X_desym + X_desym.T)
        else:
          _, w, v, max_w = self._desym_eigs_cache
          if (max_w <= 0.0):
            X_desym = np.zeros((tot, tot), dtype=np.float64)
          else:
            thr = 1e-10 * max_w
            inv_sw = np.where(w > thr, 1.0 / np.sqrt(np.maximum(w, thr)), 0.0)
            X_tmp = np.dot(v * inv_sw[np.newaxis, :], v.T)
            X_desym = 0.5 * (X_tmp + X_tmp.T)
        C_rows = np.ascontiguousarray((X_desym[:, order] * f_vec[:, np.newaxis]).T, dtype=np.float64)
      else:
        C_rows = None
      sym_tag = 'z' if has_sym else (self.irrep[0] if (len(self.irrep) == 1) else 'z')
      for disp_i, raw_i in enumerate(order):
        r_idx = int(raw_i)
        c_1, s_1, l, m, tl, is_cart = self.bf_meta[r_idx]
        cname = atom_names[c_1 - 1] if (1 <= c_1 <= len(atom_names)) else str(c_1)
        sh_str = _format_basis_shell_comp(s_1, l, m, tl, is_cart)
        lbl = '{0}: {1} {2}'.format(disp_i + 1, cname, sh_str)
        if lowdin:
          cf = C_rows[disp_i].copy()
        else:
          cf = np.zeros(tot, dtype=np.float64)
          cf[r_idx] = f_vec[r_idx]
        orbs.append({
          'ene': 0.0, 'occup': 0.0, 'sym': sym_tag, 'type': '?',
          'label': lbl, 'coeff': cf,
        })

    self._ao_sets_cache[key] = orbs
    return [dict(o, coeff=o['coeff']) for o in orbs]

  # Obtain a different set of MOs, natural/transition orbitals, or AO/Löwdin AOs
  def get_orbitals(self, density, root, _ctx=None):
    base_density, is_so = parse_density_label(density)
    canon_density = '{0} (SO)'.format(base_density) if is_so else base_density
    if ((canon_density, root) == self.current_orbs):
      return
    self._cond_proj_cache = None
    self._cond_nto_grid_cache.clear()
    self._cond_nto_grid_bytes = 0
    self._unpaired_cache = None
    self._comp_cache.clear()
    self._dipole_cache = {}
    if (canon_density in ('AO', 'Löwdin AO')):
      if ((self.current_orbs is not None) and (self.current_orbs[0] not in ('AO', 'Löwdin AO'))):
        self._saved_non_ao = (self.current_orbs, self.MO, self.MO_a, self.MO_b)
      lowdin = (canon_density == 'Löwdin AO')
      sym_adapted = (root != 'atom') and (len(self.N_bas) > 1)
      self.MO = self._build_ao_orbitals(lowdin=lowdin, sym_adapted=sym_adapted, _ctx=_ctx)
      self.MO_a = []
      self.MO_b = []
      self.current_orbs = (canon_density, root)
      return
    if ((self._saved_non_ao is not None) and (self._saved_non_ao[0] == (canon_density, root))):
      _, self.MO, self.MO_a, self.MO_b = self._saved_non_ao
      self.current_orbs = (canon_density, root)
      return
    if (self.state_provider is None):
      if ((base_density == 'State') and (not is_so) and (self.base_MO is not None)):
        self.MO = self.base_MO[0]
        self.MO_a = self.base_MO['a']
        self.MO_b = self.base_MO['b']
        self.current_orbs = (canon_density, root)
      return

    if (canon_density == 'WFA'):
      label, occ, vec = self.state_provider.get_wfa_orbitals(root, self.wfa_orbs, _ctx=_ctx)
      norb = len(occ)
      new_MO = []
      hide_zero = ('_NDO' in label) or ('_NTO' in label)
      for i, o in enumerate(occ):
        new_MO.append({
          'coeff': normalize_coeff_dtype(vec[i, :], self.eps), 'occup': o, 'type': '?', 'ene': 0.0,
          'sym': 'z', 'hide': (hide_zero and (np.abs(o) < 1e-6)),
        })
      # If these are NTOs, split into hole and particle sets
      ntos = ('_NTO' in label) and (norb % 2 == 0)
      if ntos:
        for i in range(norb // 2):
          if (not np.isclose(occ[i], -occ[-i - 1], atol=self.eps)):
            ntos = False
            break
      if ntos:
        self.MO = []
        self.MO_a = sorted(new_MO[int(norb / 2):], key=lambda i: i['occup'], reverse=True)
        self.MO_b = sorted(new_MO[:int(norb / 2)], key=lambda i: i['occup'])
        for o in self.MO_b:
          o['occup'] *= -1
      else:
        self.MO = new_MO
        self.MO_a = []
        self.MO_b = []
      self.current_orbs = (canon_density, root)
      return

    # In a PT2 calculation, density matrices include all orbitals (not only active)
    fix_frozen = False
    if (self.wf == 'PT2'):
      if (base_density == 'State') and (not is_so):
        fix_frozen = True
      tp_act = set([o['type'] for o in self.base_MO[0]])
      tp_act -= set(['F', 'D'])
    elif (self.wf == 'SI'):
      tp_act = ['?']
    else:
      tp_act = ['1', '2', '3']

    active_roots = self.so_roots if (is_so and (self.so_roots is not None)) else self.roots
    spec = self.state_provider.get_state_matrices(
      canon_density, root, wf=self.wf, roots=active_roots,
      base_MO=self.base_MO, tp_act=tp_act, sdm_available=bool(self.sdm and (not is_so)), _ctx=_ctx
    )
    algo = spec['algo']
    if (algo == 'non'):
      self.MO = self.base_MO[0]
      self.MO_a = self.base_MO['a']
      self.MO_b = self.base_MO['b']
      self.current_orbs = (canon_density, root)
      return
    if (algo == 'direct'):
      self.MO = list(spec.get('MO') or ())
      self.MO_a = list(spec.get('MO_a') or ())
      self.MO_b = list(spec.get('MO_b') or ())
      self.current_orbs = (canon_density, root)
      return

    dm = np.asarray(spec['dm'])
    sdm_raw = spec.get('sdm', False)
    sdm = False if (sdm_raw is False) else np.asarray(sdm_raw)
    sym = int(spec.get('sym', 0))
    transpose = bool(spec.get('transpose', False))
    AO = bool(spec.get('ao_basis', False))
    desym = bool(spec.get('desym', False))

    if (sdm is not False):
      if np.allclose(sdm, 0):
        sdm = False

    # When density matrices are given in (symmetrized) AO basis (e.g. RASSI, TREXIO),
    # transform them to Löwdin-orthogonalized symmetrized AOs using cached block factors
    if AO:
      sqrtS_blocks, _, X_ao = self._get_sym_lowdin_factors(_ctx=_ctx)
      tot = int(sum(self.N_bas))
      offsets = [int(np.sum(self.N_bas[:s_i])) for s_i in range(len(self.N_bas))]

      def _unpack_and_lowdin_dm(raw_dm):
        dm_dtype = np.complex128 if np.iscomplexobj(raw_dm) else np.float64
        if (raw_dm.ndim == 2) and (raw_dm.shape == (tot, tot)):
          out_D = np.array(raw_dm, dtype=dm_dtype, copy=True)
          for s_i, n_i in enumerate(self.N_bas):
            if (n_i > 0):
              j_i = offsets[s_i]
              out_D[j_i:j_i + n_i, :] = np.dot(sqrtS_blocks[s_i], out_D[j_i:j_i + n_i, :])
          for s_i, n_i in enumerate(self.N_bas):
            if (n_i > 0):
              j_i = offsets[s_i]
              out_D[:, j_i:j_i + n_i] = np.dot(out_D[:, j_i:j_i + n_i], sqrtS_blocks[s_i])
          return out_D
        out_D = np.zeros((tot, tot), dtype=dm_dtype)
        k = 0
        for s1, n1 in enumerate(self.N_bas):
          j1 = offsets[s1]
          s2 = int(np.flatnonzero(symmult[s1, :] == sym)[0])
          n2 = self.N_bas[s2]
          j2 = offsets[s2]
          if (n1 > 0) and (n2 > 0):
            blk = np.reshape(np.asarray(raw_dm[k:k + n1 * n2], dtype=dm_dtype), (n2, n1))
            out_D[j2:j2 + n2, j1:j1 + n1] = np.dot(sqrtS_blocks[s2], np.dot(blk, sqrtS_blocks[s1]))
          k += n1 * n2
        return out_D

      dm = _unpack_and_lowdin_dm(dm)
      if (sdm is not False):
        sdm = _unpack_and_lowdin_dm(sdm)

    # Obtain MOs from the density matrix
    mix_threshold = 1.0 - 1e-4

    def _classify_types_and_syms(vec_2d, act_list, assign_irrep):
      n_cols = vec_2d.shape[1]
      if (n_cols == 0):
        return ([], [])
      w2 = None
      act_types = [o['type'] for o in act_list]
      cand_types = [a for a in dict.fromkeys(tp_act) if (a in act_types)]
      if (not cand_types):
        mix_out = ['?'] * n_cols
      elif (len(cand_types) == 1) and all((t == cand_types[0]) for t in act_types):
        w2 = (vec_2d.real * vec_2d.real + vec_2d.imag * vec_2d.imag) if np.iscomplexobj(vec_2d) else (vec_2d * vec_2d)
        t0 = cand_types[0]
        s0 = np.sum(w2, axis=0)
        mix_out = [t0 if (float(s0[i]) > mix_threshold) else '?' for i in range(n_cols)]
      else:
        w2 = (vec_2d.real * vec_2d.real + vec_2d.imag * vec_2d.imag) if np.iscomplexobj(vec_2d) else (vec_2d * vec_2d)
        t_arr = np.array(act_types)
        t_hits = np.array([np.sum(w2[t_arr == a, :], axis=0) > mix_threshold for a in cand_types], dtype=bool)
        counts = np.sum(t_hits, axis=0)
        first_idx = np.argmax(t_hits, axis=0)
        mix_out = [cand_types[int(first_idx[i])] if (counts[i] == 1) else '?' for i in range(n_cols)]

      if (not assign_irrep):
        syms_out = [act_list[i]['sym'] for i in range(n_cols)]
      else:
        unique_syms = list(dict.fromkeys(o['sym'] for o in act_list))
        if (len(unique_syms) <= 1):
          syms_out = [unique_syms[0] if unique_syms else 'z'] * n_cols
        else:
          if (w2 is None):
            w2 = (vec_2d.real * vec_2d.real + vec_2d.imag * vec_2d.imag) if np.iscomplexobj(vec_2d) else (vec_2d * vec_2d)
          s_arr = np.array([o['sym'] for o in act_list])
          syms_out = ['z'] * n_cols
          assigned = np.zeros(n_cols, dtype=bool)
          for s_lbl in unique_syms:
            hit_s = (~assigned) & (np.sum(w2[s_arr == s_lbl, :], axis=0) > mix_threshold)
            if np.any(hit_s):
              for idx_c in np.flatnonzero(hit_s):
                syms_out[int(idx_c)] = s_lbl
              assigned |= hit_s
      return (mix_out, syms_out)

    # As eigenvectors
    if ('eig' in algo):
      dmlist = [dm, None, None]
      MOlist = ['MO', 'MO_a', 'MO_b']
      if (sdm is not False):
        dmlist[1] = 0.5 * (dm + sdm) # alpha density
        dmlist[2] = 0.5 * (dm - sdm) # beta density
      for dm_, MO_ in zip(dmlist, MOlist):
        if (dm_ is None):
          setattr(self, MO_, [])
          continue
        if AO:
          new_MO = []
          for s, nbas in enumerate(self.N_bas):
            new_MO.extend([{'sym': self.irrep[s], 'type': '?', 'ene': 0.0} for _ in range(nbas)])
          for i, o in enumerate(new_MO):
            o['coeff'] = X_ao[i]
          act = new_MO
        else:
          new_MO = [dict(o, coeff=o['coeff'].copy()) for o in self.base_MO[0]]
          act = [o for o in new_MO if (o['type'] in tp_act)]
          if ((base_density == 'State') and (MO_ in ['MO_a', 'MO_b'])):
            for o in new_MO:
              if (o['type'] not in tp_act):
                o['occup'] *= 0.5
        if (base_density in ['Difference', 'Spin']):
          for o in new_MO:
            o['hide'] = True
            o['occup'] = 0.0
            o['ene'] = 0.0
        # Reconstruct full active matrix if packed by lower-triangular symmetry blocks (e.g. CASPT2)
        if (len(dm_.shape) == 1):
          pk_dtype = np.complex128 if np.iscomplexobj(dm_) else np.float64
          full_dm = np.zeros((len(act), len(act)), dtype=pk_dtype)
          nMO = [(sum(self.N_bas[:i]), sum(self.N_bas[:i + 1])) for i in range(len(self.N_bas))]
          j = 0
          k = 0
          for i, _ in zip(nMO, self.N_bas):
            n = len([o for o in new_MO[i[0]:i[1]] if (o['type'] in tp_act)])
            j1 = int(n * (n + 1) / 2)
            sym_dm = np.zeros((n, n), dtype=pk_dtype)
            sym_dm[np.tril_indices(n, 0)] = dm_[j:j + j1]
            sym_dm = sym_dm + np.tril(sym_dm, -1).conj().T
            full_dm[k:k + n, k:k + n] = sym_dm
            j += j1
            k += n
          dm_ = full_dm

        # Check if off-diagonal irrep blocks exist (e.g. spin-orbit cross-irrep coupling)
        act_syms = list(dict.fromkeys(o['sym'] for o in act))
        use_full_space = desym and (len(act_syms) > 1)
        if (not use_full_space) and (len(act_syms) > 1) and (len(act) > 0):
          sym_arr = np.array([o['sym'] for o in act])
          same_sym_mask = (sym_arr[:, np.newaxis] == sym_arr[np.newaxis, :])
          off_blk = np.where(same_sym_mask, 0.0, np.abs(dm_))
          if np.any(off_blk > 100.0 * self.eps):
            use_full_space = True

        block_groups = [list(range(len(act)))] if use_full_space else [
          [i for i, o in enumerate(act) if (o['sym'] == s_lbl)] for s_lbl in act_syms
        ]
        for symidx in block_groups:
          if (len(symidx) == 0):
            continue
          symdm = dm_[np.ix_(symidx, symidx)]
          symdm = 0.5 * (symdm + symdm.conj().T)
          symact = [act[i] for i in symidx]
          occ, vec = np.linalg.eigh(symdm)
          # Match similar orbitals or sort by occupation
          if ('sort' in algo) or use_full_space:
            idx = occ.argsort()[::-1]
            occ = occ[idx]
            vec = vec[:, idx]
            n_vc = vec.shape[1]
            if (n_vc > 0):
              p_max = np.argmax(np.abs(vec), axis=0)
              v_ref = vec[p_max, np.arange(n_vc)]
              v_abs = np.abs(v_ref)
              nz_ph = (v_abs > 0.0)
              if np.any(nz_ph):
                ph = np.ones(n_vc, dtype=vec.dtype)
                ph[nz_ph] = np.conj(v_ref[nz_ph]) / v_abs[nz_ph]
                vec = vec * ph[np.newaxis, :]
          else:
            freevec = [1 for _ in symidx]
            idx = [-1 for _ in symidx]
            for i in range(len(symidx)):
              idx[i] = int(np.argmax(np.abs(vec[i, :]) * freevec))
              v_ref = vec[i, idx[i]]
              v_abs = abs(v_ref)
              if (v_abs > 0.0):
                vec[:, idx[i]] *= np.conj(v_ref) / v_abs
              freevec[idx[i]] = 0
            occ = occ[idx]
            vec = vec[:, idx]
          # Mark mixed-subspace orbitals as '?'
          mix, out_syms = _classify_types_and_syms(vec, symact, use_full_space)
          # Since gamma_{mu,nu} = sum_k n_k C_{k,mu}^* C_{k,nu} and eigh gives gamma = V diag(n) V^H, C = V^H @ base
          base_coeffs = X_ao[symidx] if AO else np.array([o['coeff'] for o in symact])
          new_coeff = np.dot(vec.conj().T, base_coeffs)
          if AO:
            occ[np.abs(occ) < 10 * self.eps] = 0.0
          norm_rows = _normalize_coeff_rows(new_coeff, self.eps)
          for o, n, c, t, s_out in zip(symact, occ, norm_rows, mix, out_syms):
            o['hide'] = False
            o['occup'] = float(n)
            o['coeff'] = c
            o['type'] = t
            o['sym'] = s_out
            o['ene'] = 0.0
          if (base_density in ['Difference', 'Spin']):
            for o in symact:
              if (np.abs(o['occup']) < 1e-6):
                o['hide'] = True
        if fix_frozen:
          f_occ = 1.0 if (MO_ in ['MO_a', 'MO_b']) else 2.0
          for o in new_MO:
            if (o['type'] == 'F'):
              o['occup'] = f_occ
        setattr(self, MO_, new_MO)
    # As singular vectors
    elif ('svd' in algo):
      if AO:
        new_MO_l = []
        new_MO_r = []
        for s, nbas in enumerate(self.N_bas):
          new_MO_l.extend([{'sym': self.irrep[s], 'type': '?', 'ene': 0.0} for _ in range(nbas)])
          new_MO_r.extend([{'sym': self.irrep[s], 'type': '?', 'ene': 0.0} for _ in range(nbas)])
        for i, (o_l, o_r) in enumerate(zip(new_MO_l, new_MO_r)):
          o_l['coeff'] = X_ao[i]
          o_r['coeff'] = X_ao[i]
        act_l = new_MO_l
        act_r = new_MO_r
      else:
        new_MO_l = [dict(o, coeff=o['coeff'].copy()) for o in self.base_MO[0]]
        new_MO_r = [dict(o, coeff=o['coeff'].copy()) for o in self.base_MO[0]]
        act_l = [o for o in new_MO_l if (o['type'] in tp_act)]
        act_r = [o for o in new_MO_r if (o['type'] in tp_act)]
      for o in new_MO_l + new_MO_r:
        o['hide'] = True
        o['occup'] = 0.0
        o['ene'] = 0.0

      act_l_syms = list(dict.fromkeys(o['sym'] for o in act_l))
      use_full_svd = desym and (len(act_l_syms) > 1)
      if (not use_full_svd) and (len(act_l_syms) > 1) and (len(act_l) > 0):
        allowed = np.zeros(dm.shape, dtype=bool)
        for s_lbl in act_l_syms:
          if (s_lbl in self.irrep):
            s1_i = self.irrep.index(s_lbl)
            s2_i = int(np.flatnonzero(symmult[s1_i, :] == sym)[0])
            if (s2_i < len(self.irrep)):
              idx1 = [i for i, o in enumerate(act_l) if (o['sym'] == s_lbl)]
              idx2 = [i for i, o in enumerate(act_r) if (o['sym'] == self.irrep[s2_i])]
              if idx1 and idx2:
                allowed[np.ix_(idx1, idx2)] = True
        if np.any(np.where(allowed, 0.0, np.abs(dm)) > 100.0 * self.eps):
          use_full_svd = True

      rl_sort = np.array([-1 for _ in act_l])
      if use_full_svd:
        svd_blocks = [(list(range(len(act_l))), list(range(len(act_r))))]
      else:
        svd_blocks = []
        for s_lbl in act_l_syms:
          s1 = self.irrep.index(s_lbl)
          s2 = int(np.flatnonzero(symmult[s1, :] == sym)[0])
          symidx1 = [i for i, o in enumerate(act_l) if (o['sym'] == s_lbl)]
          symidx2 = [i for i, o in enumerate(act_r) if (o['sym'] == self.irrep[s2])]
          svd_blocks.append((symidx1, symidx2))

      for symidx1, symidx2 in svd_blocks:
        if (len(symidx1) == 0) or (len(symidx2) == 0):
          continue
        symdm = dm[np.ix_(symidx1, symidx2)]
        symact_l = [act_l[i] for i in symidx1]
        symact_r = [act_r[i] for i in symidx2]
        if (not np.allclose(symdm, 0)):
          vec_l, occ, vec_r_h = np.linalg.svd(symdm, full_matrices=False)
          n_pairs = len(occ)
          if (n_pairs > 0):
            p_max = np.argmax(np.abs(vec_l), axis=0)
            v_ref = vec_l[p_max, np.arange(n_pairs)]
            v_abs = np.abs(v_ref)
            nz_ph = (v_abs > 0.0)
            if np.any(nz_ph):
              ph = np.ones(n_pairs, dtype=vec_l.dtype)
              ph[nz_ph] = np.conj(v_ref[nz_ph]) / v_abs[nz_ph]
              vec_l = vec_l * ph[np.newaxis, :]
              vec_r_h = vec_r_h * np.conj(ph)[:, np.newaxis]
          mix_l, syms_l = _classify_types_and_syms(vec_l, symact_l, use_full_svd)
          mix_r, syms_r = _classify_types_and_syms(vec_r_h.T, symact_r, use_full_svd)
          # Since gamma_{mu,nu} = sum_k sigma_k C_hole_{k,mu}^* C_part_{k,nu} = (U Sigma V^H)_{mu,nu}:
          # C_hole = U^H @ base_l, C_part = V^H @ base_r
          base_l = X_ao[symidx1] if AO else np.array([o['coeff'] for o in symact_l])
          base_r = X_ao[symidx2] if AO else np.array([o['coeff'] for o in symact_r])
          new_coeff_l = np.dot(vec_l.conj().T, base_l)
          new_coeff_r = np.dot(vec_r_h, base_r)
          for i, j in zip(symidx1, symidx2):
            rl_sort[j] = i
        else:
          continue
        if AO:
          occ[np.abs(occ) < 10 * self.eps] = 0.0
        norm_l = _normalize_coeff_rows(new_coeff_l, self.eps)
        norm_r = _normalize_coeff_rows(new_coeff_r, self.eps)
        for o_l, o_r, n, cl, cr, tl, tr, sl, sr in zip(symact_l, symact_r, occ, norm_l, norm_r, mix_l, mix_r, syms_l, syms_r):
          o_l['hide'] = False
          o_l['occup'] = float(n ** 2 / 2)
          o_l['coeff'] = cl
          o_l['type'] = tl
          o_l['sym'] = sl
          o_r['hide'] = False
          o_r['occup'] = float(n ** 2 / 2)
          o_r['coeff'] = cr
          o_r['type'] = tr
          o_r['sym'] = sr
        for o in symact_l + symact_r:
          if (np.abs(o['occup']) < 1e-6):
            o['hide'] = True
      # Reorder right NTOs to match left NTOs across symmetry blocks
      resort = list(new_MO_r)
      for i in np.flatnonzero(rl_sort >= 0):
        resort[i] = new_MO_r[rl_sort[i]]
      new_MO_r = resort
      self.MO = []
      if transpose:
        self.MO_a = new_MO_l
        self.MO_b = new_MO_r
      else:
        self.MO_a = new_MO_r
        self.MO_b = new_MO_l
    self.current_orbs = (canon_density, root)

  # Scale the primitive coefficients to normalize the radial part
  # Note that the coefficients refer to normalized primitives
  def normalize_rad(self):
    self._atom_groups_cache = None
    for c in self.centers:
      for l, ll in enumerate(c['basis']):
        for s in ll:
          prims = s[1]
          if (len(prims) == 1):
            prims[0][1] = 1.0
          elif (len(prims) > 1):
            ec = np.array(prims)
            nprim = ec.shape[0]
            integral = np.sum(ec[:, 1] ** 2)
            for i in range(nprim):
              for j in range(i + 1, nprim):
                cc = ec[i, 1] * ec[j, 1]
                if (cc != 0.0):
                  true_l = l + 2 * s[0]
                  ep = np.sqrt(ec[i, 0] * ec[j, 0])
                  es = (ec[i, 0] + ec[j, 0]) / 2
                  integral += 2 * cc * np.power(ep / es, 1.5 + true_l)
            fact = 1 / np.sqrt(integral)
            for p in prims:
              p[1] *= fact

  # Set the Cartesian coefficients for spherical harmonics
  def set_sph_c(self, maxl):
    self.sph_c = []
    for l in range(maxl + 1):
      s = _SPH_C_CACHE.get(l)
      if (s is None):
        s = {}
        for m in range(-l, l + 1):
          s[m] = []
          for lx in range(l + 1):
            for ly in range(l - lx + 1):
              lz = l - lx - ly
              c = float(self._c_sph(l, m, lx, ly, lz))
              c = np.sign(c) * np.sqrt(abs(c))
              if (c != 0):
                s[m].append([c, [lx, ly, lz]])
        _SPH_C_CACHE[l] = s
      self.sph_c.append(s)

  # Compute the angular component with quantum numbers l,m in an x,y,z grid
  # If cart=True, this is for a Cartesian shell
  def ang(self, x, y, z, l, m, cart=False, der=0):
    if cart:
      lx, ly, lz = m_to_cartesian_exponents(l, m)
      assert (lx >= 0) and (ly >= 0) and (lz >= 0)
      terms = [[np.sqrt(2 ** l), [lx, ly, lz]]]
    else:
      terms = self.sph_c[l][m]
    xp = [1, x]
    yp = [1, y]
    zp = [1, z]
    for _ in range(2, l + 1):
      xp.append(xp[-1] * x)
      yp.append(yp[-1] * y)
      zp.append(zp[-1] * z)
    ang = 0
    if (der > 0):
      ang_dx = 0
      ang_dy = 0
      ang_dz = 0
      if (der > 1):
        ang_lap = 0
    for c, (lx, ly, lz) in terms:
      yz = yp[ly] * zp[lz]
      ang += (c * xp[lx]) * yz
      if (der > 0):
        if (lx > 0):
          ang_dx += (c * lx * xp[lx - 1]) * yz
        if (ly > 0):
          ang_dy += (c * ly * xp[lx]) * (yp[ly - 1] * zp[lz])
        if (lz > 0):
          ang_dz += (c * lz * xp[lx]) * (yp[ly] * zp[lz - 1])
        # Real solid harmonics have zero Laplacian; only Cartesian shells can have non-zero ang_lap
        if ((der > 1) and cart):
          if (lx > 1):
            ang_lap += (c * lx * (lx - 1) * xp[lx - 2]) * yz
          if (ly > 1):
            ang_lap += (c * ly * (ly - 1) * xp[lx]) * (yp[ly - 2] * zp[lz])
          if (lz > 1):
            ang_lap += (c * lz * (lz - 1) * xp[lx]) * (yp[ly] * zp[lz - 2])
    if (der == 0):
      return ang
    elif (der == 1):
      return (ang, ang_dx, ang_dy, ang_dz)
    else:
      return (ang, ang_dx, ang_dy, ang_dz, ang_lap)

  # Compute the radial component, with quantum number l, given values of r**2
  def rad(self, r2, l, ec, p=0, cache=None, der=0):
    rad = 0
    if (der > 0):
      rad_d1 = 0
      if (der > 1):
        rad_d2 = 0
    if (p > 0):
      m = Fraction(2 * l + 1, 2 * l + 4 * p + 1)
      for i in range(2 * l + 1, 2 * l + 4 * p, 2):
        m /= i
      m = np.sqrt(float(m))
    for e, c in ec:
      if (c != 0.0):
        if ((cache is None) or ((e, p) not in cache)):
          N = np.power((2 * e) ** (3 + 2 * l) / np.pi ** 3, 0.25)
          if (p > 0):
            N *= m * np.power(4 * e, p)
          cch = N * np.exp(-e * r2)
          if (cache is not None):
            cache[(e, p)] = cch
        else:
          cch = cache[(e, p)]
        rad += c * cch
        if (der > 0):
          rad_d1 -= c * e * cch
          if (der > 1):
            rad_d2 += c * e ** 2 * cch
    if (p > 0):
      prad = np.power(r2, p)
      if (der > 0):
        prad1 = p * np.power(r2, p - 1)
        if (der > 1):
          prad2 = p * (p - 1) * np.power(r2, p - 2) if (p > 1) else 0
          rad_d2 = prad2 * rad + 2 * prad1 * rad_d1 + prad * rad_d2
        rad_d1 = prad1 * rad + prad * rad_d1
      rad = prad * rad
    if (der == 0):
      return rad
    elif (der == 1):
      return (rad, 2 * rad_d1)
    else:
      return (rad, 2 * rad_d1, 2 * (2 * l + 3) * rad_d1 + 4 * r2 * rad_d2)

  # Compute an atomic orbital as product of angular and radial components
  def ao(self, x, y, z, ec, l, m, p=0, cart=False, der=0):
    ang = self.ang(x, y, z, l, m, cart=cart, der=der)
    r2 = x ** 2 + y ** 2 + z ** 2
    rad = self.rad(r2, l, ec, p, der=der)
    if (der == 0):
      return ang * rad
    ncomp = 4 if (der == 1) else 5
    ao = np.empty((ncomp,) + x.shape)
    r0 = rad[0]
    ar1 = ang[0] * rad[1]
    ao[0] = ang[0] * r0
    ao[1] = x * ar1 if (type(ang[1]) is int) else (ang[1] * r0 + x * ar1)
    ao[2] = y * ar1 if (type(ang[2]) is int) else (ang[2] * r0 + y * ar1)
    ao[3] = z * ar1 if (type(ang[3]) is int) else (ang[3] * r0 + z * ar1)
    if (der > 1):
      ao[4] = ang[0] * rad[2] if (type(ang[4]) is int) else (ang[4] * r0 + ang[0] * rad[2])
    return ao

  # Evaluate needed atomic orbitals (and optional derivatives) on a grid
  def _eval_ao(self, x, y, z, active_bf, cache=None, offset=0, fill_c0=None, callback=None, interrupt=False, der=0, chunk_info=None):
    return eval_ao(self, x, y, z, active_bf, cache=cache, offset=offset, fill_c0=fill_c0,
                   callback=callback, interrupt=interrupt, der=der, chunk_info=chunk_info)

  # Evaluate one or more pre-sorted MO coefficient vectors on a grid
  def mo_coeffs(self, coeffs, x, y, z, cache=None, precomp=None, callback=None, interrupt=False, der=0):
    return eval_mo_coeffs(self, coeffs, x, y, z, cache=cache, precomp=precomp, callback=callback, interrupt=interrupt, der=der)

  # Compute a molecular orbital on a grid
  def mo(self, n, x, y, z, spin='n', cache=None, precomp=None, callback=None, interrupt=False, der=0):
    if (spin == 'b'):
      MO = self.MO_b[n]
    elif (spin == 'a'):
      MO = self.MO_a[n]
    else:
      MO = self.MO[n]
    coeffs = MO['coeff'][self.bf_sort]
    return eval_mo_coeffs(self, coeffs, x, y, z, cache=cache, precomp=precomp, callback=callback, interrupt=interrupt, der=der)

  # Compute electron/spin/transition/conditional/unpaired density on a grid
  def dens(self, x, y, z, cache=None, precomp=None, mask=None, spin=False, trans=False, lapl=False,
           cond_kind=None, cond_atoms=None, unpaired=False, callback=None, interrupt=False):
    return eval_dens(self, x, y, z, cache=cache, precomp=precomp, mask=mask,
                     spin=spin, trans=trans, lapl=lapl, cond_kind=cond_kind, cond_atoms=cond_atoms,
                     unpaired=unpaired, callback=callback, interrupt=interrupt)

  def _threshold_sorted_coeff(self, coeff):
    c = np.asarray(coeff)[self.bf_sort].copy()
    if np.iscomplexobj(c):
      cr = c.real
      ci = c.imag
      cr[np.abs(cr) <= self.eps] = 0.0
      ci[np.abs(ci) <= self.eps] = 0.0
      if np.any(ci != 0.0):
        return (cr + 1j * ci).astype(np.complex128, copy=False)
      return cr.astype(np.float64, copy=True)
    c[np.abs(c) <= self.eps] = 0.0
    return c.astype(np.float64, copy=False)

  # Extract (occups, coeffs_sorted) for the active electron density
  def extract_density_mos(self, mask=None):
    if self.MO_b:
      MO_list = [j for i in zip_longest(self.MO_a, self.MO_b) for j in i]
    else:
      MO_list = self.MO
    occups = []
    coeffs = []
    j = 0
    for mo_item in MO_list:
      if (mo_item is None):
        continue
      if ((mask is None) or (len(mask) < j + 1) or mask[j]):
        occup = float(mo_item['occup'])
        if (abs(occup) > self.eps):
          c = self._threshold_sorted_coeff(mo_item['coeff'])
          occups.append(occup)
          coeffs.append(c)
      j += 1
    if (len(occups) == 0):
      return (np.zeros(0, dtype=np.float64), np.zeros((0, int(sum(self.N_bas))), dtype=np.float64))
    cdtype = np.complex128 if any(np.iscomplexobj(c) for c in coeffs) else np.float64
    return (np.asarray(occups, dtype=np.float64), np.asarray(coeffs, dtype=cdtype))

  # Return True if any orbital with non-zero occupation is disabled in mask
  def has_masked_occupied_mos(self, mask):
    if (mask is None):
      return False
    if self.MO_b:
      MO_list = [j for i in zip_longest(self.MO_a, self.MO_b) for j in i]
    else:
      MO_list = self.MO
    j = 0
    for mo_item in MO_list:
      if (mo_item is None):
        continue
      if (j < len(mask)) and (not bool(mask[j])):
        if (abs(float(mo_item['occup'])) > self.eps):
          return True
      j += 1
    return False

  # Pre-contract active 1-RDM into Hermite Gaussian centers for ESP evaluation
  def prepare_esp(self, mask=None, callback=None):
    occups, coeffs_sorted = self.extract_density_mos(mask=mask)
    if (callback is not None):
      callback('Preparing ESP integrals...')
    return build_esp_hermite_data(self, occups, coeffs_sorted)

  # Fast 16-byte content digest of active density MOs & occupations for surface caching
  def esp_density_digest(self, mask=None):
    occups, coeffs_sorted = self.extract_density_mos(mask=mask)
    h = hashlib.blake2b(digest_size=16)
    h.update(b'\x02' if np.iscomplexobj(coeffs_sorted) else b'\x01')
    h.update(np.ascontiguousarray(occups).data)
    h.update(np.ascontiguousarray(coeffs_sorted).data)
    return h.digest()

  # Evaluate analytical electrostatic potential (a.u.) at arbitrary coordinates
  def esp(self, x, y, z, mask=None, include_nuc=True, precomp=None, callback=None, interrupt=False):
    return eval_esp(self, x, y, z, mask=mask, include_nuc=include_nuc,
                    precomp=precomp, callback=callback, interrupt=interrupt)

  # Extract spin-resolved ((occ_a, coeffs_a), (occ_b, coeffs_b), is_spin_polarized) MOs for 1-RDM ELF & LOL
  def extract_spin_density_mos(self, mask=None):
    nbas = int(sum(self.N_bas))
    if (not self.MO_b):
      occ, cf = self.extract_density_mos(mask=mask)
      return ((occ, cf), None, False)
    occ_a, cf_a = [], []
    occ_b, cf_b = [], []
    j = 0
    for oa, ob in zip_longest(self.MO_a, self.MO_b):
      for mo_item, occ_dst, cf_dst in ((oa, occ_a, cf_a), (ob, occ_b, cf_b)):
        if (mo_item is None):
          continue
        if ((mask is None) or (len(mask) < j + 1) or mask[j]):
          occup = float(mo_item['occup'])
          if (abs(occup) > self.eps):
            c = self._threshold_sorted_coeff(mo_item['coeff'])
            occ_dst.append(occup)
            cf_dst.append(c)
        j += 1
    dt_a = np.complex128 if any(np.iscomplexobj(c) for c in cf_a) else np.float64
    dt_b = np.complex128 if any(np.iscomplexobj(c) for c in cf_b) else np.float64
    arr_a = (
      np.asarray(occ_a, dtype=np.float64),
      np.asarray(cf_a, dtype=dt_a) if cf_a else np.zeros((0, nbas), dtype=np.float64),
    )
    arr_b = (
      np.asarray(occ_b, dtype=np.float64),
      np.asarray(cf_b, dtype=dt_b) if cf_b else np.zeros((0, nbas), dtype=np.float64),
    )
    return (arr_a, arr_b, True)

  # Compute the Laplacian of a field by central finite differences
  def laplacian(self, box, field):
    n = field.shape
    box[:, 0] /= n[0] - 1
    box[:, 1] /= n[1] - 1
    box[:, 2] /= n[2] - 1
    g = np.linalg.inv(np.dot(box.T, box))
    data = -2 * field * (sum(np.diag(g)))
    for i in range(n[0]):
      if ((i == 0) or (i == n[0] - 1)):
        data[i, :, :] = None
      else:
        data[i, :, :] += (field[i - 1, :, :] + field[i + 1, :, :]) * g[0, 0]
        if (abs(g[0, 1]) > 0):
          for j in range(1, n[1] - 1):
            data[i, j, :] += (field[i - 1, j - 1, :] + field[i + 1, j + 1, :] - field[i - 1, j + 1, :] - field[i + 1, j - 1, :]) * g[0, 1] / 2
        if (abs(g[0, 2]) > 0):
          for k in range(1, n[2] - 1):
            data[i, :, k] += (field[i - 1, :, k - 1] + field[i + 1, :, k + 1] - field[i - 1, :, k + 1] - field[i + 1, :, k - 1]) * g[0, 2] / 2
    for j in range(n[1]):
      if ((j == 0) or (j == n[1] - 1)):
        data[:, j, :] = None
      else:
        data[:, j, :] += (field[:, j - 1, :] + field[:, j + 1, :]) * g[1, 1]
        if (abs(g[1, 2]) > 0):
          for k in range(1, n[2] - 1):
            data[:, j, k] += (field[:, j - 1, k - 1] + field[:, j + 1, k + 1] - field[:, j - 1, k + 1] - field[:, j + 1, k - 1]) * g[1, 2] / 2
    for k in range(n[2]):
      if ((k == 0) or (k == n[2] - 1)):
        data[:, :, k] = None
      else:
        data[:, :, k] += (field[:, :, k - 1] + field[:, :, k + 1]) * g[2, 2]
    return data.flatten()

  # Returns binomial coefficient as a fraction
  def _binom(self, n, k):
    mk = max(k, n - k)
    try:
      binom = Fraction(math.factorial(n), math.factorial(mk))
      binom *= Fraction(1, math.factorial(n - mk))
      assert (binom.denominator == 1)
    except ValueError:
      binom = Fraction(0, 1)
    return binom

  # Computes the signed square of the coefficient for x^lx * y^ly * z^lz
  # in the real solid harmonic expansion S(l,±m); see doi: 10.1002/qua.560540202
  def _c_sph(self, l, m, lx, ly, lz):
    assert (lx + ly + lz == l) and (lx >= 0) and (ly >= 0) and (lz >= 0)
    am = abs(m)
    assert (am <= l)
    j = lx + ly - am
    if (j % 2 == 0):
      j = j // 2
    else:
      return Fraction(0, 1)
    c = 0
    for i in range((l - am) // 2 + 1):
      c += self._binom(l, i) * self._binom(i, j) * Fraction(math.factorial(2 * l - 2 * i), math.factorial(l - am - 2 * i)) * (-1) ** i
    if (c == 0):
      return Fraction(0, 1)
    c_sph = c
    c = 0
    for k in range(j + 1):
      c += self._binom(j, k) * self._binom(am, lx - 2 * k) * 1j ** (am - lx + 2 * k)
    if (m >= 0):
      c = int(np.real(c))
    else:
      c = int(np.imag(c))
    if (c == 0):
      return Fraction(0, 1)
    c_sph *= c
    if (c_sph < 0):
      c_sph *= -c_sph
    else:
      c_sph *= c_sph
    lm = 1 if (m == 0) else 2
    c = Fraction(math.factorial(l - am), math.factorial(l + am))
    c *= Fraction(lm, math.factorial(l))
    c *= Fraction(1, math.factorial(2 * l))
    c_sph *= c
    return c_sph


#===============================================================================
# In-memory volume provider for preloaded 3D numpy arrays.

class ArrayVolumeProvider(object):

  random_access = True

  def __init__(self, arrays):
    def _prep(a):
      arr = np.asarray(a)
      dt = np.complex128 if (np.iscomplexobj(arr) and np.any(arr.imag != 0.0)) else np.float64
      return np.ascontiguousarray(arr if (dt is np.complex128) else arr.real, dtype=dt)

    if isinstance(arrays, np.ndarray) and (arrays.ndim == 3):
      self._arrays = [_prep(arrays)]
    elif isinstance(arrays, np.ndarray) and (arrays.ndim == 4):
      self._arrays = [_prep(arrays[:, :, :, i]) for i in range(arrays.shape[3])]
    else:
      self._arrays = [_prep(a) for a in arrays]

  def read_volume(self, index, interrupt=False):
    return self._arrays[int(index)].copy()

  def read_volumes(self, indices, interrupt=False):
    out = []
    for idx in indices:
      if interrupt:
        break
      out.append(self.read_volume(idx, interrupt=interrupt))
    return out


#===============================================================================
# Lazy complex volume provider combining paired real and imaginary providers.

class PairedVolumeProvider(object):

  def __init__(self, provider_re, provider_im, eps=0.0):
    self._re = provider_re
    self._im = provider_im
    self._eps = float(eps)

  @property
  def random_access(self):
    return bool(getattr(self._re, 'random_access', False) and getattr(self._im, 'random_access', False))

  def _combine(self, vr, vi):
    vr_a = np.ascontiguousarray(vr, dtype=np.float64)
    vi_a = np.ascontiguousarray(vi, dtype=np.float64)
    if np.any(np.abs(vi_a) > self._eps):
      return vr_a + 1j * vi_a
    return vr_a

  def read_volume(self, index, interrupt=False):
    vr = self._re.read_volume(int(index), interrupt=interrupt)
    if interrupt:
      return np.zeros_like(vr, dtype=np.float64)
    vi = self._im.read_volume(int(index), interrupt=interrupt)
    if interrupt:
      return np.zeros_like(vr, dtype=np.float64)
    return self._combine(vr, vi)

  def read_volumes(self, indices, interrupt=False):
    idx_list = [int(i) for i in indices]
    if (len(idx_list) == 0):
      return []
    vrs = self._re.read_volumes(idx_list, interrupt=interrupt)
    if interrupt:
      return []
    vis = self._im.read_volumes(idx_list, interrupt=interrupt)
    if interrupt:
      return []
    return [self._combine(vr, vi) for vr, vi in zip(vrs, vis)]


#===============================================================================
# Class for orbitals or scalar fields defined on a regular 3D affine grid.
# Coordinates of voxel (i, j, k) in bohr are:
#   r(i, j, k) = origin + i * step_matrix[:, 0] + j * step_matrix[:, 1] + k * step_matrix[:, 2]

# Density types available for some loaded data (labels as shown in the GUI)
def available_densities(data):
  try:
    roots = data.roots
  except AttributeError:
    roots = [(0, 'Average')]
  has_so = bool(getattr(data, 'has_so', False))
  so_roots = getattr(data, 'so_roots', []) if has_so else []
  densities = []
  if isinstance(data, Orbitals):
    densities.append('AO')
    densities.append(u'Löwdin AO')
  sf = ' (SF)' if has_so else ''
  def _flag(name):
    try:
      return bool(getattr(data, name, False))
    except Exception:
      return False
  if _flag('nto_only'):
    densities.append('Transition' + sf)
    if _flag('tsdm'):
      densities.append('Transition ({0}alpha)'.format('SF, ' if has_so else ''))
      densities.append('Transition ({0}beta)'.format('SF, ' if has_so else ''))
  else:
    densities.append('State' + sf)
    if _flag('sdm'):
      densities.append('Spin' + sf)
    if (len(roots) > 2):
      densities.append('Difference' + sf)
      if _flag('tdm'):
        densities.append('Transition' + sf)
        if _flag('tsdm'):
          densities.append('Transition ({0}alpha)'.format('SF, ' if has_so else ''))
          densities.append('Transition ({0}beta)'.format('SF, ' if has_so else ''))
  if has_so:
    densities.append('State (SO)')
    if (len(so_roots) > 2):
      densities.append('Difference (SO)')
      if _flag('so_tdm'):
        densities.append('Transition (SO)')
  if (len(getattr(data, 'wfa_orbs', None) or []) > 0):
    densities.append('WFA')
  return densities


def list_transition_choices(data):
  """Return available transition / WFA NTO sets and root choices: ``[(set_label, [(root_key, root_label), ...]), ...]``."""
  if (not isinstance(data, Orbitals)) or (int(sum(data.N_bas)) == 0):
    return []
  if (not data.has_transition_phase()):
    return []
  if not any(c.get('bf_ids') for c in data.centers):
    return []
  out = []
  for d in available_densities(data):
    base_d, is_so = parse_density_label(d)
    if base_d.startswith('Transition'):
      roots = (data.so_roots if is_so else data.roots) or ()
      have_tdm_mat = getattr(data, 'have_so_tdm' if is_so else 'have_tdm', None)
      rootids = [r[0] for r in roots if (r[1].find(':') > 0)]
      items = []
      for i, r1 in enumerate(rootids):
        for r2 in rootids[i + 1:]:
          if (have_tdm_mat is not None) and (not have_tdm_mat[r1 - 1, r2 - 1]):
            continue
          items.append(((r1, r2), u'{0} → {1}'.format(r1, r2)))
      if items:
        out.append((d, items))
    elif (base_d == 'WFA'):
      items = [(idx, str(lbl)) for idx, lbl in enumerate(data.wfa_orbs or ()) if ('_NTO' in str(lbl))]
      if items:
        out.append(('WFA', items))
  return out


class Grid(object):

  def __init__(self, centers, ngrid, origin, step_matrix, volumes,
               volume_provider=None, title='', irrep=None, source=None,
               pbc=(False, False, False), lattice=None,
               periodic_endpoints=(False, False, False)):
    self.source = source if (source is not None) else SourceInfo()
    self.wf = None
    self.title = str(title or '')
    self.total_occup = 0.0
    self._esp_grid_cache = {}
    self._esp_sources_cache = None
    self._dipole_grid_cache = {}

    self.centers = [
      {
        'name': str(c['name']),
        'Z': int(c['Z']),
        'charge': float(c.get('charge', c['Z'])),
        'xyz': np.asarray(c['xyz'], dtype=np.float64),
      }
      for c in (centers or ())
    ]
    self.raw_ngrid = [int(n) for n in ngrid]
    self.origin = np.asarray(origin, dtype=np.float64).reshape(3).copy()
    self.step_matrix = np.asarray(step_matrix, dtype=np.float64).reshape(3, 3).copy()

    self.pbc = tuple(bool(pbc[d]) and (self.raw_ngrid[d] >= 2) for d in range(3))
    self.periodic_endpoints = tuple(bool(periodic_endpoints[d]) for d in range(3))
    self.unique_shape = tuple(
      (self.raw_ngrid[d] - 1) if (self.pbc[d] and self.periodic_endpoints[d] and (self.raw_ngrid[d] > 2))
      else self.raw_ngrid[d]
      for d in range(3)
    )
    self._wrap_axes = tuple(bool(self.pbc[d] and (not self.periodic_endpoints[d])) for d in range(3))
    self.closed_shape = tuple(
      (self.unique_shape[d] + 1) if self.pbc[d] else self.raw_ngrid[d]
      for d in range(3)
    )
    # Use closed_shape for display / VTK contouring so periodic cells span [0, 1]^d without boundary gaps
    self.ngrid = list(self.closed_shape)

    if (lattice is not None):
      self.lattice = np.asarray(lattice, dtype=np.float64).reshape(3, 3).copy()
    elif any(self.pbc):
      self.lattice = self.step_matrix * np.array([float(n) for n in self.unique_shape], dtype=np.float64)[np.newaxis, :]
    else:
      self.lattice = None

    # Canonical index bounds [0..nx-1, 0..ny-1, 0..nz-1] and 4x4 affine matrix
    self.orig = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    self.end = np.array([float(max(1, n - 1)) for n in self.ngrid], dtype=np.float64)
    self.transform = np.eye(4, dtype=np.float64)
    self.transform[0:3, 0:3] = self.step_matrix
    self.transform[0:3, 3] = self.origin

    if self.centers and (not any(self.pbc)):
      xyz = [c['xyz'] for c in self.centers]
      self.geomcenter = 0.5 * (np.amin(xyz, axis=0) + np.amax(xyz, axis=0))
    else:
      self.geomcenter = self.origin + 0.5 * np.dot(self.step_matrix, self.end)

    self._base_origin = self.origin.copy()
    self._base_centers = [
      {
        'name': c['name'],
        'Z': c['Z'],
        'charge': c['charge'],
        'xyz': c['xyz'].copy(),
      }
      for c in self.centers
    ]
    self._inv_step = (
      np.linalg.inv(self.step_matrix)
      if (abs(float(np.linalg.det(self.step_matrix))) > 1.0e-18) else None
    )
    self._cell_shift_steps = (0, 0, 0)
    self._cell_shift_frac = (0.0, 0.0, 0.0)
    self._raw_vol_cache = OrderedDict()

    self.MO = [dict(v) for v in (volumes or ())]
    self.MO_a = []
    self.MO_b = []
    self.nMO = len(self.MO)
    if (irrep is not None):
      self.irrep = [str(s) for s in irrep]
    else:
      irreps = []
      for m in self.MO:
        s = str(m.get('sym', 'z'))
        if (s not in irreps):
          irreps.append(s)
      self.irrep = irreps if irreps else ['z']

    self._volume_provider = volume_provider

  @classmethod
  def from_array(cls, centers, origin, step_matrix, data, labels=None, title='', source=None,
                 pbc=(False, False, False), lattice=None, periodic_endpoints=(False, False, False)):
    provider = ArrayVolumeProvider(data)
    vols_arr = provider._arrays
    ngrid = list(vols_arr[0].shape) if vols_arr else [0, 0, 0]
    if (labels is None):
      labels = [title or 'Volume {0}'.format(i + 1) for i in range(len(vols_arr))]
    volumes = [
      {
        'label': str(lbl), 'ene': 0.0, 'occup': 0.0, 'type': '?', 'sym': 'z',
        'complex': bool(np.iscomplexobj(arr)),
      }
      for lbl, arr in zip(labels, vols_arr)
    ]
    return cls(
      centers=centers, ngrid=ngrid, origin=origin, step_matrix=step_matrix,
      volumes=volumes, volume_provider=provider, title=title, irrep=['z'], source=source,
      pbc=pbc, lattice=lattice, periodic_endpoints=periodic_endpoints,
    )

  def has_complex_mos(self):
    return any(is_complex_orbital(m) for m in (self.MO or ()))

  @property
  def is_periodic(self):
    return any(self.pbc)

  @property
  def cell_shift(self):
    return self._cell_shift_frac

  @property
  def cell_shift_steps(self):
    return self._cell_shift_steps

  def shift_step_bounds(self):
    return tuple((-(u // 2), u // 2) if self.pbc[d] else (0, 0) for d, u in enumerate(self.unique_shape))

  def set_cell_shift(self, shift=None, steps=None):
    if (not self.is_periodic):
      self._cell_shift_steps = (0, 0, 0)
      self._cell_shift_frac = (0.0, 0.0, 0.0)
      return False
    new_steps = [0, 0, 0]
    if (steps is not None):
      for d in range(3):
        if self.pbc[d]:
          ud = int(self.unique_shape[d])
          half = ud // 2
          kd = int(steps[d])
          if (kd < -half) or (kd > half):
            kd = ((kd + half) % ud) - half
          new_steps[d] = kd
    elif (shift is not None):
      for d in range(3):
        if self.pbc[d]:
          ud = int(self.unique_shape[d])
          half = ud // 2
          sd = float(shift[d])
          if (-0.5 - 1.0e-12 <= sd <= 0.5 + 1.0e-12):
            kd = int(round(float(np.clip(sd, -0.5, 0.5)) * float(ud)))
          else:
            sw = ((sd + 0.5) % 1.0) - 0.5
            kd = int(round(sw * float(ud)))
          if (kd > half):
            kd -= ud
          elif (kd < -half):
            kd += ud
          new_steps[d] = kd
    new_steps = tuple(new_steps)
    changed = (new_steps != self._cell_shift_steps)
    self._cell_shift_steps = new_steps
    self._cell_shift_frac = tuple(
      (float(new_steps[d]) / float(self.unique_shape[d])) if self.pbc[d] else 0.0
      for d in range(3)
    )
    self.origin = (
      self._base_origin
      + new_steps[0] * self.step_matrix[:, 0]
      + new_steps[1] * self.step_matrix[:, 1]
      + new_steps[2] * self.step_matrix[:, 2]
    )
    self.transform[0:3, 3] = self.origin
    self.geomcenter = self.origin + 0.5 * np.dot(self.step_matrix, self.end)
    if (new_steps == (0, 0, 0)):
      for dst, src in zip(self.centers, self._base_centers):
        dst['xyz'] = src['xyz'].copy()
    elif self._base_centers:
      base_xyz = np.array([src['xyz'] for src in self._base_centers], dtype=np.float64)
      if (self._inv_step is not None) and (self.lattice is not None):
        u_all = np.dot(base_xyz - self.origin[np.newaxis, :], self._inv_step.T)
        for d in range(3):
          if self.pbc[d]:
            fd = u_all[:, d] / float(self.unique_shape[d])
            near_int = np.abs(fd - np.rint(fd)) < 1.0e-12
            fd = np.where(near_int, np.rint(fd), fd)
            nd = np.floor(fd)
            base_xyz -= nd[:, np.newaxis] * self.lattice[:, d][np.newaxis, :]
      for idx_c, dst in enumerate(self.centers):
        dst['xyz'] = base_xyz[idx_c].copy()
    return changed

  def _store_raw_vol_cache(self, idx, vol):
    max_bytes = 64 * (2 ** 20)
    nb = int(vol.nbytes)
    if (nb > max_bytes):
      return
    self._raw_vol_cache.pop(idx, None)
    self._raw_vol_cache[idx] = vol
    while (len(self._raw_vol_cache) > 1) and (
      (len(self._raw_vol_cache) > 8)
      or (sum(int(v.nbytes) for v in self._raw_vol_cache.values()) > max_bytes)
    ):
      self._raw_vol_cache.popitem(last=False)

  def _read_base_volume(self, n, interrupt=False):
    idx = int(n)
    if self.is_periodic and (idx in self._raw_vol_cache):
      self._raw_vol_cache.move_to_end(idx)
      return self._raw_vol_cache[idx]
    vol = self._volume_provider.read_volume(idx, interrupt=interrupt)
    if (not bool(interrupt)) and self.is_periodic and isinstance(vol, np.ndarray):
      self._store_raw_vol_cache(idx, vol)
    return vol

  def _shift_and_wrap_volume(self, vol_3d):
    if (not self.is_periodic) or (self._cell_shift_steps == (0, 0, 0)):
      return self.wrap_volume_for_display(vol_3d)
    raw_arr = np.asarray(vol_3d)
    vdtype = np.complex128 if np.iscomplexobj(raw_arr) else np.float64
    arr = np.asarray(raw_arr, dtype=vdtype)
    if (arr.ndim != 3):
      return arr
    ux, uy, uz = self.unique_shape
    vol_u = arr[:ux, :uy, :uz]
    out = np.empty(self.closed_shape, dtype=vdtype)
    sx = (int(self._cell_shift_steps[0]) % ux) if self.pbc[0] else 0
    sy = (int(self._cell_shift_steps[1]) % uy) if self.pbc[1] else 0
    sz = (int(self._cell_shift_steps[2]) % uz) if self.pbc[2] else 0

    # Cyclic shift via at most 8 contiguous block slices into a single pre-sized buffer
    xs = ((0, ux - sx, sx, ux), (ux - sx, ux, 0, sx)) if (sx != 0) else ((0, ux, 0, ux),)
    ys = ((0, uy - sy, sy, uy), (uy - sy, uy, 0, sy)) if (sy != 0) else ((0, uy, 0, uy),)
    zs = ((0, uz - sz, sz, uz), (uz - sz, uz, 0, sz)) if (sz != 0) else ((0, uz, 0, uz),)
    for dx0, dx1, rx0, rx1 in xs:
      for dy0, dy1, ry0, ry1 in ys:
        for dz0, dz1, rz0, rz1 in zs:
          out[dx0:dx1, dy0:dy1, dz0:dz1] = vol_u[rx0:rx1, ry0:ry1, rz0:rz1]
    if self.pbc[0]:
      out[ux, :uy, :uz] = out[0, :uy, :uz]
    if self.pbc[1]:
      out[:, uy, :uz] = out[:, 0, :uz]
    if self.pbc[2]:
      out[:, :, uz] = out[:, :, 0]
    return out

  def wrap_volume_for_display(self, vol_3d):
    raw_arr = np.asarray(vol_3d)
    vdtype = np.complex128 if np.iscomplexobj(raw_arr) else np.float64
    arr = np.asarray(raw_arr, dtype=vdtype)
    if (arr.ndim != 3) or (tuple(arr.shape) == self.closed_shape):
      return arr
    if ((tuple(arr.shape) == self.unique_shape) and any(self.pbc)) or (any(self._wrap_axes) and (list(arr.shape) == self.raw_ngrid)):
      ux, uy, uz = self.unique_shape
      out = np.empty(self.closed_shape, dtype=vdtype)
      out[:ux, :uy, :uz] = arr[:ux, :uy, :uz]
      if self.pbc[0]:
        out[ux, :uy, :uz] = out[0, :uy, :uz]
      if self.pbc[1]:
        out[:, uy, :uz] = out[:, 0, :uz]
      if self.pbc[2]:
        out[:, :, uz] = out[:, :, 0]
      return out
    return arr

  def unique_volume(self, vol_3d):
    raw_arr = np.asarray(vol_3d)
    vdtype = np.complex128 if np.iscomplexobj(raw_arr) else np.float64
    arr = np.asarray(raw_arr, dtype=vdtype)
    if (arr.ndim != 3):
      return arr
    ux, uy, uz = self.unique_shape
    return arr[:ux, :uy, :uz]

  def native_volume(self, vol_3d):
    raw_arr = np.asarray(vol_3d)
    vdtype = np.complex128 if np.iscomplexobj(raw_arr) else np.float64
    arr = np.asarray(raw_arr, dtype=vdtype)
    if (arr.ndim != 3):
      return arr
    rx, ry, rz = self.raw_ngrid
    return arr[:rx, :ry, :rz]

  def cell_translations(self, counts=(1, 1, 1)):
    na = max(1, int(counts[0])) if self.pbc[0] else 1
    nb = max(1, int(counts[1])) if self.pbc[1] else 1
    nc = max(1, int(counts[2])) if self.pbc[2] else 1
    L = self.lattice if (self.lattice is not None) else (
      self.step_matrix * np.array([float(n) for n in self.unique_shape], dtype=np.float64)[np.newaxis, :]
    )
    cells = [(0, 0, 0)]
    vecs = [np.zeros(3, dtype=np.float64)]
    for ia in range(na):
      for ib in range(nb):
        for ic in range(nc):
          if (ia == 0) and (ib == 0) and (ic == 0):
            continue
          cells.append((ia, ib, ic))
          vecs.append(ia * L[:, 0] + ib * L[:, 1] + ic * L[:, 2])
    return (cells, vecs)

  @property
  def file(self):
    return self.source.filepath

  @file.setter
  def file(self, value):
    self.source.filepath = value

  @property
  def type(self):
    return self.source.format_id

  @property
  def random_access(self):
    return bool(getattr(self._volume_provider, 'random_access', False))

  # Read and return a single 3D volume (wrapped to closed_shape on periodic grids)
  def mo(self, n, x=None, y=None, z=None, spin=None, cache=None, precomp=None, callback=None, interrupt=False):
    if (self._volume_provider is None):
      return np.zeros(tuple(self.ngrid), dtype=np.float64)
    vol = self._read_base_volume(int(n), interrupt=interrupt)
    if interrupt:
      return np.zeros(tuple(self.ngrid), dtype=np.float64)
    return self._shift_and_wrap_volume(vol)

  # Read and return multiple 3D volumes (wrapped to closed_shape on periodic grids)
  def mos(self, indices, interrupt=False):
    indices = [int(i) for i in indices]
    if (len(indices) == 0):
      return []
    if (self._volume_provider is None):
      return [np.zeros(tuple(self.ngrid), dtype=np.float64) for _ in indices]
    if self.is_periodic and all((i in self._raw_vol_cache) for i in indices):
      vols = []
      for i in indices:
        self._raw_vol_cache.move_to_end(i)
        vols.append(self._raw_vol_cache[i])
    else:
      vols = self._volume_provider.read_volumes(indices, interrupt=interrupt)
      if (not bool(interrupt)) and self.is_periodic:
        for i, v in zip(indices, vols):
          if isinstance(v, np.ndarray):
            self._store_raw_vol_cache(i, v)
    return [self._shift_and_wrap_volume(v) for v in vols]

  # Return (r0, step_matrix) in bohr for regular grid coordinates
  def get_grid_geometry(self):
    return (self.origin.copy(), self.step_matrix.copy())

  # Identify eligible electron / difference density grids for ESP:
  # returns [(mo_idx, label, is_diff, include_nuc), ...]
  def list_esp_density_sources(self):
    if (self._esp_sources_cache is not None):
      return list(self._esp_sources_cache)
    excl = ('spin', 'trans', 'hole', 'partic', 'attach', 'detach', 'lapl', 'elf', 'lol', 'esp', 'potential')
    partial_tags = ('partial', 'masked', 'sub', 'active', 'valence')
    items = []
    mos = getattr(self, 'MO', None) or []
    for i, m in enumerate(mos):
      if (not isinstance(m, dict)) or ('label' not in m) or is_complex_orbital(m):
        continue
      lbl_str = str(m.get('label') or '').strip()
      low = lbl_str.lower()
      if (('dens' in low) or ('rho' in low)) and (not any(bad in low for bad in excl)):
        is_diff = ('diff' in low) or ('ndo' in low)
        inc_nuc = (not is_diff) and (not any(pt in low for pt in partial_tags))
        items.append((i, lbl_str or 'Density', is_diff, inc_nuc))
    if (not items) and (len(mos) == 1) and (not is_complex_orbital(mos[0])):
      lbl_str = str(mos[0].get('label') or '').strip() if isinstance(mos[0], dict) else ''
      low = lbl_str.lower()
      looks_like_orb = ('orbital' in low) or bool(re.match(r'^\d+(\s*\[.*\])?:', lbl_str))
      if (not looks_like_orb) and (not any(bad in low for bad in excl)):
        try:
          vals = self.mo(0, 0, 0, 0)
          if (not np.iscomplexobj(vals)) and (float(np.nanmin(vals)) >= -1e-4) and (float(np.nanmax(vals)) > 1e-4):
            inc_nuc = not any(pt in low for pt in partial_tags)
            items.append((0, lbl_str if lbl_str else 'Grid density', False, inc_nuc))
        except Exception:
          pass
    self._esp_sources_cache = items
    return list(items)

  # Identify eligible density volumes for grid dipole evaluation: [(mo_idx, label, kind), ...]
  def list_dipole_sources(self):
    if self.is_periodic:
      return []
    out = []
    seen = set()
    for src_idx, lbl, is_diff, inc_nuc in self.list_esp_density_sources():
      if is_diff or inc_nuc:
        out.append((int(src_idx), lbl, 'difference' if is_diff else 'permanent'))
        seen.add(int(src_idx))
    mos = getattr(self, 'MO', None) or []
    for i, m in enumerate(mos):
      if (i in seen) or (not isinstance(m, dict)) or ('label' not in m):
        continue
      lbl_str = str(m.get('label') or '').strip()
      low = lbl_str.lower()
      if ('trans' in low) and (('dens' in low) or ('rho' in low)):
        out.append((i, lbl_str or 'Transition density', 'transition'))
        seen.add(i)
    return out

  def has_file_dipole_available(self):
    return False

  def has_computed_dipole_available(self):
    return bool((not self.is_periodic) and self.list_dipole_sources())

  def available_dipole_modes(self):
    return ('computed',) if self.has_computed_dipole_available() else ()

  def has_dipole_available(self, mode='auto'):
    m = normalize_dipole_mode(mode)
    if (m in ('none', 'file')):
      return False
    return self.has_computed_dipole_available()

  # Compute dipole moment numerically from a non-periodic density volume
  def compute_dipole(self, source=None, mode='auto'):
    m = normalize_dipole_mode(mode)
    if (m in ('none', 'file')):
      return None
    if self.is_periodic:
      return None
    srcs = self.list_dipole_sources()
    if (not srcs):
      return None
    if (source is None):
      src_idx, _, kind = srcs[0]
    else:
      match = [s for s in srcs if (s[0] == int(source))]
      if (not match):
        return None
      src_idx, _, kind = match[0]
    if (src_idx in self._dipole_grid_cache):
      return self._dipole_grid_cache[src_idx]
    rho_3d = np.asarray(self.mo(src_idx))
    if (rho_3d.size == 0):
      return None
    orig, step_mat = self.get_grid_geometry()
    dv = abs(float(np.linalg.det(step_mat)))
    nx, ny, nz = rho_3d.shape
    tot_vol = np.sum(rho_3d) * dv
    s_i = np.dot(np.arange(nx, dtype=np.float64), np.sum(rho_3d, axis=(1, 2))) * dv
    s_j = np.dot(np.arange(ny, dtype=np.float64), np.sum(rho_3d, axis=(0, 2))) * dv
    s_k = np.dot(np.arange(nz, dtype=np.float64), np.sum(rho_3d, axis=(0, 1))) * dv
    r_exp = tot_vol * orig + np.dot(step_mat, np.array([s_i, s_j, s_k]))
    r0, nuc_dip, _ = nuclear_charge_center(self.centers, self.geomcenter)
    el_dip = -(r_exp - tot_vol * r0)
    if (kind == 'permanent'):
      el_r = np.asarray(np.real(el_dip), dtype=np.float64)
      dip = _build_dipole_dict('permanent', r0, nuc_dip + el_r, nuc_au=nuc_dip, el_au=el_r, method='computed')
    else:
      dip = _build_dipole_dict(kind, r0, el_dip, nuc_au=None, el_au=el_dip, method='computed')
    self._dipole_grid_cache[src_idx] = dip
    return dip

  # Compute 3D ESP grid via periodic Ewald+FFT or isolated-boundary FFT Poisson solver
  def esp(self, src_idx, include_nuc=True, interrupt=False):
    key = (int(src_idx), bool(include_nuc))
    cached = self._esp_grid_cache.get(key)
    if (cached is not None):
      vol_cached, nelec = cached
      self.total_occup = nelec
      if self.is_periodic:
        return self._shift_and_wrap_volume(vol_cached)
      return vol_cached
    if self.is_periodic:
      if (self._volume_provider is None):
        return np.zeros(tuple(self.ngrid), dtype=np.float64)
      raw_rho = np.asarray(self._read_base_volume(int(src_idx), interrupt=interrupt), dtype=np.float64)
      if bool(interrupt):
        return np.zeros(tuple(self.ngrid), dtype=np.float64)
      dv = abs(float(np.linalg.det(self.step_matrix)))
      rho_u = self.unique_volume(raw_rho)
      nelec = float(np.sum(rho_u)) * dv
      self.total_occup = nelec
      vol_u = eval_grid_esp_periodic(
        rho_u, self._base_origin, self.step_matrix, pbc=self.pbc,
        centers=self._base_centers, include_nuc=bool(include_nuc),
      )
      self._esp_grid_cache[key] = (vol_u, nelec)
      return self._shift_and_wrap_volume(vol_u)
    rho_3d = np.asarray(self.mo(int(src_idx), None, None, None, interrupt=interrupt), dtype=np.float64)
    if bool(interrupt):
      return np.zeros_like(rho_3d)
    r0, step_matrix = self.get_grid_geometry()
    dv = abs(float(np.linalg.det(step_matrix)))
    nelec = float(np.sum(rho_3d)) * dv
    self.total_occup = nelec
    vol = eval_grid_esp_fft(rho_3d, r0, step_matrix, centers=self.centers, include_nuc=bool(include_nuc))
    self._esp_grid_cache[key] = (vol, nelec)
    return vol

  def is_transition_nto_mode(self):
    return False

  def has_transition_phase(self):
    return False

  def has_charge_transfer_matrix(self, mask=None):
    return False


#===============================================================================

_SYMBOL_TO_Z = {
  sym: idx for idx, sym in enumerate([
    'X',
    'H',  'HE', 'LI', 'BE', 'B',  'C',  'N',  'O',  'F',  'NE',
    'NA', 'MG', 'AL', 'SI', 'P',  'S',  'CL', 'AR', 'K',  'CA',
    'SC', 'TI', 'V',  'CR', 'MN', 'FE', 'CO', 'NI', 'CU', 'ZN',
    'GA', 'GE', 'AS', 'SE', 'BR', 'KR', 'RB', 'SR', 'Y',  'ZR',
    'NB', 'MO', 'TC', 'RU', 'RH', 'PD', 'AG', 'CD', 'IN', 'SN',
    'SB', 'TE', 'I',  'XE', 'CS', 'BA', 'LA', 'CE', 'PR', 'ND',
    'PM', 'SM', 'EU', 'GD', 'TB', 'DY', 'HO', 'ER', 'TM', 'YB',
    'LU', 'HF', 'TA', 'W',  'RE', 'OS', 'IR', 'PT', 'AU', 'HG',
    'TL', 'PB', 'BI', 'PO', 'AT', 'RN', 'FR', 'RA', 'AC', 'TH',
    'PA', 'U',  'NP', 'PU', 'AM', 'CM', 'BK', 'CF', 'ES', 'FM',
    'MD', 'NO', 'LR', 'RF', 'DB', 'SG', 'BH', 'HS', 'MT', 'DS',
    'RG', 'CN', 'NH', 'FL', 'MC', 'LV', 'TS', 'OG'
  ])
}


# Return atomic number from atomic name
def name_to_Z(name):
  s = '{0:2.2}'.format(name.upper())
  if not ('A' <= s[1] <= 'Z'):
    s = s[0]
  return _SYMBOL_TO_Z.get(s, 0)


_Z_TO_SYMBOL = {z: sym for sym, z in _SYMBOL_TO_Z.items() if (z > 0)}
_PREFIX_NUM_RE = re.compile(r'^([A-Za-z]+)(\d+)$')


# Format a collection of 0-based atom indices into compact 1-based ranges (e.g. '1-4, 7')
def format_atom_selection(indices_0based):
  if (indices_0based is None):
    return ''
  idxs = sorted(set(int(i) for i in indices_0based if (int(i) >= 0)))
  if (not idxs):
    return ''
  parts = []
  start = idxs[0]
  prev = idxs[0]
  for cur in idxs[1:]:
    if (cur == prev + 1):
      prev = cur
    else:
      parts.append(str(start + 1) if (start == prev) else '{0}-{1}'.format(start + 1, prev + 1))
      start = cur
      prev = cur
  parts.append(str(start + 1) if (start == prev) else '{0}-{1}'.format(start + 1, prev + 1))
  return ', '.join(parts)


# Parse a 1-based atom selection string or iterable into a sorted tuple of 0-based atom indices.
# Supports 1-based integers ('1', '4'), ranges ('1-4'), center labels ('C1', 'C1:E', 'C(1)'),
# label ranges ('C1-C6', 'C(1)-C(4)'), and element symbols ('C', 'Fe', 'Bi').
def parse_atom_selection(centers, spec):
  n_atoms = len(centers)
  if (spec is None):
    return ()
  if (n_atoms == 0):
    if isinstance(spec, (str, bytes)):
      txt_chk = (spec.decode('utf-8', errors='replace') if isinstance(spec, bytes) else spec).strip()
      if (not txt_chk):
        return ()
    elif hasattr(spec, '__iter__') and (not list(spec)):
      return ()
    raise ValueError('No atoms are present in the loaded structure')

  cleaned = [clean_center_label(c.get('name', '')) for c in centers]
  counts = {}
  for nm in cleaned:
    counts[nm] = counts.get(nm, 0) + 1
  disambig = [
    ('{0}({1})'.format(nm, i + 1) if (counts[nm] > 1) else nm)
    for i, nm in enumerate(cleaned)
  ]
  base_sym = [nm.split(':', 1)[0].strip() for nm in cleaned]
  z_list = [int(c.get('Z', 0)) for c in centers]
  elem_idx = [
    '{0}{1}'.format(_Z_TO_SYMBOL.get(z_list[i], ''), i + 1) if (z_list[i] in _Z_TO_SYMBOL) else ''
    for i in range(n_atoms)
  ]

  cleaned_up = [s.upper() for s in cleaned]
  disambig_up = [s.upper() for s in disambig]
  base_sym_up = [s.upper() for s in base_sym]
  elem_idx_up = [s.upper() for s in elem_idx]

  def _resolve_single(tok, allow_missing=False):
    t = tok.strip()
    if (not t):
      return []
    if re.match(r'^[+-]?\d+$', t):
      idx1 = int(t)
      if (1 <= idx1 <= n_atoms):
        return [idx1 - 1]
      raise ValueError('Atom index {0} is out of range (1..{1})'.format(idx1, n_atoms))

    tu = t.upper()
    is_elem_sym = (tu in _SYMBOL_TO_Z) and (_SYMBOL_TO_Z[tu] > 0)

    # Exact disambiguated or full center name (unless token is purely an element symbol shared across atoms)
    exact_dis = [i for i, s in enumerate(disambig_up) if (s == tu)]
    if exact_dis and (not is_elem_sym):
      return exact_dis
    exact_cln = [i for i, s in enumerate(cleaned_up) if (s == tu)]
    if exact_cln and (not is_elem_sym):
      return exact_cln
    exact_base = [i for i, s in enumerate(base_sym_up) if (s == tu)]
    if exact_base and (not is_elem_sym):
      return exact_base
    exact_eidx = [i for i, s in enumerate(elem_idx_up) if (s and (s == tu))]
    if exact_eidx and (not is_elem_sym):
      return exact_eidx

    if is_elem_sym:
      z_target = _SYMBOL_TO_Z[tu]
      by_z = [i for i, zv in enumerate(z_list) if (zv == z_target)]
      if by_z:
        return by_z
      if exact_cln:
        return exact_cln
      if exact_base:
        return exact_base
      if allow_missing:
        return []
      raise ValueError("No '{0}' atoms found in molecule".format(t))

    if allow_missing:
      return []
    raise ValueError("Unrecognized atom specification: '{0}'".format(t))

  def _parse_text_piece(piece):
    norm = re.sub(r'\s*:\s*', ':', str(piece).strip())
    norm = re.sub(r'(?<=\S)\s*-\s*(?=\S)', '-', norm)
    tokens = [tk for tk in re.split(r'[\s,;]+', norm) if tk]
    out = []
    for tk in tokens:
      if ('-' in tk) and (not tk.startswith('-')):
        lhs, rhs = tk.split('-', 1)
        if re.match(r'^\d+$', lhs) and re.match(r'^\d+$', rhs):
          a = int(lhs)
          b = int(rhs)
          if (a < 1) or (b < 1) or (a > n_atoms) or (b > n_atoms) or (a > b):
            raise ValueError("Invalid atom range '{0}' (valid indices: 1..{1})".format(tk, n_atoms))
          out.extend(range(a - 1, b))
          continue
        m1 = _PREFIX_NUM_RE.match(lhs)
        m2 = _PREFIX_NUM_RE.match(rhs)
        if (m1 is not None) and (m2 is not None) and (m1.group(1).upper() == m2.group(1).upper()):
          n1 = int(m1.group(2))
          n2 = int(m2.group(2))
          if (n1 <= n2):
            r1 = _resolve_single(lhs, allow_missing=True)
            r2 = _resolve_single(rhs, allow_missing=True)
            if r1 and r2:
              pref = m1.group(1)
              for k in range(n1, n2 + 1):
                out.extend(_resolve_single('{0}{1}'.format(pref, k), allow_missing=True))
              continue
        r_lhs = _resolve_single(lhs)
        r_rhs = _resolve_single(rhs)
        i0 = min(r_lhs)
        i1 = max(r_rhs)
        if (i0 > i1):
          raise ValueError("Invalid atom range '{0}'".format(tk))
        out.extend(range(i0, i1 + 1))
      else:
        out.extend(_resolve_single(tk))
    return out

  selected = set()
  if isinstance(spec, (bytes, bytearray)):
    spec = spec.decode('utf-8', errors='replace')
  if isinstance(spec, str):
    selected.update(_parse_text_piece(spec))
  elif isinstance(spec, (int, np.integer)) and (not isinstance(spec, bool)):
    idx1 = int(spec)
    if (1 <= idx1 <= n_atoms):
      selected.add(idx1 - 1)
    else:
      raise ValueError('Atom index {0} is out of range (1..{1})'.format(idx1, n_atoms))
  else:
    try:
      items = list(spec)
    except TypeError:
      raise ValueError('Invalid atom specification: {0!r}'.format(spec))
    for item in items:
      if isinstance(item, (int, np.integer)) and (not isinstance(item, bool)):
        idx1 = int(item)
        if (1 <= idx1 <= n_atoms):
          selected.add(idx1 - 1)
        else:
          raise ValueError('Atom index {0} is out of range (1..{1})'.format(idx1, n_atoms))
      elif isinstance(item, (str, bytes, bytearray)):
        s_item = item.decode('utf-8', errors='replace') if isinstance(item, (bytes, bytearray)) else item
        selected.update(_parse_text_piece(s_item))
      else:
        raise ValueError('Invalid atom specification item: {0!r}'.format(item))

  return tuple(sorted(selected))


_SHELL_LETTER_TO_L = {ch: idx for idx, ch in enumerate(_ANG_LETTERS[:12])}
_CONCAT_SHELL_CHARS = frozenset('spdfghik')
_CMP_TAIL_RE = re.compile(r'^(.*?)\s*(>=|<=|>|<|=)\s*([0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*(%?)\s*$')
_PAREN_SHELL_RE = re.compile(r'^(.*?)\(\s*([^()]+?)\s*\)\s*$')


def _try_parse_shell_list(txt):
  s = str(txt or '').strip()
  if (not s):
    return None
  explicit_l = s.lower().startswith('l=')
  if explicit_l:
    s = s[2:].strip()
  parts = [p for p in re.split(r'[,/\s]+', s) if p]
  if (not parts):
    return None
  l_set = set()
  for p in parts:
    pl = p.lower()
    if explicit_l and pl.isdigit():
      l_set.add(int(pl))
    elif re.match(r'^\d+[a-z]$', pl) and (pl[-1] in _SHELL_LETTER_TO_L):
      l_set.add(_SHELL_LETTER_TO_L[pl[-1]])
    elif (len(pl) == 1) and (pl in _SHELL_LETTER_TO_L):
      l_set.add(_SHELL_LETTER_TO_L[pl])
    elif (2 <= len(pl) <= 4) and (len(set(pl)) == len(pl)) and all((ch in _CONCAT_SHELL_CHARS) for ch in pl):
      for ch in pl:
        l_set.add(_SHELL_LETTER_TO_L[ch])
    elif re.match(r'^[a-z]-[a-z]$', pl) and (pl[0] in _SHELL_LETTER_TO_L) and (pl[2] in _SHELL_LETTER_TO_L):
      l0 = _SHELL_LETTER_TO_L[pl[0]]
      l1 = _SHELL_LETTER_TO_L[pl[2]]
      if (l0 > l1):
        return None
      l_set.update(range(l0, l1 + 1))
    else:
      return None
  return tuple(sorted(l_set)) if l_set else None


# Parse a Löwdin orbital composition filter specification into a list of
# (mask_2d, op_str, threshold_fraction) clauses combined with logical AND.
# Inline thresholds are percentages (e.g. '>= 30%' or '>= 30' -> 0.30);
# default_min is a fraction in [0, 1] (values > 1 are treated as percentages).
def parse_composition_filter(centers, n_l, spec, default_min=0.20):
  n_atoms = len(centers)
  n_l = max(0, int(n_l))
  d_min = float(default_min)
  if (d_min > 1.0):
    d_min /= 100.0
  if not (0.0 <= d_min <= 1.0):
    raise ValueError('Minimum composition weight must be between 0 and 100% (got {0})'.format(default_min))

  txt = str(spec or '').strip()
  if (not txt):
    return []

  # Split top-level AND clauses on ';', '&', or ',' when followed by another comparison clause
  semi_parts = [p.strip() for p in re.split(r'[;&]+', txt) if p.strip()]
  raw_clauses = []
  for sp in semi_parts:
    if (',' in sp) and (_CMP_TAIL_RE.match(sp) is not None):
      # Split on commas that separate complete comparison clauses (e.g. "Ni d >= 20%, C p >= 10%")
      sub_chunks = sp.split(',')
      acc = sub_chunks[0]
      for nxt in sub_chunks[1:]:
        if (_CMP_TAIL_RE.match(acc) is not None):
          raw_clauses.append(acc.strip())
          acc = nxt
        else:
          acc = acc + ',' + nxt
      if acc.strip():
        raw_clauses.append(acc.strip())
    else:
      raw_clauses.append(sp)

  if (not raw_clauses):
    raise ValueError('Empty orbital composition filter')

  clauses = []
  for cl in raw_clauses:
    m_cmp = _CMP_TAIL_RE.match(cl)
    if (m_cmp is not None):
      expr = m_cmp.group(1).strip()
      op_str = m_cmp.group(2)
      val_num = float(m_cmp.group(3))
      thr = val_num / 100.0
      if not (0.0 <= thr <= 1.0):
        raise ValueError('Composition threshold must be between 0% and 100% (got {0}%)'.format(val_num))
    else:
      expr = cl
      op_str = '>='
      thr = d_min

    if (not expr):
      raise ValueError("Missing atom/shell target in filter clause '{0}'".format(cl))

    mask_2d = np.zeros((n_atoms, max(1, n_l)), dtype=bool)
    terms = [t.strip() for t in expr.split('+')]
    if any((not t) for t in terms):
      raise ValueError("Empty additive term in filter '{0}'".format(cl))

    for term in terms:
      atom_indices = None
      l_indices = None

      # 1) Parenthesized shell syntax: "Ni1(d)", "O(s,p)", "C1-C4(p)", "*(d,f)"
      m_par = _PAREN_SHELL_RE.match(term)
      if (m_par is not None):
        sh_cand = _try_parse_shell_list(m_par.group(2))
        if (sh_cand is not None):
          lhs_at = m_par.group(1).strip()
          l_indices = sh_cand
          if lhs_at and (lhs_at != '*'):
            atom_indices = parse_atom_selection(centers, lhs_at)
          else:
            atom_indices = tuple(range(n_atoms))

      # 2) Explicit "l=..." or "* d" wildcard atom syntax
      if (atom_indices is None) and (l_indices is None):
        if term.lower().startswith('l='):
          sh_cand = _try_parse_shell_list(term)
          if (sh_cand is None):
            raise ValueError("Invalid l-shell specification '{0}'".format(term))
          atom_indices = tuple(range(n_atoms))
          l_indices = sh_cand
        elif term.startswith('*'):
          rest = term[1:].strip()
          if (not rest):
            atom_indices = tuple(range(n_atoms))
            l_indices = tuple(range(max(1, n_l)))
          else:
            sh_cand = _try_parse_shell_list(rest)
            if (sh_cand is None):
              raise ValueError("Invalid l-shell specification '{0}'".format(rest))
            atom_indices = tuple(range(n_atoms))
            l_indices = sh_cand

      # 3) Multi-token "<atoms> <shells>" (e.g. "Ni d", "F p", "C1-C4 p,d", "1, 2 s")
      if (atom_indices is None) and (l_indices is None):
        m_ws = re.match(r'^(.*\S)\s+(\S+)$', term)
        if (m_ws is not None):
          lhs_part, rhs_part = m_ws.group(1).strip(), m_ws.group(2).strip()
          sh_cand = _try_parse_shell_list(rhs_part)
          if (sh_cand is not None):
            # Ensure lhs_part is a valid atom selection (if rhs_part was actually an atom like "C1, F", fall through)
            is_upper_elem_after_comma = lhs_part.endswith(',') and rhs_part[0].isupper()
            if (not is_upper_elem_after_comma):
              try:
                atom_indices = parse_atom_selection(centers, lhs_part.rstrip(',').strip())
                l_indices = sh_cand
              except ValueError:
                atom_indices = None
                l_indices = None

      # 4) Single-target token: distinguish lowercase shell letters ('s', 'p', 'd', 'f', 'd,f')
      #    from uppercase element symbols ('S', 'P', 'F', 'H', 'I', 'K', 'Ni', 'C1-C4', '1-4')
      if (atom_indices is None) and (l_indices is None):
        has_upper = any(ch.isupper() for ch in term)
        sh_cand = _try_parse_shell_list(term)
        if (sh_cand is not None) and (not has_upper):
          atom_indices = tuple(range(n_atoms))
          l_indices = sh_cand
        else:
          try:
            atom_indices = parse_atom_selection(centers, term)
            l_indices = tuple(range(max(1, n_l)))
          except ValueError as err_at:
            if (sh_cand is not None):
              atom_indices = tuple(range(n_atoms))
              l_indices = sh_cand
            else:
              raise err_at

      if (not atom_indices):
        raise ValueError("No atoms matched '{0}'".format(term))
      valid_ls = [l_i for l_i in l_indices if (0 <= l_i < max(1, n_l))]
      if valid_ls and (n_l > 0):
        mask_2d[np.ix_(atom_indices, valid_ls)] = True

    clauses.append((mask_2d[:, :n_l] if (n_l > 0) else np.zeros((n_atoms, 0), dtype=bool), op_str, thr))

  return clauses


# Pyykko & Atsumi single-bond covalent radii in Angstrom (Chem. Eur. J. 2009, 15, 186), Z = 1..118
_COVALENT_RADII_ANG = (
  0.00,
  0.32, 0.46, 1.33, 1.02, 0.85, 0.75, 0.71, 0.63, 0.64, 0.67,
  1.55, 1.39, 1.26, 1.16, 1.11, 1.03, 0.99, 0.96, 1.96, 1.71,
  1.48, 1.36, 1.34, 1.22, 1.19, 1.16, 1.11, 1.10, 1.12, 1.18,
  1.24, 1.21, 1.21, 1.16, 1.14, 1.17, 2.10, 1.85, 1.63, 1.54,
  1.47, 1.38, 1.28, 1.25, 1.25, 1.20, 1.28, 1.36, 1.42, 1.40,
  1.40, 1.36, 1.33, 1.31, 2.32, 1.96, 1.80, 1.63, 1.76, 1.74,
  1.73, 1.72, 1.68, 1.69, 1.68, 1.67, 1.66, 1.65, 1.64, 1.70,
  1.62, 1.52, 1.46, 1.37, 1.31, 1.29, 1.22, 1.23, 1.24, 1.33,
  1.44, 1.44, 1.51, 1.45, 1.47, 1.42, 2.23, 2.01, 1.86, 1.75,
  1.69, 1.70, 1.71, 1.72, 1.66, 1.66, 1.68, 1.68, 1.65, 1.67,
  1.73, 1.76, 1.61, 1.57, 1.49, 1.43, 1.41, 1.34, 1.29, 1.28,
  1.21, 1.22, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57,
)


def _covalent_radius_ang(z):
  zi = int(z)
  if (1 <= zi < len(_COVALENT_RADII_ANG)):
    return _COVALENT_RADII_ANG[zi]
  return 1.60


def _unique_frag_label(base_lbl, used_set):
  lbl = str(base_lbl or 'Frag').strip() or 'Frag'
  if (lbl not in used_set):
    used_set.add(lbl)
    return lbl
  k = 2
  while True:
    cand = '{0} ({1})'.format(lbl, k)
    if (cand not in used_set):
      used_set.add(cand)
      return cand
    k += 1


def _default_custom_frag_label(atoms_tuple, frag_num, qm_atoms, atom_labels, elem_labels):
  if (len(atoms_tuple) == 1):
    return atom_labels[atoms_tuple[0]]
  elems = {elem_labels[a] for a in atoms_tuple}
  if (len(elems) == 1):
    esym = elem_labels[atoms_tuple[0]]
    all_of_elem = tuple(a for a in qm_atoms if (elem_labels[a] == esym))
    if (atoms_tuple == all_of_elem):
      return esym
  if (len(atoms_tuple) <= 3):
    return '+'.join(atom_labels[a] for a in atoms_tuple)
  return 'F{0} ({1})'.format(frag_num, format_atom_selection(atoms_tuple))


# Resolve a fragment grouping specification for Omega_{AB} charge-transfer analysis.
# Returns (grouping_name, list_of_fragment_dicts), where each dict has keys
# {'label': str, 'atoms': tuple_of_0based_qm_indices, 'spec': str_1based}.
def resolve_ct_fragments(centers, qm_atoms, atom_labels, elem_labels, fragments=None):
  qm_atoms = [int(a) for a in qm_atoms]
  qm_set = frozenset(qm_atoms)
  if (not qm_atoms):
    raise ValueError('No basis-bearing atoms are present in the structure')

  mode = None
  if (fragments is None):
    mode = 'atoms'
  elif isinstance(fragments, str):
    s_low = fragments.strip().lower().replace('-', '_')
    if (s_low in ('', 'atoms', 'atom')):
      mode = 'atoms'
    elif (s_low in ('heavy', 'heavy_atoms', 'groups', 'auto_heavy')):
      mode = 'heavy'
    elif (s_low in ('elements', 'element')):
      mode = 'elements'

  used_labels = set()
  if (mode == 'atoms'):
    out = []
    for a_idx in qm_atoms:
      lbl = _unique_frag_label(atom_labels[a_idx], used_labels)
      out.append({'label': lbl, 'atoms': (a_idx,), 'spec': format_atom_selection((a_idx,))})
    return ('atoms', out)

  if (mode == 'elements'):
    elem_order = []
    elem_map = {}
    for a_idx in qm_atoms:
      esym = elem_labels[a_idx]
      if (esym not in elem_map):
        elem_order.append(esym)
        elem_map[esym] = []
      elem_map[esym].append(a_idx)
    out = []
    for esym in elem_order:
      at_tup = tuple(elem_map[esym])
      lbl = _unique_frag_label(esym, used_labels)
      out.append({'label': lbl, 'atoms': at_tup, 'spec': format_atom_selection(at_tup)})
    return ('elements', out)

  if (mode == 'heavy'):
    heavy_qm = [a for a in qm_atoms if (int(centers[a].get('Z', 0)) != 1)]
    if (not heavy_qm):
      return resolve_ct_fragments(centers, qm_atoms, atom_labels, elem_labels, fragments='atoms')
    attached = {x_idx: [] for x_idx in heavy_qm}
    unattached_h = set()
    inv_ang = 1.0 / angstrom
    r_h = _covalent_radius_ang(1)
    heavy_xyz = [(x_idx, np.asarray(centers[x_idx]['xyz'], dtype=np.float64), _covalent_radius_ang(centers[x_idx].get('Z', 0))) for x_idx in heavy_qm]
    for a_idx in qm_atoms:
      if (int(centers[a_idx].get('Z', 0)) != 1):
        continue
      xyz_h = np.asarray(centers[a_idx]['xyz'], dtype=np.float64)
      best_x = None
      best_d = np.inf
      for x_idx, xyz_x, r_x in heavy_xyz:
        d_ang = float(np.linalg.norm(xyz_h - xyz_x)) * inv_ang
        if (d_ang <= r_h + r_x + 0.45) and (d_ang < best_d):
          best_d = d_ang
          best_x = x_idx
      if (best_x is not None):
        attached[best_x].append(a_idx)
      else:
        unattached_h.add(a_idx)

    out = []
    for a_idx in qm_atoms:
      if (a_idx in attached):
        h_list = attached[a_idx]
        at_tup = tuple(sorted([a_idx] + h_list))
        nh = len(h_list)
        a_lbl = atom_labels[a_idx]
        if (nh == 0):
          base_lbl = a_lbl
        else:
          h_sfx = 'H' if (nh == 1) else 'H{0}'.format(nh)
          if (':' in a_lbl):
            head_s, sym_s = a_lbl.split(':', 1)
            base_lbl = '{0}{1}:{2}'.format(head_s, h_sfx, sym_s)
          else:
            base_lbl = '{0}{1}'.format(a_lbl, h_sfx)
        lbl = _unique_frag_label(base_lbl, used_labels)
        out.append({'label': lbl, 'atoms': at_tup, 'spec': format_atom_selection(at_tup)})
      elif (a_idx in unattached_h):
        lbl = _unique_frag_label(atom_labels[a_idx], used_labels)
        out.append({'label': lbl, 'atoms': (a_idx,), 'spec': format_atom_selection((a_idx,))})
    return ('heavy', out)

  # Custom fragment definitions (string, dict, or sequence)
  raw_entries = []
  if isinstance(fragments, str):
    pieces = [p.strip() for p in fragments.split(';') if p.strip()]
    if (not pieces):
      raise ValueError('Empty fragment specification')
    for piece in pieces:
      if ('=' in piece):
        lhs, rhs = piece.split('=', 1)
        lbl_cand = lhs.strip()
        spec_cand = rhs.strip()
        if (not lbl_cand) or (not spec_cand):
          raise ValueError("Invalid named fragment '{0}' (expected 'Name = atoms')".format(piece))
        raw_entries.append((lbl_cand, spec_cand))
      elif (':' in piece):
        # Distinguish OpenMolcas center names like 'C1:E' from 'Name: atoms'
        parsed_whole = None
        try:
          parsed_whole = parse_atom_selection(centers, piece)
        except ValueError:
          parsed_whole = None
        if parsed_whole:
          raw_entries.append((None, parsed_whole))
        else:
          lhs, rhs = piece.split(':', 1)
          lbl_cand = lhs.strip()
          spec_cand = rhs.strip()
          if (not lbl_cand) or (not spec_cand):
            raise ValueError("Invalid named fragment '{0}' (expected 'Name: atoms')".format(piece))
          raw_entries.append((lbl_cand, spec_cand))
      else:
        raw_entries.append((None, piece))
  elif isinstance(fragments, dict):
    if (not fragments):
      raise ValueError('Empty fragment dictionary')
    for k, v in fragments.items():
      raw_entries.append((str(k).strip() or None, v))
  elif hasattr(fragments, '__iter__'):
    seq = list(fragments)
    if (not seq):
      raise ValueError('Empty fragment list')
    for item in seq:
      if isinstance(item, dict):
        raw_entries.append((str(item.get('label', '') or '').strip() or None, item.get('atoms', item.get('spec'))))
      elif isinstance(item, tuple) and (len(item) == 2) and isinstance(item[0], str):
        lhs_s, rhs_v = item[0].strip(), item[1]
        is_named_pair = False
        if isinstance(rhs_v, (list, tuple, set, np.ndarray)):
          is_named_pair = True
        else:
          lhs_at = None
          try:
            lhs_at = parse_atom_selection(centers, lhs_s)
          except ValueError:
            is_named_pair = True
          if (not is_named_pair) and isinstance(rhs_v, str):
            rhs_s = rhs_v.strip()
            if any(ch in rhs_s for ch in ',;- '):
              is_named_pair = True
            else:
              try:
                rhs_at = parse_atom_selection(centers, rhs_s)
                if bool(set(lhs_at) & set(rhs_at)):
                  is_named_pair = True
              except ValueError:
                is_named_pair = True
        if is_named_pair:
          raw_entries.append((lhs_s or None, rhs_v))
        else:
          raw_entries.append((None, item))
      else:
        raw_entries.append((None, item))
  else:
    raise ValueError('Invalid fragment specification: {0!r}'.format(fragments))

  assigned_owner = {}
  out = []
  for f_idx, (lbl_opt, spec_val) in enumerate(raw_entries, start=1):
    parsed = parse_atom_selection(centers, spec_val)
    qm_sel = tuple(sorted(a for a in parsed if (a in qm_set)))
    if (not qm_sel):
      tag = lbl_opt if lbl_opt else str(spec_val)
      raise ValueError("Fragment '{0}' contains no atoms with basis functions".format(tag))
    base_lbl = lbl_opt if lbl_opt else _default_custom_frag_label(qm_sel, f_idx, qm_atoms, atom_labels, elem_labels)
    lbl = _unique_frag_label(base_lbl, used_labels)
    for a_idx in qm_sel:
      if (a_idx in assigned_owner):
        raise ValueError(
          "Atom {0} appears in multiple fragments ('{1}' and '{2}')".format(
            atom_labels[a_idx], assigned_owner[a_idx], lbl,
          )
        )
      assigned_owner[a_idx] = lbl
    out.append({'label': lbl, 'atoms': qm_sel, 'spec': format_atom_selection(qm_sel)})

  rem_qm = tuple(a for a in qm_atoms if (a not in assigned_owner))
  if rem_qm:
    lbl_rest = _unique_frag_label('Rest', used_labels)
    out.append({'label': lbl_rest, 'atoms': rem_qm, 'spec': format_atom_selection(rem_qm)})

  return ('custom', out)


def write_omega_csv(filename, ct_data, normalized=False):
  """Write an Omega_{AB} electron-hole correlation matrix (with marginal totals) to CSV."""
  labels = list(ct_data['labels'])
  frags = list(ct_data['fragments'])
  mat = np.asarray(ct_data['normalized'] if normalized else ct_data['matrix'], dtype=np.float64)
  row_tot = np.asarray(ct_data['hole_fractions'] if normalized else ct_data['hole_populations'], dtype=np.float64)
  col_tot = np.asarray(ct_data['particle_fractions'] if normalized else ct_data['particle_populations'], dtype=np.float64)
  grand_tot = (1.0 if (float(ct_data['omega']) > 0.0) else 0.0) if normalized else float(ct_data['omega'])

  with open(str(filename), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Hole \\ Particle', 'Atoms'] + labels + ['Hole_total'])
    for i, fd in enumerate(frags):
      row_vals = ['{0:.8f}'.format(float(mat[i, j])) for j in range(len(labels))]
      writer.writerow([labels[i], fd.get('spec', '')] + row_vals + ['{0:.8f}'.format(float(row_tot[i]))])
    col_vals = ['{0:.8f}'.format(float(col_tot[j])) for j in range(len(labels))]
    writer.writerow(['Particle_total', ''] + col_vals + ['{0:.8f}'.format(grand_tot)])
  return filename


OMEGA_PALETTES = OrderedDict([
  ('Blue', (
    (0.00, (1.000, 1.000, 1.000)),
    (0.20, (0.871, 0.922, 0.969)),
    (0.45, (0.557, 0.753, 0.898)),
    (0.72, (0.192, 0.510, 0.741)),
    (1.00, (0.031, 0.188, 0.420)),
  )),
  ('Viridis', (
    (0.00, (0.267, 0.005, 0.329)),
    (0.25, (0.231, 0.322, 0.545)),
    (0.50, (0.129, 0.569, 0.549)),
    (0.75, (0.369, 0.788, 0.384)),
    (1.00, (0.993, 0.906, 0.144)),
  )),
  ('Heat', (
    (0.00, (1.000, 1.000, 1.000)),
    (0.25, (0.996, 0.898, 0.651)),
    (0.55, (0.980, 0.553, 0.235)),
    (0.80, (0.839, 0.188, 0.122)),
    (1.00, (0.420, 0.000, 0.051)),
  )),
  ('Gray', (
    (0.00, (1.000, 1.000, 1.000)),
    (0.50, (0.580, 0.580, 0.580)),
    (1.00, (0.100, 0.100, 0.100)),
  )),
])


def omega_palette_rgb(values, palette='Blue'):
  """Map normalized [0, 1] scalar array ``values`` to float64 RGB in [0, 1]."""
  key = 'Blue'
  p_low = str(palette or 'Blue').strip().lower()
  for k in OMEGA_PALETTES:
    if (k.lower() == p_low):
      key = k
      break
  stops = OMEGA_PALETTES[key]
  xs = np.array([s[0] for s in stops], dtype=np.float64)
  cs = np.array([s[1] for s in stops], dtype=np.float64)
  t = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
  out = np.empty(t.shape + (3,), dtype=np.float64)
  for ch in range(3):
    out[..., ch] = np.interp(t, xs, cs[:, ch])
  return out


def format_ct_summary(ct):
  """Format a concise one-line summary of Omega_{AB} charge-transfer and exciton descriptors."""
  if (ct is None):
    return ''
  return (
    u'Ω = {0:.4f}   |   CT = {1:.3f} (net {2:.3f}, atom {3:.3f})   |   '
    u'PR_NTO = {4:.2f}   |   PR = {5:.2f} (h {6:.2f}, p {7:.2f})   |   '
    u'COH = {8:.2f}   |   d(h→e) = {9:.3f} Å   |   d_exc = {10:.3f} Å'
  ).format(
    ct['omega'], ct['ct'], ct['ct_net'], ct['ct_atomic'],
    ct['pr_nto'], ct['pr'], ct['pr_hole'], ct['pr_particle'],
    ct['coh'], ct['d_he_angstrom'], ct['d_exc_angstrom'],
  )
