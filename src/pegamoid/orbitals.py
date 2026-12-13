################################################################################
# Format-agnostic orbital and volumetric grid data classes for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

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
    self.wfa_orbs = []
    self.notes = None
    self.total_occup = 0.0
    self.current_orbs = None
    self.state_provider = None
    self._overlap_cache = None
    self._ao_sets_cache = {}
    self._saved_non_ao = None
    self._esp_hermite_cache = OrderedDict()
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

    self._overlap_cache = None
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

  # Populate wavefunction metadata, base MOs, and optional lazy state provider
  def set_wavefunction(self, base_MO=None, wf='SCF', title=None, energy=None,
                       roots=None, msroots=None, sdm=None, tdm=None, tsdm=None,
                       have_tdm=None, has_so=False, so_roots=None, so_tdm=False,
                       have_so_tdm=None, wfa_orbs=None, notes=None,
                       state_provider=None, select_initial=True, _ctx=None):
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
    self.wfa_orbs = list(wfa_orbs) if (wfa_orbs is not None) else []
    self.notes = list(notes) if (notes is not None) else None
    self.state_provider = state_provider
    self.current_orbs = None
    self._saved_non_ao = None
    self._esp_hermite_cache = OrderedDict()
    if select_initial:
      self.get_orbitals('State', 0, _ctx=_ctx)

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
    self.wfa_orbs = []
    self.state_provider = None
    self.current_orbs = ('State', 0)
    self._saved_non_ao = None
    self._esp_hermite_cache = OrderedDict()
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

  # Compute exact closed-form 3D Gaussian overlap matrix in internal AO basis order
  def _compute_analytical_overlap(self):
    nbas = int(sum(self.N_bas))
    if (nbas == 0):
      return np.zeros((0, 0), dtype=np.float64)
    S_sorted = np.zeros((nbas, nbas), dtype=np.float64)
    groups = []
    f = 0
    for c in self.centers:
      c_xyz = np.asarray(c['xyz'], dtype=np.float64)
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
        groups.append({
          'xyz': c_xyz, 'e': e_arr, 'C': C_rad,
          'f0': f0, 'f1': f1, 'ns': nshells, 'nmono': nmono,
          'mx': mono_arr[:, 0], 'my': mono_arr[:, 1], 'mz': mono_arr[:, 2],
          'T_bf': T_bf, 'deg': max_deg,
        })

    for ia, gA in enumerate(groups):
      eA = gA['e']
      A = gA['xyz']
      degA = gA['deg']
      nsA = gA['ns']
      nmonoA = gA['nmono']
      f0A, f1A = gA['f0'], gA['f1']
      T_bf_A = gA['T_bf']
      ax_c = gA['mx'][:, np.newaxis]
      ay_c = gA['my'][:, np.newaxis]
      az_c = gA['mz'][:, np.newaxis]
      CA = gA['C']
      for ib in range(ia, len(groups)):
        gB = groups[ib]
        eB = gB['e']
        B = gB['xyz']
        AB = A - B
        AB2 = float(AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2])
        alpha_2d = eA[:, np.newaxis]
        beta_2d = eB[np.newaxis, :]
        zeta_all = (alpha_2d + beta_2d).ravel()
        if (AB2 > 0.0):
          mu_ab2 = ((alpha_2d * beta_2d).ravel() / zeta_all) * AB2
          keep = np.flatnonzero(mu_ab2 < 56.0)
          if (keep.size == 0):
            continue
          nB = eB.size
          ka = keep // nB
          kb = keep - ka * nB
          zeta = zeta_all[keep]
          pref_exp = np.exp(-mu_ab2[keep])
          a_k = eA[ka]
          b_k = eB[kb]
          Px = (a_k * A[0] + b_k * B[0]) / zeta
          Py = (a_k * A[1] + b_k * B[1]) / zeta
          Pz = (a_k * A[2] + b_k * B[2]) / zeta
          PA = np.stack([Px - A[0], Py - A[1], Pz - A[2]], axis=0)
          PB = np.stack([Px - B[0], Py - B[1], Pz - B[2]], axis=0)
          W_sh = (CA[:, ka][:, np.newaxis, :] * gB['C'][:, kb][np.newaxis, :, :]) * pref_exp[np.newaxis, np.newaxis, :]
        else:
          zeta = zeta_all
          W_sh = (CA[:, np.newaxis, :, np.newaxis] * gB['C'][np.newaxis, :, np.newaxis, :]).reshape(nsA, gB['ns'], zeta.size)

        P = zeta.size
        degB = gB['deg']
        nsB = gB['ns']
        nmonoB = gB['nmono']
        inv_2z = 0.5 / zeta

        if (AB2 == 0.0):
          # Same center: PA == PB == 0, so all 3 Cartesian 1D overlap tables are identical
          I1 = np.zeros((P, degA + 1, degB + 1), dtype=np.float64)
          I1[:, 0, 0] = np.sqrt(np.pi / zeta)
          for a in range(2, degA + 1, 2):
            I1[:, a, 0] = (float(a - 1) * inv_2z) * I1[:, a - 2, 0]
          for b in range(1, degB + 1):
            for a in range(degA + 1):
              if (((a + b) & 1) == 0):
                val = 0.0
                if (a > 0):
                  val = (float(a) * inv_2z) * I1[:, a - 1, b - 1]
                if (b > 1):
                  val = val + (float(b - 1) * inv_2z) * I1[:, a, b - 2]
                I1[:, a, b] = val
          I_mono = I1[:, ax_c, gB['mx'][np.newaxis, :]] * I1[:, ay_c, gB['my'][np.newaxis, :]] * I1[:, az_c, gB['mz'][np.newaxis, :]]
        else:
          I1d = np.zeros((3, P, degA + 1, degB + 1), dtype=np.float64)
          I1d[:, :, 0, 0] = np.sqrt(np.pi / zeta)[np.newaxis, :]
          for a in range(1, degA + 1):
            val = PA * I1d[:, :, a - 1, 0]
            if (a > 1):
              val = val + (float(a - 1) * inv_2z[np.newaxis, :]) * I1d[:, :, a - 2, 0]
            I1d[:, :, a, 0] = val
          for b in range(1, degB + 1):
            for a in range(degA + 1):
              val = PB * I1d[:, :, a, b - 1]
              if (a > 0):
                val = val + (float(a) * inv_2z[np.newaxis, :]) * I1d[:, :, a - 1, b - 1]
              if (b > 1):
                val = val + (float(b - 1) * inv_2z[np.newaxis, :]) * I1d[:, :, a, b - 2]
              I1d[:, :, a, b] = val
          I_mono = (
            I1d[0][:, ax_c, gB['mx'][np.newaxis, :]]
            * I1d[1][:, ay_c, gB['my'][np.newaxis, :]]
            * I1d[2][:, az_c, gB['mz'][np.newaxis, :]]
          )

        G_sm = np.dot(W_sh.reshape(nsA * nsB, P), I_mono.reshape(P, nmonoA * nmonoB)).reshape(nsA, nsB, nmonoA, nmonoB)
        G_2d = np.ascontiguousarray(np.swapaxes(G_sm, 1, 2)).reshape(nsA * nmonoA, nsB * nmonoB)
        S_blk = np.dot(np.dot(T_bf_A, G_2d), gB['T_bf'].T)
        f0B, f1B = gB['f0'], gB['f1']
        S_sorted[f0A:f1A, f0B:f1B] = S_blk
        if (ia < ib):
          S_sorted[f0B:f1B, f0A:f1A] = S_blk.T

    S_int = np.empty((nbas, nbas), dtype=np.float64)
    S_int[np.ix_(self.bf_sort, self.bf_sort)] = S_sorted
    return 0.5 * (S_int + S_int.T)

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
      S_int = self._compute_analytical_overlap()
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
        S_sym_blocks, _ = self._get_overlap_matrices(_ctx=_ctx)
        C_eval = np.zeros((tot, tot), dtype=np.float64)
        p0 = 0
        for blk in S_sym_blocks:
          nb_i = blk.shape[0]
          if (nb_i > 0):
            X_blk = _matrix_inv_sqrt(blk)
            C_eval[p0:p0 + nb_i, :] = np.dot(X_blk.T, self.mat[:, p0:p0 + nb_i].T)
          p0 += nb_i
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
        S_sym_blocks, S_desym = self._get_overlap_matrices(_ctx=_ctx)
        col_d = self._get_desym_col_norm2() if has_sym else None
        if (col_d is not None) and (S_sym_blocks is not None):
          # Orthonormal symmetry basis U = M @ diag(col_d^{-1/2}) block-diagonalizes S_desym
          inv_sd = 1.0 / np.sqrt(col_d)
          eigs_blocks = []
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
              eigs_blocks.append((p0, nb_i, w_b, v_b))
            p0 += nb_i
          X_desym = np.zeros((tot, tot), dtype=np.float64)
          if (max_w > 0.0):
            thr = 1e-10 * max_w
            for p0, nb_i, w_b, v_b in eigs_blocks:
              inv_sw = np.where(w_b > thr, 1.0 / np.sqrt(np.maximum(w_b, thr)), 0.0)
              U_blk = self.mat[:, p0:p0 + nb_i] * inv_sd[np.newaxis, p0:p0 + nb_i]
              UV = np.dot(U_blk, v_b)
              X_desym += np.dot(UV * inv_sw[np.newaxis, :], UV.T)
          X_desym = 0.5 * (X_desym + X_desym.T)
        else:
          X_desym = _matrix_inv_sqrt(S_desym)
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
    # transform them to Löwdin-orthogonalized symmetrized AOs
    if AO:
      S_blocks, _ = self._get_overlap_matrices(_ctx=_ctx)
      tot = int(sum(self.N_bas))
      full_S = np.zeros((tot, tot), dtype=np.float64)
      for s1, n1 in enumerate(self.N_bas):
        j1 = int(np.sum(self.N_bas[:s1]))
        full_S[j1:j1 + n1, j1:j1 + n1] = S_blocks[s1]
      dm_dtype = np.complex128 if np.iscomplexobj(dm) else np.float64
      if (dm.ndim == 2) and (dm.shape == (tot, tot)):
        full_D = np.asarray(dm, dtype=dm_dtype)
      else:
        full_D = np.zeros((tot, tot), dtype=dm_dtype)
        k = 0
        for s1, n1 in enumerate(self.N_bas):
          j1 = int(np.sum(self.N_bas[:s1]))
          s2 = np.flatnonzero(symmult[s1, :] == sym)[0]
          n2 = self.N_bas[s2]
          j2 = int(np.sum(self.N_bas[:s2]))
          full_D[j2:j2 + n2, j1:j1 + n1] = np.reshape(dm[k:k + n1 * n2], (n2, n1))
          k += n1 * n2
      if (sdm is not False):
        sdm_dtype = np.complex128 if np.iscomplexobj(sdm) else np.float64
        if (sdm.ndim == 2) and (sdm.shape == (tot, tot)):
          full_sD = np.asarray(sdm, dtype=sdm_dtype)
        else:
          full_sD = np.zeros((tot, tot), dtype=sdm_dtype)
          k = 0
          for s1, n1 in enumerate(self.N_bas):
            j1 = int(np.sum(self.N_bas[:s1]))
            s2 = np.flatnonzero(symmult[s1, :] == sym)[0]
            n2 = self.N_bas[s2]
            j2 = int(np.sum(self.N_bas[:s2]))
            full_sD[j2:j2 + n2, j1:j1 + n1] = np.reshape(sdm[k:k + n1 * n2], (n2, n1))
            k += n1 * n2
      dm = full_D
      if (sdm is not False):
        sdm = full_sD
      s, V = np.linalg.eigh(full_S)
      max_s = float(np.max(s)) if (s.size > 0) else 0.0
      if (max_s > 0.0):
        thr = 1e-10 * max_s
        sqrt_s = np.where(s > thr, np.sqrt(np.maximum(s, 0.0)), 0.0)
        inv_sqrt_s = np.where(s > thr, 1.0 / np.sqrt(np.maximum(s, thr)), 0.0)
      else:
        sqrt_s = np.zeros_like(s)
        inv_sqrt_s = np.zeros_like(s)
      sqrtS = np.dot(V * sqrt_s, V.T)
      dm = np.dot(sqrtS, np.dot(dm, sqrtS))
      if (sdm is not False):
        sdm = np.dot(sqrtS, np.dot(sdm, sqrtS))
      X = np.dot(V * inv_sqrt_s, V.T)

    # Obtain MOs from the density matrix
    mix_threshold = 1.0 - 1e-4

    def _assign_irrep_from_vec(vec_col, act_list):
      unique_syms = []
      for o_item in act_list:
        s_lbl = o_item['sym']
        if (s_lbl not in unique_syms):
          unique_syms.append(s_lbl)
      if (len(unique_syms) <= 1):
        return unique_syms[0] if unique_syms else 'z'
      w2 = np.abs(vec_col) ** 2
      for s_lbl in unique_syms:
        w_sum = float(sum(w2[n_i] for n_i, o_item in enumerate(act_list) if (o_item['sym'] == s_lbl)))
        if (w_sum > mix_threshold):
          return s_lbl
      return 'z'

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
            o['coeff'] = X[:, i]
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
            for i in range(vec.shape[1]):
              p_max = int(np.argmax(np.abs(vec[:, i])))
              v_ref = vec[p_max, i]
              v_abs = abs(v_ref)
              if (v_abs > 0.0):
                vec[:, i] *= np.conj(v_ref) / v_abs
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
          mix = []
          out_syms = []
          for i in range(vec.shape[1]):
            types = []
            w2_col = np.abs(vec[:, i]) ** 2
            for a in tp_act:
              if (sum(w2_col[n] for n in range(len(symact)) if (symact[n]['type'] == a)) > mix_threshold):
                types.append(a)
            mix.append(types[0] if (len(types) == 1) else '?')
            if use_full_space:
              out_syms.append(_assign_irrep_from_vec(vec[:, i], symact))
            else:
              out_syms.append(symact[i]['sym'])
          # Since gamma_{mu,nu} = sum_k n_k C_{k,mu}^* C_{k,nu} and eigh gives gamma = V diag(n) V^H, C = V^H @ base
          base_coeffs = np.array([o['coeff'] for o in symact])
          new_coeff = np.dot(vec.conj().T, base_coeffs)
          if AO:
            if (len(self.N_bas) > 1):
              new_coeff = np.dot(new_coeff, self.mat.T)
            elif (self.fact is not None) and (not np.all(self.fact == 1.0)):
              new_coeff = new_coeff * self.fact[np.newaxis, :]
            occ[np.abs(occ) < 10 * self.eps] = 0.0
          for o, n, c, t, s_out in zip(symact, occ, new_coeff, mix, out_syms):
            o['hide'] = False
            o['occup'] = float(n)
            o['coeff'] = normalize_coeff_dtype(c, self.eps)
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
          o_l['coeff'] = X[:, i]
          o_r['coeff'] = X[:, i]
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
          vec_l, occ, vec_r_h = np.linalg.svd(symdm)
          n_pairs = min(vec_l.shape[1], vec_r_h.shape[0], len(occ))
          for i in range(n_pairs):
            p_max = int(np.argmax(np.abs(vec_l[:, i])))
            v_ref = vec_l[p_max, i]
            v_abs = abs(v_ref)
            if (v_abs > 0.0):
              ph = np.conj(v_ref) / v_abs
              vec_l[:, i] *= ph
              vec_r_h[i, :] *= np.conj(ph)
          vec_r = vec_r_h.T
          mix_l = []
          mix_r = []
          syms_l = []
          syms_r = []
          for i in range(vec_l.shape[1]):
            types = []
            w2_l = np.abs(vec_l[:, i]) ** 2
            for a in tp_act:
              if (sum(w2_l[n] for n in range(len(symact_l)) if (symact_l[n]['type'] == a)) > mix_threshold):
                types.append(a)
            mix_l.append(types[0] if (len(types) == 1) else '?')
            syms_l.append(_assign_irrep_from_vec(vec_l[:, i], symact_l) if use_full_svd else symact_l[i]['sym'])
          for i in range(vec_r.shape[1]):
            types = []
            w2_r = np.abs(vec_r[:, i]) ** 2
            for a in tp_act:
              if (sum(w2_r[n] for n in range(len(symact_r)) if (symact_r[n]['type'] == a)) > mix_threshold):
                types.append(a)
            mix_r.append(types[0] if (len(types) == 1) else '?')
            syms_r.append(_assign_irrep_from_vec(vec_r[:, i], symact_r) if use_full_svd else symact_r[i]['sym'])
          # Since gamma_{mu,nu} = sum_k sigma_k C_hole_{k,mu}^* C_part_{k,nu} = (U Sigma V^H)_{mu,nu}:
          # C_hole = U^H @ base_l, C_part = V^H @ base_r
          base_l = np.array([o['coeff'] for o in symact_l])
          base_r = np.array([o['coeff'] for o in symact_r])
          new_coeff_l = np.dot(vec_l.conj().T, base_l)
          new_coeff_r = np.dot(vec_r_h, base_r)
          for i, j in zip(symidx1, symidx2):
            rl_sort[j] = i
        else:
          continue
        if AO:
          if (len(self.N_bas) > 1):
            new_coeff_l = np.dot(new_coeff_l, self.mat.T)
            new_coeff_r = np.dot(new_coeff_r, self.mat.T)
          elif (self.fact is not None) and (not np.all(self.fact == 1.0)):
            new_coeff_l = new_coeff_l * self.fact[np.newaxis, :]
            new_coeff_r = new_coeff_r * self.fact[np.newaxis, :]
          occ[np.abs(occ) < 10 * self.eps] = 0.0
        for o_l, o_r, n, cl, cr, tl, tr, sl, sr in zip(symact_l, symact_r, occ, new_coeff_l, new_coeff_r, mix_l, mix_r, syms_l, syms_r):
          o_l['hide'] = False
          o_l['occup'] = float(n ** 2 / 2)
          o_l['coeff'] = normalize_coeff_dtype(cl, self.eps)
          o_l['type'] = tl
          o_l['sym'] = sl
          o_r['hide'] = False
          o_r['occup'] = float(n ** 2 / 2)
          o_r['coeff'] = normalize_coeff_dtype(cr, self.eps)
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

  # Compute electron/spin/transition density on a grid
  def dens(self, x, y, z, cache=None, precomp=None, mask=None, spin=False, trans=False, lapl=False, callback=None, interrupt=False):
    return eval_dens(self, x, y, z, cache=cache, precomp=precomp, mask=mask,
                     spin=spin, trans=trans, lapl=lapl, callback=callback, interrupt=interrupt)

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
    else:
      for dst, src in zip(self.centers, self._base_centers):
        xyz = src['xyz'].copy()
        if (self._inv_step is not None) and (self.lattice is not None):
          u = np.dot(self._inv_step, xyz - self.origin)
          for d in range(3):
            if self.pbc[d]:
              fd = float(u[d]) / float(self.unique_shape[d])
              if (abs(fd - round(fd)) < 1.0e-12):
                fd = float(round(fd))
              nd = int(math.floor(fd))
              if (nd != 0):
                xyz = xyz - float(nd) * self.lattice[:, d]
        dst['xyz'] = xyz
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
    vol_u = self.unique_volume(vol_3d)
    if (vol_u.ndim != 3):
      return vol_u
    axes = tuple(d for d in range(3) if (self.pbc[d] and (self._cell_shift_steps[d] != 0)))
    if axes:
      shifts = tuple(-int(self._cell_shift_steps[d]) for d in axes)
      vol_u = np.roll(vol_u, shifts, axis=axes)
    return self.wrap_volume_for_display(vol_u)

  def wrap_volume_for_display(self, vol_3d):
    raw_arr = np.asarray(vol_3d)
    vdtype = np.complex128 if np.iscomplexobj(raw_arr) else np.float64
    arr = np.asarray(raw_arr, dtype=vdtype)
    if (arr.ndim != 3) or (tuple(arr.shape) == self.closed_shape):
      return arr
    if (tuple(arr.shape) == self.unique_shape) and any(self.pbc):
      pad_w = tuple((0, 1 if self.pbc[d] else 0) for d in range(3))
      return np.ascontiguousarray(np.pad(arr, pad_w, mode='wrap'), dtype=vdtype)
    if any(self._wrap_axes) and (list(arr.shape) == self.raw_ngrid):
      pad_w = tuple((0, 1 if self._wrap_axes[d] else 0) for d in range(3))
      return np.ascontiguousarray(np.pad(arr, pad_w, mode='wrap'), dtype=vdtype)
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
