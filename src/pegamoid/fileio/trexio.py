################################################################################
# TREXIO wavefunction reader (native `trexio` library with `h5py` HDF5 fallback)
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import math
import h5py
import numpy as np

from pegamoid.orbitals import (
  Orbitals, SourceInfo, maxZ, name_to_Z, _SYMBOL_TO_Z,
  cartesian_m, normalize_coeff_dtype, normalize_density_label,
)
from pegamoid.fileio.base import FormatError, BaseStateProvider, ReaderSpec

try:
  import trexio as _trexio
except ImportError:
  _trexio = None

_HDF5_MAGIC = b'\x89HDF\r\n\x1a\n'
_Z_TO_SYMBOL = {z: (sym[0] + sym[1:].lower()) for sym, z in _SYMBOL_TO_Z.items() if (z > 0)}
_TEXT_MARKER_FILES = ('basis.txt', 'mo.txt', 'ao.txt', 'metadata.txt', 'electron.txt', 'pbc.txt', 'cell.txt')

_MO_CLASS_MAP = {
  'core': 'F',
  'frozen': 'F',
  'inactive': 'I',
  'active': '2',
  'virtual': 'S',
  'secondary': 'S',
  'deleted': 'D',
}


def _resolve_trexio_root(filepath):
  if (not filepath):
    return None
  ap = os.path.abspath(filepath)
  if os.path.isdir(ap):
    return ap
  if os.path.isfile(ap):
    bname = os.path.basename(ap)
    if bname.endswith('.txt') or bname.endswith('.txt.size') or (bname == '.lock'):
      parent = os.path.dirname(ap)
      if os.path.isfile(os.path.join(parent, 'nucleus.txt')) and any(
        os.path.isfile(os.path.join(parent, mf)) for mf in _TEXT_MARKER_FILES
      ):
        return parent
    return ap
  return None


def _is_trexio_text_dir(path):
  return bool(
    path and os.path.isdir(path)
    and os.path.isfile(os.path.join(path, 'nucleus.txt'))
    and any(os.path.isfile(os.path.join(path, mf)) for mf in _TEXT_MARKER_FILES)
  )


def _is_hdf5_candidate(filepath, head_bytes):
  if (not filepath) or (not os.path.isfile(filepath)):
    return False
  if head_bytes and head_bytes.startswith(_HDF5_MAGIC):
    return True
  if head_bytes and (len(head_bytes) >= 512):
    try:
      return bool(h5py.is_hdf5(filepath))
    except Exception:
      return False
  if (not head_bytes):
    try:
      return bool(h5py.is_hdf5(filepath))
    except Exception:
      return False
  return False


def _close_trexio_handle(tf):
  if (tf is None):
    return
  close_fn = getattr(tf, 'close', None)
  if callable(close_fn):
    try:
      close_fn()
    except Exception:
      pass


def detect_trexio(filepath, head_bytes):
  root = _resolve_trexio_root(filepath)
  if (root is None):
    return False
  is_txt_dir = _is_trexio_text_dir(root)
  is_h5 = (not is_txt_dir) and _is_hdf5_candidate(root, head_bytes if (root == os.path.abspath(filepath)) else b'')
  if (not is_txt_dir) and (not is_h5):
    return False

  if (_trexio is not None):
    def _tx_has(handle, attr_name):
      fn = getattr(_trexio, attr_name, None)
      return bool(fn(handle)) if callable(fn) else False

    tf = None
    try:
      tf = _trexio.File(root, mode='r', back_end=_trexio.TREXIO_AUTO)
      return bool(
        _tx_has(tf, 'has_nucleus_coord')
        and any(
          _tx_has(tf, k) for k in (
            'has_basis_type', 'has_basis_e_cut', 'has_basis_shell_num',
            'has_mo_coefficient', 'has_pbc_periodic', 'has_cell_a',
          )
        )
      )
    except Exception:
      if is_txt_dir:
        return True
    finally:
      _close_trexio_handle(tf)

  if is_txt_dir:
    return True

  try:
    with h5py.File(root, 'r') as f:
      return bool(
        ('nucleus' in f)
        and isinstance(f['nucleus'], h5py.Group)
        and (('nucleus_coord' in f['nucleus']) or ('coord' in f['nucleus']))
        and any((g in f) for g in ('basis', 'mo', 'ao', 'metadata', 'pbc', 'cell'))
      )
  except Exception:
    return False


class _NativeTrexioStore(object):

  def __init__(self, root_path):
    self._root_path = root_path
    self._tf = _trexio.File(root_path, mode='r', back_end=_trexio.TREXIO_AUTO)
    self._h5_fallback = None

  def _get_h5_fallback(self):
    if (self._h5_fallback is None) and os.path.isfile(self._root_path) and _is_hdf5_candidate(self._root_path, b''):
      self._h5_fallback = _H5pyTrexioStore(self._root_path)
    return self._h5_fallback

  def close(self):
    if (self._h5_fallback is not None):
      self._h5_fallback.close()
      self._h5_fallback = None
    _close_trexio_handle(self._tf)
    self._tf = None

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    self.close()
    return False

  def has(self, group, var):
    fn = getattr(_trexio, 'has_{0}_{1}'.format(group, var), None)
    if callable(fn):
      return bool(fn(self._tf))
    fb = self._get_h5_fallback()
    return fb.has(group, var) if (fb is not None) else False

  def read(self, group, var):
    fn = getattr(_trexio, 'read_{0}_{1}'.format(group, var), None)
    if callable(fn):
      return fn(self._tf)
    fb = self._get_h5_fallback()
    if (fb is not None) and fb.has(group, var):
      return fb.read(group, var)
    raise KeyError('{0}/{1}'.format(group, var))


class _H5pyTrexioStore(object):

  def __init__(self, root_path):
    self._f = h5py.File(root_path, 'r')

  def close(self):
    if (self._f is not None):
      self._f.close()
      self._f = None

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    self.close()
    return False

  def _decode_val(self, val):
    if isinstance(val, bytes):
      return val.decode('utf-8', errors='replace')
    if isinstance(val, np.ndarray):
      if (val.ndim == 0):
        item = val.item()
        if isinstance(item, bytes):
          return item.decode('utf-8', errors='replace')
        return item
      if (val.dtype.kind in ('S', 'O', 'U')):
        out = []
        for x in val.flat:
          if isinstance(x, bytes):
            out.append(x.decode('utf-8', errors='replace'))
          else:
            out.append(str(x))
        return out
    return val

  def has(self, group, var):
    if (group not in self._f) or (not isinstance(self._f[group], h5py.Group)):
      return False
    g = self._f[group]
    pref = '{0}_{1}'.format(group, var)
    return (pref in g) or (pref in g.attrs) or (var in g) or (var in g.attrs)

  def read(self, group, var):
    g = self._f[group]
    pref = '{0}_{1}'.format(group, var)
    if (pref in g):
      return self._decode_val(g[pref][()])
    if (pref in g.attrs):
      return self._decode_val(g.attrs[pref])
    if (var in g):
      return self._decode_val(g[var][()])
    if (var in g.attrs):
      return self._decode_val(g.attrs[var])
    raise KeyError('{0}/{1}'.format(group, pref))


def _open_trexio_store(root_path):
  if (_trexio is not None):
    return _NativeTrexioStore(root_path)
  if os.path.isdir(root_path):
    raise FormatError(
      'Reading TREXIO text-backend directory "{0}" requires the optional "trexio" Python package '
      '(install with: pip install trexio), or convert the dataset to TREXIO HDF5.'.format(root_path)
    )
  return _H5pyTrexioStore(root_path)


def _trexio_cart_exponents(l):
  return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def _trexio_sph_m_sequence(l):
  seq = [0]
  for m_abs in range(1, l + 1):
    seq.append(m_abs)
    seq.append(-m_abs)
  return seq


def _double_fact_odd(k):
  res = 1.0
  for v in range(1, 2 * k, 2):
    res *= float(v)
  return res


def _prim_rad_norm(alpha, l, p=0):
  n0 = ((2.0 * alpha) ** (3 + 2 * l) / (math.pi ** 3)) ** 0.25
  if (p > 0):
    num = float(2 * l + 1)
    den = float(2 * l + 4 * p + 1)
    ratio = num / den
    for i in range(2 * l + 1, 2 * l + 4 * p, 2):
      ratio /= float(i)
    n0 *= math.sqrt(ratio) * ((4.0 * alpha) ** p)
  return n0


class TrexioStateProvider(BaseStateProvider):

  def __init__(self, ao_overlap_unit=None, ref_dm_unit=None, ref_sdm_unit=None,
               corr_dm_unit=None, corr_sdm_unit=None):
    self._ao_overlap = ao_overlap_unit
    self._ref_dm = ref_dm_unit
    self._ref_sdm = ref_sdm_unit
    self._corr_dm = corr_dm_unit
    self._corr_sdm = corr_sdm_unit

  def get_ao_overlap_blocks(self, _ctx=None):
    if (self._ao_overlap is not None):
      return [self._ao_overlap]
    return None

  def get_state_matrices(self, density, root, wf='SCF', roots=(),
                         base_MO=None, tp_act=(), sdm_available=False, _ctx=None):
    density = normalize_density_label(density)
    if (density == 'State'):
      if (int(root) == 0) or (self._corr_dm is None):
        return {'algo': 'non'}
      if (int(root) == 1) and (self._ref_dm is not None):
        dm = self._ref_dm.ravel()
        sdm = self._ref_sdm.ravel() if (self._ref_sdm is not None) else False
        return {'algo': 'eigsort', 'dm': dm, 'sdm': sdm, 'ao_basis': True}
      dm = self._corr_dm.ravel()
      sdm = self._corr_sdm.ravel() if (self._corr_sdm is not None) else False
      return {'algo': 'eigsort', 'dm': dm, 'sdm': sdm, 'ao_basis': True}

    if (density == 'Spin'):
      if (int(root) == 1) and (self._ref_sdm is not None):
        return {'algo': 'eigsort', 'dm': self._ref_sdm.ravel(), 'sdm': False, 'ao_basis': True}
      if (self._corr_sdm is not None):
        return {'algo': 'eigsort', 'dm': self._corr_sdm.ravel(), 'sdm': False, 'ao_basis': True}
      if (self._ref_sdm is not None):
        return {'algo': 'eigsort', 'dm': self._ref_sdm.ravel(), 'sdm': False, 'ao_basis': True}
      return {'algo': 'non'}

    if (density == 'Difference') and isinstance(root, (tuple, list)) and (len(root) == 2):
      if (self._ref_dm is not None) and (self._corr_dm is not None):
        dm = (self._corr_dm - self._ref_dm).ravel()
        sdm = (
          (self._corr_sdm - self._ref_sdm).ravel()
          if ((self._corr_sdm is not None) and (self._ref_sdm is not None))
          else False
        )
        return {'algo': 'eigsort', 'dm': dm, 'sdm': sdm, 'ao_basis': True}

    return {'algo': 'non'}


def read_trexio(filepath, target=None):
  root_path = _resolve_trexio_root(filepath)
  if (root_path is None):
    raise FileNotFoundError('TREXIO file {0} not found'.format(filepath))

  with _open_trexio_store(root_path) as st:
    if (not st.has('nucleus', 'coord')):
      raise FormatError('Missing nucleus/coord in TREXIO dataset {0}'.format(root_path))

    if st.has('basis', 'type'):
      btype = str(st.read('basis', 'type')).strip()
      btype_norm = btype.lower().replace('-', '_').replace(' ', '_')
      if ('plane' in btype_norm) or (btype_norm in ('pw', 'p', 'planewave', 'planewaves', 'homogeneous')):
        raise FormatError(
          'TREXIO dataset "{0}" uses a plane-wave basis ("{1}"). '
          'Pegamoid does not support on-the-fly orbital or density evaluation from plane waves; '
          'please export a real-space volumetric grid instead (e.g., .cube, .xsf, CHGCAR, ELFCAR, or LOCPOT).'
          .format(root_path, btype)
        )
      if btype and (btype_norm not in ('gaussian', 'g')):
        raise FormatError(
          'Unsupported TREXIO basis type "{0}" in "{1}" '
          '(only atom-centered Gaussian GTO basis sets are supported for on-the-fly evaluation).'
          .format(btype, root_path)
        )

    if (not st.has('basis', 'shell_ang_mom')):
      if st.has('basis', 'e_cut'):
        ecut_val = float(np.asarray(st.read('basis', 'e_cut'), dtype=np.float64).reshape(-1)[0])
        raise FormatError(
          'TREXIO dataset "{0}" uses a plane-wave basis (basis/e_cut = {1:g} Eh). '
          'Pegamoid does not support on-the-fly orbital or density evaluation from plane waves; '
          'please export a real-space volumetric grid instead (e.g., .cube, .xsf, CHGCAR, ELFCAR, or LOCPOT).'
          .format(root_path, ecut_val)
        )
      is_periodic = (
        (st.has('pbc', 'periodic') and (int(st.read('pbc', 'periodic')) != 0))
        or st.has('cell', 'a')
      )
      if is_periodic:
        raise FormatError(
          'TREXIO periodic dataset "{0}" contains no atom-centered Gaussian basis set '
          '(plane-wave wavefunctions cannot be evaluated on the fly in Pegamoid; '
          'please export a real-space volumetric grid such as .cube, .xsf, CHGCAR, ELFCAR, or LOCPOT).'
          .format(root_path)
        )
      raise FormatError('Missing Gaussian basis set definition (basis/shell_ang_mom) in TREXIO dataset {0}'.format(root_path))

    coords = np.asarray(st.read('nucleus', 'coord'), dtype=np.float64).reshape((-1, 3))
    natoms = coords.shape[0]
    charges = (
      np.asarray(st.read('nucleus', 'charge'), dtype=np.float64).reshape(-1)
      if st.has('nucleus', 'charge') else np.zeros(natoms, dtype=np.float64)
    )
    labels = list(st.read('nucleus', 'label')) if st.has('nucleus', 'label') else None

    centers = []
    atom_bases = [{} for _ in range(natoms)]
    for i in range(natoms):
      q_eff = float(charges[i])
      lbl_raw = str(labels[i]).strip() if (labels and (i < len(labels))) else ''
      z_val = name_to_Z(lbl_raw) if lbl_raw else 0
      if (z_val == 0):
        z_val = min(maxZ, max(0, int(round(q_eff))))
      sym = lbl_raw if lbl_raw else _Z_TO_SYMBOL.get(z_val, 'X')
      if sym and (not any(ch.isdigit() for ch in sym)):
        disp_name = '{0}{1}'.format(sym, i + 1)
      else:
        disp_name = sym or 'X{0}'.format(i + 1)
      centers.append({
        'name': disp_name,
        'Z': min(maxZ, z_val),
        'charge': q_eff,
        'xyz': coords[i].copy(),
        'cart': set(),
        'basis': [],
      })

    sh_nuc = np.asarray(st.read('basis', 'nucleus_index'), dtype=np.int64).reshape(-1)
    sh_ang = np.asarray(st.read('basis', 'shell_ang_mom'), dtype=np.int64).reshape(-1)
    n_shells = int(sh_ang.size)
    sh_factor = (
      np.asarray(st.read('basis', 'shell_factor'), dtype=np.float64).reshape(-1)
      if st.has('basis', 'shell_factor') else np.ones(n_shells, dtype=np.float64)
    )
    r_power = (
      np.asarray(st.read('basis', 'r_power'), dtype=np.int64).reshape(-1)
      if st.has('basis', 'r_power') else np.zeros(n_shells, dtype=np.int64)
    )

    prim_shell = np.asarray(st.read('basis', 'shell_index'), dtype=np.int64).reshape(-1)
    prim_exp = np.asarray(st.read('basis', 'exponent'), dtype=np.float64).reshape(-1)
    prim_coeff = np.asarray(st.read('basis', 'coefficient'), dtype=np.float64).reshape(-1)
    n_prims = int(prim_exp.size)
    prim_factor = (
      np.asarray(st.read('basis', 'prim_factor'), dtype=np.float64).reshape(-1)
      if st.has('basis', 'prim_factor') else np.ones(n_prims, dtype=np.float64)
    )

    global_cart = bool(int(st.read('ao', 'cartesian')) != 0) if st.has('ao', 'cartesian') else False
    if st.has('basis', 'cartesian_shell'):
      sh_cart = [bool(int(v) != 0) for v in np.asarray(st.read('basis', 'cartesian_shell')).reshape(-1)]
    else:
      sh_cart = [global_cart for _ in range(n_shells)]
    for s_idx in range(n_shells):
      if (int(sh_ang[s_idx]) == 0):
        sh_cart[s_idx] = False
      elif (int(sh_ang[s_idx]) == 1) and sh_cart[s_idx]:
        sh_cart[s_idx] = True

    prims_by_shell = [[] for _ in range(n_shells)]
    for k in range(n_prims):
      s_idx = int(prim_shell[k])
      if (0 <= s_idx < n_shells):
        prims_by_shell[s_idx].append((float(prim_exp[k]), float(prim_coeff[k]), float(prim_factor[k])))

    # Register each TREXIO shell into its center's basis list (using normalize_primitives=False)
    shell_loc_map = []
    for s_idx in range(n_shells):
      at_0 = int(sh_nuc[s_idx])
      if (at_0 < 0) or (at_0 >= natoms):
        raise FormatError('Invalid nucleus_index {0} in TREXIO basis'.format(at_0))
      l = int(sh_ang[s_idx])
      rp = int(r_power[s_idx])
      if (rp < 0) or ((rp % 2) != 0):
        raise FormatError('Unsupported odd/negative basis/r_power={0} in TREXIO basis'.format(rp))
      p_pow = rp // 2
      ns_fac = float(sh_factor[s_idx])
      peg_prims = []
      for alpha_k, c_k, pf_k in prims_by_shell[s_idx]:
        c_peg = (ns_fac * c_k * pf_k) / _prim_rad_norm(alpha_k, l, p=p_pow)
        peg_prims.append([alpha_k, c_peg])
      b_dict = atom_bases[at_0]
      b_dict.setdefault(l, []).append([p_pow, peg_prims])
      s_local_1 = len(b_dict[l])
      if sh_cart[s_idx]:
        centers[at_0]['cart'].add((l, s_local_1 - 1))
      shell_loc_map.append((at_0 + 1, s_local_1, l, sh_cart[s_idx]))

    for i in range(natoms):
      b_dict = atom_bases[i]
      nl = max(b_dict.keys()) if b_dict else -1
      centers[i]['basis'] = [b_dict.get(l_i, [])[:] for l_i in range(nl + 1)]

    if st.has('ao', 'shell'):
      ao_shells = np.asarray(st.read('ao', 'shell'), dtype=np.int64).reshape(-1)
      ao_num = int(ao_shells.size)
    else:
      ao_list = []
      for s_idx in range(n_shells):
        l = int(sh_ang[s_idx])
        n_comp = ((l + 1) * (l + 2) // 2) if sh_cart[s_idx] else (2 * l + 1)
        ao_list.extend([s_idx] * n_comp)
      ao_shells = np.asarray(ao_list, dtype=np.int64)
      ao_num = int(ao_shells.size)

    ao_norm = (
      np.asarray(st.read('ao', 'normalization'), dtype=np.float64).reshape(-1)
      if st.has('ao', 'normalization') else np.ones(ao_num, dtype=np.float64)
    )

    bf_meta = []
    s_vec = np.empty(ao_num, dtype=np.float64)
    shell_comp_counters = [0] * n_shells

    for mu in range(ao_num):
      s_idx = int(ao_shells[mu])
      comp_k = shell_comp_counters[s_idx]
      shell_comp_counters[s_idx] = comp_k + 1
      at_1, s_local_1, l, is_cart = shell_loc_map[s_idx]
      if is_cart:
        exps_list = _trexio_cart_exponents(l)
        if (comp_k >= len(exps_list)):
          raise FormatError('Too many AO components for Cartesian shell {0} (l={1})'.format(s_idx, l))
        lx, ly, lz = exps_list[comp_k]
        m_val = cartesian_m(lx, ly, lz)
        s_vec[mu] = float(ao_norm[mu]) / math.sqrt(float(2 ** l))
      else:
        m_seq = _trexio_sph_m_sequence(l)
        if (comp_k >= len(m_seq)):
          raise FormatError('Too many AO components for spherical shell {0} (l={1})'.format(s_idx, l))
        m_val = m_seq[comp_k]
        # TREXIO uses Racah regular solid harmonics C_{lm} = sqrt((2l-1)!! / 2^l) * S_{lm}^{Pegamoid}
        s_vec[mu] = float(ao_norm[mu]) * math.sqrt(_double_fact_odd(l) / float(2 ** l))
      bf_meta.append((at_1, s_local_1, l, m_val, l, is_cart))

    up_num = int(st.read('electron', 'up_num')) if st.has('electron', 'up_num') else 0
    dn_num = int(st.read('electron', 'dn_num')) if st.has('electron', 'dn_num') else 0

    mo_coeff_raw = None
    if st.has('mo', 'coefficient'):
      mo_coeff_raw = np.asarray(st.read('mo', 'coefficient'), dtype=np.float64).reshape((-1, ao_num))
      mo_num = mo_coeff_raw.shape[0]
      if (mo_num > 0) and st.has('mo', 'coefficient_im'):
        mo_coeff_im = np.asarray(st.read('mo', 'coefficient_im'), dtype=np.float64).reshape((mo_num, ao_num))
        if np.any(np.abs(mo_coeff_im) > 0.0):
          mo_coeff_raw = mo_coeff_raw + 1j * mo_coeff_im
    else:
      mo_num = 0

    mo_ene = (
      np.asarray(st.read('mo', 'energy'), dtype=np.float64).reshape(-1)
      if st.has('mo', 'energy') else np.zeros(mo_num, dtype=np.float64)
    )
    has_mo_occ = st.has('mo', 'occupation')
    mo_occ = (
      np.asarray(st.read('mo', 'occupation'), dtype=np.float64).reshape(-1)
      if has_mo_occ else None
    )
    mo_spin = (
      np.asarray(st.read('mo', 'spin'), dtype=np.int64).reshape(-1)
      if st.has('mo', 'spin') else None
    )
    mo_sym = list(st.read('mo', 'symmetry')) if st.has('mo', 'symmetry') else None
    mo_cls = list(st.read('mo', 'class')) if st.has('mo', 'class') else None
    mo_type_title = str(st.read('mo', 'type')).strip() if st.has('mo', 'type') else ''

    ao_ovl_raw = None
    if st.has('ao_1e_int', 'overlap'):
      ao_ovl_raw = np.asarray(st.read('ao_1e_int', 'overlap'), dtype=np.float64).reshape((ao_num, ao_num))

    rdm_1e = (
      np.asarray(st.read('rdm', '1e'), dtype=np.float64).reshape((mo_num, mo_num))
      if (mo_num > 0 and st.has('rdm', '1e')) else None
    )
    if (rdm_1e is not None) and st.has('rdm', '1e_im'):
      rdm_1e_im = np.asarray(st.read('rdm', '1e_im'), dtype=np.float64).reshape((mo_num, mo_num))
      if np.any(np.abs(rdm_1e_im) > 0.0):
        rdm_1e = rdm_1e + 1j * rdm_1e_im
    rdm_1e_up = (
      np.asarray(st.read('rdm', '1e_up'), dtype=np.float64).reshape((mo_num, mo_num))
      if (mo_num > 0 and st.has('rdm', '1e_up')) else None
    )
    if (rdm_1e_up is not None) and st.has('rdm', '1e_up_im'):
      rdm_1e_up_im = np.asarray(st.read('rdm', '1e_up_im'), dtype=np.float64).reshape((mo_num, mo_num))
      if np.any(np.abs(rdm_1e_up_im) > 0.0):
        rdm_1e_up = rdm_1e_up + 1j * rdm_1e_up_im
    rdm_1e_dn = (
      np.asarray(st.read('rdm', '1e_dn'), dtype=np.float64).reshape((mo_num, mo_num))
      if (mo_num > 0 and st.has('rdm', '1e_dn')) else None
    )
    if (rdm_1e_dn is not None) and st.has('rdm', '1e_dn_im'):
      rdm_1e_dn_im = np.asarray(st.read('rdm', '1e_dn_im'), dtype=np.float64).reshape((mo_num, mo_num))
      if np.any(np.abs(rdm_1e_dn_im) > 0.0):
        rdm_1e_dn = rdm_1e_dn + 1j * rdm_1e_dn_im

    title_parts = []
    if st.has('metadata', 'description'):
      desc = str(st.read('metadata', 'description')).strip()
      if desc:
        title_parts.append(desc)
    elif st.has('metadata', 'code'):
      codes = [str(c).strip() for c in np.asarray(st.read('metadata', 'code'), dtype=object).reshape(-1) if str(c).strip()]
      if codes:
        title_parts.append(', '.join(codes))
    if mo_type_title and (mo_type_title not in title_parts):
      title_parts.append(mo_type_title)
    title = ' - '.join(title_parts)

    state_energy = None
    if st.has('state', 'energy'):
      e_arr = np.asarray(st.read('state', 'energy'), dtype=np.float64).reshape(-1)
      if (e_arr.size > 0) and np.isfinite(e_arr[0]):
        state_energy = float(e_arr[0])

    trex_file_info = {}
    trex_details = [('Backend', 'text' if os.path.isdir(root_path) else 'HDF5')]
    if st.has('metadata', 'code'):
      codes = [str(c).strip() for c in np.asarray(st.read('metadata', 'code'), dtype=object).reshape(-1) if str(c).strip()]
      if codes:
        trex_file_info['program'] = ', '.join(codes)
    if st.has('nucleus', 'point_group'):
      pg_t = str(st.read('nucleus', 'point_group')).strip()
      if pg_t:
        trex_file_info['point_group'] = pg_t
    if st.has('metadata', 'author'):
      authors = [str(a).strip() for a in np.asarray(st.read('metadata', 'author'), dtype=object).reshape(-1) if str(a).strip()]
      if authors:
        trex_details.append(('Author', ', '.join(authors)))
    if st.has('metadata', 'description'):
      desc_t = str(st.read('metadata', 'description')).strip()
      if desc_t:
        trex_details.append(('Description', desc_t))
    if st.has('state', 'label'):
      st_raw = st.read('state', 'label')
      st_lbls = [str(s).strip() for s in np.asarray(st_raw, dtype=object).reshape(-1) if str(s).strip()]
      if st_lbls:
        trex_details.append(('State label', ', '.join(st_lbls)))
    if mo_type_title:
      trex_file_info['method'] = mo_type_title
    if st.has('basis', 'type'):
      b_tp = str(st.read('basis', 'type')).strip()
      if b_tp:
        trex_details.append(('Basis type', b_tp))
    if trex_details:
      trex_file_info['details'] = trex_details

  # Build Orbitals with normalize_primitives=False, then compute unit-normalized bf_scale
  src = SourceInfo(filepath=root_path, format_id='trexio', extras={'file_info': trex_file_info})
  orb = Orbitals(
    centers=centers,
    bf_meta=bf_meta,
    source=src,
    N_bas=[ao_num],
    normalize_primitives=False,
  )
  S_int = orb._compute_analytical_overlap()
  diag_int = np.diag(S_int)
  bf_scale = np.where(diag_int > 1e-30, 1.0 / np.sqrt(np.maximum(diag_int, 1e-30)), 1.0)
  orb.fact = bf_scale.copy()
  orb._overlap_cache = None

  ao_ovl_unit = None
  if (ao_ovl_raw is not None) and np.all(np.abs(s_vec) > 1e-30):
    ratio = bf_scale / s_vec
    ao_ovl_unit = 0.5 * ((ratio[:, np.newaxis] * ao_ovl_raw) * ratio[np.newaxis, :])
    ao_ovl_unit = ao_ovl_unit + ao_ovl_unit.T

  MO_0 = []
  MO_a = []
  MO_b = []
  is_uhf = (mo_spin is not None) and (np.any(mo_spin == 0) and np.any(mo_spin == 1))
  C_peg = (mo_coeff_raw * s_vec[np.newaxis, :]) if (mo_coeff_raw is not None) else np.zeros((0, ao_num))

  occ_vec = np.zeros(mo_num, dtype=np.float64)
  if (mo_occ is not None):
    occ_vec[:] = mo_occ[:mo_num]
    # Some exporters (e.g. VeloxChem) write per-spin 1.0 occupations for closed-shell RHF
    if (
      (not is_uhf)
      and (up_num == dn_num)
      and (up_num > 0)
      and np.all(occ_vec <= 1.0 + 1e-6)
      and np.isclose(np.sum(occ_vec), float(up_num), atol=1e-3)
    ):
      occ_vec *= 2.0
  elif is_uhf:
    ca = 0
    cb = 0
    for i in range(mo_num):
      if (int(mo_spin[i]) == 1):
        occ_vec[i] = 1.0 if (cb < dn_num) else 0.0
        cb += 1
      else:
        occ_vec[i] = 1.0 if (ca < up_num) else 0.0
        ca += 1
  else:
    for i in range(mo_num):
      if (i < dn_num):
        occ_vec[i] = 2.0
      elif (i < up_num):
        occ_vec[i] = 1.0

  split_rohf = (not is_uhf) and (mo_occ is None) and (up_num != dn_num) and (mo_num > 0)

  for i in range(mo_num):
    sym_lbl = str(mo_sym[i]).strip().lower() if (mo_sym and (i < len(mo_sym)) and str(mo_sym[i]).strip()) else 'a'
    cls_raw = str(mo_cls[i]).strip().lower() if (mo_cls and (i < len(mo_cls))) else ''
    tp_lbl = _MO_CLASS_MAP.get(cls_raw, '?')
    ene_i = float(mo_ene[i]) if (i < mo_ene.size) else 0.0
    if is_uhf:
      entry = {
        'ene': ene_i, 'occup': float(occ_vec[i]), 'sym': sym_lbl, 'type': tp_lbl,
        'coeff': normalize_coeff_dtype(C_peg[i], orb.eps),
      }
      if (int(mo_spin[i]) == 1):
        MO_b.append(entry)
      else:
        MO_a.append(entry)
    elif split_rohf:
      cf_norm = normalize_coeff_dtype(C_peg[i], orb.eps)
      MO_a.append({
        'ene': ene_i, 'occup': (1.0 if (i < up_num) else 0.0),
        'sym': sym_lbl, 'type': tp_lbl, 'coeff': cf_norm.copy(),
      })
      MO_b.append({
        'ene': ene_i, 'occup': (1.0 if (i < dn_num) else 0.0),
        'sym': sym_lbl, 'type': tp_lbl, 'coeff': cf_norm.copy(),
      })
    else:
      MO_0.append({
        'ene': ene_i, 'occup': float(occ_vec[i]), 'sym': sym_lbl, 'type': tp_lbl,
        'coeff': normalize_coeff_dtype(C_peg[i], orb.eps),
      })

  # Map optional MO-basis 1-RDM to unit-normalized AO basis for natural orbitals & differences
  corr_dm_unit = None
  corr_sdm_unit = None
  ref_dm_unit = None
  ref_sdm_unit = None

  def _hermitize_dm(m_in):
    m_h = 0.5 * (m_in + m_in.conj().T)
    if np.iscomplexobj(m_h) and (not np.any(np.abs(m_h.imag) > orb.eps)):
      return np.ascontiguousarray(m_h.real, dtype=np.float64)
    return m_h

  if (mo_num > 0) and ((rdm_1e is not None) or ((rdm_1e_up is not None) and (rdm_1e_dn is not None))):
    C_unit = C_peg / bf_scale[np.newaxis, :]
    if (rdm_1e_up is not None) and (rdm_1e_dn is not None):
      g_tot = 0.5 * ((rdm_1e_up + rdm_1e_dn) + (rdm_1e_up + rdm_1e_dn).conj().T)
      g_spn = 0.5 * ((rdm_1e_up - rdm_1e_dn) + (rdm_1e_up - rdm_1e_dn).conj().T)
      corr_sdm_unit = _hermitize_dm(np.dot(C_unit.conj().T, np.dot(g_spn, C_unit)))
    else:
      g_tot = 0.5 * (rdm_1e + rdm_1e.conj().T)
    corr_dm_unit = _hermitize_dm(np.dot(C_unit.conj().T, np.dot(g_tot, C_unit)))

    # Check if 1-RDM differs meaningfully from diagonal MO occupations
    ref_diag = np.diag(occ_vec)
    if (not np.allclose(g_tot, ref_diag, atol=1e-6)):
      if np.any(np.abs(occ_vec) > 1e-8):
        ref_dm_unit = _hermitize_dm(np.dot(C_unit.conj().T * occ_vec[np.newaxis, :], C_unit))
        if is_uhf:
          spn_sgn = np.where(mo_spin == 1, -1.0, 1.0) * occ_vec
          ref_sdm_unit = _hermitize_dm(np.dot(C_unit.conj().T * spn_sgn[np.newaxis, :], C_unit))
        elif split_rohf:
          spn_sgn = np.array([(1.0 if (dn_num <= k < up_num) else 0.0) for k in range(mo_num)])
          ref_sdm_unit = _hermitize_dm(np.dot(C_unit.conj().T * spn_sgn[np.newaxis, :], C_unit))
    else:
      corr_dm_unit = None

  provider = None
  roots = [(0, 'TREXIO')]
  select_initial = True
  has_sdm = bool(MO_b) or (corr_sdm_unit is not None)

  if (corr_dm_unit is not None):
    provider = TrexioStateProvider(
      ao_overlap_unit=ao_ovl_unit,
      ref_dm_unit=ref_dm_unit,
      ref_sdm_unit=ref_sdm_unit,
      corr_dm_unit=corr_dm_unit,
      corr_sdm_unit=corr_sdm_unit,
    )
    if (ref_dm_unit is not None):
      roots = [(0, 'Reference MOs'), (1, '1: Reference'), (2, '2: 1-RDM')]
    else:
      roots = [(1, '1: 1-RDM')]
      select_initial = False
  elif (ao_ovl_unit is not None) or (corr_sdm_unit is not None):
    provider = TrexioStateProvider(ao_overlap_unit=ao_ovl_unit, corr_sdm_unit=corr_sdm_unit)

  irrep = []
  for o in (MO_0 + MO_a + MO_b):
    if (o['sym'] not in irrep):
      irrep.append(o['sym'])
  orb.irrep = irrep if irrep else ['a']

  orb.set_wavefunction(
    base_MO={0: MO_0, 'a': MO_a, 'b': MO_b},
    wf=mo_type_title or 'SCF',
    title=title,
    energy=state_energy,
    roots=roots,
    sdm=has_sdm,
    state_provider=provider,
    select_initial=select_initial,
  )
  if (not select_initial) and roots:
    orb.get_orbitals('State', roots[0][0])
  return orb


TREXIO_READER = ReaderSpec(
  format_id='trexio',
  display_name='TREXIO',
  kind='orbitals',
  detect=detect_trexio,
  read=read_trexio,
  extensions=('*.trexio', '*.h5', '*.hdf5'),
  priority=5,
)
