################################################################################
# PySCF HDF5 checkpoint (.chk) wavefunction reader and state provider
################################################################################
# License: GPL v3.0
# © 2026, Ignacio Fdez. Galván
################################################################################

import os
import re
import ast
import json
import math
import h5py
import numpy as np

from pegamoid.orbitals import (
  Orbitals, SourceInfo, maxZ, name_to_Z, _SYMBOL_TO_Z,
  cartesian_m, cartesian_norm_factor,
  normalize_coeff_dtype, normalize_density_label,
)
from pegamoid.fileio.base import FormatError, BaseStateProvider, ReaderSpec

_HDF5_MAGIC = b'\x89HDF\r\n\x1a\n'
_Z_TO_SYMBOL = {z: (sym[0] + sym[1:].lower()) for sym, z in _SYMBOL_TO_Z.items() if (z > 0)}

# PySCF / libcint _atm and _bas slot indices
_CHARGE_OF = 0
_PTR_COORD = 1
_NUC_MOD_OF = 2
_PTR_FRAC_CHARGE = 4
_NUC_FRAC_CHARGE = 3

_ATOM_OF = 0
_ANG_OF = 1
_NPRIM_OF = 2
_NCTR_OF = 3
_PTR_EXP = 5
_PTR_COEFF = 6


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


def _decode_h5_scalar_str(raw):
  if isinstance(raw, np.ndarray):
    if (raw.ndim == 0):
      raw = raw.item()
    elif (raw.size == 1):
      raw = raw.reshape(-1)[0]
    else:
      return None
  if isinstance(raw, (bytes, np.bytes_)):
    return bytes(raw).decode('utf-8', errors='replace')
  if isinstance(raw, str):
    return raw
  return None


def _parse_mol_dict_raw(mol_str):
  if (not mol_str):
    return None
  txt = mol_str.strip()
  if (not txt.startswith('{')):
    return None
  try:
    obj = json.loads(txt)
    if isinstance(obj, dict):
      return obj
  except Exception:
    pass
  try:
    obj = ast.literal_eval(txt)
    if isinstance(obj, dict):
      return obj
  except Exception:
    pass
  return None


def detect_pyscf(filepath, head_bytes):
  if (not _is_hdf5_candidate(filepath, head_bytes)):
    return False
  try:
    with h5py.File(filepath, 'r') as f:
      if ('mol' not in f) or (not isinstance(f['mol'], h5py.Dataset)):
        return False
      ds = f['mol']
      if (ds.size > 1) or (ds.nbytes > 32 * (2 ** 20)):
        return False
      mol_str = _decode_h5_scalar_str(ds[()])
      moldic = _parse_mol_dict_raw(mol_str)
      if (not isinstance(moldic, dict)):
        return False
      if ('_atm' in moldic) and ('_bas' in moldic) and ('_env' in moldic):
        return True
      return ('atom' in moldic) and ('basis' in moldic) and any(
        (g in f) for g in ('scf', 'mcscf', 'tddft', 'pdft')
      )
  except Exception:
    return False


def _load_chk_node(node, name=''):
  if isinstance(node, h5py.Group):
    if name.endswith('__from_list__'):
      return [_load_chk_node(node[k], k) for k in sorted(node.keys())]
    out = {}
    for k in node.keys():
      clean_k = k[:-13] if k.endswith('__from_list__') else k
      out[clean_k] = _load_chk_node(node[k], k)
    return out
  val = node[()]
  if isinstance(val, np.ndarray) and (val.ndim == 0):
    return val.item()
  return val


def _load_chk_section(h5f, key):
  if (key in h5f):
    return _load_chk_node(h5f[key], key)
  lkey = key + '__from_list__'
  if (lkey in h5f):
    return _load_chk_node(h5f[lkey], lkey)
  return None


def _double_fact_odd(k):
  res = 1.0
  for v in range(1, 2 * k, 2):
    res *= float(v)
  return res


# PySCF / libcint radial GTO normalization factor for r^l * exp(-alpha * r^2)
def _pyscf_gto_norm(l, exp_arr):
  exps = np.asarray(exp_arr, dtype=np.float64)
  return np.sqrt(2.0 * ((2.0 * exps) ** (float(l) + 1.5)) / math.gamma(float(l) + 1.5))


def _pyscf_cart_exponents(l):
  return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def _parse_atom_symbol_and_Z(raw_sym, eff_charge):
  if isinstance(raw_sym, (int, np.integer)):
    z_int = int(raw_sym)
    z_clamped = min(maxZ, max(0, z_int))
    sym = _Z_TO_SYMBOL.get(z_clamped, 'X')
    return (sym, z_clamped)

  s = str(raw_sym or '').strip()
  if (not s):
    z_fb = min(maxZ, max(0, int(round(eff_charge)))) if (eff_charge > 0.0) else 0
    return (_Z_TO_SYMBOL.get(z_fb, 'X'), z_fb)

  if s.isdigit():
    z_int = min(maxZ, max(0, int(s)))
    return (_Z_TO_SYMBOL.get(z_int, 'X'), z_int)

  up = s.upper()
  is_ghost = (
    up.startswith('GHOST')
    or up.startswith('X-')
    or up.startswith('X:')
    or up.startswith('X_')
    or up.startswith('BQ')
    or up.startswith('@')
    or (up in ('X', 'Q', 'MM'))
  )
  if is_ghost and (abs(eff_charge) <= 1e-12):
    return ('X', 0)

  cleaned = re.sub(r'^(?:GHOST[-:_]?|BQ[-:_]?|X[-:_]|@)', '', up)
  m = re.match(r'^([A-Z]{1,3})', cleaned)
  letters = m.group(1) if m else ''
  z_val = name_to_Z(letters) if letters else 0
  if (z_val == 0) and (eff_charge > 0.0):
    z_val = min(maxZ, max(0, int(round(eff_charge))))
  z_val = min(maxZ, max(0, int(z_val)))
  sym = _Z_TO_SYMBOL.get(z_val, letters.capitalize() if letters else 'X')
  return (sym, z_val)


def _contracted_radial_norm(l, prims):
  nprim = len(prims)
  if (nprim == 0):
    return 1.0
  if (nprim == 1):
    c0 = abs(float(prims[0][1]))
    return c0 if (c0 > 0.0) else 1.0
  ec = np.asarray(prims, dtype=np.float64)
  integ = float(np.sum(ec[:, 1] ** 2))
  pwr = 1.5 + float(l)
  for i in range(nprim):
    for j in range(i + 1, nprim):
      cc = ec[i, 1] * ec[j, 1]
      if (cc != 0.0):
        ep = math.sqrt(ec[i, 0] * ec[j, 0])
        es = 0.5 * (ec[i, 0] + ec[j, 0])
        integ += 2.0 * cc * ((ep / es) ** pwr)
  return math.sqrt(integ) if (integ > 1e-30) else 1.0


def _build_pyscf_basis(filepath, moldic):
  is_pbc = (
    (moldic.get('a') is not None)
    or ((moldic.get('ke_cutoff') is not None) and (moldic.get('dimension', 3) > 0))
    or ((moldic.get('mesh') is not None) and (moldic.get('dimension', 3) > 0))
  )
  if is_pbc:
    raise FormatError(
      'PySCF checkpoint "{0}" is a periodic Cell calculation (lattice/plane-wave/k-point). '
      'Pegamoid does not support on-the-fly orbital evaluation for periodic/plane-wave wavefunctions; '
      'please export a real-space volumetric grid instead (e.g., .cube, .xsf, CHGCAR, ELFCAR, or LOCPOT).'
      .format(filepath)
    )

  if ('_atm' not in moldic) or ('_bas' not in moldic) or ('_env' not in moldic):
    raise FormatError(
      'PySCF checkpoint "{0}" contains an unbuilt or legacy Mole definition without "_atm"/"_bas"/"_env" arrays.'
      .format(filepath)
    )

  atm = np.asarray(moldic['_atm'], dtype=np.int64)
  bas = np.asarray(moldic['_bas'], dtype=np.int64)
  env = np.asarray(moldic['_env'], dtype=np.float64)
  use_cart = bool(moldic.get('cart', False))

  if (atm.ndim != 2) or (atm.shape[0] == 0) or (atm.shape[1] < 5):
    raise FormatError('Invalid "_atm" table in PySCF checkpoint "{0}"'.format(filepath))
  if (bas.size > 0) and ((bas.ndim != 2) or (bas.shape[1] < 7)):
    raise FormatError('Invalid "_bas" table in PySCF checkpoint "{0}"'.format(filepath))
  bas = bas.reshape(-1, bas.shape[1] if (bas.ndim == 2) else 8)

  raw_atoms = moldic.get('_atom')
  natm = atm.shape[0]
  centers = []
  b_dicts = [{} for _ in range(natm)]

  for i in range(natm):
    ptr_xyz = int(atm[i, _PTR_COORD])
    xyz = np.array(env[ptr_xyz:ptr_xyz + 3], dtype=np.float64)
    if (int(atm[i, _NUC_MOD_OF]) == _NUC_FRAC_CHARGE):
      eff_q = float(env[int(atm[i, _PTR_FRAC_CHARGE])])
    else:
      eff_q = float(atm[i, _CHARGE_OF])
    raw_sym = None
    if isinstance(raw_atoms, (list, tuple)) and (i < len(raw_atoms)):
      entry = raw_atoms[i]
      if isinstance(entry, (list, tuple)) and (len(entry) >= 1):
        raw_sym = entry[0]
    sym, z_num = _parse_atom_symbol_and_Z(raw_sym, eff_q)
    centers.append({
      'name': '{0}{1}'.format(sym, i + 1),
      'Z': int(z_num),
      'charge': float(eff_q),
      'xyz': xyz,
      'basis': [],
      'cart': set(),
    })

  bf_meta = []
  bf_scale_list = []
  s_vec_list = []

  for ib in range(bas.shape[0]):
    at_0 = int(bas[ib, _ATOM_OF])
    l = int(bas[ib, _ANG_OF])
    nprim = int(bas[ib, _NPRIM_OF])
    nctr = int(bas[ib, _NCTR_OF])
    ptr_exp = int(bas[ib, _PTR_EXP])
    ptr_cf = int(bas[ib, _PTR_COEFF])
    if (at_0 < 0) or (at_0 >= natm) or (l < 0) or (nprim <= 0) or (nctr <= 0):
      raise FormatError('Invalid shell entry {0} in PySCF checkpoint "{1}"'.format(ib, filepath))

    exps = env[ptr_exp:ptr_exp + nprim]
    cfs_2d = env[ptr_cf:ptr_cf + nprim * nctr].reshape(nctr, nprim)
    gnorm = _pyscf_gto_norm(l, exps)
    is_shell_cart = use_cart and (l >= 1)
    cart_ang_ratio = (
      math.sqrt(4.0 * math.pi / _double_fact_odd(l + 1))
      if (is_shell_cart and (l >= 2))
      else 1.0
    )

    at_1 = at_0 + 1
    ll_list = b_dicts[at_0].setdefault(l, [])
    for ic in range(nctr):
      raw_prims = [
        [float(e_v), float(c_v / g_v)]
        for e_v, c_v, g_v in zip(exps, cfs_2d[ic], gnorm)
        if (g_v > 0.0)
      ]
      rad_norm = _contracted_radial_norm(l, raw_prims)
      if (len(raw_prims) == 1):
        sgn = -1.0 if (raw_prims[0][1] < 0.0) else 1.0
        unit_prims = [[raw_prims[0][0], 1.0]]
        s_mu = sgn * rad_norm * cart_ang_ratio
      else:
        unit_prims = [[e_v, c_v / rad_norm] for e_v, c_v in raw_prims]
        s_mu = rad_norm * cart_ang_ratio

      ll_list.append([0, unit_prims])
      s_num = len(ll_list)

      if is_shell_cart:
        centers[at_0]['cart'].add((l, s_num - 1))
        for lx, ly, lz in _pyscf_cart_exponents(l):
          bf_meta.append((at_1, s_num, l, cartesian_m(lx, ly, lz), l, True))
          bf_scale_list.append(cartesian_norm_factor(lx, ly, lz))
          s_vec_list.append(s_mu)
      else:
        # PySCF / libcint spherical harmonics: px, py, pz (+1, -1, 0) for l=1; -l..+l for l != 1
        m_seq = (1, -1, 0) if (l == 1) else range(-l, l + 1)
        for m_val in m_seq:
          bf_meta.append((at_1, s_num, l, int(m_val), l, False))
          bf_scale_list.append(1.0)
          s_vec_list.append(s_mu)

  for at_0 in range(natm):
    bd = b_dicts[at_0]
    nl = max(bd.keys()) if bd else -1
    centers[at_0]['basis'] = [bd.get(l_i, [])[:] for l_i in range(nl + 1)]

  nao = len(bf_meta)
  if (nao == 0):
    raise FormatError('PySCF checkpoint "{0}" contains no AO basis functions'.format(filepath))

  bf_scale = np.asarray(bf_scale_list, dtype=np.float64)
  s_vec = np.asarray(s_vec_list, dtype=np.float64)
  src = SourceInfo(filepath=filepath, format_id='pyscf')
  orb = Orbitals(
    centers=centers,
    bf_meta=bf_meta,
    source=src,
    N_bas=[nao],
    bf_scale=bf_scale,
    normalize_primitives=False,
  )
  return (orb, bf_scale, s_vec)


def _hermitize_dm(m_in, eps=1e-12):
  m_h = 0.5 * (m_in + m_in.conj().T)
  if np.iscomplexobj(m_h) and (not np.any(np.abs(m_h.imag) > eps)):
    return np.ascontiguousarray(m_h.real, dtype=np.float64)
  return m_h


def _check_ao_dim(nao_got, nao_expected, filepath):
  if (nao_got == nao_expected):
    return
  if (nao_got in (2 * nao_expected, 4 * nao_expected)):
    raise FormatError(
      'PySCF checkpoint "{0}" contains {1}-component spinor orbitals (GHF/GKS/DHF), '
      'which are not supported; 1-component real or complex spatial orbitals are required.'
      .format(filepath, nao_got // nao_expected)
    )
  raise FormatError(
    'MO coefficient AO dimension ({0}) does not match basis function count ({1}) in "{2}"'
    .format(nao_got, nao_expected, filepath)
  )


def _unpack_spin_channels(mo_coeff_raw, mo_occ_raw, mo_ene_raw, nao, filepath):
  if isinstance(mo_coeff_raw, (list, tuple)):
    if (len(mo_coeff_raw) != 2):
      raise FormatError(
        'PySCF checkpoint "{0}" stores {1} MO blocks (likely k-point periodic wavefunctions, which are not supported).'
        .format(filepath, len(mo_coeff_raw))
      )
    ca = np.asarray(mo_coeff_raw[0])
    cb = np.asarray(mo_coeff_raw[1])
    if (ca.ndim != 2) or (cb.ndim != 2):
      raise FormatError('Unsupported MO coefficient shape in PySCF checkpoint "{0}"'.format(filepath))
    _check_ao_dim(ca.shape[0], nao, filepath)
    _check_ao_dim(cb.shape[0], nao, filepath)
    is_uhf = True
  else:
    arr = np.asarray(mo_coeff_raw)
    if (arr.ndim == 3):
      if (arr.shape[0] != 2):
        raise FormatError(
          'PySCF checkpoint "{0}" stores {1} MO blocks (likely k-point periodic wavefunctions, which are not supported).'
          .format(filepath, arr.shape[0])
        )
      ca, cb = arr[0], arr[1]
      _check_ao_dim(ca.shape[0], nao, filepath)
      is_uhf = True
    elif (arr.ndim == 2):
      _check_ao_dim(arr.shape[0], nao, filepath)
      ca, cb = arr, None
      is_uhf = False
    else:
      raise FormatError('Unsupported MO coefficient rank ({0}) in "{1}"'.format(arr.ndim, filepath))

  if is_uhf:
    nmo_a, nmo_b = ca.shape[1], cb.shape[1]
    if (mo_occ_raw is None):
      occ_a = np.zeros(nmo_a, dtype=np.float64)
      occ_b = np.zeros(nmo_b, dtype=np.float64)
    elif isinstance(mo_occ_raw, (list, tuple)):
      occ_a = np.asarray(mo_occ_raw[0], dtype=np.float64).reshape(-1)
      occ_b = np.asarray(mo_occ_raw[1], dtype=np.float64).reshape(-1)
    else:
      occ_arr = np.asarray(mo_occ_raw, dtype=np.float64)
      occ_a, occ_b = occ_arr[0].reshape(-1), occ_arr[1].reshape(-1)

    if (mo_ene_raw is None):
      ene_a = np.zeros(nmo_a, dtype=np.float64)
      ene_b = np.zeros(nmo_b, dtype=np.float64)
    elif isinstance(mo_ene_raw, (list, tuple)):
      ene_a = np.asarray(mo_ene_raw[0], dtype=np.float64).reshape(-1)
      ene_b = np.asarray(mo_ene_raw[1], dtype=np.float64).reshape(-1)
    else:
      ene_arr = np.asarray(mo_ene_raw, dtype=np.float64)
      if (ene_arr.ndim == 2) and (ene_arr.shape[0] == 2):
        ene_a, ene_b = ene_arr[0].reshape(-1), ene_arr[1].reshape(-1)
      else:
        ene_a = np.zeros(nmo_a, dtype=np.float64)
        ene_b = np.zeros(nmo_b, dtype=np.float64)
    return (True, ca, cb, occ_a, occ_b, ene_a, ene_b)

  nmo = ca.shape[1]
  occ_0 = np.zeros(nmo, dtype=np.float64) if (mo_occ_raw is None) else np.asarray(mo_occ_raw, dtype=np.float64).reshape(-1)
  ene_0 = np.zeros(nmo, dtype=np.float64) if (mo_ene_raw is None) else np.asarray(mo_ene_raw, dtype=np.float64).reshape(-1)
  return (False, ca, None, occ_0, None, ene_0, None)


def _orbital_types_for_cas(nmo, ncore, ncas):
  if (ncore is None) or (ncas is None):
    return ['?'] * nmo
  nc = max(0, int(ncore))
  na = max(0, int(ncas))
  types = []
  for i in range(nmo):
    if (i < nc):
      types.append('I')
    elif (i < nc + na):
      types.append('2')
    else:
      types.append('S')
  return types


def _build_mo_set_and_dms(orb, bf_scale, s_vec, filepath, sec_dic, is_cas=False):
  nao = len(bf_scale)
  is_uhf, ca_raw, cb_raw, occ_a, occ_b, ene_a, ene_b = _unpack_spin_channels(
    sec_dic['mo_coeff'], sec_dic.get('mo_occ'), sec_dic.get('mo_energy'), nao, filepath
  )

  ncore_raw = sec_dic.get('ncore') if is_cas else None
  ncas_raw = sec_dic.get('ncas') if is_cas else None
  casdm1_raw = sec_dic.get('casdm1') if is_cas else None
  ncas = None if (ncas_raw is None) else int(np.asarray(ncas_raw).reshape(-1)[0])

  if is_uhf:
    if (ncore_raw is not None):
      nc_arr = np.asarray(ncore_raw, dtype=np.int64).reshape(-1)
      ncore_a = int(nc_arr[0])
      ncore_b = int(nc_arr[1]) if (nc_arr.size > 1) else ncore_a
    else:
      ncore_a = ncore_b = None

    cas_a = cas_b = None
    if (casdm1_raw is not None):
      cdm = np.asarray(casdm1_raw)
      if (cdm.ndim == 3) and (cdm.shape[0] == 2):
        cas_a, cas_b = cdm[0], cdm[1]

    if is_cas and (sec_dic.get('mo_occ') is None) and (ncore_a is not None) and (ncas is not None):
      occ_a = np.zeros(ca_raw.shape[1], dtype=np.float64)
      occ_b = np.zeros(cb_raw.shape[1], dtype=np.float64)
      occ_a[:ncore_a] = 1.0
      occ_b[:ncore_b] = 1.0
      if (cas_a is not None):
        occ_a[ncore_a:ncore_a + ncas] = np.real(np.diag(cas_a))
        occ_b[ncore_b:ncore_b + ncas] = np.real(np.diag(cas_b))

    ca_peg = ca_raw.T * s_vec[np.newaxis, :]
    cb_peg = cb_raw.T * s_vec[np.newaxis, :]
    ca_unit = ca_peg / bf_scale[np.newaxis, :]
    cb_unit = cb_peg / bf_scale[np.newaxis, :]

    tp_a = _orbital_types_for_cas(ca_peg.shape[0], ncore_a, ncas)
    tp_b = _orbital_types_for_cas(cb_peg.shape[0], ncore_b, ncas)
    MO_a = [
      {
        'ene': float(ene_a[i]) if (i < ene_a.size) else 0.0,
        'occup': float(occ_a[i]) if (i < occ_a.size) else 0.0,
        'sym': 'a', 'type': tp_a[i],
        'coeff': normalize_coeff_dtype(ca_peg[i], orb.eps),
      }
      for i in range(ca_peg.shape[0])
    ]
    MO_b = [
      {
        'ene': float(ene_b[i]) if (i < ene_b.size) else 0.0,
        'occup': float(occ_b[i]) if (i < occ_b.size) else 0.0,
        'sym': 'a', 'type': tp_b[i],
        'coeff': normalize_coeff_dtype(cb_peg[i], orb.eps),
      }
      for i in range(cb_peg.shape[0])
    ]

    if is_cas and (cas_a is not None) and (ncore_a is not None) and (ncas is not None):
      dm_a = np.dot(ca_unit[:ncore_a].conj().T, ca_unit[:ncore_a])
      ca_act = ca_unit[ncore_a:ncore_a + ncas]
      dm_a = dm_a + np.dot(ca_act.conj().T, np.dot(cas_a, ca_act))
      dm_b = np.dot(cb_unit[:ncore_b].conj().T, cb_unit[:ncore_b])
      cb_act = cb_unit[ncore_b:ncore_b + ncas]
      dm_b = dm_b + np.dot(cb_act.conj().T, np.dot(cas_b, cb_act))
    else:
      dm_a = np.dot(ca_unit.conj().T * occ_a[np.newaxis, :ca_unit.shape[0]], ca_unit)
      dm_b = np.dot(cb_unit.conj().T * occ_b[np.newaxis, :cb_unit.shape[0]], cb_unit)

    dm_tot = _hermitize_dm(dm_a + dm_b, orb.eps)
    dm_spn = _hermitize_dm(dm_a - dm_b, orb.eps)
    if np.allclose(dm_spn, 0.0, atol=1e-10):
      dm_spn = None
    return ({0: [], 'a': MO_a, 'b': MO_b}, dm_tot, dm_spn, (True, ca_unit, cb_unit, occ_a, occ_b))

  # Restricted / ROHF channel
  ncore = None if (ncore_raw is None) else int(np.asarray(ncore_raw).reshape(-1)[0])
  cas_0 = None
  if (casdm1_raw is not None):
    cdm = np.asarray(casdm1_raw)
    if (cdm.ndim == 2):
      cas_0 = cdm
    elif (cdm.ndim == 3) and (cdm.shape[0] == 2):
      cas_0 = cdm[0] + cdm[1]

  if is_cas and (sec_dic.get('mo_occ') is None) and (ncore is not None) and (ncas is not None):
    occ_a = np.zeros(ca_raw.shape[1], dtype=np.float64)
    occ_a[:ncore] = 2.0
    if (cas_0 is not None):
      occ_a[ncore:ncore + ncas] = np.real(np.diag(cas_0))

  c_peg = ca_raw.T * s_vec[np.newaxis, :]
  c_unit = c_peg / bf_scale[np.newaxis, :]
  tp_0 = _orbital_types_for_cas(c_peg.shape[0], ncore, ncas)

  # Detect ROHF (restricted single determinant with exact 2.0, 1.0, 0.0 occupations)
  is_rohf = (
    (not is_cas)
    and np.any(np.isclose(occ_a, 1.0, atol=1e-6))
    and np.all(
      np.isclose(occ_a, 0.0, atol=1e-6)
      | np.isclose(occ_a, 1.0, atol=1e-6)
      | np.isclose(occ_a, 2.0, atol=1e-6)
    )
  )

  if is_rohf:
    oa = np.where(occ_a > 0.5, 1.0, 0.0)
    ob = np.where(occ_a > 1.5, 1.0, 0.0)
    MO_a = []
    MO_b = []
    for i in range(c_peg.shape[0]):
      cf_norm = normalize_coeff_dtype(c_peg[i], orb.eps)
      ei = float(ene_a[i]) if (i < ene_a.size) else 0.0
      MO_a.append({'ene': ei, 'occup': float(oa[i]), 'sym': 'a', 'type': tp_0[i], 'coeff': cf_norm.copy()})
      MO_b.append({'ene': ei, 'occup': float(ob[i]), 'sym': 'a', 'type': tp_0[i], 'coeff': cf_norm.copy()})
    dm_a = np.dot(c_unit.conj().T * oa[np.newaxis, :], c_unit)
    dm_b = np.dot(c_unit.conj().T * ob[np.newaxis, :], c_unit)
    dm_tot = _hermitize_dm(dm_a + dm_b, orb.eps)
    dm_spn = _hermitize_dm(dm_a - dm_b, orb.eps)
    return ({0: [], 'a': MO_a, 'b': MO_b}, dm_tot, dm_spn, (False, c_unit, None, occ_a, None))

  MO_0 = [
    {
      'ene': float(ene_a[i]) if (i < ene_a.size) else 0.0,
      'occup': float(occ_a[i]) if (i < occ_a.size) else 0.0,
      'sym': 'a', 'type': tp_0[i],
      'coeff': normalize_coeff_dtype(c_peg[i], orb.eps),
    }
    for i in range(c_peg.shape[0])
  ]

  if is_cas and (cas_0 is not None) and (ncore is not None) and (ncas is not None):
    dm_0 = 2.0 * np.dot(c_unit[:ncore].conj().T, c_unit[:ncore])
    c_act = c_unit[ncore:ncore + ncas]
    dm_0 = dm_0 + np.dot(c_act.conj().T, np.dot(cas_0, c_act))
    dm_spn = None
    if (casdm1_raw is not None):
      cdm = np.asarray(casdm1_raw)
      if (cdm.ndim == 3) and (cdm.shape[0] == 2):
        dm_spn = _hermitize_dm(np.dot(c_act.conj().T, np.dot(cdm[0] - cdm[1], c_act)), orb.eps)
  else:
    dm_0 = np.dot(c_unit.conj().T * occ_a[np.newaxis, :c_unit.shape[0]], c_unit)
    dm_spn = None

  dm_tot = _hermitize_dm(dm_0, orb.eps)
  if (dm_spn is not None) and np.allclose(dm_spn, 0.0, atol=1e-10):
    dm_spn = None
  return ({0: MO_0, 'a': [], 'b': []}, dm_tot, dm_spn, (False, c_unit, None, occ_a, None))


def _slice_occ_vir_for_td(c_unit, occ, x_mat):
  occ_idx = np.flatnonzero(occ > 0.5)
  vir_idx = np.flatnonzero(occ <= 0.5)
  no_x, nv_x = x_mat.shape
  if (no_x > occ_idx.size) or (nv_x > vir_idx.size):
    return (None, None)
  act_occ = occ_idx[occ_idx.size - no_x:]
  act_vir = vir_idx[:nv_x]
  return (c_unit[act_occ], c_unit[act_vir])


def _extract_tddft_states(td_dic, scf_unit_info, scf_dm_unit, scf_sdm_unit, e_scf, eps):
  if (not isinstance(td_dic, dict)) or ('e' not in td_dic) or ('xy' not in td_dic):
    return ([], {}, {})
  e_exc = np.asarray(td_dic['e'], dtype=np.float64).reshape(-1)
  xy_list = td_dic['xy']
  if (not isinstance(xy_list, (list, tuple))) or (len(xy_list) == 0):
    return ([], {}, {})

  is_uhf, c_a, c_b, occ_a, occ_b = scf_unit_info
  td_states = []
  tdms = {}
  tsdms = {}

  for k, xy_item in enumerate(xy_list):
    if (not isinstance(xy_item, (list, tuple))) or (len(xy_item) != 2):
      continue
    x_part, y_part = xy_item
    omega = float(e_exc[k]) if (k < e_exc.size) else 0.0
    e_state = (float(e_scf) + omega) if (e_scf is not None) else omega

    if is_uhf:
      if (not isinstance(x_part, (list, tuple))) or (len(x_part) != 2):
        continue
      xa = np.asarray(x_part[0])
      xb = np.asarray(x_part[1])
      if (xa.ndim != 2) or (xb.ndim != 2):
        continue
      if isinstance(y_part, (list, tuple)) and (len(y_part) == 2):
        ya_raw, yb_raw = np.asarray(y_part[0]), np.asarray(y_part[1])
        ya = ya_raw if (ya_raw.shape == xa.shape) else None
        yb = yb_raw if (yb_raw.shape == xb.shape) else None
      else:
        ya = yb = None

      co_a, cv_a = _slice_occ_vir_for_td(c_a, occ_a, xa)
      co_b, cv_b = _slice_occ_vir_for_td(c_b, occ_b, xb)
      if (co_a is None) or (co_b is None):
        continue

      # Spin-resolved 1-TDMs (row = hole, col = particle)
      ta = np.dot(co_a.conj().T, np.dot(xa, cv_a))
      if (ya is not None):
        ta = ta + np.dot(cv_a.conj().T, np.dot(ya.T, co_a))
      tb = np.dot(co_b.conj().T, np.dot(xb, cv_b))
      if (yb is not None):
        tb = tb + np.dot(cv_b.conj().T, np.dot(yb.T, co_b))

      # Unrelaxed excited-state difference 1-RDMs per spin channel
      doo_a = -np.dot(xa, xa.conj().T)
      dvv_a = np.dot(xa.conj().T, xa)
      if (ya is not None):
        doo_a = doo_a - np.dot(ya, ya.conj().T)
        dvv_a = dvv_a + np.dot(ya.conj().T, ya)
      ddm_a = np.dot(co_a.conj().T, np.dot(doo_a, co_a)) + np.dot(cv_a.conj().T, np.dot(dvv_a, cv_a))

      doo_b = -np.dot(xb, xb.conj().T)
      dvv_b = np.dot(xb.conj().T, xb)
      if (yb is not None):
        doo_b = doo_b - np.dot(yb, yb.conj().T)
        dvv_b = dvv_b + np.dot(yb.conj().T, yb)
      ddm_b = np.dot(co_b.conj().T, np.dot(doo_b, co_b)) + np.dot(cv_b.conj().T, np.dot(dvv_b, cv_b))

      dm_k = _hermitize_dm(scf_dm_unit + ddm_a + ddm_b, eps)
      base_sdm = scf_sdm_unit if (scf_sdm_unit is not None) else np.zeros_like(scf_dm_unit)
      sdm_k = _hermitize_dm(base_sdm + (ddm_a - ddm_b), eps)
      if np.allclose(sdm_k, 0.0, atol=1e-10):
        sdm_k = None
      tdm_tot = ta + tb
      tsdm_tot = ta - tb
    else:
      x_mat = np.asarray(x_part)
      if (x_mat.ndim != 2):
        continue
      y_raw = np.asarray(y_part)
      y_mat = y_raw if (y_raw.shape == x_mat.shape) else None
      co, cv = _slice_occ_vir_for_td(c_a, occ_a, x_mat)
      if (co is None):
        continue

      # PySCF RHF TDDFT/TDA stores single-spin amplitudes (||X||^2 - ||Y||^2 = 0.5)
      tdm_tot = 2.0 * np.dot(co.conj().T, np.dot(x_mat, cv))
      if (y_mat is not None):
        tdm_tot = tdm_tot + 2.0 * np.dot(cv.conj().T, np.dot(y_mat.T, co))
      tsdm_tot = None

      doo = -2.0 * np.dot(x_mat, x_mat.conj().T)
      dvv = 2.0 * np.dot(x_mat.conj().T, x_mat)
      if (y_mat is not None):
        doo = doo - 2.0 * np.dot(y_mat, y_mat.conj().T)
        dvv = dvv + 2.0 * np.dot(y_mat.conj().T, y_mat)
      ddm = np.dot(co.conj().T, np.dot(doo, co)) + np.dot(cv.conj().T, np.dot(dvv, cv))
      dm_k = _hermitize_dm(scf_dm_unit + ddm, eps)
      sdm_k = None

    idx_state = len(td_states) + 2  # root 1 is ground SCF, excited states start at 2
    lbl = '{0}: TD {1}: {2:.6f}'.format(idx_state, k + 1, e_state)
    td_states.append((idx_state, lbl, dm_k, sdm_k))
    if np.any(np.abs(tdm_tot) > 1e-8):
      tdms[(1, idx_state)] = tdm_tot
    if (tsdm_tot is not None) and np.any(np.abs(tsdm_tot) > 1e-8):
      tsdms[(1, idx_state)] = tsdm_tot

  return (td_states, tdms, tsdms)


class PyscfStateProvider(BaseStateProvider):

  def __init__(self, states=None, tdms=None, tsdms=None, fallback_sdm=None):
    # states: dict root_id (int >= 1) -> (dm_2d, sdm_2d_or_None)
    self._states = dict(states or {})
    self._tdms = dict(tdms or {})
    self._tsdms = dict(tsdms or {})
    self._fallback_sdm = fallback_sdm

  def get_state_matrices(self, density, root, wf='SCF', roots=(),
                         base_MO=None, tp_act=(), sdm_available=False, _ctx=None):
    base_density = normalize_density_label(density)

    if (base_density == 'State'):
      r_id = int(root)
      if (r_id <= 0) or (r_id not in self._states):
        return {'algo': 'non'}
      dm, sdm_mat = self._states[r_id]
      sdm = sdm_mat if (sdm_mat is not None) else False
      return {'algo': 'eigsort', 'dm': dm, 'sdm': sdm, 'ao_basis': True}

    if (base_density == 'Spin'):
      r_id = int(root)
      if (r_id > 0) and (r_id in self._states):
        _, sdm_mat = self._states[r_id]
        if (sdm_mat is not None):
          return {'algo': 'eigsort', 'dm': sdm_mat, 'sdm': False, 'ao_basis': True}
        return {'algo': 'non'}
      if (self._fallback_sdm is not None):
        return {'algo': 'eigsort', 'dm': self._fallback_sdm, 'sdm': False, 'ao_basis': True}
      for _, sdm_mat in self._states.values():
        if (sdm_mat is not None):
          return {'algo': 'eigsort', 'dm': sdm_mat, 'sdm': False, 'ao_basis': True}
      return {'algo': 'non'}

    if (base_density == 'Difference') and isinstance(root, (tuple, list)) and (len(root) == 2):
      r1, r2 = int(root[0]), int(root[1])
      if (r1 in self._states) and (r2 in self._states):
        dm1, sdm1 = self._states[r1]
        dm2, sdm2 = self._states[r2]
        sdm = (sdm2 - sdm1) if ((sdm1 is not None) and (sdm2 is not None)) else False
        return {'algo': 'eigsort', 'dm': (dm2 - dm1), 'sdm': sdm, 'ao_basis': True}
      return {'algo': 'non'}

    if base_density.startswith('Transition') and isinstance(root, (tuple, list)) and (len(root) == 2):
      r1, r2 = int(root[0]), int(root[1])
      transpose = False
      if (r1 > r2):
        r1, r2 = r2, r1
        transpose = True
      pair = (r1, r2)
      fact = 0
      if ('(alpha)' in base_density):
        fact = 1
      elif ('(beta)' in base_density):
        fact = -1
      tdm = self._tdms.get(pair)
      tsdm = self._tsdms.get(pair)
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


def _scalar_float_or_none(val):
  if (val is None):
    return None
  arr = np.asarray(val, dtype=np.float64).reshape(-1)
  if (arr.size > 0) and np.isfinite(arr[0]):
    return float(arr[0])
  return None


def read_pyscf(filepath, target=None):
  if (not os.path.isfile(filepath)):
    raise FileNotFoundError('PySCF checkpoint {0} not found'.format(filepath))

  with h5py.File(filepath, 'r') as h5f:
    if ('mol' not in h5f) or (not isinstance(h5f['mol'], h5py.Dataset)):
      raise FormatError('HDF5 file "{0}" is missing a PySCF "mol" dataset'.format(filepath))
    mol_str = _decode_h5_scalar_str(h5f['mol'][()])
    moldic = _parse_mol_dict_raw(mol_str)
    if (not isinstance(moldic, dict)):
      raise FormatError('Could not parse serialized Mole dictionary in PySCF checkpoint "{0}"'.format(filepath))

    orb, bf_scale, s_vec = _build_pyscf_basis(filepath, moldic)
    scf_dic = _load_chk_section(h5f, 'scf')
    mc_dic = _load_chk_section(h5f, 'mcscf')
    td_dic = _load_chk_section(h5f, 'tddft')
    pdft_dic = _load_chk_section(h5f, 'pdft')

  has_scf = isinstance(scf_dic, dict) and ('mo_coeff' in scf_dic)
  has_mc = isinstance(mc_dic, dict) and ('mo_coeff' in mc_dic)
  if (not has_scf) and (not has_mc):
    raise FormatError(
      'PySCF checkpoint "{0}" contains molecular geometry/basis ("mol") but no orbital data ("scf" or "mcscf").'
      .format(filepath)
    )

  scf_mos = scf_dm = scf_sdm = scf_unit_info = None
  e_scf = None
  if has_scf:
    scf_mos, scf_dm, scf_sdm, scf_unit_info = _build_mo_set_and_dms(
      orb, bf_scale, s_vec, filepath, scf_dic, is_cas=False
    )
    e_scf = _scalar_float_or_none(scf_dic.get('e_tot'))

  mc_mos = mc_dm = mc_sdm = None
  e_mc = None
  if has_mc:
    mc_mos, mc_dm, mc_sdm, _ = _build_mo_set_and_dms(
      orb, bf_scale, s_vec, filepath, mc_dic, is_cas=True
    )
    e_mc = _scalar_float_or_none(mc_dic.get('e_tot'))
    if isinstance(pdft_dic, dict) and ('e_tot' in pdft_dic):
      e_pdft = _scalar_float_or_none(pdft_dic.get('e_tot'))
      if (e_pdft is not None):
        e_mc = e_pdft

  states = {}
  tdms = {}
  tsdms = {}
  have_tdm = None
  tdm_flag = False
  tsdm_flag = False
  select_initial = True

  if has_mc:
    base_MO = mc_mos
    wf_label = 'MCSCF'
    primary_energy = e_mc
    roots = [(0, 'MCSCF MOs')]
    if has_scf:
      s_lbl = '1: SCF: {0:.6f}'.format(e_scf) if (e_scf is not None) else '1: SCF'
      m_lbl = '2: MCSCF: {0:.6f}'.format(e_mc) if (e_mc is not None) else '2: MCSCF'
      roots.extend([(1, s_lbl), (2, m_lbl)])
      states[1] = (scf_dm, scf_sdm)
      states[2] = (mc_dm, mc_sdm)
    else:
      # Expose natural-orbital State entry if casdm1 has non-diagonal correlations
      casdm1_raw = mc_dic.get('casdm1')
      if (casdm1_raw is not None):
        cdm = np.asarray(casdm1_raw)
        if (cdm.ndim == 2) and (not np.allclose(cdm, np.diag(np.diag(cdm)), atol=1e-6)):
          m_lbl = '1: MCSCF: {0:.6f}'.format(e_mc) if (e_mc is not None) else '1: MCSCF'
          roots.append((1, m_lbl))
          states[1] = (mc_dm, mc_sdm)
  else:
    base_MO = scf_mos
    wf_label = 'SCF'
    primary_energy = e_scf
    td_states, tdms, tsdms = _extract_tddft_states(td_dic, scf_unit_info, scf_dm, scf_sdm, e_scf, orb.eps)
    if td_states:
      wf_label = 'TDDFT'
      s_lbl = '1: SCF: {0:.6f}'.format(e_scf) if (e_scf is not None) else '1: SCF'
      roots = [(0, 'SCF MOs'), (1, s_lbl)]
      states[1] = (scf_dm, scf_sdm)
      for r_id, r_lbl, dm_k, sdm_k in td_states:
        roots.append((r_id, r_lbl))
        states[r_id] = (dm_k, sdm_k)
      n_st = len(states)
      have_tdm = np.zeros((n_st, n_st), dtype=bool)
      for r1, r2 in set(tdms.keys()) | set(tsdms.keys()):
        have_tdm[r1 - 1, r2 - 1] = True
        have_tdm[r2 - 1, r1 - 1] = True
      tdm_flag = bool(np.any(have_tdm))
      tsdm_flag = bool(tsdms) and bool(scf_unit_info[0])
    else:
      roots = [(0, 'SCF')]

  fallback_sdm = mc_sdm if has_mc else scf_sdm
  has_sdm = (
    bool(base_MO['b'])
    or (fallback_sdm is not None)
    or any((s_mat is not None) for _, s_mat in states.values())
  )
  provider = (
    PyscfStateProvider(states=states, tdms=tdms, tsdms=tsdms, fallback_sdm=fallback_sdm)
    if (states or tdms or tsdms or (fallback_sdm is not None))
    else None
  )

  grp_name = str(moldic.get('groupname') or '').strip()
  title_parts = ['PySCF', wf_label]
  if grp_name and (grp_name.upper() != 'C1'):
    title_parts.append(grp_name)
  title = ': '.join(title_parts[:2]) + (' ({0})'.format(grp_name) if (len(title_parts) > 2) else '')

  file_info = {'program': 'PySCF'}
  basis_val = moldic.get('basis')
  if isinstance(basis_val, str):
    b_clean = basis_val.strip().strip("'\"")
    if b_clean and (b_clean not in ('{}', 'None')):
      file_info['basis_name'] = b_clean
  elif isinstance(basis_val, dict) and basis_val:
    b_vals = [str(v).strip().strip("'\"") for v in basis_val.values() if isinstance(v, str)]
    b_vals = [v for v in b_vals if v]
    if b_vals:
      uniq_b = list(dict.fromkeys(b_vals))
      file_info['basis_name'] = ', '.join(uniq_b) if (len(uniq_b) <= 4) else '{0} (+{1} more)'.format(uniq_b[0], len(uniq_b) - 1)
  if grp_name:
    file_info['point_group'] = grp_name
  if ('charge' in moldic) and (moldic['charge'] is not None):
    try:
      file_info['charge'] = int(moldic['charge'])
    except Exception:
      pass
  if ('spin' in moldic) and (moldic['spin'] is not None):
    try:
      file_info['multiplicity'] = int(moldic['spin']) + 1
    except Exception:
      pass
  if has_mc and isinstance(mc_dic, dict):
    ncas_v = mc_dic.get('ncas')
    nelecas_v = mc_dic.get('nelecas')
    if (ncas_v is not None) and (nelecas_v is not None):
      try:
        nc_i = int(np.asarray(ncas_v).reshape(-1)[0])
        ne_arr = np.asarray(nelecas_v).reshape(-1)
        ne_i = int(np.sum(ne_arr))
        file_info['active_space'] = 'CAS({0}, {1})'.format(ne_i, nc_i)
      except Exception:
        pass
  fi_details = []
  ecp_val = moldic.get('ecp')
  if ecp_val:
    if isinstance(ecp_val, str):
      e_clean = ecp_val.strip().strip("'\"")
      if e_clean and (e_clean not in ('{}', 'None')):
        fi_details.append(('ECP', e_clean))
    elif isinstance(ecp_val, dict):
      fi_details.append(('ECP', ', '.join('{0}: {1}'.format(k, v) for k, v in list(ecp_val.items())[:4])))
  present_secs = [nm for nm, d in (('scf', scf_dic), ('mcscf', mc_dic), ('pdft', pdft_dic), ('tddft', td_dic)) if isinstance(d, dict)]
  if present_secs:
    fi_details.append(('Checkpoint sections', ', '.join(present_secs)))
  if fi_details:
    file_info['details'] = fi_details
  orb.source.extras['file_info'] = file_info

  orb.irrep = ['a']
  orb.set_wavefunction(
    base_MO=base_MO,
    wf=wf_label,
    title=title,
    energy=primary_energy,
    roots=roots,
    sdm=has_sdm,
    tdm=tdm_flag,
    tsdm=tsdm_flag,
    have_tdm=have_tdm,
    state_provider=provider,
    select_initial=select_initial,
  )
  return orb


PYSCF_READER = ReaderSpec(
  format_id='pyscf',
  display_name='PySCF checkpoint',
  kind='orbitals',
  detect=detect_pyscf,
  read=read_pyscf,
  extensions=('*.chk', '*.h5', '*.hdf5'),
  priority=7,
)
