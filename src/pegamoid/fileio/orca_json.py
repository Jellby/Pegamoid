################################################################################
# ORCA JSON (orca_2json) wavefunction reader for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import re
import math
import json
import numpy as np

from pegamoid.orbitals import (
  Orbitals, SourceInfo, angstrom, maxZ, name_to_Z, _SYMBOL_TO_Z,
  cartesian_m, cartesian_norm_factor, normalize_density_label,
)
from pegamoid.fileio.base import FormatError, BaseStateProvider, ReaderSpec

_EV_PER_HARTREE = 27.211386245988
_ANG_LETTERS = 'spdfghik'
_Z_TO_SYMBOL = {z: (sym[0] + sym[1:].lower()) for sym, z in _SYMBOL_TO_Z.items() if (z > 0)}


def detect_orca_json(filepath, head_bytes):
  if (not head_bytes):
    return False
  s = head_bytes.lstrip()
  if (not s.startswith(b'{')):
    return False
  txt = s.decode('utf-8', errors='replace')
  if ('"Molecule"' in txt) and (('Atoms' in txt) or ('MolecularOrbitals' in txt) or ('CoordinateUnits' in txt)):
    return True
  try:
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
      chunk = f.read(65536)
    return ('"Molecule"' in chunk) and (('"Atoms"' in chunk) or ('"MolecularOrbitals"' in chunk))
  except Exception:
    return False


def _orca_cart_exponents(l):
  return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def _orca_sph_phase(m_val):
  m_abs = abs(int(m_val))
  if (m_abs >= 1) and ((((m_abs - 1) // 2) % 2) == 1):
    return -1.0
  return 1.0


def _orca_sph_m_sequence(l):
  seq = [0]
  for m_abs in range(1, l + 1):
    seq.append(m_abs)
    seq.append(-m_abs)
  return seq


def _parse_cart_label_exponents(label, l):
  if (l == 0):
    return (0, 0, 0)
  tok = label.strip().split()[-1].lower()
  m = re.search(r'[spdfghik]([xyz0-9]+)$', tok)
  if (m is None):
    return None
  tail = m.group(1)
  counts = {'x': 0, 'y': 0, 'z': 0}
  i = 0
  while (i < len(tail)):
    ax = tail[i]
    if (ax not in counts):
      return None
    i += 1
    j = i
    while (j < len(tail)) and tail[j].isdigit():
      j += 1
    pwr = int(tail[i:j]) if (j > i) else 1
    counts[ax] += pwr
    i = j
  if (counts['x'] + counts['y'] + counts['z'] == l):
    return (counts['x'], counts['y'], counts['z'])
  return None


_ORCA_NTO_NAME_RE = re.compile(r'(?:\.nto(?:\.|$)|\.[st]\d+(?:\.|$)|_nto(?:\.|$))', re.IGNORECASE)


class OrcaJsonStateProvider(BaseStateProvider):

  def __init__(self, ao_overlap=None, states=None, tdms=None, tsdms=None, fallback_sdm=None):
    self._ao_overlap = ao_overlap
    self._states = dict(states or {})
    self._tdms = dict(tdms or {})
    self._tsdms = dict(tsdms or {})
    self._fallback_sdm = fallback_sdm

  def get_ao_overlap_blocks(self, _ctx=None):
    if (self._ao_overlap is not None):
      return [self._ao_overlap]
    return None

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


class OrcaNtoStateProvider(BaseStateProvider):
  """State provider for standalone ORCA .nto files (JSON or Molden).

  ORCA writes hole NTOs (occupied subspace) and particle NTOs (virtual subspace)
  from independent eigendecompositions of P_occ and P_vir, so relative signs
  between hole and particle orbitals are not preserved.
  """

  def __init__(self, part_tot, hole_tot, part_a=None, hole_a=None, part_b=None, hole_b=None, ao_overlap=None):
    self._part_tot = list(part_tot)
    self._hole_tot = list(hole_tot)
    self._part_a = list(part_a) if (part_a is not None) else None
    self._hole_a = list(hole_a) if (hole_a is not None) else None
    self._part_b = list(part_b) if (part_b is not None) else None
    self._hole_b = list(hole_b) if (hole_b is not None) else None
    self._ao_overlap = ao_overlap

  def get_ao_overlap_blocks(self, _ctx=None):
    if (self._ao_overlap is not None):
      return [self._ao_overlap]
    return None

  def get_state_matrices(self, density, root, wf='NTO', roots=(),
                         base_MO=None, tp_act=(), sdm_available=False, _ctx=None):
    base_density = normalize_density_label(density)
    if base_density.startswith('Transition'):
      if ('(alpha)' in base_density) and (self._part_a is not None):
        return {'algo': 'direct', 'MO': [], 'MO_a': self._part_a, 'MO_b': self._hole_a}
      if ('(beta)' in base_density) and (self._part_b is not None):
        return {'algo': 'direct', 'MO': [], 'MO_a': self._part_b, 'MO_b': self._hole_b}
      return {'algo': 'direct', 'MO': [], 'MO_a': self._part_tot, 'MO_b': self._hole_tot}
    return {'algo': 'non'}


def _is_unimodal_split(occs, split, tol=2e-5):
  n = len(occs)
  if not (1 <= split < n):
    return False
  for i in range(split - 1):
    if (occs[i] > occs[i + 1] + tol):
      return False
  for i in range(split, n - 1):
    if (occs[i] + tol < occs[i + 1]):
      return False
  return True


def _check_rpa_pair(occs, split):
  n = len(occs)
  if not (1 <= split < n):
    return False
  h0 = occs[split - 1]
  p0 = occs[split]
  if (h0 <= 1e-5) or (p0 <= 1e-5):
    return False
  if (abs(h0 - p0) > max(1e-3, 0.1 * max(h0, p0))):
    return False
  sh = sum(occs[:split])
  sp = sum(occs[split:])
  if (abs(sh - sp) > max(1e-2, 0.1 * max(sh, sp))):
    return False
  return True


def _check_tda_shifted_pair(occs, split, has_name_hint=False):
  # ORCA 6.1.1 writes TDA virtual NTO occupations shifted left by 1:
  # occs[split - 1] = lambda_1 (hole 0), while occs[split] = lambda_2, occs[split + 1] = lambda_3, ...
  n = len(occs)
  if not (1 <= split < n):
    return False
  h0 = occs[split - 1]
  p0 = occs[split]
  if (h0 <= 1e-4):
    return False
  if (split == 1):
    return bool(has_name_hint and (h0 > 0.5) and (p0 < 1e-4))
  if (p0 >= 0.9 * h0) or (h0 - p0 <= 1e-4):
    return False
  n_chk = min(split - 1, n - split)
  if (n_chk < 1):
    return False
  for j in range(1, n_chk + 1):
    hl = occs[split - 1 - j]
    pr = occs[split - 1 + j]
    if (abs(hl - pr) > max(2e-5, 2e-3 * max(hl, pr))):
      return False
  return True


def detect_orca_nto_channels(mo_0, mo_a, mo_b, total_nuc_charge=None, charge=None, multiplicity=None, name_hint=''):
  """Detect ORCA .nto orbital layout and return paired (particle, hole) NTO channels.

  Returns None if the orbitals do not match an ORCA .nto file.
  Otherwise returns a dict with keys:
    'unrestricted': bool
    'part_tot', 'hole_tot': list of MO dicts (sorted descending by NTO weight)
    'part_a', 'hole_a', 'part_b', 'hole_b': per-spin lists (or None if restricted)
    'tda_occ_repaired': bool (True if ORCA 6.1.1 TDA off-by-one virtual occ bug was corrected)
    'n_active_pairs': int
  """
  is_uhf = bool(mo_a and mo_b)
  channels = [('a', mo_a), ('b', mo_b)] if is_uhf else ([('0', mo_0)] if mo_0 else [])
  if (not channels):
    return None

  all_mos = [m for _, ch in channels for m in ch]
  if (not all_mos):
    return None

  # ORCA .nto sets all orbital energies to 0.0 and stores NTO weights in Occupancy
  for m in all_mos:
    if (abs(float(m.get('ene', 0.0))) > 1e-12):
      return None
    occ = float(m.get('occup', 0.0))
    if (occ < -1e-4) or (occ > 1.5):
      return None

  max_occ_all = max(float(m.get('occup', 0.0)) for m in all_mos)
  if (max_occ_all <= 1e-4):
    return None

  has_name_hint = bool(_ORCA_NTO_NAME_RE.search(str(name_hint or '')))

  exp_nocc = {}
  if (total_nuc_charge is not None) and (charge is not None):
    n_elec = int(round(float(total_nuc_charge) - float(charge)))
    if (not is_uhf) and (n_elec >= 2) and ((n_elec % 2) == 0):
      exp_nocc['0'] = n_elec // 2
    elif is_uhf and (multiplicity is not None):
      n_unp = int(multiplicity) - 1
      if ((n_elec + n_unp) >= 0) and (((n_elec + n_unp) % 2) == 0):
        exp_nocc['a'] = (n_elec + n_unp) // 2
        exp_nocc['b'] = (n_elec - n_unp) // 2

  parsed_channels = {}
  total_hole_sum = 0.0
  any_tda_repaired = False
  all_split_one = True

  for ch_key, mos in channels:
    occs = [float(m.get('occup', 0.0)) for m in mos]
    ch_max = max(occs) if occs else 0.0
    if (ch_max <= 1e-6):
      parsed_channels[ch_key] = ([], [])
      continue

    k_max = int(np.argmax(occs))
    cand_splits = []
    if (ch_key in exp_nocc) and (1 <= exp_nocc[ch_key] < len(mos)):
      cand_splits.append(exp_nocc[ch_key])
    for s_try in (k_max + 1, k_max):
      if (1 <= s_try < len(mos)) and (s_try not in cand_splits):
        cand_splits.append(s_try)

    chosen_split = None
    is_tda_shifted = False
    for s_try in cand_splits:
      if (not _is_unimodal_split(occs, s_try)):
        continue
      if _check_rpa_pair(occs, s_try):
        chosen_split = s_try
        is_tda_shifted = False
        break
      if _check_tda_shifted_pair(occs, s_try, has_name_hint=has_name_hint):
        chosen_split = s_try
        is_tda_shifted = True
        break

    if (chosen_split is None):
      return None

    # Guard against normal SCF/NO files (which start high at index 0 and decrease)
    if (chosen_split > 1):
      all_split_one = False
      if (occs[0] >= occs[chosen_split - 1] - 1e-4):
        return None

    total_hole_sum += sum(occs[:chosen_split])
    if is_tda_shifted:
      any_tda_repaired = True

    holes_raw = [
      mos[i] for i in range(chosen_split - 1, -1, -1)
      if (float(np.linalg.norm(mos[i]['coeff'])) > 1e-10)
    ]
    parts_raw = [
      mos[i] for i in range(chosen_split, len(mos))
      if (float(np.linalg.norm(mos[i]['coeff'])) > 1e-10)
    ]
    n_pairs = min(len(holes_raw), len(parts_raw))
    part_list = []
    hole_list = []
    for k in range(n_pairs):
      h_occ = float(holes_raw[k]['occup'])
      p_occ = h_occ if is_tda_shifted else float(parts_raw[k]['occup'])
      hide = (max(abs(h_occ), abs(p_occ)) < 1e-6)
      hole_list.append(dict(holes_raw[k], occup=h_occ, ene=0.0, hide=hide))
      part_list.append(dict(parts_raw[k], occup=p_occ, ene=0.0, hide=hide))
    parsed_channels[ch_key] = (part_list, hole_list)

  if (not (0.5 <= total_hole_sum <= 2.0)):
    return None
  if all_split_one and (not has_name_hint):
    return None

  if is_uhf:
    part_a, hole_a = parsed_channels['a']
    part_b, hole_b = parsed_channels['b']
    merged = []
    for p, h in zip(part_a, hole_a):
      merged.append((max(abs(p['occup']), abs(h['occup'])), p, h))
    for p, h in zip(part_b, hole_b):
      merged.append((max(abs(p['occup']), abs(h['occup'])), p, h))
    merged.sort(key=lambda item: item[0], reverse=True)
    part_tot = [dict(p) for _, p, _ in merged]
    hole_tot = [dict(h) for _, _, h in merged]
    n_active = sum(1 for p, h in zip(part_tot, hole_tot) if (not p.get('hide', False)))
    return {
      'unrestricted': True,
      'part_tot': part_tot,
      'hole_tot': hole_tot,
      'part_a': part_a,
      'hole_a': hole_a,
      'part_b': part_b,
      'hole_b': hole_b,
      'tda_occ_repaired': any_tda_repaired,
      'n_active_pairs': n_active,
    }

  part_0, hole_0 = parsed_channels['0']
  n_active = sum(1 for p, h in zip(part_0, hole_0) if (not p.get('hide', False)))
  return {
    'unrestricted': False,
    'part_tot': part_0,
    'hole_tot': hole_0,
    'part_a': None,
    'hole_a': None,
    'part_b': None,
    'hole_b': None,
    'tda_occ_repaired': any_tda_repaired,
    'n_active_pairs': n_active,
  }


def _extract_orca_tddft_states(td_list, mo_0, mo_a, mo_b):
  """Build unrelaxed excited-state 1-RDMs and 1-TDMs from ORCA JSON TD-DFT block."""
  if (not isinstance(td_list, list)) or (len(td_list) == 0):
    return ([], {}, {}, False)
  if (not mo_0):
    # ORCA 6.1.1 orca_2json currently exports RHF/RKS TD-DFT amplitudes only
    return ([], {}, {}, False)

  C = np.asarray([m['coeff'] for m in mo_0], dtype=np.float64)
  occ = np.asarray([float(m['occup']) for m in mo_0], dtype=np.float64)
  dm_gs = np.dot(C.T * occ[np.newaxis, :], C)
  dm_gs = 0.5 * (dm_gs + dm_gs.T)

  td_states = []
  tdms = {}
  ex_data = []
  any_tda = False
  any_rpa = False

  for k, r in enumerate(td_list):
    if (not isinstance(r, dict)):
      continue
    orb_win = r.get('OrbWin')
    if (not isinstance(orb_win, (list, tuple))) or (len(orb_win) < 4):
      continue
    i0, i1, a0, a1 = (int(orb_win[0]), int(orb_win[1]), int(orb_win[2]), int(orb_win[3]))
    if (i0 < 0) or (i1 < i0) or (a0 < 0) or (a1 < a0) or (i1 >= C.shape[0]) or (a1 >= C.shape[0]):
      continue
    n_occ_w = i1 - i0 + 1
    n_vir_w = a1 - a0 + 1

    tda_str = str(r.get('TDA', '')).strip().upper()
    is_tda = (tda_str in ('ON', 'TRUE', '1')) or (('X' in r) and ('X+Y' not in r))
    if is_tda:
      raw_x = r.get('X')
      if (not isinstance(raw_x, list)) or (not raw_x):
        continue
      if isinstance(raw_x[0], (int, np.integer)):
        raw_x = raw_x[1:]
      x_mat = np.asarray(raw_x, dtype=np.float64)
      y_mat = None
      any_tda = True
    else:
      if ('X+Y' not in r) or ('X-Y' not in r):
        continue
      xpy = np.asarray(r['X+Y'], dtype=np.float64)
      xmy = np.asarray(r['X-Y'], dtype=np.float64)
      if (xpy.shape != xmy.shape):
        continue
      x_mat = 0.5 * (xpy + xmy)
      y_mat = 0.5 * (xpy - xmy)
      any_rpa = True

    if (x_mat.ndim != 2) or (x_mat.shape != (n_occ_w, n_vir_w)):
      continue

    co = C[i0:i1 + 1]
    cv = C[a0:a1 + 1]

    # ORCA RHF/RKS TD-DFT amplitudes are spin-traced normalized: ||X||^2 - ||Y||^2 = 1
    doo = -np.dot(x_mat, x_mat.T)
    dvv = np.dot(x_mat.T, x_mat)
    if (y_mat is not None):
      doo = doo - np.dot(y_mat, y_mat.T)
      dvv = dvv + np.dot(y_mat.T, y_mat)
    ddm = np.dot(co.T, np.dot(doo, co)) + np.dot(cv.T, np.dot(dvv, cv))
    dm_k = dm_gs + ddm
    dm_k = 0.5 * (dm_k + dm_k.T)

    tdm_tot = math.sqrt(2.0) * np.dot(co.T, np.dot(x_mat, cv))
    if (y_mat is not None):
      tdm_tot = tdm_tot + math.sqrt(2.0) * np.dot(cv.T, np.dot(y_mat.T, co))

    omega = float(r.get('Energy', 0.0))
    iroot = int(r.get('IRoot', k + 1))
    idx_state = len(td_states) + 2  # root 1 is ground SCF
    lbl = '{0}: TD {1}: {2:.6f}'.format(idx_state, iroot, omega)
    td_states.append((idx_state, lbl, dm_k, None))
    ex_data.append((idx_state, (i0, i1, a0, a1), co, cv, x_mat, y_mat))
    if np.any(np.abs(tdm_tot) > 1e-8):
      tdms[(1, idx_state)] = tdm_tot

  # Unrelaxed excited-to-excited 1-TDMs (row = hole, col = particle)
  for i_ex in range(len(ex_data)):
    r1, win1, co, cv, x1, y1 = ex_data[i_ex]
    for j_ex in range(i_ex + 1, len(ex_data)):
      r2, win2, _, _, x2, y2 = ex_data[j_ex]
      if (win1 != win2) or (x1.shape != x2.shape):
        continue
      dvv = np.dot(x1.T, x2)
      doo = -np.dot(x2, x1.T)
      if (y1 is not None) and (y2 is not None):
        dvv = dvv + np.dot(y2.T, y1)
        doo = doo - np.dot(y1, y2.T)
      tdm_ij = np.dot(cv.T, np.dot(dvv, cv)) + np.dot(co.T, np.dot(doo, co))
      if np.any(np.abs(tdm_ij) > 1e-8):
        tdms[(r1, r2)] = tdm_ij

  is_tda_only = bool(any_tda and (not any_rpa))
  return (td_states, tdms, dm_gs, is_tda_only)


def _build_orca_orbitals(filepath, raw_centers, atom_shells, use_cart, orb_labels=None, unscale_raw_prims=False):
  centers = []
  for rc in raw_centers:
    c_copy = dict(rc)
    c_copy['cart'] = set()
    c_copy['basis'] = []
    centers.append(c_copy)

  bf_meta = []
  bf_scale_list = []
  phase_list = []
  ao_cursor = 0

  for at_0, shells in enumerate(atom_shells):
    at_1 = at_0 + 1
    b_dict = {}
    for l, exps, coeffs in shells:
      pow_exp = 0.75 + 0.5 * float(l)
      prims = []
      for e_val, c_val in zip(exps, coeffs):
        ef = float(e_val)
        cf = float(c_val)
        if unscale_raw_prims and (ef > 0.0):
          prims.append([ef, cf / (ef ** pow_exp)])
        else:
          prims.append([ef, cf])
      b_dict.setdefault(l, []).append([0, prims])
      s_num = len(b_dict[l])

      is_shell_cart = bool(use_cart) and (l >= 1)
      if is_shell_cart:
        centers[at_0]['cart'].add((l, s_num - 1))
        n_comp = (l + 1) * (l + 2) // 2
        parsed_exps = None
        if (orb_labels is not None) and (ao_cursor + n_comp <= len(orb_labels)):
          cand = [_parse_cart_label_exponents(orb_labels[ao_cursor + k], l) for k in range(n_comp)]
          if all((item is not None) for item in cand) and (len(set(cand)) == n_comp):
            parsed_exps = cand
        exps_seq = parsed_exps if (parsed_exps is not None) else _orca_cart_exponents(l)
        for lx, ly, lz in exps_seq:
          bf_meta.append((at_1, s_num, l, cartesian_m(lx, ly, lz), l, True))
          bf_scale_list.append(cartesian_norm_factor(lx, ly, lz))
          phase_list.append(1.0)
        ao_cursor += n_comp
      else:
        # ORCA pure real solid harmonics: m = 0, +1, -1, +2, -2, ... (including l=1: pz, px, py)
        # with negative phase (-1) on components with |m| in {3, 4} (+1 for |m| = 0, 1, 2, 5)
        m_seq = _orca_sph_m_sequence(l)
        # Cross-check l=1 label ordering if OrbitalLabels happen to specify px, py, pz
        if (l == 1) and (orb_labels is not None) and (ao_cursor + 3 <= len(orb_labels)):
          p_exps = [_parse_cart_label_exponents(orb_labels[ao_cursor + k], 1) for k in range(3)]
          if all((item is not None) for item in p_exps) and (len(set(p_exps)) == 3):
            m_map = {(1, 0, 0): 1, (0, 1, 0): -1, (0, 0, 1): 0}
            m_seq = [m_map[item] for item in p_exps]
        for m_val in m_seq:
          bf_meta.append((at_1, s_num, l, m_val, l, False))
          bf_scale_list.append(1.0)
          phase_list.append(_orca_sph_phase(m_val))
        ao_cursor += len(m_seq)

    nl = max(b_dict.keys()) if b_dict else -1
    centers[at_0]['basis'] = [b_dict.get(l_i, [])[:] for l_i in range(nl + 1)]

  bf_scale = np.asarray(bf_scale_list, dtype=np.float64)
  phase_vec = np.asarray(phase_list, dtype=np.float64)
  src = SourceInfo(filepath=filepath, format_id='orca_json')
  orb = Orbitals(
    centers=centers,
    bf_meta=bf_meta,
    source=src,
    N_bas=[len(bf_meta)],
    bf_scale=bf_scale,
  )
  return (orb, bf_scale, phase_vec)


def _extract_orca_mo_lists(mo_block, hftyp, n_ao, full_mol):
  ene_unit = str(mo_block.get('EnergyUnit', 'Eh')).strip().lower()
  ene_scale = (1.0 / _EV_PER_HARTREE) if ('ev' in ene_unit) else 1.0

  raw_mos = mo_block.get('MOs')
  beta_mos = (
    mo_block.get('BetaMOs')
    or mo_block.get('MOs_beta')
    or mo_block.get('MOsB')
  )
  if (beta_mos is None) and ('MolecularOrbitalsB' in full_mol):
    b_blk = full_mol['MolecularOrbitalsB']
    if isinstance(b_blk, dict):
      beta_mos = b_blk.get('MOs')

  alpha_list = []
  beta_list = []

  if isinstance(raw_mos, dict):
    alpha_list = list(raw_mos.get('alpha') or raw_mos.get('Alpha') or raw_mos.get('mo') or ())
    beta_list = list(raw_mos.get('beta') or raw_mos.get('Beta') or ())
  elif isinstance(raw_mos, list) and raw_mos and isinstance(raw_mos[0], list):
    alpha_list = list(raw_mos[0])
    if (len(raw_mos) > 1):
      beta_list = list(raw_mos[1])
  elif isinstance(raw_mos, list):
    if (beta_mos is not None):
      alpha_list = list(raw_mos)
      beta_list = list(beta_mos)
    elif any(('Spin' in m) or ('Operator' in m) for m in raw_mos if isinstance(m, dict)):
      for m in raw_mos:
        sp = m.get('Spin', m.get('Operator', 0))
        if (str(sp).lower() in ('1', 'b', 'beta', 'down')):
          beta_list.append(m)
        else:
          alpha_list.append(m)
    elif (hftyp.upper() in ('UHF', 'UKS')) and (len(raw_mos) >= 2) and ((len(raw_mos) % 2) == 0):
      half = len(raw_mos) // 2
      e_prev = float(raw_mos[half - 1].get('OrbitalEnergy', 0.0))
      e_next = float(raw_mos[half].get('OrbitalEnergy', 0.0))
      if (half == n_ao) or (e_next < e_prev - 0.01):
        alpha_list = list(raw_mos[:half])
        beta_list = list(raw_mos[half:])
      else:
        alpha_list = list(raw_mos)
    else:
      alpha_list = list(raw_mos)

  return (alpha_list, beta_list, ene_scale)


def read_orca_json(filepath, target=None):
  with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
    data = json.load(f)

  if (not isinstance(data, dict)) or ('Molecule' not in data):
    raise FormatError('JSON file {0} does not contain an ORCA "Molecule" object'.format(filepath))

  mol = data['Molecule']
  atoms_json = mol.get('Atoms')
  if (not atoms_json):
    raise FormatError('No "Atoms" array found in ORCA JSON file {0}'.format(filepath))

  coord_units = str(mol.get('CoordinateUnits', 'Bohr')).strip().lower()
  unit = angstrom if coord_units.startswith('ang') else 1.0
  hftyp = str(mol.get('HFTyp', 'RHF')).strip()

  raw_centers = []
  atom_shells = []
  n_sph = 0
  n_cart = 0

  for idx, at in enumerate(atoms_json):
    z_num = int(at.get('ElementNumber', 0))
    el_lbl = str(at.get('ElementLabel', '')).strip()
    if (z_num <= 0) and el_lbl:
      z_num = name_to_Z(el_lbl)
    z_clamped = min(maxZ, max(0, z_num))
    q_nuc = float(at.get('NuclearCharge', z_clamped))
    sym = el_lbl if el_lbl else _Z_TO_SYMBOL.get(z_clamped, 'X')
    disp = sym if any(ch.isdigit() for ch in sym) else '{0}{1}'.format(sym, idx + 1)
    coords = np.asarray(at['Coords'], dtype=np.float64) * unit
    raw_centers.append({
      'name': disp,
      'Z': z_clamped,
      'charge': q_nuc,
      'xyz': coords,
    })

    shells_this = []
    for sh in (at.get('Basis') or ()):
      sh_str = str(sh['Shell']).strip().lower()
      exps = [float(x) for x in sh['Exponents']]
      coeffs = [float(x) for x in sh['Coefficients']]
      if (sh_str == 'sp') and ('PCoefficients' in sh):
        p_coeffs = [float(x) for x in sh['PCoefficients']]
        shells_this.append((0, exps, coeffs))
        shells_this.append((1, exps, p_coeffs))
        n_sph += 4
        n_cart += 4
      else:
        if (sh_str not in _ANG_LETTERS):
          raise FormatError('Unsupported angular momentum shell "{0}" in ORCA JSON'.format(sh['Shell']))
        l = _ANG_LETTERS.index(sh_str)
        shells_this.append((l, exps, coeffs))
        n_sph += (2 * l + 1)
        n_cart += ((l + 1) * (l + 2) // 2)
    atom_shells.append(shells_this)

  mo_block = mol.get('MolecularOrbitals') or {}
  orb_labels = mo_block.get('OrbitalLabels') or mo_block.get('Orbitallabels')
  s_mat_raw = mol.get('S-Matrix')
  if (s_mat_raw is None) and isinstance(mol.get('1ElIntegrals'), dict):
    s_mat_raw = mol['1ElIntegrals'].get('S') or mol['1ElIntegrals'].get('S-Matrix')

  # Determine AO count from MOs, OrbitalLabels, or S-Matrix
  n_ao = 0
  raw_mos_probe = mo_block.get('MOs')
  if isinstance(raw_mos_probe, list) and raw_mos_probe:
    first_mo = raw_mos_probe[0][0] if isinstance(raw_mos_probe[0], list) else raw_mos_probe[0]
    if isinstance(first_mo, dict) and ('MOCoefficients' in first_mo):
      n_ao = len(first_mo['MOCoefficients'])
  if (n_ao == 0) and orb_labels:
    n_ao = len(orb_labels)
  if (n_ao == 0) and (s_mat_raw is not None):
    n_ao = len(s_mat_raw)
  if (n_ao == 0):
    n_ao = n_sph

  use_cart = (n_ao == n_cart) and (n_cart != n_sph)
  orb, bf_scale, phase_vec = _build_orca_orbitals(
    filepath, raw_centers, atom_shells, use_cart=use_cart,
    orb_labels=orb_labels, unscale_raw_prims=False,
  )
  tot_bas = len(orb.bf_meta)
  if (tot_bas != n_ao):
    raise FormatError('ORCA JSON basis count {0} does not match MO/AO dimension {1}'.format(tot_bas, n_ao))

  alpha_json, beta_json, ene_scale = _extract_orca_mo_lists(mo_block, hftyp, tot_bas, mol)

  # Verify contraction & phase convention against S-Matrix (if present) or MO orthonormality
  s_json = np.asarray(s_mat_raw, dtype=np.float64).reshape((tot_bas, tot_bas)) if (s_mat_raw is not None) else None
  sample_vecs = []
  for m in alpha_json:
    v = np.asarray(m['MOCoefficients'], dtype=np.float64)
    if (abs(float(m.get('Occupancy', 0.0))) > 1e-3) and (float(np.linalg.norm(v)) > 1e-6):
      sample_vecs.append(v)
      if (len(sample_vecs) >= 16):
        break
  if (not sample_vecs) and alpha_json:
    for m in alpha_json:
      v = np.asarray(m['MOCoefficients'], dtype=np.float64)
      if (float(np.linalg.norm(v)) > 1e-6):
        sample_vecs.append(v)
        if (len(sample_vecs) >= 8):
          break

  def _eval_convention_err(orb_c, sc_c, ph_c):
    S_int = orb_c._compute_analytical_overlap()
    if (s_json is not None):
      eff = sc_c * ph_c
      S_pred = (eff[:, np.newaxis] * S_int) * eff[np.newaxis, :]
      return float(np.max(np.abs(S_pred - s_json)))
    if sample_vecs:
      eff = sc_c * ph_c
      C_p = np.asarray(sample_vecs, dtype=np.float64) * eff[np.newaxis, :]
      ovl = np.dot(C_p, np.dot(S_int, C_p.T))
      return float(np.max(np.abs(ovl - np.eye(C_p.shape[0]))))
    return 0.0

  err0 = _eval_convention_err(orb, bf_scale, phase_vec)
  if (err0 > 1e-5):
    best_err = err0
    best_cfg = None
    for unscale in (False, True):
      o_try, sc_try, ph_m34 = _build_orca_orbitals(
        filepath, raw_centers, atom_shells, use_cart=use_cart,
        orb_labels=orb_labels, unscale_raw_prims=unscale,
      )
      ph_m3 = np.array([
        (-1.0 if ((not ic) and (abs(m) >= 3)) else 1.0)
        for (_, _, _, m, _, ic) in o_try.bf_meta
      ], dtype=np.float64)
      ph_none = np.ones(tot_bas, dtype=np.float64)
      for ph_try in (ph_m34, ph_m3, ph_none):
        e_try = _eval_convention_err(o_try, sc_try, ph_try)
        if (e_try < best_err - 1e-7):
          best_err = e_try
          best_cfg = (o_try, sc_try, ph_try)
    if (best_cfg is not None) and ((best_err < 1e-4) or (best_err < 0.1 * err0)):
      orb, bf_scale, phase_vec = best_cfg

  eff_scale = bf_scale * phase_vec
  MO_0 = []
  MO_a = []
  MO_b = []

  def _convert_mo_list(j_list):
    out = []
    for m in j_list:
      cff = np.asarray(m['MOCoefficients'], dtype=np.float64) * eff_scale
      sym_raw = str(m.get('OrbitalSymLabel') or '').strip()
      sym_lbl = re.sub(r'^\d+', '', sym_raw).lower() if sym_raw else 'a'
      if (not sym_lbl):
        sym_lbl = 'a'
      out.append({
        'ene': float(m.get('OrbitalEnergy', 0.0)) * ene_scale,
        'occup': float(m.get('Occupancy', 0.0)),
        'sym': sym_lbl,
        'type': '?',
        'coeff': cff,
      })
    return out

  conv_a = _convert_mo_list(alpha_json)
  conv_b = _convert_mo_list(beta_json)
  if conv_b:
    MO_a = conv_a
    MO_b = conv_b
  elif (hftyp.upper() == 'ROHF') and any((0.5 < o['occup'] < 1.5) for o in conv_a):
    for o in conv_a:
      occ = o['occup']
      MO_a.append(dict(o, occup=(1.0 if (occ > 0.5) else 0.0), coeff=o['coeff'].copy()))
      MO_b.append(dict(o, occup=(1.0 if (occ > 1.5) else 0.0), coeff=o['coeff'].copy()))
  else:
    MO_0 = conv_a

  s_aligned = None
  if (s_json is not None):
    # Transform S_json into Pegamoid's phase-aligned unit-normalized AO basis (matching S_desym)
    s_aligned = 0.5 * ((phase_vec[:, np.newaxis] * s_json) * phase_vec[np.newaxis, :])
    s_aligned = s_aligned + s_aligned.T

  irrep = []
  for o in (MO_0 + MO_a + MO_b):
    if (o['sym'] not in irrep):
      irrep.append(o['sym'])
  orb.irrep = irrep if irrep else ['a']

  file_info = {}
  hdr = data.get('ORCA Header') if isinstance(data.get('ORCA Header'), dict) else {}
  ver = str(hdr.get('Version') or '').strip()
  file_info['program'] = 'ORCA {0}'.format(ver) if ver else 'ORCA'
  if hftyp:
    file_info['method'] = hftyp
  pg = str(mol.get('PointGroup') or '').strip()
  if pg:
    file_info['point_group'] = pg
  chg_val = None
  if ('Charge' in mol) and (mol['Charge'] is not None):
    try:
      chg_val = int(mol['Charge'])
      file_info['charge'] = chg_val
    except Exception:
      pass
  mult_val = None
  if ('Multiplicity' in mol) and (mol['Multiplicity'] is not None):
    try:
      mult_val = int(mol['Multiplicity'])
      file_info['multiplicity'] = mult_val
    except Exception:
      pass
  fi_details = []
  for k_src, k_lbl in (('Date', 'Date'), ('Git', 'Git revision')):
    v_s = str(hdr.get(k_src) or '').strip()
    if v_s:
      fi_details.append((k_lbl, v_s))
  bname = str(mol.get('BaseName') or '').strip()
  if bname:
    fi_details.append(('Base name', bname))

  tot_nuc = sum(float(c.get('charge', c['Z'])) for c in raw_centers)
  name_hint = '{0} {1}'.format(bname, os.path.basename(str(filepath or '')))
  nto_info = detect_orca_nto_channels(
    MO_0, MO_a, MO_b,
    total_nuc_charge=tot_nuc, charge=chg_val, multiplicity=mult_val,
    name_hint=name_hint,
  )

  if (nto_info is not None):
    nto_lbl = 'NTO'
    m_st = re.search(r'\.([st])(\d+)(?:\.|$)', name_hint, re.IGNORECASE)
    if (m_st is not None):
      prefix = 'State' if (m_st.group(1).lower() == 's') else 'Triplet'
      nto_lbl = '{0} {1}'.format(prefix, int(m_st.group(2)))
    file_info['method'] = 'NTO ({0})'.format(hftyp) if hftyp else 'NTO'
    if nto_info['tda_occ_repaired']:
      fi_details.append(('Note', 'Repaired ORCA TDA shifted particle NTO weights'))
    if fi_details:
      file_info['details'] = fi_details
    orb.source.extras['file_info'] = file_info
    provider = OrcaNtoStateProvider(
      part_tot=nto_info['part_tot'],
      hole_tot=nto_info['hole_tot'],
      part_a=nto_info['part_a'],
      hole_a=nto_info['hole_a'],
      part_b=nto_info['part_b'],
      hole_b=nto_info['hole_b'],
      ao_overlap=s_aligned,
    )
    orb.set_wavefunction(
      base_MO={0: [], 'a': nto_info['part_tot'], 'b': nto_info['hole_tot']},
      wf='NTO',
      title=pg,
      roots=[(0, nto_lbl)],
      tdm=True,
      tsdm=bool(nto_info['unrestricted']),
      state_provider=provider,
      nto_only=True,
      nto_phase_consistent=False,
      select_initial=True,
    )
    return orb

  td_states, tdms, dm_gs, is_tda_only = _extract_orca_tddft_states(mol.get('TD-DFT'), MO_0, MO_a, MO_b)
  if td_states:
    states_map = {1: (dm_gs, None)}
    roots_list = [(0, 'SCF'), (1, '1: SCF: 0.000000')]
    for idx_s, lbl_s, dm_k, sdm_k in td_states:
      states_map[idx_s] = (dm_k, sdm_k)
      roots_list.append((idx_s, lbl_s))
    n_roots_tot = len(states_map)
    have_tdm = np.zeros((n_roots_tot, n_roots_tot), dtype=bool)
    for (r1, r2) in tdms:
      if (1 <= r1 <= n_roots_tot) and (1 <= r2 <= n_roots_tot):
        have_tdm[r1 - 1, r2 - 1] = True
        have_tdm[r2 - 1, r1 - 1] = True
    td_method = 'TDA-DFT' if is_tda_only else 'TD-DFT'
    file_info['method'] = '{0} ({1})'.format(td_method, hftyp) if hftyp else td_method
    if fi_details:
      file_info['details'] = fi_details
    orb.source.extras['file_info'] = file_info
    provider = OrcaJsonStateProvider(
      ao_overlap=s_aligned,
      states=states_map,
      tdms=tdms,
    )
    orb.set_wavefunction(
      base_MO={0: MO_0, 'a': MO_a, 'b': MO_b},
      wf=td_method,
      title=pg,
      roots=roots_list,
      sdm=bool(MO_b),
      tdm=bool(tdms),
      have_tdm=(have_tdm if tdms else None),
      state_provider=provider,
      select_initial=True,
    )
    return orb

  if fi_details:
    file_info['details'] = fi_details
  orb.source.extras['file_info'] = file_info
  provider = OrcaJsonStateProvider(ao_overlap=s_aligned) if (s_aligned is not None) else None

  orb.set_wavefunction(
    base_MO={0: MO_0, 'a': MO_a, 'b': MO_b},
    wf=hftyp or 'SCF',
    title=pg,
    sdm=bool(MO_b),
    state_provider=provider,
    select_initial=True,
  )
  return orb


ORCA_JSON_READER = ReaderSpec(
  format_id='orca_json',
  display_name='ORCA JSON',
  kind='orbitals',
  detect=detect_orca_json,
  read=read_orca_json,
  extensions=('*.json',),
  priority=22,
)
