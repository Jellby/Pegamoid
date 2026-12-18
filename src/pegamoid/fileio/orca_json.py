################################################################################
# ORCA JSON (orca_2json) wavefunction reader for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import re
import json
import numpy as np

from pegamoid.orbitals import (
  Orbitals, SourceInfo, angstrom, maxZ, name_to_Z, _SYMBOL_TO_Z,
  cartesian_m, cartesian_norm_factor,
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


class OrcaJsonStateProvider(BaseStateProvider):

  def __init__(self, ao_overlap):
    self._ao_overlap = ao_overlap

  def get_ao_overlap_blocks(self, _ctx=None):
    if (self._ao_overlap is not None):
      return [self._ao_overlap]
    return None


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
  sample_vecs = [
    np.asarray(m['MOCoefficients'], dtype=np.float64)
    for m in alpha_json
    if (abs(float(m.get('Occupancy', 0.0))) > 1e-3)
  ][:16]
  if (not sample_vecs) and alpha_json:
    sample_vecs = [np.asarray(m['MOCoefficients'], dtype=np.float64) for m in alpha_json[:8]]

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

  provider = None
  if (s_json is not None):
    # Transform S_json into Pegamoid's phase-aligned unit-normalized AO basis (matching S_desym)
    s_aligned = 0.5 * ((phase_vec[:, np.newaxis] * s_json) * phase_vec[np.newaxis, :])
    s_aligned = s_aligned + s_aligned.T
    provider = OrcaJsonStateProvider(s_aligned)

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
  if ('Charge' in mol) and (mol['Charge'] is not None):
    try:
      file_info['charge'] = int(mol['Charge'])
    except Exception:
      pass
  if ('Multiplicity' in mol) and (mol['Multiplicity'] is not None):
    try:
      file_info['multiplicity'] = int(mol['Multiplicity'])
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
  if fi_details:
    file_info['details'] = fi_details
  orb.source.extras['file_info'] = file_info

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
