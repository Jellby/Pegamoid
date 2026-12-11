################################################################################
# Molden format reader for Pegamoid (with multi-code dialect normalization)
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import re
import math
import numpy as np

from pegamoid.functions import fortran_float
from pegamoid.orbitals import (
  Orbitals, SourceInfo, angstrom, maxZ, name_to_Z,
  cartesian_m, cartesian_norm_factor,
)
from pegamoid.fileio.base import FormatError, ReaderSpec

_ANG_LABELS = 'spdfgh'

# Molden Cartesian component exponent tuples (lx, ly, lz) for l = 0..5 (s, p, d, f, g, h)
_MOLDEN_CART_EXPONENTS = [
  [(0, 0, 0)],
  [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
  [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
  [
    (3, 0, 0), (0, 3, 0), (0, 0, 3), (1, 2, 0), (2, 1, 0),
    (2, 0, 1), (1, 0, 2), (0, 1, 2), (0, 2, 1), (1, 1, 1),
  ],
  [
    (4, 0, 0), (0, 4, 0), (0, 0, 4), (3, 1, 0), (3, 0, 1),
    (1, 3, 0), (0, 3, 1), (1, 0, 3), (0, 1, 3), (2, 2, 0),
    (2, 0, 2), (0, 2, 2), (2, 1, 1), (1, 2, 1), (1, 1, 2),
  ],
  [(lx, ly, 5 - lx - ly) for lx in range(6) for ly in range(6 - lx)],
]

_MOLDEN_CART_M = [
  [cartesian_m(lx, ly, lz) for lx, ly, lz in comps]
  for comps in _MOLDEN_CART_EXPONENTS
]

_MOLDEN_CART_NORM = [
  [cartesian_norm_factor(lx, ly, lz) for lx, ly, lz in comps]
  for comps in _MOLDEN_CART_EXPONENTS
]

_SECTION_RE = re.compile(r'^\s*\[([^\]]+)\](.*)$')
_MOLDEN_HEADER_RE = re.compile(r'^\s*\[MOLDEN\s+FORMAT\]', re.IGNORECASE | re.MULTILINE)


def detect_molden(filepath, head_bytes):
  if (not head_bytes):
    return False
  txt = head_bytes.decode('ascii', errors='replace')
  return bool(_MOLDEN_HEADER_RE.search(txt))


def _build_molden_basis(raw_centers, atom_shells, cart_flags, unscale_raw_prims=False):
  centers = []
  for rc in raw_centers:
    c_copy = dict(rc)
    c_copy['cart'] = set()
    c_copy['basis'] = []
    centers.append(c_copy)

  bf_meta = []
  bf_scale_list = []

  for n_1, shells in atom_shells:
    if (n_1 < 1) or (n_1 > len(centers)):
      raise FormatError('Basis functions found for unspecified center {0} in Molden file'.format(n_1))
    basis = {}
    for sh_kind, prims in shells:
      if (sh_kind == 'sp'):
        p0 = []
        p1 = []
        for e, c1, c2 in prims:
          if unscale_raw_prims and (e > 0.0):
            p0.append([e, c1 / (e ** 0.75)])
            p1.append([e, c2 / (e ** 1.25)])
          else:
            p0.append([e, c1])
            p1.append([e, c2])
        basis.setdefault(0, []).append([0, p0])
        basis.setdefault(1, []).append([0, p1])
        s0 = len(basis[0])
        s1 = len(basis[1])
        bf_meta.append((n_1, s0, 0, 0, 0, bool(cart_flags[0])))
        bf_scale_list.append(1.0)
        if cart_flags[0]:
          centers[n_1 - 1]['cart'].add((0, s0 - 1))
        if cart_flags[1]:
          centers[n_1 - 1]['cart'].add((1, s1 - 1))
        for m_val, nrm in zip(_MOLDEN_CART_M[1], _MOLDEN_CART_NORM[1]):
          bf_meta.append((n_1, s1, 1, m_val, 1, True))
          bf_scale_list.append(nrm)
      else:
        l = int(sh_kind)
        pow_exp = 0.75 + 0.5 * float(l)
        p_l = []
        for e, c in prims:
          if unscale_raw_prims and (e > 0.0):
            p_l.append([e, c / (e ** pow_exp)])
          else:
            p_l.append([e, c])
        basis.setdefault(l, []).append([0, p_l])
        s_num = len(basis[l])
        if cart_flags[l]:
          centers[n_1 - 1]['cart'].add((l, s_num - 1))
          for m_val, nrm in zip(_MOLDEN_CART_M[l], _MOLDEN_CART_NORM[l]):
            bf_meta.append((n_1, s_num, l, m_val, l, True))
            bf_scale_list.append(nrm)
        else:
          for m_abs in range(l + 1):
            bf_meta.append((n_1, s_num, l, m_abs, l, False))
            bf_scale_list.append(1.0)
            if (m_abs > 0):
              bf_meta.append((n_1, s_num, l, -m_abs, l, False))
              bf_scale_list.append(1.0)
    nl = max(basis.keys()) if basis else -1
    centers[n_1 - 1]['basis'] = [basis.get(i, [])[:] for i in range(nl + 1)]

  return (centers, bf_meta, np.asarray(bf_scale_list, dtype=np.float64))


def _double_fact_odd(k):
  res = 1.0
  for v in range(1, 2 * k, 2):
    res *= float(v)
  return res


def _orthonormality_err_from_S(S_int, eff_scale, raw_cffs):
  if (not raw_cffs) or (S_int.shape[0] == 0):
    return 0.0
  C_peg = np.asarray(raw_cffs, dtype=np.float64) * eff_scale[np.newaxis, :]
  ovl = np.dot(C_peg, np.dot(S_int, C_peg.T))
  return float(np.max(np.abs(ovl - np.eye(C_peg.shape[0]))))


def read_molden(filepath, target=None):
  # Default Molden conventions: 6D, 10F, 15G, 21H unless spherical tags override
  cart = [False, True, True, True, True, True]
  explicit_h_tag = False
  sections = []
  title_lines = []
  program_hint = ''

  with open(filepath, 'r', errors='replace') as f:
    found_header = False
    while True:
      line = f.readline()
      if (line == ''):
        break
      m = _SECTION_RE.match(line)
      if (m is None):
        continue
      sec_name = m.group(1).strip()
      sec_low = sec_name.lower()
      sec_rest = m.group(2).strip()
      pos = f.tell()
      if (sec_low == 'molden format'):
        found_header = True
        continue
      if (not found_header):
        continue
      sections.append((sec_low, sec_rest, pos))
      if (sec_low == '5d') or (sec_low == '5d7f'):
        cart[2] = False
        cart[3] = False
      elif (sec_low == '5d10f'):
        cart[2] = False
        cart[3] = True
      elif (sec_low == '7f'):
        cart[3] = False
      elif (sec_low == '9g'):
        cart[4] = False
        if (not explicit_h_tag):
          cart[5] = False
      elif (sec_low == '15g'):
        cart[4] = True
      elif (sec_low in ('11h', '9g11h')):
        if (sec_low == '9g11h'):
          cart[4] = False
        cart[5] = False
        explicit_h_tag = True
      elif (sec_low == '21h'):
        cart[5] = True
        explicit_h_tag = True

    if (not found_header):
      raise FormatError('Missing [Molden Format] header in {0}'.format(filepath))

    sec_map = {}
    for s_name, s_rest, s_pos in sections:
      if (s_name not in sec_map):
        sec_map[s_name] = (s_rest, s_pos)

    if ('title' in sec_map):
      f.seek(sec_map['title'][1])
      while True:
        ln = f.readline()
        if (ln == '') or _SECTION_RE.match(ln):
          break
        s_ln = ln.strip()
        if s_ln:
          title_lines.append(s_ln)

    if ('program' in sec_map):
      f.seek(sec_map['program'][1])
      while True:
        ln = f.readline()
        if (ln == '') or _SECTION_RE.match(ln):
          break
        if ln.strip():
          program_hint = ln.strip().lower()
          break

    num_atoms = None
    if ('n_atoms' in sec_map):
      f.seek(sec_map['n_atoms'][1])
      while True:
        ln = f.readline()
        if (ln == '') or _SECTION_RE.match(ln):
          break
        if ln.strip():
          num_atoms = int(ln.split()[0])
          break

    raw_centers = []
    if ('atoms' in sec_map):
      atoms_rest, atoms_pos = sec_map['atoms']
      unit = angstrom if re.search(r'Angs', atoms_rest, re.IGNORECASE) else 1.0
      f.seek(atoms_pos)
      count = 0
      while True:
        if (num_atoms is not None) and (count >= num_atoms):
          break
        ln = f.readline()
        if (ln == '') or _SECTION_RE.match(ln):
          break
        toks = ln.split()
        if (not toks):
          continue
        if (len(toks) < 6):
          break
        lbl, _, q_str, x, y, z = toks[0:6]
        q_val = fortran_float(q_str)
        q = min(maxZ, max(0, int(round(q_val))))
        if (q == 0):
          q = min(maxZ, name_to_Z(lbl))
        raw_centers.append({
          'name': lbl, 'Z': q, 'charge': float(q_val),
          'xyz': np.array([fortran_float(x), fortran_float(y), fortran_float(z)], dtype=np.float64) * unit,
        })
        count += 1

    if ('gto' not in sec_map):
      raise FormatError('No [GTO] section found in Molden file {0}'.format(filepath))

    f.seek(sec_map['gto'][1])
    atom_shells = []
    has_h_shells = False
    while True:
      ln = f.readline()
      if (ln == '') or _SECTION_RE.match(ln):
        break
      toks = ln.split()
      if (not toks):
        continue
      try:
        n_atom = int(toks[0])
      except ValueError:
        break
      shells = []
      while True:
        sh_ln = f.readline()
        if (sh_ln == ''):
          break
        if _SECTION_RE.match(sh_ln):
          f.seek(f.tell() - len(sh_ln))
          break
        sh_toks = sh_ln.split()
        if (not sh_toks):
          break
        l_tok = sh_toks[0].lower()
        if (l_tok == 'sp'):
          nprim = int(sh_toks[1])
          prims = []
          for _ in range(nprim):
            p_toks = f.readline().split()
            prims.append((fortran_float(p_toks[0]), fortran_float(p_toks[1]), fortran_float(p_toks[2])))
          shells.append(('sp', prims))
        elif (l_tok in _ANG_LABELS):
          l = _ANG_LABELS.index(l_tok)
          if (l == 5):
            has_h_shells = True
          nprim = int(sh_toks[1])
          prims = []
          for _ in range(nprim):
            p_toks = f.readline().split()
            prims.append((fortran_float(p_toks[0]), fortran_float(p_toks[1])))
          shells.append((l, prims))
        else:
          raise FormatError('Unsupported angular momentum shell "{0}" in Molden [GTO]'.format(sh_toks[0]))
      atom_shells.append((n_atom, shells))

    # Parse [MO] raw records (indexing dynamically so 11H vs 21H can be auto-reconciled)
    raw_mos = []
    max_mo_idx = 0
    if ('mo' in sec_map):
      f.seek(sec_map['mo'][1])
      cur_hdr = None
      cur_pairs = []
      while True:
        ln = f.readline()
        is_eof_or_sec = (ln == '') or bool(_SECTION_RE.match(ln))
        if is_eof_or_sec:
          if (cur_hdr is not None) and cur_pairs:
            raw_mos.append((cur_hdr, cur_pairs))
          break
        s_ln = ln.strip()
        if (not s_ln):
          continue
        if ('=' in s_ln):
          if (cur_hdr is not None) and cur_pairs:
            raw_mos.append((cur_hdr, cur_pairs))
            cur_hdr = None
            cur_pairs = []
          if (cur_hdr is None):
            cur_hdr = {'sym': '?', 'ene': 0.0, 'spn': 'a', 'occ': 0.0}
          k_part, v_part = s_ln.split('=', 1)
          tag = k_part.strip().lower()
          val = v_part.strip()
          if (tag == 'sym'):
            cur_hdr['sym'] = re.sub(r'^\d*', '', val) or '?'
          elif (tag == 'ene'):
            try:
              cur_hdr['ene'] = fortran_float(val)
            except ValueError:
              cur_hdr['ene'] = np.nan
          elif (tag == 'spin'):
            cur_hdr['spn'] = 'b' if (val.lower() == 'beta') else 'a'
          elif (tag == 'occup'):
            cur_hdr['occ'] = fortran_float(val)
        else:
          toks = s_ln.split()
          if (len(toks) >= 2):
            if (cur_hdr is None):
              cur_hdr = {'sym': '?', 'ene': 0.0, 'spn': 'a', 'occ': 0.0}
            idx_1 = int(toks[0])
            if (idx_1 > max_mo_idx):
              max_mo_idx = idx_1
            cur_pairs.append((idx_1, fortran_float(toks[1])))

  title = ' '.join(title_lines)

  # Reconcile implicit 11H vs 21H if h-shells exist without an explicit [11H]/[21H] tag
  centers, bf_meta, bf_scale = _build_molden_basis(raw_centers, atom_shells, cart, unscale_raw_prims=False)
  if has_h_shells and (not explicit_h_tag) and (max_mo_idx > 0) and (len(bf_meta) != max_mo_idx):
    alt_cart = list(cart)
    alt_cart[5] = (not cart[5])
    c_alt, meta_alt, sc_alt = _build_molden_basis(raw_centers, atom_shells, alt_cart, unscale_raw_prims=False)
    if (len(meta_alt) == max_mo_idx):
      cart = alt_cart
      centers, bf_meta, bf_scale = (c_alt, meta_alt, sc_alt)

  tot_bas = len(bf_meta)
  raw_cff_list = []
  for hdr, pairs in raw_mos:
    cff = np.zeros(tot_bas, dtype=np.float64)
    for idx_1, val in pairs:
      if (1 <= idx_1 <= tot_bas):
        cff[idx_1 - 1] = val
    raw_cff_list.append((hdr, cff))

  src = SourceInfo(filepath=filepath, format_id='molden')
  orb = Orbitals(
    centers=centers,
    bf_meta=bf_meta,
    source=src,
    N_bas=[tot_bas],
    bf_scale=bf_scale,
  )

  # Check for ORCA (orca_2mkl), Turbomole (tm2molden), or raw-primitive Molden dialects via analytical MO overlap
  is_orca_hint = ('orca_2mkl' in title.lower()) or ('orca' in program_hint)
  occ_vecs = [
    cff for hdr, cff in raw_cff_list
    if (abs(hdr['occ']) > 1e-3) and (hdr['spn'] == 'a') and (np.linalg.norm(cff) > 1e-6)
  ][:16]
  virt_vecs = [
    cff for hdr, cff in raw_cff_list
    if (abs(hdr['occ']) <= 1e-3) and (hdr['spn'] == 'a') and (np.linalg.norm(cff) > 1e-6)
  ][:8]
  if occ_vecs:
    probe_sets = ([occ_vecs + virt_vecs, occ_vecs] if virt_vecs else [occ_vecs])
  else:
    nz_vecs = [cff for _, cff in raw_cff_list if (np.linalg.norm(cff) > 1e-6)][:16]
    probe_sets = ([nz_vecs] if nz_vecs else [])

  mod_fix = None
  if probe_sets:
    S_std = orb._compute_analytical_overlap()
    err_primary = _orthonormality_err_from_S(S_std, bf_scale, probe_sets[0])
    if is_orca_hint or (err_primary > 5e-4):
      unscale_opts = (True, False) if is_orca_hint else (False, True)
      cached_trials = []
      for unscale in unscale_opts:
        if (not unscale):
          orb_try, meta_try, sc_try, S_try = (orb, bf_meta, bf_scale, S_std)
        else:
          c_try, meta_try, sc_try = _build_molden_basis(raw_centers, atom_shells, cart, unscale_raw_prims=True)
          orb_try = Orbitals(centers=c_try, bf_meta=meta_try, source=src, N_bas=[tot_bas], bf_scale=sc_try)
          S_try = orb_try._compute_analytical_overlap()
        # Candidate AO-coefficient modifiers:
        # - s_none: standard Molden
        # - s_m34:  ORCA real solid harmonic sign (-1 for |m| in {3, 4}, +1 for |m|=0,1,2,5)
        # - s_m3:   sign flip for all spherical |m| >= 3
        # - s_l3:   sign flip for entire spherical shells l >= 3
        # - s_tm:   Turbomole tm2molden Cartesian scaling sqrt((2l-1)!!) for l >= 2
        # - s_ax:   unnormalized off-axial Cartesian scaling (1 / cartesian_norm_factor) for l >= 2
        s_none = np.ones(tot_bas, dtype=np.float64)
        s_m34 = np.array([
          (-1.0 if ((not ic) and (abs(m) >= 1) and ((((abs(m) - 1) // 2) % 2) == 1)) else 1.0)
          for (_, _, _, m, _, ic) in meta_try
        ], dtype=np.float64)
        s_m3 = np.array([(-1.0 if ((not ic) and (abs(m) >= 3)) else 1.0) for (_, _, _, m, _, ic) in meta_try], dtype=np.float64)
        s_l3 = np.array([(-1.0 if ((not ic) and (l >= 3)) else 1.0) for (_, _, l, _, _, ic) in meta_try], dtype=np.float64)
        cand_mods = [s_none, s_m34, s_m3, s_l3]
        if any((ic and (l >= 2)) for (_, _, l, _, _, ic) in meta_try):
          s_tm = np.array([
            (math.sqrt(_double_fact_odd(l)) if (ic and (l >= 2)) else 1.0)
            for (_, _, l, _, _, ic) in meta_try
          ], dtype=np.float64)
          s_ax = np.array([
            ((1.0 / sc_try[idx_b]) if (ic and (l >= 2) and (sc_try[idx_b] > 0.0)) else 1.0)
            for idx_b, (_, _, l, _, _, ic) in enumerate(meta_try)
          ], dtype=np.float64)
          cand_mods.extend([s_tm, s_ax])
        cached_trials.append((orb_try, sc_try, S_try, cand_mods))

      for p_vecs in probe_sets:
        err_base = _orthonormality_err_from_S(S_std, bf_scale, p_vecs)
        if (not is_orca_hint) and (err_base <= 5e-4):
          break
        best_err = err_base
        best_cfg = None
        for orb_try, sc_try, S_try, cand_mods in cached_trials:
          for m_vec in cand_mods:
            err_try = _orthonormality_err_from_S(S_try, sc_try * m_vec, p_vecs)
            if (err_try < best_err - 1e-7):
              best_err = err_try
              best_cfg = (orb_try, sc_try, m_vec)
        if (best_cfg is not None) and ((best_err < 5e-4) or (best_err < 0.1 * err_base)):
          orb, bf_scale, mod_fix = best_cfg
          break

  MO_a = []
  MO_b = []
  eff_scale = (bf_scale * mod_fix) if (mod_fix is not None) else bf_scale
  for hdr, cff in raw_cff_list:
    entry = {
      'ene': hdr['ene'], 'occup': hdr['occ'], 'sym': hdr['sym'],
      'type': '?', 'coeff': eff_scale * cff,
    }
    if (hdr['spn'] == 'b'):
      MO_b.append(entry)
    else:
      MO_a.append(entry)

  irrep = []
  for o in (MO_a + MO_b):
    if (o['sym'] not in irrep):
      irrep.append(o['sym'])
  orb.irrep = irrep
  if MO_b:
    MO_0 = []
  else:
    MO_0 = MO_a
    MO_a = []

  orb.set_wavefunction(
    base_MO={0: MO_0, 'a': MO_a, 'b': MO_b},
    wf='SCF',
    title=title,
    select_initial=True,
  )
  return orb


MOLDEN_READER = ReaderSpec(
  format_id='molden',
  display_name='Molden',
  kind='orbitals',
  detect=detect_molden,
  read=read_molden,
  extensions=('*.molden', '*.molden.input', '*.mld'),
  priority=20,
)
