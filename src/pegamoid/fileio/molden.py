################################################################################
# Molden format reader for Pegamoid (with multi-code dialect normalization)
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import re
import math
import numpy as np

from pegamoid.functions import fortran_float
from pegamoid.orbitals import (
  Orbitals, SourceInfo, angstrom, maxZ, name_to_Z,
  cartesian_m, cartesian_norm_factor, normalize_coeff_dtype,
)
from pegamoid.fileio.base import FormatError, ReaderSpec
from pegamoid.fileio.orca_json import detect_orca_nto_channels, OrcaNtoStateProvider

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
  dt = np.complex128 if any(np.iscomplexobj(v) for v in raw_cffs) else np.float64
  C_peg = np.asarray(raw_cffs, dtype=dt) * eff_scale[np.newaxis, :]
  ovl = np.dot(C_peg, np.dot(S_int, np.conj(C_peg).T))
  return float(np.max(np.abs(ovl - np.eye(C_peg.shape[0]))))


_SYM_RE_IM_SUFFIX_RE = re.compile(r'^(?P<stem>.*?)(?:[._-]|(?<=[A-Za-z0-9])(?=Re$|Im$))?(?P<tag>real|imag|re|im)$', re.IGNORECASE)


def _split_sym_re_im_tag(sym_str):
  s = str(sym_str or '').strip()
  if (not s):
    return (None, None)
  s_low = s.lower()
  if (s_low in ('re', 'real')):
    return ('a', 're')
  if (s_low in ('im', 'imag')):
    return ('a', 'im')
  m = re.match(r'^(?P<stem>.+?)[._-](?P<tag>real|imag|re|im)$', s, flags=re.IGNORECASE)
  if (m is not None):
    tag_low = m.group('tag').lower()
    role = 're' if tag_low.startswith('re') else 'im'
    return (m.group('stem') or 'a', role)
  return (None, None)


def _detect_tagged_sym_pairs(raw_cff_list):
  n = len(raw_cff_list)
  if (n < 2) or ((n % 2) != 0):
    return None
  parsed = [_split_sym_re_im_tag(hdr['sym']) for hdr, _ in raw_cff_list]
  if any((role is None) for _, role in parsed):
    return None
  half = n // 2
  # Pattern 1: first half Re, second half Im
  if all((parsed[i][1] == 're') for i in range(half)) and all((parsed[half + i][1] == 'im') for i in range(half)):
    if all(
      (parsed[i][0].lower() == parsed[half + i][0].lower())
      and (raw_cff_list[i][0]['spn'] == raw_cff_list[half + i][0]['spn'])
      for i in range(half)
    ):
      re_list = [(dict(raw_cff_list[i][0], sym=parsed[i][0]), raw_cff_list[i][1]) for i in range(half)]
      im_list = [(dict(raw_cff_list[half + i][0], sym=parsed[i][0]), raw_cff_list[half + i][1]) for i in range(half)]
      return (re_list, im_list, 'Sym= Re/Im blocks')
  # Pattern 2: alternating (Re, Im) pairs
  if all((parsed[2 * i][1] == 're') and (parsed[2 * i + 1][1] == 'im') for i in range(half)):
    if all(
      (parsed[2 * i][0].lower() == parsed[2 * i + 1][0].lower())
      and (raw_cff_list[2 * i][0]['spn'] == raw_cff_list[2 * i + 1][0]['spn'])
      for i in range(half)
    ):
      re_list = [(dict(raw_cff_list[2 * i][0], sym=parsed[2 * i][0]), raw_cff_list[2 * i][1]) for i in range(half)]
      im_list = [(dict(raw_cff_list[2 * i + 1][0], sym=parsed[2 * i][0]), raw_cff_list[2 * i + 1][1]) for i in range(half)]
      return (re_list, im_list, 'alternating Sym= Re/Im orbitals')
  return None


# Per-line parsing of MO coefficient lines `index real [imag]` (lines with fewer
# than 2 tokens are ignored, an unparsable imaginary part is ignored)
def _parse_mo_coeff_lines_slow(lines):
  idx = []
  vals = []
  has_im = False
  for s_ln in lines:
    toks = s_ln.split()
    if (len(toks) < 2):
      continue
    idx.append(int(toks[0]))
    val_c = fortran_float(toks[1])
    if (len(toks) >= 3):
      try:
        val_im = fortran_float(toks[2])
        if (val_im != 0.0):
          val_c = val_c + 1j * val_im
          has_im = True
      except ValueError:
        pass
    vals.append(val_c)
  return (np.array(idx, dtype=np.int64), np.array(vals, dtype=(np.complex128 if has_im else np.float64)))


_FORTRAN_EXP = str.maketrans('Dd', 'Ee')

# Blocks of (stripped) lines with exactly 2 or exactly 3 tokens each
_MO_BLOCK_RE = {
  ncol: re.compile(r'{0}(?:\n{0})*'.format(r'[ \t]+'.join([r'\S+'] * ncol)))
  for ncol in (2, 3)
}


# Same result as _parse_mo_coeff_lines_slow, vectorized for the regular case
# (every line has exactly 2, or exactly 3, numeric tokens)
def _parse_mo_coeff_lines(lines):
  if (not lines):
    return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))
  text = '\n'.join(lines)
  if ('D' in text) or ('d' in text):
    text = text.translate(_FORTRAN_EXP)
  for ncol in (2, 3):
    if (_MO_BLOCK_RE[ncol].fullmatch(text) is None):
      continue
    toks = text.split()
    try:
      idx = np.array(toks[0::ncol], dtype=np.int64)
      vals = np.array(toks[1::ncol], dtype=np.float64)
      if (ncol == 3):
        im = np.array(toks[2::ncol], dtype=np.float64)
        if np.any(im != 0.0):
          vals = vals + 1j * im
      return (idx, vals)
    except ValueError:
      break
  return _parse_mo_coeff_lines_slow(lines)


def _parse_molden_mo_section(f, pos):
  f.seek(pos)
  raw_mos = []
  max_mo_idx = 0
  cur_hdr = None
  cur_lines = []

  # Returns whether the current orbital had coefficients (and was stored)
  def _flush():
    nonlocal max_mo_idx
    idx, vals = _parse_mo_coeff_lines(cur_lines)
    del cur_lines[:]
    if (idx.size == 0):
      return False
    max_mo_idx = max(max_mo_idx, int(idx.max()))
    raw_mos.append((cur_hdr, (idx, vals)))
    return True

  while True:
    ln = f.readline()
    is_eof_or_sec = (ln == '') or (('[' in ln) and bool(_SECTION_RE.match(ln)))
    if is_eof_or_sec:
      if (cur_hdr is not None):
        _flush()
      break
    s_ln = ln.strip()
    if (not s_ln):
      continue
    if ('=' in s_ln):
      if (cur_hdr is not None) and cur_lines and _flush():
        cur_hdr = None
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
      # A default header is harmless if these lines turn out to have no coefficients
      if (cur_hdr is None):
        cur_hdr = {'sym': '?', 'ene': 0.0, 'spn': 'a', 'occ': 0.0}
      cur_lines.append(s_ln)
  return (raw_mos, max_mo_idx)


def _pairs_to_cff_list(raw_mos, tot_bas):
  out = []
  for hdr, (idx, vals) in raw_mos:
    cff = np.zeros(tot_bas, dtype=vals.dtype)
    ok = (idx >= 1) & (idx <= tot_bas)
    cff[idx[ok] - 1] = vals[ok]
    out.append((dict(hdr), cff))
  return out


def _resolve_molden_dialect(orb, raw_centers, atom_shells, cart, bf_meta, bf_scale, src, title, program_hint, probe_cff_list):
  tot_bas = len(bf_meta)
  is_orca_hint = ('orca_2mkl' in title.lower()) or ('orca' in program_hint)
  occ_vecs = [
    cff for hdr, cff in probe_cff_list
    if (abs(hdr['occ']) > 1e-3) and (hdr['spn'] == 'a') and (np.linalg.norm(cff) > 1e-6)
  ][:16]
  virt_vecs = [
    cff for hdr, cff in probe_cff_list
    if (abs(hdr['occ']) <= 1e-3) and (hdr['spn'] == 'a') and (np.linalg.norm(cff) > 1e-6)
  ][:8]
  if occ_vecs:
    probe_sets = ([occ_vecs + virt_vecs, occ_vecs] if virt_vecs else [occ_vecs])
  else:
    nz_vecs = [cff for _, cff in probe_cff_list if (np.linalg.norm(cff) > 1e-6)][:16]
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
        if (best_cfg is not None) and ((best_err < 5e-4) or (is_orca_hint and (best_err < 0.1 * err_base))):
          orb, bf_scale, mod_fix = best_cfg
          break
  eff_scale = (bf_scale * mod_fix) if (mod_fix is not None) else bf_scale
  return (orb, eff_scale)


def _build_mo_channels(cff_list, eff_scale, eps):
  mo_a = []
  mo_b = []
  for hdr, cff in cff_list:
    entry = {
      'ene': hdr['ene'], 'occup': hdr['occ'], 'sym': hdr['sym'],
      'type': '?', 'coeff': normalize_coeff_dtype(eff_scale * cff, eps),
    }
    if (hdr['spn'] == 'b'):
      mo_b.append(entry)
    else:
      mo_a.append(entry)
  irrep = []
  for o in (mo_a + mo_b):
    if (o['sym'] not in irrep):
      irrep.append(o['sym'])
  if mo_b:
    return ({0: [], 'a': mo_a, 'b': mo_b}, irrep)
  return ({0: mo_a, 'a': [], 'b': []}, irrep)


def apply_single_molden_re_im_pairing(orb, accept=True):
  cand = orb.source.extras.pop('molden_re_im_candidate', None)
  if (cand is None):
    return orb
  chosen = cand['paired'] if accept else cand['unpaired']
  irrep = []
  for o in (chosen[0] + chosen['a'] + chosen['b']):
    if (o['sym'] not in irrep):
      irrep.append(o['sym'])
  orb.irrep = irrep
  orb.set_wavefunction(
    base_MO=chosen,
    wf='SCF',
    title=orb.title,
    select_initial=True,
  )
  return orb


def reconcile_paired_molden_orbitals(orb_re, orb_im):
  raw_re = orb_re.source.extras.get('molden_raw_data')
  raw_im = orb_im.source.extras.get('molden_raw_data')
  if (raw_re is None) or (raw_im is None):
    return None
  cffs_re = raw_re['raw_cffs']
  cffs_im = raw_im['raw_cffs']
  if (len(cffs_re) != len(cffs_im)):
    return None
  comb_list = []
  for (h_re, c_re), (h_im, c_im) in zip(cffs_re, cffs_im):
    hdr = dict(h_re)
    if (abs(hdr['occ']) <= orb_re.eps) and (abs(h_im['occ']) > orb_re.eps):
      hdr['occ'] = h_im['occ']
    comb_list.append((hdr, c_re + 1j * c_im))

  tot_bas = len(raw_re['bf_meta'])
  re_fi = orb_re.source.extras.get('file_info')
  extras_p = {'paired_im_filepath': orb_im.file}
  if re_fi:
    extras_p['file_info'] = dict(re_fi)
  src = SourceInfo(
    filepath=orb_re.file,
    format_id='molden',
    extras=extras_p,
  )
  base_orb = Orbitals(
    centers=raw_re['centers'],
    bf_meta=raw_re['bf_meta'],
    source=src,
    N_bas=[tot_bas],
    bf_scale=raw_re['bf_scale'],
  )
  orb_out, eff_scale = _resolve_molden_dialect(
    base_orb, raw_re['raw_centers'], raw_re['atom_shells'], raw_re['cart'],
    raw_re['bf_meta'], raw_re['bf_scale'], src, raw_re['title'], raw_re['program_hint'],
    comb_list,
  )
  base_mo, irrep = _build_mo_channels(comb_list, eff_scale, orb_out.eps)
  orb_out.irrep = irrep
  from pegamoid.fileio.paired import _clean_paired_title
  orb_out.set_wavefunction(
    base_MO=base_mo,
    wf='SCF',
    title=_clean_paired_title(raw_re['title']),
    select_initial=True,
  )
  return orb_out


def _detect_signed_molden_ntos(base_mo, name_hint=''):
  """Detect Q-Chem libwfa (signed Ene=, Occup=1/0) or TheoDORE/WFA (signed Occup= -λ/+λ) NTO Molden files.

  Returns a dict compatible with OrcaNtoStateProvider (with 'phase_consistent': True),
  or None if the orbitals do not match a paired NTO layout.
  """
  hint_low = str(name_hint or '').lower()
  if ('_ndo' in hint_low) or re.search(r'(?:^|[._-])ndo(?:[._-]|$)', hint_low):
    return None

  is_uhf = bool(base_mo.get('a') and base_mo.get('b'))
  channels = [('a', base_mo['a']), ('b', base_mo['b'])] if is_uhf else ([('0', base_mo[0])] if base_mo.get(0) else [])
  if (not channels):
    return None

  def _pair_signed_values(mos, vals):
    """Pair equal-and-opposite signed values (-λ hole, +λ particle) in a channel.
    Supports mirrored halves [-λ_N..-λ_1, +λ_1..+λ_N], parallel halves [-λ_1..-λ_N, +λ_1..+λ_N],
    and interleaved pairs [-λ_1, +λ_1, -λ_2, +λ_2, ...].
    """
    n = len(mos)
    if (n < 2) or ((n % 2) != 0):
      return None
    half = n // 2
    tol_abs = 5e-5
    tol_rel = 2e-3

    def _close_opp(a, b):
      return abs(a + b) <= max(tol_abs, tol_rel * max(abs(a), abs(b)))

    # Pattern 1: mirrored halves (holes [-λ_N..-λ_1] in 0..half-1, particles [+λ_1..+λ_N] in half..2*half-1)
    if all((vals[i] < -1e-7) for i in range(half)) and all((vals[half + i] > 1e-7) for i in range(half)):
      if all(_close_opp(vals[half - 1 - k], vals[half + k]) for k in range(half)):
        pairs = [(mos[half - 1 - k], mos[half + k], abs(vals[half - 1 - k]), abs(vals[half + k])) for k in range(half)]
        return pairs
      # Pattern 2: parallel halves (holes [-λ_1..-λ_N] in 0..half-1, particles [+λ_1..+λ_N] in half..2*half-1)
      if all(_close_opp(vals[k], vals[half + k]) for k in range(half)):
        pairs = [(mos[k], mos[half + k], abs(vals[k]), abs(vals[half + k])) for k in range(half)]
        return pairs

    # Pattern 3: interleaved pairs (-λ_k, +λ_k) or (+λ_k, -λ_k)
    pairs = []
    ok = True
    for k in range(half):
      v0, v1 = vals[2 * k], vals[2 * k + 1]
      if (v0 < -1e-7) and (v1 > 1e-7) and _close_opp(v0, v1):
        pairs.append((mos[2 * k], mos[2 * k + 1], abs(v0), abs(v1)))
      elif (v0 > 1e-7) and (v1 < -1e-7) and _close_opp(v0, v1):
        pairs.append((mos[2 * k + 1], mos[2 * k], abs(v1), abs(v0)))
      else:
        ok = False
        break
    if ok and pairs:
      return pairs
    return None

  # Convention 1: signed Occup= (-λ hole, +λ particle) — TheoDORE / OpenMolcas WFA / Multiwfn
  has_neg_occ = any((float(m['occup']) < -1e-6) for _, ch in channels for m in ch)
  if has_neg_occ:
    parsed = {}
    tot_w = 0.0
    valid = True
    for ch_key, mos in channels:
      nz_mos = [m for m in mos if (abs(float(m['occup'])) > 1e-7)]
      if (not nz_mos):
        parsed[ch_key] = ([], [])
        continue
      occs = [float(m['occup']) for m in nz_mos]
      if any((abs(v) > 1.5) for v in occs):
        valid = False
        break
      pairs = _pair_signed_values(nz_mos, occs)
      if (pairs is None):
        valid = False
        break
      pairs.sort(key=lambda it: max(it[2], it[3]), reverse=True)
      part_l = [dict(p, occup=pw, ene=0.0, hide=(max(hw, pw) < 1e-6)) for _, p, hw, pw in pairs]
      hole_l = [dict(h, occup=hw, ene=0.0, hide=(max(hw, pw) < 1e-6)) for h, _, hw, pw in pairs]
      tot_w += sum(hw for _, _, hw, _ in pairs)
      parsed[ch_key] = (part_l, hole_l)
    if valid and (0.3 <= tot_w <= 2.5):
      return _finalize_molden_nto_channels(parsed, is_uhf, style='signed_occup')

  # Convention 2: Q-Chem libwfa Molden NTO — signed Ene= (-λ hole with Occup=1, +λ particle with Occup=0)
  parsed = {}
  tot_w = 0.0
  valid = True
  for ch_key, mos in channels:
    n = len(mos)
    if (n < 2) or ((n % 2) != 0):
      valid = False
      break
    half = n // 2
    enes = [float(m['ene']) for m in mos]
    occs = [float(m['occup']) for m in mos]
    # Check Occup=1 on holes (0..half-1) and Occup=0 on particles (half..2*half-1),
    # and mirrored antisymmetric Ene= (-λ_N..-λ_1, +λ_1..+λ_N)
    if not (all((abs(occs[i] - 1.0) < 1e-4) for i in range(half))
            and all((abs(occs[half + i]) < 1e-4) for i in range(half))):
      valid = False
      break
    if any((abs(v) > 1.5) for v in enes):
      valid = False
      break
    # Require hole energies non-increasing (increasing magnitude) and particle energies non-increasing
    tol = 2e-5
    if (half > 1):
      if any((enes[i] < enes[i + 1] - tol) for i in range(half - 1)):
        valid = False
        break
      if any((enes[half + i] < enes[half + i + 1] - tol) for i in range(half - 1)):
        valid = False
        break
    pairs = _pair_signed_values(mos, enes)
    if (pairs is None):
      valid = False
      break
    pairs.sort(key=lambda it: max(it[2], it[3]), reverse=True)
    part_l = [dict(p, occup=pw, ene=0.0, hide=(max(hw, pw) < 1e-6)) for _, p, hw, pw in pairs]
    hole_l = [dict(h, occup=hw, ene=0.0, hide=(max(hw, pw) < 1e-6)) for h, _, hw, pw in pairs]
    tot_w += sum(hw for _, _, hw, _ in pairs)
    parsed[ch_key] = (part_l, hole_l)

  if valid and (0.3 <= tot_w <= 2.5):
    return _finalize_molden_nto_channels(parsed, is_uhf, style='qchem_libwfa')

  return None


def _finalize_molden_nto_channels(parsed, is_uhf, style=''):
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
      'phase_consistent': True,
      'style': style,
    }
  part_0, hole_0 = parsed['0']
  return {
    'unrestricted': False,
    'part_tot': part_0,
    'hole_tot': hole_0,
    'part_a': None,
    'hole_a': None,
    'part_b': None,
    'hole_b': None,
    'phase_consistent': True,
    'style': style,
  }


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
      m = _SECTION_RE.match(line) if ('[' in line) else None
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

    # Parse [MO] section(s) (indexing dynamically so 11H vs 21H can be auto-reconciled)
    mo_sec_entries = [
      (s_name, s_pos) for s_name, _, s_pos in sections
      if (s_name in ('mo', 'mo_re', 'mo_real', 'mo_im', 'mo_imag'))
    ]
    parsed_mo_sections = []
    max_mo_idx = 0
    for s_name, s_pos in mo_sec_entries:
      sec_mos, sec_max_idx = _parse_molden_mo_section(f, s_pos)
      if (sec_max_idx > max_mo_idx):
        max_mo_idx = sec_max_idx
      if sec_mos:
        parsed_mo_sections.append((s_name, sec_mos))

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
  candidate_re_im = None
  if (len(parsed_mo_sections) == 2) and (len(parsed_mo_sections[0][1]) == len(parsed_mo_sections[1][1])):
    s0_name, mos0 = parsed_mo_sections[0]
    s1_name, mos1 = parsed_mo_sections[1]
    cff0 = _pairs_to_cff_list(mos0, tot_bas)
    cff1 = _pairs_to_cff_list(mos1, tot_bas)
    if (s1_name in ('mo_im', 'mo_imag')) or (s0_name in ('mo_re', 'mo_real') and s1_name in ('mo_im', 'mo_imag')):
      raw_cff_list = [(dict(h0), c0 + 1j * c1) for (h0, c0), (_, c1) in zip(cff0, cff1)]
    else:
      raw_cff_list = cff0
      comb_list = [(dict(h0), c0 + 1j * c1) for (h0, c0), (_, c1) in zip(cff0, cff1)]
      candidate_re_im = ('two [MO] sections', comb_list, cff0 + cff1)
  else:
    all_raw_mos = [item for _, sec_mos in parsed_mo_sections for item in sec_mos]
    raw_cff_list = _pairs_to_cff_list(all_raw_mos, tot_bas)
    if raw_cff_list and (not any(np.iscomplexobj(c) for _, c in raw_cff_list)):
      tagged = _detect_tagged_sym_pairs(raw_cff_list)
      if (tagged is not None):
        re_list, im_list, desc = tagged
        comb_list = [(dict(hr), cr + 1j * ci) for (hr, cr), (_, ci) in zip(re_list, im_list)]
        candidate_re_im = (desc, comb_list, raw_cff_list)

  probe_cffs = candidate_re_im[1] if (candidate_re_im is not None) else raw_cff_list
  molden_fi = {}
  hint_txt = (program_hint + ' ' + title).lower()
  if ('orca_2mkl' in hint_txt):
    molden_fi['program'] = 'ORCA (orca_2mkl)'
  elif ('orca' in program_hint):
    molden_fi['program'] = 'ORCA'
  elif ('molcas' in hint_txt):
    molden_fi['program'] = 'OpenMolcas'
  elif ('pyscf' in hint_txt):
    molden_fi['program'] = 'PySCF'
  elif ('psi4' in hint_txt):
    molden_fi['program'] = 'Psi4'
  elif ('turbomole' in hint_txt) or ('tm2molden' in hint_txt):
    molden_fi['program'] = 'Turbomole'
  elif ('molpro' in hint_txt):
    molden_fi['program'] = 'Molpro'
  elif ('q-chem' in hint_txt) or ('qchem' in hint_txt):
    molden_fi['program'] = 'Q-Chem'
  elif ('veloxchem' in hint_txt):
    molden_fi['program'] = 'VeloxChem'
  elif ('terachem' in hint_txt):
    molden_fi['program'] = 'TeraChem'
  elif ('bagel' in hint_txt):
    molden_fi['program'] = 'BAGEL'
  elif ('dalton' in hint_txt):
    molden_fi['program'] = 'Dalton'
  elif ('gamess' in hint_txt):
    molden_fi['program'] = 'GAMESS'
  elif ('nwchem' in hint_txt):
    molden_fi['program'] = 'NWChem'
  elif program_hint:
    molden_fi['program'] = program_hint

  src = SourceInfo(filepath=filepath, format_id='molden', extras=({'file_info': molden_fi} if molden_fi else {}))
  orb = Orbitals(
    centers=centers,
    bf_meta=bf_meta,
    source=src,
    N_bas=[tot_bas],
    bf_scale=bf_scale,
  )
  orb, eff_scale = _resolve_molden_dialect(
    orb, raw_centers, atom_shells, cart, bf_meta, bf_scale,
    src, title, program_hint, probe_cffs,
  )

  if (not any(np.iscomplexobj(c) for _, c in raw_cff_list)) and (candidate_re_im is None):
    orb.source.extras['molden_raw_data'] = {
      'raw_centers': raw_centers,
      'atom_shells': atom_shells,
      'cart': list(cart),
      'centers': centers,
      'bf_meta': bf_meta,
      'bf_scale': bf_scale,
      'title': title,
      'program_hint': program_hint,
      'raw_cffs': raw_cff_list,
    }

  if (candidate_re_im is not None):
    desc, comb_list, unp_list = candidate_re_im
    paired_mo, _ = _build_mo_channels(comb_list, eff_scale, orb.eps)
    unpaired_mo, _ = _build_mo_channels(unp_list, eff_scale, orb.eps)
    orb.source.extras['molden_re_im_candidate'] = {
      'description': desc,
      'paired': paired_mo,
      'unpaired': unpaired_mo,
    }

  base_mo, irrep = _build_mo_channels(raw_cff_list, eff_scale, orb.eps)
  orb.irrep = irrep

  if (candidate_re_im is None):
    fname_base = os.path.basename(str(filepath or ''))
    signed_nto = _detect_signed_molden_ntos(base_mo, name_hint='{0} {1}'.format(title, fname_base))
    if (signed_nto is not None):
      nto_lbl = 'NTO'
      m_st = re.search(r'(?:^|[._-])([st])[_-]?(\d+)(?:[._-]|$)', fname_base, re.IGNORECASE)
      if (m_st is not None):
        prefix = 'Singlet' if (m_st.group(1).lower() == 's') else 'Triplet'
        nto_lbl = '{0} {1}'.format(prefix, int(m_st.group(2)))
      molden_fi['method'] = 'NTO'
      if (signed_nto.get('style') == 'qchem_libwfa') and ('program' not in molden_fi):
        molden_fi['program'] = 'Q-Chem (libwfa)'
      orb.source.extras['file_info'] = molden_fi
      provider = OrcaNtoStateProvider(
        part_tot=signed_nto['part_tot'],
        hole_tot=signed_nto['hole_tot'],
        part_a=signed_nto['part_a'],
        hole_a=signed_nto['hole_a'],
        part_b=signed_nto['part_b'],
        hole_b=signed_nto['hole_b'],
      )
      orb.set_wavefunction(
        base_MO={0: [], 'a': signed_nto['part_tot'], 'b': signed_nto['hole_tot']},
        wf='NTO',
        title=title,
        roots=[(0, nto_lbl)],
        tdm=True,
        tsdm=bool(signed_nto['unrestricted']),
        state_provider=provider,
        nto_only=True,
        nto_phase_consistent=True,
        select_initial=True,
      )
      return orb

  if (candidate_re_im is None) and (('orca' in hint_txt) or ('nto' in os.path.basename(str(filepath or '')).lower())):
    fname_base = os.path.basename(str(filepath or ''))
    nto_info = detect_orca_nto_channels(
      base_mo[0], base_mo['a'], base_mo['b'],
      name_hint='{0} {1}'.format(title, fname_base),
    )
    if (nto_info is not None):
      nto_lbl = 'NTO'
      m_st = re.search(r'(?:[._])([st])(\d+)(?:[._]|$)', fname_base, re.IGNORECASE)
      if (m_st is not None):
        prefix = 'State' if (m_st.group(1).lower() == 's') else 'Triplet'
        nto_lbl = '{0} {1}'.format(prefix, int(m_st.group(2)))
      molden_fi['method'] = 'NTO'
      if nto_info['tda_occ_repaired']:
        molden_fi.setdefault('details', []).append(('Note', 'Repaired ORCA TDA shifted particle NTO weights'))
      orb.source.extras['file_info'] = molden_fi
      provider = OrcaNtoStateProvider(
        part_tot=nto_info['part_tot'],
        hole_tot=nto_info['hole_tot'],
        part_a=nto_info['part_a'],
        hole_a=nto_info['hole_a'],
        part_b=nto_info['part_b'],
        hole_b=nto_info['hole_b'],
      )
      orb.set_wavefunction(
        base_MO={0: [], 'a': nto_info['part_tot'], 'b': nto_info['hole_tot']},
        wf='NTO',
        title=title,
        roots=[(0, nto_lbl)],
        tdm=True,
        tsdm=bool(nto_info['unrestricted']),
        state_provider=provider,
        nto_only=True,
        nto_phase_consistent=False,
        select_initial=True,
      )
      return orb

  orb.set_wavefunction(
    base_MO=base_mo,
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
