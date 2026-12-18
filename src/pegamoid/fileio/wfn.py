################################################################################
# AIMPAC (.wfn) and AIMAll (.wfx) wavefunction readers for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import re
import math
import numpy as np

from pegamoid.functions import fortran_float
from pegamoid.orbitals import (
  Orbitals, SourceInfo, maxZ, name_to_Z, _SYMBOL_TO_Z,
  cartesian_m, cartesian_norm_factor,
)
from pegamoid.fileio.base import FormatError, ReaderSpec, parse_float_text_fast

_Z_TO_SYMBOL = {z: (sym[0] + sym[1:].lower()) for sym, z in _SYMBOL_TO_Z.items() if (z > 0)}

# Standard WFN / WFX Cartesian primitive type assignments 1..56 (s, p, d, f, g, h)
_WFN_PRIM_EXPONENTS = (
  [(0, 0, 0)]
  + [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
  + [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
  + [
    (3, 0, 0), (0, 3, 0), (0, 0, 3), (2, 1, 0), (2, 0, 1),
    (0, 2, 1), (1, 2, 0), (1, 0, 2), (0, 1, 2), (1, 1, 1),
  ]
  + [
    (4, 0, 0), (0, 4, 0), (0, 0, 4), (3, 1, 0), (3, 0, 1),
    (1, 3, 0), (0, 3, 1), (1, 0, 3), (0, 1, 3), (2, 2, 0),
    (2, 0, 2), (0, 2, 2), (2, 1, 1), (1, 2, 1), (1, 1, 2),
  ]
  + [(lx, ly, 5 - lx - ly) for lx in range(6) for ly in range(6 - lx)]
)

_WFN_GAUSS_RE = re.compile(
  r'(?:GAUSSIAN|GTO)\s+(\d+)\s+MOL\s+ORBITALS\s+(\d+)\s+PRIMITIVES\s+(\d+)\s+NUCLEI',
  re.IGNORECASE,
)
_WFN_NUC_RE = re.compile(
  r'^\s*([A-Za-z]+\d*|\S+)\s+\d*\s*\(\s*CENTR[E]?\s+\d+\s*\)\s*'
  r'([-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?)\s+'
  r'([-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?)\s+'
  r'([-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?)\s+'
  r'CHARGE\s*=\s*([-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?)',
  re.IGNORECASE,
)
_WFN_MO_HDR_RE = re.compile(
  r'OCC\s*NO\s*=\s*([-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?)\s*ORB\.\s*ENERGY\s*=\s*([-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?)',
  re.IGNORECASE,
)
_WFN_TOT_ENE_RE = re.compile(
  r'TOTAL\s+ENERGY\s*=\s*([-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?)',
  re.IGNORECASE,
)
_WFX_TAG_OPEN_RE = re.compile(r'^\s*<([^/][^>]*)>\s*$')


def detect_wfn(filepath, head_bytes):
  if (not head_bytes):
    return False
  txt = head_bytes.decode('ascii', errors='replace')
  return bool(_WFN_GAUSS_RE.search(txt))


def detect_wfx(filepath, head_bytes):
  if (not head_bytes):
    return False
  txt = head_bytes.decode('ascii', errors='replace')
  return ('<' in txt) and any(
    tag in txt for tag in (
      '<Title>', '<Keywords>', '<Number of Nuclei>',
      '<Primitive Centers>', '<Nuclear Cartesian Coordinates>',
    )
  )


def _canonical_cart_list(l):
  return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def _build_orbitals_from_uncontracted(
  filepath, format_id, title, energy, centers_in,
  prim_centers, prim_types, prim_exps,
  mo_occs, mo_enes, mo_spins, mo_prim_coeffs,
  file_info=None,
):
  natoms = len(centers_in)
  nprim = int(len(prim_exps))
  if (len(prim_centers) != nprim) or (len(prim_types) != nprim):
    raise FormatError('Mismatched primitive array lengths in {0}'.format(filepath))

  centers = []
  atom_bases = [{} for _ in range(natoms)]
  for c in centers_in:
    c_copy = dict(c)
    c_copy['cart'] = set()
    c_copy['basis'] = []
    centers.append(c_copy)

  # Group uncontracted primitives sharing (center_1, l, exponent) into complete Cartesian shells
  open_shells = {}
  shell_records = []
  prim_to_shell_slot = [None] * nprim
  prim_raw_to_peg = np.empty(nprim, dtype=np.float64)

  for k in range(nprim):
    c_1 = int(prim_centers[k])
    t_1 = int(prim_types[k])
    alpha = float(prim_exps[k])
    if (c_1 < 1) or (c_1 > natoms):
      raise FormatError('Invalid primitive center {0} in {1}'.format(c_1, filepath))
    if (t_1 < 1) or (t_1 > len(_WFN_PRIM_EXPONENTS)):
      raise FormatError('Unsupported primitive type {0} in {1}'.format(t_1, filepath))
    lx, ly, lz = _WFN_PRIM_EXPONENTS[t_1 - 1]
    l = lx + ly + lz
    m_val = cartesian_m(lx, ly, lz)

    # Exact conversion factor from raw x^lx y^ly z^lz exp(-alpha r^2) to Pegamoid internal AO
    n_rad = ((2.0 * alpha) ** (3 + 2 * l) / (math.pi ** 3)) ** 0.25
    prim_raw_to_peg[k] = 1.0 / (math.sqrt(float(2 ** l)) * n_rad)

    key = (c_1, l, round(alpha, 12))
    candidates = open_shells.setdefault(key, [])
    chosen = None
    for sh_rec in candidates:
      if (m_val not in sh_rec['used_m']):
        chosen = sh_rec
        break
    if (chosen is None):
      b_dict = atom_bases[c_1 - 1]
      b_dict.setdefault(l, []).append([0, [[alpha, 1.0]]])
      s_1 = len(b_dict[l])
      centers[c_1 - 1]['cart'].add((l, s_1 - 1))
      chosen = {
        'c_1': c_1,
        'l': l,
        's_1': s_1,
        'used_m': set(),
        'slot_by_m': {},
      }
      candidates.append(chosen)
      shell_records.append(chosen)
    chosen['used_m'].add(m_val)
    prim_to_shell_slot[k] = (chosen, m_val)

  for i in range(natoms):
    b_dict = atom_bases[i]
    nl = max(b_dict.keys()) if b_dict else -1
    centers[i]['basis'] = [b_dict.get(l_i, [])[:] for l_i in range(nl + 1)]

  bf_meta = []
  bf_scale_list = []
  for sh_rec in shell_records:
    c_1 = sh_rec['c_1']
    l = sh_rec['l']
    s_1 = sh_rec['s_1']
    for lx, ly, lz in _canonical_cart_list(l):
      m_val = cartesian_m(lx, ly, lz)
      bf_idx = len(bf_meta)
      sh_rec['slot_by_m'][m_val] = bf_idx
      bf_meta.append((c_1, s_1, l, m_val, l, True))
      bf_scale_list.append(cartesian_norm_factor(lx, ly, lz))

  tot_bas = len(bf_meta)
  bf_scale = np.asarray(bf_scale_list, dtype=np.float64)
  prim_bf_indices = np.array([sh_rec['slot_by_m'][m_val] for sh_rec, m_val in prim_to_shell_slot], dtype=np.intp)

  nmo = len(mo_prim_coeffs)
  # Infer alpha/beta split for .wfn when explicit spin tags are absent
  spins = list(mo_spins) if (mo_spins is not None) else None
  if (spins is None) and (nmo >= 2):
    occs_arr = np.asarray(mo_occs, dtype=np.float64)
    enes_arr = np.asarray(mo_enes, dtype=np.float64)
    # UHF .wfn files have integer-like occupations <= 1.0 and an energy reset between alpha and beta blocks
    if np.all(occs_arr <= 1.0 + 1e-4) and np.all(
      (np.abs(occs_arr - 1.0) < 1e-3) | (np.abs(occs_arr) < 1e-3)
    ):
      resets = [i for i in range(1, nmo) if (enes_arr[i] < enes_arr[i - 1] - 0.05)]
      if (len(resets) == 1):
        split_i = resets[0]
        spins = (['a'] * split_i) + (['b'] * (nmo - split_i))

  MO_0 = []
  MO_a = []
  MO_b = []
  has_explicit_ab = (spins is not None) and any((s in ('a', 'b')) for s in spins)

  for i in range(nmo):
    raw_c = np.asarray(mo_prim_coeffs[i], dtype=np.float64)
    if (raw_c.size != nprim):
      raise FormatError('MO {0} has {1} primitive coefficients (expected {2})'.format(i + 1, raw_c.size, nprim))
    cff_peg = np.zeros(tot_bas, dtype=np.float64)
    np.add.at(cff_peg, prim_bf_indices, raw_c * prim_raw_to_peg)
    entry = {
      'ene': float(mo_enes[i]),
      'occup': float(mo_occs[i]),
      'sym': 'a',
      'type': '?',
      'coeff': cff_peg,
    }
    if has_explicit_ab:
      sp = spins[i]
      if (sp == 'b'):
        MO_b.append(entry)
      elif (sp == 'a'):
        MO_a.append(entry)
      else:
        # Mixed "Alpha and Beta" + open-shell "Alpha" in ROHF .wfx: split doubly-occupied into both channels
        e_a = dict(entry, occup=0.5 * entry['occup'], coeff=entry['coeff'].copy())
        e_b = dict(entry, occup=0.5 * entry['occup'], coeff=entry['coeff'].copy())
        MO_a.append(e_a)
        MO_b.append(e_b)
    else:
      MO_0.append(entry)

  if has_explicit_ab and (not MO_b) and MO_a:
    # Single-electron open-shell system (e.g. H atom): keep MO_a and add an empty-occupation beta placeholder
    MO_b.append({
      'ene': MO_a[0]['ene'], 'occup': 0.0, 'sym': 'a',
      'type': '?', 'coeff': np.zeros(tot_bas, dtype=np.float64),
    })

  src = SourceInfo(filepath=filepath, format_id=format_id, extras=({'file_info': file_info} if file_info else {}))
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
    wf='SCF',
    title=title,
    energy=energy,
    sdm=bool(MO_b),
    select_initial=True,
  )
  return orb


def read_wfn(filepath, target=None):
  with open(filepath, 'r', errors='replace') as f:
    title = f.readline().strip()
    hdr_line = f.readline()
    m_hdr = _WFN_GAUSS_RE.search(hdr_line)
    if (m_hdr is None):
      raise FormatError('Invalid AIMPAC .wfn GAUSSIAN header in {0}'.format(filepath))
    nmo = int(m_hdr.group(1))
    nprim = int(m_hdr.group(2))
    nnuc = int(m_hdr.group(3))

    centers_in = []
    for i in range(nnuc):
      ln = f.readline()
      m_nuc = _WFN_NUC_RE.match(ln)
      if (m_nuc is not None):
        lbl = m_nuc.group(1).strip()
        xyz = np.array([
          fortran_float(m_nuc.group(2)),
          fortran_float(m_nuc.group(3)),
          fortran_float(m_nuc.group(4)),
        ], dtype=np.float64)
        chg = fortran_float(m_nuc.group(5))
      else:
        # Fallback column/token parse
        lbl = ln[:12].strip().split()[0]
        after_paren = ln.split(')', 1)[-1]
        c_part, q_part = re.split(r'CHARGE\s*=', after_paren, flags=re.IGNORECASE)
        c_toks = c_part.split()
        xyz = np.array([fortran_float(c_toks[0]), fortran_float(c_toks[1]), fortran_float(c_toks[2])], dtype=np.float64)
        chg = fortran_float(q_part.split()[0])
      z_val = name_to_Z(lbl)
      if (z_val == 0):
        z_val = min(maxZ, max(0, int(round(chg))))
      disp = lbl if any(ch.isdigit() for ch in lbl) else '{0}{1}'.format(lbl, i + 1)
      centers_in.append({'name': disp, 'Z': min(maxZ, z_val), 'charge': float(chg), 'xyz': xyz})

    prim_centers = []
    while (len(prim_centers) < nprim):
      ln = f.readline()
      if (not ln):
        raise FormatError('Unexpected EOF reading CENTRE ASSIGNMENTS in .wfn file')
      up = ln.upper()
      if ('CENTRE ASSIGNMENTS' in up) or ('CENTER ASSIGNMENTS' in up):
        ln = ln[20:]
      prim_centers.extend(int(t) for t in ln.split())

    prim_types = []
    while (len(prim_types) < nprim):
      ln = f.readline()
      if (not ln):
        raise FormatError('Unexpected EOF reading TYPE ASSIGNMENTS in .wfn file')
      if ('TYPE ASSIGNMENTS' in ln.upper()):
        ln = ln[20:]
      prim_types.extend(int(t) for t in ln.split())

    exp_chunks = []
    exp_count = 0
    while (exp_count < nprim):
      ln = f.readline()
      if (not ln):
        raise FormatError('Unexpected EOF reading EXPONENTS in .wfn file')
      if ('EXPONENTS' in ln.upper()):
        ln = ln.split('EXPONENTS', 1)[1] if ('EXPONENTS' in ln) else ln[10:]
      arr_ln = parse_float_text_fast(ln)
      exp_chunks.append(arr_ln)
      exp_count += int(arr_ln.size)
    prim_exps = np.concatenate(exp_chunks)[:nprim] if exp_chunks else np.zeros(0, dtype=np.float64)

    mo_occs = []
    mo_enes = []
    mo_prim_coeffs = []
    energy = None

    while (len(mo_prim_coeffs) < nmo):
      ln = f.readline()
      if (not ln):
        break
      if ln.strip().upper().startswith('END DATA'):
        break
      m_mo = _WFN_MO_HDR_RE.search(ln)
      if (m_mo is None):
        continue
      mo_occs.append(fortran_float(m_mo.group(1)))
      mo_enes.append(fortran_float(m_mo.group(2)))
      c_chunks = []
      c_cnt = 0
      while (c_cnt < nprim):
        cln = f.readline()
        if (not cln):
          raise FormatError('Unexpected EOF reading MO primitive coefficients in .wfn file')
        arr_c = parse_float_text_fast(cln)
        c_chunks.append(arr_c)
        c_cnt += int(arr_c.size)
      mo_prim_coeffs.append(np.concatenate(c_chunks)[:nprim])

    # Scan footer for TOTAL ENERGY
    for ln in f:
      m_e = _WFN_TOT_ENE_RE.search(ln)
      if (m_e is not None):
        energy = fortran_float(m_e.group(1))
        break

  return _build_orbitals_from_uncontracted(
    filepath=filepath, format_id='wfn', title=title, energy=energy,
    centers_in=centers_in, prim_centers=prim_centers[:nprim],
    prim_types=prim_types[:nprim], prim_exps=prim_exps,
    mo_occs=mo_occs, mo_enes=mo_enes, mo_spins=None,
    mo_prim_coeffs=mo_prim_coeffs,
  )


def read_wfx(filepath, target=None):
  sections = {}
  mo_blocks = []

  with open(filepath, 'r', errors='replace') as f:
    while True:
      ln = f.readline()
      if (ln == ''):
        break
      m_open = _WFX_TAG_OPEN_RE.match(ln)
      if (m_open is None):
        continue
      tag = m_open.group(1).strip()
      tag_low = tag.lower()
      close_tag = '</{0}>'.format(tag).lower()

      if (tag_low == 'molecular orbital primitive coefficients'):
        cur_mo_lines = None
        while True:
          sub = f.readline()
          if (sub == '') or (sub.strip().lower() == close_tag):
            if (cur_mo_lines is not None):
              mo_blocks.append(''.join(cur_mo_lines))
            break
          s_str = sub.strip()
          if s_str.lower().startswith('<mo number>'):
            if (cur_mo_lines is not None):
              mo_blocks.append(''.join(cur_mo_lines))
            cur_mo_lines = []
            while True:
              sub2 = f.readline()
              if (sub2 == '') or (sub2.strip().lower() == '</mo number>'):
                break
          elif (cur_mo_lines is not None) and (not s_str.startswith('<')):
            cur_mo_lines.append(sub)
      else:
        buf = []
        while True:
          sub = f.readline()
          if (sub == '') or (sub.strip().lower() == close_tag):
            break
          buf.append(sub)
        sections[tag_low] = ''.join(buf).strip()

  kw_raw = sections.get('keywords', '').strip()
  if kw_raw:
    kw_toks = [t.lower() for t in kw_raw.split()]
    if ('gto' not in kw_toks) and ('gaussian' not in kw_toks):
      if any(('plane' in t) or (t in ('pw', 'planewave', 'plane-wave', 'plane_wave')) for t in kw_toks):
        raise FormatError(
          'Plane-wave wavefunctions ("{0}") in .wfx file {1} are not supported for on-the-fly evaluation; '
          'please export a real-space volumetric grid instead.'
          .format(kw_raw, filepath)
        )
      if any((t in ('sto', 'slater')) for t in kw_toks):
        raise FormatError(
          'Unsupported non-Gaussian basis ("{0}") in .wfx file {1} (only GTO wavefunctions are supported).'
          .format(kw_raw, filepath)
        )

  for req in ('nuclear cartesian coordinates', 'primitive centers', 'primitive types', 'primitive exponents'):
    if (req not in sections):
      raise FormatError('Missing required tag <{0}> in .wfx file {1}'.format(req, filepath))

  title = sections.get('title', '').splitlines()[0].strip() if sections.get('title') else ''
  coords = parse_float_text_fast(sections['nuclear cartesian coordinates']).reshape((-1, 3))
  natoms = coords.shape[0]

  nuc_names = sections.get('nuclear names', '').split()
  at_nums = (
    np.fromstring(sections['atomic numbers'], dtype=np.int64, sep=' ')
    if ('atomic numbers' in sections) else None
  )
  nuc_chgs = (
    parse_float_text_fast(sections['nuclear charges'])
    if ('nuclear charges' in sections) else None
  )

  centers_in = []
  for i in range(natoms):
    lbl = nuc_names[i] if (i < len(nuc_names)) else ''
    z_val = int(at_nums[i]) if ((at_nums is not None) and (i < at_nums.size)) else name_to_Z(lbl)
    q_val = float(nuc_chgs[i]) if ((nuc_chgs is not None) and (i < nuc_chgs.size)) else float(z_val)
    if (z_val == 0):
      z_val = min(maxZ, max(0, int(round(q_val))))
    sym = lbl if lbl else '{0}{1}'.format(_Z_TO_SYMBOL.get(min(maxZ, z_val), 'X'), i + 1)
    centers_in.append({
      'name': sym,
      'Z': min(maxZ, max(0, z_val)),
      'charge': q_val,
      'xyz': coords[i].copy(),
    })

  prim_centers = np.fromstring(sections['primitive centers'], dtype=np.int64, sep=' ')
  prim_types = np.fromstring(sections['primitive types'], dtype=np.int64, sep=' ')
  prim_exps = parse_float_text_fast(sections['primitive exponents'])
  nprim = int(prim_exps.size)

  mo_prim_coeffs = [parse_float_text_fast(blk, expected_n=nprim) for blk in mo_blocks]
  nmo = len(mo_prim_coeffs)

  mo_occs = (
    parse_float_text_fast(sections['molecular orbital occupation numbers'])
    if ('molecular orbital occupation numbers' in sections) else np.zeros(nmo, dtype=np.float64)
  )
  mo_enes = (
    parse_float_text_fast(sections['molecular orbital energies'])
    if ('molecular orbital energies' in sections) else np.zeros(nmo, dtype=np.float64)
  )

  mo_spins = None
  if ('molecular orbital spin types' in sections):
    spin_lines = [ln.strip().lower() for ln in sections['molecular orbital spin types'].splitlines() if ln.strip()]
    if (len(spin_lines) == nmo):
      parsed_spins = []
      has_unrestricted = False
      for sl in spin_lines:
        if ('alpha' in sl) and ('beta' in sl):
          parsed_spins.append('ab')
        elif ('beta' in sl):
          parsed_spins.append('b')
          has_unrestricted = True
        elif ('alpha' in sl):
          parsed_spins.append('a')
          has_unrestricted = True
        else:
          parsed_spins.append('ab')
      if has_unrestricted:
        mo_spins = parsed_spins

  energy = None
  if ('energy = t + vne + vee + vnn' in sections):
    try:
      energy = fortran_float(sections['energy = t + vne + vee + vnn'].split()[0])
    except Exception:
      energy = None

  wfx_fi = {}
  wfx_details = []
  model_raw = sections.get('model', '').strip()
  if model_raw:
    wfx_fi['method'] = ' '.join(model_raw.split())
  if ('net charge' in sections):
    try:
      chg_f = fortran_float(sections['net charge'].split()[0])
      wfx_fi['charge'] = int(round(chg_f)) if (abs(chg_f - round(chg_f)) < 1e-6) else chg_f
    except Exception:
      pass
  if ('electronic spin multiplicity' in sections):
    try:
      wfx_fi['multiplicity'] = int(round(fortran_float(sections['electronic spin multiplicity'].split()[0])))
    except Exception:
      pass
  if kw_raw:
    wfx_details.append(('Keywords', ' '.join(kw_raw.split())))
  if wfx_details:
    wfx_fi['details'] = wfx_details

  return _build_orbitals_from_uncontracted(
    filepath=filepath, format_id='wfx', title=title, energy=energy,
    centers_in=centers_in, prim_centers=prim_centers,
    prim_types=prim_types, prim_exps=prim_exps,
    mo_occs=mo_occs, mo_enes=mo_enes, mo_spins=mo_spins,
    mo_prim_coeffs=mo_prim_coeffs,
    file_info=wfx_fi,
  )


WFX_READER = ReaderSpec(
  format_id='wfx',
  display_name='AIMAll WFX',
  kind='orbitals',
  detect=detect_wfx,
  read=read_wfx,
  extensions=('*.wfx',),
  priority=25,
)

WFN_READER = ReaderSpec(
  format_id='wfn',
  display_name='AIMPAC WFN',
  kind='orbitals',
  detect=detect_wfn,
  read=read_wfn,
  extensions=('*.wfn',),
  priority=26,
)
