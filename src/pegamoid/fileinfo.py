################################################################################
# Input file metadata collection and formatting (Qt-free) for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import html as _html
import math
import os
import re
from collections import Counter, OrderedDict

import numpy as np

from pegamoid.orbitals import (
  Orbitals, Grid, angstrom, _SYMBOL_TO_Z, _ang_letter, available_densities,
)
from pegamoid.fileio import get_reader


HARTREE_TO_EV = 27.211386245988 # CODATA 2022

_Z_TO_ELEM = {z: (sym[0] + sym[1:].lower()) for sym, z in _SYMBOL_TO_Z.items() if (z > 0)}

_ORB_TYPE_LABELS = (
  ('F', 'frozen'),
  ('I', 'inactive'),
  ('1', 'RAS1'),
  ('2', 'RAS2'),
  ('3', 'RAS3'),
  ('S', 'secondary'),
  ('D', 'deleted'),
)

_STATE_ENERGY_RE = re.compile(r'(?:^|[\s:])([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)(?=\s|$|\))')

_FILE_SECTION_DETAIL_KEYS = frozenset((
  'Backend', 'Encoding', 'Author', 'Description', 'Date', 'Git revision',
  'Base name', 'Comment', 'File kind', 'Structure type', 'Checkpoint sections',
))


def _format_size(path):
  if (not path) or (not os.path.exists(path)):
    return None
  try:
    is_dir = os.path.isdir(path)
    if is_dir:
      nbytes = 0
      for root, _, files in os.walk(path):
        for fn in files:
          fp = os.path.join(root, fn)
          if os.path.isfile(fp):
            nbytes += os.path.getsize(fp)
    else:
      nbytes = os.path.getsize(path)
  except OSError:
    return None

  val = float(nbytes)
  unit = 'B'
  for u in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
    unit = u
    if (val < 1024.0) or (u == 'TiB'):
      break
    val /= 1024.0
  sz_str = '{0:d} B'.format(nbytes) if (unit == 'B') else '{0:.2f} {1}'.format(val, unit)
  return (sz_str + ' (directory)') if is_dir else sz_str


def _format_number(val, tol=1e-4, dec=4):
  if (abs(val - round(val)) < tol):
    return str(int(round(val)))
  return ('{0:.' + str(dec) + 'f}').format(val).rstrip('0').rstrip('.')


def _format_signed_charge(val):
  if (abs(val - round(val)) < 1e-4):
    iv = int(round(val))
    return '+{0}'.format(iv) if (iv > 0) else str(iv)
  s = '{0:+.4f}'.format(val).rstrip('0').rstrip('.')
  return '0' if (s in ('+0', '-0')) else s


def _format_display_name(format_id):
  if (not format_id):
    return None
  reader = get_reader(format_id)
  if (reader is not None):
    return reader.display_name
  return str(format_id)


def hill_formula(centers, html=False):
  """Compute Hill-system chemical formula from real atoms (Z > 0)."""
  counts = Counter()
  for c in (centers or ()):
    z = int(c.get('Z', 0))
    if (z > 0):
      sym = _Z_TO_ELEM.get(z, 'Z{0}'.format(z))
      counts[sym] += 1
  if (not counts):
    return ''

  if ('C' in counts):
    order = ['C']
    if ('H' in counts):
      order.append('H')
    order.extend(sorted(el for el in counts if (el not in ('C', 'H'))))
  else:
    order = sorted(counts.keys())

  parts = []
  for el in order:
    n = counts[el]
    el_out = _html.escape(el) if html else el
    if (n == 1):
      parts.append(el_out)
    elif html:
      parts.append('{0}<sub>{1}</sub>'.format(el_out, n))
    else:
      parts.append('{0}{1}'.format(el_out, n))
  return ''.join(parts)


def _extract_state_table(title, roots):
  """Parse energies from a roots list into a compact table if >= 2 finite energies exist."""
  parsed = []
  for r_id, lbl in (roots or ()):
    if (r_id == 0):
      continue
    s_lbl = str(lbl)
    matches = list(_STATE_ENERGY_RE.finditer(s_lbl))
    if (not matches):
      continue
    m = matches[-1]
    try:
      ene = float(m.group(1).replace('D', 'E').replace('d', 'e'))
    except ValueError:
      continue
    if (not math.isfinite(ene)):
      continue
    # Preserve any leading descriptor like "1: (¹A)" or "2: TD 1" and trailing text
    prefix = s_lbl[:m.start()].strip().rstrip(':').strip()
    suffix = s_lbl[m.end():].strip()
    if prefix and suffix:
      disp = '{0} {1}'.format(prefix, suffix)
    elif prefix:
      disp = prefix
    elif suffix:
      disp = '{0} {1}'.format(r_id, suffix)
    else:
      disp = str(r_id)
    parsed.append((disp, ene))

  if (len(parsed) < 2):
    return None

  e_min = min(e for _, e in parsed)
  rows = []
  for disp, ene in parsed:
    de_ev = (ene - e_min) * HARTREE_TO_EV
    rows.append((disp, '{0:.6f}'.format(ene), '{0:.3f}'.format(de_ev)))
  return {
    'title': title,
    'headers': ('State', 'Energy (Eh)', u'ΔE (eV)'),
    'rows': rows,
  }


def _count_tdm_pairs(have_mat):
  if (have_mat is None):
    return 0
  arr = np.asarray(have_mat, dtype=bool)
  if (arr.ndim != 2) or (arr.shape[0] != arr.shape[1]):
    return 0
  upper = np.triu(arr, k=1)
  return int(np.count_nonzero(upper))


def _has_stored_ao_overlap(data):
  prov = getattr(data, 'state_provider', None)
  if (prov is not None):
    if (getattr(prov, '_ao_overlap_blocks', None) is not None):
      return True
    if (getattr(prov, '_ao_overlap', None) is not None):
      return True
  src = getattr(data, 'source', None)
  if (src is not None) and bool(src.extras.get('ao_overlap_provider')):
    return True
  return False


class FileInfo(object):
  """Structured summary of an input file loaded into Pegamoid."""

  def __init__(self, title='', sections=None, states=None, html_overrides=None):
    self.title = str(title or '')
    self.sections = list(sections) if (sections is not None) else []
    self.states = list(states) if (states is not None) else []
    self._html_overrides = dict(html_overrides) if (html_overrides is not None) else {}

  def to_dict(self):
    sec_dict = OrderedDict()
    for sec_title, items in self.sections:
      sec_dict[sec_title] = OrderedDict(items)
    out = OrderedDict()
    out['title'] = self.title
    out['sections'] = sec_dict
    if self.states:
      out['states'] = [
        OrderedDict([
          ('title', st['title']),
          ('headers', list(st['headers'])),
          ('rows', [list(r) for r in st['rows']]),
        ])
        for st in self.states
      ]
    else:
      out['states'] = []
    return out

  def to_text(self):
    lines = []
    for s_idx, (sec_title, items) in enumerate(self.sections):
      if (not items):
        continue
      if (s_idx > 0):
        lines.append('')
      lines.append(sec_title)
      lines.append('-' * len(sec_title))
      key_w = max(len(k) for k, _ in items)
      for k, v in items:
        lines.append('  {0:<{w}} : {1}'.format(k, v, w=key_w))

    for st in self.states:
      rows = st.get('rows') or ()
      if (not rows):
        continue
      hdrs = st['headers']
      if lines:
        lines.append('')
      lines.append(st['title'])
      lines.append('-' * len(st['title']))
      w0 = max([len(hdrs[0])] + [len(r[0]) for r in rows])
      w1 = max([len(hdrs[1])] + [len(r[1]) for r in rows])
      w2 = max([len(hdrs[2])] + [len(r[2]) for r in rows])
      lines.append('  {0:<{w0}}   {1:>{w1}}   {2:>{w2}}'.format(hdrs[0], hdrs[1], hdrs[2], w0=w0, w1=w1, w2=w2))
      for r0, r1, r2 in rows:
        lines.append('  {0:<{w0}}   {1:>{w1}}   {2:>{w2}}'.format(r0, r1, r2, w0=w0, w1=w1, w2=w2))
    return '\n'.join(lines)

  def to_html(self):
    parts = [
      '<style>'
      'h3 { margin-top: 10px; margin-bottom: 4px; }'
      'table.props { border-collapse: collapse; width: 100%; }'
      'table.props td { padding: 2px 6px 2px 0; vertical-align: top; }'
      'table.props td.k { font-weight: bold; white-space: nowrap; padding-right: 12px; }'
      'table.states { border-collapse: collapse; margin-top: 4px; }'
      'table.states th { text-align: left; padding: 2px 10px 3px 0; border-bottom: 1px solid #888; }'
      'table.states th.num, table.states td.num { text-align: right; font-family: monospace; }'
      'table.states td { padding: 1px 10px 1px 0; }'
      '</style>'
    ]
    for sec_title, items in self.sections:
      if (not items):
        continue
      parts.append('<h3>{0}</h3>'.format(_html.escape(sec_title)))
      parts.append('<table class="props">')
      for k, v in items:
        v_html = self._html_overrides.get((sec_title, k))
        if (v_html is None):
          v_html = _html.escape(str(v))
        parts.append('<tr><td class="k">{0}</td><td>{1}</td></tr>'.format(_html.escape(k), v_html))
      parts.append('</table>')

    for st in self.states:
      rows = st.get('rows') or ()
      if (not rows):
        continue
      hdrs = st['headers']
      parts.append('<h3>{0}</h3>'.format(_html.escape(st['title'])))
      parts.append('<table class="states">')
      parts.append(
        '<tr><th>{0}</th><th class="num">{1}</th><th class="num">{2}</th></tr>'.format(
          _html.escape(hdrs[0]), _html.escape(hdrs[1]), _html.escape(hdrs[2]),
        )
      )
      for r0, r1, r2 in rows:
        parts.append(
          '<tr><td>{0}</td><td class="num">{1}</td><td class="num">{2}</td></tr>'.format(
            _html.escape(r0), _html.escape(r1), _html.escape(r2),
          )
        )
      parts.append('</table>')
    return '\n'.join(parts)

  def __str__(self):
    return self.to_text()


def _collect_file_section(data, fi, basis_fi):
  src = getattr(data, 'source', None)
  extras = src.extras if (src is not None) else {}
  filepath = src.filepath if (src is not None) else getattr(data, 'file', None)
  fmt_id = src.format_id if (src is not None) else getattr(data, 'type', None)
  is_overlay = bool(src.is_overlay) if (src is not None) else False
  basis_path = src.basis_filepath if (src is not None) else None
  basis_fmt_id = src.basis_format_id if (src is not None) else None
  paired_im = extras.get('paired_im_filepath')

  items = []
  if filepath:
    items.append(('Name', os.path.basename(filepath)))
    items.append(('Path', os.path.abspath(filepath)))
    sz = _format_size(filepath)
    if sz:
      items.append(('Size', sz))

  if paired_im:
    sz_im = _format_size(paired_im)
    im_txt = '{0} ({1})'.format(os.path.abspath(paired_im), sz_im) if sz_im else os.path.abspath(paired_im)
    items.append(('Paired imaginary file', im_txt))

  if is_overlay and basis_path and (basis_path != filepath):
    b_fmt = _format_display_name(basis_fmt_id)
    b_txt = '{0} ({1})'.format(os.path.abspath(basis_path), b_fmt) if b_fmt else os.path.abspath(basis_path)
    items.append(('Basis file', b_txt))

  fmt_name = _format_display_name(fmt_id)
  if fmt_name:
    fver = fi.get('format_version')
    if fver:
      fmt_name = '{0} (v{1})'.format(fmt_name, fver)
    items.append(('Format', fmt_name))

  prog = fi.get('program')
  if prog:
    items.append(('Created by', str(prog)))
  elif is_overlay and basis_fi.get('program'):
    items.append(('Basis created by', str(basis_fi['program'])))

  mod = fi.get('module')
  if mod:
    items.append(('Module', str(mod)))

  title = str(getattr(data, 'title', '') or '').strip()
  if title and (title != str(fi.get('point_group') or '').strip()):
    items.append(('Title', title))

  for k, v in (fi.get('details') or ()):
    if (k in _FILE_SECTION_DETAIL_KEYS) and v:
      items.append((str(k), str(v)))

  return items


def _collect_system_section(data, fi, html_overrides):
  items = []
  centers = getattr(data, 'centers', None) or []
  is_orb = isinstance(data, Orbitals)

  formula_txt = hill_formula(centers, html=False)
  if formula_txt:
    items.append(('Formula', formula_txt))
    html_overrides[('System', 'Formula')] = hill_formula(centers, html=True)

  real_atoms = [c for c in centers if (int(c.get('Z', 0)) > 0)]
  ghost_atoms = [c for c in centers if (int(c.get('Z', 0)) == 0)]
  if is_orb:
    mm_atoms = [c for c in real_atoms if (not c.get('bf_ids'))]
    qm_atoms = [c for c in real_atoms if c.get('bf_ids')]
  else:
    mm_atoms = []
    qm_atoms = real_atoms

  ecp_atoms = [
    c for c in qm_atoms
    if (c.get('charge', c['Z']) < (int(c['Z']) - 0.25))
  ]

  atom_notes = []
  uniq_names = getattr(data, 'unique_center_names', None) or []
  if is_orb and (len(getattr(data, 'N_bas', ())) > 1) and uniq_names and (len(uniq_names) < len(centers)):
    atom_notes.append('{0} symmetry-unique'.format(len(uniq_names)))
  if mm_atoms:
    atom_notes.append('{0} QM, {1} MM / no basis'.format(len(qm_atoms), len(mm_atoms)))
  if ghost_atoms:
    atom_notes.append('{0} ghost'.format(len(ghost_atoms)))
  if ecp_atoms:
    atom_notes.append('{0} with ECP'.format(len(ecp_atoms)))

  n_real = len(real_atoms)
  if (n_real > 0) or ghost_atoms:
    if atom_notes:
      items.append(('Atoms', '{0} ({1})'.format(n_real, ', '.join(atom_notes))))
    else:
      items.append(('Atoms', str(n_real)))

  if qm_atoms:
    qm_nuc_chg = sum(float(c.get('charge', c['Z'])) for c in qm_atoms)
    if mm_atoms:
      items.append(('QM nuclear charge', _format_number(qm_nuc_chg)))
    elif (qm_nuc_chg > 0.0) or ecp_atoms:
      lbl_q = 'Effective nuclear charge' if ecp_atoms else 'Nuclear charge'
      items.append((lbl_q, _format_number(qm_nuc_chg)))

  if is_orb:
    base_mo = getattr(data, 'base_MO', None) or {}
    mo_a = base_mo.get('a') or []
    mo_b = base_mo.get('b') or []
    mo_0 = base_mo.get(0) or []
    is_nto_only = bool(getattr(data, 'nto_only', False))
    n_elec = 0.0
    n_alpha = None
    n_beta = None
    if (not is_nto_only):
      if mo_a and mo_b:
        n_alpha = float(sum(float(o.get('occup', 0.0)) for o in mo_a))
        n_beta = float(sum(float(o.get('occup', 0.0)) for o in mo_b))
        n_elec = n_alpha + n_beta
      elif mo_0:
        n_elec = float(sum(float(o.get('occup', 0.0)) for o in mo_0))

    if (n_elec > 1e-6):
      if (n_alpha is not None) and (n_beta is not None):
        items.append((
          'Electrons',
          u'{0} ({1} α, {2} β)'.format(_format_number(n_elec), _format_number(n_alpha), _format_number(n_beta)),
        ))
      else:
        items.append(('Electrons', _format_number(n_elec)))

    chg_val = fi.get('charge')
    if (chg_val is not None):
      items.append(('Charge', _format_signed_charge(float(chg_val))))
    elif (n_elec > 1e-6) and qm_atoms and (not mm_atoms):
      qm_nuc_chg = sum(float(c.get('charge', c['Z'])) for c in qm_atoms)
      if (abs(n_elec - round(n_elec)) < 1e-3) and (abs(qm_nuc_chg - round(qm_nuc_chg)) < 1e-3):
        items.append(('Charge', _format_signed_charge(qm_nuc_chg - n_elec)))

    mult_val = fi.get('multiplicity')
    if (mult_val is not None):
      items.append(('Spin multiplicity', str(mult_val)))
    elif (n_alpha is not None) and (n_beta is not None) and (n_elec > 1e-6):
      diff = abs(n_alpha - n_beta)
      if (abs(diff - round(diff)) < 1e-3):
        items.append(('Spin multiplicity', '{0} (from occupations)'.format(int(round(diff)) + 1)))

  if isinstance(data, Grid) and any(data.pbc) and (data.lattice is not None):
    L = np.asarray(data.lattice, dtype=np.float64)
    lens_b = [float(np.linalg.norm(L[:, ax])) for ax in range(3)]
    lens_a = [v / angstrom for v in lens_b]

    def _angle_deg(v1, v2):
      n1 = float(np.linalg.norm(v1))
      n2 = float(np.linalg.norm(v2))
      if (n1 <= 1e-12) or (n2 <= 1e-12):
        return 0.0
      c = max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))
      return math.degrees(math.acos(c))

    alpha = _angle_deg(L[:, 1], L[:, 2])
    beta = _angle_deg(L[:, 0], L[:, 2])
    gamma = _angle_deg(L[:, 0], L[:, 1])
    vol_b = abs(float(np.linalg.det(L)))
    vol_a = vol_b / (angstrom ** 3)
    items.append((
      'Unit cell lengths',
      u'a = {0:.4f}, b = {1:.4f}, c = {2:.4f} Å  ({3:.4f}, {4:.4f}, {5:.4f} bohr)'.format(
        lens_a[0], lens_a[1], lens_a[2], lens_b[0], lens_b[1], lens_b[2],
      ),
    ))
    items.append((
      'Unit cell angles',
      u'α = {0:.2f}°, β = {1:.2f}°, γ = {2:.2f}°'.format(alpha, beta, gamma),
    ))
    items.append((
      'Unit cell volume',
      u'{0:.3f} Å³ ({1:.3f} bohr³)'.format(vol_a, vol_b),
    ))

  return items


def _collect_basis_section(data, fi, basis_fi):
  items = []
  bname = fi.get('basis_name') or basis_fi.get('basis_name')
  if bname:
    items.append(('Basis set', str(bname)))

  n_bas = [int(n) for n in (getattr(data, 'N_bas', None) or ())]
  tot_bas = int(sum(n_bas))
  irrep = list(getattr(data, 'irrep', None) or ())
  if (len(n_bas) > 1):
    if (len(irrep) == len(n_bas)):
      per_sym = ', '.join('{0}: {1}'.format(s, n) for s, n in zip(irrep, n_bas))
    else:
      per_sym = ', '.join(str(n) for n in n_bas)
    items.append(('Basis functions', '{0} ({1})'.format(tot_bas, per_sym)))
  else:
    items.append(('Basis functions', str(tot_bas)))

  base_mo = getattr(data, 'base_MO', None) or {}
  mo_a = base_mo.get('a') or []
  mo_b = base_mo.get('b') or []
  mo_0 = base_mo.get(0) or []
  n_mo_fi = fi.get('n_mo')
  if n_mo_fi and (int(sum(n_mo_fi)) != tot_bas):
    if (len(n_mo_fi) > 1) and (len(irrep) == len(n_mo_fi)):
      per_sym = ', '.join('{0}: {1}'.format(s, n) for s, n in zip(irrep, n_mo_fi))
      items.append(('Kept MOs', '{0} ({1})'.format(sum(n_mo_fi), per_sym)))
    else:
      items.append(('Kept MOs', str(sum(n_mo_fi))))
  else:
    if (not getattr(data, 'nto_only', False)):
      n_mo_loaded = len(mo_a) if mo_a else len(mo_0)
      if (n_mo_loaded > 0) and (n_mo_loaded != tot_bas):
        if mo_a and mo_b and (len(mo_a) != len(mo_b)):
          items.append(('Molecular orbitals', u'{0} α, {1} β'.format(len(mo_a), len(mo_b))))
        else:
          items.append(('Molecular orbitals', str(n_mo_loaded)))

  n_shells = 0
  n_prims = 0
  for c in (data.centers or ()):
    for l_shells in (c.get('basis') or ()):
      for sh in l_shells:
        # sh[0] > 0 marks radial contaminant shells duplicated from higher l
        if (sh[0] == 0):
          n_shells += 1
          n_prims += len(sh[1])
  if (n_shells > 0):
    items.append(('Contracted shells', str(n_shells)))
  if (n_prims > 0):
    items.append(('Primitives', str(n_prims)))

  bf_meta = getattr(data, 'bf_meta', None) or ()
  if bf_meta:
    max_l = max(int(b[2]) for b in bf_meta)
    min_l = min(int(b[2]) for b in bf_meta)
    if (min_l == max_l):
      items.append(('Angular momentum', _ang_letter(max_l)))
    else:
      items.append(('Angular momentum', u'{0}–{1} (l_max = {2})'.format(_ang_letter(min_l), _ang_letter(max_l), max_l)))

    high_l = [b for b in bf_meta if (int(b[2]) >= 2)]
    if high_l:
      n_cart_bf = sum(1 for b in high_l if bool(b[5]))
      n_sph_bf = len(high_l) - n_cart_bf
      if (n_cart_bf == 0):
        items.append(('Harmonic type', 'Spherical (pure)'))
      elif (n_sph_bf == 0):
        items.append(('Harmonic type', 'Cartesian'))
      else:
        items.append(('Harmonic type', 'Mixed ({0} spherical, {1} Cartesian for l >= 2)'.format(n_sph_bf, n_cart_bf)))
    else:
      items.append(('Harmonic type', 's/p only'))

    n_contam = sum(1 for b in bf_meta if (int(b[4]) != int(b[2])))
    if (n_contam > 0):
      items.append(('Radial contaminants', str(n_contam)))

  return items


def _collect_symmetry_section(data, fi, basis_fi):
  n_bas = [int(n) for n in (getattr(data, 'N_bas', None) or ())]
  nsym = len(n_bas)
  pg = fi.get('point_group') or basis_fi.get('point_group')
  if (nsym <= 1) and (not pg):
    return []

  items = []
  if pg:
    items.append(('Point group', str(pg)))
  if (nsym > 1):
    irrep = list(getattr(data, 'irrep', None) or ())
    lbl_str = ' ({0})'.format(', '.join(irrep)) if irrep else ''
    items.append(('Irreps (NSYM)', '{0}{1}'.format(nsym, lbl_str)))
    uniq = getattr(data, 'unique_center_names', None) or []
    n_tot = len(getattr(data, 'centers', None) or ())
    if uniq and (len(uniq) != n_tot):
      items.append(('Unique centers', '{0} of {1}'.format(len(uniq), n_tot)))
  return items


def _collect_wavefunction_section(data, fi):
  items = []
  wf = getattr(data, 'wf', None)
  method = fi.get('method')
  if wf:
    items.append(('Wavefunction', str(wf)))
  if method and (str(method).strip().lower() != str(wf or '').strip().lower()):
    items.append(('Method', str(method)))

  act_sp = fi.get('active_space')
  if act_sp:
    items.append(('Active space', str(act_sp)))

  ene = getattr(data, 'energy', None)
  if (ene is not None) and math.isfinite(float(ene)):
    items.append(('Total energy', '{0:.8f} Eh'.format(float(ene))))

  base_mo = getattr(data, 'base_MO', None) or {}
  is_nto_only = bool(getattr(data, 'nto_only', False))
  is_unrestricted = bool(getattr(data, 'tsdm', False)) if is_nto_only else bool(base_mo.get('b'))
  items.append(('Spin channels', 'Unrestricted (alpha + beta)' if is_unrestricted else 'Restricted'))
  if is_nto_only:
    phase_lbl = 'Hole/particle pairs' if data.has_transition_phase() else 'Hole/particle pairs (phase-uncorrelated)'
    items.append(('NTO orbitals', phase_lbl))

  if data.has_complex_mos():
    items.append(('Complex orbitals', 'Yes'))

  mo_ref = base_mo.get('a') if is_unrestricted else (base_mo.get(0) or [])
  if mo_ref:
    tp_counts = Counter(str(o.get('type', '?')).upper() for o in mo_ref)
    tp_parts = []
    for code, desc in _ORB_TYPE_LABELS:
      cnt = tp_counts.get(code, 0)
      if (cnt > 0):
        tp_parts.append('{0} {1} ({2})'.format(cnt, desc, code))
    if tp_parts:
      items.append(('Orbital types', ', '.join(tp_parts)))

  sets = available_densities(data)
  if sets:
    items.append(('Available sets', ', '.join(sets)))

  roots = getattr(data, 'roots', None) or ()
  n_states = sum(1 for r in roots if (r[0] != 0))
  if (n_states > 0):
    st_parts = ['{0}'.format(n_states)]
    ms_roots = getattr(data, 'msroots', None) or ()
    n_ms = sum(1 for r in ms_roots if (r[0] != 0))
    if (n_ms > 0):
      st_parts.append('{0} MS-CASPT2'.format(n_ms))
    items.append(('States', ', '.join(st_parts)))

  n_tdm = _count_tdm_pairs(getattr(data, 'have_tdm', None))
  if (n_tdm > 0):
    items.append(('Transition pairs', str(n_tdm)))

  if getattr(data, 'has_so', False):
    so_roots = getattr(data, 'so_roots', None) or ()
    n_so = sum(1 for r in so_roots if (r[0] != 0))
    if (n_so > 0):
      so_txt = str(n_so)
      n_so_tdm = _count_tdm_pairs(getattr(data, 'have_so_tdm', None))
      if (n_so_tdm > 0):
        so_txt += ' ({0} transition pairs)'.format(n_so_tdm)
      items.append(('Spin-orbit states', so_txt))

  wfa_orbs = getattr(data, 'wfa_orbs', None) or ()
  if wfa_orbs:
    items.append(('WFA orbital sets', str(len(wfa_orbs))))

  items.append(('AO overlap matrix', 'Stored in file' if _has_stored_ao_overlap(data) else 'Computed analytically'))

  for k, v in (fi.get('details') or ()):
    if (k not in _FILE_SECTION_DETAIL_KEYS) and v:
      items.append((str(k), str(v)))

  return items


def _collect_grid_section(data, fi):
  items = []
  raw_ng = tuple(int(n) for n in data.raw_ngrid)
  uniq_ng = tuple(int(n) for n in data.unique_shape)
  if (uniq_ng != raw_ng):
    items.append(('Grid points', u'{0} × {1} × {2} (stored: {3} × {4} × {5})'.format(
      uniq_ng[0], uniq_ng[1], uniq_ng[2], raw_ng[0], raw_ng[1], raw_ng[2],
    )))
  else:
    items.append(('Grid points', u'{0} × {1} × {2}'.format(raw_ng[0], raw_ng[1], raw_ng[2])))

  pbc = tuple(bool(b) for b in data.pbc)
  if all(pbc):
    pbc_str = '3D periodic (a, b, c)'
  elif any(pbc):
    axes = [ax for ax, flag in zip(('a', 'b', 'c'), pbc) if flag]
    pbc_str = '{0}D periodic ({1})'.format(len(axes), ', '.join(axes))
  else:
    pbc_str = 'Non-periodic'
  items.append(('Periodicity', pbc_str))

  orig = np.asarray(data.origin, dtype=np.float64)
  items.append(('Origin (bohr)', '({0:.4f}, {1:.4f}, {2:.4f})'.format(orig[0], orig[1], orig[2])))

  S = np.asarray(data.step_matrix, dtype=np.float64)
  step_b = [float(np.linalg.norm(S[:, ax])) for ax in range(3)]
  step_a = [v / angstrom for v in step_b]
  items.append((
    'Voxel step',
    u'{0:.4f} × {1:.4f} × {2:.4f} bohr  ({3:.4f} × {4:.4f} × {5:.4f} Å)'.format(
      step_b[0], step_b[1], step_b[2], step_a[0], step_a[1], step_a[2],
    ),
  ))

  gram = np.dot(S.T, S)
  off_diag = max(abs(gram[0, 1]), abs(gram[0, 2]), abs(gram[1, 2]))
  diag_scale = max(float(np.max(np.diag(gram))), 1e-30)
  is_ortho = (off_diag <= 1e-6 * diag_scale)
  items.append(('Grid axes', 'Orthogonal' if is_ortho else 'Non-orthogonal'))

  vols = getattr(data, 'MO', None) or ()
  n_vols = len(vols)
  has_complex = any(bool(v.get('complex')) for v in vols)
  vol_summary = '{0} (complex)'.format(n_vols) if has_complex else str(n_vols)
  items.append(('Volumes', vol_summary))

  vol_labels = []
  for idx, v in enumerate(vols):
    lbl = str(v.get('label') or '').strip()
    if (not lbl):
      sym_v = v.get('sym', '')
      num_v = v.get('num', idx + 1)
      lbl = '{0}:{1}'.format(sym_v, num_v) if sym_v else str(num_v)
    vol_labels.append(lbl)
  if vol_labels:
    if (len(vol_labels) <= 8):
      items.append(('Volume labels', ', '.join(vol_labels)))
    else:
      items.append(('Volume labels', '{0}, ... (+{1} more)'.format(', '.join(vol_labels[:6]), len(vol_labels) - 6)))

  for k, v in (fi.get('details') or ()):
    if (k not in _FILE_SECTION_DETAIL_KEYS) and v:
      items.append((str(k), str(v)))

  return items


def collect_file_info(data):
  """Collect a structured FileInfo summary from a loaded Orbitals or Grid object."""
  if (data is None):
    raise ValueError('No data object provided')

  src = getattr(data, 'source', None)
  extras = src.extras if (src is not None) else {}
  fi = dict(extras.get('file_info') or {})
  basis_fi = dict(extras.get('basis_file_info') or {})

  filepath = src.filepath if (src is not None) else getattr(data, 'file', None)
  disp_title = os.path.basename(filepath) if filepath else (str(getattr(data, 'title', '') or '') or 'File Info')

  sections = []
  html_overrides = {}
  states = []

  file_items = _collect_file_section(data, fi, basis_fi)
  if file_items:
    sections.append(('File', file_items))

  sys_items = _collect_system_section(data, fi, html_overrides)
  if sys_items:
    sections.append(('System', sys_items))

  if isinstance(data, Orbitals):
    basis_items = _collect_basis_section(data, fi, basis_fi)
    if basis_items:
      sections.append(('Basis Set', basis_items))

    sym_items = _collect_symmetry_section(data, fi, basis_fi)
    if sym_items:
      sections.append(('Symmetry', sym_items))

    wf_items = _collect_wavefunction_section(data, fi)
    if wf_items:
      sections.append(('Wavefunction & Densities', wf_items))

    st_tbl = _extract_state_table(
      'Spin-Free States' if getattr(data, 'has_so', False) else 'States',
      getattr(data, 'roots', None),
    )
    if (st_tbl is not None):
      states.append(st_tbl)

    if getattr(data, 'msroots', None):
      ms_tbl = _extract_state_table('MS-CASPT2 States', data.msroots)
      if (ms_tbl is not None):
        states.append(ms_tbl)

    if getattr(data, 'has_so', False):
      so_tbl = _extract_state_table('Spin-Orbit States', getattr(data, 'so_roots', None))
      if (so_tbl is not None):
        states.append(so_tbl)
  elif isinstance(data, Grid):
    grid_items = _collect_grid_section(data, fi)
    if grid_items:
      sections.append(('Volumetric Grid', grid_items))

  return FileInfo(
    title=disp_title,
    sections=sections,
    states=states,
    html_overrides=html_overrides,
  )
