################################################################################
# Paired real / imaginary orbital and volumetric grid helpers for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import re
import numpy as np

from pegamoid.orbitals import (
  Orbitals, Grid, SourceInfo, PairedVolumeProvider, normalize_coeff_dtype,
)

PAIRABLE_FORMATS = ('molden', 'inporb', 'cube', 'luscus', 'molcas_grid', 'xsf')

# Match delimited Re/Im tags such as .Re, .Im, _re, _im, -real, -imag, .R, .I
_RE_IM_TOKEN_RE = re.compile(
  r'(?P<sep>[._-])(?P<tag>real|imag|re|im|r|i)(?=$|[._-])',
  re.IGNORECASE,
)

_COMPANION_TAG_MAP = {
  're': ('re', ('Im', 'im', 'IM')),
  'im': ('im', ('Re', 're', 'RE')),
  'real': ('re', ('Imag', 'imag', 'IMAG')),
  'imag': ('im', ('Real', 'real', 'REAL')),
  'r': ('re', ('I', 'i')),
  'i': ('im', ('R', 'r')),
}


def _match_case(src_tag, target_word):
  if src_tag.isupper():
    return target_word.upper()
  if src_tag.islower():
    return target_word.lower()
  if src_tag[0].isupper() and src_tag[1:].islower():
    return target_word[0].upper() + target_word[1:].lower()
  return target_word


def _iter_re_im_tokens_rtl(basename):
  matches = list(_RE_IM_TOKEN_RE.finditer(basename))
  for m in reversed(matches):
    yield m


def infer_re_im_role(filepath):
  if (not filepath):
    return None
  bname = os.path.basename(str(filepath))
  roles_long = []
  roles_short = []
  for m in _iter_re_im_tokens_rtl(bname):
    tag_low = m.group('tag').lower()
    role = _COMPANION_TAG_MAP[tag_low][0]
    if (len(tag_low) >= 2):
      if (role not in roles_long):
        roles_long.append(role)
    else:
      if (role not in roles_short):
        roles_short.append(role)
  if (len(roles_long) == 1):
    return roles_long[0]
  if (len(roles_long) == 0) and (len(roles_short) == 1):
    return roles_short[0]
  return None


def detect_re_im_companion(filepath, detect_fn=None):
  if (not filepath) or (not os.path.isfile(filepath)):
    return (None, None)
  if (detect_fn is None):
    from pegamoid.fileio import detect_format as detect_fn
  src_abs = os.path.abspath(filepath)
  fmt = detect_fn(src_abs)
  if (fmt not in PAIRABLE_FORMATS):
    return (None, None)
  dirname = os.path.dirname(src_abs)
  bname = os.path.basename(src_abs)

  for m in _iter_re_im_tokens_rtl(bname):
    src_tag = m.group('tag')
    tag_low = src_tag.lower()
    role, variants = _COMPANION_TAG_MAP[tag_low]
    primary = _match_case(src_tag, variants[0])
    cand_tags = [primary] + [v for v in variants if (v != primary)]
    s0, s1 = m.span('tag')
    for c_tag in cand_tags:
      cand_bname = bname[:s0] + c_tag + bname[s1:]
      cand_path = os.path.join(dirname, cand_bname)
      if (os.path.abspath(cand_path) != src_abs) and os.path.isfile(cand_path):
        if (detect_fn(cand_path) == fmt):
          # Preserve caller's relative/original directory prefix if any
          orig_dir = os.path.dirname(str(filepath))
          out_path = os.path.join(orig_dir, cand_bname) if orig_dir else cand_bname
          if (not os.path.isfile(out_path)):
            out_path = cand_path
          return (role, out_path)
  return (None, None)


def order_re_im_pair(f1, f2):
  b1 = os.path.basename(str(f1))
  b2 = os.path.basename(str(f2))

  # Exact structural twin check: identical basename except at one Re/Im token
  for m in _iter_re_im_tokens_rtl(b1):
    tag_low = m.group('tag').lower()
    role, variants = _COMPANION_TAG_MAP[tag_low]
    s0, s1 = m.span('tag')
    for v in variants:
      if ((b1[:s0] + v + b1[s1:]).lower() == b2.lower()):
        return (f1, f2, True) if (role == 're') else (f2, f1, True)

  r1 = infer_re_im_role(f1)
  r2 = infer_re_im_role(f2)
  if (r1 == 're') and (r2 != 're'):
    return (f1, f2, True)
  if (r1 == 'im') and (r2 != 'im'):
    return (f2, f1, True)
  if (r2 == 'im') and (r1 != 'im'):
    return (f1, f2, True)
  if (r2 == 're') and (r1 != 're'):
    return (f2, f1, True)
  return (f1, f2, False)


def format_paired_display_path(re_path, im_path):
  re_s = str(re_path)
  im_s = str(im_path)
  if (os.path.dirname(os.path.abspath(re_s)) == os.path.dirname(os.path.abspath(im_s))):
    return u'{0} + i\u00b7{1}'.format(re_s, os.path.basename(im_s))
  return u'{0} + i\u00b7{1}'.format(re_s, im_s)


def _clean_paired_title(title_re):
  t = str(title_re or '').strip()
  if (not t):
    return ''
  t = re.sub(r'\(\s*real(\s+part)?\s*\)', '(complex)', t, flags=re.IGNORECASE)
  t = re.sub(r'\bREAL\s+PART\b', 'COMPLEX', t)
  t = re.sub(r'\breal\s+part\b', 'complex', t)
  return t


def are_orbitals_pairable(orb1, orb2):
  if (not isinstance(orb1, Orbitals)) or (not isinstance(orb2, Orbitals)):
    return False
  if (len(orb1.centers) != len(orb2.centers)):
    return False
  if ([c['Z'] for c in orb1.centers] != [c['Z'] for c in orb2.centers]):
    return False
  if orb1.centers:
    xyz1 = np.array([c['xyz'] for c in orb1.centers], dtype=np.float64)
    xyz2 = np.array([c['xyz'] for c in orb2.centers], dtype=np.float64)
    if (not np.allclose(xyz1, xyz2, atol=1e-3)):
      return False
  if (orb1.N_bas != orb2.N_bas) or (len(orb1.bf_meta) != len(orb2.bf_meta)):
    return False
  meta1 = [(m[0], m[2], m[3], m[4], m[5]) for m in orb1.bf_meta]
  meta2 = [(m[0], m[2], m[3], m[4], m[5]) for m in orb2.bf_meta]
  if (meta1 != meta2):
    return False
  if (
    (len(orb1.MO) != len(orb2.MO))
    or (len(orb1.MO_a) != len(orb2.MO_a))
    or (len(orb1.MO_b) != len(orb2.MO_b))
  ):
    return False
  return ((len(orb1.MO) + len(orb1.MO_a) + len(orb1.MO_b)) > 0)


def _merge_mo_lists(list_re, list_im, eps, scale_im=None):
  merged = []
  for o_re, o_im in zip(list_re, list_im):
    c_re = np.asarray(o_re['coeff'], dtype=np.float64)
    c_im = np.asarray(o_im['coeff'], dtype=np.float64)
    if (scale_im is not None):
      c_im = c_im * scale_im
    occ = float(o_re.get('occup', 0.0))
    if (abs(occ) <= eps) and (abs(float(o_im.get('occup', 0.0))) > eps):
      occ = float(o_im.get('occup', 0.0))
    ene = o_re.get('ene', 0.0)
    entry = dict(o_re)
    entry['occup'] = occ
    entry['ene'] = ene
    entry['coeff'] = normalize_coeff_dtype(c_re + 1j * c_im, eps)
    merged.append(entry)
  return merged


def combine_re_im_orbitals(orb_re, orb_im):
  if (not are_orbitals_pairable(orb_re, orb_im)):
    raise ValueError('Real and imaginary orbital files do not have matching basis sets or orbital counts')

  # Reconcile Molden dialect scaling on the combined complex vectors if both came from Molden
  raw_re = orb_re.source.extras.get('molden_raw_data')
  raw_im = orb_im.source.extras.get('molden_raw_data')
  if (raw_re is not None) and (raw_im is not None) and (len(raw_re['raw_cffs']) == len(raw_im['raw_cffs'])):
    from pegamoid.fileio.molden import reconcile_paired_molden_orbitals
    orb_out = reconcile_paired_molden_orbitals(orb_re, orb_im)
    if (orb_out is not None):
      return orb_out

  scale_im = None
  if (
    (orb_re.fact is not None)
    and (orb_im.fact is not None)
    and (not np.allclose(orb_re.fact, orb_im.fact))
    and np.all(np.abs(orb_im.fact) > 1e-30)
  ):
    scale_im = orb_re.fact / orb_im.fact

  mo_0 = _merge_mo_lists(orb_re.MO, orb_im.MO, orb_re.eps, scale_im=scale_im)
  mo_a = _merge_mo_lists(orb_re.MO_a, orb_im.MO_a, orb_re.eps, scale_im=scale_im)
  mo_b = _merge_mo_lists(orb_re.MO_b, orb_im.MO_b, orb_re.eps, scale_im=scale_im)

  orb_re.MO = mo_0
  orb_re.MO_a = mo_a
  orb_re.MO_b = mo_b
  orb_re.base_MO = {0: mo_0, 'a': mo_a, 'b': mo_b}
  orb_re.title = _clean_paired_title(orb_re.title)
  orb_re.state_provider = None
  orb_re.roots = [(0, 'Average')]
  orb_re.current_orbs = ('State', 0)
  orb_re._saved_non_ao = None
  orb_re._esp_hermite_cache.clear()
  orb_re.source.extras['paired_im_filepath'] = orb_im.file
  orb_re.source.extras.pop('inporb_patch_source', None)
  orb_re.source.extras.pop('molden_re_im_candidate', None)
  return orb_re


def are_inporb_mos_pairable(parsed_re, parsed_im):
  if (parsed_re is None) or (parsed_im is None):
    return False
  return (
    (len(parsed_re['MO']) == len(parsed_im['MO']))
    and (len(parsed_re['MO_a']) == len(parsed_im['MO_a']))
    and (len(parsed_re['MO_b']) == len(parsed_im['MO_b']))
    and ((len(parsed_re['MO']) + len(parsed_re['MO_a']) + len(parsed_re['MO_b'])) > 0)
  )


def apply_paired_inporb_overlay(target, re_path, im_path, parsed_re, parsed_im):
  if (not are_inporb_mos_pairable(parsed_re, parsed_im)):
    raise ValueError('Incompatible real and imaginary InpOrb orbital counts')
  mo_0 = _merge_mo_lists(parsed_re['MO'], parsed_im['MO'], target.eps)
  mo_a = _merge_mo_lists(parsed_re['MO_a'], parsed_im['MO_a'], target.eps)
  mo_b = _merge_mo_lists(parsed_re['MO_b'], parsed_im['MO_b'], target.eps)
  target.source.extras.pop('inporb_patch_source', None)
  extras_update = {'paired_im_filepath': im_path}
  if ('basis_file_info' not in target.source.extras) and ('file_info' in target.source.extras):
    extras_update['basis_file_info'] = dict(target.source.extras['file_info'])
  if parsed_re.get('file_info'):
    extras_update['file_info'] = parsed_re['file_info']
  else:
    target.source.extras.pop('file_info', None)
  target.apply_mo_overlay(
    MO=mo_0,
    MO_a=mo_a,
    MO_b=mo_b,
    title=_clean_paired_title(parsed_re.get('title', '')),
    root_label='InpOrb (Re + i·Im)',
    filepath=re_path,
    format_id='inporb',
    extras_update=extras_update,
  )
  return target


def are_grids_pairable(g1, g2):
  if (not isinstance(g1, Grid)) or (not isinstance(g2, Grid)):
    return False
  if (g1.raw_ngrid != g2.raw_ngrid) or (g1.pbc != g2.pbc) or (g1.nMO != g2.nMO) or (g1.nMO == 0):
    return False
  if (not np.allclose(g1.origin, g2.origin, atol=1e-4)):
    return False
  if (not np.allclose(g1.step_matrix, g2.step_matrix, atol=1e-5)):
    return False
  if (len(g1.centers) != len(g2.centers)):
    return False
  if ([c['Z'] for c in g1.centers] != [c['Z'] for c in g2.centers]):
    return False
  if g1.centers:
    xyz1 = np.array([c['xyz'] for c in g1.centers], dtype=np.float64)
    xyz2 = np.array([c['xyz'] for c in g2.centers], dtype=np.float64)
    if (not np.allclose(xyz1, xyz2, atol=1e-3)):
      return False
  return True


def combine_re_im_grids(grid_re, grid_im):
  if (not are_grids_pairable(grid_re, grid_im)):
    raise ValueError('Real and imaginary volumetric grids do not have matching dimensions, geometry, or volume counts')
  provider = PairedVolumeProvider(
    grid_re._volume_provider,
    grid_im._volume_provider,
    eps=np.finfo(float).eps,
  )
  volumes = []
  for v_re in grid_re.MO:
    vc = dict(v_re)
    vc['label'] = _clean_paired_title(vc.get('label', '')) or vc.get('label', '')
    vc['complex'] = True
    volumes.append(vc)
  extras = dict(grid_re.source.extras)
  extras['paired_im_filepath'] = grid_im.file
  src = SourceInfo(
    filepath=grid_re.file,
    format_id=grid_re.type,
    basis_filepath=grid_re.source.basis_filepath,
    basis_format_id=grid_re.source.basis_format_id,
    is_overlay=False,
    extras=extras,
  )
  return Grid(
    centers=grid_re.centers,
    ngrid=grid_re.raw_ngrid,
    origin=grid_re.origin,
    step_matrix=grid_re.step_matrix,
    volumes=volumes,
    volume_provider=provider,
    title=_clean_paired_title(grid_re.title),
    irrep=grid_re.irrep,
    source=src,
    pbc=grid_re.pbc,
    lattice=grid_re.lattice,
    periodic_endpoints=grid_re.periodic_endpoints,
  )
