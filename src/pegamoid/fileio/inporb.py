################################################################################
# OpenMolcas InpOrb overlay reader, generator, and patcher for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
from collections import OrderedDict
from datetime import datetime
from itertools import zip_longest
from socket import gethostname
from tempfile import TemporaryFile
import numpy as np

from pegamoid import __appname__
from pegamoid.functions import wrap_list
from pegamoid.orbitals import Orbitals, is_so_density_label
from pegamoid.fileio.base import FormatError, parse_float_text_fast, ReaderSpec, WriterSpec


def detect_inporb(filepath, head_bytes):
  first_line = head_bytes.splitlines()[0] if head_bytes else b''
  return first_line.startswith(b'#INPORB')


def can_overlay_inporb(target):
  if isinstance(target, Orbitals) and bool(target.source.extras.get('molcas_basis')):
    return (True, None)
  return (False, 'The InpOrb format does not contain basis set information, it must be loaded after an HDF5 file (*.h5)')


# Create an #INDEX section from alpha and beta orbitals
def create_index(MO, MO_b, nMO, old=None):
  index = []
  error = None
  orbs = list(zip_longest(MO, MO_b))
  for si, s in enumerate(nMO):
    index.append('* 1234567890')
    if (old is not None):
      types = list(old[si])
    else:
      types = nMO[s] * [' ']
    i = -1
    for oa, ob in orbs:
      if (oa['sym'] != s):
        continue
      i += 1
      tpa = oa.get('newtype', oa['type']).lower()
      if (ob is None):
        tp = tpa
      else:
        tpb = ob.get('newtype', ob['type']).lower()
        if (tpb == tpa):
          tp = tpa
        elif ((tpa + tpb) in ['is', 'si']):
          tp = '2'
        else:
          error = 'Alpha and beta types differ'
          return (None, error)
      if (tp == '?'):
        o = oa['occup']
        try:
          o += ob['occup']
        except TypeError:
          pass
        tp = 'i' if (o > 1.0) else 's'
      if ('num' in oa):
        types[oa['num'] - 1] = tp
      else:
        types[i] = tp
    types = ''.join(types)
    for j, l in enumerate(wrap_list(types, 10, '{}')):
      index.append('{0} {1}'.format(str(j)[-1], l))
  return (index, error)


def parse_inporb_mos(filepath, target):
  ok, err = can_overlay_inporb(target)
  if (not ok):
    raise FormatError(err)

  sections = {}
  format_version = None
  with open(filepath, 'r') as f:
    line = f.readline()
    if line.startswith('#INPORB'):
      hdr_toks = line.split()
      if (len(hdr_toks) >= 2):
        format_version = hdr_toks[1].strip()
    while ((not line.startswith('#INFO')) and (line != '')):
      line = f.readline()
    if (not line.startswith('#INFO')):
      raise FormatError('No INFO section')
    sections['INFO'] = True
    line = str(f.readline()).strip()
    title = line.lstrip('*')
    uhf, nsym, _ = (int(i) for i in f.readline().split())
    N_bas = np.array([int(i) for i in f.readline().split()])
    nMO = np.array([int(i) for i in f.readline().split()])
    irrep = target.irrep
    if (not np.array_equal(N_bas, target.N_bas)):
      # Allow files with desymmetrized orbitals (e.g. NTOrb.SO)
      if ((len(N_bas) == 1) and (N_bas[0] == sum(target.N_bas))):
        irrep = ['?']
      else:
        raise FormatError('Incompatible InpOrb data')
    tot_mo = int(sum(nMO))
    tot_bas = int(sum(N_bas))
    # OpenMolcas DO_AOTDMNTO (NTORB.SO.*) writes NSYM=1 headers while keeping
    # orbital coefficients in the concatenated symmetry-adapted SO basis
    is_sonto_sym = (
      (len(N_bas) == 1)
      and (len(target.N_bas) > 1)
      and (target.mat is not None)
      and ('spin-orbit natural transition orbitals' in title.strip().lower())
    )
    has_sym = ((len(N_bas) > 1) or is_sonto_sym) and (target.mat is not None)

    mo_primary = [{} for _ in range(tot_mo)]
    mo_beta = [{} for _ in range(tot_mo)] if uhf else []
    ii = [int(sum(N_bas[:i])) for i in range(len(N_bas))]
    jj = [int(sum(nMO[:i])) for i in range(len(nMO))]
    occ_vals = None
    uocc_vals = None
    ene_vals = None
    uene_vals = None

    def _read_section_data_lines():
      data_lines = []
      append = data_lines.append
      nxt = f.readline()
      while (nxt != '') and (not nxt.startswith('#')):
        if (not nxt.lstrip().startswith('*')):
          append(nxt)
        nxt = f.readline()
      return (''.join(data_lines), nxt)

    def _assign_orb_blocks(target_mos, raw_txt, count_list):
      expected = sum(int(b) * int(cnt) for b, cnt in zip(N_bas, count_list))
      vals = parse_float_text_fast(raw_txt, expected_n=expected)
      pos = 0
      for i_b, j_m, b_sz, cnt, sym_lbl in zip(ii, jj, N_bas, count_list, irrep):
        b_sz = int(b_sz)
        cnt = int(cnt)
        blk_n = cnt * b_sz
        if (cnt > 0):
          if (b_sz > 0):
            sub_2d = vals[pos:pos + blk_n].reshape(cnt, b_sz)
            if has_sym:
              full_2d = np.dot(sub_2d, np.ascontiguousarray(target.mat[:, i_b:i_b + b_sz].T))
            else:
              full_2d = np.zeros((cnt, tot_bas), dtype=np.float64)
              full_2d[:, i_b:i_b + b_sz] = sub_2d
            for loc_k, orb in enumerate(target_mos[j_m:j_m + cnt]):
              orb['sym'] = sym_lbl
              orb['coeff'] = full_2d[loc_k].copy()
          else:
            for orb in target_mos[j_m:j_m + cnt]:
              orb['sym'] = sym_lbl
              orb['coeff'] = np.zeros(tot_bas, dtype=np.float64)
        pos += blk_n

    line = f.readline()
    while (line != ''):
      while ((not line.startswith('#')) and (line != '')):
        line = f.readline()
      if (line == ''):
        break
      if line.startswith('#ORB'):
        sections['ORB'] = True
        raw_txt, line = _read_section_data_lines()
        _assign_orb_blocks(mo_primary, raw_txt, nMO)
      elif line.startswith('#UORB'):
        sections['UORB'] = True
        raw_txt, line = _read_section_data_lines()
        if uhf:
          _assign_orb_blocks(mo_beta, raw_txt, nMO)
      elif line.startswith('#OCC'):
        sections['OCC'] = True
        raw_txt, line = _read_section_data_lines()
        occ_vals = parse_float_text_fast(raw_txt, expected_n=tot_mo)
      elif line.startswith('#UOCC'):
        sections['UOCC'] = True
        raw_txt, line = _read_section_data_lines()
        if uhf:
          uocc_vals = parse_float_text_fast(raw_txt, expected_n=tot_mo)
      elif line.startswith('#ONE'):
        sections['ONE'] = True
        raw_txt, line = _read_section_data_lines()
        ene_vals = parse_float_text_fast(raw_txt, expected_n=tot_mo)
      elif line.startswith('#UONE'):
        sections['UONE'] = True
        raw_txt, line = _read_section_data_lines()
        if uhf:
          uene_vals = parse_float_text_fast(raw_txt, expected_n=tot_mo)
      elif line.startswith('#INDEX'):
        sections['INDEX'] = True
        idx = ''
        for i, _, n in zip(jj, N_bas, nMO):
          f.readline()
          while (len(idx) < i + n):
            idx += f.readline().split()[1]
        for i, o in enumerate(mo_primary):
          o['type'] = idx[i].upper()
          o.pop('newtype', None)
        for i, o in enumerate(mo_beta):
          o['type'] = idx[i].upper()
          o.pop('newtype', None)
        line = f.readline()
      else:
        line = f.readline()

    if sections.get('ORB'):
      if (uhf and (not sections.get('UORB'))):
        raise FormatError('No UORB section')
    else:
      raise FormatError('No ORB section')

    if sections.get('OCC'):
      if (uhf and (not sections.get('UOCC'))):
        raise FormatError('No UOCC section')
      for o, v in zip(mo_primary, occ_vals.tolist()):
        o['occup'] = v
      if uhf:
        for o, v in zip(mo_beta, uocc_vals.tolist()):
          o['occup'] = v
    else:
      for o in mo_primary + mo_beta:
        o['occup'] = 0.0

    if sections.get('ONE'):
      if (uhf and (not sections.get('UONE'))):
        raise FormatError('No UONE section')
      for o, v in zip(mo_primary, ene_vals.tolist()):
        o['ene'] = v
      if uhf:
        for o, v in zip(mo_beta, uene_vals.tolist()):
          o['ene'] = v
    else:
      for o in mo_primary + mo_beta:
        o['ene'] = 0.0

    if (not sections.get('INDEX')):
      for o in mo_primary + mo_beta:
        o['type'] = '?'
        o.pop('newtype', None)

  if mo_beta:
    mo_0, mo_a, mo_b = ([], mo_primary, mo_beta)
  else:
    mo_0, mo_a, mo_b = (mo_primary, [], [])

  fi = {}
  t_low = title.lower()
  if ('pegamoid' in t_low):
    fi['program'] = 'Pegamoid'
  elif ('molcas' in t_low) or ('rasscf' in t_low) or ('scf orbitals' in t_low) or ('localized orbitals' in t_low):
    fi['program'] = 'OpenMolcas'
  if format_version:
    fi['format_version'] = format_version
  nmo_list = [int(x) for x in nMO.tolist()]
  if nmo_list:
    fi['n_mo'] = nmo_list
  if uhf:
    fi['details'] = [('UHF flag', 'Yes')]

  return {
    'MO': mo_0,
    'MO_a': mo_a,
    'MO_b': mo_b,
    'title': title,
    'file_info': fi,
  }


def read_inporb(filepath, target=None):
  parsed = parse_inporb_mos(filepath, target=target)
  target.source.extras.pop('paired_im_filepath', None)
  extras_update = {'inporb_patch_source': (filepath, 0)}
  if ('basis_file_info' not in target.source.extras) and ('file_info' in target.source.extras):
    extras_update['basis_file_info'] = dict(target.source.extras['file_info'])
  if parsed.get('file_info'):
    extras_update['file_info'] = parsed['file_info']
  else:
    target.source.extras.pop('file_info', None)
  target.apply_mo_overlay(
    MO=parsed['MO'],
    MO_a=parsed['MO_a'],
    MO_b=parsed['MO_b'],
    title=parsed['title'],
    root_label='InpOrb',
    filepath=filepath,
    format_id='inporb',
    extras_update=extras_update,
  )
  return target


# Generate a standalone #INPORB 2.2 file from an Orbitals object
def create_inporb(filepath, orbitals, active_mo=None, source_label=None):
  nMO_map = OrderedDict()
  for i, n in zip(orbitals.irrep, orbitals.N_bas):
    nMO_map[i] = n
  uhf = (len(orbitals.MO_b) > 0) and (active_mo is not orbitals.MO)
  if uhf:
    alphaMO = orbitals.MO_a
    index, error = create_index(alphaMO, orbitals.MO_b, nMO_map)
  else:
    alphaMO = orbitals.MO
    index, error = create_index(alphaMO, [], nMO_map)
  if (index is None):
    if (error is not None):
      raise ValueError(error)
    return

  has_sym = (len(orbitals.N_bas) > 1) and (orbitals.mat is not None)
  sym = np.linalg.inv(orbitals.mat) if has_sym else None
  nMO = [(sum(orbitals.N_bas[:i]), sum(orbitals.N_bas[:i + 1])) for i in range(len(orbitals.N_bas))]
  fmt5_full = (' ' + ' '.join(['{:21.14E}'] * 5) + '\n').format
  hdr_orb_fmt = '* ORBITAL{0:5d}{1:5d}\n'.format
  src_name = source_label if (source_label is not None) else orbitals.file

  def _write_orb_section(fh, section_tag, mo_list):
    fh.write(section_tag)
    chunks = []
    append = chunks.append
    for s, (i, j) in enumerate(nMO):
      b = j - i
      if (b <= 0):
        continue
      c_blk = np.array([mo_list[k]['coeff'] for k in range(i, j)], dtype=np.float64)
      s_blk = np.dot(c_blk, np.ascontiguousarray(sym[i:j, :].T)) if has_sym else c_blk[:, i:j]
      full_end = (b // 5) * 5
      rem_fmt = (' ' + ' '.join(['{:21.14E}'] * (b - full_end)) + '\n').format if (full_end < b) else None
      s1 = s + 1
      for loc_k, row in enumerate(s_blk.tolist(), 1):
        append(hdr_orb_fmt(s1, loc_k))
        for p in range(0, full_end, 5):
          append(fmt5_full(*row[p:p + 5]))
        if (rem_fmt is not None):
          append(rem_fmt(*row[full_end:b]))
        if (len(chunks) >= 4096):
          fh.write(''.join(chunks))
          chunks.clear()
    if chunks:
      fh.write(''.join(chunks))

  with open(filepath, 'w') as f:
    f.write('#INPORB 2.2\n')
    f.write('#INFO\n')
    f.write('* File generated by {0} from {1}\n'.format(__appname__, src_name))
    f.write(wrap_list([int(uhf), len(orbitals.N_bas), 0], 3, '{:8d}')[0])
    f.write('\n')
    f.write(wrap_list(orbitals.N_bas, 8, '{:8d}')[0])
    f.write('\n')
    f.write(wrap_list(orbitals.N_bas, 8, '{:8d}')[0])
    f.write('\n')
    f.write('*BC:HOST {0} PID {1} DATE {2}\n'.format(gethostname(), os.getpid(), datetime.now().ctime()))
    _write_orb_section(f, '#ORB\n', alphaMO)
    if uhf:
      _write_orb_section(f, '#UORB\n', orbitals.MO_b)
    f.write('#OCC\n')
    f.write('* OCCUPATION NUMBERS\n')
    for i, j in nMO:
      occ = wrap_list([o['occup'] for o in alphaMO[i:j]], 5, '{:21.14E}', sep=' ')
      f.write(' ' + '\n '.join(occ) + '\n')
    if uhf:
      f.write('#UOCC\n')
      f.write('* Beta OCCUPATION NUMBERS\n')
      for i, j in nMO:
        occ = wrap_list([o['occup'] for o in orbitals.MO_b[i:j]], 5, '{:21.14E}', sep=' ')
        f.write(' ' + '\n '.join(occ) + '\n')
    f.write('#ONE\n')
    f.write('* ONE ELECTRON ENERGIES\n')
    for i, j in nMO:
      ene = wrap_list([o['ene'] for o in alphaMO[i:j]], 10, '{:11.4E}', sep=' ')
      f.write(' ' + '\n '.join(ene) + '\n')
    if uhf:
      f.write('#UONE\n')
      f.write('* Beta ONE ELECTRON ENERGIES\n')
      for i, j in nMO:
        ene = wrap_list([o['ene'] for o in orbitals.MO_b[i:j]], 10, '{:11.4E}', sep=' ')
        f.write(' ' + '\n '.join(ene) + '\n')
    f.write('#INDEX\n')
    f.write('\n'.join(index))
    f.write('\n')


# Copy an existing #INPORB block (at byte_offset), updating #INFO title and #INDEX
def patch_inporb(filepath, data, source_label=None, tmpdir=None):
  patch_info = data.source.extras.get('inporb_patch_source')
  if (not patch_info):
    raise ValueError('No existing InpOrb block available to patch')
  src_file, byte_offset = patch_info
  src_name = source_label if (source_label is not None) else (data.file or src_file)
  same_file = (os.path.abspath(filepath) == os.path.abspath(src_file))

  fo = TemporaryFile(mode='w+', dir=tmpdir) if same_file else open(filepath, 'w')
  try:
    with open(src_file, 'r') as f:
      f.seek(int(byte_offset))
      index = []
      nMO = OrderedDict()
      line = f.readline()
      while (line != ''):
        fo.write(line)
        line = f.readline()
        if line.startswith('#INFO'):
          fo.write(line)
          f.readline()
          fo.write('* File generated by {0} from {1}\n'.format(__appname__, src_name))
          for _ in range(4):
            line = f.readline()
            fo.write(line)
          line = f.readline()
        if line.startswith('#INDEX'):
          fo.write(line)
          index = []
          line = f.readline()
          while (line and (line.lstrip()[:1] not in ['#', '<', ''])):
            if (line[0] == '*'):
              index.append('')
            else:
              index[-1] += line.split()[1]
            line = f.readline()
          for i, l in enumerate(index):
            sym_key = data.irrep[i] if (i < len(data.irrep)) else str(i + 1)
            nMO[sym_key] = len(l)
          break

      alphaMO = data.MO_a if data.MO_b else data.MO
      new_index, error = create_index(alphaMO, data.MO_b, nMO, old=index)
      if (new_index is None):
        if (error is not None):
          raise ValueError(error)
        return
      fo.write('\n'.join(new_index))
      fo.write('\n')

    if same_file:
      fo.seek(0)
      with open(filepath, 'w') as ffo:
        for ln in fo:
          ffo.write(ln)
  finally:
    fo.close()


def can_write_inporb(data, context):
  if (data is None) or context.in_ao_view:
    return False
  if isinstance(data, Orbitals):
    if data.has_complex_mos():
      return False
    if (data.current_orbs is not None) and is_so_density_label(data.current_orbs[0]):
      return False
  if ('inporb_patch_source' in data.source.extras):
    return True
  return isinstance(data, Orbitals) and bool(data.source.extras.get('molcas_basis'))


def write_inporb(filepath, data, active_mo=None, source_label=None, tmpdir=None, **kwargs):
  if ('inporb_patch_source' in data.source.extras):
    patch_inporb(filepath, data, source_label=source_label, tmpdir=tmpdir)
  else:
    create_inporb(filepath, data, active_mo=active_mo, source_label=source_label)


INPORB_READER = ReaderSpec(
  format_id='inporb',
  display_name='OpenMolcas InpOrb',
  kind='overlay',
  detect=detect_inporb,
  read=read_inporb,
  extensions=('*.Inporb', '*.inporb', '*Orb', '*Orb.*'),
  priority=30,
  can_overlay_on=can_overlay_inporb,
)

INPORB_WRITER = WriterSpec(
  format_id='inporb',
  display_name='InpOrb',
  menu_text='Save &InpOrb...',
  tooltip='Save current orbitals in InpOrb format',
  dialog_title='Save InpOrb',
  target_kind='orbitals',
  can_write=can_write_inporb,
  write=write_inporb,
  extensions=('*.Inporb', '*.inporb', '*Orb'),
  shortcut='Ctrl+I',
  supports_overwrite=True,
  legacy_action_attr='saveInpOrbAction',
)
