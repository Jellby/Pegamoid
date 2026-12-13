################################################################################
# Pluggable file format registry and I/O dispatch for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
from collections import OrderedDict

from pegamoid.fileio.base import (
  FormatError, ReaderSpec, WriterSpec, WriterContext, VolumePayload,
  BaseStateProvider, BaseVolumeProvider,
)
from pegamoid.fileio.trexio import TREXIO_READER
from pegamoid.fileio.pyscf import PYSCF_READER
from pegamoid.fileio.hdf5 import HDF5_READER, HDF5_WRITER
from pegamoid.fileio.fchk import FCHK_READER
from pegamoid.fileio.molden import MOLDEN_READER, apply_single_molden_re_im_pairing
from pegamoid.fileio.orca_json import ORCA_JSON_READER
from pegamoid.fileio.wfn import WFX_READER, WFN_READER
from pegamoid.fileio.inporb import INPORB_READER, INPORB_WRITER, create_index, parse_inporb_mos
from pegamoid.fileio.molcas_grid import LUSCUS_READER, MOLCAS_GRID_READER
from pegamoid.fileio.xsf import XSF_READER
from pegamoid.fileio.vasp import VASP_READER
from pegamoid.fileio.cube import CUBE_READER, CUBE_WRITER, write_cube_file
from pegamoid.fileio.paired import (
  PAIRABLE_FORMATS, infer_re_im_role, detect_re_im_companion, order_re_im_pair,
  format_paired_display_path, are_orbitals_pairable, combine_re_im_orbitals,
  are_inporb_mos_pairable, apply_paired_inporb_overlay,
  are_grids_pairable, combine_re_im_grids,
)

_READERS = OrderedDict()
_WRITERS = OrderedDict()


def register_reader(spec):
  if (not isinstance(spec, ReaderSpec)):
    raise TypeError('Expected a ReaderSpec instance')
  _READERS[spec.format_id] = spec


def unregister_reader(format_id):
  return _READERS.pop(str(format_id), None)


def get_reader(format_id):
  return _READERS.get(str(format_id))


def get_readers(kind=None):
  readers = sorted(_READERS.values(), key=lambda r: r.priority)
  if (kind is not None):
    if isinstance(kind, (tuple, list, set)):
      readers = [r for r in readers if (r.kind in kind)]
    else:
      readers = [r for r in readers if (r.kind == kind)]
  return readers


def register_writer(spec):
  if (not isinstance(spec, WriterSpec)):
    raise TypeError('Expected a WriterSpec instance')
  _WRITERS[spec.format_id] = spec


def unregister_writer(format_id):
  return _WRITERS.pop(str(format_id), None)


def get_writer(format_id):
  return _WRITERS.get(str(format_id))


def get_writers(target_kind=None):
  writers = list(_WRITERS.values())
  if (target_kind is not None):
    writers = [w for w in writers if (w.target_kind == target_kind)]
  return writers


# Detect the format of an input file (or directory dataset such as TREXIO text):
# returns None if missing/unreadable, registered format_id on match, or 'unknown'
def detect_format(filepath):
  if (not filepath) or (not os.path.exists(filepath)):
    return None
  if os.path.isdir(filepath):
    head_bytes = b''
  elif os.path.isfile(filepath):
    try:
      with open(filepath, 'rb') as f:
        head_bytes = f.read(8192)
    except OSError:
      return None
  else:
    return None
  for reader in get_readers():
    try:
      if reader.detect(filepath, head_bytes):
        return reader.format_id
    except Exception:
      pass
  return 'unknown'


# Read a standalone file or apply an overlay file onto `target`
def read_file(filepath, ftype=None, target=None):
  if (ftype is None):
    ftype = detect_format(filepath)
  if (ftype is None):
    raise FileNotFoundError('File {0} not found'.format(filepath))
  if (ftype == 'unknown'):
    raise FormatError('Format of {0} not recognized'.format(filepath))
  reader = get_reader(ftype)
  if (reader is None):
    raise FormatError('No reader registered for format {0}'.format(ftype))
  if (reader.kind == 'overlay'):
    ok, err = reader.can_overlay_on(target)
    if (not ok):
      raise FormatError(err or 'Cannot load {0} without a compatible basis set'.format(filepath))
  return reader.read(filepath, target=target)


# Write data using the specified registered writer
def write_file(format_id, filepath, payload, **kwargs):
  writer = get_writer(format_id)
  if (writer is None):
    raise ValueError('No writer registered for format {0}'.format(format_id))
  writer.write(filepath, payload, **kwargs)


# Read a file, optionally on top of a basis file and/or paired with an imaginary
# companion; returns (data, paired_ok)
def read_files(filename, ftype=None, paired_im_filename=None, basis_filename=None, basis_ftype=None,
               strict_pair=False, fallback_filename=None, target=None):
  from pegamoid.orbitals import Orbitals, Grid
  if (ftype is None):
    ftype = detect_format(filename)
  target_orb = target
  if (basis_filename is not None):
    target_orb = read_file(basis_filename, ftype=basis_ftype, target=None)
  if (paired_im_filename is None):
    return (read_file(filename, ftype=ftype, target=target_orb), False)
  if (ftype == 'inporb'):
    p_re = parse_inporb_mos(filename, target=target_orb)
    p_im = parse_inporb_mos(paired_im_filename, target=target_orb)
    if are_inporb_mos_pairable(p_re, p_im):
      return (apply_paired_inporb_overlay(target_orb, filename, paired_im_filename, p_re, p_im), True)
    if strict_pair:
      raise FormatError('Selected real and imaginary InpOrb files do not have matching orbital counts.')
    return (read_file(fallback_filename or filename, ftype=ftype, target=target_orb), False)
  obj_re = read_file(filename, ftype=ftype, target=target_orb)
  obj_im = read_file(paired_im_filename, ftype=ftype, target=target_orb)
  if isinstance(obj_re, Orbitals) and are_orbitals_pairable(obj_re, obj_im):
    return (combine_re_im_orbitals(obj_re, obj_im), True)
  if isinstance(obj_re, Grid) and are_grids_pairable(obj_re, obj_im):
    return (combine_re_im_grids(obj_re, obj_im), True)
  if strict_pair:
    raise FormatError(
      'Selected real and imaginary files do not have matching geometry, basis/grid dimensions, or orbital counts.'
    )
  fb = fallback_filename or filename
  return ((obj_im if (fb == paired_im_filename) else obj_re), False)


# Non-interactive loading of 1..3 files, as given on the command line:
# a single file, a basis file plus an overlay, a real/imaginary pair, or a basis
# file plus a real/imaginary InpOrb pair. With pair='auto' a companion file
# (e.g. *.Re -> *.Im) is used if found; pair='never' disables this.
def load_files(paths, pair='auto', target=None):
  ordered = order_cli_file_list([os.path.abspath(str(p)) for p in paths if p])
  if (not ordered) or (len(ordered) > 3):
    raise ValueError('Between 1 and 3 files must be given')
  ftypes = []
  for p in ordered:
    ft = detect_format(p)
    if (ft is None):
      raise FileNotFoundError('File {0} not found'.format(p))
    if (ft == 'unknown') or (get_reader(ft) is None):
      raise FormatError('Format of {0} not recognized'.format(p))
    ftypes.append(ft)
  readers = [get_reader(ft) for ft in ftypes]
  auto = (pair != 'never')

  if (len(ordered) == 3):
    if (not ((readers[0].kind == 'orbitals') and (ftypes[1] == ftypes[2] == 'inporb'))):
      raise FormatError('Opening 3 files requires one basis/HDF5 file and two matching real/imaginary InpOrb files.')
    re_f, im_f, _ = order_re_im_pair(ordered[1], ordered[2])
    return read_files(re_f, ftypes[1], paired_im_filename=im_f, basis_filename=ordered[0],
                      basis_ftype=ftypes[0], strict_pair=True)[0]

  if (len(ordered) == 2):
    if (readers[0].kind == 'orbitals') and (readers[1].kind == 'overlay'):
      if auto and (ftypes[1] in PAIRABLE_FORMATS):
        role, comp = detect_re_im_companion(ordered[1])
        if (comp is not None):
          re_f, im_f = (ordered[1], comp) if (role == 're') else (comp, ordered[1])
          return read_files(re_f, ftypes[1], paired_im_filename=im_f, basis_filename=ordered[0],
                            basis_ftype=ftypes[0], fallback_filename=ordered[1])[0]
      return read_files(ordered[1], ftypes[1], basis_filename=ordered[0], basis_ftype=ftypes[0])[0]
    if (ftypes[0] == ftypes[1]) and (ftypes[0] in PAIRABLE_FORMATS):
      re_f, im_f, _ = order_re_im_pair(ordered[0], ordered[1])
      return read_files(re_f, ftypes[0], paired_im_filename=im_f, strict_pair=True, target=target)[0]
    raise FormatError(
      'Cannot open {0} and {1} together: expected either a basis file + InpOrb overlay, or a matching real/imaginary pair of {2} files.'.format(
        os.path.basename(ordered[0]), os.path.basename(ordered[1]), ', '.join(PAIRABLE_FORMATS)
      )
    )

  new = ordered[0]
  if auto and (ftypes[0] in PAIRABLE_FORMATS):
    role, comp = detect_re_im_companion(new)
    if (comp is not None):
      re_f, im_f = (new, comp) if (role == 're') else (comp, new)
      return read_files(re_f, ftypes[0], paired_im_filename=im_f, fallback_filename=new, target=target)[0]
  return read_files(new, ftypes[0], target=target)[0]


# Check whether the currently active file on `data` can be overwritten in place
def get_overwrite_writer(data, context=None):
  if (data is None) or (getattr(data, 'source', None) is None):
    return None
  fmt = data.source.format_id
  fp = data.source.filepath
  if (not fmt) or (not fp):
    return None
  writer = get_writer(fmt)
  if (writer is None) or (not writer.supports_overwrite):
    return None
  if (not writer.can_write(data, context)):
    return None
  return writer


def can_overwrite(data, context=None):
  return (get_overwrite_writer(data, context=context) is not None)


def overwrite_file(data, context=None, **kwargs):
  writer = get_overwrite_writer(data, context=context)
  if (writer is None):
    raise ValueError('Current file cannot be overwritten')
  writer.write(data.source.filepath, data, **kwargs)


# Order two CLI file arguments so standalone basis files are loaded before overlay files
def order_cli_files(f1, f2):
  if (not f2):
    return (f1, None)
  ordered = order_cli_file_list([f1, f2])
  return (ordered[0], ordered[1] if (len(ordered) > 1) else None)


# Order 1..3 CLI file arguments so standalone orbital/basis files precede overlays
def order_cli_file_list(paths):
  valid = [str(p) for p in (paths or ()) if p]
  if (len(valid) <= 1):
    return valid

  def _rank(fp):
    ft = detect_format(fp)
    r = get_reader(ft) if ft else None
    if (r is None):
      return 2
    if (r.kind == 'orbitals'):
      return 0
    if (r.kind == 'grid'):
      return 1
    return 3 # overlay last

  indexed = sorted(enumerate(valid), key=lambda t: (_rank(t[1]), t[0]))
  return [p for _, p in indexed]


# Build QFileDialog filter string for opening files
def get_open_dialog_filter(kind=None, all_files_first=False):
  readers = get_readers(kind=kind)
  seen_exts = []
  per_fmt = []
  for r in readers:
    if r.extensions:
      for ext in r.extensions:
        if (ext not in seen_exts):
          seen_exts.append(ext)
      per_fmt.append('{0} ({1})'.format(r.display_name, ' '.join(r.extensions)))
  filters = []
  if all_files_first:
    filters.append('All files (*)')
  if seen_exts:
    group_lbl = 'Grid files' if (kind == 'grid') else 'Supported files'
    filters.append('{0} ({1})'.format(group_lbl, ' '.join(seen_exts)))
  filters.extend(per_fmt)
  if (not all_files_first):
    filters.append('All files (*)')
  return ';;'.join(filters)


# Build QFileDialog filter string for saving in a specific format
def get_save_dialog_filter(format_id, all_files_first=True):
  writer = get_writer(format_id)
  if (writer is None) or (not writer.extensions):
    return 'All files (*)'
  fmt_entry = '{0} files ({1})'.format(writer.display_name, ' '.join(writer.extensions))
  if all_files_first:
    return 'All files (*);;{0}'.format(fmt_entry)
  return '{0};;All files (*)'.format(fmt_entry)


for _r in (
  TREXIO_READER, PYSCF_READER, HDF5_READER, FCHK_READER, MOLDEN_READER,
  ORCA_JSON_READER, WFX_READER, WFN_READER, INPORB_READER,
  LUSCUS_READER, MOLCAS_GRID_READER, XSF_READER, VASP_READER, CUBE_READER,
):
  register_reader(_r)

for _w in (HDF5_WRITER, INPORB_WRITER, CUBE_WRITER):
  register_writer(_w)

__all__ = [
  'FormatError', 'ReaderSpec', 'WriterSpec', 'WriterContext', 'VolumePayload',
  'BaseStateProvider', 'BaseVolumeProvider',
  'register_reader', 'unregister_reader', 'get_reader', 'get_readers',
  'register_writer', 'unregister_writer', 'get_writer', 'get_writers',
  'detect_format', 'read_file', 'read_files', 'load_files', 'write_file',
  'get_overwrite_writer', 'can_overwrite', 'overwrite_file',
  'order_cli_files', 'order_cli_file_list', 'get_open_dialog_filter', 'get_save_dialog_filter',
  'create_index', 'parse_inporb_mos', 'apply_single_molden_re_im_pairing', 'write_cube_file',
  'PAIRABLE_FORMATS', 'infer_re_im_role', 'detect_re_im_companion', 'order_re_im_pair',
  'format_paired_display_path', 'are_orbitals_pairable', 'combine_re_im_orbitals',
  'are_inporb_mos_pairable', 'apply_paired_inporb_overlay',
  'are_grids_pairable', 'combine_re_im_grids',
]
