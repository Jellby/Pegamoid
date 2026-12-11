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
from pegamoid.fileio.hdf5 import HDF5_READER, HDF5_WRITER
from pegamoid.fileio.fchk import FCHK_READER
from pegamoid.fileio.molden import MOLDEN_READER
from pegamoid.fileio.orca_json import ORCA_JSON_READER
from pegamoid.fileio.wfn import WFX_READER, WFN_READER
from pegamoid.fileio.inporb import INPORB_READER, INPORB_WRITER, create_index
from pegamoid.fileio.molcas_grid import LUSCUS_READER, MOLCAS_GRID_READER
from pegamoid.fileio.xsf import XSF_READER
from pegamoid.fileio.vasp import VASP_READER
from pegamoid.fileio.cube import CUBE_READER, CUBE_WRITER, write_cube_file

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
  ft1 = detect_format(f1)
  ft2 = detect_format(f2)
  r1 = get_reader(ft1) if ft1 else None
  r2 = get_reader(ft2) if ft2 else None
  if ((r1 is not None) and (r1.kind == 'overlay')) and ((r2 is not None) and (r2.kind != 'overlay')):
    return (f2, f1)
  if (r2 is not None) and (r2.kind == 'orbitals') and ((r1 is None) or (r1.kind != 'orbitals')):
    return (f2, f1)
  return (f1, f2)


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
  TREXIO_READER, HDF5_READER, FCHK_READER, MOLDEN_READER,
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
  'detect_format', 'read_file', 'write_file',
  'get_overwrite_writer', 'can_overwrite', 'overwrite_file',
  'order_cli_files', 'get_open_dialog_filter', 'get_save_dialog_filter',
  'create_index', 'write_cube_file',
]
