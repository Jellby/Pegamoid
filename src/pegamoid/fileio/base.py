################################################################################
# Base protocols, descriptors, and parsing helpers for Pegamoid file I/O
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import re
import warnings
import numpy as np

from pegamoid.functions import fortran_float

D_TO_E_BYTES = bytes.maketrans(b'dD', b'EE')
D_TO_E_STR = str.maketrans('dD', 'EE')
_FORTRAN_NUMS_RE = re.compile(r'-?\d*\.\d*(?:[EeDd][+-]?\d+|[+-]\d+)(?!\.)')


def parse_float_text_fast(txt, expected_n=None):
  # Unparsable text (e.g. Fortran numbers without separation) only stops the fast
  # parser with a DeprecationWarning (a ValueError in future NumPy): treat both as
  # failure and use the slower fallback
  try:
    with warnings.catch_warnings():
      warnings.simplefilter('error', DeprecationWarning)
      arr = np.fromstring(txt.translate(D_TO_E_STR), dtype=np.float64, sep=' ')
  except (ValueError, DeprecationWarning):
    arr = None
  if (arr is not None) and ((expected_n is None) or (arr.size == expected_n)):
    return arr
  if ('.' in txt):
    toks = []
    for line in txt.splitlines():
      if re.search(r'\.[^ ]*\.', line):
        toks.extend(_FORTRAN_NUMS_RE.findall(line))
      else:
        toks.extend(line.split())
    if (expected_n is None) or (len(toks) == expected_n):
      return np.array([fortran_float(t) for t in toks], dtype=np.float64)
  return np.array([fortran_float(t) for t in txt.split()], dtype=np.float64)


def find_inporb_offset(f, start_pos):
  f.seek(start_pos)
  head = f.read(8)
  if head.startswith(b'#INPORB'):
    return start_pos
  f.seek(max(0, start_pos - 1))
  chunk_sz = 262144
  needle = b'\n#INPORB'
  overlap = b''
  base_pos = f.tell()
  while True:
    buf = f.read(chunk_sz)
    if (not buf):
      return None
    hay = overlap + buf
    idx = hay.find(needle)
    if (idx >= 0):
      return base_pos - len(overlap) + idx + 1
    base_pos += len(buf)
    overlap = hay[-8:]


def to_single_line_ascii(text):
  s = str(text or '').replace('\r', ' ').replace('\n', ' ')
  s = s.replace(u'–', '-').replace(u'—', '-').replace(u'−', '-').replace(u'→', '->')
  return s.encode('ascii', errors='replace').decode('ascii').strip()


class FormatError(ValueError):
  pass


class BaseStateProvider(object):

  def get_ao_overlap_blocks(self, _ctx=None):
    return None

  def get_state_matrices(self, density, root, wf='SCF', roots=(),
                         base_MO=None, tp_act=(), sdm_available=False, _ctx=None):
    return {'algo': 'non'}

  def get_wfa_orbitals(self, root, wfa_orbs, _ctx=None):
    raise KeyError('WFA orbitals are not available for this provider')

  def get_file_dipole(self, density, root, roots=(), _ctx=None):
    return None


class BaseVolumeProvider(object):

  random_access = False

  def read_volume(self, index, interrupt=False):
    raise NotImplementedError

  def read_volumes(self, indices, interrupt=False):
    vols = []
    for idx in indices:
      vols.append(self.read_volume(idx, interrupt=interrupt))
      if interrupt:
        break
    return vols


class WriterContext(object):

  def __init__(self, in_ao_view=False, has_volume=False):
    self.in_ao_view = bool(in_ao_view)
    self.has_volume = bool(has_volume)


class VolumePayload(object):

  def __init__(self, centers, origin, step_matrix, volume, comment1='', comment2=''):
    self.centers = centers
    self.origin = origin
    self.step_matrix = step_matrix
    self.volume = volume
    self.comment1 = comment1
    self.comment2 = comment2


class ReaderSpec(object):

  def __init__(self, format_id, display_name, kind, detect, read,
               extensions=(), priority=50, can_overlay_on=None):
    self.format_id = str(format_id)
    self.display_name = str(display_name)
    self.kind = str(kind) # 'orbitals', 'overlay', or 'grid'
    self.detect = detect
    self.read = read
    self.extensions = tuple(extensions)
    self.priority = int(priority)
    self._can_overlay_on = can_overlay_on

  def can_overlay_on(self, target):
    if (self.kind != 'overlay'):
      return (True, None)
    if (self._can_overlay_on is not None):
      return self._can_overlay_on(target)
    if (target is None):
      return (False, 'Format {0} requires an already loaded basis set'.format(self.display_name))
    return (True, None)


class WriterSpec(object):

  def __init__(self, format_id, display_name, menu_text, tooltip, dialog_title,
               target_kind, can_write, write, extensions=(), shortcut=None,
               supports_overwrite=False, legacy_action_attr=None):
    self.format_id = str(format_id)
    self.display_name = str(display_name)
    self.menu_text = str(menu_text)
    self.tooltip = str(tooltip)
    self.dialog_title = str(dialog_title)
    self.target_kind = str(target_kind) # 'orbitals' or 'volume'
    self._can_write = can_write
    self.write = write
    self.extensions = tuple(extensions)
    self.shortcut = shortcut
    self.supports_overwrite = bool(supports_overwrite)
    self.legacy_action_attr = legacy_action_attr

  def can_write(self, data, context=None):
    ctx = context if (context is not None) else WriterContext()
    return bool(self._can_write(data, ctx))
