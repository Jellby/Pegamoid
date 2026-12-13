################################################################################
# Background QThread workers for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import time
import traceback
from itertools import zip_longest
import numpy as np

from pegamoid.importqt import Qt, QtCore, QThread, QApplication
from pegamoid.vtk_tools import numpy_support
from pegamoid.functions import list_pad, _ESP_ORB_BASE
from pegamoid.fileio import FormatError, read_files

_Signal = getattr(QtCore, 'Signal', None) or getattr(QtCore, 'pyqtSignal')


class Initializer(QThread):
  def run(self):
    self.parent().vtkWidget.Initialize()


class Worker(QThread):
  def __init__(self, *args, **kwargs):
    self.disable_list = kwargs.pop('disable_list', [])
    super().__init__(*args, **kwargs)
    self.qApp = QApplication.instance()
    self.selected = None
    self.started.connect(self.disable_widgets)
    self.finished.connect(self.restore_widgets)
  def disable_widgets(self):
    self.selected = self.qApp.focusWidget()
    self.status = [i.isEnabled() for i in self.disable_list]
    for i in self.disable_list:
      i.setEnabled(False)
  def restore_widgets(self):
    for i,s in zip(self.disable_list, self.status):
      i.setEnabled(s)
    if ((self.qApp.focusWidget() is None) and (self.selected is not None)):
      self.selected.setFocus(Qt.OtherFocusReason)


class FileRead(Worker):
  def __init__(self, *args, **kwargs):
    self.filename = kwargs.pop('filename', None)
    self.ftype = kwargs.pop('ftype', None)
    self.paired_im_filename = kwargs.pop('paired_im_filename', None)
    self.basis_filename = kwargs.pop('basis_filename', None)
    self.basis_ftype = kwargs.pop('basis_ftype', None)
    self.strict_pair = bool(kwargs.pop('strict_pair', False))
    self.fallback_filename = kwargs.pop('fallback_filename', None)
    super().__init__(*args, **kwargs)
    self.orbitals = None
    self.error = None
    self.paired_ok = False

  def run(self):
    if ((self.filename is None) or (self.ftype is None)):
      return
    parent = self.parent()
    cur_orb = getattr(parent, 'orbitals', None) if (parent is not None) else None
    try:
      self.orbitals, self.paired_ok = read_files(
        self.filename, self.ftype, paired_im_filename=self.paired_im_filename,
        basis_filename=self.basis_filename, basis_ftype=self.basis_ftype,
        strict_pair=self.strict_pair, fallback_filename=self.fallback_filename,
        target=cur_orb,
      )
    except FormatError as e:
      self.error = str(e)
    except Exception as e:
      self.error = 'Error processing {0} file {1}:\n{2}'.format(self.ftype, self.filename, e)
      traceback.print_exc()


class ComputeVolume(Worker):
  status_msg = _Signal(str, bool)

  def __init__(self, *args, **kwargs):
    self.cache = kwargs.pop('cache', None)
    self.dens_type = kwargs.pop('dens_type', '')
    self.cond_atoms = tuple(sorted(kwargs.pop('cond_atoms', ()) or ()))
    self.want_surface_esp = bool(kwargs.pop('want_surface_esp', False))
    self.grid_esp_info = kwargs.pop('grid_esp_info', None)
    self.esp_only = bool(kwargs.pop('esp_only', False))
    super().__init__(*args, **kwargs)
    self.data = None
    self.esp_grid_data = None
    self._last_status_t = 0.0

  def _emit_status(self, text, force=False):
    t = time.time()
    if force or (t - self._last_status_t >= 0.05):
      self._last_status_t = t
      self.status_msg.emit(str(text), bool(force))

  def run(self):
    parent = self.parent()
    if (parent is None) or bool(parent.interrupt):
      return
    xyz_flt = parent.xyz
    if (xyz_flt is None) or (xyz_flt.GetOutput() is None) or (xyz_flt.GetOutput().GetPoints() is None):
      return
    print_func = self._emit_status
    orb = parent.orbital
    pts_vtk = xyz_flt.GetOutput().GetPoints()
    pts_key = (id(pts_vtk), int(pts_vtk.GetMTime()), int(pts_vtk.GetNumberOfPoints()))
    xyz_cached = getattr(parent, '_xyz_flat_cache', None)
    if (xyz_cached is not None) and (xyz_cached[0] == pts_key):
      _, x, y, z = xyz_cached
    else:
      pts_np = numpy_support.vtk_to_numpy(pts_vtk.GetData())
      x = np.ascontiguousarray(pts_np[:, 0], dtype=np.float64)
      y = np.ascontiguousarray(pts_np[:, 1], dtype=np.float64)
      z = np.ascontiguousarray(pts_np[:, 2], dtype=np.float64)
      x.setflags(write=False)
      y.setflags(write=False)
      z.setflags(write=False)
      parent._xyz_flat_cache = (pts_key, x, y, z)
    if (self.parent().MO is self.parent().orbitals.MO_b):
      spin = 'b'
    elif (self.parent().MO is self.parent().orbitals.MO_a):
      spin = 'a'
    else:
      spin = 'n'
    if (self.parent()._dens_cache is None):
      precomp = None
    else:
      precomp = [self.parent()._dens_list, self.parent()._dens_cache]
    mask = [o['density'] for o in self.parent().notes]
    if (self.dens_type in ['attachment', 'detachment']):
      l = 0
      if (self.parent().orbitals.MO_b):
        alphaMO = self.parent().orbitals.MO_a
      else:
        alphaMO = self.parent().orbitals.MO
      list_pad(mask, max(len(alphaMO), len(self.parent().orbitals.MO_b)), True)
      for o in [j for i in zip_longest(alphaMO, self.parent().orbitals.MO_b) for j in i]:
        if (o is None):
          continue
        if ((self.dens_type == 'attachment') and (o['occup'] < 0)):
          mask[l] = False
        elif ((self.dens_type == 'detachment') and (o['occup'] > 0)):
          mask[l] = False
        l += 1
    if (orb is None):
      pass
    elif (orb <= _ESP_ORB_BASE):
      if parent.isGrid:
        if (self.grid_esp_info is not None):
          src_idx, inc_nuc = self.grid_esp_info
          print_func('Computing ESP (FFT)...', True)
          self.data = parent.orbitals.esp(src_idx, include_nuc=inc_nuc, interrupt=parent.interrupt)
      else:
        n_mask = (len(parent.orbitals.MO_a) + len(parent.orbitals.MO_b)) if parent.orbitals.MO_b else len(parent.orbitals.MO)
        list_pad(mask, n_mask, True)
        inc_nuc = (self.dens_type != 'esp_diff') and (not parent.orbitals.has_masked_occupied_mos(mask))
        self.data = parent.orbitals.esp(
          x, y, z, mask=mask, include_nuc=inc_nuc, precomp=precomp,
          callback=print_func, interrupt=parent.interrupt
        )
    elif ((orb in [0, -1]) or (orb <= -3)):
      a_and_b = False
      trans = False
      cond_kind = None
      unpaired = (self.dens_type == 'unpaired')
      if unpaired:
        n_pad = (len(parent.orbitals.MO_a) + len(parent.orbitals.MO_b)) if parent.orbitals.MO_b else len(parent.orbitals.MO)
      else:
        n_pad = len(parent.orbitals.MO_a)
      list_pad(mask, n_pad, True)
      if (orb == -1):
        a_and_b = True
      elif (self.dens_type in ['transition', 'unrelaxed']):
        mask = [i for j in zip(mask, mask) for i in j]
        a_and_b = True
        if (self.dens_type == 'transition'):
          trans = True
      elif (self.dens_type == 'hole'):
        mask = [i for j in [[False, k] for k in mask] for i in j]
        a_and_b = True
      elif (self.dens_type == 'particle'):
        mask = [i for j in [[k, False] for k in mask] for i in j]
        a_and_b = True
      elif (self.dens_type in ('conditional_hole', 'conditional_particle')):
        mask = [i for j in zip(mask, mask) for i in j]
        cond_kind = self.dens_type
      if (not self.esp_only):
        self.data = self.parent().orbitals.dens(
          x, y, z, self.cache, precomp=precomp,
          mask=mask, spin=a_and_b, trans=trans,
          cond_kind=cond_kind, cond_atoms=self.cond_atoms,
          unpaired=unpaired,
          callback=print_func, interrupt=self.parent().interrupt,
        )
      if self.want_surface_esp and (not parent.isGrid) and (not bool(parent.interrupt)):
        n_mask = (len(parent.orbitals.MO_a) + len(parent.orbitals.MO_b)) if parent.orbitals.MO_b else len(parent.orbitals.MO)
        list_pad(mask, n_mask, True)
        inc_nuc = not parent.orbitals.has_masked_occupied_mos(mask)
        self.esp_grid_data = parent.orbitals.esp(
          x, y, z, mask=mask, include_nuc=inc_nuc, precomp=precomp,
          callback=print_func, interrupt=parent.interrupt
        )
    else:
      if (not self.esp_only):
        mo_precomp = self.parent().get_mo_precomp()
        self.data = self.parent().orbitals.mo(orb-1, x, y, z, spin, self.cache, precomp=mo_precomp, callback=print_func, interrupt=self.parent().interrupt)
      if self.want_surface_esp and parent.isGrid and (self.grid_esp_info is not None) and (not bool(parent.interrupt)):
        src_idx, inc_nuc = self.grid_esp_info
        print_func('Computing ESP (FFT)...', True)
        parent.orbitals.esp(src_idx, include_nuc=inc_nuc, interrupt=parent.interrupt)
