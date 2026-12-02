################################################################################
# Background QThread workers for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import traceback
from itertools import zip_longest
import numpy as np
from vtk.util import numpy_support

from pegamoid.importqt import Qt, QThread, QApplication
from pegamoid.functions import list_pad
from pegamoid.orbitals import Orbitals, Grid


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
    super().__init__(*args, **kwargs)
    self.orbitals = None
    self.error = None
  def run(self):
    if ((self.filename is None) or (self.ftype is None)):
      return
    if (self.ftype in ['hdf5', 'molden']):
      try:
        self.orbitals = Orbitals(self.filename, self.ftype)
      except Exception as e:
        self.error = 'Error processing {0} file {1}:\n{2}'.format(self.ftype, self.filename, e)
        traceback.print_exc()
    elif (self.ftype in ['inporb']):
      self.error = self.parent().orbitals.read_inporb_MO(self.filename)
      if (self.error == True):
        self.error = None
        self.orbitals = self.parent().orbitals
    elif (self.ftype in ['grid', 'luscus', 'cube']):
      try:
        self.orbitals = Grid(self.filename, self.ftype)
      except Exception as e:
        self.error = 'Error processing {0} file {1}:\n{2}'.format(self.ftype, self.filename, e)
        traceback.print_exc()


class ComputeVolume(Worker):
  def __init__(self, *args, **kwargs):
    self.cache = kwargs.pop('cache', None)
    self.dens_type = kwargs.pop('dens_type', '')
    super().__init__(*args, **kwargs)
    self.data = None
  def run(self):
    if (self.parent() is None):
      return
    print_func = self.parent().setStatus
    orb = self.parent().orbital
    x, y, z = numpy_support.vtk_to_numpy(self.parent().xyz.GetOutput().GetPoints().GetData()).T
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
    elif ((orb in [0, -1]) or (orb <= -3)):
      a_and_b = False
      trans = False
      list_pad(mask, len(self.parent().orbitals.MO_a), True)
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
      self.data = self.parent().orbitals.dens(x, y, z, self.cache, precomp=precomp,
                                              mask=mask, spin=a_and_b, trans=trans, callback=print_func, interrupt=self.parent().interrupt)
    elif (orb == -2):
      if (self.parent().num_laplacian):
        ngrid = [0, 0, 0]
        self.parent().xyz.GetInput().GetDimensions(ngrid)
        data = self.parent().orbitals.dens(x, y, z, self.cache, precomp=precomp,
                                           mask=mask, callback=print_func, interrupt=self.parent().interrupt).reshape(ngrid[::-1])
        # Get the actual lengths of the possibly transformed axes
        c0 = np.array([x[0], y[0], z[0]])
        n = ngrid[0]-1
        c1 = np.array([x[n], y[n], z[n]])-c0
        n = ngrid[0]*(ngrid[1]-1)
        c2 = np.array([x[n], y[n], z[n]])-c0
        n = ngrid[0]*ngrid[1]*(ngrid[2]-1)
        c3 = np.array([x[n], y[n], z[n]])-c0
        matrix = np.vstack((c3[::-1], c2[::-1], c1[::-1])).T
        data = self.parent().orbitals.laplacian(matrix, data).T
        self.data = data
      else:
        self.data = self.parent().orbitals.dens(x, y, z, self.cache, precomp=precomp,
                                                mask=mask, lapl=True, callback=print_func, interrupt=self.parent().interrupt)
    else:
      mo_precomp = self.parent().get_mo_precomp()
      self.data = self.parent().orbitals.mo(orb-1, x, y, z, spin, self.cache, precomp=mo_precomp, callback=print_func, interrupt=self.parent().interrupt)
