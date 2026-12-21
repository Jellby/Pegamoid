################################################################################
# Detachable dock widgets for Pegamoid (List, Transformation, Texture)
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import os.path
from functools import partial
from itertools import zip_longest
import numpy as np

from pegamoid.importqt import (
  Qt, QDockWidget, QLabel, QCheckBox, QLineEdit, QMessageBox, uic, exec_qt,
)
from pegamoid.functions import fix_box
from pegamoid.gridspec import align_transform
from pegamoid.vtk_tools import sync_aoi_shader
from pegamoid.widgets import set_tab_order


class ListDock(QDockWidget):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.init_UI()

  def init_UI(self):
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'ListDock.ui'), self)
    self.vbox.setAlignment(Qt.AlignTop)
    self.scroll.setFocusPolicy(Qt.NoFocus)
    self.ready = True
    self.modified = False
    self._list_dirty = False
    self.orbLabels = []
    self.orbCompLabels = []
    self.orbCheckBoxes = []
    self.orbNotes = []
    self._row_mo_refs = []
    self._row_tips = []
    self._comp_populated = False

    self.headComp.setVisible(False)
    self.lowdinBox.toggled.connect(self._on_lowdin_toggled)
    self.filterBox.setButton(u'×')
    self.filterBox.button.setToolTip('Clear orbital composition filter')
    self.filterBox.button.setWhatsThis('Clear the Löwdin composition filter text and show all orbitals.')
    self.filterBox.editingFinished.connect(self._on_filter_edited)
    self.filterBox.button.clicked.connect(self._on_filter_cleared)
    self.filterMinSpin.valueChanged.connect(self._on_filter_min_changed)

    self.allButton.clicked.connect(self.select_all)
    self.activeButton.clicked.connect(self.select_active)
    self.filteredButton.clicked.connect(self.select_filtered)
    self.noneButton.clicked.connect(self.select_none)
    self._update_tab_order()

  def _update_tab_order(self):
    order = [self.lowdinBox, self.filterBox, self.filterMinSpin]
    for c, e in zip(self.orbCheckBoxes, self.orbNotes):
      order.append(c)
      order.append(e)
    order.extend([self.allButton, self.activeButton, self.filteredButton, self.noneButton])
    set_tab_order(order)

  def _on_lowdin_toggled(self, checked):
    p = self.parent()
    if (p is not None) and hasattr(p, 'set_show_lowdin'):
      p.set_show_lowdin(bool(checked))

  def _on_filter_edited(self):
    p = self.parent()
    if (p is not None) and hasattr(p, 'set_composition_filter'):
      p.set_composition_filter(text=self.filterBox.text())

  def _on_filter_cleared(self):
    p = self.parent()
    if (p is not None) and hasattr(p, 'clear_comp_filter'):
      p.clear_comp_filter()

  def _on_filter_min_changed(self, val):
    p = self.parent()
    if (p is not None) and hasattr(p, 'set_composition_filter'):
      p.set_composition_filter(min_pct=int(val))

  def update_filter_enabled(self, enabled):
    p = self.parent()
    show_low = bool(enabled) and (p is not None) and bool(getattr(p, 'show_lowdin', False))
    self.filterRow.setEnabled(bool(enabled))
    self.filterRow.setVisible(bool(enabled))
    self.headComp.setVisible(show_low)
    if (not enabled):
      self.filteredButton.setEnabled(False)

  def _clear_list_widgets(self):
    self.grid.removeWidget(self.spacer)
    for w in self.orbLabels + self.orbCompLabels + self.orbCheckBoxes + self.orbNotes:
      self.grid.removeWidget(w)
      w.hide()
      w.deleteLater()
    self.orbLabels = []
    self.orbCompLabels = []
    self.orbCheckBoxes = []
    self.orbNotes = []
    self._row_mo_refs = []
    self._row_tips = []
    self._comp_populated = False

  def _ensure_comp_populated(self):
    if self._comp_populated or (not self.orbLabels):
      return
    p = self.parent()
    if (p is None) or p.isGrid or (p.orbitals is None):
      return
    alphaMO = p.orbitals.MO_a if p.orbitals.MO_b else p.orbitals.MO
    comp_a = p.orbitals.compute_mo_compositions(mo_list=alphaMO)
    comp_b = p.orbitals.compute_mo_compositions(mo_list=p.orbitals.MO_b) if p.orbitals.MO_b else None
    tips = []
    for i in range(len(self.orbLabels)):
      sum_txt = ''
      tip_txt = ''
      if (i < len(self._row_mo_refs)):
        ch, idx0 = self._row_mo_refs[i]
        src_c = comp_b if (ch == 'b') else comp_a
        if (src_c is not None) and (idx0 < len(src_c['summaries'])):
          sum_txt = src_c['summaries'][idx0]
          tip_txt = src_c['tooltips'][idx0]
      self.orbCompLabels[i].setText(sum_txt)
      self.orbCompLabels[i].setToolTip(tip_txt)
      tips.append(tip_txt)
    self._row_tips = tips
    self._comp_populated = True

  def update_comp_visibility(self):
    p = self.parent()
    show_comp = (p is not None) and (not p.isGrid) and (p.orbitals is not None) and bool(getattr(p, 'show_lowdin', False))
    self.headComp.setVisible(show_comp)
    if self._list_dirty or (not self.orbLabels):
      return
    if show_comp and (not self._comp_populated):
      self._ensure_comp_populated()
    container = self.widget() or self
    was_en = container.updatesEnabled()
    if was_en:
      container.setUpdatesEnabled(False)
    try:
      for i in range(len(self.orbLabels)):
        row_vis = not self.orbLabels[i].isHidden()
        self.orbCompLabels[i].setVisible(row_vis and show_comp)
        tip = (self._row_tips[i] if (i < len(self._row_tips)) else '') if show_comp else ''
        self.orbLabels[i].setToolTip(tip)
    finally:
      if was_en:
        container.setUpdatesEnabled(True)

  def _compute_row_filter_matches(self):
    p = self.parent()
    n_rows = len(self._row_mo_refs)
    if (p is None) or p.isGrid or (p.orbitals is None) or (n_rows == 0):
      return (None, False)
    ftxt = str(getattr(p, '_comp_filter_text', '') or '').strip()
    if (not ftxt):
      return (None, False)
    min_w = float(getattr(p, '_comp_filter_min_pct', 20)) / 100.0
    alphaMO = p.orbitals.MO_a if p.orbitals.MO_b else p.orbitals.MO
    try:
      mask_a, _ = p.orbitals.evaluate_composition_filter(ftxt, min_weight=min_w, mo_list=alphaMO)
      mask_b = p.orbitals.evaluate_composition_filter(ftxt, min_weight=min_w, mo_list=p.orbitals.MO_b)[0] if p.orbitals.MO_b else None
    except ValueError:
      return ([False] * n_rows, True)
    out = []
    for ch, idx0 in self._row_mo_refs:
      if (ch == 'b') and (mask_b is not None) and (idx0 < len(mask_b)):
        out.append(bool(mask_b[idx0]))
      elif (idx0 < len(mask_a)):
        out.append(bool(mask_a[idx0]))
      else:
        out.append(False)
    return (out, True)

  def apply_filter(self):
    p = self.parent()
    is_ao = (p is not None) and hasattr(p, 'is_ao_view') and p.is_ao_view()
    disable_dens = (p is None) or p.isGrid or is_ao
    ftxt = str(getattr(p, '_comp_filter_text', '') or '').strip() if (p is not None) else ''
    has_err = (getattr(p, '_comp_filter_error', None) is not None) if (p is not None) else False
    self.filteredButton.setEnabled((not disable_dens) and bool(ftxt) and (not has_err))
    if self._list_dirty or (not self.orbLabels):
      return
    matches, active = self._compute_row_filter_matches()
    show_comp = (p is not None) and (not p.isGrid) and (p.orbitals is not None) and bool(getattr(p, 'show_lowdin', False))
    if show_comp and (not self._comp_populated):
      self._ensure_comp_populated()
    self.headComp.setVisible(show_comp)
    container = self.widget() or self
    was_en = container.updatesEnabled()
    if was_en:
      container.setUpdatesEnabled(False)
    try:
      for i in range(len(self.orbLabels)):
        vis = True if (not active) else bool(matches[i])
        self.orbLabels[i].setVisible(vis)
        self.orbCompLabels[i].setVisible(vis and show_comp)
        tip = (self._row_tips[i] if (i < len(self._row_tips)) else '') if show_comp else ''
        self.orbLabels[i].setToolTip(tip)
        self.orbCheckBoxes[i].setVisible(vis)
        self.orbNotes[i].setVisible(vis)
    finally:
      if was_en:
        container.setUpdatesEnabled(True)

  def _populate_list_widgets(self):
    self._list_dirty = False
    container = self.widget() or self
    was_en = container.updatesEnabled()
    if was_en:
      container.setUpdatesEnabled(False)
    try:
      self._clear_list_widgets()
      p = self.parent()
      notes = p.notes
      has_comp = (not p.isGrid) and (p.orbitals is not None)
      self.update_filter_enabled(has_comp)
      if (notes is not None):
        is_ao = hasattr(p, 'is_ao_view') and p.is_ao_view()
        disable_dens = p.isGrid or is_ao
        self.allButton.setEnabled(not disable_dens)
        self.activeButton.setEnabled(not disable_dens)
        self.noneButton.setEnabled(not disable_dens)

        row_refs = []
        if has_comp:
          alphaMO = p.orbitals.MO_a if p.orbitals.MO_b else p.orbitals.MO
          if p.orbitals.MO_b:
            n_max = max(len(alphaMO), len(p.orbitals.MO_b))
            for k in range(n_max):
              if (k < len(alphaMO)):
                row_refs.append(('a', k))
              if (k < len(p.orbitals.MO_b)):
                row_refs.append(('b', k))
          else:
            row_refs = [('a', k) for k in range(len(alphaMO))]
        else:
          row_refs = [('n', k) for k in range(len(notes))]
        self._row_mo_refs = row_refs[:len(notes)]

        show_comp = has_comp and bool(getattr(p, 'show_lowdin', False))
        align_center = Qt.AlignCenter
        for i, orb in enumerate(notes):
          l = QLabel(orb['name'])
          self.orbLabels.append(l)

          lc = QLabel('')
          lc.setStyleSheet('color: #444444; padding-left: 4px; padding-right: 4px;')
          lc.setVisible(show_comp)
          self.orbCompLabels.append(lc)

          c = QCheckBox()
          c.setChecked(orb['density'] and (not is_ao))
          c.stateChanged.connect(partial(self.density, i))
          c.setToolTip('Include the orbital in density calculations?')
          c.setWhatsThis('If checked, this orbital is included when computing the electron and spin density.')
          if disable_dens:
            c.setEnabled(False)
          self.orbCheckBoxes.append(c)
          e = QLineEdit()
          e.setText(orb['note'])
          e.editingFinished.connect(partial(self.note, i))
          e.setToolTip('Add free custom note to the orbital')
          e.setWhatsThis('You can write any text as an annotation for the orbital. Notes are saved when exporting to HDF5 format.')
          self.orbNotes.append(e)
          row = i + 1
          self.grid.addWidget(l, row, 0)
          self.grid.addWidget(lc, row, 1)
          self.grid.addWidget(c, row, 2, align_center)
          self.grid.addWidget(e, row, 3)
      self.grid.addWidget(self.spacer, len(self.orbLabels) + 1, 0)
      self._update_tab_order()
      self.apply_filter()
    finally:
      if was_en:
        container.setUpdatesEnabled(True)

  def set_list(self):
    if self.isVisible():
      self._populate_list_widgets()
    else:
      if self.orbLabels:
        self._clear_list_widgets()
      self._list_dirty = True

  def density(self, num, new):
    self.parent().notes[num]['density'] = bool(new)
    self.modified = True
    if (self.ready):
      self.redraw()

  def note(self, num):
    self.parent().notes[num]['note'] = str(self.orbNotes[num].text())

  def select_all(self):
    if self._list_dirty:
      self._populate_list_widgets()
    self.modified = False
    self.ready = False
    for i in self.orbCheckBoxes:
      if (i.isEnabled()):
        i.setChecked(True)
    self.ready = True
    if (self.modified):
      self.redraw()

  def select_active(self):
    if self._list_dirty:
      self._populate_list_widgets()
    self.modified = False
    self.ready = False
    if (self.parent().orbitals.MO_b):
      alphaMO = self.parent().orbitals.MO_a
    else:
      alphaMO = self.parent().orbitals.MO
    for i,o in zip(self.orbCheckBoxes, [j for i in zip_longest(alphaMO, self.parent().orbitals.MO_b) for j in i if (j is not None)]):
      if (i.isEnabled()):
        tp = o['type']
        if ('newtype' in o):
          tp = o['newtype']
        if (tp in ['1', '2', '3']):
          i.setChecked(True)
        else:
          i.setChecked(False)
    self.ready = True
    if (self.modified):
      self.redraw()

  def select_filtered(self):
    if self._list_dirty:
      self._populate_list_widgets()
    matches, active = self._compute_row_filter_matches()
    if (not active) or (matches is None):
      return
    self.modified = False
    self.ready = False
    for cb, ok in zip(self.orbCheckBoxes, matches):
      if cb.isEnabled():
        cb.setChecked(bool(ok))
    self.ready = True
    if self.modified:
      self.redraw()

  def select_none(self):
    if self._list_dirty:
      self._populate_list_widgets()
    self.modified = False
    self.ready = False
    for i in self.orbCheckBoxes:
      if (i.isEnabled()):
        i.setChecked(False)
    self.ready = True
    if (self.modified):
      self.redraw()

  def redraw(self):
    if (self.parent().orbital is not None) and (self.parent().orbital < 1):
      self.parent().build_surface()
    if ((getattr(self.parent(), 'qtaimWindow', None) is not None) and self.parent().qtaimWindow.isVisible()):
      self.parent().qtaimWindow.sync()
    if ((getattr(self.parent(), 'omegaWindow', None) is not None) and self.parent().omegaWindow.isVisible()):
      self.parent().omegaWindow.sync()
    self.modified = False

  def showEvent(self, *args):
    if self._list_dirty:
      self._populate_list_widgets()
    self.parent().listButton.setChecked(True)
    super().showEvent(*args)

  def closeEvent(self, *args):
    self.parent().listButton.setChecked(False)
    super().closeEvent(*args)


class TransformDock(QDockWidget):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.init_UI()
    self.pos = False

  def init_UI(self):
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'TransformDock.ui'), self)
    self.vbox.setAlignment(Qt.AlignTop)

    self.rotXXBox.returnPressed.connect(self.set_transform)
    self.rotXYBox.returnPressed.connect(self.set_transform)
    self.rotXZBox.returnPressed.connect(self.set_transform)
    self.rotYXBox.returnPressed.connect(self.set_transform)
    self.rotYYBox.returnPressed.connect(self.set_transform)
    self.rotYZBox.returnPressed.connect(self.set_transform)
    self.rotZXBox.returnPressed.connect(self.set_transform)
    self.rotZYBox.returnPressed.connect(self.set_transform)
    self.rotZZBox.returnPressed.connect(self.set_transform)
    self.transXBox.returnPressed.connect(self.set_transform)
    self.transYBox.returnPressed.connect(self.set_transform)
    self.transZBox.returnPressed.connect(self.set_transform)
    self.applyButton.clicked.connect(self.set_transform)
    self.alignButton.clicked.connect(self.align)
    self.resetButton.clicked.connect(self.reset)
    self.cancelButton.clicked.connect(self.set_boxes)
    set_tab_order([
      self.rotXXBox, self.rotXYBox, self.rotXZBox,
      self.rotYXBox, self.rotYYBox, self.rotYZBox,
      self.rotZXBox, self.rotZYBox, self.rotZZBox,
      self.transXBox, self.transYBox, self.transZBox,
      self.applyButton, self.alignButton, self.resetButton, self.cancelButton,
    ])

  def set_pos(self):
    if (not self.pos):
      self.move(self.parent().frameGeometry().topLeft() + self.parent().rect().center() - self.rect().center())
      self.pos = True

  def set_boxes(self, value=None):
    if ((value is None) or (type(value) is bool)):
      value = self.parent().transform
    self.rotXXBox.setText('{0}'.format(value[0]))
    self.rotXYBox.setText('{0}'.format(value[1]))
    self.rotXZBox.setText('{0}'.format(value[2]))
    self.rotYXBox.setText('{0}'.format(value[4]))
    self.rotYYBox.setText('{0}'.format(value[5]))
    self.rotYZBox.setText('{0}'.format(value[6]))
    self.rotZXBox.setText('{0}'.format(value[8]))
    self.rotZYBox.setText('{0}'.format(value[9]))
    self.rotZZBox.setText('{0}'.format(value[10]))
    self.transXBox.setText('{0}'.format(value[3]))
    self.transYBox.setText('{0}'.format(value[7]))
    self.transZBox.setText('{0}'.format(value[11]))

  def set_transform(self):
    value = [0]*16
    try:
      value[0]  = self.rotXXBox.text()
      value[1]  = self.rotXYBox.text()
      value[2]  = self.rotXZBox.text()
      value[4]  = self.rotYXBox.text()
      value[5]  = self.rotYYBox.text()
      value[6]  = self.rotYZBox.text()
      value[8]  = self.rotZXBox.text()
      value[9]  = self.rotZYBox.text()
      value[10] = self.rotZZBox.text()
      value[3]  = self.transXBox.text()
      value[7]  = self.transYBox.text()
      value[11] = self.transZBox.text()
      value[15] = 1.0
      transform = [float(i) for i in value]
      vec = np.array(transform).reshape((4,4))[0:3,0:3]
      if (abs(np.linalg.det(vec)) < 1e-6):
        self.parent().show_error('The matrix is singular')
        return
      self.parent().transform = transform
    except:
      self.set_boxes()

  def align(self):
    value = align_transform(self.parent().orbitals)
    self.set_boxes(np.round(value.flatten(), decimals=6).tolist())
    return value

  def reset(self):
    value = np.eye(4).flatten().tolist()
    self.set_boxes(value)

  def set_enabled(self, value):
    self.rotLabel.setEnabled(value)
    self.rotXXBox.setReadOnly(not value)
    self.rotXYBox.setReadOnly(not value)
    self.rotXZBox.setReadOnly(not value)
    self.rotYXBox.setReadOnly(not value)
    self.rotYYBox.setReadOnly(not value)
    self.rotYZBox.setReadOnly(not value)
    self.rotZXBox.setReadOnly(not value)
    self.rotZYBox.setReadOnly(not value)
    self.rotZZBox.setReadOnly(not value)
    self.transLabel.setEnabled(value)
    self.transXBox.setReadOnly(not value)
    self.transYBox.setReadOnly(not value)
    self.transZBox.setReadOnly(not value)
    self.applyButton.setEnabled(value)
    self.alignButton.setEnabled(value)
    self.resetButton.setEnabled(value)
    self.cancelButton.setEnabled(value)

  def showEvent(self, *args):
    getattr(self.parent(), '_default_float_docks', set()).discard(self)
    self.parent().transformButton.setChecked(True)
    super().showEvent(*args)

  def closeEvent(self, *args):
    self.parent().transformButton.setChecked(False)
    super().closeEvent(*args)


class TextureDock(QDockWidget):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._ambient = None
    self._diffuse = None
    self._dpower = None
    self._specular = None
    self._power = None
    self._shift = None
    self._transparency = None
    self._fresnel = None
    self._interpolation = None
    self._representation = None
    self._size = None
    self._negcolor = (0, 0, 0)
    self._zerocolor = (0, 0, 0)
    self._poscolor = (0, 0, 0)
    self._negicolor = (0, 0, 0)
    self._posicolor = (0, 0, 0)
    self._specularcolor = (0, 0, 0)
    self._transparency_warning = False
    self.init_UI()
    self.pos = False

  def init_UI(self):
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'TextureDock.ui'), self)
    self.vbox.setAlignment(Qt.AlignTop)
    self.interpolationLayout.setAlignment(Qt.AlignLeft)
    self.representationLayout.setAlignment(Qt.AlignLeft)
    self.colorsLayout.setAlignment(Qt.AlignLeft)
    self.presets2Layout.setAlignment(Qt.AlignLeft)
    self._max_spec = 5
    self.negColorButton.set_color(self._negcolor)
    self.zeroColorButton.set_color(self._zerocolor)
    self.posColorButton.set_color(self._poscolor)
    self.negiColorButton.set_color(self._negicolor)
    self.posiColorButton.set_color(self._posicolor)
    self.specColorButton.set_color(self._specularcolor)

    self.ambientSlider.valueChanged.connect(self.ambientSlider_changed)
    self.ambientBox.textChanged.connect(partial(self.ambientBox_changed, False))
    self.ambientBox.editingFinished.connect(partial(self.ambientBox_changed, True))
    self.diffuseSlider.valueChanged.connect(self.diffuseSlider_changed)
    self.diffuseBox.textChanged.connect(partial(self.diffuseBox_changed, False))
    self.diffuseBox.editingFinished.connect(partial(self.diffuseBox_changed, True))
    self.dpowerSlider.valueChanged.connect(self.dpowerSlider_changed)
    self.dpowerBox.textChanged.connect(partial(self.dpowerBox_changed, False))
    self.dpowerBox.editingFinished.connect(partial(self.dpowerBox_changed, True))
    self.specularSlider.valueChanged.connect(self.specularSlider_changed)
    self.specularBox.textChanged.connect(partial(self.specularBox_changed, False))
    self.specularBox.editingFinished.connect(partial(self.specularBox_changed, True))
    self.powerSlider.valueChanged.connect(self.powerSlider_changed)
    self.powerBox.textChanged.connect(partial(self.powerBox_changed, False))
    self.powerBox.editingFinished.connect(partial(self.powerBox_changed, True))
    self.transparencySlider.valueChanged.connect(self.transparencySlider_changed)
    self.transparencyBox.textChanged.connect(partial(self.transparencyBox_changed, False))
    self.transparencyBox.editingFinished.connect(partial(self.transparencyBox_changed, True))
    self.fresnelSlider.valueChanged.connect(self.fresnelSlider_changed)
    self.fresnelBox.textChanged.connect(partial(self.fresnelBox_changed, False))
    self.fresnelBox.editingFinished.connect(partial(self.fresnelBox_changed, True))
    self.shiftSlider.valueChanged.connect(self.shiftSlider_changed)
    self.shiftBox.textChanged.connect(partial(self.shiftBox_changed, False))
    self.shiftBox.editingFinished.connect(partial(self.shiftBox_changed, True))
    self.matteButton.clicked.connect(partial(self.preset, 'matte'))
    self.metalButton.clicked.connect(partial(self.preset, 'metal'))
    self.cartoonButton.clicked.connect(partial(self.preset, 'cartoon'))
    self.plasticButton.clicked.connect(partial(self.preset, 'plastic'))
    self.cloudButton.clicked.connect(partial(self.preset, 'cloud'))
    self.ghostButton.clicked.connect(partial(self.preset, 'ghost'))
    self.IBV1Button.clicked.connect(partial(self.preset, 'IboView1'))
    self.IBV2Button.clicked.connect(partial(self.preset, 'IboView2'))
    self.IBV3Button.clicked.connect(partial(self.preset, 'IboView3'))
    self.interpolationButton.currentIndexChanged.connect(self.interpolation_changed)
    self.representationButton.currentIndexChanged.connect(self.representation_changed)
    self.sizeBox.valueChanged.connect(self.sizeBox_changed)
    self.posColorButton.clicked.connect(partial(self.choose_color, 'pos'))
    self.negColorButton.clicked.connect(partial(self.choose_color, 'neg'))
    self.zeroColorButton.clicked.connect(partial(self.choose_color, 'zero'))
    self.posiColorButton.clicked.connect(partial(self.choose_color, 'posi'))
    self.negiColorButton.clicked.connect(partial(self.choose_color, 'negi'))
    self.specColorButton.clicked.connect(partial(self.choose_color, 'spec'))
    self.invertButton.clicked.connect(self.invert_colors)
    self.conjugateButton.clicked.connect(self.conjugate_colors)
    self.GBSButton.clicked.connect(partial(self.color_preset, 'GBS'))
    self.BWButton.clicked.connect(partial(self.color_preset, 'B&W'))
    self.RGBButton.clicked.connect(partial(self.color_preset, 'RGB'))
    self.CMYButton.clicked.connect(partial(self.color_preset, 'CMY'))

    self.interpolationButton.setCurrentIndex(1) # Smooth
    self.representationButton.setCurrentIndex(2) # Surface
    self.sizeBox.setValue(1)
    self.preset('metal')
    self.color_preset('GBS')
    set_tab_order([
      self.ambientSlider, self.ambientBox,
      self.diffuseSlider, self.diffuseBox,
      self.dpowerSlider, self.dpowerBox,
      self.specularSlider, self.specularBox,
      self.powerSlider, self.powerBox,
      self.transparencySlider, self.transparencyBox,
      self.fresnelSlider, self.fresnelBox,
      self.shiftSlider, self.shiftBox,
      self.matteButton, self.metalButton, self.cartoonButton,
      self.plasticButton, self.cloudButton, self.ghostButton,
      self.IBV1Button, self.IBV2Button, self.IBV3Button,
      self.interpolationButton, self.representationButton, self.sizeBox,
      self.negColorButton, self.zeroColorButton, self.posColorButton,
      self.negiColorButton, self.posiColorButton, self.specColorButton,
      self.invertButton, self.conjugateButton,
      self.GBSButton, self.BWButton, self.RGBButton, self.CMYButton,
    ])

  def set_pos(self):
    if (not self.pos):
      self.move(self.parent().frameGeometry().topLeft() + self.parent().rect().center() - self.rect().center())
      self.pos = True

  @property
  def ambient(self):
    return self._ambient

  @ambient.setter
  def ambient(self, value):
    old = self._ambient
    self._ambient = value
    self._ambient_changed(value, old)

  @property
  def diffuse(self):
    return self._diffuse

  @diffuse.setter
  def diffuse(self, value):
    old = self._diffuse
    self._diffuse = value
    self._diffuse_changed(value, old)

  @property
  def dpower(self):
    return self._dpower

  @dpower.setter
  def dpower(self, value):
    old = self._dpower
    self._dpower = value
    self._dpower_changed(value, old)

  @property
  def specular(self):
    return self._specular

  @specular.setter
  def specular(self, value):
    old = self._specular
    self._specular = value
    self._specular_changed(value, old)

  @property
  def power(self):
    return self._power

  @power.setter
  def power(self, value):
    old = self._power
    self._power = value
    self._power_changed(value, old)

  @property
  def transparency(self):
    return self._transparency

  @transparency.setter
  def transparency(self, value):
    old = self._transparency
    self._transparency = value
    self._transparency_changed(value, old)

  @property
  def fresnel(self):
    return self._fresnel

  @fresnel.setter
  def fresnel(self, value):
    old = self._fresnel
    self._fresnel = value
    self._fresnel_changed(value, old)

  @property
  def shift(self):
    return self._shift

  @shift.setter
  def shift(self, value):
    old = self._shift
    self._shift = value
    self._shift_changed(value, old)

  @property
  def interpolation(self):
    return self._interpolation

  @interpolation.setter
  def interpolation(self, value):
    old = self._interpolation
    self._interpolation = value
    self._interpolation_changed(value, old)

  @property
  def representation(self):
    return self._representation

  @representation.setter
  def representation(self, value):
    old = self._representation
    self._representation = value
    self._representation_changed(value, old)

  @property
  def size(self):
    return self._size

  @size.setter
  def size(self, value):
    old = self._size
    self._size = value
    self._size_changed(value, old)

  @property
  def negcolor(self):
    return self.negColorButton.color.getRgbF()[0:3]

  @negcolor.setter
  def negcolor(self, value):
    old = self._negcolor
    self._negcolor = value
    if value != self.negcolor:
      self.negColorButton.set_color(value)
    self.color_changed('neg', value, old)

  @property
  def zerocolor(self):
    return self.zeroColorButton.color.getRgbF()[0:3]

  @zerocolor.setter
  def zerocolor(self, value):
    old = self._zerocolor
    self._zerocolor = value
    if value != self.zerocolor:
      self.zeroColorButton.set_color(value)
    self.color_changed('zero', value, old)

  @property
  def poscolor(self):
    return self.posColorButton.color.getRgbF()[0:3]

  @poscolor.setter
  def poscolor(self, value):
    old = self._poscolor
    self._poscolor = value
    if value != self.poscolor:
      self.posColorButton.set_color(value)
    self.color_changed('pos', value, old)

  @property
  def negicolor(self):
    return self.negiColorButton.color.getRgbF()[0:3]

  @negicolor.setter
  def negicolor(self, value):
    old = self._negicolor
    self._negicolor = value
    if value != self.negicolor:
      self.negiColorButton.set_color(value)
    self.color_changed('negi', value, old)

  @property
  def posicolor(self):
    return self.posiColorButton.color.getRgbF()[0:3]

  @posicolor.setter
  def posicolor(self, value):
    old = self._posicolor
    self._posicolor = value
    if value != self.posicolor:
      self.posiColorButton.set_color(value)
    self.color_changed('posi', value, old)

  @property
  def specularcolor(self):
    return self.specColorButton.color.getRgbF()[0:3]

  @specularcolor.setter
  def specularcolor(self, value):
    old = self._specularcolor
    self._specularcolor = value
    if value != self.specularcolor:
      self.specColorButton.set_color(value)
    self.color_changed('spec', value, old)

  def _notify_qtaim_texture(self):
    p = self.parent()
    qwin = getattr(p, 'qtaimWindow', None) if (p is not None) else None
    if (qwin is not None) and hasattr(qwin, 'sync_laplacian_texture_from_main'):
      qwin.sync_laplacian_texture_from_main(render=bool(qwin.isVisible()))

  def _ambient_changed(self, new, old):
    if (new == old):
      return
    slider_value = round(self.ambientSlider.minimum() + new * (self.ambientSlider.maximum() + self.ambientSlider.minimum()))
    self.ambientSlider.blockSignals(True)
    self.ambientSlider.setValue(slider_value)
    self.ambientSlider.blockSignals(False)
    if (not self.ambientBox.hasFocus()):
      fix_box(self.ambientBox, '{0:.2f}'.format(new))
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().surface.GetProperty().SetAmbient(new)
    self.parent().vtk_update()

  def ambientSlider_changed(self, value):
    new = (value - self.ambientSlider.minimum())/(self.ambientSlider.maximum() - self.ambientSlider.minimum())
    self.ambient = new

  def ambientBox_changed(self, fix=False):
    try:
      value = float(self.ambientBox.text())
      assert 0.0 <= value <= 1.0
      if (not fix):
        self.ambient = value
    except:
      pass
    if (fix):
      fix_box(self.ambientBox, '{0:.2f}'.format(self.ambient))

  def _diffuse_changed(self, new, old):
    if (new == old):
      return
    slider_value = round(self.diffuseSlider.minimum() + new * (self.diffuseSlider.maximum() + self.diffuseSlider.minimum()))
    self.diffuseSlider.blockSignals(True)
    self.diffuseSlider.setValue(slider_value)
    self.diffuseSlider.blockSignals(False)
    if (not self.diffuseBox.hasFocus()):
      fix_box(self.diffuseBox, '{0:.2f}'.format(new))
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().surface.GetProperty().SetDiffuse(new)
    self.parent().vtk_update()

  def diffuseSlider_changed(self, value):
    new = (value - self.diffuseSlider.minimum())/(self.diffuseSlider.maximum() - self.diffuseSlider.minimum())
    self.diffuse = new

  def diffuseBox_changed(self, fix=False):
    try:
      value = float(self.diffuseBox.text())
      assert 0.0 <= value <= 1.0
      if (not fix):
        self.diffuse = value
    except:
      pass
    if (fix):
      fix_box(self.diffuseBox, '{0:.2f}'.format(self.diffuse))

  def _dpower_changed(self, new, old):
    if (new == old):
      return
    slider_value = round(self.dpowerSlider.minimum() + new * (self.dpowerSlider.maximum() + self.dpowerSlider.minimum()))
    self.dpowerSlider.blockSignals(True)
    self.dpowerSlider.setValue(slider_value)
    self.dpowerSlider.blockSignals(False)
    if (not self.dpowerBox.hasFocus()):
      fix_box(self.dpowerBox, '{0:.2f}'.format(new))
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().vtk_update()

  def dpowerSlider_changed(self, value):
    new = (value - self.dpowerSlider.minimum())/(self.dpowerSlider.maximum() - self.dpowerSlider.minimum())
    self.dpower = float(new)

  def dpowerBox_changed(self, fix=False):
    try:
      value = float(self.dpowerBox.text())
      assert 0.0 <= value <= 1.0
      if (not fix):
        self.dpower = value
    except:
      pass
    if (fix):
      fix_box(self.dpowerBox, '{0:.2f}'.format(self.dpower))

  def _specular_changed(self, new, old):
    if (new == old):
      return
    slider_value = round(self.specularSlider.minimum() + new/self._max_spec * (self.specularSlider.maximum() + self.specularSlider.minimum()))
    self.specularSlider.blockSignals(True)
    self.specularSlider.setValue(slider_value)
    self.specularSlider.blockSignals(False)
    if (not self.specularBox.hasFocus()):
      fix_box(self.specularBox, '{0:.2f}'.format(new))
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().surface.GetProperty().SetSpecular(new)
    self.parent().vtk_update()

  def specularSlider_changed(self, value):
    new = self._max_spec * (value - self.specularSlider.minimum())/(self.specularSlider.maximum() - self.specularSlider.minimum())
    self.specular = new

  def specularBox_changed(self, fix=False):
    try:
      value = float(self.specularBox.text())
      assert 0.0 <= value <= self._max_spec*1.0
      if (not fix):
        self.specular = value
    except:
      pass
    if (fix):
      fix_box(self.specularBox, '{0:.2f}'.format(self.specular))

  def _power_changed(self, new, old):
    if (new == old):
      return
    logrange = np.log(300/0.03)
    reldist = np.log(new/0.03)/logrange
    reldist = np.clip(reldist, 0, 1)
    slider_value = round(self.powerSlider.minimum() + reldist * (self.powerSlider.maximum() + self.powerSlider.minimum()))
    self.powerSlider.blockSignals(True)
    self.powerSlider.setValue(slider_value)
    self.powerSlider.blockSignals(False)
    if (not self.powerBox.hasFocus()):
      fix_box(self.powerBox, '{0:.2f}'.format(new))
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().surface.GetProperty().SetSpecularPower(new)
    self.parent().vtk_update()

  def powerSlider_changed(self, value):
    logrange = np.log(300/0.03)
    reldist = (value - self.powerSlider.minimum())/(self.powerSlider.maximum() - self.powerSlider.minimum())
    new = 0.03*np.exp(reldist*logrange)
    self.power = float(new)

  def powerBox_changed(self, fix=False):
    try:
      value = float(self.powerBox.text())
      assert value > 0.0
      if (not fix):
        self.power = value
    except:
      pass
    if (fix):
      fix_box(self.powerBox, '{0:.2f}'.format(self.power))

  def _transparency_changed(self, new, old):
    if (new == old):
      return
    if (new > 0):
      self.show_transparency_warning()
    slider_value = round(self.transparencySlider.minimum() + new * (self.transparencySlider.maximum() + self.transparencySlider.minimum()))
    self.transparencySlider.blockSignals(True)
    self.transparencySlider.setValue(slider_value)
    self.transparencySlider.blockSignals(False)
    if (not self.transparencyBox.hasFocus()):
      fix_box(self.transparencyBox, '{0:.2f}'.format(new))
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().vtk_update()

  def transparencySlider_changed(self, value):
    new = (value - self.transparencySlider.minimum())/(self.transparencySlider.maximum() - self.transparencySlider.minimum())
    self.transparency = new

  def transparencyBox_changed(self, fix=False):
    try:
      value = float(self.transparencyBox.text())
      assert 0.0 <= value <= 1.0
      if (not fix):
        self.transparency = value
    except:
      pass
    if (fix):
      fix_box(self.transparencyBox, '{0:.2f}'.format(self.transparency))

  def _fresnel_changed(self, new, old):
    if (new == old):
      return
    reldist = (new+2)/4
    slider_value = round(self.fresnelSlider.minimum() + reldist * (self.fresnelSlider.maximum() + self.fresnelSlider.minimum()))
    self.fresnelSlider.blockSignals(True)
    self.fresnelSlider.setValue(slider_value)
    self.fresnelSlider.blockSignals(False)
    if (not self.fresnelBox.hasFocus()):
      fix_box(self.fresnelBox, '{0:.2f}'.format(new))
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().vtk_update()

  def fresnelSlider_changed(self, value):
    new = 4*(value - self.fresnelSlider.minimum())/(self.fresnelSlider.maximum() - self.fresnelSlider.minimum())-2
    self.fresnel = float(new)

  def fresnelBox_changed(self, fix=False):
    try:
      value = float(self.fresnelBox.text())
      assert -2.0 <= value <= 2.0
      if (not fix):
        self.fresnel = value
    except:
      pass
    if (fix):
      fix_box(self.fresnelBox, '{0:.2f}'.format(self._fresnel))

  def _shift_changed(self, new, old):
    if (new == old):
      return
    slider_value = round(self.shiftSlider.minimum() + new * (self.shiftSlider.maximum() + self.shiftSlider.minimum()))
    self.shiftSlider.blockSignals(True)
    self.shiftSlider.setValue(slider_value)
    self.shiftSlider.blockSignals(False)
    if (not self.shiftBox.hasFocus()):
      fix_box(self.shiftBox, '{0:.2f}'.format(new))
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().vtk_update()

  def shiftSlider_changed(self, value):
    new = (value - self.shiftSlider.minimum())/(self.shiftSlider.maximum() - self.shiftSlider.minimum())
    self.shift = new

  def shiftBox_changed(self, fix=False):
    try:
      value = float(self.shiftBox.text())
      assert 0.0 <= value <= 1.0
      if (not fix):
        self.shift = value
    except:
      pass
    if (fix):
      fix_box(self.shiftBox, '{0:.2f}'.format(self.shift))

  def _sync_main_surface_shader(self):
    sync_aoi_shader(self.parent().surface, self.representation, self.interpolation)
    for act in getattr(self.parent(), '_surface_clones', ()):
      sync_aoi_shader(act, self.representation, self.interpolation)

  def _interpolation_changed(self, new, old):
    if (new == old):
      return
    self.interpolationButton.blockSignals(True)
    self.interpolationButton.setCurrentIndex(new)
    self.interpolationButton.blockSignals(False)
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().surface.GetProperty().SetInterpolation(new)
    self._sync_main_surface_shader()
    self.parent().vtk_update()

  def interpolation_changed(self, new):
    try:
      self.interpolation = new
    except:
      pass

  def _representation_changed(self, new, old):
    if (new == old):
      return
    self.representationButton.blockSignals(True)
    self.representationButton.setCurrentIndex(new)
    self.representationButton.blockSignals(False)
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().surface.GetProperty().SetRepresentation(new)
    self._sync_main_surface_shader()
    self.parent().vtk_update()

  def representation_changed(self, new):
    try:
      self.representation = new
    except:
      pass

  def _size_changed(self, new, old):
    if (new == old):
      return
    self._notify_qtaim_texture()
    if (self.parent().surface is None):
      return
    self.parent().surface.GetProperty().SetLineWidth(new)
    self.parent().surface.GetProperty().SetPointSize(new)
    self.parent().vtk_update()

  def sizeBox_changed(self, value):
    try:
      value = float(value)
      assert 0.0 <= value
      self.size = value
    except:
      self.sizeBox.setValue(self.size)

  def color_changed(self, which, new, old):
    if (new == old):
      return
    if (which == 'neg'):
      try:
        self.parent().lut.SetTableValue(0, *new)
      except AttributeError:
        pass
    elif (which == 'zero'):
      try:
        self.parent().lut.SetTableValue(1, *new)
        if hasattr(self.parent(), 'imag_lut') and (self.parent().imag_lut is not None):
          self.parent().imag_lut.SetTableValue(1, *new)
        if (self.parent().surface is not None):
          self.parent().surface.GetProperty().SetAmbientColor(new)
          self.parent().surface.GetProperty().SetDiffuseColor(new)
      except AttributeError:
        pass
    elif (which == 'pos'):
      try:
        self.parent().lut.SetTableValue(2, *new)
      except AttributeError:
        pass
    elif (which == 'negi'):
      try:
        if hasattr(self.parent(), 'imag_lut') and (self.parent().imag_lut is not None):
          self.parent().imag_lut.SetTableValue(0, *new)
      except AttributeError:
        pass
    elif (which == 'posi'):
      try:
        if hasattr(self.parent(), 'imag_lut') and (self.parent().imag_lut is not None):
          self.parent().imag_lut.SetTableValue(2, *new)
      except AttributeError:
        pass
    elif (which == 'spec'):
      try:
        if (self.parent().surface is not None):
          self.parent().surface.GetProperty().SetSpecularColor(new)
      except AttributeError:
        pass
    self._notify_qtaim_texture()
    if hasattr(self.parent(), 'sync_esp_texture_colors'):
      self.parent().sync_esp_texture_colors()
    if (which in ('neg', 'pos', 'negi', 'posi', 'zero')) and hasattr(self.parent(), 'sync_phase_texture_colors'):
      self.parent().sync_phase_texture_colors()
    self.parent().vtk_update()

  def show_transparency_warning(self):
    if (os.environ.get('PEGAMOID_DISABLE_OPACITY', None) and self._transparency_warning):
      cb = QCheckBox('Do not show this again (in this session)')
      msg = QMessageBox()
      msg.setIcon(QMessageBox.Warning)
      msg.setText('Opacity is disabled, and textures with transparency will probably not display correctly.')
      msg.setWindowTitle('Opacity disabled')
      msg.setStandardButtons(QMessageBox.Ok)
      msg.setCheckBox(cb)
      exec_qt(msg)
      if msg.checkBox().isChecked():
        self._transparency_warning = False
      del msg

  def preset(self, preset):
    ready = self.parent().ready
    self.parent().ready = False
    old = self.transparency if self.transparency is not None else 0
    if (preset == 'matte'):
      self.ambient      = 0.0
      self.diffuse      = 1.0
      self.dpower       = 1.0
      self.specular     = 0.0
      self.power        = 1.0
      self.transparency = 0.0
      self.fresnel      = 0.0
      self.shift        = 0.0
    elif (preset == 'metal'):
      self.ambient      = 0.0
      self.diffuse      = 0.7
      self.dpower       = 1.0
      self.specular     = 0.5
      self.power        = 3.0
      self.transparency = 0.0
      self.fresnel      = 0.0
      self.shift        = 0.0
    elif (preset == 'cartoon'):
      self.ambient      = 0.7
      self.diffuse      = 0.0
      self.dpower       = 1.0
      self.specular     = 0.2
      self.power        = 0.03
      self.transparency = 0.0
      self.fresnel      = 0.0
      self.shift        = 0.0
    elif (preset == 'plastic'):
      self.ambient      = 0.1
      self.diffuse      = 0.9
      self.dpower       = 1.0
      self.specular     = 0.7
      self.power        = 50.0
      self.transparency = 0.6
      self.fresnel      = 1.7
      self.shift        = 0.0
    elif (preset == 'cloud'):
      self.ambient      = 0.6
      self.diffuse      = 0.0
      self.dpower       = 1.0
      self.specular     = 0.5
      self.power        = 3.0
      self.transparency = 1.0
      self.fresnel      = -0.3
      self.shift        = 0.0
    elif (preset == 'ghost'):
      self.ambient      = 1.0
      self.diffuse      = 0.5
      self.dpower       = 1.0
      self.specular     = 0.1
      self.power        = 1.0
      self.transparency = 1.0
      self.fresnel      = 0.05
      self.shift        = 0.0
    elif (preset == 'IboView1'):
      self.ambient      = 0.0
      self.diffuse      = 0.54
      self.dpower       = 0.26
      self.specular     = 0.4*1.2
      self.power        = 64.0
      self.transparency = 1.0
      self.fresnel      = 1.5
      self.shift        = 1.0
    elif (preset == 'IboView2'):
      self.ambient      = 0.0
      self.diffuse      = 0.7
      self.dpower       = 0.8
      self.specular     = 0.7*1.2
      self.power        = 64.0
      self.transparency = 1.0
      self.fresnel      = 1.5
      self.shift        = 1.0
    elif (preset == 'IboView3'):
      self.ambient      = 0.0
      self.diffuse      = 0.42
      self.dpower       = 0.2
      self.specular     = 2.9*1.2
      self.power        = 64.0
      self.transparency = 1.0
      self.fresnel      = 1.5
      self.shift        = 1.0
    # Show warning also if transparency did not change
    if (old > 0) and (self.transparency == old):
      self.show_transparency_warning()
    self.parent().ready = ready
    self.parent().vtk_update()

  def choose_color(self, which):
    if (which == 'neg'):
      self.negcolor = self.negcolor
    elif (which == 'zero'):
      self.zerocolor = self.zerocolor
    elif (which == 'pos'):
      self.poscolor = self.poscolor
    elif (which == 'negi'):
      self.negicolor = self.negicolor
    elif (which == 'posi'):
      self.posicolor = self.posicolor
    elif (which == 'spec'):
      self.specularcolor = self.specularcolor

  def color_preset(self, preset):
    ready = self.parent().ready
    self.parent().ready = False
    if (preset == 'GBS'):
      self.negcolor =      (222/255, 119/255,  61/255)
      self.zerocolor =     (172/255, 189/255, 208/255)
      self.poscolor =      (204/255, 222/255,  61/255)
      self.negicolor =     (148/255,  92/255, 222/255)
      self.posicolor =     ( 61/255, 196/255, 180/255)
      self.specularcolor = (172/255, 189/255, 208/255)
    elif (preset == 'B&W'):
      self.negcolor =      ( 20/255,  20/255,  20/255)
      self.zerocolor =     (128/255, 128/255, 128/255)
      self.poscolor =      (235/255, 235/255, 235/255)
      self.negicolor =     ( 96/255, 118/255, 148/255)
      self.posicolor =     (168/255, 146/255, 118/255)
      self.specularcolor = (255/255, 255/255, 255/255)
    elif (preset == 'RGB'):
      self.negcolor =      (200/255,  60/255,  60/255)
      self.zerocolor =     ( 60/255, 200/255,  60/255)
      self.poscolor =      ( 60/255, 120/255, 200/255)
      self.negicolor =     (165/255,  60/255, 200/255)
      self.posicolor =     ( 60/255, 190/255,  75/255)
      self.specularcolor = (200/255, 200/255, 200/255)
    elif (preset == 'CMY'):
      self.negcolor =      (220/255,   0/255, 220/255)
      self.zerocolor =     (  0/255, 220/255, 220/255)
      self.poscolor =      (220/255, 220/255,   0/255)
      self.negicolor =     (230/255,  75/255,  30/255)
      self.posicolor =     (  0/255, 205/255, 180/255)
      self.specularcolor = (128/255, 220/255, 128/255)
    self.parent().ready = ready
    self.parent().vtk_update()

  def invert_colors(self):
    ready = self.parent().ready
    self.parent().ready = False
    negcolor = self.negcolor
    self.negcolor = self.poscolor
    self.poscolor = negcolor
    self.parent().ready = ready
    self.parent().vtk_update()

  def conjugate_colors(self):
    ready = self.parent().ready
    self.parent().ready = False
    negicolor = self.negicolor
    self.negicolor = self.posicolor
    self.posicolor = negicolor
    self.parent().ready = ready
    self.parent().vtk_update()

  def showEvent(self, *args):
    getattr(self.parent(), '_default_float_docks', set()).discard(self)
    self.parent().textureButton.setChecked(True)
    super().showEvent(*args)

  def closeEvent(self, *args):
    self.parent().textureButton.setChecked(False)
    super().closeEvent(*args)
