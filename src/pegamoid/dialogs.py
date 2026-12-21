################################################################################
# Configuration and screenshot dialogs for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import os.path
from functools import partial

from pegamoid.vtk_tools import vtk
from pegamoid.render import transparent_image

from pegamoid.importqt import (
  QTimer, QApplication, QDialog, QDialogButtonBox, QFileDialog, uic,
)
from pegamoid.functions import def_background_color, background_color
from pegamoid.compute import get_available_backends, resolve_backend, is_gpu_backend
from pegamoid.widgets import ScrollMessageBox, set_tab_order
from pegamoid.fileinfo import collect_file_info


class BaseScreenshotDialog(QDialog):
  """Shared status, file picker, and Save button handling for screenshot dialogs."""

  def _init_screenshot_common(self):
    self.saveButton = self.bbox.button(QDialogButtonBox.Save)
    self.saveButton.setEnabled(False)
    self._status_timer = QTimer(self)
    self._status_timer.setSingleShot(True)
    self._status_timer.timeout.connect(self.clear_status)
    self.fileBox.textChanged.connect(self.toggle_state)
    self.transparentBox.toggled.connect(lambda _: self.clear_status())
    self.panelBox.toggled.connect(lambda _: self.clear_status())
    self.fileButton.clicked.connect(self.select_file)
    self.bbox.accepted.connect(self.save_screenshot)
    self.bbox.rejected.connect(self.close)

  def clear_status(self):
    self._status_timer.stop()
    self.statusLabel.setText('')

  def show_saving_status(self):
    self._status_timer.stop()
    self.statusLabel.setText('Saving image...')
    QApplication.processEvents()

  def show_saved_status(self):
    self.statusLabel.setText('Image saved.')
    self._status_timer.start(2500)

  def toggle_state(self, text):
    self.clear_status()
    self.saveButton.setEnabled(bool(text))

  def select_file(self):
    result = QFileDialog.getSaveFileName(self, 'Save image')
    try:
      filename, _ = result
    except ValueError:
      filename = result
    if (not filename):
      return
    self.fileBox.setText(filename)


class TakeScreenshot(BaseScreenshotDialog):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._custom_width = None
    self._custom_height = None
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'TakeScreenshot.ui'), self)
    self.widthBox.setButton('↺')
    self.heightBox.setButton('↺')
    self._init_screenshot_common()

    self.widthBox.textChanged.connect(lambda _: self.clear_status())
    self.widthBox.editingFinished.connect(self.widthBox_changed)
    self.widthBox.button.clicked.connect(self.reset_width)
    self.heightBox.textChanged.connect(lambda _: self.clear_status())
    self.heightBox.editingFinished.connect(self.heightBox_changed)
    self.heightBox.button.clicked.connect(self.reset_height)
    set_tab_order([
      self.fileBox, self.fileButton, self.widthBox, self.heightBox,
      self.transparentBox, self.panelBox, self.bbox,
    ])
    self.sync_default_size(force=True)

  @property
  def custom_width(self):
    return self._custom_width

  @property
  def custom_height(self):
    return self._custom_height

  def default_size(self):
    try:
      w, h = self.parent().vtkWidget.GetRenderWindow().GetSize()
      if ((w > 0) and (h > 0)):
        return (int(w), int(h))
    except:
      pass
    return (max(1, self.parent().vtkWidget.width()), max(1, self.parent().vtkWidget.height()))

  def image_size(self):
    def_w, def_h = self.default_size()
    w = self._custom_width if (self._custom_width is not None) else def_w
    h = self._custom_height if (self._custom_height is not None) else def_h
    return (w, h)

  def sync_default_size(self, force=False):
    def_w, def_h = self.default_size()
    self.widthBox.button.setToolTip('Reset image width to current window width ({0} px)'.format(def_w))
    self.widthBox.button.setWhatsThis('Reset the exported image width back to the current render window width ({0} pixels).'.format(def_w))
    self.heightBox.button.setToolTip('Reset image height to current window height ({0} px)'.format(def_h))
    self.heightBox.button.setWhatsThis('Reset the exported image height back to the current render window height ({0} pixels).'.format(def_h))
    if ((self._custom_width is None) and (force or (not self.widthBox.hasFocus()))):
      self.widthBox.blockSignals(True)
      self.widthBox.setText('{0}'.format(def_w))
      self.widthBox.blockSignals(False)
    if ((self._custom_height is None) and (force or (not self.heightBox.hasFocus()))):
      self.heightBox.blockSignals(True)
      self.heightBox.setText('{0}'.format(def_h))
      self.heightBox.blockSignals(False)

  def showEvent(self, event):
    super().showEvent(event)
    self.sync_default_size(force=True)

  def set_custom_width(self, value):
    if ((value is None) or (str(value).strip() == '')):
      self._custom_width = None
    else:
      try:
        v = int(value)
        assert 32 <= v <= 16384
        self._custom_width = v
      except:
        self._custom_width = None
    w, _ = self.image_size()
    self.widthBox.blockSignals(True)
    self.widthBox.setText('{0}'.format(w))
    self.widthBox.blockSignals(False)

  def set_custom_height(self, value):
    if ((value is None) or (str(value).strip() == '')):
      self._custom_height = None
    else:
      try:
        v = int(value)
        assert 32 <= v <= 16384
        self._custom_height = v
      except:
        self._custom_height = None
    _, h = self.image_size()
    self.heightBox.blockSignals(True)
    self.heightBox.setText('{0}'.format(h))
    self.heightBox.blockSignals(False)

  def reset_width(self):
    self.clear_status()
    self.set_custom_width(None)
    self.sync_default_size(force=True)

  def reset_height(self):
    self.clear_status()
    self.set_custom_height(None)
    self.sync_default_size(force=True)

  def widthBox_changed(self):
    txt = str(self.widthBox.text()).strip().lower()
    if (txt in ('', 'def')):
      self.set_custom_width(None)
      return
    def_w, _ = self.default_size()
    try:
      value = int(txt)
      assert 32 <= value <= 16384
      if ((self._custom_width is not None) or (value != def_w)):
        self._custom_width = value
    except:
      pass
    w, _ = self.image_size()
    self.widthBox.blockSignals(True)
    self.widthBox.setText('{0}'.format(w))
    self.widthBox.blockSignals(False)

  def heightBox_changed(self):
    txt = str(self.heightBox.text()).strip().lower()
    if (txt in ('', 'def')):
      self.set_custom_height(None)
      return
    _, def_h = self.default_size()
    try:
      value = int(txt)
      assert 32 <= value <= 16384
      if ((self._custom_height is not None) or (value != def_h)):
        self._custom_height = value
    except:
      pass
    _, h = self.image_size()
    self.heightBox.blockSignals(True)
    self.heightBox.setText('{0}'.format(h))
    self.heightBox.blockSignals(False)

  def save_screenshot(self):
    self.widthBox_changed()
    self.heightBox_changed()
    main = self.parent()
    filename = str(self.fileBox.text())
    if (filename == ''):
      main.show_error('Filename not specified')
      return

    ren = main.ren
    renwin = main.vtkWidget.GetRenderWindow()
    orig_w, orig_h = renwin.GetSize()
    if ((orig_w <= 0) or (orig_h <= 0)):
      orig_w, orig_h = self.default_size()
    target_w, target_h = self.image_size()
    custom_size = ((target_w != orig_w) or (target_h != orig_h))
    use_offscreen = hasattr(renwin, 'SetUseOffScreenBuffers')
    orig_offscreen = bool(renwin.GetUseOffScreenBuffers()) if use_offscreen else False
    prev_syncing = main._syncing

    self.saveButton.setEnabled(False)
    self.show_saving_status()
    main.setStatus('Saving image...', force=True)

    panel_changed = False
    axes_changed = False
    orig_panel_fs = None
    orig_panel_pos = None
    orig_names_fs = None
    orig_surf_lw = None
    orig_surf_ps = None
    orig_lapl_lw = None
    orig_lapl_ps = None
    orig_grad_lw = None
    orig_seam_lw = None
    orig_seam_rest_lw = None
    orig_box_lw = None
    orig_bar_tfs = None
    orig_bar_lfs = None
    orig_bar_afs = None
    orig_bar_mw = None
    orig_bar_vsep = None
    orig_bar_tpad = None

    w = vtk.vtkPNGWriter()
    w.SetFileName(filename)
    w.SetCompressionLevel(9)

    try:
      main._syncing = True
      if (not self.panelBox.isChecked()):
        if (main.panel is not None):
          main.panel.VisibilityOff()
          panel_changed = True
      if ((main.axisWidget is not None) and main.axisWidget.GetEnabled()):
        main.axisWidget.Off()
        axes_changed = True

      if (custom_size):
        scale = min(float(target_w) / float(max(1, orig_w)), float(target_h) / float(max(1, orig_h)))
        if (self.panelBox.isChecked() and (main.panel is not None)):
          orig_panel_fs = main.panel.GetTextProperty().GetFontSize()
          orig_panel_pos = main.panel.GetPosition()
          main.panel.GetTextProperty().SetFontSize(max(6, int(round(orig_panel_fs * scale))))
          main.panel.SetPosition(int(round(orig_panel_pos[0] * scale)), int(round(orig_panel_pos[1] * scale)))
        if (main.names is not None):
          orig_names_fs = main.names.GetMapper().GetLabelTextProperty().GetFontSize()
          main.names.GetMapper().GetLabelTextProperty().SetFontSize(max(6, int(round(orig_names_fs * scale))))
        if (main.surface is not None):
          orig_surf_lw = main.surface.GetProperty().GetLineWidth()
          orig_surf_ps = main.surface.GetProperty().GetPointSize()
          main.surface.GetProperty().SetLineWidth(max(1.0, orig_surf_lw * scale))
          main.surface.GetProperty().SetPointSize(max(1.0, orig_surf_ps * scale))
        lapl_surf = getattr(main, 'laplacian_surface', None)
        if (lapl_surf is not None):
          orig_lapl_lw = lapl_surf.GetProperty().GetLineWidth()
          orig_lapl_ps = lapl_surf.GetProperty().GetPointSize()
          lapl_surf.GetProperty().SetLineWidth(max(1.0, orig_lapl_lw * scale))
          lapl_surf.GetProperty().SetPointSize(max(1.0, orig_lapl_ps * scale))
        grad_act = getattr(main, 'gradient', None)
        if (grad_act is not None):
          orig_grad_lw = grad_act.GetProperty().GetLineWidth()
          grad_act.GetProperty().SetLineWidth(max(1.0, orig_grad_lw * scale))
        seam_act = getattr(main, '_surf_seam_actor', None)
        if (seam_act is not None):
          orig_seam_lw = seam_act.GetProperty().GetLineWidth()
          seam_act.GetProperty().SetLineWidth(max(1.0, orig_seam_lw * scale))
        seam_rest_act = getattr(main, '_surf_seam_rest_actor', None)
        if (seam_rest_act is not None):
          orig_seam_rest_lw = seam_rest_act.GetProperty().GetLineWidth()
          seam_rest_act.GetProperty().SetLineWidth(max(1.0, orig_seam_rest_lw * scale))
        if (main.box is not None):
          orig_box_lw = main.box.GetProperty().GetLineWidth()
          main.box.GetProperty().SetLineWidth(max(1.0, orig_box_lw * scale))
        esp_bar = getattr(main, 'esp_bar', None)
        if (esp_bar is not None) and esp_bar.GetVisibility():
          orig_bar_tfs = esp_bar.GetTitleTextProperty().GetFontSize()
          orig_bar_lfs = esp_bar.GetLabelTextProperty().GetFontSize()
          esp_bar.GetTitleTextProperty().SetFontSize(max(6, int(round(orig_bar_tfs * scale))))
          esp_bar.GetLabelTextProperty().SetFontSize(max(6, int(round(orig_bar_lfs * scale))))
          if hasattr(esp_bar, 'GetAnnotationTextProperty'):
            orig_bar_afs = esp_bar.GetAnnotationTextProperty().GetFontSize()
            esp_bar.GetAnnotationTextProperty().SetFontSize(max(6, int(round(orig_bar_afs * scale))))
          try:
            orig_bar_mw = esp_bar.GetMaximumWidthInPixels()
            esp_bar.SetMaximumWidthInPixels(max(8, int(round(orig_bar_mw * scale))))
          except AttributeError:
            orig_bar_mw = None
          try:
            orig_bar_vsep = esp_bar.GetVerticalTitleSeparation()
            esp_bar.SetVerticalTitleSeparation(max(2, int(round(orig_bar_vsep * scale))))
          except AttributeError:
            orig_bar_vsep = None
          try:
            orig_bar_tpad = esp_bar.GetTextPad()
            esp_bar.SetTextPad(max(1, int(round(orig_bar_tpad * scale))))
          except AttributeError:
            orig_bar_tpad = None

      if (use_offscreen):
        renwin.SetUseOffScreenBuffers(True)
        if (custom_size):
          vtk.vtkRenderWindow.SetSize(renwin, target_w, target_h)
      elif (custom_size):
        renwin.SetSize(target_w, target_h)
      ren.ResetCameraClippingRange()

      if (self.transparentBox.isChecked()):
        # Use the workaround of black and white backgrounds
        c = ren.GetBackground()
        try:
          ren.SetBackground(0, 0, 0)
          wti = vtk.vtkWindowToImageFilter()
          wti.SetInput(renwin)
          wti.SetInputBufferTypeToRGB()
          wti.Update()
          black = vtk.vtkImageData()
          black.ShallowCopy(wti.GetOutput())
          ren.SetBackground(1, 1, 1)
          wti = vtk.vtkWindowToImageFilter()
          wti.SetInput(renwin)
          wti.SetInputBufferTypeToRGB()
          wti.Update()
          white = vtk.vtkImageData()
          white.ShallowCopy(wti.GetOutput())
        finally:
          ren.SetBackground(c)
        trans = self.set_transparency(white, black)
        w.SetInputData(trans)
      else:
        wti = vtk.vtkWindowToImageFilter()
        wti.SetInput(renwin)
        wti.SetInputBufferTypeToRGB()
        wti.Update()
        img = vtk.vtkImageData()
        img.ShallowCopy(wti.GetOutput())
        w.SetInputData(img)
    finally:
      if (orig_panel_fs is not None):
        main.panel.GetTextProperty().SetFontSize(orig_panel_fs)
        main.panel.SetPosition(*orig_panel_pos)
      if (orig_names_fs is not None):
        main.names.GetMapper().GetLabelTextProperty().SetFontSize(orig_names_fs)
      if (orig_surf_lw is not None):
        main.surface.GetProperty().SetLineWidth(orig_surf_lw)
        main.surface.GetProperty().SetPointSize(orig_surf_ps)
      if (orig_lapl_lw is not None):
        lapl_surf = getattr(main, 'laplacian_surface', None)
        if (lapl_surf is not None):
          lapl_surf.GetProperty().SetLineWidth(orig_lapl_lw)
          lapl_surf.GetProperty().SetPointSize(orig_lapl_ps)
      if (orig_grad_lw is not None):
        grad_act = getattr(main, 'gradient', None)
        if (grad_act is not None):
          grad_act.GetProperty().SetLineWidth(orig_grad_lw)
      if (orig_seam_lw is not None):
        seam_act = getattr(main, '_surf_seam_actor', None)
        if (seam_act is not None):
          seam_act.GetProperty().SetLineWidth(orig_seam_lw)
      if (orig_seam_rest_lw is not None):
        seam_rest_act = getattr(main, '_surf_seam_rest_actor', None)
        if (seam_rest_act is not None):
          seam_rest_act.GetProperty().SetLineWidth(orig_seam_rest_lw)
      if (orig_box_lw is not None):
        main.box.GetProperty().SetLineWidth(orig_box_lw)
      if (orig_bar_tfs is not None):
        esp_bar = getattr(main, 'esp_bar', None)
        if (esp_bar is not None):
          esp_bar.GetTitleTextProperty().SetFontSize(orig_bar_tfs)
          esp_bar.GetLabelTextProperty().SetFontSize(orig_bar_lfs)
          if (orig_bar_afs is not None) and hasattr(esp_bar, 'GetAnnotationTextProperty'):
            esp_bar.GetAnnotationTextProperty().SetFontSize(orig_bar_afs)
          if (orig_bar_mw is not None):
            try:
              esp_bar.SetMaximumWidthInPixels(orig_bar_mw)
            except AttributeError:
              pass
          if (orig_bar_vsep is not None):
            try:
              esp_bar.SetVerticalTitleSeparation(orig_bar_vsep)
            except AttributeError:
              pass
          if (orig_bar_tpad is not None):
            try:
              esp_bar.SetTextPad(orig_bar_tpad)
            except AttributeError:
              pass
      if (panel_changed):
        main.panel.VisibilityOn()
      if (axes_changed):
        main.axisWidget.On()
        try:
          main.axisWidget.InteractiveOff()
        except AttributeError:
          pass
      if (use_offscreen):
        if (custom_size):
          vtk.vtkRenderWindow.SetSize(renwin, orig_w, orig_h)
        renwin.SetUseOffScreenBuffers(orig_offscreen)
      elif (custom_size):
        renwin.SetSize(orig_w, orig_h)
      if hasattr(main, '_sync_esp_bar_position'):
        main._sync_esp_bar_position()
      main._syncing = prev_syncing
      if ((not use_offscreen) or custom_size or panel_changed or axes_changed):
        main.vtk_update()
      main.setStatus('Ready.', force=True)
      self.saveButton.setEnabled(bool(self.fileBox.text()))

    w.Write()
    if (w.GetErrorCode() != 0):
      self.clear_status()
      main.show_error('Error saving image to {0}'.format(filename))
    else:
      self.show_saved_status()

  # Getting an image with transparent background may not work within Qt, so we
  # have to use a trick similar to that used in ParaView: get images with black
  # and white backgrounds and figure out the transparency from their difference
  def set_transparency(self, white_background, black_background):
    return transparent_image(white_background, black_background)


class BGColorDialog(QDialog):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.init_UI()
    self.toggle_type()

  def init_UI(self):
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'BGColorDialog.ui'), self)
    self.mainColorButton.set_color(background_color['?'])
    self.typeBox.setChecked(self.parent().bgcolorbytype)
    self.FColorButton.set_color(background_color['F'])
    self.IColorButton.set_color(background_color['I'])
    self.R1ColorButton.set_color(background_color['1'])
    self.R2ColorButton.set_color(background_color['2'])
    self.R3ColorButton.set_color(background_color['3'])
    self.SColorButton.set_color(background_color['S'])
    self.DColorButton.set_color(background_color['D'])

    self.presetButton = self.bbox.button(QDialogButtonBox.RestoreDefaults)
    self.presetButton.setText('&Preset')
    self.presetButton.setToolTip('Restore preset colors')
    self.presetButton.setWhatsThis('Restore the preset background colors')

    self.bbox.accepted.connect(partial(self.parent().set_bgcolors, self))
    self.bbox.rejected.connect(self.close)
    self.typeBox.toggled.connect(self.toggle_type)
    self.presetButton.clicked.connect(self.set_defaults)
    set_tab_order([
      self.mainColorButton, self.typeBox,
      self.FColorButton, self.IColorButton,
      self.R1ColorButton, self.R2ColorButton, self.R3ColorButton,
      self.SColorButton, self.DColorButton,
      self.bbox,
    ])

  def toggle_type(self):
    enabled = self.typeBox.isChecked()
    self.FColorButton.setEnabled(enabled)
    self.IColorButton.setEnabled(enabled)
    self.R1ColorButton.setEnabled(enabled)
    self.R2ColorButton.setEnabled(enabled)
    self.R3ColorButton.setEnabled(enabled)
    self.SColorButton.setEnabled(enabled)
    self.DColorButton.setEnabled(enabled)

  def set_defaults(self):
    self.mainColorButton.set_color(def_background_color['?'])
    self.FColorButton.set_color(def_background_color['F'])
    self.IColorButton.set_color(def_background_color['I'])
    self.R1ColorButton.set_color(def_background_color['1'])
    self.R2ColorButton.set_color(def_background_color['2'])
    self.R3ColorButton.set_color(def_background_color['3'])
    self.SColorButton.set_color(def_background_color['S'])
    self.DColorButton.set_color(def_background_color['D'])


class LightsDialog(QDialog):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.init_UI()

  def init_UI(self):
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'LightsDialog.ui'), self)

    self.bbox.accepted.connect(partial(self.parent().set_lights, self))
    self.bbox.rejected.connect(self.close)
    self.preset1Button.clicked.connect(partial(self.set_defaults, 1))
    self.preset2Button.clicked.connect(partial(self.set_defaults, 2))
    set_tab_order([
      self.light1e, self.light1a, self.light1w,
      self.light2e, self.light2a, self.light2w,
      self.light3e, self.light3a, self.light3w,
      self.preset1Button, self.preset2Button, self.bbox,
    ])

    light = self.parent().ren.GetLights().GetItemAsObject(0)
    (e, a) = self.parent().light_invpos(*light.GetPosition())
    self.light1e.setText('{:.4f}'.format(e))
    self.light1a.setText('{:.4f}'.format(a))
    self.light1w.setText('{:.4f}'.format(light.GetIntensity()))
    light = self.parent().ren.GetLights().GetItemAsObject(1)
    (e, a) = self.parent().light_invpos(*light.GetPosition())
    self.light2e.setText('{:.4f}'.format(e))
    self.light2a.setText('{:.4f}'.format(a))
    self.light2w.setText('{:.4f}'.format(light.GetIntensity()))
    light = self.parent().ren.GetLights().GetItemAsObject(2)
    (e, a) = self.parent().light_invpos(*light.GetPosition())
    self.light3e.setText('{:.4f}'.format(e))
    self.light3a.setText('{:.4f}'.format(a))
    self.light3w.setText('{:.4f}'.format(light.GetIntensity()))

  def set_defaults(self, preset):
    if preset == 1:
      self.light1e.setText('{:.4f}'.format(45))
      self.light1a.setText('{:.4f}'.format(45))
      self.light1w.setText('{:.4f}'.format(1.0))
      self.light2e.setText('{:.4f}'.format(-30))
      self.light2a.setText('{:.4f}'.format(-60))
      self.light2w.setText('{:.4f}'.format(0.6))
      self.light3e.setText('{:.4f}'.format(-30))
      self.light3a.setText('{:.4f}'.format(60))
      self.light3w.setText('{:.4f}'.format(0.5))
    elif preset == 2:
      self.light1e.setText('{:.4f}'.format(30))
      self.light1a.setText('{:.4f}'.format(35.264390))
      self.light1w.setText('{:.4f}'.format(1.0))
      self.light2e.setText('{:.4f}'.format(-14.477512))
      self.light2a.setText('{:.4f}'.format(26.565061))
      self.light2w.setText('{:.4f}'.format(0.6))
      self.light3e.setText('{:.4f}'.format(-14.477512))
      self.light3a.setText('{:.4f}'.format(-26.565061))
      self.light3w.setText('{:.4f}'.format(0.5))


class ScratchDialog(QDialog):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'ScratchDialog.ui'), self)
    main = self.parent()
    self.scratchBox.setChecked(main.use_scratch)
    self.sizeBox.setText(str(main.scratchsize['max']))
    self.tmpLabel.setText(main._tmpdir)
    self.stringLabel.setText(main.scratchstring())
    self.bbox.accepted.connect(partial(main.set_scratch, self))
    self.bbox.rejected.connect(self.close)
    set_tab_order([self.scratchBox, self.sizeBox, self.bbox])


class ComputeDialog(QDialog):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'ComputeDialog.ui'), self)
    main = self.parent()
    ncpu = os.cpu_count() or 1
    self.avail = get_available_backends()

    options = [
      ('Auto', 'auto', True),
      ('GPU (CuPy)', 'cupy', self.avail['cupy']['available']),
      ('GPU (PyTorch)', 'torch', self.avail['torch']['available']),
      ('CPU (Numba)', 'numba', self.avail['numba']['available']),
      ('CPU (NumPy)', 'numpy', True),
    ]
    cur_backend = main.compute_backend
    if (cur_backend == 'gpu'):
      cur_backend = 'cupy' if self.avail['cupy']['available'] else ('torch' if self.avail['torch']['available'] else 'auto')
    elif (cur_backend == 'cpu'):
      cur_backend = 'numba' if self.avail['numba']['available'] else 'numpy'

    sel_idx = 0
    model = self.backendBox.model()
    for i, (label, key, enabled) in enumerate(options):
      self.backendBox.addItem(label, key)
      if (not enabled):
        model.item(i).setEnabled(False)
      elif (key == cur_backend):
        sel_idx = i
    self.backendBox.setCurrentIndex(sel_idx)

    max_threads = max(ncpu, int(main.compute_threads))
    self.threadsBox.setMaximum(max_threads)
    self.threadsBox.setValue(int(main.compute_threads))
    self.cpuInfoLabel.setText('({0} logical CPU{1})'.format(ncpu, '' if (ncpu == 1) else 's'))

    self.defaultButton = self.bbox.button(QDialogButtonBox.RestoreDefaults)
    self.defaultButton.setText('&Default')
    self.defaultButton.setToolTip('Restore default backend and thread count')
    self.defaultButton.setWhatsThis('Reset the compute backend to Auto and CPU threads to the default count.')
    self.defaultButton.clicked.connect(self.set_defaults)

    self.backendBox.currentIndexChanged.connect(self.update_status)
    self.threadsBox.valueChanged.connect(self.update_status)
    self.bbox.accepted.connect(partial(main.set_compute, self))
    self.bbox.rejected.connect(self.close)
    set_tab_order([self.backendBox, self.threadsBox, self.bbox])
    self.update_status()

  def selected_backend(self):
    return str(self.backendBox.currentData() or 'auto')

  def set_defaults(self):
    ncpu = os.cpu_count() or 1
    self.backendBox.setCurrentIndex(0)
    self.threadsBox.setValue(min(4, ncpu))
    self.update_status()

  def update_status(self):
    req = self.selected_backend()
    eff = resolve_backend(req)
    gpu_mode = is_gpu_backend(req)
    self.threadsBox.setEnabled(not gpu_mode)
    nt = int(self.threadsBox.value())
    if (eff == 'cupy'):
      txt = 'Active: GPU / CuPy ({0})'.format(self.avail['cupy']['device'])
    elif (eff == 'torch'):
      txt = 'Active: GPU / PyTorch ({0})'.format(self.avail['torch']['device'])
    elif (eff == 'numba'):
      txt = 'Active: CPU / Numba ({0} thread{1})'.format(nt, '' if (nt == 1) else 's')
    else:
      txt = 'Active: CPU / NumPy ({0} thread{1})'.format(nt, '' if (nt == 1) else 's')
    self.statusLabel.setText(txt)


class FileInfoDialog(ScrollMessageBox):

  def __init__(self, *args, **kwargs):
    super().__init__(
      *args,
      title='File info',
      html='',
      min_size=(460, 320),
      initial_size=(580, 520),
      **kwargs
    )
    self._info = None
    self._plain_text = ''
    self.copyButton = self.bbox.addButton('&Copy', QDialogButtonBox.ActionRole)
    self.copyButton.setToolTip('Copy file info as plain text to clipboard')
    self.copyButton.setWhatsThis('Copy the plain-text summary of the loaded input file to the system clipboard.')
    self.copyButton.clicked.connect(self.copy_text)
    set_tab_order([self.scroll, self.bbox])

  def set_info(self, data):
    if (data is None):
      self._info = None
      self._plain_text = ''
      self.setWindowTitle('File info')
      self.scroll.setHtml('')
      return
    info = collect_file_info(data)
    self._info = info
    self._plain_text = info.to_text()
    self.setWindowTitle(u'File info — {0}'.format(info.title) if info.title else 'File info')
    self.scroll.setHtml(info.to_html())

  def copy_text(self):
    if (not self._plain_text):
      return
    cb = QApplication.clipboard()
    if (cb is not None):
      cb.setText(self._plain_text)
    parent = self.parent()
    if (parent is not None) and hasattr(parent, 'statusLabel'):
      parent.statusLabel.setText('File info copied to clipboard.')
