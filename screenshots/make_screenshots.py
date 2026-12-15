"""Reproduce existing and new Pegamoid GUI screenshots offscreen."""

import os
import shutil
import sys
import tempfile
import time

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ.pop('DISPLAY', None)
os.environ.pop('WAYLAND_DISPLAY', None)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_DIR = os.path.join(REPO_ROOT, 'src')
if SRC_DIR not in sys.path:
  sys.path.insert(0, SRC_DIR)

_TMP_CFG = tempfile.mkdtemp(prefix='pegamoid_ss_')
os.environ['XDG_CONFIG_HOME'] = _TMP_CFG

import numpy as np
import vtk
from vtk.util import numpy_support
from qtpy.QtCore import Qt, QPoint
from qtpy.QtGui import QColor, QFont, QImage, QPainter, QPalette
from qtpy.QtWidgets import QApplication

import pegamoid.render as render_mod
from pegamoid.pegamoid import MainWindow


def pump(app, n=10, dt=0.02):
  for _ in range(n):
    app.processEvents()
    time.sleep(dt)


def wait_until(app, pred, timeout=30.0, msg='condition'):
  t0 = time.time()
  while time.time() - t0 < timeout:
    app.processEvents()
    if pred():
      pump(app, 4, 0.02)
      return
    time.sleep(0.03)
  raise TimeoutError(f'Timed out waiting for {msg}')


def wait_mw_ready(app, mw, expected_file=None, timeout=30.0):
  def _ok():
    if mw.orbitals is None or mw.orbitalButton.count() == 0:
      return False
    if expected_file and os.path.basename(expected_file) not in os.path.basename(mw.orbitals.file):
      return False
    th = getattr(mw, '_computeVolumeThread', None)
    if th is not None and th.isRunning():
      return False
    return True
  wait_until(app, _ok, timeout=timeout, msg=f'load {expected_file}')


def composite_grab(app, win, vtk_pairs, out_path):
  pump(app, 8, 0.02)
  px = win.grab()
  if vtk_pairs:
    rw = render_mod._offscreen_render_window()
    rw.SetOffScreenRendering(1)
    painter = QPainter(px)
    try:
      for widget, ren in vtk_pairs:
        if widget is None or ren is None or not widget.isVisible():
          continue
        w, h = widget.width(), widget.height()
        if w < 4 or h < 4:
          continue
        rw.SetSize(w, h)
        rw.AddRenderer(ren)
        ren.ResetCameraClippingRange()
        # Render orientation axis widget in top-right if enabled
        aw = getattr(win, 'axisWidget', None)
        aw_act = getattr(win, 'axisWidgetAction', None)
        aw_ren = None
        orig_iren = None
        was_enabled = False
        need_aw = (aw is not None) and (aw.GetEnabled() or (aw_act is not None and aw_act.isChecked()))
        if need_aw:
          if hasattr(aw, 'GetOrientationMarker'):
            marker = aw.GetOrientationMarker()
            if marker is not None:
              aw_ren = vtk.vtkRenderer()
              aw_ren.SetLayer(1)
              aw_ren.SetViewport(0.78, 0.78, 1.0, 1.0)
              aw_ren.AddActor(marker)
              aw_ren.SetInteractive(0)
              cam_m = ren.GetActiveCamera()
              aw_cam = aw_ren.GetActiveCamera()
              aw_cam.SetPosition(*(np.array(cam_m.GetPosition()) - np.array(cam_m.GetFocalPoint())))
              aw_cam.SetFocalPoint(0, 0, 0)
              aw_cam.SetViewUp(*cam_m.GetViewUp())
              aw_ren.ResetCamera()
              rw.SetNumberOfLayers(2)
              rw.AddRenderer(aw_ren)
          else:
            tmp_iren = vtk.vtkRenderWindowInteractor()
            tmp_iren.SetRenderWindow(rw)
            tmp_iren.Initialize()
            tmp_aw = vtk.vtkCameraOrientationWidget()
            tmp_aw.SetParentRenderer(ren)
            tmp_aw.SetInteractor(tmp_iren)
            tmp_aw.On()
            rw.Render()
            if hasattr(tmp_aw, 'SquareResize'):
              tmp_aw.SquareResize()
            aw_ren = tmp_aw
        rw.Render()
        w2i = vtk.vtkWindowToImageFilter()
        w2i.SetInput(rw)
        w2i.Update()
        img = w2i.GetOutput()
        arr = numpy_support.vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, -1)[::-1].copy()
        fmt = QImage.Format_RGB888 if arr.shape[2] == 3 else QImage.Format_RGBA8888
        qimg = QImage(arr.data, w, h, arr.shape[2] * w, fmt)
        pos = widget.mapTo(win, QPoint(0, 0))
        painter.drawImage(pos, qimg)
        if aw_ren is not None and not hasattr(aw_ren, 'GetViewport'):
          aw_ren.Off()
          aw_ren = None
        if aw_ren is not None:
          rw.RemoveRenderer(aw_ren)
          rw.SetNumberOfLayers(1)
        rw.RemoveRenderer(ren)
    finally:
      painter.end()
  px.save(out_path)
  os.chmod(out_path, 0o644)
  print('Saved', os.path.relpath(out_path, REPO_ROOT), f'({px.width()}x{px.height()})')


def select_combo_by_substr(combo, substr):
  for i in range(combo.count()):
    if substr in combo.itemText(i):
      combo.setCurrentIndex(i)
      return i
  raise ValueError(f'Item {substr!r} not found in {[combo.itemText(i) for i in range(combo.count())]}')


def set_camera(mw, pos_dir, view_up=(0, 1, 0), zoom=1.0):
  cam = mw.ren.GetActiveCamera()
  fp = np.array(cam.GetFocalPoint(), dtype=float)
  dist = np.linalg.norm(np.array(cam.GetPosition()) - fp)
  if dist < 1e-6:
    dist = 15.0
  d = np.array(pos_dir, dtype=float)
  d /= np.linalg.norm(d)
  cam.SetPosition(*(fp + d * (dist / zoom)))
  cam.SetViewUp(*view_up)
  mw.ren.ResetCameraClippingRange()


def make_nonorthogonal(app, mw):
  mw.resize(801, 823)
  mw.collapseButton.setChecked(False)
  mw.load_files(['samples/NH3.cube'])
  wait_mw_ready(app, mw, 'NH3.cube')
  select_combo_by_substr(mw.orbitalButton, '5:')
  wait_mw_ready(app, mw, 'NH3.cube')
  mw.moleculeButton.setCurrentIndex(3)  # Nuclei
  mw.isovalue = 0.08
  mw.opacity = 1.0
  mw.boxBox.setChecked(True)
  mw.nodesBox.setChecked(False)
  mw.namesBox.setChecked(False)
  mw.textureDock.color_preset('B&W')
  mw.textureDock.preset('ghost')
  wait_mw_ready(app, mw, 'NH3.cube')
  mw.reset_camera()
  cam = mw.ren.GetActiveCamera()
  cam.SetPosition(35.5358, 9.4789, 15.22)
  cam.SetFocalPoint(-0.3327, -0.1358, 0.55)
  cam.SetViewUp(-0.30596634, -0.14061842, 0.94160027)
  cam.SetParallelProjection(1)
  cam.SetParallelScale(3.70)
  mw.ren.ResetCameraClippingRange()
  composite_grab(app, mw, [(mw.frame, mw.ren)], os.path.join(SCRIPT_DIR, 'nonorthogonal.png'))


def make_difference(app, mw):
  mw.resize(801, 823)
  mw.collapseButton.setChecked(False)
  mw.load_files(['samples/NO.rasscf.h5'])
  wait_mw_ready(app, mw, 'NO.rasscf.h5')
  select_combo_by_substr(mw.densityTypeButton, 'Difference')
  pump(app, 6)
  select_combo_by_substr(mw.rootButton, '1 \u2192 3')
  wait_mw_ready(app, mw, 'NO.rasscf.h5')
  select_combo_by_substr(mw.orbitalButton, 'Difference density')
  wait_mw_ready(app, mw, 'NO.rasscf.h5')
  mw.moleculeButton.setCurrentIndex(4)  # None
  mw.isovalue = 0.05
  mw.opacity = 0.50
  mw.boxBox.setChecked(False)
  mw.nodesBox.setChecked(False)
  mw.namesBox.setChecked(False)
  mw.gridPointsBox.setText('100')
  mw.gridPointsBox.editingFinished.emit()
  mw.textureDock.color_preset('GBS')
  mw.textureDock.color_preset('GBS')
  mw.textureDock.preset('matte')
  mw.textureDock.specular = 0.25
  wait_mw_ready(app, mw, 'NO.rasscf.h5')
  mw.ren.GetActiveCamera().SetParallelProjection(0)
  mw.reset_camera(True, False)
  set_camera(mw, (-0.42, -0.89, 0.17), view_up=(0.0, 0.17, 1.0), zoom=1.75)
  cam = mw.ren.GetActiveCamera()
  fp = np.array(cam.GetFocalPoint()) + np.array([-0.25, 0.0, 0.0])
  pos = np.array(cam.GetPosition()) + np.array([-0.25, 0.0, 0.0])
  cam.SetFocalPoint(*fp)
  cam.SetPosition(*pos)
  mw.ren.ResetCameraClippingRange()
  composite_grab(app, mw, [(mw.frame, mw.ren)], os.path.join(SCRIPT_DIR, 'difference.png'))


def make_labels(app, mw):
  mw.resize(801, 823)
  mw.collapseButton.setChecked(True)
  mw.load_files(['samples/ferrocene.caspt2.h5'])
  wait_mw_ready(app, mw, 'ferrocene.caspt2.h5')
  select_combo_by_substr(mw.densityTypeButton, 'State')
  select_combo_by_substr(mw.rootButton, 'Reference')
  select_combo_by_substr(mw.irrepButton, 'ag')
  select_combo_by_substr(mw.orbitalButton, '10 [ag, 10]')
  wait_mw_ready(app, mw, 'ferrocene.caspt2.h5')
  mw.moleculeButton.setCurrentIndex(0)  # Balls&Sticks
  mw.namesBox.setChecked(True)
  mw.isovalue = 0.05
  mw.opacity = 1.0
  mw.boxBox.setChecked(False)
  mw.nodesBox.setChecked(False)
  mw.textureDock.color_preset('RGB')
  mw.textureDock.preset('plastic')
  mw.textureDock.transparency = 0.2
  mw.textureDock.fresnel = 0.4
  wait_mw_ready(app, mw, 'ferrocene.caspt2.h5')
  mw.gridPointsBox.setText('80')
  mw.gridPointsBox.editingFinished.emit()
  wait_mw_ready(app, mw, 'ferrocene.caspt2.h5')
  mw.reset_camera(True, False)
  # Rotate 36 deg around the 5-fold (z) axis
  ang = np.radians(36.0)
  ca, sa = np.cos(ang), np.sin(ang)
  pd = (0.20 * ca - 0.85 * sa, 0.20 * sa + 0.85 * ca, -0.45)
  vu = (-0.95 * ca - 0.25 * sa, -0.95 * sa + 0.25 * ca, 0.0)
  set_camera(mw, pd, view_up=vu, zoom=2.0)
  composite_grab(app, mw, [(mw.frame, mw.ren)], os.path.join(SCRIPT_DIR, 'labels.png'))


def make_list(app, mw):
  mw.resize(801, 823)
  mw.collapseButton.setChecked(True)
  mw.autoAlignAction.setChecked(False)
  mw.load_files(['samples/cyclopentadienyl.scf.molden'])
  wait_mw_ready(app, mw, 'cyclopentadienyl.scf.molden')
  mw.namesBox.setChecked(False)
  mw.moleculeButton.setCurrentIndex(0)
  select_combo_by_substr(mw.spinButton, 'beta')
  select_combo_by_substr(mw.orbitalButton, '17:')
  wait_mw_ready(app, mw, 'cyclopentadienyl.scf.molden')
  mw.RAS2Button.click()
  wait_mw_ready(app, mw, 'cyclopentadienyl.scf.molden')
  mw.nodesBox.setChecked(True)
  mw.isovalue = 0.03
  mw.opacity = 0.60
  mw.gridPointsBox.setText('80')
  mw.gridPointsBox.editingFinished.emit()
  wait_mw_ready(app, mw, 'cyclopentadienyl.scf.molden')
  mw.textureDock.color_preset('CMY')
  mw.textureDock.preset('cartoon')
  mw.listButton.click()
  pump(app, 6)
  # Narrowest list dock without cropping buttons/notes
  mw.listDock.filterBox.setMinimumWidth(40)
  mw.listDock.setMinimumWidth(240)
  mw.resizeDocks([mw.listDock], [285], Qt.Horizontal)
  mw.resize(801, 823)
  # Set notes and uncheck all orbitals not in the active bonding/node set
  notes = {
    '#12 ': 'full bonding',
    '#16b ': 'full bonding',
    '#17 ': 'one node',
    '#17b ': 'one node',
    '#18 ': 'one node',
    '#18b ': 'one node',
    '#19 ': 'two nodes',
    '#20 ': 'two nodes',
    '#20b ': 'two nodes',
    '#21b ': 'two nodes',
  }
  if hasattr(mw, 'listDock') and mw.notes:
    scroll_idx = None
    for i, orb in enumerate(mw.notes):
      nm = orb.get('name', '')
      matched = None
      for pref, note in notes.items():
        if nm.startswith(pref):
          matched = note
          if pref == '#12 ':
            scroll_idx = i
          break
      if matched is not None:
        orb['note'] = matched
        orb['density'] = True
      else:
        orb['density'] = False
    mw.listDock.set_list()
    pump(app, 4)
    if scroll_idx is not None and scroll_idx < len(mw.listDock.orbLabels):
      from qtpy.QtWidgets import QScrollArea
      sa = mw.listDock.findChild(QScrollArea)
      if sa is not None:
        sa.verticalScrollBar().setValue(mw.listDock.orbLabels[scroll_idx].y())
  mw.reset_camera()
  cam = mw.ren.GetActiveCamera()
  cam.SetPosition(2.1828018, -21.960994, 22.059041)
  cam.SetFocalPoint(-0.25, 0.0, -3.1)
  cam.SetViewUp(0.11120908, 0.75656445, 0.64439333)
  cam.SetViewAngle(27.0)
  cam.SetParallelProjection(0)
  mw.ren.ResetCameraClippingRange()
  composite_grab(app, mw, [(mw.frame, mw.ren)], os.path.join(SCRIPT_DIR, 'list.png'))
  mw.listDock.filterBox.setMinimumWidth(140)
  mw.listButton.click()
  mw.nodesBox.setChecked(False)


def make_texture(app, mw):
  mw.resize(836, 823)
  mw.collapseButton.setChecked(True)
  mw.load_files(['samples/NiCO4.scf.h5'])
  wait_mw_ready(app, mw, 'NiCO4.scf.h5')
  select_combo_by_substr(mw.orbitalButton, '127 [b2, 10]')
  wait_mw_ready(app, mw, 'NiCO4.scf.h5')
  mw.gridPointsBox.setText('80')
  mw.gridPointsBox.editingFinished.emit()
  wait_mw_ready(app, mw, 'NiCO4.scf.h5')
  mw.opacity = 1.0
  mw.isovalue = 0.05
  mw.textureDock.color_preset('GBS')
  mw.textureDock.preset('IboView2')
  mw.textureDock.negcolor = (0.87, 0.47, 0.14)
  mw.textureDock.poscolor = (0.14, 0.53, 0.88)
  mw.textureDock.specularcolor = (1.0, 1.0, 1.0)
  from pegamoid.dialogs import LightsDialog
  ldlg = LightsDialog(mw)
  ldlg.set_defaults(2)
  mw.set_lights(ldlg)
  mw.addDockWidget(Qt.RightDockWidgetArea, mw.textureDock)
  mw.textureDock.setFloating(False)
  mw.textureDock.show()
  mw.axisWidgetAction.setChecked(True)
  mw.toggle_axis_widget(True)
  pump(app, 8)
  mw.reset_camera(True, False)
  set_camera(mw, (0.48, -0.30, 0.82), view_up=(0.0, 1.0, 0.0), zoom=1.45)
  composite_grab(app, mw, [(mw.frame, mw.ren)], os.path.join(SCRIPT_DIR, 'texture.png'))
  mw.textureDock.preset('metal')
  mw.textureDock.color_preset('GBS')
  ldlg.set_defaults(1)
  mw.set_lights(ldlg)
  ldlg.close()
  mw.textureDock.hide()
  mw.axisWidgetAction.setChecked(False)
  mw.toggle_axis_widget(False)


def make_mosaic(app, mw):
  mw.textureDock.preset('metal')
  mw.textureDock.color_preset('GBS')
  mw.load_files(['samples/naphthalene.rassi.h5'])
  wait_mw_ready(app, mw, 'naphthalene.rassi.h5')
  select_combo_by_substr(mw.densityTypeButton, 'Transition')
  pump(app, 6)
  if mw.rootButton.count() > 1:
    mw.rootButton.setCurrentIndex(1)
  wait_mw_ready(app, mw, 'naphthalene.rassi.h5')
  mw.gridPointsBox.setText('70')
  mw.gridPointsBox.editingFinished.emit()
  wait_mw_ready(app, mw, 'naphthalene.rassi.h5')
  mw.sortedBox.click()
  pump(app, 4)
  import pegamoid.mosaic as mosaic_mod
  orig_bg = mosaic_mod.background_color['?']
  orig_rbg = render_mod.def_background_color['?']
  mosaic_mod.background_color['?'] = (0.76, 0.76, 0.76)
  render_mod.def_background_color['?'] = (0.76, 0.76, 0.76)
  mw.ren.SetBackground(0.76, 0.76, 0.76)
  mw.reset_camera(True, False)
  set_camera(mw, (0.12, -0.78, 0.61), view_up=(0.0, 0.61, 0.78), zoom=1.70)
  mw.mosaicButton.click()
  pump(app, 6)
  mos = mw.mosaicWindow
  mos.resize(987, 754)
  mos.show()
  # Wait for static tile renders to complete
  def _tiles_done():
    if not mos.tiles:
      return False
    return all(t.is_complete_static() or t.is_live for t in mos.tiles.values())
  wait_until(app, _tiles_done, timeout=45.0, msg='mosaic tiles')
  # Hide #134 (0.0008) if present so top 6 match reference
  if 134 in mos.tiles:
    mos.remove_tile(134)
    pump(app, 4)
  if 170 in mos.tiles:
    mos.set_tile_selected(170, True)
  if 157 in mos.tiles:
    mos.tiles[157].liveButton.setChecked(True)
  pump(app, 6)
  vtk_pairs = []
  for t in mos.tiles.values():
    if t.is_live:
      if getattr(t, 'vtkWidget', None) is not None and getattr(t, 'ren', None) is not None:
        vtk_pairs.append((t.vtkWidget, t.ren))
      if getattr(t, 'vtkWidget2', None) is not None and getattr(t, 'ren2', None) is not None:
        vtk_pairs.append((t.vtkWidget2, t.ren2))
  composite_grab(app, mos, vtk_pairs, os.path.join(SCRIPT_DIR, 'mosaic.png'))
  mos.close()
  mosaic_mod.background_color['?'] = orig_bg
  render_mod.def_background_color['?'] = orig_rbg
  if mw.sortedBox.isChecked():
    mw.sortedBox.click()
  if mw.mosaicButton.isChecked():
    mw.mosaicButton.click()


def make_qtaim(app, mw):
  mw.load_files(['samples/ferrocene.caspt2.h5'])
  wait_mw_ready(app, mw, 'ferrocene.caspt2.h5')
  select_combo_by_substr(mw.densityTypeButton, 'State')
  mw.qtaimButton.click()
  pump(app, 6)
  qw = mw.qtaimWindow
  qw.resize(1040, 845)
  qw.collapseButton.setChecked(False)
  qw.accuracyCombo.setCurrentIndex(2)  # High
  qw.isovalueBox.setText('0.03')
  qw._on_isovalue_box_changed(True)
  qw.opacityBox.setText('0.35')
  qw._on_opacity_box_changed(True)
  qw.surfaceBox.setChecked(True)
  qw.ncpBox.setChecked(True)
  qw.bcpBox.setChecked(True)
  qw.rcpBox.setChecked(True)
  qw.ccpBox.setChecked(True)
  qw.bondPathsBox.setChecked(True)
  qw.ringPathsBox.setChecked(True)
  qw.cagePathsBox.setChecked(True)
  qw.basinsBox.setChecked(True)
  qw.tableButton.click()
  qw.recompute_enabled()
  wait_until(app, lambda: getattr(qw, '_worker', None) is None or not qw._worker.isRunning(), timeout=60.0, msg='QTAIM compute')
  # Select NCP row 10 and scroll so #9 is on top
  from qtpy.QtWidgets import QAbstractItemView
  row9_item = None
  for r in range(qw.cpTable.rowCount()):
    it0 = qw.cpTable.item(r, 0)
    if it0 and it0.text().strip() == '9':
      row9_item = it0
    if it0 and it0.text().strip() == '10':
      qw.cpTable.selectRow(r)
  if row9_item is not None:
    qw.cpTable.scrollToItem(row9_item, QAbstractItemView.PositionAtTop)
  qw.axisWidgetAction.setChecked(True)
  qw.reset_camera(True, False)
  cam = qw.ren.GetActiveCamera()
  fp = np.array(cam.GetFocalPoint(), dtype=float)
  dist = np.linalg.norm(np.array(cam.GetPosition()) - fp)
  pd = np.array([0.45, 0.35, 0.82])
  pd /= np.linalg.norm(pd)
  cam.SetPosition(*(fp + pd * (dist / 1.50)))
  cam.SetViewUp(-0.14, 0.98, 0.14)
  qw.ren.ResetCameraClippingRange()
  composite_grab(app, qw, [(qw.frame, qw.ren)], os.path.join(SCRIPT_DIR, 'qtaim.png'))
  qw.axisWidgetAction.setChecked(False)
  qw.close()
  if mw.qtaimButton.isChecked():
    mw.qtaimButton.click()
  mw.qtaimWindow = None


def make_periodic(app, mw):
  mw.resize(801, 823)
  mw.collapseButton.setChecked(False)
  mw.load_files(['samples/ELFCAR.graphite'])
  wait_mw_ready(app, mw, 'ELFCAR.graphite')
  mw.moleculeButton.setCurrentIndex(0)
  mw.boxBox.setChecked(True)
  mw.cellsABox.setValue(3)
  mw.cellsBBox.setValue(3)
  mw.cellsCBox.setValue(1)
  mw.cellShiftASlider.setValue(0)
  mw.cellShiftBSlider.setValue(0)
  mw.cellShiftCSlider.setValue(0)
  mw.isovalue = 0.80
  mw.opacity = 0.85
  mw.textureDock.color_preset('GBS')
  mw.textureDock.preset('cloud')
  mw.axisWidgetAction.setChecked(False)
  mw.toggle_axis_widget(False)
  wait_mw_ready(app, mw, 'ELFCAR.graphite')
  mw.reset_camera()
  cam = mw.ren.GetActiveCamera()
  cam.SetPosition(-37.525785, 6.3654248, 11.288373)
  cam.SetFocalPoint(-5.8291531, 0.0, -8.206172)
  cam.SetViewUp(0.52201807, -0.012499952, 0.85284282)
  cam.SetViewAngle(30.0)
  cam.SetParallelProjection(0)
  mw.ren.ResetCameraClippingRange()
  composite_grab(app, mw, [(mw.frame, mw.ren)], os.path.join(SCRIPT_DIR, 'periodic.png'))


def make_esp(app, mw):
  mw.resize(801, 823)
  mw.collapseButton.setChecked(False)
  mw.axisWidgetAction.setChecked(False)
  mw.toggle_axis_widget(False)
  mw.load_files(['samples/nitroethene.tddft.chk'])
  wait_mw_ready(app, mw, 'nitroethene.tddft.chk')
  mw.gridPointsBox.setText('80')
  mw.gridPointsBox.editingFinished.emit()
  wait_mw_ready(app, mw, 'nitroethene.tddft.chk')
  select_combo_by_substr(mw.orbitalButton, 'Density')
  wait_mw_ready(app, mw, 'nitroethene.tddft.chk')
  select_combo_by_substr(mw.espSourceButton, 'ESP')
  mw.espBarBox.setChecked(True)
  mw.isovalue = 0.002
  mw.opacity = 0.70
  mw.moleculeButton.setCurrentIndex(0)
  mw.boxBox.setChecked(False)
  mw.textureDock.color_preset('GBS')
  mw.textureDock.preset('matte')
  wait_mw_ready(app, mw, 'nitroethene.tddft.chk')
  mw.reset_camera(True, False)
  set_camera(mw, (0.20, -0.42, 0.88), view_up=(0.0, 0.88, 0.42), zoom=1.45)
  mw.resize(801, 823)
  composite_grab(app, mw, [(mw.frame, mw.ren)], os.path.join(SCRIPT_DIR, 'esp.png'))


def make_complex(app, mw):
  mw.resize(801, 823)
  mw.collapseButton.setChecked(False)
  mw.axisWidgetAction.setChecked(False)
  mw.toggle_axis_widget(False)
  mw.load_files(['samples/BiO.dys.molden.SO.1.Re', 'samples/BiO.dys.molden.SO.1.Im'], explicit_multi=True)
  wait_mw_ready(app, mw, 'BiO.dys.molden.SO.1.Re')
  mw.gridPointsBox.setText('80')
  mw.gridPointsBox.editingFinished.emit()
  wait_mw_ready(app, mw, 'BiO.dys.molden.SO.1.Re')
  mw.textureDock.color_preset('B&W')
  mw.textureDock.preset('plastic')
  select_combo_by_substr(mw.orbitalButton, '1:')
  wait_mw_ready(app, mw, 'BiO.dys.molden.SO.1.Re')
  select_combo_by_substr(mw.signButton, '|')
  mw.isovalue = 0.04
  mw.opacity = 1.0
  wait_mw_ready(app, mw, 'BiO.dys.molden.SO.1.Re')
  mw.reset_camera()
  cam = mw.ren.GetActiveCamera()
  cam.SetPosition(9.7707328, 6.1847108, 15.601615)
  cam.SetFocalPoint(0.0, 0.0, 1.8273654)
  cam.SetViewUp(-0.16611924, 0.9382564, -0.30344576)
  cam.SetViewAngle(30.0)
  cam.SetParallelProjection(0)
  mw.ren.ResetCameraClippingRange()
  mw.resize(801, 823)
  pump(app, 4)
  composite_grab(app, mw, [(mw.frame, mw.ren)], os.path.join(SCRIPT_DIR, 'complex.png'))
  mw.textureDock.preset('metal')
  mw.textureDock.color_preset('GBS')


def make_omega(app, mw):
  mw.resize(1020, 823)
  mw.collapseButton.setChecked(False)
  mw.axisWidgetAction.setChecked(False)
  mw.toggle_axis_widget(False)
  mw.load_files(['samples/nitroethene.tddft.chk'])
  wait_mw_ready(app, mw, 'nitroethene.tddft.chk')
  mw.gridPointsBox.setText('80')
  mw.gridPointsBox.editingFinished.emit()
  wait_mw_ready(app, mw, 'nitroethene.tddft.chk')
  select_combo_by_substr(mw.densityTypeButton, 'Transition')
  pump(app, 6)
  select_combo_by_substr(mw.rootButton, '1 \u2192 5')
  pump(app, 6)
  select_combo_by_substr(mw.orbitalButton, 'Hole density')
  wait_mw_ready(app, mw, 'nitroethene.tddft.chk')
  mw.omegaButton.click()
  pump(app, 8)
  ow = mw.omegaWindow
  ow.resize(470, 480)
  ow.show()
  wait_until(app, lambda: getattr(ow, '_worker', None) is None or not ow._worker.isRunning(), timeout=30.0, msg='Omega compute')
  select_combo_by_substr(ow.rootCombo, '1 \u2192 5')
  select_combo_by_substr(ow.groupingCombo, 'Custom')
  ow.customBox.setText('NO2 = N3, O4, O5; C2H3 = C1, C2, H6-H8')
  ow.customBox.editingFinished.emit()
  ow.customBox.setCursorPosition(0)
  pump(app, 6)
  wait_until(app, lambda: getattr(ow, '_worker', None) is None or not ow._worker.isRunning(), timeout=30.0, msg='Omega custom compute')
  # Trigger conditional density with Hole on NO2 (N3, O4, O5)
  mw.condAtomsBox.setText('N3, O4, O5')
  mw.condAtomsBox.editingFinished.emit()
  wait_mw_ready(app, mw, 'nitroethene.tddft.chk')
  mw.isovalue = 0.002
  mw.opacity = 0.85
  mw.boxBox.setChecked(False)
  mw.textureDock.color_preset('GBS')
  mw.textureDock.preset('matte')
  wait_mw_ready(app, mw, 'nitroethene.tddft.chk')
  mw.reset_camera(True, False)
  set_camera(mw, (0.20, -0.45, 0.87), view_up=(0.0, 0.88, 0.45), zoom=1.45)
  # Shift nitroethene into the left half of the viewport so OmegaWindow sits cleanly on top-right
  cam = mw.ren.GetActiveCamera()
  cam.SetFocalPoint(4.8, 0.0, 0.0)
  cam.SetPosition(4.8 + (cam.GetPosition()[0]), cam.GetPosition()[1], cam.GetPosition()[2])
  mw.ren.ResetCameraClippingRange()
  # Grab MainWindow with VTK, then overlay OmegaWindow on top-right with window frame
  tmp_mw = os.path.join(_TMP_CFG, '_mw_omega.png')
  tmp_ow = os.path.join(_TMP_CFG, '_ow_omega.png')
  composite_grab(app, mw, [(mw.frame, mw.ren)], tmp_mw)
  composite_grab(app, ow, [], tmp_ow)
  from PIL import Image, ImageDraw
  im_mw = Image.open(tmp_mw).convert('RGBA')
  im_ow = Image.open(tmp_ow).convert('RGBA')
  ox, oy = im_mw.width - im_ow.width - 14, 34
  # Subtle shadow + 1px border around floating OmegaWindow
  shadow = Image.new('RGBA', (im_ow.width + 8, im_ow.height + 8), (0, 0, 0, 70))
  im_mw.paste(shadow, (ox - 2, oy + 4), shadow)
  im_mw.paste(im_ow, (ox, oy), im_ow)
  draw = ImageDraw.Draw(im_mw)
  draw.rectangle([ox - 1, oy - 1, ox + im_ow.width, oy + im_ow.height], outline=(70, 70, 70, 255), width=1)
  out_path = os.path.join(SCRIPT_DIR, 'omega.png')
  im_mw.convert('RGB').save(out_path)
  os.chmod(out_path, 0o644)
  print('Saved', os.path.relpath(out_path, REPO_ROOT), f'({im_mw.width}x{im_mw.height})')
  ow.close()
  if mw.omegaButton.isChecked():
    mw.omegaButton.click()
  mw.textureDock.preset('metal')
  mw.textureDock.color_preset('GBS')


def main():
  import argparse
  ap = argparse.ArgumentParser()
  ap.add_argument('--only', nargs='*', default=None)
  args = ap.parse_args()
  targets = {
    'nonorthogonal': make_nonorthogonal,
    'difference': make_difference,
    'labels': make_labels,
    'list': make_list,
    'texture': make_texture,
    'mosaic': make_mosaic,
    'qtaim': make_qtaim,
    'periodic': make_periodic,
    'esp': make_esp,
    'complex': make_complex,
    'omega': make_omega,
  }
  chosen = args.only if args.only else list(targets.keys())
  os.chdir(REPO_ROOT)
  app = QApplication([])
  app.setStyle('Fusion')
  app.setFont(QFont('DejaVu Sans', 9))
  pal = app.palette()
  pal.setColor(QPalette.Highlight, QColor(232, 172, 0))
  pal.setColor(QPalette.HighlightedText, Qt.black)
  app.setPalette(pal)
  try:
    for name in chosen:
      for entry in os.listdir(_TMP_CFG):
        p = os.path.join(_TMP_CFG, entry)
        if os.path.isdir(p):
          shutil.rmtree(p, ignore_errors=True)
        else:
          os.remove(p)
      mw = MainWindow()
      mw.show()
      pump(app, 6)
      try:
        targets[name](app, mw)
      finally:
        mw.close()
        mw.deleteLater()
        app.processEvents()
  finally:
    shutil.rmtree(_TMP_CFG, ignore_errors=True)


if __name__ == '__main__':
  main()
