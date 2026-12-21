################################################################################
# Reusable custom Qt/VTK widgets for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import os.path
import sys
from pegamoid.importqt import (
  Qt, QEvent, QSize, QTimer, QKeySequence, QColor, QPalette,
  QApplication, QWidget, QFrame, QHBoxLayout, QLineEdit, QToolButton, QMenu, QDialog, QDialogButtonBox,
  QStyle, QToolTip, QColorDialog, uic, QVTKRenderWindowInteractor, exec_qt, qt_to_qsize,
)
from pegamoid.render import format_camera, apply_camera_to_vtk
from pegamoid.vtk_tools import vtk, check_vtk_opengl, format_opengl_error


def group_widgets(*args, **kwargs):
  layout = QHBoxLayout()
  layout.setSpacing(kwargs.get('spacing', 0))
  layout.setContentsMargins(0, 0, 0, 0)
  for w in args:
    layout.addWidget(w)
  group = QFrame()
  group.setLayout(layout)
  return group


def set_tab_order(widgets):
  """Chain QWidget.setTabOrder across widgets in visual order.

  Keeps LineEditWithButton's inline button right after its edit box and
  expands QDialogButtonBox into its child buttons in layout order.
  """
  chain = []
  for w in widgets:
    if (w is None):
      continue
    if isinstance(w, QDialogButtonBox):
      chain.append(w)
      lay = w.layout()
      if (lay is not None):
        for i in range(lay.count()):
          btn = lay.itemAt(i).widget()
          if (btn is not None):
            chain.append(btn)
      else:
        chain.extend(w.buttons())
    else:
      chain.append(w)
      if isinstance(w, LineEditWithButton):
        chain.append(w.button)
  for a, b in zip(chain, chain[1:]):
    if (a.window() is b.window()):
      QWidget.setTabOrder(a, b)


def window_size_for_save(win, saved_size=None):
  """Return the non-maximized/non-minimized QSize to persist in settings."""
  if win.isVisible() and (not win.isMinimized()):
    if win.isMaximized():
      return qt_to_qsize(win.normalGeometry().size()) or saved_size or QSize(win.size())
    return QSize(win.size())
  return QSize(saved_size) if (saved_size is not None) else QSize(win.size())


def toggle_options_collapse(window):
  """Collapse or expand a window's bottom optionsDock while preserving its shortcut."""
  collapsed = bool(window.collapseButton.isChecked())
  max_h = 0 if collapsed else 16777215
  for widget in window.optionsDock.collapse_list:
    widget.setMaximumHeight(max_h)
    widget.updateGeometry()
  shortcut = window.collapseButton.shortcut()
  window.collapseButton.setText('Show options' if collapsed else 'Collapse')
  window.collapseButton.setShortcut(shortcut)
  window.optionsDock.updateGeometry()
  if (window.layout() is not None):
    window.layout().activate()
  vtk_w = getattr(window, 'vtkWidget', None)
  if (vtk_w is not None) and hasattr(vtk_w, 'schedule_resize_render'):
    vtk_w.schedule_resize_render()


def copy_camera_to_clipboard(window):
  """Copy ``window.ren``'s active camera specification to the system clipboard."""
  if (getattr(window, 'ren', None) is None):
    return None
  cam_str = format_camera(window.ren.GetActiveCamera())
  cb = QApplication.clipboard()
  if (cb is not None):
    cb.setText(cam_str)
  window.setStatus('Camera view copied to clipboard.', force=True)
  return cam_str


def paste_camera_from_clipboard(window, text=None):
  """Apply a camera specification (argument or clipboard) to ``window.ren``."""
  if (getattr(window, 'ren', None) is None):
    return False
  if (not isinstance(text, str)):
    cb = QApplication.clipboard()
    text = cb.text() if (cb is not None) else ''
  text = str(text or '').strip()
  if (not text):
    window.show_error('Clipboard does not contain a camera view.')
    return False
  try:
    cam_dict = apply_camera_to_vtk(
      window.ren.GetActiveCamera(), text,
      default_orthographic=bool(window.orthographicAction.isChecked()),
    )
  except ValueError as e:
    window.show_error('Invalid camera view in clipboard:\n{0}'.format(e))
    return False
  window.orthographicAction.blockSignals(True)
  window.orthographicAction.setChecked(bool(cam_dict['orthographic']))
  window.orthographicAction.blockSignals(False)
  window.vtk_update()
  window.setStatus('Camera view applied.', force=True)
  return True


class SimpleVTK(QVTKRenderWindowInteractor):
  def __init__(self, *args, **kwargs):
    custom_rw = ('rw' in kwargs)
    self._offscreen_noop = (
      (os.environ.get('QT_QPA_PLATFORM', '') == 'offscreen')
      and ('VTK_DEFAULT_OPENGL_WINDOW' not in os.environ)
    )
    if self._offscreen_noop and (not custom_rw) and hasattr(vtk, 'vtkGenericOpenGLRenderWindow'):
      class _OffscreenRW(vtk.vtkGenericOpenGLRenderWindow):
        def Render(self):
          pass
        def MakeCurrent(self):
          pass
        def Finalize(self):
          pass
      kwargs['rw'] = _OffscreenRW()
    super().__init__(*args, **kwargs)
    self.setFocusPolicy(Qt.ClickFocus)
    if self._offscreen_noop:
      self.Initialize = lambda: None
    elif (not custom_rw):
      ok, reason = check_vtk_opengl(self.GetRenderWindow(), require_window=True)
      if (not ok):
        self.Finalize = lambda: None
        win = self.window()
        if hasattr(win, 'deltmp'):
          win.deltmp()
        sys.stderr.write('Error: {0}\n'.format(format_opengl_error(reason, interactive=True)))
        sys.exit(1)
    self._in_resize_sync = False
    self._resize_sync_pending = False
    self._resize_render_timer = QTimer(self)
    self._resize_render_timer.setSingleShot(True)
    self._resize_render_timer.timeout.connect(self._sync_render_after_resize)
  def schedule_resize_render(self):
    if (not self._offscreen_noop) and hasattr(self, '_resize_render_timer'):
      if getattr(self, '_in_resize_sync', False):
        self._resize_sync_pending = True
      else:
        self._resize_render_timer.start(0)
  def _sync_render_after_resize(self):
    if self._offscreen_noop or (not self.isVisible()):
      return
    if getattr(self, '_in_resize_sync', False):
      self._resize_sync_pending = True
      return
    win = self.window()
    if getattr(win, '_shutting_down_vtk', False):
      return
    rw = self.GetRenderWindow()
    if (rw is None):
      return
    self._in_resize_sync = True
    try:
      for _ in range(8):
        self._resize_sync_pending = False
        if hasattr(QApplication, 'sync'):
          try:
            QApplication.sync()
          except Exception:
            pass
        if self._offscreen_noop or (not self.isVisible()) or getattr(win, '_shutting_down_vtk', False):
          return
        scale = self._getPixelRatio()
        w = int(round(scale * self.width()))
        h = int(round(scale * self.height()))
        if (w <= 0) or (h <= 0):
          return
        rw.SetDPI(int(round(72 * scale)))
        vtk.vtkRenderWindow.SetSize(rw, w, h)
        self._Iren.SetSize(w, h)
        self._Iren.ConfigureEvent()
        if hasattr(win, 'vtk_update') and getattr(win, 'ready', False):
          win.vtk_update()
        else:
          rw.Render()
        scale2 = self._getPixelRatio()
        w2 = int(round(scale2 * self.width()))
        h2 = int(round(scale2 * self.height()))
        if (not self._resize_sync_pending) and ((w2, h2) == (w, h)):
          break
      if self._resize_sync_pending and hasattr(self, '_resize_render_timer'):
        self._resize_render_timer.start(0)
    finally:
      self._in_resize_sync = False
  def paintEvent(self, event):
    if (not self._offscreen_noop) and self.isVisible():
      rw = self.GetRenderWindow()
      if (rw is not None):
        scale = self._getPixelRatio()
        w = int(round(scale * self.width()))
        h = int(round(scale * self.height()))
        if (w > 0) and (h > 0) and (tuple(rw.GetSize()) != (w, h)):
          rw.SetDPI(int(round(72 * scale)))
          vtk.vtkRenderWindow.SetSize(rw, w, h)
          self._Iren.SetSize(w, h)
          self._Iren.ConfigureEvent()
    super().paintEvent(event)
  def Finalize(self):
    if hasattr(self, '_resize_render_timer'):
      self._resize_render_timer.stop()
    super().Finalize()
  def closeEvent(self, event):
    if hasattr(self, '_resize_render_timer'):
      self._resize_render_timer.stop()
    super().closeEvent(event)
  def resizeEvent(self, event):
    super().resizeEvent(event)
    win = self.window()
    sc = getattr(win, 'screenshot', None)
    if ((sc is not None) and hasattr(sc, 'sync_default_size')):
      sc.sync_default_size()
    self.schedule_resize_render()
  def keyPressEvent(self, event):
    pass
  def keyReleaseEvent(self, event):
    pass
  def contextMenuEvent(self, event):
    event.accept()


class LineEditWithButton(QLineEdit):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.button = QToolButton(self)
    self.button.setCursor(Qt.ArrowCursor)
    self.button.setStyleSheet('QToolButton {border: none; padding: 0;} QToolButton:focus {border: 1px dotted palette(text);}')
    self.button.hide()
    frameWidth = self.style().pixelMetric(QStyle.PM_DefaultFrameWidth)
    self.setStyleSheet('QLineEdit {{padding-right: {0}px;}}'.format(self.button.sizeHint().width() + frameWidth + 1))
    msz = self.minimumSizeHint()
    self.setMinimumSize(max(msz.width(), self.button.sizeHint().height() + 2*frameWidth + 2), msz.height())
  def resizeEvent(self, event):
    sz = self.button.sizeHint()
    frameWidth = self.style().pixelMetric(QStyle.PM_DefaultFrameWidth)
    self.button.move(self.rect().right() - frameWidth - sz.width(), (self.rect().bottom() + 1 - sz.height())//2)
  def setButton(self, text):
    self.button.setText(text)
    sz = self.button.sizeHint()
    frameWidth = self.style().pixelMetric(QStyle.PM_DefaultFrameWidth)
    self.setStyleSheet('QLineEdit {{padding-right: {0}px;}}'.format((sz.width() if text else 0) + frameWidth + 1))
    self.button.resize(sz)
    self.button.move(self.rect().right() - frameWidth - sz.width(), (self.rect().bottom() + 1 - sz.height())//2)
    self.button.setVisible(bool(text))


# A menu with tooltips
class MenuTT(QMenu):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
  def event(self, e):
    if ((e.type() == QEvent.ToolTip) and (self.activeAction() != 0)):
      try:
        QToolTip.showText(e.globalPos(), self.activeAction().toolTip())
      except AttributeError:
        pass
    elif (e.type() != QEvent.Timer):
      QToolTip.hideText()
    return super().event(e)


# A button for selecting colors
class ColorButton(QToolButton):
  def __init__(self, *args, color=(0, 0, 0), **kwargs):
    if args and not isinstance(args[0], QWidget):
      color, args = args[0], args[1:]
    super().__init__(*args, **kwargs)
    self.setToolButtonStyle(Qt.ToolButtonTextOnly)
    self.setAutoFillBackground(True)
    self.setText('\u2003')
    self.color = QColor()
    self.set_color(color)
    self.clicked.connect(self.color_select)
  def set_color(self, color):
    try:
      self.color.setRgbF(*color.getRgbF())
    except AttributeError:
      self.color.setRgbF(*color)
    pal = QPalette()
    trans = pal.color(QPalette.Window)
    trans.setAlphaF(0)
    pal.setColor(QPalette.Window, trans)
    pal.setColor(QPalette.Button, self.color)
    self.setPalette(pal)
  def color_select(self):
    color = QColorDialog().getColor(self.color, self)
    if (not color.isValid()):
      return
    self.set_color(color)


class ScrollMessageBox(QDialog):
  def __init__(self, *args, title=None, html=None, min_size=None, initial_size=None, **kwargs):
    super().__init__(*args, **kwargs)
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'ScrollMessageBox.ui'), self)
    self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
    self.scroll.setTabChangesFocus(True)
    self.scroll.viewport().setAutoFillBackground(False)
    set_tab_order([self.scroll, self.bbox])
    if title is not None:
      self.setWindowTitle(title)
    if min_size is not None:
      self.scroll.setMinimumSize(*min_size)
    if initial_size is not None:
      self.resize(*initial_size)
    if html is None:
      html = '''
             <p>In the render window:<br>
             &nbsp;&nbsp;<b>Left button</b>: Rotate (click on an atom to toggle its name, or to select atoms for conditional densities)<br>
             &nbsp;&nbsp;<b>Right button</b>, <b>Ctrl+Shift+Left button</b>, <b>Wheel</b>: Zoom<br>
             &nbsp;&nbsp;<b>Middle button</b>, <b>Shift+Left button</b>: Translate<br>
             &nbsp;&nbsp;<b>Ctrl+Left button</b>: Rotate in the screen plane</p>
             <p><b>P</b>: Toggle orthographic projection</p>
             <p><b>R</b>: Fit the view to the scene</p>
             <p><b>Shift+R</b>: Reset camera to default position</p>
             <p><b>Ctrl+Shift+C</b>/<b>Ctrl+Shift+V</b>: Copy/paste camera view (also accepted by <code>--camera</code>)</p>
             <p><b>Ctrl+Alt+C</b>/<b>Ctrl+Alt+V</b>: Copy/paste grid specification (also accepted by <code>--grid</code>)</p>
             <p><b>Shift+I</b>: Configure scene lights</p>
             <p><b>Shift+M</b>: Toggle visibility of atoms without basis functions</p>
             <p><b>Shift+A</b>: Toggle antialiasing to reduce image pixelation</p>
             <p><b>Shift+B</b>: Configure background colors</p>
             <p><b>Shift+X</b>: Toggle axis orientation widget</p>
             <p><b>{0}</b>: Load file</p>
             <p><b>Ctrl+Shift+I</b>: Show input file info / properties</p>
             <p><b>Ctrl+R</b>: Overwrite file</p>
             <p><b>Ctrl+H</b>: Save HDF5 file</p>
             <p><b>Ctrl+I</b>: Save InpOrb file</p>
             <p><b>Ctrl+C</b>: Save cube file</p>
             <p><b>Ctrl+P</b>: Save PNG image</p>
             <p><b>{1}</b>: Clear orbitals</p>
             <p><b>{2}</b>: Quit</p>
             <p><b>{3}</b>: Show this window</p>
             <p><b>Ctrl+Shift+W</b> / <b>Shift+F1</b>: Widget help (&ldquo;What&rsquo;s This?&rdquo;)</p>
             <p><b>Esc</b>: Interrupt current calculation</p>
             <p><b>Ctrl+_</b>: Collapse/expand options panel</p>
             <p><b>PgUp</b>/<b>PgDown</b>: Switch to previous/next orbital</p>
             <p><b>Alt+PgUp</b>/<b>Alt+PgDown</b>: Switch to previous/next orbital set</p>
             <p><b>Shift+PgUp</b>/<b>Shift+PgDown</b>: Switch to previous/next root or AO basis mode</p>
             <p><b>Ctrl+PgUp</b>/<b>Ctrl+PgDown</b>: Switch to previous/next irrep</p>
             <p><b>A</b>/<b>B</b>/<b>E</b>: Switch to alpha/hole, beta/particle or natural orbitals, respectively</p>
             <p><b>Shift+S</b>: Toggle sorting of orbital list by occupation &amp; energy</p>
             <p><b>Ctrl+L</b>: Show/hide full list of orbitals</p>
             <p><b>Shift+L</b>: Show/hide mosaic of orbitals</p>
             <p><b>Shift+D</b>: Show/hide electron density analysis window</p>
             <p><b>Shift+C</b>: Show/hide &Omega;<sub>AB</sub> charge-transfer matrix window</p>
             <p><b>F</b>: Change orbital type to frozen</p>
             <p><b>I</b>: Change orbital type to inactive</p>
             <p><b>1</b>: Change orbital type to RAS1 (active)</p>
             <p><b>2</b>: Change orbital type to RAS2 (active)</p>
             <p><b>3</b>: Change orbital type to RAS3 (active)</p>
             <p><b>S</b>: Change orbital type to secondary</p>
             <p><b>D</b>: Change orbital type to deleted</p>
             <p><b>0</b>: Restore initial orbital type</p>
             <p><b>+</b>/<b>-</b>, <b>Shift++</b>/<b>Shift+-</b>: Increase/decrease isosurface value in smaller or larger steps</p>
             <p><b>Alt+V</b>: Set focus to isosurface value</p>
             <p><b>O</b>/<b>T</b>, <b>Shift+O</b>/<b>Shift+T</b>: Increase/decrease opacity in smaller or larger steps</p>
             <p><b>Alt+O</b>: Set focus to opacity</p>
             <p><b>Ctrl+S</b>: Toggle isosurface display</p>
             <p><b>Ctrl+Shift+PgUp</b>/<b>Ctrl+Shift+PgDown</b>: Cycle through the different sign displays</p>
             <p><b>Ctrl+N</b>: Toggle nodal surface display</p>
             <p><b>Ctrl+A</b>: Cycle through molecule representations</p>
             <p><b>Ctrl+M</b>: Toggle name labels display</p>
             <p><b>Ctrl+D</b>: Cycle dipole / transition dipole display</p>
             <p><b>Ctrl+B</b>: Toggle grid box display</p>
             <p><b>Alt+B</b>: Set focus to box size</p>
             <p><b>Ctrl+T</b>: Show/hide grid box transform editor</p>
             <p><b>Ctrl+F</b>: Fit the box to the molecule (align and resize)</p>
             <p><b>Alt+G</b>: Set focus to grid points</p>
             <p><b>Alt+C</b>: Set focus to periodic cells (when viewing a periodic grid)</p>
             <p><b>X</b>: Show/hide texture and color settings</p>
             '''.format(
                 QKeySequence(QKeySequence.Open).toString(),
                 QKeySequence(QKeySequence.Close).toString(),
                 QKeySequence(QKeySequence.Quit).toString(),
                 QKeySequence(QKeySequence.HelpContents).toString()
                 )
    self.scroll.setHtml(html)
    self.bbox.accepted.connect(self.accept)
