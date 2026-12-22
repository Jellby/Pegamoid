################################################################################
# Orbitals mosaic window, tiles, and mosaic dialogs for Pegamoid
################################################################################
# License: GPL v3.0
# © 2026, Ignacio Fdez. Galván
################################################################################

import os.path
import time
from functools import partial
import numpy as np

from pegamoid.importqt import (
  Qt, QTimer, QRectF, QSize, QColor, QCursor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap,
  QApplication, QWidget, QFrame, QLabel, QToolButton, QDialog, QDialogButtonBox, QFileDialog, QShortcut,
  QHBoxLayout, QVBoxLayout, QSizePolicy, uic, exec_qt, qt_to_qsize,
)
from pegamoid.functions import background_color, qt_to_py, qt_to_bool, snap, common_phase, classify_common_phase
from pegamoid.compute import is_gpu_backend, needs_compilation, ensure_backend_ready
from pegamoid.orbitals import normalize_density_label, parse_density_label
from pegamoid.vtk_tools import (
  vtk, numpy_support, set_opacity_wrapper, clone_translated_actors,
  set_actor_group_visibility, clone_intercell_bond_actors, build_phase_sign_lut,
  sync_aoi_shader,
)
from pegamoid.render import IsosurfacePipeline, VolumePipeline, attach_aoi_shader_mapper, set_molecule_mappers
from pegamoid.widgets import SimpleVTK, LineEditWithButton, MenuTT, ScrollMessageBox, set_tab_order, window_size_for_save
from pegamoid.dialogs import BaseScreenshotDialog
from pegamoid.qtaim import make_qtaim_representation_actors

class MosaicActionButton(QToolButton):

  def __init__(self, kind, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.kind = kind
    self.active_color = QColor('#d00000')
    self.normal_color = QColor('#333333')
    self.is_active = False
    self.setFixedSize(20, 20)
    self.setCursor(Qt.ArrowCursor)
    self.setFocusPolicy(Qt.NoFocus)
    self.setStyleSheet('QToolButton { border: none; background: transparent; padding: 0px; margin: 0px; }')

  def paintEvent(self, event):
    painter = QPainter(self)
    painter.setRenderHint(QPainter.Antialiasing, True)
    rect = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
    if (self.underMouse()):
      painter.setPen(Qt.NoPen)
      painter.setBrush(QColor(0, 0, 0, 28))
      painter.drawRoundedRect(rect.adjusted(1.0, 1.0, -1.0, -1.0), 3.0, 3.0)
    cx = rect.center().x()
    cy = rect.center().y()
    if (self.kind == 'live'):
      color = self.active_color if self.is_active else self.normal_color
      painter.setPen(Qt.NoPen)
      painter.setBrush(color)
      r = 4.2
      painter.drawEllipse(QRectF(cx - r, cy - r, 2.0 * r, 2.0 * r))
    elif (self.kind == 'remove'):
      pen = QPen(self.normal_color, 1.8, Qt.SolidLine, Qt.RoundCap)
      painter.setPen(pen)
      d = 4.0
      painter.drawLine(QRectF(cx - d, cy - d, 2.0 * d, 2.0 * d).topLeft(), QRectF(cx - d, cy - d, 2.0 * d, 2.0 * d).bottomRight())
      painter.drawLine(QRectF(cx - d, cy - d, 2.0 * d, 2.0 * d).bottomLeft(), QRectF(cx - d, cy - d, 2.0 * d, 2.0 * d).topRight())
    painter.end()


class MosaicTile(QFrame):

  def __init__(self, mosaic, idx, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.mosaic = mosaic
    self.idx = idx
    self.paired = bool(self.mosaic.is_transition())
    self.is_live = False
    self.selected = False
    self.pixmap = None
    self.pixmap2 = None
    self.vtkWidget = None
    self.vtkWidget2 = None
    self.ren = None
    self.ren2 = None
    self.live_data = None
    self.live_data2 = None
    self._overlay_actor = None
    self._overlay_img = None
    self._overlay_actor2 = None
    self._overlay_img2 = None
    self._hover_btn = None
    self._left_press_pos = None
    self._left_modifiers = Qt.NoModifier
    self._left_dragging = False
    self._right_dragging = False
    self._style_state = None
    self.setObjectName('MosaicTile')
    self.margin = 3
    self.inner_size = self.mosaic.tile_size
    self.arrow_width = 24 if self.paired else 0
    self.inner_w = (2 * self.inner_size + self.arrow_width) if self.paired else self.inner_size
    self.inner_h = self.inner_size
    self.outer_w = self.inner_w + 2 * self.margin
    self.outer_h = self.inner_h + 2 * self.margin
    self.setFixedSize(self.outer_w, self.outer_h)

    self.tileBody = QFrame(self)
    self.tileBody.setObjectName('MosaicTileBody')
    self.tileBody.setGeometry(self.margin, self.margin, self.inner_w, self.inner_h)

    self.viewContainer = QWidget(self.tileBody)
    self.viewContainer.setGeometry(0, 0, self.inner_size, self.inner_size)
    self.viewLayout = QVBoxLayout(self.viewContainer)
    self.viewLayout.setContentsMargins(0, 0, 0, 0)
    self.viewLayout.setSpacing(0)

    self.imageLabel = QLabel(self.viewContainer)
    self.imageLabel.setFixedSize(self.inner_size, self.inner_size)
    self.imageLabel.setAlignment(Qt.AlignCenter)
    self.imageLabel.setStyleSheet('background: transparent; border: none;')
    self.viewLayout.addWidget(self.imageLabel)

    if (self.paired):
      self.arrowLabel = QLabel(u'→', self.tileBody)
      self.arrowLabel.setGeometry(self.inner_size, 0, self.arrow_width, self.inner_size)
      self.arrowLabel.setAlignment(Qt.AlignCenter)
      self.arrowLabel.setAttribute(Qt.WA_TransparentForMouseEvents, True)
      self.arrowLabel.setStyleSheet('background: transparent; border: none; color: black; font-family: sans-serif; font-size: 14pt; font-weight: bold;')

      self.viewContainer2 = QWidget(self.tileBody)
      self.viewContainer2.setGeometry(self.inner_size + self.arrow_width, 0, self.inner_size, self.inner_size)
      self.viewLayout2 = QVBoxLayout(self.viewContainer2)
      self.viewLayout2.setContentsMargins(0, 0, 0, 0)
      self.viewLayout2.setSpacing(0)

      self.imageLabel2 = QLabel(self.viewContainer2)
      self.imageLabel2.setFixedSize(self.inner_size, self.inner_size)
      self.imageLabel2.setAlignment(Qt.AlignCenter)
      self.imageLabel2.setStyleSheet('background: transparent; border: none;')
      self.viewLayout2.addWidget(self.imageLabel2)
    else:
      self.arrowLabel = None
      self.viewContainer2 = None
      self.viewLayout2 = None
      self.imageLabel2 = None

    self.liveButton = MosaicActionButton('live', self.tileBody)
    self.liveButton.setCheckable(True)
    self.liveButton.move(self.inner_w - 42, 2)
    self.liveButton.setToolTip('Toggle live 3D view (Ctrl+Click)')
    self.liveButton.setWhatsThis('Switch this orbital tile between a static snapshot and a live 3D view synchronized with the main window.')

    self.removeButton = MosaicActionButton('remove', self.tileBody)
    self.removeButton.move(self.inner_w - 22, 2)
    self.removeButton.setToolTip('Remove orbital from mosaic')
    self.removeButton.setWhatsThis('Hide this orbital from the mosaic view. It can be added back using the toolbar at the bottom.')

    self.textLabel = QLabel(self.tileBody)
    self.textLabel.setGeometry(4, self.inner_h - 20, self.inner_w - 8, 18)
    self.textLabel.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    self.textLabel.setAttribute(Qt.WA_TransparentForMouseEvents, True)
    self.textLabel.setStyleSheet('background: transparent; border: none; color: black; font-family: monospace; font-size: 9pt;')

    if (self.arrowLabel is not None):
      self.arrowLabel.raise_()
    self.liveButton.raise_()
    self.removeButton.raise_()
    self.textLabel.raise_()

    self.liveButton.toggled.connect(self.set_live)
    self.removeButton.clicked.connect(partial(self.mosaic.remove_tile, self.idx))
    self.update_style()

  def is_complete_static(self):
    if (self.paired):
      return (self.pixmap is not None) and (self.pixmap2 is not None)
    return (self.pixmap is not None)

  def set_pixmap(self, pixmap, pixmap2=None):
    self.pixmap = pixmap
    if (pixmap is not None):
      self.imageLabel.setPixmap(pixmap)
    else:
      self.imageLabel.clear()
    if (self.paired and (self.imageLabel2 is not None)):
      self.pixmap2 = pixmap2
      if (pixmap2 is not None):
        self.imageLabel2.setPixmap(pixmap2)
      else:
        self.imageLabel2.clear()

  def get_tile_bg(self):
    main = self.mosaic.parent()
    if (self.paired):
      mo_list = main.orbitals.MO_b if (main.orbitals is not None) else None
    else:
      mo_list = main.MO
    if ((mo_list is None) or (self.idx > len(mo_list))):
      bg = background_color['?']
    else:
      orb = mo_list[self.idx - 1]
      tp = orb.get('newtype', orb['type'])
      bg = background_color[tp if main.bgcolorbytype else '?']
    rgb = (int(round(bg[0] * 255)), int(round(bg[1] * 255)), int(round(bg[2] * 255)))
    return (bg, rgb)

  def set_selected(self, selected):
    selected = bool(selected)
    if (self.selected != selected):
      self.selected = selected
      self.update_style()
      if (self.is_live):
        self.render_live()

  def _upload_overlay_image(self, qimg, ren, actor_attr, img_attr):
    s = self.inner_size
    bpl = qimg.bytesPerLine()
    ptr = qimg.bits()
    if (hasattr(ptr, 'setsize')):
      ptr.setsize(s * bpl)
    arr = np.frombuffer(ptr, dtype=np.uint8)[:s * bpl].reshape((s, bpl))[:, :s * 4].reshape((s, s, 4))[::-1, :, :].copy()
    vtk_arr = numpy_support.numpy_to_vtk(arr.reshape(-1, 4), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    actor = getattr(self, actor_attr)
    img = getattr(self, img_attr)
    if (actor is None):
      img = vtk.vtkImageData()
      img.SetDimensions(s, s, 1)
      img.GetPointData().SetScalars(vtk_arr)
      mapper = vtk.vtkImageMapper()
      try:
        mapper.SetInputData(img)
      except AttributeError:
        mapper.SetInput(img)
      mapper.SetColorWindow(255.0)
      mapper.SetColorLevel(127.5)
      actor = vtk.vtkActor2D()
      actor.SetMapper(mapper)
      actor.SetPosition(0, 0)
      ren.AddActor(actor)
      setattr(self, actor_attr, actor)
      setattr(self, img_attr, img)
    else:
      img.GetPointData().SetScalars(vtk_arr)
      img.Modified()

  def _draw_buttons_on_painter(self, painter, s):
    live_rect = QRectF(float(s - 42), 2.0, 20.0, 20.0)
    if (self._hover_btn == 'live'):
      painter.setPen(Qt.NoPen)
      painter.setBrush(QColor(0, 0, 0, 28))
      painter.drawRoundedRect(live_rect.adjusted(1.0, 1.0, -1.0, -1.0), 3.0, 3.0)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor('#d00000') if self.is_live else QColor('#333333'))
    r = 4.2
    painter.drawEllipse(QRectF(live_rect.center().x() - r, live_rect.center().y() - r, 2.0 * r, 2.0 * r))

    rem_rect = QRectF(float(s - 22), 2.0, 20.0, 20.0)
    if (self._hover_btn == 'remove'):
      painter.setPen(Qt.NoPen)
      painter.setBrush(QColor(0, 0, 0, 28))
      painter.drawRoundedRect(rem_rect.adjusted(1.0, 1.0, -1.0, -1.0), 3.0, 3.0)
    pen = QPen(QColor('#333333'), 1.8, Qt.SolidLine, Qt.RoundCap)
    painter.setPen(pen)
    d = 4.0
    cx = rem_rect.center().x()
    cy = rem_rect.center().y()
    box = QRectF(cx - d, cy - d, 2.0 * d, 2.0 * d)
    painter.drawLine(box.topLeft(), box.bottomRight())
    painter.drawLine(box.bottomLeft(), box.topRight())

  def _update_vtk_overlay(self):
    if ((not self.is_live) or (self.ren is None)):
      return
    s = self.inner_size
    w = self.inner_w
    h = self.inner_h
    full_img = QImage(w, h, QImage.Format_RGBA8888)
    full_img.fill(Qt.transparent)
    painter = QPainter(full_img)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.TextAntialiasing, True)

    self._draw_buttons_on_painter(painter, w)

    if (self.paired):
      afont = QFont('sans-serif', 14)
      afont.setBold(True)
      painter.setFont(afont)
      painter.setPen(QColor('black'))
      painter.drawText(QRectF(float(s), 0.0, float(self.arrow_width), float(s)), Qt.AlignCenter, u'→')

    font = QFont('monospace', 9)
    painter.setFont(font)
    painter.setPen(QColor('black'))
    painter.drawText(QRectF(4.0, float(h - 20), float(w - 8), 18.0), Qt.AlignLeft | Qt.AlignVCenter, self.textLabel.text())

    if (not self.selected):
      painter.setRenderHint(QPainter.Antialiasing, False)
      painter.setPen(QPen(QColor(0, 0, 0, 50), 1.0))
      painter.setBrush(Qt.NoBrush)
      painter.drawRect(0, 0, w - 1, h - 1)
    painter.end()

    if (not self.paired):
      self._upload_overlay_image(full_img, self.ren, '_overlay_actor', '_overlay_img')
    else:
      qimg1 = full_img.copy(0, 0, s, s)
      self._upload_overlay_image(qimg1, self.ren, '_overlay_actor', '_overlay_img')
      if (self.arrowLabel is not None):
        self.arrowLabel.setPixmap(QPixmap.fromImage(full_img.copy(s, 0, self.arrow_width, s)))
      if (self.ren2 is not None):
        qimg2 = full_img.copy(s + self.arrow_width, 0, s, s)
        self._upload_overlay_image(qimg2, self.ren2, '_overlay_actor2', '_overlay_img2')

  def update_style(self, force=False):
    mo_list = self.mosaic.get_primary_mo_list()
    if ((mo_list is None) or (self.idx > len(mo_list))):
      return
    bg, rgb = self.get_tile_bg()
    label_text = self.mosaic.format_label(self.idx)
    state = (rgb, self.selected, self.is_live, label_text, self.paired)
    if ((not force) and (state == self._style_state)):
      return
    self._style_state = state
    if (self.selected):
      outer_bg = '#111111'
      inner_border = 'none'
    else:
      outer_bg = 'transparent'
      inner_border = 'none' if self.is_live else '1px solid rgba(0, 0, 0, 50)'
    self.setStyleSheet('#MosaicTile {{ background-color: {0}; border: none; }}'.format(outer_bg))
    self.tileBody.setStyleSheet('#MosaicTileBody {{ background-color: rgb({0}, {1}, {2}); border: {3}; }}'.format(rgb[0], rgb[1], rgb[2], inner_border))
    self.textLabel.setText(label_text)
    tip_text = self.mosaic.format_tile_tooltip(self.idx, label_text)
    self.setToolTip(tip_text)
    self.tileBody.setToolTip(tip_text)
    self.liveButton.is_active = self.is_live
    self.liveButton.update()
    if (self.is_live):
      if (self.ren is not None):
        self.ren.SetBackground(*bg)
      if (self.ren2 is not None):
        self.ren2.SetBackground(*bg)
      self._update_vtk_overlay()

  def _create_live_vtk_widget(self, container, layout, vtkmo):
    try:
      w = SimpleVTK(container, stereo=1)
    except TypeError:
      w = SimpleVTK(container, Qt.WindowFlags(), stereo=1)
    w.setFixedSize(self.inner_size, self.inner_size)
    layout.addWidget(w)
    w.show()
    rw = w.GetRenderWindow()
    rw.SetAlphaBitPlanes(1)
    rw.SetMultiSamples(0)
    ren = vtk.vtkRenderer()
    ren.UseDepthPeelingOn()
    if hasattr(ren, 'UseDepthPeelingForVolumesOn'):
      ren.UseDepthPeelingForVolumesOn()
    ren.SetMaximumNumberOfPeels(20)
    rw.AddRenderer(ren)
    iren = rw.GetInteractor()
    style = vtk.vtkInteractorStyleUser()
    style.AddObserver(vtk.vtkCommand.LeftButtonPressEvent, self._vtk_left_press)
    style.AddObserver(vtk.vtkCommand.LeftButtonReleaseEvent, self._vtk_left_release)
    style.AddObserver(vtk.vtkCommand.RightButtonPressEvent, self._vtk_right_press)
    style.AddObserver(vtk.vtkCommand.RightButtonReleaseEvent, self._vtk_right_release)
    style.AddObserver(vtk.vtkCommand.MouseMoveEvent, self._vtk_mouse_move)
    iren.SetInteractorStyle(style)
    w.Initialize()
    data = self.mosaic.populate_renderer(ren, vtkmo)
    return (w, ren, data)

  def set_live(self, live):
    if (live == self.is_live):
      return
    if (live):
      self.is_live = True
      self._hover_btn = None
      self.imageLabel.hide()
      if (self.imageLabel2 is not None):
        self.imageLabel2.hide()
      self.liveButton.hide()
      self.removeButton.hide()
      self.textLabel.hide()
      if (self.paired):
        arr_h, arr_p = self.mosaic.compute_pair_orbital(self.idx)
        self.vtkWidget, self.ren, self.live_data = self._create_live_vtk_widget(self.viewContainer, self.viewLayout, arr_h)
        self.vtkWidget2, self.ren2, self.live_data2 = self._create_live_vtk_widget(self.viewContainer2, self.viewLayout2, arr_p)
      else:
        arr_1 = self.mosaic.compute_single_orbital(self.idx)
        self.vtkWidget, self.ren, self.live_data = self._create_live_vtk_widget(self.viewContainer, self.viewLayout, arr_1)
      self.update_style(force=True)
      self.mosaic.sync_tile_live_properties(self)
      self.render_live()
      self.mosaic.schedule_live_render()
      try:
        self.mosaic.parent().vtkWidget.GetRenderWindow().MakeCurrent()
      except:
        pass
    else:
      pix1 = None
      pix2 = None
      if ((self.ren is not None) and (self.vtkWidget is not None)):
        if (self._overlay_actor is not None):
          self._overlay_actor.VisibilityOff()
        pix1 = self.mosaic.capture_from_renderer(self.ren, self.vtkWidget.GetRenderWindow())
      if (self.paired and (self.ren2 is not None) and (self.vtkWidget2 is not None)):
        if (self._overlay_actor2 is not None):
          self._overlay_actor2.VisibilityOff()
        pix2 = self.mosaic.capture_from_renderer(self.ren2, self.vtkWidget2.GetRenderWindow())
      self.set_pixmap(pix1, pix2)
      self.is_live = False
      self.destroy_live_vtk()
      try:
        self.mosaic.parent().vtkWidget.GetRenderWindow().MakeCurrent()
      except:
        pass
      self.imageLabel.show()
      if (self.imageLabel2 is not None):
        self.imageLabel2.show()
      if (self.arrowLabel is not None):
        self.arrowLabel.clear()
        self.arrowLabel.setText(u'→')
      self.liveButton.show()
      self.removeButton.show()
      self.textLabel.show()
      if (self.arrowLabel is not None):
        self.arrowLabel.raise_()
      self.liveButton.raise_()
      self.removeButton.raise_()
      self.textLabel.raise_()
      self.update_style(force=True)

  def destroy_live_vtk(self):
    self._overlay_actor = None
    self._overlay_img = None
    self._overlay_actor2 = None
    self._overlay_img2 = None
    self._hover_btn = None
    self.live_data = None
    self.live_data2 = None
    for ren_attr, w_attr, layout in [('ren', 'vtkWidget', self.viewLayout), ('ren2', 'vtkWidget2', self.viewLayout2)]:
      ren = getattr(self, ren_attr)
      if (ren is not None):
        ren.RemoveAllViewProps()
        ren.RemoveAllLights()
      setattr(self, ren_attr, None)
      w = getattr(self, w_attr)
      if (w is not None):
        try:
          rw = w.GetRenderWindow()
          iren = rw.GetInteractor()
          if (iren is not None):
            iren.SetInteractorStyle(None)
          rw.Finalize()
        except:
          pass
        w.hide()
        if (layout is not None):
          layout.removeWidget(w)
        w.deleteLater()
        setattr(self, w_attr, None)

  def _vtk_button_at(self, global_pos):
    target_w = self.vtkWidget2 if self.paired else self.vtkWidget
    if (target_w is None):
      return None
    local = target_w.mapFromGlobal(global_pos)
    x = local.x()
    y = local.y()
    s = self.inner_size
    if (2 <= y <= 22):
      if (s - 42 <= x < s - 22):
        return 'live'
      elif (s - 22 <= x <= s - 2):
        return 'remove'
    return None

  def _grab_vtk_qimage(self, w):
    rw = w.GetRenderWindow()
    wti = vtk.vtkWindowToImageFilter()
    wti.SetInput(rw)
    wti.SetInputBufferTypeToRGB()
    wti.Update()
    vimg = wti.GetOutput()
    dims = vimg.GetDimensions()
    arr = numpy_support.vtk_to_numpy(vimg.GetPointData().GetScalars()).reshape((dims[1], dims[0], 3))[::-1, :, :].copy()
    return QImage(arr.data, dims[0], dims[1], dims[0] * 3, QImage.Format_RGB888).copy()

  def get_thumbnail_pixmap(self, size=96):
    main = self.mosaic.parent()
    _, rgb = self.get_tile_bg()
    s = self.inner_size
    w = self.inner_w
    h = self.inner_h
    base = QImage(w, h, QImage.Format_RGBA8888)
    base.fill(QColor(rgb[0], rgb[1], rgb[2], 235))
    painter = QPainter(base)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
    painter.setRenderHint(QPainter.TextAntialiasing, True)
    if (self.is_live and (self.vtkWidget is not None)):
      try:
        qimg1 = self._grab_vtk_qimage(self.vtkWidget)
        painter.setOpacity(0.9)
        painter.drawImage(0, 0, qimg1)
        if (self.paired and (self.vtkWidget2 is not None)):
          qimg2 = self._grab_vtk_qimage(self.vtkWidget2)
          painter.drawImage(s + self.arrow_width, 0, qimg2)
        painter.setOpacity(1.0)
        main.vtkWidget.GetRenderWindow().MakeCurrent()
      except:
        pass
    else:
      if (self.pixmap is not None):
        painter.drawPixmap(0, 0, self.pixmap)
      if (self.paired and (self.pixmap2 is not None)):
        painter.drawPixmap(s + self.arrow_width, 0, self.pixmap2)
      font = QFont('monospace', 9)
      painter.setFont(font)
      painter.setPen(QColor('black'))
      painter.drawText(QRectF(4.0, float(h - 20), float(w - 8), 18.0), Qt.AlignLeft | Qt.AlignVCenter, self.textLabel.text())
    if (self.paired):
      afont = QFont('sans-serif', 14)
      afont.setBold(True)
      painter.setFont(afont)
      painter.setPen(QColor('black'))
      painter.drawText(QRectF(float(s), 0.0, float(self.arrow_width), float(s)), Qt.AlignCenter, u'→')
    painter.end()

    if (self.paired):
      tw = int(round(size * float(w) / float(h)))
      th = size
    else:
      tw = size
      th = size
    scaled = base.scaled(tw, th, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    thumb = QImage(tw, th, QImage.Format_RGBA8888)
    thumb.fill(Qt.transparent)
    tpainter = QPainter(thumb)
    tpainter.setRenderHint(QPainter.Antialiasing, True)
    tpainter.setOpacity(0.85)
    tpainter.drawImage(0, 0, scaled)
    tpainter.setOpacity(1.0)
    border_pen = QPen(QColor('#111111'), 2.0)
    tpainter.setPen(border_pen)
    tpainter.setBrush(Qt.NoBrush)
    tpainter.drawRect(QRectF(1.0, 1.0, float(tw - 2), float(th - 2)))
    tpainter.end()
    return QPixmap.fromImage(thumb)

  def paint_to_image(self, painter, x0, y0, transparent=True, show_text=True, tile_size=None, custom_pixmaps=None):
    s = int(tile_size) if (tile_size is not None) else self.inner_size
    scale = float(s) / float(self.inner_size)
    arrow_w = int(round(24 * scale)) if self.paired else 0
    w = (2 * s + arrow_w) if self.paired else s
    h = s
    if (not transparent):
      _, rgb = self.get_tile_bg()
      painter.fillRect(QRectF(float(x0), float(y0), float(w), float(h)), QColor(rgb[0], rgb[1], rgb[2], 255))
    pix1 = None
    pix2 = None
    if (custom_pixmaps is not None):
      pix1, pix2 = custom_pixmaps
    elif (self.is_live and (self.ren is not None) and (self.vtkWidget is not None)):
      if (self._overlay_actor is not None):
        self._overlay_actor.VisibilityOff()
      pix1 = self.mosaic.capture_from_renderer(self.ren, self.vtkWidget.GetRenderWindow())
      if (self._overlay_actor is not None):
        self._overlay_actor.VisibilityOn()
      if (self.paired and (self.ren2 is not None) and (self.vtkWidget2 is not None)):
        if (self._overlay_actor2 is not None):
          self._overlay_actor2.VisibilityOff()
        pix2 = self.mosaic.capture_from_renderer(self.ren2, self.vtkWidget2.GetRenderWindow())
        if (self._overlay_actor2 is not None):
          self._overlay_actor2.VisibilityOn()
      self.render_live()
    else:
      pix1 = self.pixmap
      pix2 = self.pixmap2
    if (pix1 is not None):
      painter.drawPixmap(int(x0), int(y0), pix1)
    if (self.paired):
      afont = QFont('sans-serif', max(6, int(round(14 * scale))))
      afont.setBold(True)
      painter.setFont(afont)
      painter.setPen(QColor('black'))
      painter.drawText(QRectF(float(x0 + s), float(y0), float(arrow_w), float(s)), Qt.AlignCenter, u'→')
      if (pix2 is not None):
        painter.drawPixmap(int(x0 + s + arrow_w), int(y0), pix2)
    if (show_text):
      font = QFont('monospace', max(5, int(round(9 * scale))))
      painter.setFont(font)
      painter.setPen(QColor('black'))
      pad_x = max(2, int(round(4 * scale)))
      lbl_h = max(10, int(round(18 * scale)))
      lbl_off = max(12, int(round(20 * scale)))
      painter.drawText(QRectF(float(x0 + pad_x), float(y0 + h - lbl_off), float(w - 2 * pad_x), float(lbl_h)), Qt.AlignLeft | Qt.AlignVCenter, self.textLabel.text())

  def update_live_scalars(self, raw_arr, raw_arr2=None):
    if (self.is_live and (self.live_data is not None)):
      self.live_data['raw_arr'] = raw_arr
      self.live_data['raw_seq'] = self.live_data.get('raw_seq', 0) + 1
      self.live_data['applied_comp'] = None
      self.mosaic._apply_raw_array_to_data(self.live_data)
    if (self.is_live and self.paired and (self.live_data2 is not None) and (raw_arr2 is not None)):
      self.live_data2['raw_arr'] = raw_arr2
      self.live_data2['raw_seq'] = self.live_data2.get('raw_seq', 0) + 1
      self.live_data2['applied_comp'] = None
      self.mosaic._apply_raw_array_to_data(self.live_data2)

  def render_live(self):
    if (not self.is_live):
      return
    main = self.mosaic.parent()
    bounds = self.mosaic.get_scene_bounds()
    for ren, w in [(self.ren, self.vtkWidget), (self.ren2, self.vtkWidget2)]:
      if ((ren is not None) and (w is not None)):
        if ((main is not None) and (main.ren is not None)):
          ren.GetActiveCamera().DeepCopy(main.ren.GetActiveCamera())
          src_lights = main.ren.GetLights()
          dst_lights = ren.GetLights()
          if (src_lights.GetNumberOfItems() == dst_lights.GetNumberOfItems()):
            for i in range(src_lights.GetNumberOfItems()):
              dst_lights.GetItemAsObject(i).DeepCopy(src_lights.GetItemAsObject(i))
        if (bounds is not None):
          ren.ResetCameraClippingRange(*bounds)
        rw = w.GetRenderWindow()
        if (not getattr(w, '_offscreen_noop', False)):
          scale = w._getPixelRatio() if hasattr(w, '_getPixelRatio') else 1.0
          pw = int(round(scale * w.width()))
          ph = int(round(scale * w.height()))
          if (pw > 0) and (ph > 0) and (tuple(rw.GetSize()) != (pw, ph)):
            rw.SetDPI(int(round(72 * scale)))
            vtk.vtkRenderWindow.SetSize(rw, pw, ph)
            w._Iren.SetSize(pw, ph)
            w._Iren.ConfigureEvent()
        rw.Render()

  def _handle_left_press(self, global_pos, ctrl=False, shift=False):
    self._left_press_pos = global_pos
    self._left_dragging = False
    mods = Qt.NoModifier
    if (ctrl):
      mods |= Qt.ControlModifier
    if (shift):
      mods |= Qt.ShiftModifier
    self._left_modifiers = mods

  def _handle_left_move(self, global_pos):
    if (self._left_press_pos is None):
      return
    if (not self._left_dragging):
      if ((global_pos - self._left_press_pos).manhattanLength() > 6):
        self._left_dragging = True
        self.mosaic.begin_reorder_drag(self.idx)
    if (self._left_dragging):
      self.mosaic.update_reorder_drag(global_pos)

  def _handle_left_release(self, global_pos):
    if (self._left_press_pos is None):
      return
    was_dragging = self._left_dragging
    mods = self._left_modifiers
    self._left_press_pos = None
    self._left_dragging = False
    if (was_dragging):
      self.mosaic.end_reorder_drag()
    else:
      if (mods & Qt.ControlModifier):
        QTimer.singleShot(0, self.liveButton.toggle)
      elif (mods & Qt.ShiftModifier):
        self.mosaic.cycle_orbital_type(self.idx, -1)
      else:
        self.mosaic.cycle_orbital_type(self.idx, 1)

  def _handle_right_press(self, global_pos):
    self._right_dragging = True
    self.mosaic.begin_select_drag(self.idx)

  def _handle_right_move(self, global_pos):
    if (self._right_dragging):
      self.mosaic.update_select_drag(global_pos)

  def _handle_right_release(self, global_pos):
    if (self._right_dragging):
      self._right_dragging = False
      self.mosaic.end_select_drag()

  def _vtk_left_press(self, obj, event):
    pos = QCursor.pos()
    btn = self._vtk_button_at(pos)
    if (btn == 'live'):
      self._left_press_pos = None
      self._left_dragging = False
      QTimer.singleShot(0, self.liveButton.toggle)
      return
    elif (btn == 'remove'):
      self._left_press_pos = None
      self._left_dragging = False
      QTimer.singleShot(0, partial(self.mosaic.remove_tile, self.idx))
      return
    target_w = self.vtkWidget2 if (self.paired and (self.vtkWidget2 is not None)) else self.vtkWidget
    iren = target_w.GetRenderWindow().GetInteractor()
    self._handle_left_press(pos, ctrl=bool(iren.GetControlKey()), shift=bool(iren.GetShiftKey()))

  def _vtk_left_release(self, obj, event):
    self._handle_left_release(QCursor.pos())

  def _vtk_right_press(self, obj, event):
    self._handle_right_press(QCursor.pos())

  def _vtk_right_release(self, obj, event):
    self._handle_right_release(QCursor.pos())

  def _vtk_mouse_move(self, obj, event):
    pos = QCursor.pos()
    if (self._left_press_pos is not None):
      self._handle_left_move(pos)
    if (self._right_dragging):
      self._handle_right_move(pos)
    if ((self._left_press_pos is None) and (not self._right_dragging)):
      btn = self._vtk_button_at(pos)
      if (btn != self._hover_btn):
        self._hover_btn = btn
        self._update_vtk_overlay()
        self.render_live()

  def leaveEvent(self, event):
    if (self.is_live and (self._hover_btn is not None)):
      self._hover_btn = None
      self._update_vtk_overlay()
      self.render_live()
    super().leaveEvent(event)

  def mousePressEvent(self, event):
    if (event.button() == Qt.RightButton):
      self._handle_right_press(event.globalPos())
    elif (event.button() == Qt.LeftButton):
      self._handle_left_press(
        event.globalPos(),
        ctrl=bool(event.modifiers() & Qt.ControlModifier),
        shift=bool(event.modifiers() & Qt.ShiftModifier),
      )
    else:
      super().mousePressEvent(event)

  def mouseMoveEvent(self, event):
    if (event.buttons() & Qt.LeftButton):
      self._handle_left_move(event.globalPos())
    if (event.buttons() & Qt.RightButton):
      self._handle_right_move(event.globalPos())
    super().mouseMoveEvent(event)

  def mouseReleaseEvent(self, event):
    if (event.button() == Qt.RightButton):
      self._handle_right_release(event.globalPos())
    elif (event.button() == Qt.LeftButton):
      self._handle_left_release(event.globalPos())
    else:
      super().mouseReleaseEvent(event)



class MosaicScreenshot(BaseScreenshotDialog):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._default_height = self.parent().tile_size
    self._tile_height = self._default_height
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'MosaicScreenshot.ui'), self)
    self.heightBox.setText('{0}'.format(self._tile_height))
    self.heightBox.setButton('↺')
    self.heightBox.button.setToolTip('Reset tile height to default ({0} px)'.format(self._default_height))
    self.heightBox.button.setWhatsThis('Reset the exported tile height back to the default mosaic tile height ({0} pixels).'.format(self._default_height))
    self._init_screenshot_common()

    self.heightBox.textChanged.connect(lambda _: self.clear_status())
    self.heightBox.editingFinished.connect(self.heightBox_changed)
    self.heightBox.button.clicked.connect(self.reset_height)
    set_tab_order([
      self.fileBox, self.fileButton, self.heightBox,
      self.transparentBox, self.panelBox, self.bbox,
    ])

  @property
  def tile_height(self):
    return self._tile_height

  def set_height(self, value):
    try:
      v = int(value)
      assert 32 <= v <= 4096
    except:
      v = self._default_height
    self._tile_height = v
    self.heightBox.blockSignals(True)
    self.heightBox.setText('{0}'.format(self._tile_height))
    self.heightBox.blockSignals(False)

  def reset_height(self):
    self.clear_status()
    self.set_height(self._default_height)

  def heightBox_changed(self):
    txt = str(self.heightBox.text()).strip().lower()
    if (txt == 'def'):
      self.set_height(self._default_height)
      return
    try:
      value = int(txt)
      assert 32 <= value <= 4096
      self._tile_height = value
    except:
      pass
    self.heightBox.blockSignals(True)
    self.heightBox.setText('{0}'.format(self._tile_height))
    self.heightBox.blockSignals(False)

  def save_screenshot(self):
    self.heightBox_changed()
    filename = str(self.fileBox.text())
    if (filename == ''):
      self.parent().parent().show_error('Filename not specified')
      return
    self.saveButton.setEnabled(False)
    self.show_saving_status()
    try:
      ok = self.parent().save_mosaic_image(filename, self.transparentBox.isChecked(), self.panelBox.isChecked(), self._tile_height)
    finally:
      self.saveButton.setEnabled(bool(self.fileBox.text()))
    if (ok):
      self.show_saved_status()
    else:
      self.clear_status()


class OrbitalSelectionDialog(QDialog):

  def __init__(self, mosaic, mo_list, init_n, threshold, allow_cancel=True, parent=None):
    super().__init__(parent)
    self.mosaic = mosaic
    self.mo_list = mo_list
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'OrbitalSelectionDialog.ui'), self)
    self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)

    subsets = mosaic._compute_initial_subsets(init_n)
    self.all_idx = subsets['all']
    active_idx = subsets['active']
    occup_idx = subsets['occupied']
    lowest_n_idx = subsets['lowest_n']
    around_zero_idx = subsets['around_zero']
    valid_enes = subsets['valid_enes']
    self.all_zero_ene = subsets['all_zero_ene']

    if (len(self.all_idx) > threshold):
      info_txt = 'There are {0} orbitals (> {1}). Select which orbitals to display in the mosaic:'.format(len(self.all_idx), threshold)
    else:
      info_txt = 'There are {0} orbitals. Select which orbitals to display in the mosaic:'.format(len(self.all_idx))
    self.infoLabel.setText(info_txt)

    max_n = max(1, len(self.all_idx))
    self.nSlider.setRange(1, max_n)
    self.nSlider.setValue(init_n)
    self.nSpin.setRange(1, max_n)
    self.nSpin.setValue(init_n)

    self.option_map = {}
    default_btn = None

    if (len(active_idx) > 0):
      self.rbActive.setText('Display only active orbitals ({0} orbitals)'.format(len(active_idx)))
      self.bgroup.setId(self.rbActive, 0)
      self.option_map[0] = ('active', active_idx)
      default_btn = self.rbActive
    else:
      self.bgroup.removeButton(self.rbActive)
      self.rbActive.hide()

    if (0 < len(occup_idx) < len(self.all_idx)):
      self.rbOccup.setText('Display only occupied orbitals ({0} orbitals)'.format(len(occup_idx)))
      self.bgroup.setId(self.rbOccup, 1)
      self.option_map[1] = ('occupied', occup_idx)
      if ((default_btn is None) and (len(occup_idx) < init_n)):
        default_btn = self.rbOccup
    else:
      self.bgroup.removeButton(self.rbOccup)
      self.rbOccup.hide()

    self.no_ene_or_occ = bool(self.all_zero_ene and (len(occup_idx) == 0))
    self.lowest_id = 2
    self.lowest_label_fmt = 'Display first {0} orbitals ({1} orbitals)' if self.no_ene_or_occ else 'Display only lowest {0} orbitals ({1} orbitals)'
    self.rbLowest.setText(self.lowest_label_fmt.format(init_n, len(lowest_n_idx)))
    self.bgroup.setId(self.rbLowest, self.lowest_id)
    self.option_map[self.lowest_id] = ('lowest_n', lowest_n_idx)
    if ((default_btn is None) and (len(occup_idx) < init_n)):
      default_btn = self.rbLowest

    if self.no_ene_or_occ:
      self.zero_id = -1
      self.zero_target_txt = ''
      self.bgroup.removeButton(self.rbZero)
      self.rbZero.hide()
    else:
      self.zero_id = 3
      self.zero_target_txt = '1.0 occupation' if self.all_zero_ene else 'zero energy'
      self.rbZero.setText('Display {0} orbitals around {1} ({2} orbitals)'.format(init_n, self.zero_target_txt, len(around_zero_idx)))
      self.bgroup.setId(self.rbZero, self.zero_id)
      self.option_map[self.zero_id] = ('around_zero', around_zero_idx)
      if (default_btn is None):
        default_btn = self.rbZero

    self.range_id = -1
    if (not self.all_zero_ene):
      self.range_id = 4
      self.bgroup.setId(self.rbRange, self.range_id)
      az_enes = [float(mo_list[i - 1]['ene']) for i in around_zero_idx if np.isfinite(mo_list[i - 1].get('ene', np.nan))] if (len(around_zero_idx) > 0) else []
      if (len(az_enes) > 0):
        self.minBox.setText('{0:.4f}'.format(min(az_enes)))
        self.maxBox.setText('{0:.4f}'.format(max(az_enes)))
      elif (len(valid_enes) > 0):
        self.minBox.setText('{0:.4f}'.format(min(valid_enes)))
        self.maxBox.setText('{0:.4f}'.format(max(valid_enes)))
      else:
        self.minBox.setText('-1.0')
        self.maxBox.setText('1.0')
    else:
      self.bgroup.removeButton(self.rbRange)
      self.rbRange.hide()
      self.rangeWidget.hide()

    self.rbAll.setText('Display all orbitals ({0} orbitals)'.format(len(self.all_idx)))
    self.bgroup.setId(self.rbAll, 5)
    self.option_map[5] = ('all', self.all_idx)

    main_win = mosaic.parent()
    self.has_comp = (main_win is not None) and (not main_win.isGrid) and (main_win.orbitals is not None)
    self.comp_id = -1
    if self.has_comp:
      self.comp_id = 6
      self.bgroup.setId(self.rbComp, self.comp_id)
      self.compBox.setButton(u'×')
      self.compBox.button.setToolTip('Clear composition query')
      self.compBox.button.setWhatsThis('Clear the Löwdin composition query text.')
      init_ftxt = str(getattr(main_win, '_comp_filter_text', '') or '').strip()
      init_fpct = int(getattr(main_win, '_comp_filter_min_pct', 20))
      self.compBox.setText(init_ftxt)
      self.compMinSpin.setValue(init_fpct)
      self.compBox.button.clicked.connect(lambda: self.compBox.setText(''))
      if init_ftxt:
        default_btn = self.rbComp
    else:
      self.bgroup.removeButton(self.rbComp)
      self.rbComp.hide()
      self.compWidget.hide()

    if (not allow_cancel):
      self.bbox.setStandardButtons(QDialogButtonBox.Ok)
    self.ok_btn = self.bbox.button(QDialogButtonBox.Ok)

    if (default_btn is not None):
      default_btn.setChecked(True)

    self.nSlider.valueChanged.connect(self.update_n_value)
    self.nSpin.valueChanged.connect(self.update_n_value)
    self.bgroup.buttonClicked.connect(lambda _: self.update_range_ui())
    if (not self.all_zero_ene):
      self.minBox.textChanged.connect(lambda _: self.update_range_ui())
      self.maxBox.textChanged.connect(lambda _: self.update_range_ui())
    if self.has_comp:
      self.compBox.textChanged.connect(lambda _: self.update_range_ui())
      self.compMinSpin.valueChanged.connect(lambda _: self.update_range_ui())
    self.update_range_ui()
    set_tab_order([
      self.nSlider, self.nSpin,
      self.rbActive, self.rbOccup, self.rbLowest, self.rbZero,
      self.rbRange, self.minBox, self.maxBox,
      self.rbComp, self.compBox, self.compMinSpin,
      self.rbAll, self.bbox,
    ])

    self.bbox.accepted.connect(self.accept)
    if (allow_cancel):
      self.bbox.rejected.connect(self.reject)

  def get_comp_indices(self):
    if (not self.has_comp):
      return None
    qtxt = str(self.compBox.text() or '').strip()
    if (not qtxt):
      return None
    return self.mosaic.get_comp_filtered_indices(qtxt, int(self.compMinSpin.value()), self.all_idx)

  def get_range_indices(self):
    if self.all_zero_ene:
      return None
    try:
      emin = float(self.minBox.text())
      emax = float(self.maxBox.text())
      if (emin > emax):
        return None
    except:
      return None
    return [i for i in self.all_idx
            if (np.isfinite(self.mo_list[i - 1].get('ene', np.nan)) and (emin <= self.mo_list[i - 1]['ene'] <= emax))]

  def update_range_ui(self):
    cid = self.bgroup.checkedId()
    r_idx = None
    cnt_r = 0
    if (not self.all_zero_ene):
      r_idx = self.get_range_indices()
      cnt_r = len(r_idx) if (r_idx is not None) else 0
      self.rbRange.setText('Display orbitals in energy range ({0} orbitals):'.format(cnt_r))
      is_range = (cid == self.range_id)
      self.minBox.setEnabled(is_range)
      self.maxBox.setEnabled(is_range)
    else:
      is_range = False

    c_idx = None
    cnt_c = 0
    if self.has_comp:
      is_comp = (cid == self.comp_id)
      self.compBox.setEnabled(is_comp)
      self.compMinSpin.setEnabled(is_comp)
      c_idx = self.get_comp_indices()
      cnt_c = len(c_idx) if (c_idx is not None) else 0
      qtxt = str(self.compBox.text() or '').strip()
      if qtxt:
        self.rbComp.setText(u'Display orbitals matching Löwdin composition ({0} orbitals):'.format(cnt_c))
      else:
        self.rbComp.setText(u'Display orbitals matching Löwdin composition:')
    else:
      is_comp = False

    if is_range:
      self.ok_btn.setEnabled((r_idx is not None) and (cnt_r > 0))
    elif is_comp:
      self.ok_btn.setEnabled((c_idx is not None) and (cnt_c > 0))
    else:
      self.ok_btn.setEnabled(True)

  def update_n_value(self, new_n):
    new_n = max(1, min(len(self.all_idx), int(new_n)))
    if (self.nSlider.value() != new_n):
      self.nSlider.blockSignals(True)
      self.nSlider.setValue(new_n)
      self.nSlider.blockSignals(False)
    if (self.nSpin.value() != new_n):
      self.nSpin.blockSignals(True)
      self.nSpin.setValue(new_n)
      self.nSpin.blockSignals(False)
    sub = self.mosaic._compute_initial_subsets(new_n)
    ln_idx = sub['lowest_n']
    az_idx = sub['around_zero']
    self.option_map[self.lowest_id] = ('lowest_n', ln_idx)
    self.rbLowest.setText(self.lowest_label_fmt.format(new_n, len(ln_idx)))
    if (self.zero_id >= 0):
      self.option_map[self.zero_id] = ('around_zero', az_idx)
      self.rbZero.setText('Display {0} orbitals around {1} ({2} orbitals)'.format(new_n, self.zero_target_txt, len(az_idx)))
    if (not self.all_zero_ene):
      az_e = [float(self.mo_list[i - 1]['ene']) for i in az_idx if np.isfinite(self.mo_list[i - 1].get('ene', np.nan))]
      if (len(az_e) > 0):
        self.minBox.blockSignals(True)
        self.maxBox.blockSignals(True)
        self.minBox.setText('{0:.4f}'.format(min(az_e)))
        self.maxBox.setText('{0:.4f}'.format(max(az_e)))
        self.minBox.blockSignals(False)
        self.maxBox.blockSignals(False)
      self.update_range_ui()

  def chosen_indices(self):
    cid = self.bgroup.checkedId()
    if ((self.range_id >= 0) and (cid == self.range_id)):
      return set(self.get_range_indices() or [])
    if ((self.comp_id >= 0) and (cid == self.comp_id)):
      return set(self.get_comp_indices() or [])
    return set(self.option_map.get(cid, ('all', self.all_idx))[1])


class MosaicWindow(QDialog):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.pos = False
    self._saved_size = None
    self.tile_size = 220
    self.max_initial_orbitals = 50
    self.selected_n_orbitals = self.max_initial_orbitals
    self._computing = False
    self._syncing = False
    self._prompting = False
    self._mo_signature = None
    self._selection_orb_token = None
    self._family_selections = {}
    self._active_family = None
    self._pending_hidden_orbs = None
    self._pending_family = None
    self._orbitals_id = None
    self._last_iso = None
    self._cols = 0
    self._layout_visible = None
    self._sym_counts = {}
    self._sym_counts_a = {}
    self._sym_counts_b = {}
    self._last_sorted = None
    self._auto_generate = True
    self.simple_cycle = True
    self.tiles = {}
    self.hidden_orbs = set()
    self.selected_orbs = set()
    self.tile_order = []
    self._select_dragging = False
    self._select_drag_target = True
    self._select_drag_visited = set()
    self._reorder_dragging_idx = None
    self._drag_thumb = None
    self.helpmess = None
    self.screenshot = None

    self.surface_prop = vtk.vtkProperty()
    self._dummy_actor = vtk.vtkActor()
    self._dummy_actor.SetProperty(self.surface_prop)
    self.nodes_prop = vtk.vtkProperty()
    self.nodes_prop.SetColor(1, 1, 1)
    set_opacity_wrapper(self._make_prop_holder(self.nodes_prop), 0.5)
    self.box_prop = vtk.vtkProperty()
    self.box_prop.SetColor(1, 1, 1)
    set_opacity_wrapper(self._make_prop_holder(self.box_prop), 0.5)
    self.mol_nb_prop = vtk.vtkProperty()
    set_opacity_wrapper(self._make_prop_holder(self.mol_nb_prop), 0.3)

    self.cap_rw = None
    self.cap_ren = None
    self.cap_data = None
    self._gl_surface_anchor = None
    self._live_render_pending = False
    self._live_render_all = False
    self._dirty_live_tiles = set()
    self._drag_thumb_rect = None
    self.init_UI()

  def _make_prop_holder(self, prop):
    a = vtk.vtkActor()
    a.SetProperty(prop)
    return a

  def init_UI(self):
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'MosaicWindow.ui'), self)
    self.setObjectName('PegamoidMosaicWindow')
    self.setWindowRole('mosaic')
    self.setWindowFlags(Qt.Window)
    # On Qt 6.4+, dynamically adding the first QOpenGLWidget child to an already
    # shown RasterSurface window destroys and recreates the native top-level
    # window (hiding MosaicWindow and invalidating the first live tile). Keep a
    # hidden 0x0 QOpenGLWidget child so QWidgetWindow starts with OpenGLSurface.
    for cls in SimpleVTK.__mro__:
      if (cls.__name__ == 'QOpenGLWidget'):
        anchor = cls(self)
        anchor.setFixedSize(0, 0)
        anchor.setFocusPolicy(Qt.NoFocus)
        anchor.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        anchor.hide()
        self._gl_surface_anchor = anchor
        break
    p = self.parent()
    if (p is not None) and hasattr(p, 'settings'):
      sz = qt_to_qsize(p.settings.value('Mosaic/size'))
      if (sz is not None):
        self._saved_size = sz
        self.resize(sz)
    self.grid.setAlignment(Qt.AlignLeading | Qt.AlignLeft | Qt.AlignTop)
    self.selectedMenu = MenuTT(self)
    self.generateSelectedAction = self.selectedMenu.addAction('&Generate/refresh snapshots')
    self.toggleLiveSelectedAction = self.selectedMenu.addAction('Toggle &live')
    self.keepSelectedAction = self.selectedMenu.addAction('&Keep only selected')
    self.removeSelectedAction = self.selectedMenu.addAction('&Remove from mosaic')
    self.selectedMenu.addSeparator()
    self.selectAllAction = self.selectedMenu.addAction('Select &all visible')
    self.clearSelectionAction = self.selectedMenu.addAction('&Clear selection')
    self.selectedButton.setMenu(self.selectedMenu)
    self.generateSelectedAction.setToolTip('Generate or refresh static snapshots only for the selected orbitals')
    self.toggleLiveSelectedAction.setToolTip('Toggle live 3D view for all selected orbitals')
    self.keepSelectedAction.setToolTip('Keep only the selected orbitals in the mosaic and remove all unselected ones')
    self.removeSelectedAction.setToolTip('Remove all selected orbitals from the mosaic')
    self.selectAllAction.setToolTip('Select all visible orbital tiles')
    self.clearSelectionAction.setToolTip('Unselect all selected orbital tiles')

    self.cycleCombo.addItem('Simple (I, 2, S)', True)
    self.cycleCombo.addItem('Full (F..D)', False)
    self.progressBar.hide()
    self.cancelButton.hide()

    self.allButton.clicked.connect(self.show_all_orbitals)
    self.activeButton.clicked.connect(self.show_active_orbitals)
    self.selectSubsetsButton.clicked.connect(self.rerun_orbital_selection)
    self.addCombo.currentIndexChanged.connect(self.add_orbital_from_combo)
    self.generateSelectedAction.triggered.connect(self.refresh_selected_snapshots)
    self.toggleLiveSelectedAction.triggered.connect(self.toggle_selected_live)
    self.keepSelectedAction.triggered.connect(self.keep_selected_tiles)
    self.removeSelectedAction.triggered.connect(self.remove_selected_tiles)
    self.selectAllAction.triggered.connect(self.select_all_visible)
    self.clearSelectionAction.triggered.connect(self.clear_selection)
    self.cycleCombo.currentIndexChanged.connect(self.cycle_mode_changed)
    self.cancelButton.clicked.connect(self.cancel_generation)
    self.refreshButton.clicked.connect(self.refresh_snapshots)
    self.saveImageButton.clicked.connect(self.show_screenshot)
    self.helpButton.clicked.connect(self.show_help)
    self.helpShortcut = QShortcut(QKeySequence(QKeySequence.HelpContents), self)
    self.helpShortcut.activated.connect(self.show_help)
    self.closeShortcut = QShortcut(QKeySequence('Shift+L'), self)
    self.closeShortcut.activated.connect(self.close)
    self.closeWShortcut = QShortcut(QKeySequence(QKeySequence.Close), self)
    self.closeWShortcut.activated.connect(self.close)
    self.scroll.setFocusPolicy(Qt.ClickFocus)
    self.scroll.verticalScrollBar().valueChanged.connect(self._on_scroll_changed)
    self.scroll.horizontalScrollBar().valueChanged.connect(self._on_scroll_changed)
    set_tab_order([
      self.scroll,
      self.allButton, self.activeButton, self.selectSubsetsButton,
      self.addCombo, self.selectedButton, self.cycleCombo,
      self.cancelButton, self.refreshButton, self.saveImageButton, self.helpButton,
    ])
    self.update_selected_actions()

  def is_transition(self):
    main = self.parent()
    if ((main is None) or (main.orbitals is None) or (main.dens is None)):
      return False
    return (('hole' in main.spinlist) and
            (len(main.orbitals.MO_a) > 0) and
            (len(main.orbitals.MO_b) == len(main.orbitals.MO_a)))

  def is_difference(self):
    main = self.parent()
    if ((main is None) or (main.orbitals is None) or (main.dens is None)):
      return False
    return ((normalize_density_label(main.dens) == 'Difference') or
            ((main.dens == 'WFA') and ('_NDO' in main.rootButton.currentText())))

  def is_diff_or_trans(self):
    main = self.parent()
    if ((main is None) or (main.orbitals is None) or (main.dens is None)):
      return False
    return (self.is_transition() or
            self.is_difference() or
            ((main.dens == 'WFA') and ('_NTO' in main.rootButton.currentText())))

  def get_primary_mo_list(self):
    main = self.parent()
    if ((main is None) or (main.orbitals is None)):
      return None
    if (self.is_transition()):
      return main.orbitals.MO_b
    return main.MO

  def is_orbital_eligible(self, idx):
    main = self.parent()
    if ((main is None) or (main.orbitals is None)):
      return False
    if (self.is_transition()):
      if ((idx < 1) or (idx > len(main.orbitals.MO_b)) or (idx > len(main.orbitals.MO_a))):
        return False
      oh = main.orbitals.MO_b[idx - 1]
      op = main.orbitals.MO_a[idx - 1]
      if (oh.get('hide') or op.get('hide')):
        return False
      return ((abs(oh.get('occup', 0.0)) >= 1e-6) or (abs(op.get('occup', 0.0)) >= 1e-6))
    else:
      mo_list = main.MO
      if ((mo_list is None) or (idx < 1) or (idx > len(mo_list))):
        return False
      o = mo_list[idx - 1]
      if (o.get('hide')):
        return False
      if (self.is_diff_or_trans()):
        return (abs(o.get('occup', 0.0)) >= 1e-6)
      return True

  def get_eligible_indices(self):
    mo_list = self.get_primary_mo_list()
    if (mo_list is None):
      return []
    return [i + 1 for i in range(len(mo_list)) if self.is_orbital_eligible(i + 1)]

  def _get_mo_signature(self):
    main = self.parent()
    if (self.is_transition()):
      return ('trans', id(main.xyz), id(main.orbitals.MO_b), id(main.orbitals.MO_a), len(main.orbitals.MO_b))
    return ('single', id(main.xyz), id(main.MO), len(main.MO), self.is_diff_or_trans(), main.dens, main.root)

  def _get_orbitals_token(self):
    main = self.parent()
    if ((main is None) or (main.orbitals is None)):
      return None
    orb = main.orbitals
    src = getattr(orb, 'source', None)
    return (id(orb), getattr(orb, 'file', ''), bool(getattr(src, 'is_overlay', False)))

  def _ensure_selection_file(self):
    tok = self._get_orbitals_token()
    if (tok != self._selection_orb_token):
      self._selection_orb_token = tok
      self._family_selections.clear()
      self._active_family = None
      self._pending_hidden_orbs = None
      self._pending_family = None

  def _get_selection_family(self):
    main = self.parent()
    if ((main is None) or (main.orbitals is None)):
      return None
    dens = main.dens or ''
    if (dens in ('AO', u'Löwdin AO')):
      return ('ao',)
    base_dens, is_so = parse_density_label(dens)
    if (base_dens == 'WFA'):
      if self.is_transition():
        return ('wfa', 'trans')
      if self.is_difference():
        return ('wfa', 'diff')
      return ('wfa', 'state')
    if (base_dens.startswith('Transition') or self.is_transition()):
      return ('trans', bool(is_so))
    if (base_dens == 'Difference'):
      return ('diff', bool(is_so))
    if (base_dens == 'Spin'):
      return ('spin', bool(is_so))
    return ('state', bool(is_so))

  def _save_family_selection(self, family=None, all_idx=None, hidden=None, prompted=True, tile_order=None):
    self._ensure_selection_file()
    if (family is None):
      family = self._active_family if (self._active_family is not None) else self._get_selection_family()
    if (family is None):
      return
    if (all_idx is None):
      all_idx = list(self.tiles.keys()) if self.tiles else self.get_eligible_indices()
    if (hidden is None):
      hidden = self.hidden_orbs
    all_set = set(all_idx)
    hidden_set = set(hidden) & all_set
    vis_set = all_set - hidden_set
    prev = self._family_selections.get(family)
    if (tile_order is None):
      if self.tile_order and (family == self._active_family):
        tile_order = list(self.tile_order)
      elif (prev is not None):
        tile_order = prev.get('tile_order')
    self._family_selections[family] = {
      'all_shown': (len(hidden_set) == 0),
      'visible': set(vis_set),
      'prompted': bool(prompted or ((prev is not None) and prev.get('prompted', False))),
      'tile_order': list(tile_order) if (tile_order is not None) else None,
    }

  def _resolve_saved_hidden(self, family, all_idx):
    entry = self._family_selections.get(family)
    if (entry is None):
      return None
    all_set = set(all_idx)
    if entry.get('all_shown', False):
      return set()
    saved_vis = entry.get('visible', set())
    if (len(saved_vis) == 0):
      return set(all_set)
    kept_vis = saved_vis & all_set
    if (len(kept_vis) == 0) and (len(all_set) <= self.max_initial_orbitals):
      return set()
    return all_set - kept_vis

  def _ensure_capture_pipeline(self, render_size=None):
    main = self.parent()
    sz = int(render_size) if (render_size is not None) else self.tile_size
    if (self.cap_rw is None):
      self.cap_rw = vtk.vtkRenderWindow()
      self.cap_rw.SetOffScreenRendering(1)
      self.cap_rw.SetAlphaBitPlanes(1)
      self.cap_rw.SetMultiSamples(0)
      self.cap_ren = vtk.vtkRenderer()
      self.cap_ren.UseDepthPeelingOn()
      if hasattr(self.cap_ren, 'UseDepthPeelingForVolumesOn'):
        self.cap_ren.UseDepthPeelingForVolumesOn()
      self.cap_ren.SetMaximumNumberOfPeels(20)
      self.cap_rw.AddRenderer(self.cap_ren)
    self.cap_rw.SetSize(sz, sz)
    self.cap_ren.RemoveAllViewProps()
    n_pts = main.xyz.GetInput().GetNumberOfPoints()
    dummy_arr = np.zeros(n_pts, dtype=np.float64)
    self.cap_data = self.populate_renderer(self.cap_ren, dummy_arr, scale=(float(sz) / float(self.tile_size)))
    self._sync_renderer_data(self.cap_ren, self.cap_data, force_iso=True)

  def _apply_raw_array_to_data(self, data):
    main = self.parent()
    raw_arr = data.get('raw_arr')
    points = data['points']
    pd = points.GetPointData()
    if (raw_arr is None):
      return
    comp, _, _ = main.get_sign_spec()
    is_cplx = bool(np.iscomplexobj(raw_arr) and np.any(np.abs(raw_arr.imag) > np.finfo(float).eps))
    data['is_complex'] = is_cplx
    if is_cplx:
      eff_comp = 'abs_phase' if (comp == 'real') else comp
      if (eff_comp == 'abs_phase'):
        if ('rot_theta' not in data) or (data.get('rot_theta_src') is not raw_arr):
          data['rot_theta'] = common_phase(raw_arr)
          data['rot_theta_src'] = raw_arr
        eff_comp = classify_common_phase(data['rot_theta']) or 'abs_phase'
    else:
      eff_comp = 'real' if (comp == 'abs_phase') else comp
    if (data.get('applied_comp') == eff_comp):
      return
    if (eff_comp == 'abs_phase'):
      mag = np.ascontiguousarray(np.abs(raw_arr), dtype=np.float64)
      vtkmo = numpy_support.numpy_to_vtk(mag, 1, vtk.VTK_DOUBLE)
      vtkmo.SetName('Values')
      pd.SetScalars(vtkmo)
      re_im = np.empty((raw_arr.size, 2), dtype=np.float32)
      re_im[:, 0] = np.real(raw_arr)
      re_im[:, 1] = np.imag(raw_arr)
      vtk_ri = numpy_support.numpy_to_vtk(re_im, 1, vtk.VTK_FLOAT)
      vtk_ri.SetName('ComplexReIm')
      pd.AddArray(vtk_ri)
    elif (eff_comp == 'rot'):
      pd.RemoveArray('ComplexReIm')
      th = data['rot_theta']
      rot_v = np.real(raw_arr) * np.cos(th) + np.imag(raw_arr) * np.sin(th)
      vtkmo = numpy_support.numpy_to_vtk(np.ascontiguousarray(rot_v, dtype=np.float64), 1, vtk.VTK_DOUBLE)
      vtkmo.SetName('Values')
      pd.SetScalars(vtkmo)
    elif (eff_comp == 'im'):
      pd.RemoveArray('ComplexReIm')
      im_v = np.ascontiguousarray(np.imag(raw_arr), dtype=np.float64)
      vtkmo = numpy_support.numpy_to_vtk(im_v, 1, vtk.VTK_DOUBLE)
      vtkmo.SetName('Values')
      pd.SetScalars(vtkmo)
    else:
      pd.RemoveArray('ComplexReIm')
      re_v = np.ascontiguousarray(np.real(raw_arr), dtype=np.float64)
      vtkmo = numpy_support.numpy_to_vtk(re_v, 1, vtk.VTK_DOUBLE)
      vtkmo.SetName('Values')
      pd.SetScalars(vtkmo)
    points.Modified()
    if ('pnorm' in data) and (data['pnorm'] is not None):
      data['pnorm'].Modified()
    if ('pnorm_nodes' in data) and (data['pnorm_nodes'] is not None):
      data['pnorm_nodes'].Modified()
    data['applied_comp'] = eff_comp

  def populate_renderer(self, ren, raw_or_vtkmo, scale=1.0):
    main = self.parent()
    cam = vtk.vtkCamera()
    cam.DeepCopy(main.ren.GetActiveCamera())
    ren.SetActiveCamera(cam)
    ren.AutomaticLightCreationOff()
    ren.RemoveAllLights()
    lights = main.ren.GetLights()
    for i in range(lights.GetNumberOfItems()):
      l = vtk.vtkLight()
      l.DeepCopy(lights.GetItemAsObject(i))
      ren.AddLight(l)

    points = vtk.vtkImageData()
    points.CopyStructure(main.xyz.GetInput())
    if isinstance(raw_or_vtkmo, np.ndarray):
      raw_arr = raw_or_vtkmo
    else:
      raw_arr = numpy_support.vtk_to_numpy(raw_or_vtkmo).copy()
    transform = main.xyz.GetTransform()

    is_per = bool(getattr(main, 'isPeriodicGrid', False))
    pbc_cfg = main.orbitals.pbc if is_per else (False, False, False)
    ushape_cfg = main.orbitals.unique_shape if is_per else None

    pipe = IsosurfacePipeline(points, transform)
    pipe.configure_periodic(points, pbc_cfg, ushape_cfg)

    surf = vtk.vtkActor()
    surf.SetProperty(self.surface_prop)
    attach_aoi_shader_mapper(surf, pipe.output_port, main.textureDock, main.lut)
    ren.AddActor(surf)

    mn = vtk.vtkPolyDataMapper()
    mn.SetInputConnection(pipe.nodes_port)
    mn.ScalarVisibilityOff()
    nodes = vtk.vtkActor()
    nodes.SetMapper(mn)
    nodes.SetProperty(self.nodes_prop)
    ren.AddActor(nodes)

    mm = vtk.vtkMoleculeMapper()
    mm.SetInputData(main.mol.GetMapper().GetInput())
    mm.SetBondRadius(0.075)
    mol = vtk.vtkActor()
    mol.SetMapper(mm)
    ren.AddActor(mol)

    mm_nb = vtk.vtkMoleculeMapper()
    mm_nb.SetInputData(main.mol_nb.GetMapper().GetInput())
    mm_nb.SetRenderAtoms(True)
    mm_nb.SetAtomicRadiusScaleFactor(0.3)
    mm_nb.SetRenderBonds(False)
    mol_nb = vtk.vtkActor()
    mol_nb.SetMapper(mm_nb)
    mol_nb.SetProperty(self.mol_nb_prop)
    ren.AddActor(mol_nb)

    bm = vtk.vtkPolyDataMapper()
    bm.SetInputConnection(main.box.GetMapper().GetInputConnection(0, 0))
    box = vtk.vtkActor()
    box.SetMapper(bm)
    box.SetProperty(self.box_prop)
    ren.AddActor(box)

    lm = vtk.vtkLabeledDataMapper()
    lm.SetLabelModeToLabelFieldData()
    lm.SetFieldDataName('labels')
    lm.GetLabelTextProperty().SetColor(0, 0, 0)
    if (main.sansBoldFont is not None):
      lm.GetLabelTextProperty().SetFontFamily(vtk.VTK_FONT_FILE)
      lm.GetLabelTextProperty().SetFontFile(main.sansBoldFont)
    else:
      lm.GetLabelTextProperty().ItalicOff()
      lm.GetLabelTextProperty().BoldOn()
    lm.GetLabelTextProperty().ShadowOn()
    lm.GetLabelTextProperty().SetFontSize(max(6, int(round(12 * scale))))
    lm.GetLabelTextProperty().SetJustificationToCentered()
    lm.GetLabelTextProperty().SetVerticalJustificationToCentered()
    names = vtk.vtkActor2D()
    names.SetMapper(lm)
    ren.AddActor(names)

    interbond_mappers = []
    for shift_key, src_ibm in getattr(main, '_mol_interbond_mappers', []):
      ibm = vtk.vtkMoleculeMapper()
      ibm.SetInputData(src_ibm.GetInput())
      ibm.SetRenderAtoms(False)
      ibm.SetRenderBonds(True)
      ibm.SetBondRadius(0.075)
      interbond_mappers.append((shift_key, ibm))

    data_out = {
      'points': points,
      'raw_arr': raw_arr,
      'raw_seq': 0,
      'applied_comp': None,
      'is_complex': False,
      'iso_pipe': pipe,
      'contour': pipe.contour,
      'pnorm': pipe.norm_filter,
      'pnorm_nodes': pipe.nodes_norm_filter,
      'phase_flt': pipe.phase_filter,
      'surf': surf,
      'surf_clones': [],
      'vol_pipe': None,
      'vol_cell_sig': None,
      'nodes': nodes,
      'nodes_clones': [],
      'mol': mol,
      'mol_clones': [],
      'interbond_mappers': interbond_mappers,
      'mol_interbond_actors': [],
      'mol_nb': mol_nb,
      'mol_nb_clones': [],
      'box': box,
      'box_clones': [],
      'names': names,
      'qtaim_actors': [],
      'qtaim_clones': [],
      'qtaim_data_id': None,
      'cell_sig': None,
    }
    self._apply_raw_array_to_data(data_out)
    return data_out

  def capture_from_renderer(self, ren, rw):
    main = self.parent()
    if ((main is not None) and (main.ren is not None)):
      ren.GetActiveCamera().DeepCopy(main.ren.GetActiveCamera())
      src_lights = main.ren.GetLights()
      dst_lights = ren.GetLights()
      if (src_lights.GetNumberOfItems() == dst_lights.GetNumberOfItems()):
        for i in range(src_lights.GetNumberOfItems()):
          dst_lights.GetItemAsObject(i).DeepCopy(src_lights.GetItemAsObject(i))
    bounds = self.get_scene_bounds()
    if (bounds is not None):
      ren.ResetCameraClippingRange(*bounds)
    c = ren.GetBackground()
    ren.SetBackground(0, 0, 0)
    wti = vtk.vtkWindowToImageFilter()
    wti.SetInput(rw)
    wti.SetInputBufferTypeToRGB()
    wti.Update()
    black = vtk.vtkImageData()
    black.ShallowCopy(wti.GetOutput())
    ren.SetBackground(1, 1, 1)
    wti = vtk.vtkWindowToImageFilter()
    wti.SetInput(rw)
    wti.SetInputBufferTypeToRGB()
    wti.Update()
    white = vtk.vtkImageData()
    white.ShallowCopy(wti.GetOutput())
    ren.SetBackground(c)

    wdata = numpy_support.vtk_to_numpy(white.GetPointData().GetScalars()).astype(float)
    bdata = numpy_support.vtk_to_numpy(black.GetPointData().GetScalars()).astype(float)
    output = np.hstack((bdata, np.ones((bdata.shape[0], 1))))
    alpha = 255 - (wdata[:, 0:3].max(1) - bdata[:, 0:3].max(1))
    mask = alpha > 0
    output[:, 0:3] *= 255 / np.where(mask[:, np.newaxis], alpha[:, np.newaxis], 255)
    output[:, 3] = alpha
    dims = black.GetDimensions()
    rgba = np.clip(output, 0, 255).astype(np.uint8).reshape((dims[1], dims[0], 4))[::-1, :, :].copy()
    qimg = QImage(rgba.data, dims[0], dims[1], dims[0] * 4, QImage.Format_RGBA8888).copy()
    return QPixmap.fromImage(qimg)

  def set_pos(self):
    if (not self.pos):
      self.move(self.parent().frameGeometry().topLeft() + self.parent().rect().center() - self.rect().center())
      self.pos = True

  def clear_cache(self, reset_selection=False):
    self._mo_signature = None
    self._last_iso = None
    self._auto_generate = True
    if reset_selection:
      self._family_selections.clear()
      self._active_family = None
      self._pending_hidden_orbs = None
      self._pending_family = None
      self._selection_orb_token = None
    for tile in self.tiles.values():
      tile.set_pixmap(None)

  def on_periodic_shift_changed(self, is_dragging=False):
    main = self.parent()
    if (main is not None) and getattr(main, 'isPeriodicGrid', False) and (main.orbitals is not None):
      n_mos = int(getattr(main.orbitals, 'nMO', len(main.orbitals.MO)))
      for idx, tile in self.tiles.items():
        if tile.is_live and (1 <= idx <= n_mos):
          vol_3d = main.orbitals.mo(idx - 1)
          tile.update_live_scalars(np.ascontiguousarray(vol_3d.flatten('F')))
    if (not is_dragging):
      self.clear_cache()
      if self.isVisible():
        self.sync()
    elif self.isVisible():
      self.sync(live_only=True)

  def get_active_indices(self, all_idx=None):
    mo_list = self.get_primary_mo_list()
    if (mo_list is None):
      return []
    if (all_idx is None):
      all_idx = self.get_eligible_indices()
    all_unknown = (len(all_idx) > 0) and all([
      (mo_list[i - 1].get('type', '?') == '?') and
      (mo_list[i - 1].get('newtype', mo_list[i - 1].get('type', '?')) == '?')
      for i in all_idx
    ])
    if (all_unknown):
      return [i for i in all_idx if (1e-6 < mo_list[i - 1].get('occup', 0.0) < 2.0 - 1e-6)]
    return [i for i in all_idx
            if ((mo_list[i - 1]['type'] in ['1', '2', '3']) or
                (mo_list[i - 1].get('newtype', mo_list[i - 1]['type']) in ['1', '2', '3']))]

  def _compute_initial_subsets(self, N=None):
    if (N is None):
      N = self.max_initial_orbitals
    mo_list = self.get_primary_mo_list()
    if (mo_list is None):
      return {
        'all': [],
        'active': [],
        'occupied': [],
        'lowest_n': [],
        'around_zero': [],
        'valid_enes': [],
        'all_zero_ene': True,
      }
    all_idx = self.get_eligible_indices()
    active_idx = self.get_active_indices(all_idx)
    occup_idx = [i for i in all_idx if (abs(mo_list[i - 1].get('occup', 0.0)) > 1e-6)]
    valid_enes = [float(mo_list[i - 1]['ene']) for i in all_idx if np.isfinite(mo_list[i - 1].get('ene', np.nan))]
    all_zero_ene = (len(valid_enes) == 0) or all([abs(e) <= 1e-6 for e in valid_enes])

    def ene_key(i):
      e = mo_list[i - 1].get('ene', np.nan)
      return (-np.inf if (not np.isfinite(e)) else float(e), i)

    sorted_by_ene = sorted(all_idx, key=ene_key)
    sorted_by_occ = sorted(all_idx, key=lambda i: (-float(mo_list[i - 1].get('occup', 0.0)), i))

    if (all_zero_ene):
      lowest_n_idx = sorted_by_occ[:min(N, len(sorted_by_occ))]
      below = [i for i in sorted_by_occ if (mo_list[i - 1].get('occup', 0.0) >= 1.0)]
      above = [i for i in sorted_by_occ if (mo_list[i - 1].get('occup', 0.0) < 1.0)]
    else:
      lowest_n_idx = sorted_by_ene[:min(N, len(sorted_by_ene))]
      below = [i for i in sorted_by_ene if np.isfinite(mo_list[i - 1].get('ene', np.nan)) and (mo_list[i - 1]['ene'] <= 0.0)]
      above = [i for i in sorted_by_ene if np.isfinite(mo_list[i - 1].get('ene', np.nan)) and (mo_list[i - 1]['ene'] > 0.0)]
    if (len(below) + len(above) > 0):
      target = min(N, len(below) + len(above))
      half_b = target // 2
      half_a = target - half_b
      if (len(below) < half_b):
        take_b = len(below)
        take_a = min(len(above), target - take_b)
      elif (len(above) < half_a):
        take_a = len(above)
        take_b = min(len(below), target - take_a)
      else:
        take_b = half_b
        take_a = half_a
      around_zero_idx = (below[-take_b:] if (take_b > 0) else []) + (above[:take_a] if (take_a > 0) else [])
    else:
      around_zero_idx = list(lowest_n_idx)

    return {
      'all': all_idx,
      'active': active_idx,
      'occupied': occup_idx,
      'lowest_n': lowest_n_idx,
      'around_zero': around_zero_idx,
      'valid_enes': valid_enes,
      'all_zero_ene': all_zero_ene,
    }

  def prompt_orbital_selection(self, allow_cancel=True, force=False):
    if self._prompting:
      return None
    main = self.parent()
    mo_list = self.get_primary_mo_list()
    if ((main.orbitals is None) or (mo_list is None)):
      return set()
    threshold = self.max_initial_orbitals
    init_n = max(1, int(getattr(self, 'selected_n_orbitals', threshold)))
    all_idx = self.get_eligible_indices()
    if ((not force) and (len(all_idx) <= threshold)):
      return set()
    init_n = min(init_n, max(1, len(all_idx)))

    self._prompting = True
    try:
      dialog = OrbitalSelectionDialog(self, mo_list, init_n, threshold, allow_cancel=allow_cancel, parent=main)
      if (exec_qt(dialog) != QDialog.Accepted):
        return None
      self.selected_n_orbitals = int(dialog.nSpin.value())
      chosen = dialog.chosen_indices()
    finally:
      self._prompting = False
    return set(all_idx) - chosen
  def get_comp_filtered_indices(self, spec, min_pct=20, all_idx=None):
    main = self.parent()
    if (main is None) or main.isGrid or (main.orbitals is None):
      return None
    qtxt = str(spec or '').strip()
    if (not qtxt):
      return None
    if (all_idx is None):
      all_idx = self.get_eligible_indices()
    min_w = float(min_pct) / 100.0
    try:
      if self.is_transition():
        mb, _ = main.orbitals.evaluate_composition_filter(qtxt, min_weight=min_w, mo_list=main.orbitals.MO_b)
        ma, _ = main.orbitals.evaluate_composition_filter(qtxt, min_weight=min_w, mo_list=main.orbitals.MO_a)
        return [
          i for i in all_idx
          if ((i - 1 < len(mb) and bool(mb[i - 1])) or (i - 1 < len(ma) and bool(ma[i - 1])))
        ]
      mo_list = self.get_primary_mo_list()
      if (mo_list is None):
        return None
      mm, _ = main.orbitals.evaluate_composition_filter(qtxt, min_weight=min_w, mo_list=mo_list)
      return [i for i in all_idx if ((i - 1 < len(mm)) and bool(mm[i - 1]))]
    except ValueError:
      return None

  def apply_main_composition_filter(self):
    main = self.parent()
    if (main is None) or main.isGrid or (main.orbitals is None) or (not self.tiles):
      return
    self._ensure_selection_file()
    ftxt = str(getattr(main, '_comp_filter_text', '') or '').strip()
    fpct = int(getattr(main, '_comp_filter_min_pct', 20))
    all_idx = self.get_eligible_indices()
    if (not ftxt):
      if (len(all_idx) <= self.max_initial_orbitals):
        new_hidden = set()
      else:
        return
    else:
      matched = self.get_comp_filtered_indices(ftxt, fpct, all_idx)
      chosen = set(matched) if (matched is not None) else set()
      new_hidden = set(all_idx) - chosen
    family = self._get_selection_family()
    if (self._active_family is not None) and (family != self._active_family):
      self._save_family_selection(family=family, all_idx=all_idx, hidden=new_hidden, prompted=True)
      return
    self.hidden_orbs = new_hidden
    self._save_family_selection(family=family, all_idx=all_idx, hidden=self.hidden_orbs, prompted=True)
    self._auto_generate = True
    for idx in self.hidden_orbs:
      self.selected_orbs.discard(idx)
      if (idx in self.tiles):
        self.tiles[idx].set_selected(False)
        if self.tiles[idx].is_live:
          self.tiles[idx].liveButton.setChecked(False)
    if self.isVisible():
      self.update_selected_actions()
      self.update_add_combo()
      self.update_layout(force=True)
      main.qApp.processEvents()
      missing = [
        idx for idx in self.get_display_indices()
        if ((idx not in self.hidden_orbs) and (not self.tiles[idx].is_live) and (not self.tiles[idx].is_complete_static()))
      ]
      if missing:
        self.generate_snapshots(missing)

  def prepare_to_open(self):
    main = self.parent()
    mo_list = self.get_primary_mo_list()
    if ((main.orbitals is None) or (mo_list is None)):
      return True
    self._ensure_selection_file()
    family = self._get_selection_family()
    if (family in self._family_selections):
      return True
    all_idx = self.get_eligible_indices()
    ftxt = str(getattr(main, '_comp_filter_text', '') or '').strip() if (not main.isGrid) else ''
    if ftxt:
      matched = self.get_comp_filtered_indices(ftxt, int(getattr(main, '_comp_filter_min_pct', 20)), all_idx)
      if (matched is not None) and (0 < len(matched) <= self.max_initial_orbitals):
        hidden = set(all_idx) - set(matched)
        self._pending_hidden_orbs = hidden
        self._pending_family = family
        self._save_family_selection(family=family, all_idx=all_idx, hidden=hidden, prompted=True)
        return True
    if (len(all_idx) > self.max_initial_orbitals):
      hidden = self.prompt_orbital_selection(allow_cancel=True)
      if (hidden is None):
        return False
      self._pending_hidden_orbs = hidden
      self._pending_family = family
      self._save_family_selection(family=family, all_idx=all_idx, hidden=hidden, prompted=True)
    return True

  def get_sorted_indices(self):
    main = self.parent()
    mo_list = self.get_primary_mo_list()
    if ((main.orbitals is None) or (mo_list is None) or (main.xyz is None)):
      return []
    eligible = self.get_eligible_indices()
    if (main.sortedBox.isChecked()):
      orbidx = {idx: [-snap(mo_list[idx - 1]['occup']), -np.inf if np.isnan(mo_list[idx - 1]['ene']) else mo_list[idx - 1]['ene'], np.copysign(1, mo_list[idx - 1]['occup'])]
                for idx in eligible}
      return sorted(orbidx.keys(), key=lambda k: orbidx[k])
    else:
      return eligible

  def get_display_indices(self):
    default_order = self.get_sorted_indices()
    if (not self.tile_order):
      self.tile_order = list(default_order)
    else:
      valid = set(default_order)
      current = [idx for idx in self.tile_order if (idx in valid)]
      seen = set(current)
      for idx in default_order:
        if (idx not in seen):
          current.append(idx)
      self.tile_order = current
    return [idx for idx in self.tile_order if (idx in self.tiles)]

  def _warmup_backend_ui(self):
    main = self.parent()
    if ((main is not None) and (main.orbitals is not None) and (not main.isGrid) and needs_compilation()):
      QApplication.setOverrideCursor(Qt.WaitCursor)
      try:
        ensure_backend_ready(main.orbitals, callback=self._ao_progress_callback)
      finally:
        QApplication.restoreOverrideCursor()
      return True
    return False

  def compute_single_orbital(self, idx):
    main = self.parent()
    did_compile = self._warmup_backend_ui()
    x, y, z = numpy_support.vtk_to_numpy(main.xyz.GetOutput().GetPoints().GetData()).T
    if (main.MO is main.orbitals.MO_b):
      spin = 'b'
    elif (main.MO is main.orbitals.MO_a):
      spin = 'a'
    else:
      spin = 'n'
    data = main.orbitals.mo(idx - 1, x, y, z, spin, getattr(main, '_cache_file', None), precomp=main.get_mo_precomp(), callback=self._ao_progress_callback)
    if did_compile:
      main.setStatus('Ready.', force=True)
    return np.ascontiguousarray(data.flatten('F'))

  def compute_pair_orbital(self, idx):
    main = self.parent()
    did_compile = self._warmup_backend_ui()
    x, y, z = numpy_support.vtk_to_numpy(main.xyz.GetOutput().GetPoints().GetData()).T
    cache = getattr(main, '_cache_file', None)
    mo_precomp = main.get_mo_precomp()
    data_h = main.orbitals.mo(idx - 1, x, y, z, 'b', cache, precomp=mo_precomp, callback=self._ao_progress_callback)
    data_p = main.orbitals.mo(idx - 1, x, y, z, 'a', cache, precomp=mo_precomp, callback=self._ao_progress_callback)
    if did_compile:
      main.setStatus('Ready.', force=True)
    return (np.ascontiguousarray(data_h.flatten('F')), np.ascontiguousarray(data_p.flatten('F')))

  def cancel_generation(self):
    if (self._computing):
      self.parent().interrupt.put(True)

  def _ao_progress_callback(self, text, force=False):
    main = self.parent()
    main.setStatus(text, force=force)
    t = time.time()
    if (force or (t - self._progress_time >= 0.05)):
      self._progress_time = t
      main.qApp.processEvents()

  def _render_mo_array_to_pixmap(self, mo_arr):
    self.cap_data['raw_arr'] = np.ascontiguousarray(mo_arr)
    self.cap_data['raw_seq'] = self.cap_data.get('raw_seq', 0) + 1
    self.cap_data['applied_comp'] = None
    self._apply_raw_array_to_data(self.cap_data)
    self._sync_renderer_data(self.cap_ren, self.cap_data)
    pix = self.capture_from_renderer(self.cap_ren, self.cap_rw)
    self.cap_data['points'].GetPointData().RemoveArray('ComplexReIm')
    self.cap_data['points'].GetPointData().SetScalars(None)
    self.cap_data['raw_arr'] = None
    self.cap_data['applied_comp'] = None
    return pix

  def generate_snapshots(self, indices, render_size=None, out_pixmaps=None):
    if ((len(indices) == 0) or self._computing):
      return
    main = self.parent()
    mo_list = self.get_primary_mo_list()
    if ((main.orbitals is None) or (mo_list is None) or (main.xyz is None)):
      return
    self._computing = True
    self._progress_time = 0.0
    total = len(indices)
    paired = self.is_transition()
    scale = (float(render_size) / float(self.tile_size)) if (render_size is not None) else 1.0
    main.interrupt.put(False)
    main.cancelButton.setEnabled(True)
    main.cancelButton.show()
    self.cancelButton.setEnabled(True)
    self.cancelButton.show()
    self.progressBar.setMinimum(0)
    self.progressBar.setMaximum(max(1, total))
    self.progressBar.setValue(0)
    self.progressBar.setFormat('0/{0}'.format(total))
    self.progressBar.show()
    main.qApp.processEvents()
    try:
      self.sync_shared_properties()
      if (scale != 1.0):
        self.surface_prop.SetLineWidth(main.textureDock.size * scale)
        self.surface_prop.SetPointSize(main.textureDock.size * scale)
      self._ensure_capture_pipeline(render_size=render_size)

      def _store_rendered(idx, pix1, pix2=None):
        if (out_pixmaps is not None):
          out_pixmaps[idx] = (pix1, pix2)
        elif (paired):
          self.tiles[idx].set_pixmap(pix1, pix2)
        else:
          self.tiles[idx].set_pixmap(pix1)

      if (main.isGrid):
        if getattr(main.orbitals, 'random_access', False):
          batch_size = 1
        else:
          npoints = int(np.prod(main.orbitals.ngrid))
          ram_cap = max(256 * (2 ** 20), min(1024 * (2 ** 20), main.scratchsize.get('max', 0) or 0))
          batch_size = max(1, min(total, int(ram_cap // max(1, npoints * 8))))
        for b_start in range(0, total, batch_size):
          if (main.interrupt):
            break
          b_indices = indices[b_start:b_start + batch_size]
          main.setStatus('Reading mosaic grids: {0}/{1} ...'.format(min(total, b_start + len(b_indices)), total), force=True)
          main.qApp.processEvents()
          vols = main.orbitals.mos([idx - 1 for idx in b_indices], interrupt=main.interrupt)
          for m, idx in enumerate(b_indices):
            if (main.interrupt):
              break
            k = b_start + m + 1
            main.setStatus('Rendering mosaic: {0}/{1} ...'.format(k, total))
            self.progressBar.setValue(k)
            self.progressBar.setFormat('{0}/{1}'.format(k, total))
            pix = self._render_mo_array_to_pixmap(vols[m].flatten('F'))
            _store_rendered(idx, pix)
            main.qApp.processEvents()
      else:
        x, y, z = numpy_support.vtk_to_numpy(main.xyz.GetOutput().GetPoints().GetData()).T
        npoints = x.size
        nbas = sum(main.orbitals.N_bas)
        def _thresh_coeff_rows(c_mat, eps):
          if np.iscomplexobj(c_mat):
            cr = c_mat.real.copy()
            ci = c_mat.imag.copy()
            cr[np.abs(cr) <= eps] = 0.0
            ci[np.abs(ci) <= eps] = 0.0
            return (cr + 1j * ci) if np.any(ci != 0.0) else cr
          c_out = c_mat.copy()
          c_out[np.abs(c_out) <= eps] = 0.0
          return c_out

        if (paired):
          coeffs_h = _thresh_coeff_rows(np.array([main.orbitals.MO_b[idx - 1]['coeff'][main.orbitals.bf_sort] for idx in indices]), main.orbitals.eps)
          coeffs_p = _thresh_coeff_rows(np.array([main.orbitals.MO_a[idx - 1]['coeff'][main.orbitals.bf_sort] for idx in indices]), main.orbitals.eps)
          active_bf = np.any(coeffs_h != 0.0, axis=0) | np.any(coeffs_p != 0.0, axis=0)
          is_cplx_batch = np.iscomplexobj(coeffs_h) or np.iscomplexobj(coeffs_p)
        else:
          coeffs_all = _thresh_coeff_rows(np.array([mo_list[idx - 1]['coeff'][main.orbitals.bf_sort] for idx in indices]), main.orbitals.eps)
          active_bf = np.any(coeffs_all != 0.0, axis=0)
          is_cplx_batch = np.iscomplexobj(coeffs_all)
        elem_bytes = 16 if is_cplx_batch else 8

        cache = getattr(main, '_cache_file', None)
        mo_precomp = main.get_mo_precomp()
        full_cached = (cache is not None) and ((cache.shape[2] if (cache.ndim == 3) else cache.shape[1]) >= npoints)
        if (full_cached and (cache.ndim == 2)):
          cache = cache[np.newaxis, :, :]
        x_flat = x.ravel()
        y_flat = y.ravel()
        z_flat = z.ravel()
        self._warmup_backend_ui()

        if is_gpu_backend():
          ram_cap = max(512 * (2 ** 20), min(2048 * (2 ** 20), main.scratchsize.get('max', 0) or 0))
          per_tile = max(1, npoints * elem_bytes * (2 if paired else 1))
          max_gpu_batch = 128 if paired else 256
          batch_size = max(4 if paired else 8, min(total, max_gpu_batch, int(ram_cap // per_tile)))
          for b_start in range(0, total, batch_size):
            if (main.interrupt):
              break
            b_indices = indices[b_start:b_start + batch_size]
            nb = len(b_indices)
            if (paired):
              bh = coeffs_h[b_start:b_start + batch_size]
              bp = coeffs_p[b_start:b_start + batch_size]
              b_coeffs = np.vstack((bh, bp))
            else:
              b_coeffs = coeffs_all[b_start:b_start + batch_size]
            mos = main.orbitals.mo_coeffs(
              b_coeffs, x_flat, y_flat, z_flat,
              cache=None, precomp=mo_precomp, callback=self._ao_progress_callback, interrupt=main.interrupt
            )
            for m, idx in enumerate(b_indices):
              if (main.interrupt):
                break
              k = b_start + m + 1
              main.setStatus('Rendering mosaic: {0}/{1} ...'.format(k, total))
              self.progressBar.setValue(k)
              self.progressBar.setFormat('{0}/{1}'.format(k, total))
              if (paired):
                pix_h = self._render_mo_array_to_pixmap(mos[m])
                pix_p = self._render_mo_array_to_pixmap(mos[nb + m])
                _store_rendered(idx, pix_h, pix_p)
              else:
                pix = self._render_mo_array_to_pixmap(mos[m])
                _store_rendered(idx, pix)
              main.qApp.processEvents()
        elif (full_cached or (not np.any(active_bf))):
          for m, idx in enumerate(indices):
            if (main.interrupt):
              break
            if (paired):
              mos_pair = main.orbitals.mo_coeffs(
                np.vstack((coeffs_h[m], coeffs_p[m])), x_flat, y_flat, z_flat,
                cache=cache, precomp=mo_precomp, callback=self._ao_progress_callback, interrupt=main.interrupt
              )
              if (main.interrupt):
                break
              k = m + 1
              main.setStatus('Rendering mosaic: {0}/{1} ...'.format(k, total))
              self.progressBar.setValue(k)
              self.progressBar.setFormat('{0}/{1}'.format(k, total))
              pix_h = self._render_mo_array_to_pixmap(mos_pair[0])
              pix_p = self._render_mo_array_to_pixmap(mos_pair[1])
              _store_rendered(idx, pix_h, pix_p)
              main.qApp.processEvents()
            else:
              mo_row = main.orbitals.mo_coeffs(
                coeffs_all[m], x_flat, y_flat, z_flat,
                cache=cache, precomp=mo_precomp, callback=self._ao_progress_callback, interrupt=main.interrupt
              )
              if (main.interrupt):
                break
              k = m + 1
              main.setStatus('Rendering mosaic: {0}/{1} ...'.format(k, total))
              self.progressBar.setValue(k)
              self.progressBar.setFormat('{0}/{1}'.format(k, total))
              pix = self._render_mo_array_to_pixmap(mo_row)
              _store_rendered(idx, pix)
              main.qApp.processEvents()
        else:
          c_ref = getattr(main, '_cache_file', None)
          if (c_ref is not None):
            if (c_ref.ndim == 2):
              c_ref = c_ref[np.newaxis, :, :]
            chunk_size = c_ref.shape[2]
          else:
            max_mem = max(64 * 1024 * 1024, main.scratchsize.get('max', 0) or 0)
            chunk_size = max(1000, min(npoints, int(max_mem // max(1, nbas * x.dtype.itemsize))))
          nchunks = (npoints + chunk_size - 1) // chunk_size
          if ((mo_precomp is None) and (nchunks == 1)):
            mem_cache = np.full((1, nbas, npoints), np.nan, dtype=x.dtype)
            for m, idx in enumerate(indices):
              if (main.interrupt):
                break
              if (paired):
                mos_pair = main.orbitals.mo_coeffs(
                  np.vstack((coeffs_h[m], coeffs_p[m])), x_flat, y_flat, z_flat,
                  cache=mem_cache, callback=self._ao_progress_callback, interrupt=main.interrupt
                )
                if (main.interrupt):
                  break
                k = m + 1
                main.setStatus('Rendering mosaic: {0}/{1} ...'.format(k, total))
                self.progressBar.setValue(k)
                self.progressBar.setFormat('{0}/{1}'.format(k, total))
                pix_h = self._render_mo_array_to_pixmap(mos_pair[0])
                pix_p = self._render_mo_array_to_pixmap(mos_pair[1])
                _store_rendered(idx, pix_h, pix_p)
                main.qApp.processEvents()
              else:
                mo_row = main.orbitals.mo_coeffs(
                  coeffs_all[m], x_flat, y_flat, z_flat,
                  cache=mem_cache, callback=self._ao_progress_callback, interrupt=main.interrupt
                )
                if (main.interrupt):
                  break
                k = m + 1
                main.setStatus('Rendering mosaic: {0}/{1} ...'.format(k, total))
                self.progressBar.setValue(k)
                self.progressBar.setFormat('{0}/{1}'.format(k, total))
                pix = self._render_mo_array_to_pixmap(mo_row)
                _store_rendered(idx, pix)
                main.qApp.processEvents()
          else:
            ram_cap = max(1024 * (2 ** 20), min(2048 * (2 ** 20), main.scratchsize.get('max', 0) or 0))
            per_tile = max(1, npoints * elem_bytes * (2 if paired else 1))
            batch_size = max(2 if paired else 4, min(total, int(ram_cap // per_tile)))
            for b_start in range(0, total, batch_size):
              if (main.interrupt):
                break
              b_indices = indices[b_start:b_start + batch_size]
              nb = len(b_indices)
              if (paired):
                bh = coeffs_h[b_start:b_start + batch_size]
                bp = coeffs_p[b_start:b_start + batch_size]
                b_coeffs = np.vstack((bh, bp))
              else:
                b_coeffs = coeffs_all[b_start:b_start + batch_size]
              mos = main.orbitals.mo_coeffs(
                b_coeffs, x_flat, y_flat, z_flat,
                cache=c_ref, precomp=mo_precomp, callback=self._ao_progress_callback, interrupt=main.interrupt
              )
              for m, idx in enumerate(b_indices):
                if (main.interrupt):
                  break
                k = b_start + m + 1
                main.setStatus('Rendering mosaic: {0}/{1} ...'.format(k, total))
                self.progressBar.setValue(k)
                self.progressBar.setFormat('{0}/{1}'.format(k, total))
                if (paired):
                  pix_h = self._render_mo_array_to_pixmap(mos[m])
                  pix_p = self._render_mo_array_to_pixmap(mos[nb + m])
                  _store_rendered(idx, pix_h, pix_p)
                else:
                  pix = self._render_mo_array_to_pixmap(mos[m])
                  _store_rendered(idx, pix)
                main.qApp.processEvents()
    finally:
      if (scale != 1.0):
        self.surface_prop.SetLineWidth(main.textureDock.size)
        self.surface_prop.SetPointSize(main.textureDock.size)
      if (self.cap_data is not None):
        self.cap_ren.RemoveAllViewProps()
        self.cap_data = None
      if (self.cap_rw is not None):
        self.cap_rw.SetSize(self.tile_size, self.tile_size)
      try:
        main.vtkWidget.GetRenderWindow().MakeCurrent()
      except:
        pass
      main.cancelButton.setEnabled(False)
      main.cancelButton.hide()
      self.cancelButton.setEnabled(False)
      self.cancelButton.hide()
      self.progressBar.hide()
      if (main.interrupt):
        if (out_pixmaps is None):
          self._auto_generate = False
        main.interrupt.put(False)
        main.setStatus('Interrupted.', force=True)
      else:
        main.setStatus('Ready.', force=True)
      self._computing = False

  def refresh_tile_tooltips(self):
    for idx, tile in self.tiles.items():
      tip_text = self.format_tile_tooltip(idx, tile.textLabel.text())
      tile.setToolTip(tip_text)
      tile.tileBody.setToolTip(tip_text)

  def format_tile_tooltip(self, idx, label_text=''):
    main = self.parent()
    hdr = str(label_text or self.format_label(idx)).strip()
    if (main is None) or main.isGrid or (main.orbitals is None) or (not bool(getattr(main, 'show_lowdin', False))):
      return hdr
    if self.is_transition():
      if (idx < 1) or (idx > len(main.orbitals.MO_b)) or (idx > len(main.orbitals.MO_a)):
        return hdr
      cb = main.orbitals.compute_mo_compositions(mo_list=main.orbitals.MO_b)
      ca = main.orbitals.compute_mo_compositions(mo_list=main.orbitals.MO_a)
      th = cb['tooltips'][idx - 1] if (idx - 1 < len(cb['tooltips'])) else ''
      tp = ca['tooltips'][idx - 1] if (idx - 1 < len(ca['tooltips'])) else ''
      parts = [hdr]
      if th:
        parts.append('Hole — ' + th)
      if tp:
        parts.append('Particle — ' + tp)
      return '\n'.join(parts)
    mo_list = self.get_primary_mo_list()
    if (mo_list is None) or (idx < 1) or (idx > len(mo_list)):
      return hdr
    comp = main.orbitals.compute_mo_compositions(mo_list=mo_list)
    tip = comp['tooltips'][idx - 1] if (idx - 1 < len(comp['tooltips'])) else ''
    return '{0}\n{1}'.format(hdr, tip) if tip else hdr

  def format_label(self, idx, orb=None):
    main = self.parent()
    if (self.is_transition()):
      if ((idx < 1) or (idx > len(main.orbitals.MO_b)) or (idx > len(main.orbitals.MO_a))):
        return '#{0}'.format(idx)
      oh = main.orbitals.MO_b[idx - 1]
      op = main.orbitals.MO_a[idx - 1]
      if (main.nosym):
        sym = ''
      else:
        mh = self._sym_counts_b.get(idx)
        if (mh is None):
          mh = [o['sym'] for o in main.orbitals.MO_b[:idx]].count(oh['sym'])
        mp = self._sym_counts_a.get(idx)
        if (mp is None):
          mp = [o['sym'] for o in main.orbitals.MO_a[:idx]].count(op['sym'])
        sym = u' [{0}, {1} → {2}, {3}]'.format(oh['sym'], mh, op['sym'], mp)
      tph = oh.get('newtype', oh['type'])
      tpp = op.get('newtype', op['type'])
      if ((tph == '?') and (tpp == '?')):
        tp_str = ''
      elif (tph == tpp):
        tp_str = ' {0}'.format(tph)
      else:
        tp_str = u' {0}→{1}'.format(tph, tpp)
      return u'#{0}{1} ({2:.4f}){3}'.format(idx, sym, oh['occup'], tp_str)
    if (orb is None):
      mo_list = self.get_primary_mo_list()
      if ((mo_list is None) or (idx > len(mo_list))):
        return '#{0}'.format(idx)
      orb = mo_list[idx - 1]
    tp = orb['type']
    if (('newtype' in orb) and (orb['newtype'] != tp)):
      tp += u'→' + orb['newtype']
    if ('label' in orb):
      return orb['label']
    if (main.nosym):
      sym = ''
    else:
      m = orb.get('num') or self._sym_counts.get(idx)
      if (m is None):
        m = [o['sym'] for o in main.MO[:idx]].count(orb['sym'])
      sym = ' [{0}, {1}]'.format(orb['sym'], m)
    return '#{0}{1} ({2:.4f}) {3}'.format(idx, sym, orb['occup'], tp)

  def get_scene_bounds(self):
    main = self.parent()
    if (main.xyz is None):
      return None
    bounds = list(main.xyz.GetOutput().GetBounds())
    if (main.moleculeButton.currentIndex() == 2):
      for act in getattr(main, '_qtaim_mol_actors', []):
        ab = act.GetBounds()
        if (ab is not None) and (ab[0] <= ab[1]):
          for i in range(0, 6, 2):
            bounds[i] = min(bounds[i], ab[i])
            bounds[i+1] = max(bounds[i+1], ab[i+1])
    elif (main.mol is not None):
      mb = main.mol.GetBounds()
      for i in range(0, 6, 2):
        bounds[i] = min(bounds[i], mb[i])
        bounds[i+1] = max(bounds[i+1], mb[i+1])
    if getattr(main, 'isPeriodicGrid', False) and (main.cell_counts != (1, 1, 1)):
      base_b = list(bounds)
      _, t_vecs = main.orbitals.cell_translations(main.cell_counts)
      for t_vec in t_vecs[1:]:
        for ax in range(3):
          sh = float(t_vec[ax])
          bounds[2 * ax] = min(bounds[2 * ax], base_b[2 * ax] + sh)
          bounds[2 * ax + 1] = max(bounds[2 * ax + 1], base_b[2 * ax + 1] + sh)
    return bounds

  def tile_at_global_pos(self, global_pos):
    for idx, tile in self.tiles.items():
      if ((idx not in self.hidden_orbs) and tile.isVisible()):
        local = tile.mapFromGlobal(global_pos)
        if (tile.rect().contains(local)):
          return idx
    return None

  def set_tile_selected(self, idx, selected):
    selected = bool(selected)
    if (selected):
      self.selected_orbs.add(idx)
    else:
      self.selected_orbs.discard(idx)
    if (idx in self.tiles):
      self.tiles[idx].set_selected(selected)
    self.update_selected_actions()

  def begin_select_drag(self, idx):
    self._select_dragging = True
    self._select_drag_target = (idx not in self.selected_orbs)
    self._select_drag_visited = {idx}
    self.set_tile_selected(idx, self._select_drag_target)

  def update_select_drag(self, global_pos):
    if (not self._select_dragging):
      return
    idx = self.tile_at_global_pos(global_pos)
    if ((idx is not None) and (idx not in self._select_drag_visited)):
      self._select_drag_visited.add(idx)
      self.set_tile_selected(idx, self._select_drag_target)

  def end_select_drag(self):
    self._select_dragging = False
    self._select_drag_visited.clear()

  def begin_reorder_drag(self, idx):
    self._reorder_dragging_idx = idx
    self.setCursor(Qt.ClosedHandCursor)
    if (idx in self.tiles):
      pix = self.tiles[idx].get_thumbnail_pixmap(96)
      if (self._drag_thumb is None):
        self._drag_thumb = QLabel(self, Qt.ToolTip | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self._drag_thumb.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._drag_thumb.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self._drag_thumb.setAttribute(Qt.WA_TranslucentBackground, True)
        self._drag_thumb.setStyleSheet('background: transparent; border: none;')
      self._drag_thumb.setPixmap(pix)
      self._drag_thumb.setFixedSize(pix.size())
      pos = QCursor.pos()
      gx, gy = pos.x() + 14, pos.y() + 14
      self._drag_thumb.move(gx, gy)
      self._drag_thumb_rect = (gx, gy, pix.width(), pix.height())
      self._drag_thumb.show()
      self._drag_thumb.raise_()

  def _mark_live_tiles_overlapping_rect(self, rect):
    if (rect is None):
      return False
    rx, ry, rw, rh = rect
    hit = False
    for idx, tile in self.tiles.items():
      if ((idx not in self.hidden_orbs) and tile.is_live and tile.isVisible()):
        tl = tile.mapToGlobal(tile.rect().topLeft())
        if (rx < tl.x() + tile.width()) and (rx + rw > tl.x()) and (ry < tl.y() + tile.height()) and (ry + rh > tl.y()):
          self._dirty_live_tiles.add(idx)
          hit = True
    return hit

  def update_reorder_drag(self, global_pos):
    src = self._reorder_dragging_idx
    if (src is None):
      return
    if ((self._drag_thumb is not None) and self._drag_thumb.isVisible()):
      old_rect = self._drag_thumb_rect
      gx, gy = global_pos.x() + 14, global_pos.y() + 14
      new_rect = (gx, gy, self._drag_thumb.width(), self._drag_thumb.height())
      self._drag_thumb.move(gx, gy)
      self._drag_thumb_rect = new_rect
      if (old_rect != new_rect):
        h1 = self._mark_live_tiles_overlapping_rect(old_rect)
        h2 = self._mark_live_tiles_overlapping_rect(new_rect)
        if (h1 or h2):
          self.schedule_live_render(dirty_only=True)
    dst = self.tile_at_global_pos(global_pos)
    if ((dst is None) or (dst == src)):
      return
    order = self.get_display_indices()
    if ((src in order) and (dst in order)):
      src_pos = order.index(src)
      dst_pos = order.index(dst)
      order.pop(src_pos)
      order.insert(dst_pos, src)
      self.tile_order = order
      self.update_layout(force=True)

  def end_reorder_drag(self):
    was_dragging = (self._reorder_dragging_idx is not None)
    self._reorder_dragging_idx = None
    self._drag_thumb_rect = None
    if (self._drag_thumb is not None):
      self._drag_thumb.hide()
    self.unsetCursor()
    if was_dragging:
      self._save_family_selection()
    if any(((idx not in self.hidden_orbs) and tile.is_live and tile.isVisible()) for idx, tile in self.tiles.items()):
      self.schedule_live_render()

  def update_selected_actions(self):
    visible_selected = [idx for idx in self.selected_orbs if ((idx not in self.hidden_orbs) and (idx in self.tiles))]
    n = len(visible_selected)
    if (n > 0):
      self.selectedButton.setText('Selected ({0})'.format(n))
      self.refreshButton.setText('Refresh ({0})'.format(n))
    else:
      self.selectedButton.setText('Selected')
      self.refreshButton.setText('Refresh')
    self.generateSelectedAction.setEnabled(n > 0)
    self.toggleLiveSelectedAction.setEnabled(n > 0)
    self.keepSelectedAction.setEnabled(n > 0)
    self.removeSelectedAction.setEnabled(n > 0)
    self.clearSelectionAction.setEnabled(len(self.selected_orbs) > 0)
    has_visible = any([(idx not in self.hidden_orbs) for idx in self.tiles])
    self.selectAllAction.setEnabled(has_visible)
    self.saveImageButton.setEnabled(has_visible)

  def select_all_visible(self):
    for idx, tile in self.tiles.items():
      if (idx not in self.hidden_orbs):
        self.selected_orbs.add(idx)
        tile.set_selected(True)
    self.update_selected_actions()

  def clear_selection(self):
    for idx in list(self.selected_orbs):
      if (idx in self.tiles):
        self.tiles[idx].set_selected(False)
    self.selected_orbs.clear()
    self.update_selected_actions()

  def toggle_selected_live(self):
    targets = [idx for idx in self.get_display_indices() if ((idx in self.selected_orbs) and (idx not in self.hidden_orbs))]
    if (not targets):
      return
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
      for idx in targets:
        self.tiles[idx].liveButton.toggle()
    finally:
      QApplication.restoreOverrideCursor()

  def keep_selected_tiles(self):
    visible_selected = [idx for idx in self.selected_orbs if ((idx not in self.hidden_orbs) and (idx in self.tiles))]
    if (len(visible_selected) == 0):
      return
    targets = [idx for idx in self.tiles if ((idx not in self.hidden_orbs) and (idx not in self.selected_orbs))]
    for idx in targets:
      self.hidden_orbs.add(idx)
      if (self.tiles[idx].is_live):
        self.tiles[idx].liveButton.setChecked(False)
      self.tiles[idx].hide()
    self._save_family_selection()
    self.update_selected_actions()
    self.update_add_combo()
    self.update_layout(force=True)

  def remove_selected_tiles(self):
    targets = [idx for idx in list(self.selected_orbs) if (idx not in self.hidden_orbs)]
    for idx in targets:
      self.hidden_orbs.add(idx)
      self.selected_orbs.discard(idx)
      if (idx in self.tiles):
        self.tiles[idx].set_selected(False)
        if (self.tiles[idx].is_live):
          self.tiles[idx].liveButton.setChecked(False)
        self.tiles[idx].hide()
    self._save_family_selection()
    self.update_selected_actions()
    self.update_add_combo()
    self.update_layout(force=True)

  def cycle_mode_changed(self, index):
    self.simple_cycle = (index == 0)

  def detect_default_cycle_mode(self):
    main = self.parent()
    if ((main.orbitals is None) or (main.MO is None)):
      return True
    all_orbs = list(main.orbitals.MO) + list(main.orbitals.MO_a) + list(main.orbitals.MO_b)
    if (not all_orbs):
      all_orbs = list(main.MO)
    check_orbs = [o for o in all_orbs if (not o.get('hide')) and ('label' not in o)]
    if (not check_orbs):
      check_orbs = [o for o in all_orbs if (not o.get('hide'))]
    simple_types = {'I', '2', 'S'}
    for o in check_orbs:
      tp = o.get('type', '?')
      newtp = o.get('newtype', tp)
      if ((tp not in simple_types) or (newtp not in simple_types)):
        return False
    return True

  def show_screenshot(self):
    main = self.parent()
    if (self.screenshot is None):
      self.screenshot = MosaicScreenshot(self)
      self.screenshot.set_height(qt_to_py(main.settings.value('Screenshots/mosaic_tile_height', str(self.tile_size)), int))
      self.screenshot.transparentBox.setChecked(qt_to_bool(main.settings.value('Screenshots/transparent', 'true')))
      self.screenshot.panelBox.setChecked(qt_to_bool(main.settings.value('Screenshots/panel', 'false')))
    self.screenshot.show()
    self.screenshot.raise_()
    self.screenshot.activateWindow()

  def save_mosaic_image(self, filename, transparent=True, show_text=False, tile_height=None):
    if (self._computing):
      return False
    main = self.parent()
    visible = [idx for idx in self.get_display_indices() if ((idx not in self.hidden_orbs) and (idx in self.tiles))]
    if (len(visible) == 0):
      main.show_error('No orbitals displayed in the mosaic')
      return False
    s = int(tile_height) if (tile_height is not None) else self.tile_size
    custom_rendered = None
    if (s == self.tile_size):
      missing = [idx for idx in visible
                 if ((not self.tiles[idx].is_live) and (not self.tiles[idx].is_complete_static()))]
      if (len(missing) > 0):
        self.generate_snapshots(missing)
        if (any([((not self.tiles[idx].is_live) and (not self.tiles[idx].is_complete_static())) for idx in visible])):
          return False
    else:
      custom_rendered = {}
      self.generate_snapshots(visible, render_size=s, out_pixmaps=custom_rendered)
      if (len(custom_rendered) < len(visible)):
        return False

    cols = min(len(visible), max(1, self._cols))
    rows = (len(visible) + cols - 1) // cols
    sample_tile = self.tiles[visible[0]]
    scale = float(s) / float(sample_tile.inner_size)
    arrow_w = int(round(24 * scale)) if sample_tile.paired else 0
    tile_w = (2 * s + arrow_w) if sample_tile.paired else s
    tile_h = s
    img_w = cols * tile_w
    img_h = rows * tile_h

    out_img = QImage(img_w, img_h, QImage.Format_RGBA8888)
    if (transparent):
      out_img.fill(Qt.transparent)
    else:
      bg_def = background_color['?']
      out_img.fill(QColor(int(round(bg_def[0] * 255)), int(round(bg_def[1] * 255)), int(round(bg_def[2] * 255)), 255))

    painter = QPainter(out_img)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.TextAntialiasing, True)
    for k, idx in enumerate(visible):
      r = k // cols
      c = k % cols
      cpix = custom_rendered.get(idx) if (custom_rendered is not None) else None
      self.tiles[idx].paint_to_image(painter, c * tile_w, r * tile_h, transparent=transparent, show_text=show_text, tile_size=s, custom_pixmaps=cpix)
    painter.end()

    try:
      main.vtkWidget.GetRenderWindow().MakeCurrent()
    except:
      pass

    if (not out_img.save(filename, 'PNG')):
      main.show_error('Error saving image to {0}'.format(filename))
      return False
    return True

  def show_help(self):
    if (self.helpmess is None):
      help_html = '''
                     <p><b>Overview</b><br>
                     The orbitals mosaic displays molecular orbitals across all irreps as static transparent-background snapshots, allowing any subset of tiles to be switched into live 3D views synchronized with the main window. For transition orbitals, pairs are displayed side-by-side (<b>hole &rarr; particle</b>) with their weight.</p>
                     <p><b>Tile Mouse Controls</b><br>
                     &nbsp;&nbsp;<b>Left-click</b>: Cycle orbital type forward (<b>I &rarr; 2 &rarr; S</b> in <i>Simple</i> mode, or <b>F &rarr; I &rarr; 1 &rarr; 2 &rarr; 3 &rarr; S &rarr; D</b> in <i>Full</i> mode)<br>
                     &nbsp;&nbsp;<b>Shift + Left-click</b>: Cycle orbital type backward<br>
                     &nbsp;&nbsp;<b>Ctrl + Left-click</b> (or <b>&#9679;</b> button): Toggle between static snapshot and live 3D view<br>
                     &nbsp;&nbsp;<b>Left-click + drag</b>: Re-order tiles (or transition pairs) by dragging to another position<br>
                     &nbsp;&nbsp;<b>Right-click</b>: Select or unselect a tile (highlighted with a bold outer border)<br>
                     &nbsp;&nbsp;<b>Right-click + drag</b>: Paint-select or unselect all tiles the cursor passes through<br>
                     &nbsp;&nbsp;<b>&times;</b> button: Remove the orbital tile from the mosaic</p>
                     <p><b>Toolbar Controls</b><br>
                     &nbsp;&nbsp;<b>All</b>: Show all eligible orbitals across all irreps and reset tile order<br>
                     &nbsp;&nbsp;<b>Active</b>: Filter the mosaic to show only active (<b>1</b>, <b>2</b>, <b>3</b>) orbitals<br>
                     &nbsp;&nbsp;<b>Select...</b>: Re-open the orbital selection dialog to choose which subset of orbitals to display<br>
                     &nbsp;&nbsp;<b>Add</b>: Add a previously removed orbital back to the mosaic<br>
                     &nbsp;&nbsp;<b>Selected</b>: Generate/refresh snapshots, toggle live status, keep only selected, remove, select all, or clear selection for right-click selected tiles<br>
                     &nbsp;&nbsp;<b>Cycle</b>: Switch between <i>Simple</i> (<b>I, 2, S</b>) and <i>Full</i> (<b>F, I, 1, 2, 3, S, D</b>) orbital type cycling (defaults to <i>Simple</i> when the orbital set only contains <b>I</b>, <b>2</b>, and <b>S</b> orbitals)<br>
                     &nbsp;&nbsp;<b>Cancel</b> (or <b>Esc</b>): Stop ongoing snapshot generation; already rendered tiles are kept, and remaining tiles can be generated selectively<br>
                     &nbsp;&nbsp;<b>Refresh</b>: Generate or refresh static snapshots from the main window's current view (refreshes only selected tiles when any are selected, or all visible tiles otherwise)<br>
                     &nbsp;&nbsp;<b>Save image</b> (<b>Ctrl+P</b>): Save all displayed orbitals in the mosaic (including scrolled rows) as a PNG image with optional transparent background and text labels<br>
                     &nbsp;&nbsp;<b>Help</b> (<b>F1</b>): Show this help window (press <b>Shift+L</b> or <b>Ctrl+W</b> to close the mosaic)</p>
                     '''
      self.helpmess = ScrollMessageBox(self, title='Orbitals mosaic help', html=help_html, min_size=(480, 380))
    self.helpmess.show()
    self.helpmess.raise_()
    self.helpmess.activateWindow()

  def remove_tile(self, idx):
    self.hidden_orbs.add(idx)
    self.selected_orbs.discard(idx)
    if (idx in self.tiles):
      self.tiles[idx].set_selected(False)
      if (self.tiles[idx].is_live):
        self.tiles[idx].liveButton.setChecked(False)
      self.tiles[idx].hide()
    self._save_family_selection()
    self.update_selected_actions()
    self.update_add_combo()
    self.update_layout(force=True)

  def show_all_orbitals(self):
    self.hidden_orbs.clear()
    self.tile_order = self.get_sorted_indices()
    self._save_family_selection()
    self._auto_generate = True
    self.update_selected_actions()
    self.update_add_combo()
    self.update_layout(force=True)
    self.parent().qApp.processEvents()
    missing = [idx for idx in self.get_display_indices()
               if ((idx not in self.hidden_orbs) and (not self.tiles[idx].is_live) and (not self.tiles[idx].is_complete_static()))]
    if (len(missing) > 0):
      self.generate_snapshots(missing)

  def show_active_orbitals(self):
    main = self.parent()
    mo_list = self.get_primary_mo_list()
    if (mo_list is None):
      return
    all_idx = self.get_eligible_indices()
    active_set = set(self.get_active_indices(all_idx))
    self.hidden_orbs = set(all_idx) - active_set
    self._save_family_selection(all_idx=all_idx, hidden=self.hidden_orbs)
    self._auto_generate = True
    for idx in self.hidden_orbs:
      self.selected_orbs.discard(idx)
      if (idx in self.tiles):
        self.tiles[idx].set_selected(False)
        if (self.tiles[idx].is_live):
          self.tiles[idx].liveButton.setChecked(False)
    self.update_selected_actions()
    self.update_add_combo()
    self.update_layout(force=True)
    main.qApp.processEvents()
    missing = [idx for idx in self.get_display_indices()
               if ((idx not in self.hidden_orbs) and (not self.tiles[idx].is_live) and (not self.tiles[idx].is_complete_static()))]
    if (len(missing) > 0):
      self.generate_snapshots(missing)

  def rerun_orbital_selection(self):
    main = self.parent()
    mo_list = self.get_primary_mo_list()
    if ((main.orbitals is None) or (mo_list is None)):
      return
    hidden = self.prompt_orbital_selection(allow_cancel=True, force=True)
    if (hidden is None):
      return
    self.hidden_orbs = set(hidden)
    self._save_family_selection(
      family=self._get_selection_family(),
      all_idx=self.get_eligible_indices(),
      hidden=self.hidden_orbs,
      prompted=True,
    )
    self._auto_generate = True
    for idx in self.hidden_orbs:
      self.selected_orbs.discard(idx)
      if (idx in self.tiles):
        self.tiles[idx].set_selected(False)
        if (self.tiles[idx].is_live):
          self.tiles[idx].liveButton.setChecked(False)
    self.update_selected_actions()
    self.update_add_combo()
    self.update_layout(force=True)
    main.qApp.processEvents()
    missing = [idx for idx in self.get_display_indices()
               if ((idx not in self.hidden_orbs) and (not self.tiles[idx].is_live) and (not self.tiles[idx].is_complete_static()))]
    if (len(missing) > 0):
      self.generate_snapshots(missing)

  def update_add_combo(self):
    main = self.parent()
    mo_list = self.get_primary_mo_list()
    self.addCombo.blockSignals(True)
    self.addCombo.setUpdatesEnabled(False)
    try:
      self.addCombo.clear()
      self.addCombo.addItem('Select orbital...', -1)
      if ((mo_list is not None) and (len(self.hidden_orbs) > 0)):
        is_trans = self.is_transition()
        for idx in self.get_sorted_indices():
          if (idx in self.hidden_orbs):
            if (is_trans):
              txt = self.format_label(idx)
            else:
              orb = mo_list[idx - 1]
              if ('label' in orb):
                txt = '{0}'.format(orb['label'])
              else:
                num = orb.get('num', idx)
                if (main.nosym):
                  numsym = ''
                else:
                  m = self._sym_counts.get(idx)
                  if (m is None):
                    m = [o['sym'] for o in mo_list[:idx]].count(orb['sym'])
                  numsym = ' [{0}, {1}]'.format(orb['sym'], m)
                tp = orb['type']
                if (('newtype' in orb) and (orb['newtype'] != tp)):
                  tp += u'→' + orb['newtype']
                txt = u'{0}{1}: {2:.4f} ({3:.4f}) {4}'.format(num, numsym, orb['ene'], orb['occup'], tp)
            self.addCombo.addItem(txt, idx)
      self.addCombo.setEnabled(self.addCombo.count() > 1)
    finally:
      self.addCombo.setUpdatesEnabled(True)
      self.addCombo.blockSignals(False)

  def add_orbital_from_combo(self, index):
    if (index <= 0):
      return
    try:
      idx = self.addCombo.currentData()
    except AttributeError:
      idx = self.addCombo.itemData(index)
      try:
        idx, _ = idx.toInt()
      except AttributeError:
        pass
    if ((idx is not None) and (idx > 0)):
      self.hidden_orbs.discard(idx)
      self._save_family_selection()
      self.update_selected_actions()
      self.update_add_combo()
      self.update_layout(force=True)
      if ((idx in self.tiles) and (not self.tiles[idx].is_live) and (not self.tiles[idx].is_complete_static())):
        self.generate_snapshots([idx])

  def refresh_selected_snapshots(self):
    targets = [idx for idx in self.get_display_indices()
               if ((idx in self.selected_orbs) and (idx not in self.hidden_orbs) and (idx in self.tiles) and (not self.tiles[idx].is_live))]
    if (len(targets) > 0):
      self.generate_snapshots(targets)
    self.sync(live_only=True)

  def refresh_snapshots(self):
    visible_selected = [idx for idx in self.get_display_indices()
                        if ((idx in self.selected_orbs) and (idx not in self.hidden_orbs) and (idx in self.tiles) and (not self.tiles[idx].is_live))]
    if (len(visible_selected) > 0):
      self.generate_snapshots(visible_selected)
    else:
      visible_static = [idx for idx in self.get_display_indices()
                        if ((idx not in self.hidden_orbs) and (idx in self.tiles) and (not self.tiles[idx].is_live))]
      if (len(visible_static) > 0):
        self.generate_snapshots(visible_static)
    self.sync(live_only=True)

  def update_layout(self, force=False):
    w = max(1, self.scroll.viewport().width())
    if (self.is_transition()):
      tile_w = (2 * self.tile_size + 24) + 14
    else:
      tile_w = self.tile_size + 14
    cols = max(1, (w - 8) // tile_w)
    visible = tuple(idx for idx in self.get_display_indices() if (idx not in self.hidden_orbs))
    if ((not force) and (cols == self._cols) and (visible == self._layout_visible)):
      return
    self._cols = cols
    self._layout_visible = visible
    visible_set = set(visible)
    was_enabled = self.gridWidget.updatesEnabled()
    if (was_enabled):
      self.gridWidget.setUpdatesEnabled(False)
    try:
      while (self.grid.count() > 0):
        self.grid.takeAt(0)
      for idx, tile in self.tiles.items():
        if (idx not in visible_set):
          tile.hide()
      for k, idx in enumerate(visible):
        r = k // cols
        c = k % cols
        tile = self.tiles[idx]
        self.grid.addWidget(tile, r, c)
        if (not tile.isVisible()):
          tile.show()
      self.grid.activate()
      self.gridWidget.adjustSize()
    finally:
      if (was_enabled):
        self.gridWidget.setUpdatesEnabled(True)
    self.gridWidget.update()
    self.scroll.viewport().update()
    if any((self.tiles[idx].is_live and self.tiles[idx].isVisible()) for idx in visible):
      for idx in visible:
        t = self.tiles[idx]
        if t.is_live:
          t.update()
      if (self._reorder_dragging_idx is not None):
        self._live_render_all = True
        self._flush_live_render(from_timer=False)
      self.schedule_live_render()

  def sync(self, live_only=False):
    main = self.parent()
    if (self._computing or self._syncing or self._prompting or ((main._computeVolumeThread is not None) and main._computeVolumeThread.isRunning())):
      return
    missing = []
    self._syncing = True
    try:
      mo_list = self.get_primary_mo_list()
      if ((main.orbitals is None) or (mo_list is None) or (main.xyz is None)):
        for tile in self.tiles.values():
          tile.destroy_live_vtk()
          tile.hide()
          tile.deleteLater()
        self.tiles.clear()
        self.hidden_orbs.clear()
        self.selected_orbs.clear()
        self.tile_order = []
        self._mo_signature = None
        self._active_family = None
        self._layout_visible = None
        if (main.orbitals is None):
          self._ensure_selection_file()
        self.update_selected_actions()
        self.update_add_combo()
        return

      self._ensure_selection_file()

      cur_sorted = main.sortedBox.isChecked()
      if (cur_sorted != self._last_sorted):
        self._last_sorted = cur_sorted
        self.tile_order = self.get_sorted_indices()
        if (self._active_family is not None) and self.tiles:
          self._save_family_selection()
        self.update_layout(force=True)

      if (id(main.orbitals) != self._orbitals_id):
        self._orbitals_id = id(main.orbitals)
        self.simple_cycle = self.detect_default_cycle_mode()
        self.cycleCombo.blockSignals(True)
        self.cycleCombo.setCurrentIndex(0 if self.simple_cycle else 1)
        self.cycleCombo.blockSignals(False)

      is_trans = self.is_transition()
      is_ao = hasattr(main, 'is_ao_view') and main.is_ao_view()
      can_cycle = (not is_trans) and (not is_ao)
      self.cycleCombo.setEnabled(can_cycle)
      self.cycleLabel.setEnabled(can_cycle)

      family = self._get_selection_family()
      sig = self._get_mo_signature()
      sig_changed = (sig != self._mo_signature)
      if sig_changed:
        if (self._active_family is not None) and (self._active_family != family) and self.tiles:
          self._save_family_selection(
            family=self._active_family,
            all_idx=list(self.tiles.keys()),
            hidden=self.hidden_orbs,
            prompted=True,
            tile_order=self.tile_order,
          )
        self._sym_counts = {}
        self._sym_counts_a = {}
        self._sym_counts_b = {}
        if (is_trans):
          cb = {}
          for i, o in enumerate(main.orbitals.MO_b):
            s = o.get('sym')
            cb[s] = cb.get(s, 0) + 1
            self._sym_counts_b[i + 1] = cb[s]
          ca = {}
          for i, o in enumerate(main.orbitals.MO_a):
            s = o.get('sym')
            ca[s] = ca.get(s, 0) + 1
            self._sym_counts_a[i + 1] = ca[s]
        else:
          counts_by_sym = {}
          for i, o in enumerate(mo_list):
            s = o.get('sym')
            counts_by_sym[s] = counts_by_sym.get(s, 0) + 1
            self._sym_counts[i + 1] = counts_by_sym[s]

        all_idx = self.get_eligible_indices()
        ftxt_main = str(getattr(main, '_comp_filter_text', '') or '').strip() if (not main.isGrid) else ''
        saved_entry = self._family_selections.get(family)
        saved_hidden = self._resolve_saved_hidden(family, all_idx) if (saved_entry is not None) else None
        switched_family = (self._active_family is not None) and (self._active_family != family)

        if ((self._pending_hidden_orbs is not None) and (self._pending_family == family)):
          initial_hidden = set(self._pending_hidden_orbs) & set(all_idx)
          self._pending_hidden_orbs = None
          self._pending_family = None
          self._save_family_selection(family=family, all_idx=all_idx, hidden=initial_hidden, prompted=True)
        elif (saved_hidden is not None):
          initial_hidden = saved_hidden
        elif ftxt_main:
          matched = self.get_comp_filtered_indices(ftxt_main, int(getattr(main, '_comp_filter_min_pct', 20)), all_idx)
          initial_hidden = (set(all_idx) - set(matched)) if (matched is not None) else set(all_idx)
          self._save_family_selection(family=family, all_idx=all_idx, hidden=initial_hidden, prompted=True)
        elif (len(all_idx) > self.max_initial_orbitals):
          hidden = self.prompt_orbital_selection(allow_cancel=False)
          initial_hidden = (set(hidden) & set(all_idx)) if (hidden is not None) else set()
          self._save_family_selection(family=family, all_idx=all_idx, hidden=initial_hidden, prompted=True)
        else:
          initial_hidden = set()
          self._save_family_selection(family=family, all_idx=all_idx, hidden=initial_hidden, prompted=True)

        saved_order = (self._family_selections.get(family) or {}).get('tile_order')
        need_rebuild = (set(all_idx) != set(self.tiles.keys())) or any([(t.paired != is_trans) for t in self.tiles.values()])
        if (need_rebuild):
          self.gridWidget.setUpdatesEnabled(False)
          try:
            for tile in self.tiles.values():
              tile.destroy_live_vtk()
              tile.hide()
              tile.deleteLater()
            self.tiles.clear()
            self.hidden_orbs = set(initial_hidden)
            self.selected_orbs.clear()
            for idx in all_idx:
              self.tiles[idx] = MosaicTile(self, idx, self.gridWidget)
            self.tile_order = list(saved_order) if saved_order else self.get_sorted_indices()
            self.update_layout(force=True)
          finally:
            self.gridWidget.setUpdatesEnabled(True)
        else:
          self.hidden_orbs = set(initial_hidden)
          if switched_family:
            for idx in list(self.selected_orbs):
              if (idx in self.tiles):
                self.tiles[idx].set_selected(False)
            self.selected_orbs.clear()
            self.tile_order = list(saved_order) if saved_order else self.get_sorted_indices()
          for idx in self.hidden_orbs:
            self.selected_orbs.discard(idx)
            if (idx in self.tiles):
              self.tiles[idx].set_selected(False)
              if (self.tiles[idx].is_live):
                self.tiles[idx].liveButton.setChecked(False)
          for idx, tile in self.tiles.items():
            if (tile.is_live):
              if (is_trans):
                arr_h, arr_p = self.compute_pair_orbital(idx)
                tile.update_live_scalars(arr_h, arr_p)
              else:
                arr_1 = self.compute_single_orbital(idx)
                tile.update_live_scalars(arr_1)
            else:
              tile.set_pixmap(None)
          self.update_layout(force=True)
        self._active_family = family
        self._mo_signature = sig
        self._last_iso = None
        self._auto_generate = True
        self.update_selected_actions()
        self.update_add_combo()
        main.qApp.processEvents()
        live_only = False

      self.sync_shared_properties()
      self.update_layout()
      rendered_live = False
      for tile in self.tiles.values():
        tile.update_style(force=sig_changed)
        if (tile.is_live):
          self.sync_tile_live_properties(tile)
          if (tile.isVisible()):
            tile.render_live()
            rendered_live = True
      if (rendered_live):
        try:
          main.vtkWidget.GetRenderWindow().MakeCurrent()
        except:
          pass

      if ((not live_only) and self._auto_generate):
        missing = [idx for idx in self.get_display_indices()
                   if ((idx not in self.hidden_orbs) and (idx in self.tiles) and (not self.tiles[idx].is_live) and (not self.tiles[idx].is_complete_static()))]
    finally:
      self._syncing = False

    if (len(missing) > 0):
      self.generate_snapshots(missing)

  def sync_shared_properties(self):
    main = self.parent()
    set_opacity_wrapper(self._dummy_actor, main.opacity)
    self.surface_prop.SetColor(main.textureDock.zerocolor)
    self.surface_prop.SetAmbient(main.textureDock.ambient)
    self.surface_prop.SetDiffuse(main.textureDock.diffuse)
    self.surface_prop.SetSpecular(main.textureDock.specular)
    self.surface_prop.SetSpecularPower(main.textureDock.power)
    self.surface_prop.SetSpecularColor(main.textureDock.specularcolor)
    rep = main.textureDock.surface_representation
    interp = main.textureDock.surface_interpolation
    self.surface_prop.SetInterpolation(interp)
    self.surface_prop.SetRepresentation(rep)
    self.surface_prop.SetLineWidth(main.textureDock.size)
    self.surface_prop.SetPointSize(main.textureDock.size)
    if (self.cap_data is not None) and ('surf' in self.cap_data):
      sync_aoi_shader(self.cap_data['surf'], rep, interp)
    for tile in self.tiles.values():
      for d in (tile.live_data, tile.live_data2):
        if (d is not None) and ('surf' in d):
          sync_aoi_shader(d['surf'], rep, interp)

  def _sync_renderer_data(self, ren, data, force_iso=False):
    main = self.parent()
    if ('surf' in data):
      sync_aoi_shader(data['surf'], main.textureDock.surface_representation, main.textureDock.surface_interpolation)
    self._apply_raw_array_to_data(data)
    comp, pos_on, neg_on = main.get_sign_spec()
    eff_comp = data.get('applied_comp') or comp

    is_per = bool(getattr(main, 'isPeriodicGrid', False))
    if (main.mol is not None) and (data['mol'].GetMapper().GetInput() is not main.mol.GetMapper().GetInput()):
      data['mol'].GetMapper().SetInputData(main.mol.GetMapper().GetInput())
    if (main.mol_nb is not None) and (data['mol_nb'].GetMapper().GetInput() is not main.mol_nb.GetMapper().GetInput()):
      data['mol_nb'].GetMapper().SetInputData(main.mol_nb.GetMapper().GetInput())
    counts = main.cell_counts if is_per else (1, 1, 1)
    sh_steps = main.orbitals.cell_shift_steps if is_per else (0, 0, 0)
    cell_sig = (id(main.orbitals), counts, sh_steps) if (is_per and (counts != (1, 1, 1))) else None
    t_vecs = main.orbitals.cell_translations(counts)[1] if (cell_sig is not None) else None

    if (cell_sig != data.get('cell_sig')):
      for k_cl in ('surf_clones', 'nodes_clones', 'mol_clones', 'mol_interbond_actors', 'mol_nb_clones', 'box_clones', 'qtaim_clones'):
        for old_act in data.get(k_cl, []):
          ren.RemoveActor(old_act)
        data[k_cl] = []
      if (cell_sig is not None):
        interbond_mappers = []
        for shift_key, src_ibm in getattr(main, '_mol_interbond_mappers', []):
          ibm = vtk.vtkMoleculeMapper()
          ibm.SetInputData(src_ibm.GetInput())
          ibm.SetRenderAtoms(False)
          ibm.SetRenderBonds(True)
          ibm.SetBondRadius(0.075)
          interbond_mappers.append((shift_key, ibm))
        data['interbond_mappers'] = interbond_mappers
        for base_k, cl_k in (('surf', 'surf_clones'), ('nodes', 'nodes_clones'), ('mol', 'mol_clones'), ('mol_nb', 'mol_nb_clones'), ('box', 'box_clones')):
          cl_list = clone_translated_actors(data[base_k], t_vecs)
          for act in cl_list:
            ren.AddActor(act)
          data[cl_k] = cl_list
        ib_acts = clone_intercell_bond_actors(
          data.get('interbond_mappers', []),
          counts,
          main.orbitals.pbc,
          main.orbitals.lattice,
          base_property=data['mol'].GetProperty(),
          visible=True,
        )
        for act in ib_acts:
          ren.AddActor(act)
        data['mol_interbond_actors'] = ib_acts
        for q_act in data.get('qtaim_actors', []):
          q_cl = clone_translated_actors(q_act, t_vecs)
          for act in q_cl:
            ren.AddActor(act)
          data['qtaim_clones'].extend(q_cl)
      data['cell_sig'] = cell_sig

    m_surf = data['surf'].GetMapper()
    if (eff_comp == 'abs_phase'):
      m_surf.SetLookupTable(main.phase_lut)
      m_surf.UseLookupTableScalarRangeOn()
      m_surf.SetScalarModeToUsePointFieldData()
      m_surf.SelectColorArray('Phase')
      m_surf.InterpolateScalarsBeforeMappingOff()
      val = (True, False)
      nodes_vis = False
    elif (eff_comp == 'rot'):
      if (data.get('rot_lut') is None):
        data['rot_lut'] = vtk.vtkLookupTable()
      build_phase_sign_lut(data['rot_lut'], main.phase_lut, data['rot_theta'], main.textureDock.zerocolor)
      m_surf.SetLookupTable(data['rot_lut'])
      m_surf.UseLookupTableScalarRangeOn()
      m_surf.SetScalarModeToDefault()
      m_surf.InterpolateScalarsBeforeMappingOff()
      val = (True, True)
      nodes_vis = main.nodesBox.isChecked()
    elif (eff_comp == 'im'):
      m_surf.SetLookupTable(main.imag_lut)
      m_surf.UseLookupTableScalarRangeOn()
      m_surf.SetScalarModeToDefault()
      m_surf.InterpolateScalarsBeforeMappingOff()
      val = (True, True) if (comp == 'abs_phase') else (pos_on, neg_on)
      nodes_vis = main.nodesBox.isChecked()
    else:
      m_surf.SetLookupTable(main.lut)
      m_surf.UseLookupTableScalarRangeOn()
      m_surf.SetScalarModeToDefault()
      m_surf.InterpolateScalarsBeforeMappingOff()
      val = (True, True) if (comp == 'abs_phase') else (pos_on, neg_on)
      nodes_vis = main.nodesBox.isChecked()

    ren.SetUseFXAA(main.antialiasAction.isChecked())
    is_vol = main.textureDock.is_volume_mode
    if is_vol:
      set_actor_group_visibility(data['surf'], data['surf_clones'], False)
      vpipe = data.get('vol_pipe')
      if (vpipe is None):
        vpipe = VolumePipeline(main.xyz.GetTransform())
        ren.AddViewProp(vpipe.actor)
        data['vol_pipe'] = vpipe
      raw_arr = data.get('raw_arr')
      vpipe.sync(
        data['points'],
        main.xyz.GetTransform(),
        main.textureDock,
        main.isovalue,
        opacity=main.opacity,
        signed=True,
        comp=eff_comp,
        pos_on=val[0],
        neg_on=val[1],
        theta=data.get('rot_theta'),
        raw_arr=raw_arr,
        complex_arr=(raw_arr if data.get('is_complex') else None),
        data_token=data.get('raw_seq'),
        cell_counts=(counts if is_per else None),
        pbc=(main.orbitals.pbc if is_per else None),
        unique_shape=(main.orbitals.unique_shape if is_per else None),
      )
      want_vol_clones = (cell_sig is not None) and (not vpipe.is_tiled)
      if want_vol_clones:
        tr_mat = main.xyz.GetTransform().GetMatrix()
        mat_t = tuple(round(tr_mat.GetElement(r, c), 6) for r in range(4) for c in range(4))
        vol_cell_sig = (cell_sig, mat_t)
        if (vol_cell_sig != data.get('vol_cell_sig')):
          if (t_vecs is not None):
            vpipe.sync_clones(ren, t_vecs[1:])
          data['vol_cell_sig'] = vol_cell_sig
      elif (data.get('vol_cell_sig') is not None) or vpipe.clones:
        vpipe.remove_clones(ren)
        data['vol_cell_sig'] = None
      vpipe.set_visibility(main.surfaceBox.isChecked())
    else:
      vpipe = data.get('vol_pipe')
      if (vpipe is not None):
        vpipe.set_visibility(False)
      set_actor_group_visibility(data['surf'], data['surf_clones'], main.surfaceBox.isChecked())
    set_actor_group_visibility(data['nodes'], data['nodes_clones'], nodes_vis)
    set_actor_group_visibility(data['box'], data['box_clones'], (main.box is not None) and bool(main.box.GetVisibility()))
    names_pd = main.names.GetMapper().GetInput() if (main.names is not None) else None
    if (names_pd is not None):
      try:
        data['names'].GetMapper().SetInputData(names_pd)
      except AttributeError:
        data['names'].GetMapper().SetInput(names_pd)
    data['names'].SetVisibility((main.names is not None) and bool(main.names.GetVisibility()))

    rep = main.moleculeButton.currentIndex()
    hide_mm = main.hideMMAction.isChecked()
    if (rep == 2):
      set_actor_group_visibility(data['mol'], data['mol_clones'], False)
      set_actor_group_visibility(None, data['mol_interbond_actors'], False)
      set_actor_group_visibility(data['mol_nb'], data['mol_nb_clones'], not hide_mm)
      set_molecule_mappers(data['mol'], data['mol_nb'], 2)
      qdata = getattr(main, '_qtaim_mol_data', None)
      qid = id(qdata) if (qdata is not None) else None
      if (qid != data.get('qtaim_data_id')):
        for old_act in data.get('qtaim_clones', []):
          ren.RemoveActor(old_act)
        data['qtaim_clones'] = []
        for old_act in data.get('qtaim_actors', []):
          ren.RemoveActor(old_act)
        new_acts = make_qtaim_representation_actors(qdata) if (qdata is not None) else []
        for a in new_acts:
          ren.AddActor(a)
        data['qtaim_actors'] = new_acts
        if (cell_sig is not None) and new_acts:
          for q_act in new_acts:
            q_cl = clone_translated_actors(q_act, t_vecs)
            for act in q_cl:
              ren.AddActor(act)
            data['qtaim_clones'].extend(q_cl)
        data['qtaim_data_id'] = qid
      set_actor_group_visibility(None, data.get('qtaim_actors', []), True)
      set_actor_group_visibility(None, data.get('qtaim_clones', []), True)
    else:
      set_actor_group_visibility(None, data.get('qtaim_actors', []), False)
      set_actor_group_visibility(None, data.get('qtaim_clones', []), False)
      if (rep == 4):
        set_actor_group_visibility(data['mol'], data['mol_clones'], False)
        set_actor_group_visibility(None, data['mol_interbond_actors'], False)
        set_actor_group_visibility(data['mol_nb'], data['mol_nb_clones'], False)
      else:
        set_actor_group_visibility(data['mol'], data['mol_clones'], True)
        set_actor_group_visibility(None, data['mol_interbond_actors'], rep in (0, 1))
        set_actor_group_visibility(data['mol_nb'], data['mol_nb_clones'], not hide_mm)
        set_molecule_mappers(data['mol'], data['mol_nb'], rep)

    c = data['contour']
    c.SetNumberOfContours(np.count_nonzero(val))
    i = 0
    if (val[0]):
      c.SetValue(i, main.isovalue)
      i += 1
    if (val[1]):
      c.SetValue(i, -main.isovalue)

  def sync_tile_live_properties(self, tile):
    if (tile.is_live and (tile.ren is not None) and (tile.live_data is not None)):
      self._sync_renderer_data(tile.ren, tile.live_data)
    if (tile.is_live and tile.paired and (tile.ren2 is not None) and (tile.live_data2 is not None)):
      self._sync_renderer_data(tile.ren2, tile.live_data2)

  def _on_scroll_changed(self, _value=0):
    if any(((idx not in self.hidden_orbs) and tile.is_live and tile.isVisible()) for idx, tile in self.tiles.items()):
      self.schedule_live_render()

  def schedule_live_render(self, dirty_only=False):
    if (not dirty_only):
      self._live_render_all = True
    if (not self._live_render_pending):
      self._live_render_pending = True
      QTimer.singleShot(0, self._flush_live_render_timer)

  def _flush_live_render_timer(self):
    self._flush_live_render(from_timer=True)

  def _flush_live_render(self, from_timer=False):
    if from_timer:
      self._live_render_pending = False
    render_all = self._live_render_all
    self._live_render_all = False
    dirty = set(self._dirty_live_tiles)
    self._dirty_live_tiles.clear()
    if (not self.isVisible()):
      return
    if hasattr(QApplication, 'sync'):
      try:
        QApplication.sync()
      except Exception:
        pass
    if render_all:
      self.render_live_views()
    elif dirty:
      self.render_live_views(indices=dirty)
    if ((self._drag_thumb is not None) and self._drag_thumb.isVisible()):
      self._drag_thumb.raise_()

  def _tile_in_viewport(self, tile):
    vp = self.scroll.viewport()
    if (vp is None) or (vp.width() <= 0) or (vp.height() <= 0):
      return True
    tl = tile.mapTo(vp, tile.rect().topLeft())
    br = tile.mapTo(vp, tile.rect().bottomRight())
    return (br.x() >= 0) and (br.y() >= 0) and (tl.x() < vp.width()) and (tl.y() < vp.height())

  def render_live_views(self, indices=None):
    rendered = False
    if (indices is None):
      tiles = self.tiles.values()
    else:
      tiles = [self.tiles[i] for i in indices if (i in self.tiles)]
    for tile in tiles:
      if (tile.is_live and tile.isVisible() and self._tile_in_viewport(tile)):
        tile.render_live()
        rendered = True
    if (rendered):
      try:
        self.parent().vtkWidget.GetRenderWindow().MakeCurrent()
      except:
        pass

  def cycle_orbital_type(self, idx, step=1):
    if (self.is_transition()):
      return
    main = self.parent()
    if (hasattr(main, 'is_ao_view') and main.is_ao_view()):
      return
    if ((main.MO is None) or (idx > len(main.MO))):
      return
    orb = main.MO[idx - 1]
    if (self.simple_cycle):
      types = ['I', '2', 'S']
    else:
      types = ['F', 'I', '1', '2', '3', 'S', 'D']
    cur = orb.get('newtype', orb['type'])
    if (cur in types):
      tp = types[(types.index(cur) + step) % len(types)]
    else:
      tp = types[0 if (step >= 0) else -1]
    if (tp == orb['type']):
      orb.pop('newtype', None)
    else:
      orb['newtype'] = tp
    item = main.orbitalButton.findData(idx)
    if (item >= 0):
      main.orbitalButton.setItemText(item, main.orb_to_list(idx, orb))
    if (main.orbital == idx):
      main.set_typeButtonGroup()
    if (idx in self.tiles):
      self.tiles[idx].update_style()
      if (self.tiles[idx].is_live):
        self.tiles[idx].render_live()
    if (idx in self.hidden_orbs):
      self.update_add_combo()
    main.set_panel()

  def deactivate_all_live_tiles(self):
    for tile in self.tiles.values():
      if (tile.is_live):
        tile.liveButton.setChecked(False)

  def window_size_for_save(self):
    return window_size_for_save(self, self._saved_size)

  def save_window_settings(self):
    main = self.parent()
    if (main is not None) and hasattr(main, 'settings'):
      sz = self.window_size_for_save()
      if (sz is not None) and sz.isValid():
        main.settings.beginGroup('Mosaic')
        main.settings.setValue('size', sz)
        main.settings.endGroup()

  def resizeEvent(self, *args):
    super().resizeEvent(*args)
    if self.isVisible() and (not self.isMinimized()) and (not self.isMaximized()):
      self._saved_size = QSize(self.size())
    self.update_layout()

  def showEvent(self, *args):
    if (not self.isVisible()) and (self._saved_size is not None):
      self.resize(self._saved_size)
    self.parent().mosaicButton.setChecked(True)
    super().showEvent(*args)

  def hideEvent(self, *args):
    if (not self.isMinimized()):
      self._saved_size = self.window_size_for_save()
      self.save_window_settings()
    self.deactivate_all_live_tiles()
    self.parent().mosaicButton.setChecked(False)
    super().hideEvent(*args)

  def closeEvent(self, *args):
    if (not self.isMinimized()):
      self._saved_size = self.window_size_for_save()
      self.save_window_settings()
    self.deactivate_all_live_tiles()
    self.parent().mosaicButton.setChecked(False)
    super().closeEvent(*args)

