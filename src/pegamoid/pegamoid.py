################################################################################
# Pegamoid: Main application window
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import os.path
import re
import sys
import time
import traceback
from collections import OrderedDict
from functools import partial
from itertools import zip_longest
from shutil import rmtree
from tempfile import mkdtemp
import numpy as np

from pegamoid import __appname__, __author__, __copyright__, __version__
from pegamoid.importqt import (
  Qt, QEvent, QThread, QSettings, QTimer, QSize, QCursor, QIcon, QKeySequence, QPixmap, QColor, QPalette,
  QApplication, QMainWindow, QDialog, QDockWidget, QAction, QShortcut, QWhatsThis,
  QLabel, QPushButton, QCheckBox, QComboBox, QVBoxLayout, QFileDialog, QInputDialog, QMessageBox, QSizePolicy, QStyle,
  QtVersion, uic, exec_qt, qt_to_qsize, ensure_c_numeric_locale,
)
from pegamoid.gridspec import GridSpec, default_box, box_grid_shape, parse_grid, format_grid, grid_to_box_transform
from pegamoid.render import (
  resolve_fonts, light_pos, make_lights, set_renderer_lights, make_sign_lut, make_phase_lut, esp_palette_stops,
  fill_continuous_lut, update_scalar_bar_labels, make_scalar_bar_actor, set_scalar_bar_title,
  sync_scalar_bar_position, build_molecule_actors, set_molecule_mappers, build_dipole_actor,
  IsosurfacePipeline, VolumePipeline, tile_periodic_dimensions,
  attach_aoi_shader_mapper, make_surface_actor, make_nodes_actor,
  set_camera_orthographic, reset_vtk_camera, make_axis_orientation_widget,
)
from pegamoid.functions import (
  background_color, qt_to_py, qt_to_bool, wrap_list, parse_size,
  isEmpty, snap, fortran_float, fix_box, MutableBool, common_phase, classify_common_phase,
  _ESP_ORB_BASE,
)
from pegamoid.vtk_tools import (
  vtk, numpy_support, IMAGE_CONTOUR_TYPES, set_opacity_wrapper, get_input_type,
  REP_SURFACE, SceneRefractionController,
  clone_translated_actors, set_actor_group_visibility, clone_intercell_bond_actors,
  vtkPeriodicProbeCoordsFilter, vtkRestoreProbedGeometryFilter, build_phase_sign_lut,
)
from pegamoid.orbitals import (
  Orbitals, Grid, available_densities, list_transition_choices,
  parse_density_label, normalize_density_label, is_so_density_label,
  parse_atom_selection, format_atom_selection,
  format_dipole_summary, format_dipole_tooltip,
)
from pegamoid.fileio import (
  WriterContext, VolumePayload,
  detect_format as detect_file_format,
  get_reader, get_readers, get_writer, get_writers,
  read_file, get_overwrite_writer, can_overwrite,
  order_cli_file_list, get_open_dialog_filter, get_save_dialog_filter,
  apply_single_molden_re_im_pairing,
  PAIRABLE_FORMATS, infer_re_im_role, detect_re_im_companion,
  order_re_im_pair, format_paired_display_path,
)
from pegamoid.compute import (
  default_threads, parse_threads, normalize_backend_name,
  set_compute_options, compute_summary,
)
from pegamoid.threads import FileRead, ComputeVolume
from pegamoid.widgets import (
  SimpleVTK, ScrollMessageBox, set_tab_order, window_size_for_save, toggle_options_collapse,
  copy_camera_to_clipboard, paste_camera_from_clipboard,
)
from pegamoid.docks import ListDock, TransformDock, TextureDock
from pegamoid.dialogs import TakeScreenshot, BGColorDialog, LightsDialog, ScratchDialog, ComputeDialog, FileInfoDialog


_resolve_droid_fonts = resolve_fonts


def _get_qtaim_mod():
  import pegamoid.qtaim as _qm
  return _qm

class MainWindow(QMainWindow):

  def __init__(self, *args, **kwargs):
    ensure_c_numeric_locale()
    super().__init__(*args, **kwargs)
    self._ready = False
    self.init_priv_properties()
    self.init_UI()
    self.init_properties()
    self.init_VTK()
    self._setup_tab_order()

    self.settings = QSettings('Pegamoid', 'Pegamoid')
    self.restore_settings()
    self.ren.SetBackground(*background_color['?'])

    target_size = self._restored_size if (self._restored_size is not None) else self.size()
    avail = None
    # QApplication.desktop is deprecated/removed
    try:
      desk = QApplication.desktop()
      screen = desk.screenNumber(desk.cursor().pos())
      avail = desk.availableGeometry(screen)
    except AttributeError:
      ps = QApplication.primaryScreen()
      scr = ps.virtualSiblingAt(QCursor.pos()) if (ps is not None) else None
      if (scr is None):
        scr = ps
      if (scr is not None):
        avail = scr.availableGeometry()

    if (avail is not None) and avail.isValid():
      if (os.environ.get('QT_QPA_PLATFORM', '') != 'offscreen') and (avail.width() >= 400) and (avail.height() >= 300):
        win_size = QSize(min(target_size.width(), avail.width()), min(target_size.height(), avail.height()))
      else:
        win_size = QSize(target_size)
      self.setGeometry(QStyle.alignedRect(Qt.LeftToRight, Qt.AlignCenter, win_size, avail))
    elif (self._restored_size is not None):
      self.resize(self._restored_size)

    self.vtkWidget.setFocus()
    self.show()
    self.listButton.setChecked(self.listDock.isVisible())
    self.transformButton.setChecked(self.transformDock.isVisible())
    self.textureButton.setChecked(self.textureDock.isVisible())
    for dock in (self.transformDock, self.textureDock):
      if getattr(self, '_restored_state', False):
        g = dock.geometry()
        dock.pos = dock.isVisible() or (not dock.isFloating()) or (g.x() != 0) or (g.y() != 0)
      else:
        dock.pos = dock.isVisible()
    if (self._saved_window_size is None):
      self._saved_window_size = QSize(self.size())
    self.ready = True
    self.vtk_update()

  # Clean up when exiting
  def __del__(self):
    self.deltmp()
  def resizeEvent(self, event):
    super().resizeEvent(event)
    if hasattr(self, '_update_filename_label'):
      self._update_filename_label()
    if getattr(self, '_ready', False) and self.isVisible() and (not self.isMinimized()) and (not self.isMaximized()):
      self._saved_window_size = QSize(self.size())
  def window_size_for_save(self):
    return window_size_for_save(self, self._saved_window_size)
  def closeEvent(self, event):
    self.interrupt.put(True)
    self._cancel_qtaim_mol_worker()
    for thr_attr, slot in (
      ('_computeVolumeThread', self.volume_computed),
      ('_fileReadThread', self.file_read),
    ):
      thr = getattr(self, thr_attr, None)
      if (thr is not None):
        try:
          thr.finished.disconnect(slot)
        except Exception:
          pass
        if thr.isRunning():
          thr.quit()
          thr.wait(10000)
        setattr(self, thr_attr, None)
    self.save_settings()
    if (getattr(self, '_refract_ctrl', None) is not None):
      rw = self.vtkWidget.GetRenderWindow() if (getattr(self, 'vtkWidget', None) is not None) else None
      self._refract_ctrl.release(rw)
      self._refract_ctrl = None
    for child_win in (self.volumeWindow, self.omegaWindow, self.qtaimWindow, self.mosaicWindow, getattr(self, 'message', None)):
      if (child_win is not None):
        try:
          child_win.close()
        except Exception:
          pass
    self.deltmp()
    event.accept()

  # Hackish code to be able to enable back the options dock if for some reason it gets closed
  def contextMenuEvent(self, event):
    if (getattr(self, 'iren', None) is not None):
      try:
        self.iren.RightButtonReleaseEvent()
      except:
        pass
    menu = self.createPopupMenu()
    dock_map = {
      self.listDock.toggleViewAction(): (self.listDock, self.listButton),
      self.transformDock.toggleViewAction(): (self.transformDock, self.transformButton),
      self.textureDock.toggleViewAction(): (self.textureDock, self.textureButton),
    }
    for i in list(menu.actions()):
      if (i in dock_map):
        dock, btn = dock_map[i]
        act = QAction(i.text(), menu)
        act.setCheckable(True)
        act.setChecked(dock.isVisible())
        act.setEnabled(i.isEnabled())
        act.triggered.connect(partial(self._toggle_dock_from_menu, dock, btn))
        menu.insertAction(i, act)
        menu.removeAction(i)
      elif i.text() == self.optionsDock.windowTitle():
        if i.isChecked():
          # This should always be the case and the default (i.e. not closable)
          self.optionsDock.setFeatures(self.optionsDock.features() & ~QDockWidget.DockWidgetClosable)
        else:
          # This should never happen (make it closable so that the menu action is enabled)
          self.optionsDock.setFeatures(self.optionsDock.features() | QDockWidget.DockWidgetClosable)
    mosaic_action = QAction('Mosaic', menu)
    mosaic_action.setCheckable(True)
    mosaic_action.setChecked((self.mosaicWindow is not None) and self.mosaicWindow.isVisible())
    mosaic_action.setEnabled(self.mosaicButton.isEnabled())
    mosaic_action.triggered.connect(self.toggle_mosaic_from_menu)
    qtaim_action = QAction('Analysis', menu)
    qtaim_action.setCheckable(True)
    qtaim_action.setChecked((self.qtaimWindow is not None) and self.qtaimWindow.isVisible())
    qtaim_action.setEnabled(self.qtaimButton.isEnabled())
    qtaim_action.triggered.connect(self.toggle_qtaim_from_menu)
    omega_action = QAction(u'Ω matrix', menu)
    omega_action.setCheckable(True)
    omega_action.setChecked((self.omegaWindow is not None) and self.omegaWindow.isVisible())
    omega_action.setEnabled(self.omegaButton.isEnabled())
    omega_action.triggered.connect(self.toggle_omega_from_menu)
    actions = menu.actions()
    inserted = False
    for idx, act in enumerate(actions):
      if (act.text() == self.listDock.windowTitle()):
        if (idx + 1 < len(actions)):
          menu.insertAction(actions[idx + 1], mosaic_action)
          menu.insertAction(actions[idx + 1], qtaim_action)
          menu.insertAction(actions[idx + 1], omega_action)
        else:
          menu.addAction(omega_action)
          menu.addAction(qtaim_action)
          menu.addAction(mosaic_action)
        inserted = True
        break
    if (not inserted):
      menu.addAction(omega_action)
      menu.addAction(qtaim_action)
      menu.addAction(mosaic_action)
    exec_qt(menu, event.globalPos())

  def _toggle_dock_from_menu(self, dock, btn, checked):
    btn.setChecked(bool(checked))
    self._toggle_dock(dock, bool(checked))

  def toggle_omega_from_menu(self, checked):
    self.omegaButton.setChecked(checked)
    self.show_omega()

  def toggle_mosaic_from_menu(self, checked):
    self.mosaicButton.setChecked(checked)
    self.show_mosaic()

  def toggle_qtaim_from_menu(self, checked):
    self.qtaimButton.setChecked(checked)
    self.show_qtaim()

  def init_priv_properties(self):
    self._filename = None
    self._orbitals = None
    self._MO = None
    self._orbital = None
    self._notes = None
    self._xyz = None
    self._surface_actor = None
    self._surface_clones = []
    self._surface_noncomm_pipes = []
    self._surface_clones_noncomm = False
    self._nodes_actor = None
    self._nodes_clones = []
    self._mol_actor = None
    self._mol_clones = []
    self._mol_interbond_mappers = []
    self._mol_interbond_actors = []
    self._mol_nb_actor = None
    self._mol_nb_clones = []
    self._last_std_molecule_rep = 0
    self._qtaim_mol_data = None
    self._qtaim_mol_actors = []
    self._qtaim_mol_clones = []
    self._qtaimMolWorker = None
    self._qtaim_disabled_widgets = None
    self._names_actor = None
    self._show_names = []
    self._cell_atom_names = {}
    self._cell_nna_names = {}
    self._cell_counts = (1, 1, 1)
    self._periodic_norm_filter = None
    self._periodic_nodes_norm_filter = None
    self._atom_xyz = None
    self._atom_r_vdw = None
    self._atom_r_nuc = None
    self._atom_has_basis = None
    self._cond_atoms = set()
    self._cond_highlight_actor = None
    self._cond_glyph_filter = None
    self._click_pos = None
    self._box_actor = None
    self._box_clones = []
    self._volume_pipe = None
    self._refract_ctrl = None
    self._vol_clone_sig = None
    self._vol_esp_sample_cache = None
    self._volume_data_seq = 0
    self._dipole_actor = None
    self._current_dipole = None
    self._dipole_pref = 'none'
    self._axes_actor = None
    self._panel_actor = None
    self._dens = None
    self._root = None
    self._irrep = None
    self._irreplist = None
    self._prev_irrep = None
    self._spin = None
    self._prev_spin = None
    self._spinlist = None
    self._haveBasis = None
    self._haveInpOrb = None
    self._isovalue = None
    self._opacity = None
    self._boxSize = None
    self._transform = None
    self._gridPoints = None

    self._fileReadThread = None
    self._computeVolumeThread = None
    self._writer_actions = OrderedDict()
    self._newgrid = True
    self._tainted = True
    self._minval = 1e-10
    self._maxval = 0.1
    self._tmpdir = mkdtemp()
    self._tmpdir_cleaned = False
    self._cache_file = None
    self._mo_cache = None
    self._mo_list = None
    self._dens_cache = None
    self._dens_list = None
    self._timestamp = time.time()
    self._syncing = False
    self._syncing_omega = False
    self._mosaic_sync_pending = False
    self._restored_size = None
    self._saved_window_size = None
    self._saved_mo_notes = None
    self._ao_notes_cache = {}
    self._saved_sorted_checked = None
    self._show_lowdin = False
    self._grid_esp_sources = {}
    self._grid_dens_map = {}
    self._grid_esp_vtk_cache = {}
    self._surface_geom_port = None
    self._periodic_norm_filter = None
    self._periodic_nodes_norm_filter = None
    self._cell_counts = (1, 1, 1)
    self._cell_atom_names = {}
    self._cell_nna_names = {}
    self._update_periodic_ui_state()
    self._esp_to_grid_filter = None
    self._esp_probe_filter = None
    self._esp_surface_filter = None
    self._bound_vtk_color_source = None
    self._esp_last_probed_mtime = None
    self._esp_3d_grid_cache = OrderedDict()
    self._esp_3d_grid_mtime = None
    self._ext_color_data = None
    self._prev_color_source = 'none'
    self._esp_auto_range = (-0.05, 0.05)
    self._esp_active_range = (-0.05, 0.05)
    self._esp_actual_sign = 0
    self._esp_custom_range = False
    self.esp_lut = None
    self.esp_bar_lut = None
    self.esp_bar = None
    self._phase_surface_filter = None
    self._complex_volume_data = None
    self._complex_phase = None
    self._active_complex_comp = None
    self._sign_combo_is_complex = False
    self._saved_real_sign_idx = 2
    self._saved_complex_sign_idx = 0
    self._remember_re_im_choice = None
    self.phase_lut = None
    self.imag_lut = None
    self.rot_lut = None

  def init_properties(self):
    self.otherfile = None
    self.orbitals = None
    self.orbital = None
    self.MO = None
    self.notes = None
    self.surface = None
    self.nodes = None
    self.mol = None
    self.mol_nb = None
    self.names = None
    self.box = None
    self.dipole = None
    self._current_dipole = None
    self._dipole_pref = 'none'
    self.axes = None
    self.haveBasis = False
    self.haveInpOrb = False
    self.transform = np.eye(4).flatten().tolist()
    self.bgcolorbytype = True
    self.isovalue = 0.05
    self.opacity = 1.0
    self.gridPoints = 30

    self.type_setEnabled(False)
    self.espMapGroup.setEnabled(False)
    self.condGroup.setEnabled(False)
    self._comp_filter_text = ''
    self._comp_filter_min_pct = 20
    self._comp_filter_error = None
    self._show_lowdin = False
    self.lowdinBox.setChecked(False)
    self.listDock.lowdinBox.setChecked(False)
    self.filterGroup.setEnabled(False)
    self._refresh_color_source_combo(select_mode='none')
    self._set_active_esp_range(-0.05, 0.05, update_boxes=True, rebuild_lut=False)
    self.surfaceBox.setChecked(True)
    self.surfaceBox.setEnabled(False)
    self.nodesBox.setChecked(False)
    self.nodesBox.setEnabled(False)
    self.namesBox.setChecked(False)
    self.dipoleButton.blockSignals(True)
    self.dipoleButton.setCurrentIndex(0)
    self.dipoleButton.blockSignals(False)
    self.dipoleGroup.setEnabled(False)
    self.boxBox.setChecked(False)

    self.interrupt = MutableBool()
    self.num_laplacian = bool(os.environ.get('PEGAMOID_NUMERICAL_LAPLACIAN', ''))
    self.use_scratch = True
    self.scratchsize = {'max':parse_size(os.environ.get('PEGAMOID_MAXSCRATCH')), 'rec':None}
    if (self.scratchsize['max'] is None):
      self.scratchsize['max'] = parse_size('1GiB')
    self.compute_backend = normalize_backend_name(os.environ.get('PEGAMOID_BACKEND', 'auto'))
    self.compute_threads = default_threads()
    set_compute_options(self.compute_backend, self.compute_threads, scratch_dir=self._tmpdir)

  def init_UI(self):
    uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'MainWindow.ui'), self)
    self.setObjectName('PegamoidMainWindow')
    self.setWindowRole('main')
    self.setCentralWidget(self.frame)

    self.icon = QPixmap(os.path.join(os.path.dirname(__file__), 'images', 'icon.png'))
    self.icon = QIcon(self.icon)
    self.qApp = QApplication.instance()
    self.qApp.setWindowIcon(self.icon)
    self.setWindowIcon(self.icon)
    self.setWindowFlags(self.windowFlags() | Qt.WindowContextHelpButtonHint)

    self._sign_combo_is_complex = None
    self._set_sign_combo_mode(False)
    self.moleculeButton.setCurrentIndex(0)

    self.boxSizeBox.setButton('⇔')
    self.boxSizeBox.button.setToolTip('Fit the box size to the molecule')
    self.boxSizeBox.button.setWhatsThis('Set an automatic box size to fit the molecule, considering the current transformation and some extra spacing.')

    self.filterBox.setButton(u'×')
    self.filterBox.button.setToolTip('Clear orbital composition filter')
    self.filterBox.button.setWhatsThis('Clear the Löwdin composition filter text and show all orbitals.')

    try:
      self.espSourceButton.view().setTextElideMode(Qt.ElideRight)
    except Exception:
      pass
    self._refresh_color_source_combo(select_mode='none')
    self.modeStack.setCurrentWidget(self.emptyModePage)
    self.gridStack.setCurrentWidget(self.boxGridPage)

    if os.environ.get('PEGAMOID_DISABLE_OPACITY', None):
      self.opacitySlider.setToolTip('Set opacity of the isosurfaces (disabled)')

    self.typeButtonGroup.setId(self.frozenButton, 1)
    self.typeButtonGroup.setId(self.inactiveButton, 2)
    self.typeButtonGroup.setId(self.RAS1Button, 3)
    self.typeButtonGroup.setId(self.RAS2Button, 4)
    self.typeButtonGroup.setId(self.RAS3Button, 5)
    self.typeButtonGroup.setId(self.secondaryButton, 6)
    self.typeButtonGroup.setId(self.deletedButton, 7)

    self.optionsDock.setObjectName('Options')
    self.optionsDock.setTitleBarWidget(self.optionsTitleBar)
    self.optionsDock.setWidget(self.optionsBody)
    self.optionsDock.collapse_list = [self.optionsBody]
    fm_root = self.rootLabel.fontMetrics()
    self.rootLabel.setMinimumWidth(max(fm_root.boundingRect(t).width() for t in ('Root:', 'Basis:', 'State:')) + 4)

    self.listDock = ListDock(self)
    self.listDock.setObjectName('List')
    self.listDock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
    self.addDockWidget(Qt.RightDockWidgetArea, self.listDock)
    self.listDock.hide()
    self.listDock.setWhatsThis('This is a detachable window that shows all orbitals in the file. For each orbital you can add a custom note and specify whether it should be included in the electron and spin density. The notes are saved in HDF5 format.<br>Key: <b>Ctrl+L</b>')

    self.transformDock = TransformDock(self)
    self.transformDock.setObjectName('Transform')
    self.addDockWidget(Qt.RightDockWidgetArea, self.transformDock)
    self.transformDock.hide()
    self.transformDock.setWhatsThis('This is a detachable window that allows setting a transformation (rotation, scaling, shearing, translation) for the grid box. This is only possible if the current file is not a precomputed grid. The transformation affects the display and any grid saved in the cube format.')

    self.textureDock = TextureDock(self)
    self.textureDock.setObjectName('Texture')
    self.addDockWidget(Qt.RightDockWidgetArea, self.textureDock)
    self.textureDock.hide()
    self.textureDock.setWhatsThis('This is a detachable window that allows modifying the color and texture/shading properties for the isosurfaces.')
    self._restored_state = False
    self._default_float_docks = {self.transformDock, self.textureDock}

    self.screenshot = None
    self.keymess = None
    self.fileInfoDialog = None
    self.mosaicWindow = None
    self.qtaimWindow = None
    self.omegaWindow = None
    self.volumeWindow = None

    self.cancelButton = QPushButton('Cancel')
    self.cancelButton.setEnabled(False)
    self.cancelButton.hide()
    self.cancelButton.setToolTip('Interrupt current calculation')
    self.cancelButton.setWhatsThis('Interrupt the current calculation as soon as possible, the display window will show the partial result in pink.<br>Key: <b>Esc</b>')
    self.cancelButton.setShortcut('Esc')
    self.filenameLabel.setMinimumWidth(0)
    self.filenameLabel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    self._full_display_path = ''
    self._full_display_title = ''
    self.statusLabel = QLabel()
    self.statusLabel.setMinimumWidth(0)
    self.statusLabel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    self.statusBar().addWidget(self.statusLabel, 1)
    self.statusBar().addPermanentWidget(self.cancelButton)
    self.statusBar().setStyleSheet('QStatusBar::item{border:0};')
    self.statusLabel.setText('Ready.')

    # platform-standard shortcuts & non-button shortcuts
    self.loadAction.setShortcut(QKeySequence(QKeySequence.Open)) # Ctrl+O
    self.clearAction.setShortcut(QKeySequence(QKeySequence.Close)) # Ctrl+W
    self.quitAction.setShortcut(QKeySequence(QKeySequence.Quit)) # Ctrl+Q
    self.keysAction.setShortcut(QKeySequence(QKeySequence.HelpContents)) # F1
    self.widgetHelpAction.setShortcuts([QKeySequence('Ctrl+Shift+W'), QKeySequence('Shift+F1')])
    self.addAction(self.fitBoxAction)

    self.prevDensShortcut = QShortcut(QKeySequence('Alt+PgUp'), self)
    self.prevDensShortcut.activated.connect(self.prev_dens)
    self.nextDensShortcut = QShortcut(QKeySequence('Alt+PgDown'), self)
    self.nextDensShortcut.activated.connect(self.next_dens)
    self.prevRootShortcut = QShortcut(QKeySequence('Shift+PgUp'), self)
    self.prevRootShortcut.activated.connect(self.prev_root)
    self.nextRootShortcut = QShortcut(QKeySequence('Shift+PgDown'), self)
    self.nextRootShortcut.activated.connect(self.next_root)
    self.nextMoleculeShortcut = QShortcut(QKeySequence('Ctrl+A'), self)
    self.nextMoleculeShortcut.activated.connect(self.next_molecule)
    self.nextDipoleShortcut = QShortcut(QKeySequence('Ctrl+D'), self)
    self.nextDipoleShortcut.activated.connect(self.next_dipole)
    self.prevIrrepShortcut = QShortcut(QKeySequence('Ctrl+PgUp'), self)
    self.prevIrrepShortcut.activated.connect(self.prev_irrep)
    self.nextIrrepShortcut = QShortcut(QKeySequence('Ctrl+PgDown'), self)
    self.nextIrrepShortcut.activated.connect(self.next_irrep)
    self.prevOrbitalShortcut = QShortcut(QKeySequence('PgUp'), self)
    self.prevOrbitalShortcut.activated.connect(self.prev_orbital)
    self.nextOrbitalShortcut = QShortcut(QKeySequence('PgDown'), self)
    self.nextOrbitalShortcut.activated.connect(self.next_orbital)
    self.alphaShortcut = QShortcut(QKeySequence('A'), self)
    self.alphaShortcut.activated.connect(self.select_alpha)
    self.betaShortcut = QShortcut(QKeySequence('B'), self)
    self.betaShortcut.activated.connect(self.select_beta)
    self.naturalShortcut = QShortcut(QKeySequence('E'), self)
    self.naturalShortcut.activated.connect(self.select_natural)
    self.increaseIsovalueShortcut = QShortcut(QKeySequence('+'), self)
    self.increaseIsovalueShortcut.activated.connect(self.increase_isovalue)
    self.decreaseIsovalueShortcut = QShortcut(QKeySequence('-'), self)
    self.decreaseIsovalueShortcut.activated.connect(self.decrease_isovalue)
    self.increaseMoreIsovalueShortcut = QShortcut(QKeySequence('Shift++'), self)
    self.increaseMoreIsovalueShortcut.activated.connect(partial(self.increase_isovalue, True))
    self.decreaseMoreIsovalueShortcut = QShortcut(QKeySequence('Shift+-'), self)
    self.decreaseMoreIsovalueShortcut.activated.connect(partial(self.decrease_isovalue, True))
    self.increaseOpacityShortcut = QShortcut(QKeySequence('O'), self)
    self.increaseOpacityShortcut.activated.connect(self.increase_opacity)
    self.decreaseOpacityShortcut = QShortcut(QKeySequence('T'), self)
    self.decreaseOpacityShortcut.activated.connect(self.decrease_opacity)
    self.increaseMoreOpacityShortcut = QShortcut(QKeySequence('Shift+O'), self)
    self.increaseMoreOpacityShortcut.activated.connect(partial(self.increase_opacity, True))
    self.decreaseMoreOpacityShortcut = QShortcut(QKeySequence('Shift+T'), self)
    self.decreaseMoreOpacityShortcut.activated.connect(partial(self.decrease_opacity, True))
    self.prevSignShortcut = QShortcut(QKeySequence('Ctrl+Shift+PgUp'), self)
    self.prevSignShortcut.activated.connect(self.prev_sign)
    self.nextSignShortcut = QShortcut(QKeySequence('Ctrl+Shift+PgDown'), self)
    self.nextSignShortcut.activated.connect(self.next_sign)

    # signals
    self.qApp.aboutToQuit.connect(self.deltmp)
    self.loadAction.triggered.connect(self.load_file)
    self.fileInfoAction.triggered.connect(self.show_file_info)
    self.refresh_save_menu()
    self.screenshotAction.triggered.connect(self.show_screenshot)
    self.overwriteAction.triggered.connect(self.overwrite)
    self.clearAction.triggered.connect(self.clear)
    self.setScratchAction.triggered.connect(self.config_scratch)
    self.setComputeAction.triggered.connect(self.config_compute)
    self.quitAction.triggered.connect(self.close)
    self.keysAction.triggered.connect(self.show_keys)
    self.widgetHelpAction.triggered.connect(QWhatsThis.enterWhatsThisMode)
    self.aboutAction.triggered.connect(self.show_about)
    self.orthographicAction.triggered.connect(self.orthographic)
    self.fitViewAction.triggered.connect(self.reset_camera)
    self.resetCameraAction.triggered.connect(partial(self.reset_camera, True))
    self.copyCameraAction.triggered.connect(self.copy_camera)
    self.pasteCameraAction.triggered.connect(self.paste_camera)
    self.copyGridAction.triggered.connect(self.copy_grid)
    self.pasteGridAction.triggered.connect(self.paste_grid)
    self.LightsAction.triggered.connect(self.config_lights)
    self.hideMMAction.triggered.connect(self.toggleMM)
    self.BGColorAction.triggered.connect(self.config_bgcolor)
    self.antialiasAction.triggered.connect(self.toggleAA)
    self.axisWidgetAction.triggered.connect(self.toggle_axis_widget)
    self.viewMenu.addSeparator()
    self.volumeAction = QAction('Volume rendering (test)...', self)
    self.volumeAction.setShortcut(QKeySequence('Shift+V'))
    self.volumeAction.setToolTip('Open experimental 3D volume rendering window to test transfer functions and shading')
    self.volumeAction.triggered.connect(self.show_volume_window)
    self.viewMenu.addAction(self.volumeAction)
    self.fileButton.clicked.connect(self.load_file)
    self.collapseButton.toggled.connect(self.collapse_options)
    self.densityTypeButton.currentIndexChanged.connect(self.densityTypeButton_changed)
    self.rootButton.currentIndexChanged.connect(self.rootButton_changed)
    self.irrepButton.currentIndexChanged.connect(self.irrepButton_changed)
    self.orbitalButton.currentIndexChanged.connect(self.orbitalButton_changed)
    self.spinButton.currentIndexChanged.connect(self.spinButton_changed)
    self.sortedBox.stateChanged.connect(self.populate_orbitals)
    self.lowdinBox.toggled.connect(self.set_show_lowdin)
    self.filterBox.editingFinished.connect(self.on_comp_filter_edited)
    self.filterBox.button.clicked.connect(self.clear_comp_filter)
    self.filterMinSpin.valueChanged.connect(self.on_comp_filter_min_changed)
    self.listButton.clicked.connect(self.show_list)
    self.mosaicButton.clicked.connect(self.show_mosaic)
    self.qtaimButton.clicked.connect(self.show_qtaim)
    self.omegaButton.clicked.connect(self.show_omega)
    self.typeButtonGroup.buttonClicked.connect(self.typeButtonGroup_changed)
    self.resetButton.clicked.connect(self.reset_type)
    self.espSourceButton.currentIndexChanged.connect(self.on_esp_source_changed)
    self.espPaletteButton.currentIndexChanged.connect(self.on_esp_palette_changed)
    self.espInvertBox.toggled.connect(self.on_esp_palette_changed)
    self.espMinBox.editingFinished.connect(self.on_esp_range_edited)
    self.espMaxBox.editingFinished.connect(self.on_esp_range_edited)
    self.espAutoBox.toggled.connect(self.on_esp_auto_toggled)
    self.espBarBox.toggled.connect(self.on_esp_bar_toggled)
    self.condAtomsBox.editingFinished.connect(self.on_cond_atoms_edited)
    self.condInvertButton.clicked.connect(self.on_cond_atoms_invert)
    self.condClearButton.clicked.connect(self.on_cond_atoms_clear)
    self.isovalueSlider.valueChanged.connect(self.isovalueSlider_changed)
    self.isovalueBox.textChanged.connect(partial(self.isovalueBox_changed, False))
    self.isovalueBox.editingFinished.connect(partial(self.isovalueBox_changed, True))
    self.opacitySlider.valueChanged.connect(self.opacitySlider_changed)
    self.opacityBox.textChanged.connect(partial(self.opacityBox_changed, False))
    self.opacityBox.editingFinished.connect(partial(self.opacityBox_changed, True))
    self.textureButton.clicked.connect(self.show_texture)
    self.surfaceBox.stateChanged.connect(self.toggle_surface)
    self.signButton.currentIndexChanged.connect(self.sign_changed)
    self.nodesBox.stateChanged.connect(self.toggle_nodes)
    self.moleculeButton.currentIndexChanged.connect(self.molecule_changed)
    self.namesBox.stateChanged.connect(self.toggle_names)
    self.dipoleButton.currentIndexChanged.connect(self.on_dipole_changed)
    self.boxBox.stateChanged.connect(self.toggle_box)
    self.boxSizeBox.editingFinished.connect(self.boxSizeBox_changed)
    self.boxSizeBox.button.clicked.connect(self.reset_box)
    self.transformButton.clicked.connect(self.edit_transform)
    self.gridPointsBox.editingFinished.connect(self.gridPointsBox_changed)
    self.cellsABox.valueChanged.connect(self._on_cells_spin_changed)
    self.cellsBBox.valueChanged.connect(self._on_cells_spin_changed)
    self.cellsCBox.valueChanged.connect(self._on_cells_spin_changed)
    self.cellsResetButton.clicked.connect(self.reset_cells)
    self.cellShiftASlider.valueChanged.connect(self._on_cell_shift_slider_changed)
    self.cellShiftBSlider.valueChanged.connect(self._on_cell_shift_slider_changed)
    self.cellShiftCSlider.valueChanged.connect(self._on_cell_shift_slider_changed)
    self.cellShiftASlider.sliderReleased.connect(self._on_cell_shift_slider_released)
    self.cellShiftBSlider.sliderReleased.connect(self._on_cell_shift_slider_released)
    self.cellShiftCSlider.sliderReleased.connect(self._on_cell_shift_slider_released)
    self.cancelButton.clicked.connect(self.cancel)

    self.fitBoxAction.triggered.connect(partial(self.new_box, True))

    for cb in self.findChildren(QComboBox):
      if (not cb.isEditable()):
        cb.installEventFilter(self)

  def _setup_tab_order(self):
    order = [
      self.vtkWidget,
      self.fileButton, self.collapseButton,
      self.densityTypeButton, self.rootButton,
      self.omegaButton, self.qtaimButton, self.mosaicButton, self.listButton,
      self.irrepButton, self.orbitalButton, self.spinButton, self.sortedBox,
      self.lowdinBox, self.filterBox, self.filterMinSpin,
      self.moleculeButton, self.namesBox, self.dipoleButton,
      self.frozenButton, self.inactiveButton, self.RAS1Button, self.RAS2Button,
      self.RAS3Button, self.secondaryButton, self.deletedButton, self.resetButton,
      self.espSourceButton, self.espPaletteButton, self.espInvertBox,
      self.espMinBox, self.espMaxBox, self.espAutoBox, self.espBarBox,
      self.condAtomsBox, self.condInvertButton, self.condClearButton,
      self.isovalueSlider, self.isovalueBox,
      self.opacitySlider, self.opacityBox, self.textureButton,
      self.surfaceBox, self.signButton, self.nodesBox, self.boxBox,
      self.boxSizeBox, self.transformButton, self.gridPointsBox,
      self.cellsABox, self.cellsBBox, self.cellsCBox,
      self.cellShiftASlider, self.cellShiftBSlider, self.cellShiftCSlider,
      self.cellsResetButton,
    ]
    if (self.listDock.window() is self):
      order.extend([
        self.listDock.lowdinBox, self.listDock.filterBox, self.listDock.filterMinSpin,
        self.listDock.allButton, self.listDock.activeButton,
        self.listDock.filteredButton, self.listDock.noneButton,
      ])
    order.append(self.cancelButton)
    set_tab_order(order)

  def eventFilter(self, obj, event):
    if isinstance(obj, QComboBox) and (not obj.isEditable()):
      etype = event.type()
      if (etype == QEvent.Wheel) and (obj is self.moleculeButton) and (self._qtaim_mol_data is None):
        if obj.isEnabled() and (not obj.view().isVisible()):
          dy = 0
          if hasattr(event, 'angleDelta'):
            dy = event.angleDelta().y()
            if (dy == 0) and hasattr(event, 'pixelDelta'):
              dy = event.pixelDelta().y()
          elif hasattr(event, 'delta'):
            dy = event.delta()
          if (dy != 0):
            self._step_molecule(-1 if (dy > 0) else 1, wrap=False)
            event.accept()
            return True
      elif (etype == QEvent.KeyPress) and (not obj.view().isVisible()):
        key = event.key()
        mods = event.modifiers()
        no_cmd_mod = not bool(mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier))
        if (obj is self.moleculeButton) and (self._qtaim_mol_data is None) and no_cmd_mod:
          if key in (Qt.Key_Up, Qt.Key_PageUp):
            self._step_molecule(-1, wrap=False)
            event.accept()
            return True
          if key in (Qt.Key_Down, Qt.Key_PageDown):
            self._step_molecule(1, wrap=False)
            event.accept()
            return True
        if no_cmd_mod and event.text() and (key not in (
          Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape, Qt.Key_Tab, Qt.Key_Backtab,
        )):
          event.ignore()
          return True
    return super().eventFilter(obj, event)

  def init_VTK(self):
    framelayout = QVBoxLayout()
    try:
      self.vtkWidget = SimpleVTK(self.frame, stereo=1)
    except TypeError:
      self.vtkWidget = SimpleVTK(self.frame, Qt.WindowFlags(), stereo=1)
    self.vtkWidget.setWhatsThis('Render window where the orbitals are displayed. Click on an atom to toggle its name label (or to select/deselect reference atoms when viewing a conditional hole or particle density); click and drag with the primary (left) mouse button to rotate; use the secondary (right) button, the wheel, or Ctrl+Shift+primary to zoom; the tertiary (middle) button or Shift+primary to translate; Ctrl+primary to rotate in the screen plane.')
    framelayout.addWidget(self.vtkWidget)
    framelayout.setContentsMargins(0, 0, 0, 0)
    self.frame.setLayout(framelayout)

    rw = self.vtkWidget.GetRenderWindow()
    rw.SetAlphaBitPlanes(1)
    rw.SetMultiSamples(0)
    self.ren = vtk.vtkRenderer()
    self.ren.UseDepthPeelingOn()
    if hasattr(self.ren, 'UseDepthPeelingForVolumesOn'):
      self.ren.UseDepthPeelingForVolumesOn()
    self.ren.SetMaximumNumberOfPeels(20)
    rw.AddRenderer(self.ren)
    self.iren = self.vtkWidget.GetRenderWindow().GetInteractor()
    style = vtk.vtkInteractorStyleTrackballCamera()
    style.AddObserver(vtk.vtkCommand.LeftButtonPressEvent, self.left_button_press)
    style.AddObserver(vtk.vtkCommand.LeftButtonReleaseEvent, self.left_button_release)
    self.iren.SetInteractorStyle(style)
    self.vtkWidget.Initialize()
    rw.AddObserver(vtk.vtkCommand.StartEvent, self._sync_esp_bar_position)
    rw.AddObserver(vtk.vtkCommand.EndEvent, self.sync_mosaic_camera)
    self._refract_ctrl = SceneRefractionController(self.ren, self._get_refraction_state)

    self.axisWidget = make_axis_orientation_widget(self.ren, self.iren)

    td = self.textureDock
    self.lut = make_sign_lut(td.negcolor, td.zerocolor, td.poscolor)
    self.imag_lut = make_sign_lut(td.negicolor, td.zerocolor, td.posicolor)
    # Flat two-color table for complex fields with a common phase factor
    self.rot_lut = vtk.vtkLookupTable()

    self.phase_lut = vtk.vtkLookupTable()
    self.phase_lut.SetNanColor(1, 1, 1, 1)
    self._rebuild_phase_lut()

    # lighting
    set_renderer_lights(self.ren, make_lights())

    # fonts
    self.sansFont, self.sansBoldFont, self.monoFont = _resolve_droid_fonts()

    # continuous lookup table & legend for ESP / external grid surface mapping
    self.esp_lut = vtk.vtkLookupTable()
    self.esp_lut.SetNumberOfTableValues(256)
    self.esp_lut.SetNanColor(0.5, 0.5, 0.5, 1.0)
    self.esp_bar_lut = vtk.vtkLookupTable()
    self.esp_bar_lut.SetNumberOfTableValues(256)
    self.esp_bar_lut.SetNanColor(0.5, 0.5, 0.5, 1.0)
    self._rebuild_esp_lut()

    self.esp_bar = make_scalar_bar_actor(self.esp_bar_lut, 'ESP (a.u.)', bold_font=self.sansBoldFont)
    self._sync_esp_bar_position()
    self.esp_bar.VisibilityOff()
    self.ren.AddViewProp(self.esp_bar)

  def deltmp(self):
    try:
      if self.__dict__.get('_tmpdir_cleaned', True):
        return
      self.__dict__['_tmpdir_cleaned'] = True
      self._close_memmap('_cache_file')
      self._close_memmap('_mo_cache')
      self._close_memmap('_dens_cache')
      tmpdir = self.__dict__.get('_tmpdir', None)
      if tmpdir and os.path.isdir(tmpdir):
        rmtree(tmpdir, ignore_errors=True)
    except Exception:
      pass

  #========= properties

  @property
  def ready(self):
    return self._ready

  @ready.setter
  def ready(self, value):
    self._ready = value

  @property
  def filename(self):
    return self._filename

  @filename.setter
  def filename(self, value):
    old = self._filename
    self._filename = value
    self._filename_changed(value, old)

  def _filename_changed(self, new, old):
    if (new is None):
      self._full_display_path = ''
      self._full_display_title = ''
      self._update_filename_label()
      return
    self.load_files([new], explicit_multi=False, from_dialog=False)

  @property
  def isGrid(self):
    return isinstance(self.orbitals, Grid)

  @property
  def isPeriodicGrid(self):
    return bool(self.isGrid and getattr(self.orbitals, 'is_periodic', False))

  @property
  def cell_counts(self):
    return self._cell_counts if self.isPeriodicGrid else (1, 1, 1)

  def _remove_actor_list(self, attr_name):
    lst = getattr(self, attr_name, None)
    if lst:
      ren = getattr(self, 'ren', None)
      if (ren is not None):
        for act in lst:
          ren.RemoveActor(act)
    setattr(self, attr_name, [])

  def _update_periodic_ui_state(self):
    if (not hasattr(self, 'cellsGroup')):
      return
    if self.isPeriodicGrid:
      pbc = self.orbitals.pbc
      self.gridStack.setCurrentWidget(self.cellsPage)
      if hasattr(self, 'transformDock') and self.transformDock.isVisible():
        self.transformDock.hide()
      self.cellsABox.blockSignals(True)
      self.cellsBBox.blockSignals(True)
      self.cellsCBox.blockSignals(True)
      self.cellsABox.setValue(int(self._cell_counts[0]))
      self.cellsBBox.setValue(int(self._cell_counts[1]))
      self.cellsCBox.setValue(int(self._cell_counts[2]))
      self.cellsABox.setEnabled(bool(pbc[0]))
      self.cellsBBox.setEnabled(bool(pbc[1]))
      self.cellsCBox.setEnabled(bool(pbc[2]))
      self.cellsABox.blockSignals(False)
      self.cellsBBox.blockSignals(False)
      self.cellsCBox.blockSignals(False)
      bounds = self.orbitals.shift_step_bounds()
      steps = self.orbitals.cell_shift_steps
      fracs = self.orbitals.cell_shift
      ushape = self.orbitals.unique_shape
      for idx_d, (ax_name, lbl_w, sld) in enumerate((
        ('a', self.cellShiftALabel, self.cellShiftASlider),
        ('b', self.cellShiftBLabel, self.cellShiftBSlider),
        ('c', self.cellShiftCLabel, self.cellShiftCSlider),
      )):
        en = bool(pbc[idx_d])
        lo, hi = bounds[idx_d]
        sld.blockSignals(True)
        sld.setMinimum(int(lo))
        sld.setMaximum(int(hi))
        sld.setSingleStep(1)
        sld.setPageStep(max(1, int(ushape[idx_d]) // 10) if en else 1)
        sld.setValue(int(steps[idx_d]) if en else 0)
        sld.setEnabled(en)
        val_f = float(fracs[idx_d]) if en else 0.0
        if (abs(val_f) < 5.0e-5):
          val_f = 0.0
        fmt_v = '0.000' if (val_f == 0.0) else '{0:+.3f}'.format(val_f)
        sld.setToolTip('Shift unit cell along lattice vector {0} ({1})'.format(ax_name, fmt_v))
        sld.blockSignals(False)
        lbl_w.setEnabled(en)
      self.cellsResetButton.setEnabled((self._cell_counts != (1, 1, 1)) or (steps != (0, 0, 0)))
      self.cellsGroup.setEnabled(True)
    else:
      self.gridStack.setCurrentWidget(self.boxGridPage)

  def _on_cells_spin_changed(self, _val=None):
    if (not self.isPeriodicGrid):
      return
    self.set_cell_counts((
      int(self.cellsABox.value()),
      int(self.cellsBBox.value()),
      int(self.cellsCBox.value()),
    ))

  def reset_cells(self):
    will_change_cells = self.isPeriodicGrid and (self._cell_counts != (1, 1, 1))
    self.set_cell_shift(steps=(0, 0, 0), is_dragging=will_change_cells)
    self.set_cell_counts((1, 1, 1))
    if will_change_cells and (self.qtaimWindow is not None) and hasattr(self.qtaimWindow, 'finalize_periodic_shift'):
      self.qtaimWindow.finalize_periodic_shift()

  def set_cell_counts(self, counts, fit_view=True, sync_qtaim=True):
    if (not self.isPeriodicGrid):
      self._cell_counts = (1, 1, 1)
      self._update_periodic_ui_state()
      return
    pbc = self.orbitals.pbc
    norm_counts = (
      max(1, min(9, int(counts[0]))) if pbc[0] else 1,
      max(1, min(9, int(counts[1]))) if pbc[1] else 1,
      max(1, min(9, int(counts[2]))) if pbc[2] else 1,
    )
    changed = (norm_counts != self._cell_counts)
    self._cell_counts = norm_counts
    self._update_periodic_ui_state()
    if (not changed):
      return
    default_lbl = (self.namesBox.checkState() == Qt.Checked)
    n_at = len(self.orbitals.centers)
    cells, _ = self.orbitals.cell_translations(self._cell_counts)
    for c_key in cells:
      if (c_key not in self._cell_atom_names) or (len(self._cell_atom_names[c_key]) != n_at):
        if (c_key == (0, 0, 0)) and (len(self._show_names) == n_at):
          self._cell_atom_names[c_key] = list(self._show_names)
        else:
          self._cell_atom_names[c_key] = [default_lbl] * n_at
    if (self._qtaim_mol_data is not None):
      nna_base = self._qtaim_mol_data.get('nna_show') or {}
      for attr in (self._qtaim_mol_data.get('attractors') or []):
        if (attr['type'] == 'NNA'):
          cid = int(attr['cp_idx'])
          for c_key in cells:
            if ((c_key, cid) not in self._cell_nna_names):
              if (c_key == (0, 0, 0)) and (cid in nna_base):
                self._cell_nna_names[(c_key, cid)] = bool(nna_base[cid])
              else:
                self._cell_nna_names[(c_key, cid)] = default_lbl
    self._rebuild_periodic_clones()
    if self.is_esp_colors_active() and (not self._is_color_source_cell_periodic()):
      self._esp_last_probed_mtime = None
      self._sync_vtk_probed_surface()
    self.update_names()
    if (self.orbitals is not None) and (self.MO is not None):
      self.set_panel()
    if fit_view and self.ready:
      if (self.box is not None):
        v = self.box.GetVisibility()
        set_actor_group_visibility(self.box, self._box_clones, True)
        self.reset_camera(False)
        set_actor_group_visibility(self.box, self._box_clones, v)
      else:
        self.reset_camera(False)
    else:
      self.vtk_update()
    if (self.mosaicWindow is not None):
      self.mosaicWindow.clear_cache()
      if self.mosaicWindow.isVisible():
        self.mosaicWindow.sync()
    if sync_qtaim and (self.qtaimWindow is not None) and hasattr(self.qtaimWindow, 'set_cell_counts'):
      self.qtaimWindow.set_cell_counts(self._cell_counts, fit_view=True, sync_main=False)
    if (self.volumeWindow is not None) and self.volumeWindow.isVisible():
      self.volumeWindow.sync_from_main()

  @property
  def cell_shift(self):
    return self.orbitals.cell_shift if self.isPeriodicGrid else (0.0, 0.0, 0.0)

  def _is_any_cell_shift_slider_down(self):
    if (not hasattr(self, 'cellShiftASlider')):
      return False
    return (
      self.cellShiftASlider.isSliderDown()
      or self.cellShiftBSlider.isSliderDown()
      or self.cellShiftCSlider.isSliderDown()
    )

  def _on_cell_shift_slider_changed(self, _val=None):
    if (not self.isPeriodicGrid):
      return
    self.set_cell_shift(
      steps=(
        int(self.cellShiftASlider.value()),
        int(self.cellShiftBSlider.value()),
        int(self.cellShiftCSlider.value()),
      ),
      is_dragging=self._is_any_cell_shift_slider_down(),
    )

  def _on_cell_shift_slider_released(self):
    if (not self.isPeriodicGrid):
      return
    if (self.mosaicWindow is not None):
      self.mosaicWindow.clear_cache()
      if self.mosaicWindow.isVisible():
        self.mosaicWindow.sync()
    if (self.qtaimWindow is not None) and hasattr(self.qtaimWindow, 'finalize_periodic_shift'):
      self.qtaimWindow.finalize_periodic_shift()
    if (self.volumeWindow is not None) and self.volumeWindow.isVisible():
      self.volumeWindow.sync_from_main()

  def reset_cell_shift(self):
    self.set_cell_shift(steps=(0, 0, 0), is_dragging=False)

  def set_cell_shift(self, shift=None, steps=None, sync_qtaim=True, is_dragging=False):
    if (not self.isPeriodicGrid):
      self._update_periodic_ui_state()
      return
    if (self._computeVolumeThread is not None) and self._computeVolumeThread.isRunning():
      self._computeVolumeThread.wait()
    old_origin = self.orbitals.origin.copy()
    old_steps = tuple(self.orbitals.cell_shift_steps)
    changed = self.orbitals.set_cell_shift(shift=shift, steps=steps)
    self._update_periodic_ui_state()
    if (not changed):
      return
    new_steps = tuple(self.orbitals.cell_shift_steps)
    delta_r = self.orbitals.origin - old_origin

    if (self.xyz is not None):
      tr = self.xyz.GetTransform()
      tr.SetMatrix(self.orbitals.transform.flatten().tolist())
      self.xyz.Modified()
      self.xyz.Update()
      points = self.xyz.GetInput()
      raw_data = None
      if (self.orbital is not None):
        if (self.orbital <= _ESP_ORB_BASE):
          s_info = self._grid_esp_sources.get(self.orbital)
          if (s_info is not None):
            raw_data = self.orbitals.esp(s_info[0], include_nuc=s_info[3])
        elif (self.orbital >= 1):
          raw_data = self.orbitals.mo(self.orbital - 1)
      if isinstance(raw_data, np.ndarray):
        flat_raw = np.ascontiguousarray(raw_data.flatten('F'))
        is_cplx = bool(np.iscomplexobj(flat_raw) and np.any(np.abs(flat_raw.imag) > np.finfo(float).eps))
        if is_cplx:
          self._complex_volume_data = flat_raw
          self._complex_phase = common_phase(flat_raw)
        else:
          self._complex_volume_data = None
          self._complex_phase = None
          if np.iscomplexobj(flat_raw):
            flat_raw = np.ascontiguousarray(flat_raw.real, dtype=np.float64)
          else:
            flat_raw = np.ascontiguousarray(flat_raw, dtype=np.float64)
        self._apply_volume_scalars(points, flat_raw)
      if (self.axes is not None) and (self.box is not None):
        was_axes_vis = bool(self.axes.GetVisibility())
        self.build_axes()
        if (self.axes is not None):
          self.axes.SetVisibility(was_axes_vis)

    if (self.ren is not None) and (float(np.dot(delta_r, delta_r)) > 1.0e-24):
      cam = self.ren.GetActiveCamera()
      cam.SetFocalPoint(*(np.asarray(cam.GetFocalPoint(), dtype=np.float64) + delta_r))
      cam.SetPosition(*(np.asarray(cam.GetPosition(), dtype=np.float64) + delta_r))

    if (self.mol is not None) and (self.mol_nb is not None):
      self._atom_xyz = np.array([c['xyz'] for c in self.orbitals.centers])
      has_b_list = (
        self._atom_has_basis.tolist()
        if (self._atom_has_basis is not None)
        else [True] * len(self.orbitals.centers)
      )
      new_mol, new_mol_nb, self._mol_interbond_mappers = build_molecule_actors(
        self.orbitals.centers, has_b_list, pbc=self.orbitals.pbc, lattice=self.orbitals.lattice,
      )
      self.mol.GetMapper().SetInputData(new_mol.GetMapper().GetInput())
      self.mol_nb.GetMapper().SetInputData(new_mol_nb.GetMapper().GetInput())
      self._remove_actor_list('_mol_interbond_actors')
      if (self.ren is not None) and (self._cell_counts != (1, 1, 1)):
        rep = self.moleculeButton.currentIndex()
        bonds_vis = (rep in (0, 1)) and bool(self.mol.GetVisibility())
        self._mol_interbond_actors = clone_intercell_bond_actors(
          self._mol_interbond_mappers,
          self._cell_counts,
          self.orbitals.pbc,
          self.orbitals.lattice,
          base_property=self.mol.GetProperty(),
          visible=bonds_vis,
        )
        for act in self._mol_interbond_actors:
          self.ren.AddActor(act)

    if (self._qtaim_mol_data is not None):
      shifted_qtaim = _get_qtaim_mod().shift_qtaim_representation_data(self._qtaim_mol_data, self.orbitals)
      self.set_qtaim_representation(shifted_qtaim, preserve_by_cp_idx=True)

    if self.is_esp_colors_active():
      self._esp_last_probed_mtime = None
      self._vol_esp_sample_cache = None
      self._sync_vtk_probed_surface()

    if (getattr(self, 'textureDock', None) is not None) and self.textureDock.is_volume_mode:
      self._vol_clone_sig = None
      self.sync_volume_representation(render=False)

    self.update_names()

    if (self.mosaicWindow is not None):
      self.mosaicWindow.on_periodic_shift_changed(is_dragging=is_dragging)

    if sync_qtaim and (self.qtaimWindow is not None) and hasattr(self.qtaimWindow, 'on_periodic_shift_changed'):
      self.qtaimWindow.on_periodic_shift_changed(old_steps, new_steps, delta_r, is_dragging=is_dragging)
    if (not is_dragging) and (self.volumeWindow is not None) and self.volumeWindow.isVisible():
      self.volumeWindow.sync_from_main()

  def _is_color_source_cell_periodic(self):
    if (not self.isPeriodicGrid) or (self._cell_counts == (1, 1, 1)):
      return True
    mode = self._color_source_mode()
    if (mode == 'esp'):
      return True
    if (mode == 'ext') and (self._ext_color_data is not None):
      vtk_src = self._ext_color_data.get('vtk_source')
      if (vtk_src is None):
        return True
      pbc_ext = vtk_src.get('pbc') or (False, False, False)
      u_shape = vtk_src.get('unique_shape')
      tr = vtk_src.get('tr_to_grid')
      L_surf = self.orbitals.lattice
      if (not any(pbc_ext)) or (u_shape is None) or (tr is None) or (L_surf is None):
        return False
      mat = tr.GetMatrix()
      M = np.array([[mat.GetElement(r, c) for c in range(3)] for r in range(3)], dtype=np.float64)
      for d in range(3):
        if self.orbitals.pbc[d] and (self._cell_counts[d] > 1):
          du = np.dot(M, L_surf[:, d])
          for k in range(3):
            if pbc_ext[k]:
              ratio = du[k] / float(max(1, u_shape[k]))
              if (abs(ratio - round(ratio)) > 1.0e-3):
                return False
            elif (abs(du[k]) > 1.0e-3):
              return False
      return True
    return True

  def _rebuild_surface_clones(self):
    self._remove_actor_list('_surface_clones')
    self._surface_noncomm_pipes = []
    self._surface_clones_noncomm = False
    if (self.ren is None) or (self.surface is None) or (not self.isPeriodicGrid) or (self._cell_counts == (1, 1, 1)):
      return
    _, t_vecs = self.orbitals.cell_translations(self._cell_counts)
    if (not self.is_esp_colors_active()) or self._is_color_source_cell_periodic():
      self._surface_clones = clone_translated_actors(self.surface, t_vecs)
      for act in self._surface_clones:
        self.ren.AddActor(act)
      return
    vtk_src = self._resolve_active_vtk_color_source()
    if (vtk_src is None) or (self._surface_geom_port is None):
      self._surface_clones = clone_translated_actors(self.surface, t_vecs)
      for act in self._surface_clones:
        self.ren.AddActor(act)
      return
    self._surface_clones_noncomm = True
    base_prop = self.surface.GetProperty()
    sh_prop = self.surface.GetShaderProperty() if hasattr(self.surface, 'GetShaderProperty') else None
    vis = bool(self.surface.GetVisibility())
    for t_vec in t_vecs[1:]:
      cf = vtkPeriodicProbeCoordsFilter()
      cf.SetInputConnection(self._surface_geom_port)
      cf.configure(
        vtk_src['tr_to_grid'],
        pbc=vtk_src.get('pbc', (False, False, False)),
        unique_shape=vtk_src.get('unique_shape'),
        world_shift=t_vec,
      )
      pr = vtk.vtkProbeFilter()
      pr.PassPointArraysOn()
      try:
        pr.ComputeToleranceOff()
        pr.SetTolerance(1e-6)
      except AttributeError:
        pass
      pr.SetInputConnection(cf.GetOutputPort())
      try:
        pr.SetSourceData(vtk_src['img'])
      except AttributeError:
        pr.SetSource(vtk_src['img'])
      rf = vtkRestoreProbedGeometryFilter()
      rf.SetInputConnection(pr.GetOutputPort())
      act = vtk.vtkActor()
      cm = attach_aoi_shader_mapper(act, rf.GetOutputPort(), self.textureDock, self.esp_lut, shader_property=sh_prop)
      cm.SetScalarModeToUsePointFieldData()
      cm.SelectColorArray('ESP')
      cm.InterpolateScalarsBeforeMappingOn()
      cm.SetScalarVisibility(True)
      act.SetProperty(base_prop)
      act.SetPosition(float(t_vec[0]), float(t_vec[1]), float(t_vec[2]))
      act.SetVisibility(vis)
      self.ren.AddActor(act)
      self._surface_clones.append(act)
      self._surface_noncomm_pipes.append((cf, pr, rf))

  def _rebuild_periodic_clones(self):
    self._rebuild_surface_clones()
    self._vol_clone_sig = None
    if (getattr(self, 'textureDock', None) is not None) and self.textureDock.is_volume_mode:
      if (self.surface is not None):
        set_actor_group_visibility(self.surface, self._surface_clones, False)
      self.sync_volume_representation(render=False)
    self._remove_actor_list('_nodes_clones')
    self._remove_actor_list('_mol_clones')
    self._remove_actor_list('_mol_interbond_actors')
    self._remove_actor_list('_mol_nb_clones')
    self._remove_actor_list('_box_clones')
    self._remove_actor_list('_qtaim_mol_clones')
    if (self.ren is None) or (not self.isPeriodicGrid) or (self._cell_counts == (1, 1, 1)):
      return
    _, t_vecs = self.orbitals.cell_translations(self._cell_counts)
    if (self.nodes is not None):
      self._nodes_clones = clone_translated_actors(self.nodes, t_vecs)
      for act in self._nodes_clones:
        self.ren.AddActor(act)
    if (self.mol is not None):
      self._mol_clones = clone_translated_actors(self.mol, t_vecs)
      for act in self._mol_clones:
        self.ren.AddActor(act)
      rep = self.moleculeButton.currentIndex()
      bonds_vis = (rep in (0, 1)) and bool(self.mol.GetVisibility())
      self._mol_interbond_actors = clone_intercell_bond_actors(
        self._mol_interbond_mappers,
        self._cell_counts,
        self.orbitals.pbc,
        self.orbitals.lattice,
        base_property=self.mol.GetProperty(),
        visible=bonds_vis,
      )
      for act in self._mol_interbond_actors:
        self.ren.AddActor(act)
    if (self.mol_nb is not None):
      self._mol_nb_clones = clone_translated_actors(self.mol_nb, t_vecs)
      for act in self._mol_nb_clones:
        self.ren.AddActor(act)
    if (self.box is not None):
      self._box_clones = clone_translated_actors(self.box, t_vecs)
      for act in self._box_clones:
        self.ren.AddActor(act)
    if self._qtaim_mol_actors:
      for q_act in self._qtaim_mol_actors:
        q_clones = clone_translated_actors(q_act, t_vecs)
        for act in q_clones:
          self.ren.AddActor(act)
        self._qtaim_mol_clones.extend(q_clones)

  def is_ao_view(self):
    return (self.dens in ('AO', 'Löwdin AO'))

  def is_difference_density_mode(self):
    if self.isGrid:
      if (self.orbital is not None) and (self.orbital <= _ESP_ORB_BASE):
        info = self._grid_esp_sources.get(self.orbital)
        return bool(info[2]) if (info is not None) else False
      if (self.orbital is not None) and (self.orbital >= 1):
        info = self._grid_dens_map.get(self.orbital - 1)
        return bool(info[2]) if (info is not None) else False
      return False
    return (normalize_density_label(self.dens) == 'Difference') or ((self.dens == 'WFA') and ('_NDO' in self.rootButton.currentText()))

  def _orbital_item_text(self, orb_id=None):
    if (orb_id is None):
      orb_id = self.orbital
    if (orb_id is None) or (not hasattr(self, 'orbitalButton')):
      return ''
    if (self.orbitalButton.currentIndex() >= 0) and (self.orbitalButton.currentData() == orb_id):
      return str(self.orbitalButton.currentText())
    idx = self.orbitalButton.findData(orb_id)
    return str(self.orbitalButton.itemText(idx)) if (idx >= 0) else ''

  def is_conditional_density_mode(self):
    if self.isGrid or (self.orbitals is None) or (self.orbital is None):
      return False
    if (not self.orbitals.has_transition_phase()):
      return False
    return (self.orbital < 0) and (
      self._orbital_item_text(self.orbital) in ('Hole density', 'Particle density')
    )

  def _sync_cond_atoms_box(self):
    if hasattr(self, 'condAtomsBox'):
      fix_box(self.condAtomsBox, format_atom_selection(self._cond_atoms))

  def _remove_cond_highlight_actor(self):
    if (self._cond_highlight_actor is not None):
      if (getattr(self, 'ren', None) is not None):
        self.ren.RemoveActor(self._cond_highlight_actor)
      self._cond_highlight_actor = None
      self._cond_glyph_filter = None

  def _update_cond_highlight(self):
    if (
      (getattr(self, 'ren', None) is None)
      or (self.orbitals is None)
      or (self._atom_xyz is None)
      or (not self.is_conditional_density_mode())
      or (not self._cond_atoms)
    ):
      if (self._cond_highlight_actor is not None):
        self._cond_highlight_actor.VisibilityOff()
      return

    hide_mm = self.hideMMAction.isChecked()
    rep = self.moleculeButton.currentIndex()
    pts = vtk.vtkPoints()
    radii = vtk.vtkFloatArray()
    radii.SetName('radius')
    n_at = len(self.orbitals.centers)
    for idx in sorted(self._cond_atoms):
      if (idx < 0) or (idx >= n_at):
        continue
      if hide_mm and (self._atom_has_basis is not None) and (not bool(self._atom_has_basis[idx])):
        continue
      pts.InsertNextPoint(*self._atom_xyz[idx])
      if (rep == 0):
        r_base = max(float(self._atom_r_vdw[idx]), float(self._atom_r_nuc[idx]))
        r_halo = max(1.32 * r_base, 0.28)
      elif (rep == 1):
        r_halo = 0.26
      elif (rep == 2):
        r_halo = 0.30
      elif (rep == 3):
        r_halo = max(1.45 * float(self._atom_r_nuc[idx]), 0.24)
      else:
        r_halo = 0.24
      radii.InsertNextValue(float(r_halo))

    if (pts.GetNumberOfPoints() == 0):
      if (self._cond_highlight_actor is not None):
        self._cond_highlight_actor.VisibilityOff()
      return

    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.GetPointData().SetScalars(radii)

    if (self._cond_highlight_actor is None):
      sph = vtk.vtkSphereSource()
      sph.SetRadius(1.0)
      sph.SetThetaResolution(24)
      sph.SetPhiResolution(24)
      glyph = vtk.vtkGlyph3D()
      glyph.SetSourceConnection(sph.GetOutputPort())
      glyph.SetScaleModeToScaleByScalar()
      glyph.ScalingOn()
      glyph.SetInputData(pd)
      mapper = vtk.vtkPolyDataMapper()
      mapper.SetInputConnection(glyph.GetOutputPort())
      mapper.ScalarVisibilityOff()
      act = vtk.vtkActor()
      act.SetMapper(mapper)
      act.PickableOff()
      prop = act.GetProperty()
      prop.SetColor(1.0, 0.82, 0.15)
      prop.SetAmbient(0.45)
      prop.SetDiffuse(0.65)
      prop.SetSpecular(0.35)
      prop.SetSpecularPower(20.0)
      set_opacity_wrapper(act, 0.42)
      self._cond_glyph_filter = glyph
      self._cond_highlight_actor = act
      self.ren.AddActor(act)
    else:
      self._cond_glyph_filter.SetInputData(pd)
      self._cond_glyph_filter.Modified()
      self._cond_highlight_actor.VisibilityOn()

  def _apply_cond_atoms_change(self, new_atoms):
    new_set = set(int(i) for i in new_atoms if (self.orbitals is not None) and (0 <= int(i) < len(self.orbitals.centers)))
    self._sync_cond_atoms_box()
    if (new_set == self._cond_atoms):
      return
    self._cond_atoms = new_set
    self._sync_cond_atoms_box()
    self._update_cond_highlight()
    if ((not getattr(self, '_syncing_omega', False)) and (self.omegaWindow is not None) and self.omegaWindow.isVisible()):
      self.omegaWindow.sync_selection_from_main()
    if self.is_conditional_density_mode():
      self.build_surface()
    else:
      self.vtk_update()

  def _toggle_cond_atom(self, atom_idx):
    if (self.orbitals is None) or (atom_idx < 0) or (atom_idx >= len(self.orbitals.centers)):
      return
    if (self._atom_has_basis is not None) and (not bool(self._atom_has_basis[atom_idx])) and (atom_idx not in self._cond_atoms):
      cname = self.orbitals.centers[atom_idx].get('name', str(atom_idx + 1)).strip()
      self.setStatus('Atom {0} has no basis functions.'.format(cname), force=True)
      return
    updated = set(self._cond_atoms)
    if (atom_idx in updated):
      updated.remove(atom_idx)
    else:
      updated.add(atom_idx)
    self._apply_cond_atoms_change(updated)

  def on_cond_atoms_edited(self):
    if (self.orbitals is None):
      self._sync_cond_atoms_box()
      return
    txt = str(self.condAtomsBox.text()).strip()
    if (not txt):
      self._apply_cond_atoms_change(())
      return
    try:
      parsed = parse_atom_selection(self.orbitals.centers, txt)
    except ValueError as e:
      self._sync_cond_atoms_box()
      self.show_error(str(e))
      return
    self._apply_cond_atoms_change(parsed)

  def on_cond_atoms_invert(self):
    if (self.orbitals is None):
      return
    if (self._atom_has_basis is not None) and np.any(self._atom_has_basis):
      universe = set(int(i) for i in np.flatnonzero(self._atom_has_basis))
    else:
      universe = set(range(len(self.orbitals.centers)))
    self._apply_cond_atoms_change(universe - self._cond_atoms)

  def on_cond_atoms_clear(self):
    self._apply_cond_atoms_change(())

  def select_transition_from_omega(self, dens_label, root_key):
    if self.isGrid or (self.orbitals is None) or (not dens_label):
      return
    was_sync = bool(getattr(self, '_syncing_omega', False))
    self._syncing_omega = True
    try:
      if (self.dens != dens_label):
        idx_d = self.densityTypeButton.findText(str(dens_label))
        if (idx_d >= 0):
          if (root_key is not None):
            self._root = root_key
          self.densityTypeButton.setCurrentIndex(idx_d)
      if (root_key is not None) and (self.root != root_key):
        for idx_r in range(self.rootButton.count()):
          d_r = self.rootButton.itemData(idx_r)
          try:
            d_r = d_r.toPyObject()
          except AttributeError:
            pass
          if (d_r == root_key):
            self.rootButton.setCurrentIndex(idx_r)
            break
    finally:
      self._syncing_omega = was_sync

  def preview_conditional_density(self, kind, atoms, dens=None, root=None):
    if self.isGrid or (self.orbitals is None):
      return
    if (kind not in ('conditional_particle', 'conditional_hole')):
      return
    is_cp = (kind == 'conditional_particle')
    target_spin = 'particle' if is_cp else 'hole'
    target_orb = -5 if is_cp else -7

    new_set = set(int(i) for i in atoms if (0 <= int(i) < len(self.orbitals.centers)))
    atoms_changed = (new_set != self._cond_atoms)
    self._cond_atoms = new_set
    self._sync_cond_atoms_box()

    need_repop = False
    if self._comp_filter_text:
      self._reset_comp_filter_silent()
      self.listDock.apply_filter()
      if (self.mosaicWindow is not None):
        self.mosaicWindow.apply_main_composition_filter()
      need_repop = True
    if (self.irrep != 'All'):
      self.irrepButton.blockSignals(True)
      self.irrepButton.setCurrentIndex(0)
      self.irrepButton.blockSignals(False)
      self._irrep = 'All'
      need_repop = True

    was_sync = bool(getattr(self, '_syncing_omega', False))
    self._syncing_omega = True
    try:
      if (dens is not None) and ((self.dens != dens) or ((root is not None) and (self.root != root))):
        self._prev_spin = target_spin
        self._orbital = target_orb
        self._tainted = True
        self.select_transition_from_omega(dens, root)
        if ('hole' not in (self.spinlist or ())):
          return
        if (self.spin == target_spin) and (self.orbital == target_orb):
          self._update_esp_ui_visibility()
          return

      if ('hole' not in (self.spinlist or ())):
        return

      if (self.spin != target_spin):
        self._orbital = target_orb
        self._tainted = True
        idx_s = self.spinButton.findText(target_spin)
        if (idx_s >= 0):
          self.spinButton.setCurrentIndex(idx_s)
        return

      if need_repop:
        self._orbital = target_orb
        self._tainted = True
        self.populate_orbitals()
        return

      if (self.orbital != target_orb):
        idx_o = self.orbitalButton.findData(target_orb)
        if (idx_o >= 0):
          self.orbitalButton.setCurrentIndex(idx_o)
        return

      self._update_esp_ui_visibility()
      if atoms_changed:
        self.build_surface()
      else:
        self.vtk_update()
    finally:
      self._syncing_omega = was_sync

  def _set_sign_combo_mode(self, is_complex):
    if (not hasattr(self, 'signButton')):
      return
    is_complex = bool(is_complex)
    if (getattr(self, '_sign_combo_is_complex', None) == is_complex) and (self.signButton.count() > 0):
      return
    cur_idx = self.signButton.currentIndex()
    if (self.signButton.count() > 0) and (cur_idx >= 0):
      if getattr(self, '_sign_combo_is_complex', False):
        self._saved_complex_sign_idx = cur_idx
      else:
        self._saved_real_sign_idx = cur_idx
    self._sign_combo_is_complex = is_complex
    self.signButton.blockSignals(True)
    try:
      self.signButton.clear()
      if is_complex:
        self.signButton.addItem(u'|ϕ| (phase)', ('abs_phase', True, False))
        self.signButton.addItem(u'Re (+ & −)', ('re', True, True))
        self.signButton.addItem('Re (+)', ('re', True, False))
        self.signButton.addItem(u'Re (−)', ('re', False, True))
        self.signButton.addItem(u'Im (+i & −i)', ('im', True, True))
        self.signButton.addItem('Im (+i)', ('im', True, False))
        self.signButton.addItem(u'Im (−i)', ('im', False, True))
        idx = min(max(0, int(self._saved_complex_sign_idx)), self.signButton.count() - 1)
      else:
        self.signButton.addItem('+', ('real', True, False))
        self.signButton.addItem(u'−', ('real', False, True))
        self.signButton.addItem(u'+ & −', ('real', True, True))
        idx = min(max(0, int(self._saved_real_sign_idx)), self.signButton.count() - 1)
      self.signButton.setCurrentIndex(idx)
    finally:
      self.signButton.blockSignals(False)
    self.signButton.setMinimumWidth(max(80, self.signButton.sizeHint().width()))

  def get_sign_spec(self):
    idx = self.signButton.currentIndex()
    if (idx < 0) or (idx >= self.signButton.count()):
      if getattr(self, '_sign_combo_is_complex', False):
        return ('abs_phase', True, False)
      return ('real', True, True)
    d = self.signButton.itemData(idx)
    if hasattr(d, 'toPyObject'):
      d = d.toPyObject()
    elif hasattr(d, 'toList'):
      lst = d.toList()
      d = (
        str(lst[0].toString() if hasattr(lst[0], 'toString') else lst[0]),
        bool(lst[1].toBool() if hasattr(lst[1], 'toBool') else lst[1]),
        bool(lst[2].toBool() if hasattr(lst[2], 'toBool') else lst[2]),
      )
    if isinstance(d, (tuple, list)):
      if (len(d) == 3):
        return (str(d[0]), bool(d[1]), bool(d[2]))
      if (len(d) == 2):
        return ('real', bool(d[0]), bool(d[1]))
    return ('abs_phase', True, False) if getattr(self, '_sign_combo_is_complex', False) else ('real', True, True)

  # Sign spec actually applied: in |phi| mode, volumes with a common phase factor
  # exp(i*theta) are shown as separate +/- surfaces of the real field exp(-i*theta)*phi
  def get_effective_sign_spec(self):
    spec = self.get_sign_spec()
    if ((spec[0] == 'abs_phase') and (self._complex_volume_data is not None) and (self._complex_phase is not None)):
      return (classify_common_phase(self._complex_phase), True, True)
    return spec

  def _update_rot_lut(self):
    if (self.rot_lut is None) or (self.phase_lut is None) or (self._complex_phase is None):
      return
    build_phase_sign_lut(self.rot_lut, self.phase_lut, self._complex_phase, self.textureDock.zerocolor)

  def _is_complex_abs_phase_active(self):
    return (self._complex_volume_data is not None) and (self.get_effective_sign_spec()[0] == 'abs_phase')

  def _rebuild_phase_lut(self):
    if (self.phase_lut is None):
      return
    make_phase_lut(self.textureDock, self.phase_lut)

  def sync_phase_texture_colors(self):
    self._rebuild_phase_lut()
    self._update_rot_lut()

  def _combo_data_str(self, combo, index):
    if (index < 0) or (index >= combo.count()):
      return ''
    d = combo.itemData(index)
    try:
      d = d.toPyObject()
    except AttributeError:
      pass
    return '' if (d is None) else str(d)

  def _color_source_mode(self):
    return self._combo_data_str(self.espSourceButton, self.espSourceButton.currentIndex()) or 'none'

  def _update_color_source_tooltip(self):
    mode = self._color_source_mode()
    if (mode == 'ext') and (self._ext_color_data is not None):
      p = self._ext_color_data['path']
      vl = self._ext_color_data['vol_label']
      tip = '{0}\nVolume: {1}'.format(p, vl) if vl else p
      self.espSourceButton.setToolTip('Colored by external grid:\n{0}'.format(tip))
    elif (mode == 'esp'):
      self.espSourceButton.setToolTip('Colored by gridded molecular electrostatic potential (a.u.)')
    else:
      self.espSourceButton.setToolTip('Select quantity used to color the electron density isosurface (None, ESP, or external cube/grid file)')

  def _refresh_color_source_combo(self, select_mode=None):
    target = select_mode if (select_mode is not None) else self._color_source_mode()
    self.espSourceButton.blockSignals(True)
    try:
      self.espSourceButton.clear()
      self.espSourceButton.addItem('None', 'none')
      self.espSourceButton.addItem('ESP', 'esp')
      if (self._ext_color_data is not None):
        self.espSourceButton.addItem(self._ext_color_data['short_label'], 'ext')
      self.espSourceButton.addItem('Load file...', 'load')
      sel_idx = 0
      for idx in range(self.espSourceButton.count()):
        if (self._combo_data_str(self.espSourceButton, idx) == target):
          sel_idx = idx
          break
      self.espSourceButton.setCurrentIndex(sel_idx)
    finally:
      self.espSourceButton.blockSignals(False)
    self._update_color_source_tooltip()

  def _select_color_source_silent(self, mode):
    self.espSourceButton.blockSignals(True)
    try:
      sel_idx = 0
      for idx in range(self.espSourceButton.count()):
        if (self._combo_data_str(self.espSourceButton, idx) == mode):
          sel_idx = idx
          break
      self.espSourceButton.setCurrentIndex(sel_idx)
    finally:
      self.espSourceButton.blockSignals(False)
    self._update_color_source_tooltip()

  def is_unsigned_density_orbital(self, orb_id=None):
    if (orb_id is None):
      orb_id = self.orbital
    return (not self.isGrid) and (orb_id in (0, -9))

  def is_esp_colorable_density(self):
    if (self.orbitals is None) or (self.orbital is None):
      return False
    if self.isGrid:
      if (self.orbital >= 1):
        info = self._grid_dens_map.get(self.orbital - 1)
        return (info is not None) and (not bool(info[2]))
      return False
    return (self.orbital == 0)

  def is_esp_colors_active(self):
    return self.is_esp_colorable_density() and (self._color_source_mode() in ('esp', 'ext'))

  def _current_esp_include_nuc(self, mask=None):
    if (self.orbitals is None):
      return True
    if self.isGrid:
      if (self.orbital is not None) and (self.orbital <= _ESP_ORB_BASE):
        info = self._grid_esp_sources.get(self.orbital)
        return bool(info[3]) if (info is not None) else True
      if (self.orbital is not None) and (self.orbital >= 1):
        info = self._grid_dens_map.get(self.orbital - 1)
        return bool(info[3]) if (info is not None) else True
      return True
    if self.is_difference_density_mode():
      return False
    if (mask is None) and (self.notes is not None):
      mask = [o['density'] for o in self.notes]
    return not self.orbitals.has_masked_occupied_mos(mask)

  def _update_esp_bar_title(self):
    if (self.esp_bar is None):
      return
    mode = self._color_source_mode()
    if (mode == 'ext') and (self._ext_color_data is not None):
      set_scalar_bar_title(self.esp_bar, self._ext_color_data['bar_title'])
    else:
      set_scalar_bar_title(self.esp_bar, 'ESP (a.u.)')

  def _sync_esp_bar_position(self, obj=None, event=None):
    if (self.esp_bar is None):
      return
    if (obj is not None) and hasattr(obj, 'GetSize'):
      rw = obj
    elif (getattr(self, 'vtkWidget', None) is not None):
      rw = self.vtkWidget.GetRenderWindow()
    else:
      return
    sync_scalar_bar_position(self.esp_bar, rw)

  def _set_esp_auto_checked(self, checked):
    checked = bool(checked)
    self._esp_custom_range = (not checked)
    if (getattr(self, 'espAutoBox', None) is not None) and (self.espAutoBox.isChecked() != checked):
      self.espAutoBox.blockSignals(True)
      self.espAutoBox.setChecked(checked)
      self.espAutoBox.blockSignals(False)

  def _update_esp_ui_visibility(self):
    if self.is_conditional_density_mode():
      self.modeStack.setCurrentWidget(self.condPage)
      self.condGroup.setEnabled(self.orbitals is not None)
      is_cp = (self._orbital_item_text(self.orbital) == 'Particle density')
      partner = 'hole' if is_cp else 'particle'
      self.condAtomsBox.setToolTip(
        'Reference atoms where the {0} is restricted (empty = unconditional; e.g. 1-4, 7 or C1, O2 or C)'.format(partner)
      )
      self._sync_cond_atoms_box()
    elif self.is_esp_colorable_density():
      self.modeStack.setCurrentWidget(self.espPage)
      en_sub = (self._color_source_mode() in ('esp', 'ext'))
      self.espPaletteButton.setEnabled(en_sub)
      self.espInvertBox.setEnabled(en_sub)
      self.espRangeGroup.setEnabled(en_sub)
      auto_on = self.espAutoBox.isChecked()
      self.espMinBox.setEnabled(en_sub and (not auto_on))
      self.espMaxBox.setEnabled(en_sub and (not auto_on))
      self.espAutoBox.setEnabled(en_sub)
      self.espBarBox.setEnabled(en_sub)
    elif (not self.isGrid) and (not self.is_ao_view()) and (self.orbital is not None) and (self.orbital > 0):
      self.modeStack.setCurrentWidget(self.typePage)
    else:
      self.modeStack.setCurrentWidget(self.emptyModePage)
    self._update_cond_highlight()

  def _update_esp_bar_visibility(self):
    if (self.esp_bar is None):
      return
    self._update_esp_bar_title()
    show_bar = (
      (self.surface is not None)
      and self.surfaceBox.isChecked()
      and self.is_esp_colors_active()
      and self.espBarBox.isChecked()
      and (not bool(self.interrupt))
    )
    self.esp_bar.SetVisibility(bool(show_bar))

  def _rebuild_esp_lut(self):
    if (self.esp_lut is None):
      return
    stops, cols = esp_palette_stops(
      self.espPaletteButton.currentText(), self.textureDock, self.espInvertBox.isChecked()
    )
    vmin, vmax = self._esp_active_range
    if (not np.isfinite(vmin)) or (not np.isfinite(vmax)) or (vmax <= vmin):
      vmin, vmax = (-0.05, 0.05)
    fill_continuous_lut(self.esp_lut, stops, cols, vmin, vmax)

    if (self.esp_bar_lut is not None):
      if (not self._esp_custom_range) and (self._esp_actual_sign > 0) and (vmax > 0.0):
        bar_ts = np.linspace(0.5, 1.0, 256)
        bar_vmin, bar_vmax = (0.0, float(vmax))
      elif (not self._esp_custom_range) and (self._esp_actual_sign < 0) and (vmin < 0.0):
        bar_ts = np.linspace(0.0, 0.5, 256)
        bar_vmin, bar_vmax = (float(vmin), 0.0)
      else:
        bar_ts = np.linspace(0.0, 1.0, 256)
        bar_vmin, bar_vmax = (float(vmin), float(vmax))
      fill_continuous_lut(self.esp_bar_lut, stops, cols, bar_vmin, bar_vmax, ts=bar_ts)
      update_scalar_bar_labels(self.esp_bar_lut, bar_vmin, bar_vmax, n_labels=5)
    if (getattr(self, 'textureDock', None) is not None) and self.textureDock.is_volume_mode and self.is_esp_colors_active():
      self.sync_volume_representation(render=False)

  def sync_esp_texture_colors(self):
    if (self.esp_lut is not None) and (self.espPaletteButton.currentText() == 'Texture'):
      self._rebuild_esp_lut()

  def _compute_auto_esp_range(self, esp_vals):
    finite = esp_vals[np.isfinite(esp_vals)]
    if (finite.size == 0):
      self._esp_actual_sign = 0
      return (-0.05, 0.05)
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if (vmin >= 0.0) and (vmax > 0.0):
      self._esp_actual_sign = 1
    elif (vmax <= 0.0) and (vmin < 0.0):
      self._esp_actual_sign = -1
    else:
      self._esp_actual_sign = 0
    vlim = max(abs(vmin), abs(vmax))
    if (vlim < 1e-12):
      vlim = 1e-6
    return (-vlim, vlim)

  def _set_active_esp_range(self, vmin, vmax, update_boxes=True, rebuild_lut=True):
    self._esp_active_range = (float(vmin), float(vmax))
    if update_boxes:
      self.espMinBox.blockSignals(True)
      self.espMaxBox.blockSignals(True)
      self.espMinBox.setText('{0:.4g}'.format(vmin))
      self.espMaxBox.setText('{0:.4g}'.format(vmax))
      self.espMinBox.blockSignals(False)
      self.espMaxBox.blockSignals(False)
    if rebuild_lut and (self.esp_lut is not None):
      self._rebuild_esp_lut()

  def _extract_xyz_grid_geometry(self):
    if (self.xyz is None) or (self.xyz.GetOutput() is None):
      return None
    grid_out = self.xyz.GetOutput()
    ngrid = [0, 0, 0]
    grid_out.GetDimensions(ngrid)
    if any((n < 2) for n in ngrid):
      return None
    o = np.zeros(3, dtype=np.float64)
    ox = np.zeros(3, dtype=np.float64)
    oy = np.zeros(3, dtype=np.float64)
    oz = np.zeros(3, dtype=np.float64)
    grid_out.GetPoint(0, 0, 0, o)
    grid_out.GetPoint(ngrid[0] - 1, 0, 0, ox)
    grid_out.GetPoint(0, ngrid[1] - 1, 0, oy)
    grid_out.GetPoint(0, 0, ngrid[2] - 1, oz)
    step_matrix = np.column_stack([
      (ox - o) / float(ngrid[0] - 1),
      (oy - o) / float(ngrid[1] - 1),
      (oz - o) / float(ngrid[2] - 1),
    ])
    return (tuple(int(n) for n in ngrid), o, step_matrix, grid_out.GetMTime())

  @staticmethod
  def _make_vtk_color_probe_source(vol_3d, r0, step_matrix, pbc=(False, False, False), unique_shape=None, lattice=None):
    vol = np.asarray(vol_3d, dtype=np.float64)
    if (vol.ndim != 3) or any((n < 2) for n in vol.shape):
      return None
    A = np.asarray(step_matrix, dtype=np.float64)
    if (A.shape != (3, 3)) or (abs(float(np.linalg.det(A))) < 1e-18):
      return None
    nx, ny, nz = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
    img = vtk.vtkImageData()
    img.SetDimensions(nx, ny, nz)
    img.SetOrigin(0.0, 0.0, 0.0)
    img.SetSpacing(1.0, 1.0, 1.0)
    vtk_arr = numpy_support.numpy_to_vtk(
      np.ascontiguousarray(vol.ravel(order='F'), dtype=np.float64),
      deep=1, array_type=vtk.VTK_DOUBLE,
    )
    vtk_arr.SetName('ESP')
    img.GetPointData().SetScalars(vtk_arr)

    M = np.eye(4, dtype=np.float64)
    M[0:3, 0:3] = A
    M[0:3, 3] = np.asarray(r0, dtype=np.float64)
    tr_to_world = vtk.vtkTransform()
    tr_to_world.SetMatrix(M.flatten().tolist())
    tr_to_grid = tr_to_world.GetLinearInverse()
    pbc_t = tuple(bool(b) for b in (pbc or (False, False, False)))
    u_shape = tuple(int(n) for n in unique_shape) if (unique_shape is not None) else (nx, ny, nz)
    return {
      'shape': (nx, ny, nz),
      'nbytes': int(vol.nbytes),
      'img': img,
      'tr_to_grid': tr_to_grid,
      'tr_to_world': tr_to_world,
      'pbc': pbc_t,
      'unique_shape': u_shape,
      'lattice': (np.asarray(lattice, dtype=np.float64).copy() if (lattice is not None) else None),
    }

  def _has_cached_esp_3d_grid(self, mask=None):
    geom = self._extract_xyz_grid_geometry()
    if (geom is None) or (self.orbitals is None) or self.isGrid:
      return False
    ngrid, _, _, xyz_mtime = geom
    if (self._esp_3d_grid_mtime != xyz_mtime):
      return False
    if (mask is None) and (self.notes is not None):
      mask = [o['density'] for o in self.notes]
    inc_nuc = self._current_esp_include_nuc(mask=mask)
    key = (self.orbitals.esp_density_digest(mask=mask), bool(inc_nuc))
    entry = self._esp_3d_grid_cache.get(key)
    return (entry is not None) and (entry['shape'] == ngrid)

  def _store_esp_3d_grid(self, esp_data, mask=None, include_nuc=None):
    geom = self._extract_xyz_grid_geometry()
    if (geom is None) or (self.orbitals is None) or self.isGrid or (esp_data is None):
      return None
    ngrid, r0, step_matrix, xyz_mtime = geom
    arr = np.asarray(esp_data, dtype=np.float64)
    if (arr.size != int(np.prod(ngrid))):
      return None
    if (self._esp_3d_grid_mtime != xyz_mtime):
      self._esp_3d_grid_cache.clear()
      self._esp_3d_grid_mtime = xyz_mtime
    if (mask is None) and (self.notes is not None):
      mask = [o['density'] for o in self.notes]
    if (include_nuc is None):
      include_nuc = self._current_esp_include_nuc(mask=mask)
    key = (self.orbitals.esp_density_digest(mask=mask), bool(include_nuc))
    vol_3d = np.reshape(arr, ngrid, order='F')
    vtk_src = self._make_vtk_color_probe_source(vol_3d, r0, step_matrix)
    if (vtk_src is None):
      return None
    self._esp_3d_grid_cache.pop(key, None)
    self._esp_3d_grid_cache[key] = vtk_src
    max_bytes = 32 * (2 ** 20)
    while (len(self._esp_3d_grid_cache) > 1) and (
      (len(self._esp_3d_grid_cache) > 8)
      or (sum(v['nbytes'] for v in self._esp_3d_grid_cache.values()) > max_bytes)
    ):
      self._esp_3d_grid_cache.popitem(last=False)
    return vtk_src

  def _ensure_esp_3d_grid(self, mask=None, precomputed_1d=None):
    geom = self._extract_xyz_grid_geometry()
    if (geom is None) or (self.orbitals is None) or self.isGrid:
      return None
    ngrid, _, _, xyz_mtime = geom
    if (mask is None) and (self.notes is not None):
      mask = [o['density'] for o in self.notes]
    inc_nuc = self._current_esp_include_nuc(mask=mask)
    if (precomputed_1d is not None):
      stored = self._store_esp_3d_grid(precomputed_1d, mask=mask, include_nuc=inc_nuc)
      if (stored is not None):
        return stored
    if (self._esp_3d_grid_mtime == xyz_mtime):
      key = (self.orbitals.esp_density_digest(mask=mask), bool(inc_nuc))
      entry = self._esp_3d_grid_cache.get(key)
      if (entry is not None) and (entry['shape'] == ngrid):
        self._esp_3d_grid_cache.move_to_end(key)
        return entry
    pts_1d = numpy_support.vtk_to_numpy(self.xyz.GetOutput().GetPoints().GetData())
    precomp = None if (self._dens_cache is None) else [self._dens_list, self._dens_cache]
    esp_1d = self.orbitals.esp(
      pts_1d[:, 0], pts_1d[:, 1], pts_1d[:, 2],
      mask=mask, include_nuc=inc_nuc, precomp=precomp
    )
    return self._store_esp_3d_grid(esp_1d, mask=mask, include_nuc=inc_nuc)

  def _resolve_active_vtk_color_source(self):
    if (self.orbitals is None) or (not self.is_esp_colors_active()):
      return None
    mode = self._color_source_mode()
    if (mode == 'ext'):
      if (self._ext_color_data is None):
        return None
      return self._ext_color_data.get('vtk_source')
    if self.isGrid:
      info = self._grid_dens_map.get(self.orbital - 1)
      if (info is None):
        return None
      g_key = (id(self.orbitals), int(info[0]), bool(info[3]))
      vtk_src = self._grid_esp_vtk_cache.get(g_key)
      if (vtk_src is None):
        vol_3d = self.orbitals.esp(info[0], include_nuc=info[3])
        r0, step_matrix = self.orbitals.get_grid_geometry()
        vtk_src = self._make_vtk_color_probe_source(
          vol_3d, r0, step_matrix,
          pbc=self.orbitals.pbc,
          unique_shape=self.orbitals.unique_shape,
          lattice=self.orbitals.lattice,
        )
        if (vtk_src is not None):
          self._grid_esp_vtk_cache[g_key] = vtk_src
      return vtk_src
    mask = [o['density'] for o in self.notes] if (self.notes is not None) else None
    return self._ensure_esp_3d_grid(mask=mask)

  def _sync_vtk_probed_surface(self):
    if (
      (self._esp_surface_filter is None)
      or (self._esp_probe_filter is None)
      or (self._esp_to_grid_filter is None)
      or (not self.is_esp_colors_active())
    ):
      return
    vtk_src = self._resolve_active_vtk_color_source()
    if (vtk_src is None):
      return
    if (self._bound_vtk_color_source is not vtk_src):
      self._esp_to_grid_filter.configure(
        vtk_src['tr_to_grid'],
        pbc=vtk_src.get('pbc', (False, False, False)),
        unique_shape=vtk_src.get('unique_shape'),
      )
      try:
        self._esp_probe_filter.SetSourceData(vtk_src['img'])
      except AttributeError:
        self._esp_probe_filter.SetSource(vtk_src['img'])
      self._bound_vtk_color_source = vtk_src
      self._esp_last_probed_mtime = None
      if self.isPeriodicGrid and (self._cell_counts != (1, 1, 1)):
        self._rebuild_surface_clones()
    self._esp_surface_filter.Update()
    out = self._esp_surface_filter.GetOutput()
    if (out is None):
      return
    out_mtime = (out.GetMTime(), self._cell_counts if (not self._is_color_source_cell_periodic()) else None)
    if (out_mtime == self._esp_last_probed_mtime):
      return

    def _extract_valid_esp(poly_out):
      e_arr = poly_out.GetPointData().GetArray('ESP')
      m_arr = poly_out.GetPointData().GetArray('vtkValidPointMask')
      if (e_arr is None) or (e_arr.GetNumberOfTuples() <= 0):
        return None
      e_np = numpy_support.vtk_to_numpy(e_arr)
      if (m_arr is not None) and (m_arr.GetNumberOfTuples() == e_arr.GetNumberOfTuples()):
        valid = (numpy_support.vtk_to_numpy(m_arr) != 0)
        if (not np.all(valid)):
          e_np[~valid] = np.nan
          e_arr.Modified()
      return e_np

    esp_batches = []
    e0 = _extract_valid_esp(out)
    if (e0 is not None):
      esp_batches.append(e0)
    if self._surface_noncomm_pipes:
      for _, _, rf in self._surface_noncomm_pipes:
        rf.Update()
        ec = _extract_valid_esp(rf.GetOutput())
        if (ec is not None):
          esp_batches.append(ec)
    if esp_batches:
      esp_all = esp_batches[0] if (len(esp_batches) == 1) else np.concatenate(esp_batches)
      self._esp_auto_range = self._compute_auto_esp_range(esp_all)
      if (not self._esp_custom_range):
        self._set_active_esp_range(*self._esp_auto_range, update_boxes=True, rebuild_lut=True)
    self._esp_last_probed_mtime = (out.GetMTime(), out_mtime[1])

  def _apply_surface_color_mode(self):
    self._update_esp_ui_visibility()
    if (self.surface is not None) and (not bool(self.interrupt)):
      m = self.surface.GetMapper()
      want_noncomm = False
      if self.is_esp_colors_active():
        want_noncomm = self.isPeriodicGrid and (self._cell_counts != (1, 1, 1)) and (not self._is_color_source_cell_periodic())
        if (want_noncomm != self._surface_clones_noncomm):
          self._rebuild_surface_clones()
        if (self._esp_surface_filter is not None):
          m.SetInputConnection(self._esp_surface_filter.GetOutputPort())
          self._sync_vtk_probed_surface()
        m.SetLookupTable(self.esp_lut)
        m.UseLookupTableScalarRangeOn()
        m.SetScalarModeToUsePointFieldData()
        m.SelectColorArray('ESP')
        m.InterpolateScalarsBeforeMappingOn()
        m.SetScalarVisibility(True)
      else:
        if self._surface_clones_noncomm:
          self._rebuild_surface_clones()
        if (self._surface_geom_port is not None):
          m.SetInputConnection(self._surface_geom_port)
        comp, _, _ = self.get_effective_sign_spec()
        is_cplx = (self._complex_volume_data is not None)
        if is_cplx and (comp == 'abs_phase'):
          m.SetLookupTable(self.phase_lut)
          m.UseLookupTableScalarRangeOn()
          m.SetScalarModeToUsePointFieldData()
          m.SelectColorArray('Phase')
          m.InterpolateScalarsBeforeMappingOff()
          m.SetScalarVisibility(not self.is_unsigned_density_orbital())
        elif is_cplx and (comp == 'rot'):
          self._update_rot_lut()
          m.SetLookupTable(self.rot_lut)
          m.UseLookupTableScalarRangeOn()
          m.SetScalarModeToDefault()
          m.InterpolateScalarsBeforeMappingOff()
          m.SetScalarVisibility(not self.is_unsigned_density_orbital())
        elif is_cplx and (comp == 'im'):
          m.SetLookupTable(self.imag_lut)
          m.UseLookupTableScalarRangeOn()
          m.SetScalarModeToDefault()
          m.InterpolateScalarsBeforeMappingOff()
          m.SetScalarVisibility(not self.is_unsigned_density_orbital())
        else:
          m.SetLookupTable(self.lut)
          m.UseLookupTableScalarRangeOn()
          m.SetScalarModeToDefault()
          m.InterpolateScalarsBeforeMappingOff()
          m.SetScalarVisibility(not self.is_unsigned_density_orbital())
      self.surface.GetProperty().SetColor(self.textureDock.zerocolor)
      self.surface.GetProperty().SetSpecularColor(self.textureDock.specularcolor)
    self._update_esp_bar_visibility()
    if (getattr(self, 'textureDock', None) is not None) and self.textureDock.is_volume_mode:
      self.sync_volume_representation(render=False)

  def _sample_vtk_color_source_on_xyz(self, vtk_src, out_dims=None):
    if (vtk_src is None) or (self.xyz is None):
      return None
    geom = self._extract_xyz_grid_geometry()
    if (geom is None):
      return None
    ngrid, r0, step_matrix, xyz_mtime = geom
    target_dims = tuple(int(n) for n in out_dims) if (out_dims is not None) else tuple(ngrid)
    cache_key = (id(vtk_src), xyz_mtime, target_dims)
    if (self._vol_esp_sample_cache is not None) and (self._vol_esp_sample_cache[0] == cache_key):
      return self._vol_esp_sample_cache[1]

    # Fast path when vtk_src has the exact same grid geometry as target_dims
    src_img = vtk_src.get('img')
    if (src_img is None):
      return None
    src_sc = src_img.GetPointData().GetScalars()
    if (src_sc is None):
      return None
    src_arr = numpy_support.vtk_to_numpy(src_sc)
    if (out_dims is None) and (vtk_src.get('shape') == target_dims) and (src_arr.size == int(np.prod(target_dims))):
      tr_w = vtk_src.get('tr_to_world')
      if (tr_w is not None):
        mat = tr_w.GetMatrix()
        M_src = np.array([[mat.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=np.float64)
        M_xyz = np.eye(4, dtype=np.float64)
        M_xyz[0:3, 0:3] = step_matrix
        M_xyz[0:3, 3] = r0
        if np.allclose(M_src, M_xyz, atol=1e-5, rtol=1e-5):
          out = np.ascontiguousarray(src_arr, dtype=np.float64)
          self._vol_esp_sample_cache = (cache_key, out)
          return out

    # General trilinear sampling (supports external grids, supercells, and periodic wrapping)
    if (out_dims is not None):
      ii, jj, kk = np.meshgrid(
        np.arange(target_dims[0], dtype=np.float64),
        np.arange(target_dims[1], dtype=np.float64),
        np.arange(target_dims[2], dtype=np.float64),
        indexing='ij',
      )
      ijk = np.column_stack([ii.ravel(order='F'), jj.ravel(order='F'), kk.ravel(order='F')])
      pts = r0[np.newaxis, :] + np.dot(ijk, step_matrix.T)
    else:
      self.xyz.Update()
      pts = numpy_support.vtk_to_numpy(self.xyz.GetOutput().GetPoints().GetData())
    tr_g = vtk_src.get('tr_to_grid')
    if (tr_g is None):
      return None
    mat_g = tr_g.GetMatrix()
    Mg = np.array([[mat_g.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=np.float64)
    u = np.dot(pts, Mg[0:3, 0:3].T) + Mg[0:3, 3][np.newaxis, :]
    pbc = vtk_src.get('pbc') or (False, False, False)
    u_shape = vtk_src.get('unique_shape') or vtk_src['shape']
    nx, ny, nz = vtk_src['shape']
    for d in range(3):
      if pbc[d] and (u_shape[d] > 0):
        u[:, d] = np.mod(u[:, d], float(u_shape[d]))
    valid = (
      (u[:, 0] >= 0.0) & (u[:, 0] <= float(nx - 1))
      & (u[:, 1] >= 0.0) & (u[:, 1] <= float(ny - 1))
      & (u[:, 2] >= 0.0) & (u[:, 2] <= float(nz - 1))
    )
    vol_3d = np.reshape(src_arr, (nx, ny, nz), order='F')
    u_c = np.empty_like(u)
    u_c[:, 0] = np.clip(u[:, 0], 0.0, float(nx - 1))
    u_c[:, 1] = np.clip(u[:, 1], 0.0, float(ny - 1))
    u_c[:, 2] = np.clip(u[:, 2], 0.0, float(nz - 1))
    i0 = np.floor(u_c).astype(np.int64)
    f = u_c - i0
    i1 = np.minimum(i0 + 1, np.array([nx - 1, ny - 1, nz - 1], dtype=np.int64))
    out = np.zeros(pts.shape[0], dtype=np.float64)
    for dx in (0, 1):
      wx = f[:, 0] if dx else (1.0 - f[:, 0])
      ix = i1[:, 0] if dx else i0[:, 0]
      for dy in (0, 1):
        wy = f[:, 1] if dy else (1.0 - f[:, 1])
        iy = i1[:, 1] if dy else i0[:, 1]
        wxy = wx * wy
        for dz in (0, 1):
          wz = f[:, 2] if dz else (1.0 - f[:, 2])
          iz = i1[:, 2] if dz else i0[:, 2]
          out += (wxy * wz) * vol_3d[ix, iy, iz]
    out[~valid] = np.nan
    self._vol_esp_sample_cache = (cache_key, out)
    return out

  def _get_refraction_state(self):
    if (not self.ready) or (not self.surfaceBox.isChecked()):
      return None
    tex = getattr(self, 'textureDock', None)
    if (tex is None):
      return None
    rf = max(0.0, float(tex.refraction or 0.0))
    bl = max(0.0, float(tex.blur or 0.0))
    if (rf <= 1e-6) and (bl <= 1e-6):
      return None
    op = float(self.opacity) if (self.opacity is not None) else 1.0
    if (op <= 1e-6):
      return None
    if tex.is_volume_mode:
      vp = self._volume_pipe
      if (vp is not None) and vp.actor.GetVisibility():
        return {'mode': 'volume', 'vpipe': vp}
      return None
    if (tex.representation == REP_SURFACE) and (self.surface is not None) and self.surface.GetVisibility():
      trans = float(tex.transparency or 0.0)
      if (trans > 1e-6) or (op < 1.0 - 1e-6):
        return {'mode': 'surface', 'actor': self.surface}
    return None

  def sync_volume_representation(self, render=True):
    tex = getattr(self, 'textureDock', None)
    is_vol = (tex is not None) and tex.is_volume_mode
    if (not is_vol):
      if (self._volume_pipe is not None):
        self._volume_pipe.set_visibility(False)
      if (self.surface is not None):
        set_actor_group_visibility(self.surface, self._surface_clones, self.surfaceBox.isChecked())
      if render:
        self.vtk_update()
      return

    if (self.surface is not None):
      set_actor_group_visibility(self.surface, self._surface_clones, False)
    if (self.xyz is None) or (self.surface is None) or bool(self.interrupt):
      if (self._volume_pipe is not None):
        self._volume_pipe.set_visibility(False)
      if bool(self.interrupt) and (self.surface is not None):
        set_actor_group_visibility(self.surface, self._surface_clones, self.surfaceBox.isChecked())
      if render:
        self.vtk_update()
      return

    if (self._volume_pipe is None):
      self._volume_pipe = VolumePipeline(self.xyz.GetTransform())
      if (self.ren is not None):
        self.ren.AddViewProp(self._volume_pipe.actor)

    signed = (not self.is_unsigned_density_orbital())
    comp, pos_on, neg_on = self.get_effective_sign_spec()
    per_counts = self._cell_counts if self.isPeriodicGrid else None
    per_pbc = self.orbitals.pbc if (self.isPeriodicGrid and (self.orbitals is not None)) else None
    per_ushape = self.orbitals.unique_shape if (self.isPeriodicGrid and (self.orbitals is not None)) else None

    color_vals = None
    color_lut = None
    if self.is_esp_colors_active() and (self.esp_lut is not None):
      vtk_src = self._resolve_active_vtk_color_source()
      if (vtk_src is not None):
        sample_dims = None
        if self.isPeriodicGrid and (self._cell_counts != (1, 1, 1)) and (not self._is_color_source_cell_periodic()):
          ti = tile_periodic_dimensions(self.xyz.GetInput().GetDimensions(), per_counts, per_pbc, per_ushape)
          if (ti is not None):
            sample_dims = ti[0]
        color_vals = self._sample_vtk_color_source_on_xyz(vtk_src, out_dims=sample_dims)
        color_lut = self.esp_lut

    self._volume_pipe.sync(
      self.xyz.GetInput(),
      self.xyz.GetTransform(),
      tex,
      self.isovalue,
      opacity=self.opacity,
      signed=signed,
      comp=comp,
      pos_on=pos_on,
      neg_on=neg_on,
      theta=self._complex_phase,
      raw_arr=None,
      complex_arr=self._complex_volume_data,
      color_vals=color_vals,
      color_lut=color_lut,
      data_token=self._volume_data_seq,
      cell_counts=per_counts,
      pbc=per_pbc,
      unique_shape=per_ushape,
    )

    want_clones = bool(self.isPeriodicGrid and (self._cell_counts != (1, 1, 1)) and (not self._volume_pipe.is_tiled))
    if want_clones:
      tr_mat = self.xyz.GetTransform().GetMatrix()
      mat_t = tuple(round(tr_mat.GetElement(r, c), 6) for r in range(4) for c in range(4))
      clone_sig = (self._cell_counts, mat_t)
      if (clone_sig != self._vol_clone_sig):
        _, t_vecs = self.orbitals.cell_translations(self._cell_counts)
        self._volume_pipe.sync_clones(self.ren, t_vecs[1:])
        self._vol_clone_sig = clone_sig
    elif (self._vol_clone_sig is not None) or self._volume_pipe.clones:
      self._volume_pipe.remove_clones(self.ren)
      self._vol_clone_sig = None

    self._volume_pipe.set_visibility(self.surfaceBox.isChecked())
    if render:
      self.vtk_update()

  @staticmethod
  def _infer_ext_bar_title(vol_lbl):
    low = str(vol_lbl or '').strip().lower()
    if ('esp' in low) or ('potential' in low):
      return 'Diff. ESP' if ('diff' in low) else 'ESP (a.u.)'
    if ('elf' in low):
      return '1-RDM ELF' if ('1-rdm' in low) else 'ELF'
    if ('lol' in low):
      return 'LOL'
    if ('lapl' in low):
      return 'Laplacian'
    return ''

  def load_external_color_grid(self, filepath=None, vol_idx=None):
    if (not isinstance(filepath, str)) or (not filepath):
      grid_flt = get_open_dialog_filter(kind='grid', all_files_first=False)
      result = QFileDialog.getOpenFileName(
        self, 'Load grid file for surface coloring', '', grid_flt
      )
      try:
        filepath, _ = result
      except ValueError:
        filepath = result
    if (not filepath):
      return False
    filepath = str(filepath)
    ftype = self.detect_format(filepath)
    if (ftype is None):
      self.show_error('File {0} not found'.format(filepath))
      return False
    reader = get_reader(ftype)
    if ((reader is None) or (reader.kind != 'grid')):
      grid_names = ', '.join([r.format_id for r in get_readers(kind='grid')])
      self.show_error('Only volumetric grid files ({0}) can be used for surface coloring.'.format(grid_names))
      return False
    self.setStatus('Reading external grid...', force=True)
    try:
      ext_grid = read_file(filepath, ftype=ftype)
      nmo = int(getattr(ext_grid, 'nMO', len(ext_grid.MO)))
      if (nmo <= 0):
        self.show_error('No volumetric data found in {0}'.format(filepath))
        self.setStatus('Ready.', force=True)
        return False
      def _ext_mo_desc(i, m):
        lbl = str(m.get('label') or '').strip()
        if lbl:
          return lbl
        if ('ene' in m) and ('occup' in m):
          sym_s = ' [{0}]'.format(m['sym']) if m.get('sym') else ''
          return 'Orbital {0}{1}: {2:.4f} ({3:.4f})'.format(i + 1, sym_s, float(m['ene']), float(m['occup']))
        return 'Volume {0}'.format(i + 1)

      if (vol_idx is None):
        if (nmo == 1):
          vol_idx = 0
        else:
          choices = ['{0}: {1}'.format(i + 1, _ext_mo_desc(i, m)) for i, m in enumerate(ext_grid.MO)]
          chosen, ok = QInputDialog.getItem(
            self, 'Select grid volume', 'Volume for surface coloring:', choices, 0, False
          )
          if (not ok) or (chosen not in choices):
            self.setStatus('Ready.', force=True)
            return False
          vol_idx = choices.index(chosen)
      vol_idx = int(vol_idx)
      if (vol_idx < 0) or (vol_idx >= nmo):
        self.show_error('Invalid volume index {0} in {1}'.format(vol_idx, filepath))
        self.setStatus('Ready.', force=True)
        return False
      vol_3d = np.ascontiguousarray(ext_grid.mo(vol_idx, None, None, None), dtype=np.float64)
      r0, step_matrix = ext_grid.get_grid_geometry()
      vtk_src = self._make_vtk_color_probe_source(
        vol_3d, r0, step_matrix,
        pbc=ext_grid.pbc,
        unique_shape=ext_grid.unique_shape,
        lattice=ext_grid.lattice,
      )
      if (vtk_src is None):
        self.show_error('External color file {0} must define a non-degenerate 3D volumetric grid.'.format(filepath))
        self.setStatus('Ready.', force=True)
        return False
    except Exception as e:
      traceback.print_exc()
      self.show_error('Error reading {0} file {1}:\n{2}'.format(ftype, filepath, e))
      self.setStatus('Ready.', force=True)
      return False

    base = os.path.basename(filepath)
    vol_lbl = _ext_mo_desc(vol_idx, ext_grid.MO[vol_idx]) if (nmo > 1) else str(ext_grid.MO[vol_idx].get('label') or '').strip()
    short_lbl = (base[:21] + u'…') if (len(base) > 22) else base
    if vol_lbl and (vol_lbl.lower() not in base.lower()) and (not vol_lbl.lower().startswith('file generated by')):
      panel_lbl = '{0} ({1})'.format(base, vol_lbl)
    else:
      panel_lbl = base
    centers_xyz = (
      np.array([c['xyz'] for c in ext_grid.centers], dtype=np.float64)
      if getattr(ext_grid, 'centers', None) else None
    )
    self._ext_color_data = {
      'path': filepath,
      'vol_idx': vol_idx,
      'vol_label': vol_lbl,
      'short_label': short_lbl,
      'panel_label': panel_lbl,
      'bar_title': self._infer_ext_bar_title(vol_lbl),
      'vtk_source': vtk_src,
      'centers_xyz': centers_xyz,
    }
    self._set_esp_auto_checked(True)
    self._refresh_color_source_combo(select_mode='ext')
    self._prev_color_source = 'ext'
    self._apply_surface_color_mode()
    if (self.orbitals is not None) and (self.MO is not None):
      self.set_panel()
    if self.ready:
      self.setStatus('Ready.', force=True)
      self.vtk_update()
    return True

  def on_esp_source_changed(self, index):
    if (index < 0):
      return
    mode = self._color_source_mode()
    if (mode == 'load'):
      if (not self.load_external_color_grid()):
        self._select_color_source_silent(self._prev_color_source)
      return
    self._update_color_source_tooltip()
    if (mode != self._prev_color_source):
      self._set_esp_auto_checked(True)
    if (
      (mode == 'esp')
      and self.is_esp_colorable_density()
      and (self.surface is not None)
      and (not self.isGrid)
      and (not self._has_cached_esp_3d_grid())
    ):
      self.build_surface(esp_only=True)
      return
    if (mode == 'esp') and self.is_esp_colorable_density() and (self.surface is not None) and self.isGrid:
      self.setStatus('Computing ESP (FFT)...', force=True)
    self._prev_color_source = mode
    self._apply_surface_color_mode()
    if (self.orbitals is not None) and (self.MO is not None):
      self.set_panel()
    if self.ready:
      self.setStatus('Ready.', force=True)
      self.vtk_update()

  def on_esp_palette_changed(self, *args):
    self._rebuild_esp_lut()
    self.vtk_update()

  def on_esp_range_edited(self):
    if self.espAutoBox.isChecked():
      return
    try:
      lo = fortran_float(self.espMinBox.text())
      hi = fortran_float(self.espMaxBox.text())
      assert np.isfinite(lo) and np.isfinite(hi) and (lo < hi)
    except Exception:
      self._set_active_esp_range(*self._esp_active_range, update_boxes=True, rebuild_lut=False)
      return
    self._esp_custom_range = True
    self._set_active_esp_range(lo, hi, update_boxes=True, rebuild_lut=True)
    self.vtk_update()

  def on_esp_auto_toggled(self, checked):
    self._esp_custom_range = (not bool(checked))
    self._update_esp_ui_visibility()
    if checked:
      self._set_active_esp_range(*self._esp_auto_range, update_boxes=True, rebuild_lut=True)
    else:
      self.on_esp_range_edited()
      return
    self.vtk_update()

  def reset_esp_range(self):
    self._set_esp_auto_checked(True)
    self._update_esp_ui_visibility()
    self._set_active_esp_range(*self._esp_auto_range, update_boxes=True, rebuild_lut=True)
    self.vtk_update()

  def on_esp_bar_toggled(self, checked):
    self._update_esp_bar_visibility()
    self.vtk_update()

  def _update_ao_ui_state(self):
    has_orb = (self.orbitals is not None)
    in_ao = has_orb and self.is_ao_view()
    self._update_save_actions()
    if in_ao:
      if (self._saved_sorted_checked is None):
        self._saved_sorted_checked = bool(self.sortedBox.isChecked())
      if self.sortedBox.isChecked():
        self.sortedBox.blockSignals(True)
        self.sortedBox.setChecked(False)
        self.sortedBox.blockSignals(False)
      self.sortedBox.setEnabled(False)
      self.type_setEnabled(False)
      self.filterGroup.setEnabled(False)
    else:
      self.sortedBox.setEnabled(True)
      self.filterGroup.setEnabled(has_orb and isinstance(self.orbitals, Orbitals))
      if (self._saved_sorted_checked is not None):
        prev_sort = self._saved_sorted_checked
        self._saved_sorted_checked = None
        if (self.sortedBox.isChecked() != prev_sort):
          self.sortedBox.blockSignals(True)
          self.sortedBox.setChecked(prev_sort)
          self.sortedBox.blockSignals(False)
    if (not has_orb):
      self.rootLabel.setText('Root:')
      self.rootGroup.setEnabled(False)
    elif in_ao:
      has_sym = hasattr(self.orbitals, 'N_bas') and (len(self.orbitals.N_bas) > 1)
      self.rootLabel.setText('Basis:')
      self.rootButton.setToolTip('Select symmetry-adapted or atom-centered basis functions')
      self.rootButton.setWhatsThis('Select whether to display symmetry-adapted basis functions (SOs, grouped by irrep) or desymmetrized atom-centered basis functions.<br>Keys: <b>Shift+PgUp</b>, <b>Shift+PgDown</b>')
      self.rootGroup.setEnabled(has_sym)
    else:
      is_so = (self.orbitals is not None) and is_so_density_label(self.dens)
      self.rootLabel.setText('State:' if is_so else 'Root:')
      self.rootButton.setToolTip('Select state/root for natural orbitals')
      self.rootButton.setWhatsThis('Select a root or spin-orbit state to compute the natural orbitals for, if the file contains state-specific density matrices.<br>Keys: <b>Shift+PgUp</b>, <b>Shift+PgDown</b>')
      roots = getattr(self.orbitals, 'so_roots' if is_so else 'roots', [(0, 'Average')])
      has_wfa = hasattr(self.orbitals, 'wfa_orbs') and (len(self.orbitals.wfa_orbs) > 0)
      show_root = (len(roots) > (1 if is_so else 2)) or (getattr(self.orbitals, 'wf', '') == 'PT2') or has_wfa
      self.rootGroup.setEnabled(show_root)

  @property
  def orbitals(self):
    return self._orbitals

  @orbitals.setter
  def orbitals(self, value):
    self._orbitals = value
    self._orbitals_changed(value)

  def _orbitals_changed(self, new):
    self._clear_qtaim_mol(revert_combo=True)
    if (self.qtaimWindow is not None):
      self.qtaimWindow.clear_state_cache()
    if (self.mosaicWindow is not None):
      self.mosaicWindow.clear_cache(reset_selection=True)
    if (new is None) or (not bool(getattr(getattr(new, 'source', None), 'is_overlay', False))):
      self._cell_counts = (1, 1, 1)
      self._cell_atom_names = {}
      self._cell_nna_names = {}
    self._saved_mo_notes = None
    self._ao_notes_cache = {}
    self._bound_vtk_color_source = None
    self._esp_last_probed_mtime = None
    self._grid_esp_vtk_cache.clear()
    self._esp_3d_grid_cache.clear()
    self._esp_3d_grid_mtime = None
    self._vol_esp_sample_cache = None
    self._esp_actual_sign = 0
    self._set_esp_auto_checked(True)
    if (new is not None) and (self._color_source_mode() == 'ext') and (self._ext_color_data is not None):
      ext_xyz = self._ext_color_data.get('centers_xyz')
      new_xyz = np.array([c['xyz'] for c in new.centers], dtype=np.float64) if getattr(new, 'centers', None) else None
      if (ext_xyz is not None) and (new_xyz is not None):
        if (ext_xyz.shape != new_xyz.shape) or (not np.allclose(ext_xyz, new_xyz, atol=1e-2)):
          self._select_color_source_silent('none')
          self._prev_color_source = 'none'
    enabled = new is not None
    self.orbitalGroup.setEnabled(enabled)
    self.fileInfoAction.setEnabled(enabled)
    self.copyGridAction.setEnabled(enabled)
    if (self.fileInfoDialog is not None):
      if enabled:
        self.fileInfoDialog.set_info(new)
      else:
        self.fileInfoDialog.close()
    self._update_save_actions()
    self.MO = None
    self.xyz = None
    try:
      roots = new.roots
    except AttributeError:
      roots = [(0, 'Average')]
    self.rootButton.clear()
    for i,r in enumerate(roots):
      self.rootButton.addItem(r[1], r[0])
    has_so = bool(enabled and getattr(new, 'has_so', False))
    so_roots = getattr(new, 'so_roots', []) if has_so else []
    densities = available_densities(new) if enabled else ['State']
    self.rootGroup.setEnabled((len(roots) > 2) or has_so or (enabled and ((new.wf == 'PT2') or ('WFA' in densities))))
    self.densityTypeButton.blockSignals(True)
    self.densityTypeButton.clear()
    for d in densities:
      self.densityTypeButton.addItem(d)
    state_idx = self.densityTypeButton.findText('State (SF)' if has_so else 'State')
    if (state_idx < 0):
      state_idx = self.densityTypeButton.findText('Transition')
    if (state_idx >= 0):
      self.densityTypeButton.setCurrentIndex(state_idx)
    self.densityTypeButton.blockSignals(False)
    self.densityTypeButton_changed(self.densityTypeButton.currentIndex())
    self.densityTypeGroup.setEnabled(len(densities) > 1)
    self._reset_comp_filter_silent()
    self.filterGroup.setEnabled(bool(enabled and isinstance(new, Orbitals)))
    self.listDock.update_filter_enabled(bool(enabled and isinstance(new, Orbitals)))
    if (not enabled):
      self.dipole = None
      self._current_dipole = None
      self.dipoleButton.blockSignals(True)
      self.dipoleButton.setCurrentIndex(0)
      self.dipoleButton.blockSignals(False)
      self.dipoleGroup.setEnabled(False)
      self.dipoleButton.setToolTip(format_dipole_tooltip(None))
      self._update_ao_ui_state()
      self._update_periodic_ui_state()
      self.orbital = None
      self.haveBasis = False
      self.haveInpOrb = False
      self.irreplist = []
      self.spinlist = ['']
      self.type_setEnabled(False)
      self._update_esp_ui_visibility()
      self._update_esp_bar_visibility()
      self.set_typeButtonGroup()
      self.update_mosaic_button()
      self.update_qtaim_button()
      self.update_omega_button()
      if (self.mosaicWindow is not None):
        self.mosaicWindow.clear_cache(reset_selection=True)
        if (self.mosaicWindow.isVisible()):
          self.mosaicWindow.sync()
      if (self.qtaimWindow is not None):
        self.qtaimWindow.clear_results()
      return
    self.haveBasis = isinstance(new, Orbitals)
    self._update_periodic_ui_state()
    inporb_w = get_writer('inporb')
    self.haveInpOrb = (inporb_w is not None) and inporb_w.can_write(new, WriterContext(in_ao_view=False))
    self._update_ao_ui_state()
    # Select initial orbital
    self.initial_orbital()
    # Generate list of irreps
    irreplist = []
    for o in new.MO + new.MO_a + new.MO_b:
      s = o['sym']
      if (s not in irreplist):
        irreplist.append(s)
    if ('z' in irreplist):
      irreplist.remove('z')
    self.irreplist = irreplist
    # Generate list of spins
    base_dens = normalize_density_label(self.dens)
    if base_dens.startswith('Transition') or ((base_dens == 'WFA') and (len(new.MO_a) > 0)):
      spinlist = ['hole', 'particle']
    else:
      spinlist = []
      if (len(new.MO_a) > 0):
        spinlist.append('alpha')
      if (len(new.MO_b) > 0):
        spinlist.append('beta')
      if ((len(new.MO) > 0) and spinlist):
        spinlist.insert(0, u'—')
      if (not spinlist):
        spinlist = ['']
    self.spinlist = spinlist
    # Create the list of orbitals for notes
    self.build_notes()
    self.ready = False
    # Create molecule (nuclei)
    self.new_mol()
    # Create the box
    self.surface = None
    self.nodes = None
    self.new_box()
    self.toggle_names()
    self.update_dipole(render=False)
    not_reset = bool(new.source.is_overlay)
    if (self.box is not None):
      v = self.box.GetVisibility()
      set_actor_group_visibility(self.box, self._box_clones, True)
      self.reset_camera(not not_reset)
      set_actor_group_visibility(self.box, self._box_clones, v)
    else:
      self.reset_camera(not not_reset)
    self.ready = True
    self.vtk_update()

  @property
  def orbital(self):
    return self._orbital

  @orbital.setter
  def orbital(self, value):
    old = self._orbital
    self._orbital = value
    self._orbital_changed(value, old)

  def _orbital_changed(self, new, old):
    self._update_esp_ui_visibility()
    if self.isGrid and (self.orbitals is not None):
      self.update_dipole(render=False)
    if ((not getattr(self, '_syncing_omega', False)) and (self.omegaWindow is not None) and self.omegaWindow.isVisible()):
      self.omegaWindow.sync_selection_from_main()
    if (new == old):
      if ((new is not None) and (not self._tainted)):
        return
    self.signButton.setEnabled(not self.is_unsigned_density_orbital(new))
    self.build_surface()

  @property
  def MO(self):
    return self._MO

  @MO.setter
  def MO(self, value):
    try:
      old_orb = None
      if (self.orbital > 0):
        try:
          old_orb = self.MO[self.orbital-1]['coeff']
        except IndexError:
          pass
    except (TypeError, KeyError):
      pass
    self._MO = value
    if ((value is None) or (old_orb is None) or (self.orbital >= len(self.MO)) or not np.allclose(old_orb, self.MO[self.orbital-1]['coeff'])):
      self._tainted = True
    self.populate_orbitals()
    self._tainted = False

  @property
  def notes(self):
    return self._notes

  @notes.setter
  def notes(self, value):
    self._notes = value
    self._notes_changed(value)

  def _notes_changed(self, new):
    enabled = new is not None
    self.listDock.set_list()

  @property
  def xyz(self):
    return self._xyz

  @xyz.setter
  def xyz(self, value):
    self._xyz = value
    self._newgrid = True

  @property
  def surface(self):
    return self._surface_actor

  @surface.setter
  def surface(self, value):
    self._remove_actor_list('_surface_clones')
    self._surface_noncomm_pipes = []
    self._surface_clones_noncomm = False
    if (self._surface_actor is not None):
      self.ren.RemoveActor(self._surface_actor)
    self._surface_actor = value
    if (self._surface_actor is not None):
      self.ren.AddActor(self._surface_actor)
    elif (self._volume_pipe is not None):
      self._volume_pipe.set_visibility(False)
      self._volume_pipe.remove_clones(self.ren)
      self._vol_clone_sig = None
      self._vol_esp_sample_cache = None
    self._surface_changed(value)

  def _surface_changed(self, new):
    enabled = new is not None
    self.isovalueGroup.setEnabled(enabled)
    if os.environ.get('PEGAMOID_DISABLE_OPACITY', None):
      self.opacityGroup.setEnabled(False)
    else:
      self.opacityGroup.setEnabled(enabled)
    self.surfaceBox.setEnabled(enabled)
    self.signButton.setEnabled(enabled and (not self.is_unsigned_density_orbital()))
    self.espMapGroup.setEnabled(enabled)
    self.condGroup.setEnabled(self.orbitals is not None)
    if (not enabled):
      self._update_esp_bar_visibility()
    self._update_save_actions()
    self.screenshotAction.setEnabled(enabled)

  @property
  def nodes(self):
    return self._nodes_actor

  @nodes.setter
  def nodes(self, value):
    self._remove_actor_list('_nodes_clones')
    if (self._nodes_actor is not None):
      self.ren.RemoveActor(self._nodes_actor)
    self._nodes_actor = value
    if (self._nodes_actor is not None):
      self.ren.AddActor(self._nodes_actor)
    self._nodes_changed(value)

  def _nodes_changed(self, new):
    enabled = (new is not None) and (not self._is_complex_abs_phase_active())
    self.nodesBox.setEnabled(enabled)

  @property
  def mol(self):
    return self._mol_actor

  @mol.setter
  def mol(self, value):
    self._remove_actor_list('_mol_clones')
    self._remove_actor_list('_mol_interbond_actors')
    if (value is None):
      self._mol_interbond_mappers = []
    if (self._mol_actor is not None):
      self.ren.RemoveActor(self._mol_actor)
    self._mol_actor = value
    if (self._mol_actor is not None):
      self.ren.AddActor(self._mol_actor)
    self._mol_changed(value)

  def _mol_changed(self, new):
    enabled = new is not None
    self.moleculeGroup.setEnabled(enabled)

  @property
  def mol_nb(self):
    return self._mol_nb_actor

  @mol_nb.setter
  def mol_nb(self, value):
    self._remove_actor_list('_mol_nb_clones')
    if (self._mol_nb_actor is not None):
      self.ren.RemoveActor(self._mol_nb_actor)
    self._mol_nb_actor = value
    if (self._mol_nb_actor is not None):
      self.ren.AddActor(self._mol_nb_actor)

  @property
  def names(self):
    return self._names_actor

  @names.setter
  def names(self, value):
    if (self._names_actor is not None):
      self.ren.RemoveActor(self._names_actor)
    self._names_actor = value
    if (self._names_actor is not None):
      self.ren.AddActor(self._names_actor)
    self._names_changed(value)

  def _names_changed(self, new):
    enabled = new is not None
    self.namesBox.setEnabled(enabled)

  @property
  def box(self):
    return self._box_actor

  @box.setter
  def box(self, value):
    self._remove_actor_list('_box_clones')
    if (self._box_actor is not None):
      self.ren.RemoveActor(self._box_actor)
    self._box_actor = value
    if (self._box_actor is not None):
      self.ren.AddActor(self._box_actor)
    self._box_changed(value)

  def _box_changed(self, new):
    enabled = new is not None
    self.boxBox.setEnabled(enabled)

  @property
  def dipole(self):
    return self._dipole_actor

  @dipole.setter
  def dipole(self, value):
    if (self._dipole_actor is not None):
      self.ren.RemoveActor(self._dipole_actor)
    self._dipole_actor = value
    if (self._dipole_actor is not None):
      self.ren.AddActor(self._dipole_actor)

  @property
  def axes(self):
    return self._axes_actor

  @axes.setter
  def axes(self, value):
    if (self._axes_actor is not None):
      self.ren.RemoveActor(self._axes_actor)
    self._axes_actor = value
    if (self._axes_actor is not None):
      self.ren.AddActor(self._axes_actor)

  @property
  def panel(self):
    return self._panel_actor

  @panel.setter
  def panel(self, value):
    if (self._panel_actor is not None):
      self.ren.RemoveViewProp(self._panel_actor)
    self._panel_actor = value
    if (self._panel_actor is not None):
      self.ren.AddViewProp(self._panel_actor)
    self._panel_changed(value)

  def _panel_changed(self, new):
    enabled = new is not None

  @property
  def haveBasis(self):
    return self._haveBasis

  @haveBasis.setter
  def haveBasis(self, value):
    self._haveBasis = value
    self.boxSizeGroup.setEnabled(value)
    self.transformDock.set_enabled(value)
    self.gridPointsGroup.setEnabled(value)
    self.fitBoxAction.setEnabled(value)
    self.pasteGridAction.setEnabled(value)
    if (self.orbitals is None):
      self.gridPointsGroup.setEnabled(True)

  @property
  def haveInpOrb(self):
    return self._haveInpOrb

  @haveInpOrb.setter
  def haveInpOrb(self, value):
    self._haveInpOrb = value
    self._update_save_actions()

  @property
  def dens(self):
    return self._dens

  @dens.setter
  def dens(self, value):
    old = self._dens
    self._dens = value
    self._dens_changed(value, old)

  def _dens_changed(self, new, old):
    old_in_ao = (old in ('AO', 'Löwdin AO'))
    new_in_ao = (new in ('AO', 'Löwdin AO'))
    if ((self.orbitals is not None) and (self.MO is not None)):
      if ((not old_in_ao) and new_in_ao):
        self._saved_mo_notes = self.notes
      elif (old_in_ao and (self.notes is not None)):
        self._ao_notes_cache[(old, self.root)] = self.notes
    base_dens, is_so = parse_density_label(new)
    try:
      roots = self.orbitals.so_roots if is_so else self.orbitals.roots
    except AttributeError:
      roots = [(0, 'Average')]
    have_tdm_mat = getattr(self.orbitals, 'have_so_tdm' if is_so else 'have_tdm', None)
    if new_in_ao:
      has_sym = (self.orbitals is not None) and hasattr(self.orbitals, 'N_bas') and (len(self.orbitals.N_bas) > 1)
      if has_sym:
        items = [('sym', 'Symmetry-adapted'), ('atom', 'Atom-centered')]
      else:
        items = [('atom', 'Atom-centered')]
    elif (base_dens in ['State', 'Spin']):
      items = roots
    elif (base_dens.split()[0] in ['Difference', 'Transition']):
      rootids = []
      for r in roots:
        i = r[1].find(':')
        if (i > 0):
          rootids.append(r[0])
      items = []
      is_tr = (base_dens.split()[0] == 'Transition')
      if is_tr and getattr(self.orbitals, 'nto_only', False):
        items = roots
      else:
        for i, r1 in enumerate(rootids):
          for r2 in rootids[i+1:]:
            if (is_tr and (have_tdm_mat is not None) and (not have_tdm_mat[r1-1, r2-1])):
              continue
            items.append(((r1, r2), u'{0} → {1}'.format(r1, r2)))
    elif (base_dens == 'WFA'):
      items = enumerate(self.orbitals.wfa_orbs)
    else:
      items = roots
    if (new != old):
      self._tainted = True
    self._update_ao_ui_state()
    old_root = self.rootButton.currentText()
    prev_root_data = self._root
    self.rootButton.blockSignals(True)
    self.rootButton.clear()
    for r in items:
      self.rootButton.addItem(r[1], r[0])
    index = self.rootButton.findText(old_root)
    if (index < 0) and isinstance(prev_root_data, int) and (base_dens in ('State', 'Spin')):
      index = self.rootButton.findData(prev_root_data)
    if (index < 0) and (prev_root_data is not None):
      for idx_cb in range(self.rootButton.count()):
        d_cb = self.rootButton.itemData(idx_cb)
        try:
          d_cb = d_cb.toPyObject()
        except AttributeError:
          pass
        if (d_cb == prev_root_data):
          index = idx_cb
          break
    if (index >= 0):
      self.rootButton.setCurrentIndex(index)
    self.rootButton.blockSignals(False)
    index = self.rootButton.currentIndex()
    try:
      self.root = self.rootButton.itemData(index).toPyObject()
    except AttributeError:
      self.root = self.rootButton.itemData(index)

  @property
  def root(self):
    return self._root

  @root.setter
  def root(self, value):
    old = self._root
    self._root = value
    self._root_changed(value, old)

  def _root_changed(self, new, old):
    if (self.MO is None):
      return
    if ((self._computeVolumeThread is not None) and self._computeVolumeThread.isRunning()):
      self.interrupt.put(True)
      self._computeVolumeThread.wait()
      self.interrupt.put(False)
    if (self.is_ao_view() and (old in ('sym', 'atom')) and (old != new) and (self.notes is not None)):
      self._ao_notes_cache[(self.dens, old)] = self.notes
    try:
      self.orbitals.get_orbitals(self.dens, new)
    except KeyError:
      self.orbitals.MO = []
      self.orbitals.MO_a = []
      self.orbitals.MO_b = []
      self.orbitals.current_orbs = None
      self.show_error('Data could not be found. Has the file been modified since it was opened?')
    irreplist = []
    for o in self.orbitals.MO + self.orbitals.MO_a + self.orbitals.MO_b:
      s = o['sym']
      if (s not in irreplist):
        irreplist.append(s)
    if ('z' in irreplist):
      irreplist.remove('z')
    self._updating_root = True
    try:
      self.irreplist = irreplist
    finally:
      self._updating_root = False
    if self.is_ao_view():
      n_key = (self.dens, new)
      cached_notes = self._ao_notes_cache.get(n_key)
      if ((cached_notes is not None) and (len(cached_notes) == len(self.orbitals.MO))):
        self.notes = cached_notes
      else:
        self.build_ao_notes()
        self._ao_notes_cache[n_key] = self.notes
    elif (self._saved_mo_notes is not None):
      self.notes = self._saved_mo_notes
      self._saved_mo_notes = None
    base_dens = normalize_density_label(self.dens)
    if (base_dens.startswith('Transition')):
      spinlist = ['hole', 'particle']
    elif ((base_dens == 'WFA') and (len(self.orbitals.MO_a) > 0)):
      spinlist = ['hole', 'particle']
    else:
      try:
        spinlist = []
        if (len(self.orbitals.MO_a) > 0):
          spinlist.append('alpha')
        if (len(self.orbitals.MO_b) > 0):
          spinlist.append('beta')
        if ((len(self.orbitals.MO) > 0) and spinlist):
          spinlist.insert(0, u'—')
        if (not spinlist):
          spinlist = ['']
      except Exception:
        spinlist = ['']
    self._spin_selected_flag = False
    if (set(spinlist) != set(self.spinlist)):
      self.spinlist = spinlist
    if (not self._spin_selected_flag):
      self.spin_select(self.spin)
    inporb_w = get_writer('inporb')
    self.haveInpOrb = (inporb_w is not None) and inporb_w.can_write(self.orbitals, self._writer_context())
    self.update_dipole(render=self.ready)
    if (self.ready and (self.surface is not None)):
      self.set_panel()

  @property
  def irrep(self):
    return self._irrep

  @irrep.setter
  def irrep(self, value):
    old = self._irrep
    self._irrep = value
    if (value):
      self._prev_irrep = value
    if ((value != old) and (not getattr(self, '_updating_root', False))):
      self.populate_orbitals()

  @property
  def irreplist(self):
    return self._irreplist

  @irreplist.setter
  def irreplist(self, value):
    self._irreplist = value
    prev = self._prev_irrep
    self.irrepButton.clear()
    self.irrepButton.addItem('All')
    enabled = len(value) > 1
    if (enabled):
      for i,v in enumerate(value):
        self.irrepButton.addItem(v)
        if (v == prev):
          self.irrepButton.setCurrentIndex(i+1)
    self.irrepGroup.setEnabled(enabled)

  @property
  def nosym(self):
    return len(self.irreplist) <= 1

  @property
  def spin(self):
    return self._spin

  @spin.setter
  def spin(self, value):
    self._spin = value
    if (value):
      self._prev_spin = value
    self.spin_select(value)

  def spin_select(self, value):
    self._spin_selected_flag = True
    if (self.orbitals is None):
      return
    if (value in ['alpha', 'particle']):
      self.MO = self.orbitals.MO_a
    elif (value in ['beta', 'hole']):
      self.MO = self.orbitals.MO_b
    else:
      self.MO = self.orbitals.MO

  @property
  def spinlist(self):
    return self._spinlist

  @spinlist.setter
  def spinlist(self, value):
    self._spinlist = value
    self.spinButton.blockSignals(True)
    self.spinButton.clear()
    item = 0
    for i,v in enumerate(value):
      self.spinButton.addItem(v)
      if (v == self._prev_spin):
        item = i
    self.spinButton.blockSignals(False)
    self.spinButton.setCurrentIndex(-1)
    self.spinButton.setCurrentIndex(item)
    enabled = len(value) > 1
    self.spinButton.setEnabled(enabled)

  @property
  def isovalue(self):
    return self._isovalue

  @isovalue.setter
  def isovalue(self, value):
    old = self._isovalue
    self._isovalue = value
    self._isovalue_changed(value, old)

  def _isovalue_changed(self, new, old):
    logrange = np.log(self._maxval/self._minval)
    reldist = np.log(new/self._minval)/logrange
    slider_value = round(self.isovalueSlider.minimum() + reldist * (self.isovalueSlider.maximum() - self.isovalueSlider.minimum()))
    self.isovalueSlider.blockSignals(True)
    self.isovalueSlider.setValue(slider_value)
    self.isovalueSlider.blockSignals(False)
    if (not self.isovalueBox.hasFocus()):
      fix_box(self.isovalueBox, '{0:.4g}'.format(new))
    if (self.surface is not None):
      contour = get_input_type(self.surface.GetMapper(), IMAGE_CONTOUR_TYPES)
      if self.is_unsigned_density_orbital():
        val = (True, False)
      else:
        _, pos_on, neg_on = self.get_effective_sign_spec()
        val = (pos_on, neg_on)
      contour.SetNumberOfContours(np.count_nonzero(val))
      i = 0
      if (val[0]):
        contour.SetValue(i, new)
        i += 1
      if (val[1]):
        contour.SetValue(i, -new)
      if self.is_esp_colors_active():
        self._sync_vtk_probed_surface()
      if (getattr(self, 'textureDock', None) is not None) and self.textureDock.is_volume_mode:
        self.sync_volume_representation(render=False)
      self.vtk_update()

  @property
  def opacity(self):
    return self._opacity

  @opacity.setter
  def opacity(self, value):
    old = self._opacity
    self._opacity = value
    self._opacity_changed(value, old)

  def _opacity_changed(self, new, old):
    if (new == old):
      return
    slider_value = round(self.opacitySlider.minimum() + new * (self.opacitySlider.maximum() + self.opacitySlider.minimum()))
    self.opacitySlider.blockSignals(True)
    self.opacitySlider.setValue(slider_value)
    self.opacitySlider.blockSignals(False)
    if (not self.opacityBox.hasFocus()):
      fix_box(self.opacityBox, '{0:.2f}'.format(new))
    if (self.surface is None):
      return
    set_opacity_wrapper(self.surface, new)
    if (getattr(self, 'textureDock', None) is not None) and self.textureDock.is_volume_mode:
      self.sync_volume_representation(render=False)
    self.vtk_update()

  @property
  def boxSize(self):
    return self._boxSize

  @boxSize.setter
  def boxSize(self, value):
    old = self._boxSize
    self._boxSize = value
    self._boxSize_changed(value, old)

  def _boxSize_changed(self, new, old):
    if (new == old):
      return
    self.boxSizeBox.setText('def')
    self.boxSizeBox.editingFinished.emit()
    if (self.boxSize is not None):
      self.build_grid()

  @property
  def transform(self):
    return self._transform

  @transform.setter
  def transform(self, value):
    old = self._transform
    self._transform = value
    self._transform_changed(value, old)

  def _transform_changed(self, new, old):
    if (new == old):
      return
    self.transformDock.set_boxes(new)
    if (self.transform is not None):
      self.build_grid()

  @property
  def gridPoints(self):
    return self._gridPoints

  @gridPoints.setter
  def gridPoints(self, value):
    old = self._gridPoints
    self._gridPoints = value
    self._gridPoints_changed(value, old)

  def _gridPoints_changed(self, new, old):
    if ((new == old) or (new is None)):
      return
    self.gridPointsBox.setText('def')
    self.gridPointsBox.editingFinished.emit()
    self.build_grid()

  #=========

  def save_settings(self):
    self.settings.setValue('size', self.window_size_for_save())
    for dock in list(getattr(self, '_default_float_docks', ())):
      if (not dock.isVisible()) and (not dock.isFloating()):
        dock.setFloating(True)
    self.settings.setValue('state', self.saveState())
    if (self.qtaimWindow is not None):
      self.qtaimWindow.save_window_settings()
    if (self.mosaicWindow is not None):
      self.mosaicWindow.save_window_settings()
    if (self.omegaWindow is not None):
      self.omegaWindow.save_window_settings()
    self.settings.setValue('collapsed_options', self.collapseButton.isChecked())
    self.settings.setValue('auto_align', self.autoAlignAction.isChecked())
    self.settings.setValue('orthographic', self.orthographicAction.isChecked())
    self.settings.setValue('antialiasing', self.antialiasAction.isChecked())
    self.settings.setValue('axis_widget', self.axisWidgetAction.isChecked())
    self.settings.setValue('use_scratch', self.use_scratch)
    self.settings.setValue('scratch_size', str(self.scratchsize['max']))
    self.settings.setValue('compute_backend', self.compute_backend)
    self.settings.setValue('threads', self.compute_threads)
    if (self.moleculeButton.currentIndex() == 2):
      mol_type_save = self.moleculeButton.itemText(self._last_std_molecule_rep)
    else:
      mol_type_save = self.moleculeButton.currentText()
    self.settings.setValue('molecule_type', mol_type_save)
    self.settings.setValue('names', self.namesBox.checkState() == Qt.Checked)
    self.settings.setValue('opacity', self.opacity)
    self.settings.setValue('nodal_surface', self.nodesBox.isChecked())
    self.settings.setValue('box', self.boxBox.isChecked())
    self.settings.setValue('grid_points', str(self.gridPoints))
    self.settings.setValue('sorted', self.sortedBox.isChecked())
    self.settings.setValue('lowdin', self.lowdinBox.isChecked())
    self.settings.setValue('numerical_laplacian', self.num_laplacian)
    self.settings.beginGroup('Texture')
    self.settings.setValue('ambient', self.textureDock.ambient)
    self.settings.setValue('diffuse', self.textureDock.diffuse)
    self.settings.setValue('dpower', self.textureDock.dpower)
    self.settings.setValue('specular', self.textureDock.specular)
    self.settings.setValue('power', self.textureDock.power)
    self.settings.setValue('shift', self.textureDock.shift)
    self.settings.setValue('transparency', self.textureDock.transparency)
    self.settings.setValue('fresnel', self.textureDock.fresnel)
    self.settings.setValue('refraction', self.textureDock.refraction)
    self.settings.setValue('blur', self.textureDock.blur)
    self.settings.setValue('vol_ambient', self.textureDock.vol_ambient)
    self.settings.setValue('vol_diffuse', self.textureDock.vol_diffuse)
    self.settings.setValue('vol_specular', self.textureDock.vol_specular)
    self.settings.setValue('vol_power', self.textureDock.vol_power)
    self.settings.setValue('vol_transparency', self.textureDock.vol_transparency)
    self.settings.setValue('vol_fuzziness', self.textureDock.vol_fuzziness)
    self.settings.setValue('vol_grad_opacity', self.textureDock.vol_grad_opacity)
    self.settings.setValue('vol_unit_dist', self.textureDock.vol_unit_dist)
    self.settings.setValue('interpolation', ('Flat', 'Smooth')[self.textureDock.surface_interpolation])
    self.settings.setValue('vol_interpolation', ('None', 'Linear', 'Cubic')[self.textureDock.vol_interpolation])
    self.settings.setValue('representation', self.textureDock.representationButton.currentText())
    self.settings.setValue('size', self.textureDock.size)
    self.settings.setValue('negcolor', ' '.join([str(i) for i in self.textureDock.negcolor]))
    self.settings.setValue('zerocolor', ' '.join([str(i) for i in self.textureDock.zerocolor]))
    self.settings.setValue('poscolor', ' '.join([str(i) for i in self.textureDock.poscolor]))
    self.settings.setValue('negicolor', ' '.join([str(i) for i in self.textureDock.negicolor]))
    self.settings.setValue('posicolor', ' '.join([str(i) for i in self.textureDock.posicolor]))
    self.settings.setValue('specularcolor', ' '.join([str(i) for i in self.textureDock.specularcolor]))
    self.settings.endGroup()
    self.settings.setValue('bgcolor', ' '.join([str(i) for i in background_color['?']]))
    self.settings.setValue('bgFcolor', ' '.join([str(i) for i in background_color['F']]))
    self.settings.setValue('bgIcolor', ' '.join([str(i) for i in background_color['I']]))
    self.settings.setValue('bg1color', ' '.join([str(i) for i in background_color['1']]))
    self.settings.setValue('bg2color', ' '.join([str(i) for i in background_color['2']]))
    self.settings.setValue('bg3color', ' '.join([str(i) for i in background_color['3']]))
    self.settings.setValue('bgScolor', ' '.join([str(i) for i in background_color['S']]))
    self.settings.setValue('bgDcolor', ' '.join([str(i) for i in background_color['D']]))
    self.settings.setValue('bgtype', self.bgcolorbytype)
    light = self.ren.GetLights().GetItemAsObject(0)
    self.settings.setValue('light1', ' '.join([str(i) for i in [*light.GetPosition(), light.GetIntensity()]]))
    light = self.ren.GetLights().GetItemAsObject(1)
    self.settings.setValue('light2', ' '.join([str(i) for i in [*light.GetPosition(), light.GetIntensity()]]))
    light = self.ren.GetLights().GetItemAsObject(2)
    self.settings.setValue('light3', ' '.join([str(i) for i in [*light.GetPosition(), light.GetIntensity()]]))
    if (self.screenshot):
      self.settings.beginGroup('Screenshots')
      self.settings.setValue('transparent', self.screenshot.transparentBox.isChecked())
      self.settings.setValue('panel', self.screenshot.panelBox.isChecked())
      self.settings.setValue('width', '' if (self.screenshot.custom_width is None) else self.screenshot.custom_width)
      self.settings.setValue('height', '' if (self.screenshot.custom_height is None) else self.screenshot.custom_height)
      self.settings.endGroup()
    if ((self.mosaicWindow is not None) and (self.mosaicWindow.screenshot is not None)):
      self.settings.beginGroup('Screenshots')
      if (not self.screenshot):
        self.settings.setValue('transparent', self.mosaicWindow.screenshot.transparentBox.isChecked())
        self.settings.setValue('panel', self.mosaicWindow.screenshot.panelBox.isChecked())
      self.settings.setValue('mosaic_tile_height', self.mosaicWindow.screenshot.tile_height)
      self.settings.endGroup()
    if ((not self.screenshot) and (self.qtaimWindow is not None) and (self.qtaimWindow.screenshot is not None)):
      self.settings.beginGroup('Screenshots')
      self.settings.setValue('transparent', self.qtaimWindow.screenshot.transparentBox.isChecked())
      self.settings.setValue('panel', self.qtaimWindow.screenshot.panelBox.isChecked())
      self.settings.setValue('width', '' if (self.qtaimWindow.screenshot.custom_width is None) else self.qtaimWindow.screenshot.custom_width)
      self.settings.setValue('height', '' if (self.qtaimWindow.screenshot.custom_height is None) else self.qtaimWindow.screenshot.custom_height)
      self.settings.endGroup()

  def restore_settings(self):
    # PySide does not support the "type" option for QSettings.value()
    self.collapseButton.setChecked(qt_to_bool(self.settings.value('collapsed_options', 'false')))
    self.autoAlignAction.setChecked(qt_to_bool(self.settings.value('auto_align', 'false')))
    self.orthographicAction.setChecked(qt_to_bool(self.settings.value('orthographic', 'false')))
    self.orthographic(self.orthographicAction.isChecked())
    self.antialiasAction.setChecked(qt_to_bool(self.settings.value('antialiasing', 'false')))
    self.toggleAA(self.antialiasAction.isChecked())
    self.axisWidgetAction.setChecked(qt_to_bool(self.settings.value('axis_widget', 'true')))
    self.toggle_axis_widget(self.axisWidgetAction.isChecked())
    self.use_scratch = qt_to_bool(self.settings.value('use_scratch', 'true'))
    self.scratchsize['max'] = qt_to_py(self.settings.value('scratch_size', '1073741824'), int) # 1GiB
    maxscratch = parse_size(os.environ.get('PEGAMOID_MAXSCRATCH'))
    if (maxscratch is not None):
      self.scratchsize['max'] = maxscratch
    self.toggle_cache(self.use_scratch)
    saved_backend = qt_to_py(self.settings.value('compute_backend', 'auto'), str)
    env_backend = os.environ.get('PEGAMOID_BACKEND')
    self.compute_backend = normalize_backend_name(env_backend if env_backend else saved_backend)
    def_t = default_threads()
    saved_threads = parse_threads(qt_to_py(self.settings.value('threads', str(def_t)), str))
    env_threads = parse_threads(os.environ.get('PEGAMOID_THREADS'))
    self.compute_threads = env_threads if (env_threads is not None) else (saved_threads if (saved_threads is not None) else def_t)
    set_compute_options(self.compute_backend, self.compute_threads)
    saved_mol_type = qt_to_py(self.settings.value('molecule_type', ''), str)
    if (saved_mol_type != 'QTAIM'):
      index = self.moleculeButton.findText(saved_mol_type)
      if (index in (0, 1, 3, 4)):
        self._last_std_molecule_rep = index
        self.moleculeButton.setCurrentIndex(index)
    self.namesBox.setChecked(qt_to_bool(self.settings.value('names', 'false')))
    self.opacity = qt_to_py(self.settings.value('opacity', '1.0'), float)
    self.nodesBox.setChecked(qt_to_bool(self.settings.value('nodal_surface', 'false')))
    self.boxBox.setChecked(qt_to_bool(self.settings.value('box', 'false')))
    self.gridPointsBox.setText(qt_to_py(self.settings.value('grid_points', '30'), str))
    self.gridPointsBox.editingFinished.emit()
    self.sortedBox.setChecked(qt_to_bool(self.settings.value('sorted', 'false')))
    self.set_show_lowdin(qt_to_bool(self.settings.value('lowdin', 'false')))
    self.num_laplacian = bool(os.environ.get('PEGAMOID_NUMERICAL_LAPLACIAN', '')) or qt_to_bool(self.settings.value('numerical_laplacian', 'false'))
    self.settings.beginGroup('Texture')
    self.textureDock.ambient = qt_to_py(self.settings.value('ambient', '0.0'), float)
    self.textureDock.diffuse = qt_to_py(self.settings.value('diffuse', '0.7'), float)
    self.textureDock.dpower = qt_to_py(self.settings.value('dpower', '1.0'), float)
    self.textureDock.specular = qt_to_py(self.settings.value('specular', '0.7'), float)
    self.textureDock.power = qt_to_py(self.settings.value('power', '3.0'), float)
    self.textureDock.shift = qt_to_py(self.settings.value('shift', '0.0'), float)
    self.textureDock.transparency = qt_to_py(self.settings.value('transparency', '0.0'), float)
    self.textureDock.fresnel = qt_to_py(self.settings.value('fresnel', '0.0'), float)
    self.textureDock.refraction = qt_to_py(self.settings.value('refraction', '0.0'), float)
    self.textureDock.blur = qt_to_py(self.settings.value('blur', '0.0'), float)
    self.textureDock.vol_ambient = qt_to_py(self.settings.value('vol_ambient', '0.3'), float)
    self.textureDock.vol_diffuse = qt_to_py(self.settings.value('vol_diffuse', '0.75'), float)
    self.textureDock.vol_specular = qt_to_py(self.settings.value('vol_specular', '0.25'), float)
    self.textureDock.vol_power = qt_to_py(self.settings.value('vol_power', '25.0'), float)
    self.textureDock.vol_transparency = qt_to_py(self.settings.value('vol_transparency', '0.25'), float)
    self.textureDock.vol_fuzziness = qt_to_py(self.settings.value('vol_fuzziness', '0.3'), float)
    self.textureDock.vol_grad_opacity = qt_to_py(self.settings.value('vol_grad_opacity', '0.15'), float)
    self.textureDock.vol_unit_dist = qt_to_py(self.settings.value('vol_unit_dist', '0.8'), float)
    surf_interp_name = qt_to_py(self.settings.value('interpolation', ''), str)
    if (surf_interp_name in ('Flat', 'Smooth')):
      self.textureDock.interpolation = ('Flat', 'Smooth').index(surf_interp_name)
    vol_interp_name = qt_to_py(self.settings.value('vol_interpolation', ''), str)
    if (vol_interp_name in ('None', 'Linear', 'Cubic')):
      self.textureDock.vol_interpolation = ('None', 'Linear', 'Cubic').index(vol_interp_name)
    index = self.textureDock.representationButton.findText(qt_to_py(self.settings.value('representation', ''), str))
    if (index >= 0):
      self.textureDock.representationButton.setCurrentIndex(index)
    self.textureDock.sizeBox.setValue(qt_to_py(self.settings.value('size', 1), int))
    negcolor = qt_to_py(self.settings.value('negcolor'), str)
    if (negcolor != 'None'):
      self.textureDock.negcolor = tuple(map(float, negcolor.split()))
    zerocolor = qt_to_py(self.settings.value('zerocolor'), str)
    if (zerocolor != 'None'):
      self.textureDock.zerocolor = tuple(map(float, zerocolor.split()))
    poscolor = qt_to_py(self.settings.value('poscolor'), str)
    if (poscolor != 'None'):
      self.textureDock.poscolor = tuple(map(float, poscolor.split()))
    negicolor = qt_to_py(self.settings.value('negicolor'), str)
    if (negicolor != 'None'):
      self.textureDock.negicolor = tuple(map(float, negicolor.split()))
    posicolor = qt_to_py(self.settings.value('posicolor'), str)
    if (posicolor != 'None'):
      self.textureDock.posicolor = tuple(map(float, posicolor.split()))
    specularcolor = qt_to_py(self.settings.value('specularcolor'), str)
    if (specularcolor != 'None'):
      self.textureDock.specularcolor = tuple(map(float, specularcolor.split()))
    self.settings.endGroup()
    bgcolor = qt_to_py(self.settings.value('bgcolor'), str)
    if (bgcolor != 'None'):
      background_color['?'] = tuple(map(float, bgcolor.split()))
    bgFcolor = qt_to_py(self.settings.value('bgFcolor'), str)
    if (bgFcolor != 'None'):
      background_color['F'] = tuple(map(float, bgFcolor.split()))
    bgIcolor = qt_to_py(self.settings.value('bgIcolor'), str)
    if (bgIcolor != 'None'):
      background_color['I'] = tuple(map(float, bgIcolor.split()))
    bg1color = qt_to_py(self.settings.value('bg1color'), str)
    if (bg1color != 'None'):
      background_color['1'] = tuple(map(float, bg1color.split()))
    bg2color = qt_to_py(self.settings.value('bg2color'), str)
    if (bg2color != 'None'):
      background_color['2'] = tuple(map(float, bg2color.split()))
    bg3color = qt_to_py(self.settings.value('bg3color'), str)
    if (bg3color != 'None'):
      background_color['3'] = tuple(map(float, bg3color.split()))
    bgScolor = qt_to_py(self.settings.value('bgScolor'), str)
    if (bgScolor != 'None'):
      background_color['S'] = tuple(map(float, bgScolor.split()))
    bgDcolor = qt_to_py(self.settings.value('bgDcolor'), str)
    if (bgDcolor != 'None'):
      background_color['D'] = tuple(map(float, bgDcolor.split()))
    self.bgcolorbytype = qt_to_bool(self.settings.value('bgtype', 'true'))
    light1 = qt_to_py(self.settings.value('light1'), str)
    if (light1 != 'None'):
      values = tuple(map(float, light1.split()))
      light = self.ren.GetLights().GetItemAsObject(0)
      light.SetPosition(values[0:3])
      light.SetIntensity(values[3])
    light2 = qt_to_py(self.settings.value('light2'), str)
    if (light2 != 'None'):
      values = tuple(map(float, light2.split()))
      light = self.ren.GetLights().GetItemAsObject(1)
      light.SetPosition(values[0:3])
      light.SetIntensity(values[3])
    light3 = qt_to_py(self.settings.value('light3'), str)
    if (light3 != 'None'):
      values = tuple(map(float, light3.split()))
      light = self.ren.GetLights().GetItemAsObject(2)
      light.SetPosition(values[0:3])
      light.SetIntensity(values[3])
    saved_size = qt_to_qsize(self.settings.value('size'))
    self._restored_size = saved_size
    self._saved_window_size = QSize(saved_size) if (saved_size is not None) else None
    if (saved_size is not None):
      self.resize(saved_size)
    state = self.settings.value('state')
    restored_state = False
    if (state):
      try:
        restored_state = bool(self.restoreState(state))
      except TypeError:
        restored_state = bool(self.restoreState(state.toByteArray()))
    self._restored_state = restored_state
    if restored_state:
      self._default_float_docks.clear()
    if (saved_size is not None):
      self.resize(saved_size)

  def light_pos(self, elevation, azimuth):
    return light_pos(elevation, azimuth)

  def light_invpos(self, x, y, z):
    v = np.array([x, y, z])
    v /= np.linalg.norm(v)
    e = np.rad2deg(np.arcsin(v[1]))
    a = np.rad2deg(np.arctan2(v[0], v[2]))
    return (e, a)

  def clear(self):
    self._clear_qtaim_mol(revert_combo=True)
    self._cond_atoms = set()
    self._sync_cond_atoms_box()
    self._remove_cond_highlight_actor()
    self.filename = None
    self.orbitals = None
    self.MO = None
    self.notes = None
    self.surface = None
    self.nodes = None
    self.mol = None
    self.mol_nb = None
    self.names = None
    self.box = None
    self.dipole = None
    self._current_dipole = None
    self._dipole_pref = 'none'
    self.axes = None
    self.panel = None
    self._surface_geom_port = None
    self._phase_surface_filter = None
    self._complex_volume_data = None
    self._complex_phase = None
    self._active_complex_comp = None
    self._set_sign_combo_mode(False)
    self._periodic_norm_filter = None
    self._periodic_nodes_norm_filter = None
    self._cell_counts = (1, 1, 1)
    self._cell_atom_names = {}
    self._cell_nna_names = {}
    self._update_periodic_ui_state()
    self._esp_to_grid_filter = None
    self._esp_probe_filter = None
    self._esp_surface_filter = None
    self._bound_vtk_color_source = None
    self._esp_last_probed_mtime = None
    self._grid_esp_vtk_cache.clear()
    self._esp_3d_grid_cache.clear()
    self._esp_3d_grid_mtime = None
    self._vol_esp_sample_cache = None
    self._ext_color_data = None
    self._prev_color_source = 'none'
    self._refresh_color_source_combo(select_mode='none')
    self._update_esp_ui_visibility()
    self._update_esp_bar_visibility()
    self.ren.SetBackground(*background_color['?'])
    self.vtk_update()

  def _confirm_re_im_pairing(self, message, title='Complex orbitals'):
    if (self._remember_re_im_choice is not None):
      return bool(self._remember_re_im_choice)
    cb = QCheckBox('Remember choice for this session')
    msg = QMessageBox(self)
    msg.setIcon(QMessageBox.Question)
    msg.setWindowTitle(title)
    msg.setText(message)
    msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
    msg.setDefaultButton(QMessageBox.Yes)
    msg.setCheckBox(cb)
    ans = (exec_qt(msg) == QMessageBox.Yes)
    if cb.isChecked():
      self._remember_re_im_choice = ans
    del msg
    return ans

  def _resolve_explicit_re_im_order(self, f1, f2, from_dialog=False):
    re_f, im_f, confident = order_re_im_pair(f1, f2)
    if confident or (not from_dialog):
      return (re_f, im_f)
    b1 = os.path.basename(str(f1))
    b2 = os.path.basename(str(f2))
    choices = [
      u'Real: {0}  |  Imaginary: {1}'.format(b1, b2),
      u'Real: {0}  |  Imaginary: {1}'.format(b2, b1),
    ]
    chosen, ok = QInputDialog.getItem(
      self, 'Assign real and imaginary files',
      'Could not infer real/imaginary roles from filenames.\nSelect assignment:',
      choices, 0, False,
    )
    if (not ok) or (chosen not in choices):
      return (None, None)
    return (f1, f2) if (choices.index(chosen) == 0) else (f2, f1)

  def _start_file_read(self, filename, ftype, paired_im_filename=None,
                       basis_filename=None, basis_ftype=None,
                       strict_pair=False, fallback_filename=None):
    self._filename = filename
    self.setStatus('Reading...')
    if (self._fileReadThread is not None):
      self._fileReadThread.wait()
    self._fileReadThread = FileRead(
      self,
      filename=filename,
      ftype=ftype,
      paired_im_filename=paired_im_filename,
      basis_filename=basis_filename,
      basis_ftype=basis_ftype,
      strict_pair=strict_pair,
      fallback_filename=fallback_filename,
    )
    self._fileReadThread.disable_list = [self.loadAction, self.saveMenu, self.clearAction, self.fileButton]
    self._fileReadThread.finished.connect(self.file_read)
    self._fileReadThread.start()

  def load_files(self, paths, explicit_multi=False, from_dialog=False):
    clean = [str(p) for p in (paths or ()) if p]
    if (not clean):
      return False
    if (len(clean) > 3):
      self.show_error('At most 3 files can be opened simultaneously (e.g. an HDF5 basis file plus real and imaginary InpOrb files).')
      return False
    for p in clean:
      ft = self.detect_format(p)
      if (ft is None):
        self.show_error('File {0} not found'.format(p))
        return False
      rd = get_reader(ft)
      if ((ft == 'unknown') or (rd is None)):
        self.show_error('Format of {0} not recognized'.format(p))
        return False

    ordered = order_cli_file_list(clean)
    ftypes = [self.detect_format(p) for p in ordered]
    readers = [get_reader(ft) for ft in ftypes]

    if (len(ordered) == 3):
      if (not ((readers[0].kind == 'orbitals') and (ftypes[1] == ftypes[2]) and (ftypes[1] == 'inporb'))):
        self.show_error('Opening 3 files requires one basis/HDF5 file and two matching real/imaginary InpOrb files.')
        return False
      re_f, im_f = self._resolve_explicit_re_im_order(ordered[1], ordered[2], from_dialog=from_dialog)
      if (re_f is None):
        return False
      self._start_file_read(
        re_f, ftypes[1], paired_im_filename=im_f,
        basis_filename=ordered[0], basis_ftype=ftypes[0], strict_pair=True,
      )
      return True

    if (len(ordered) == 2):
      if (readers[0].kind == 'orbitals') and (readers[1].kind == 'overlay'):
        if (ftypes[1] in PAIRABLE_FORMATS):
          role, comp = detect_re_im_companion(ordered[1], detect_fn=self.detect_format)
          if (comp is not None):
            re_cand, im_cand = (ordered[1], comp) if (role == 're') else (comp, ordered[1])
            ans = self._confirm_re_im_pairing(
              u'Companion file "{0}" detected for "{1}".\nLoad both as paired real and imaginary orbitals?'.format(
                os.path.basename(comp), os.path.basename(ordered[1])
              )
            )
            if ans:
              self._start_file_read(
                re_cand, ftypes[1], paired_im_filename=im_cand,
                basis_filename=ordered[0], basis_ftype=ftypes[0],
                strict_pair=False, fallback_filename=ordered[1],
              )
              return True
        self._start_file_read(
          ordered[1], ftypes[1], basis_filename=ordered[0], basis_ftype=ftypes[0],
        )
        return True
      if (ftypes[0] == ftypes[1]) and (ftypes[0] in PAIRABLE_FORMATS):
        if (readers[0].kind == 'overlay'):
          ok, err = readers[0].can_overlay_on(self.orbitals)
          if (not ok):
            self.show_error(err)
            return False
        re_f, im_f = self._resolve_explicit_re_im_order(ordered[0], ordered[1], from_dialog=from_dialog)
        if (re_f is None):
          return False
        self._start_file_read(re_f, ftypes[0], paired_im_filename=im_f, strict_pair=True)
        return True
      self.show_error(
        'Cannot open {0} and {1} together: expected either a basis file + InpOrb overlay, or a matching real/imaginary pair of {2} files.'.format(
          os.path.basename(ordered[0]), os.path.basename(ordered[1]), ', '.join(PAIRABLE_FORMATS)
        )
      )
      return False

    new = ordered[0]
    ftype = ftypes[0]
    reader = readers[0]
    if (reader.kind == 'overlay'):
      ok, err = reader.can_overlay_on(self.orbitals)
      if (not ok):
        self.show_error(err)
        return False

    asked_paths = set()
    cur = self.orbitals
    if (
      (cur is not None)
      and (getattr(cur, 'source', None) is not None)
      and ('paired_im_filepath' not in cur.source.extras)
      and (cur.source.format_id == ftype)
      and (ftype in PAIRABLE_FORMATS)
      and cur.source.filepath
      and os.path.isfile(cur.source.filepath)
      and (os.path.abspath(cur.source.filepath) != os.path.abspath(new))
    ):
      r_cur = infer_re_im_role(cur.source.filepath)
      r_new = infer_re_im_role(new)
      if ({r_cur, r_new} == {'re', 'im'}):
        re_seq, im_seq, _ = order_re_im_pair(cur.source.filepath, new)
        asked_paths.add(os.path.abspath(cur.source.filepath))
        ans = self._confirm_re_im_pairing(
          u'Combine "{0}" with currently loaded "{1}" as paired real and imaginary data?'.format(
            os.path.basename(new), os.path.basename(cur.source.filepath)
          )
        )
        if ans:
          self._start_file_read(
            re_seq, ftype, paired_im_filename=im_seq,
            strict_pair=False, fallback_filename=new,
          )
          return True

    if (ftype in PAIRABLE_FORMATS):
      role, comp = detect_re_im_companion(new, detect_fn=self.detect_format)
      if (comp is not None) and (os.path.abspath(comp) not in asked_paths):
        re_cand, im_cand = (new, comp) if (role == 're') else (comp, new)
        ans = self._confirm_re_im_pairing(
          u'Companion file "{0}" detected for "{1}".\nLoad both as paired real and imaginary data?'.format(
            os.path.basename(comp), os.path.basename(new)
          )
        )
        if ans:
          self._start_file_read(
            re_cand, ftype, paired_im_filename=im_cand,
            strict_pair=False, fallback_filename=new,
          )
          return True

    self._start_file_read(new, ftype)
    return True

  def load_file(self):
    flt = get_open_dialog_filter(all_files_first=True)
    result = QFileDialog.getOpenFileNames(self, 'Load file', '', flt)
    try:
      filenames, _ = result
    except ValueError:
      filenames = result
    if filenames:
      if isinstance(filenames, str):
        filenames = [filenames]
      else:
        filenames = [str(f) for f in filenames if f]
      if filenames:
        self.load_files(filenames, explicit_multi=(len(filenames) > 1), from_dialog=True)

  # Detect the format of an input file via the pluggable fileio registry
  def detect_format(self, infile):
    return detect_file_format(infile)

  def setStatus(self, text, force=False):
    t = time.time()
    if force or (t - self._timestamp >= 0.05):
      self._timestamp = t
      if (QThread.currentThread() is self.thread()):
        self.statusLabel.setText(text)
      else:
        QTimer.singleShot(0, partial(self.statusLabel.setText, str(text)))

  def _update_filename_label(self):
    path = self._full_display_path or ''
    title = self._full_display_title or ''
    title_suffix = f' [{title}]' if title else ''
    full_text = path + title_suffix
    self.filenameLabel.setToolTip(full_text)
    if (not full_text):
      self.filenameLabel.setText('')
      return
    avail_w = self.filenameLabel.width()
    if (avail_w <= 0):
      self.filenameLabel.setText(full_text)
      return
    fm = self.filenameLabel.fontMetrics()
    text_w = fm.horizontalAdvance if hasattr(fm, 'horizontalAdvance') else fm.width
    if (text_w(full_text) <= avail_w):
      self.filenameLabel.setText(full_text)
      return
    title_w = text_w(title_suffix) if title_suffix else 0
    avail_for_path = avail_w - title_w
    min_path_w = min(text_w(path), max(80, avail_w // 3))
    if (avail_for_path >= min_path_w) or (not title_suffix):
      path_shown = fm.elidedText(path, Qt.ElideLeft, max(0, avail_for_path))
      title_shown = title_suffix
    else:
      path_shown = fm.elidedText(path, Qt.ElideLeft, max(0, avail_w // 2))
      rem_w = max(0, avail_w - text_w(path_shown))
      title_shown = fm.elidedText(title_suffix, Qt.ElideRight, rem_w)
    self.filenameLabel.setText(path_shown + title_shown)

  def _display_source_path(self, orb=None):
    if (orb is None):
      orb = self.orbitals
    if (orb is not None) and (getattr(orb, 'source', None) is not None):
      im_fp = orb.source.extras.get('paired_im_filepath')
      re_fp = orb.source.filepath or self._filename
      if im_fp and re_fp:
        return format_paired_display_path(re_fp, im_fp)
      if orb.source.filepath:
        return str(orb.source.filepath)
    return str(self._filename or '')

  def file_read(self):
    self.setStatus('Ready.', force=True)
    if (self._fileReadThread.error is not None):
      self.show_error(self._fileReadThread.error)
      return
    self._fileReadThread.quit()
    self._fileReadThread.wait()
    orb = self._fileReadThread.orbitals
    if (
      (orb is not None)
      and (getattr(orb, 'source', None) is not None)
      and ('molden_re_im_candidate' in orb.source.extras)
    ):
      cand = orb.source.extras.get('molden_re_im_candidate') or {}
      desc = cand.get('description', 'Re/Im orbital blocks')
      p_mo = cand.get('paired') or {}
      n_pairs = len(p_mo.get(0) or p_mo.get('a') or ())
      msg = u'File "{0}" contains {1} ({2} orbital pairs).\nCombine them as paired real and imaginary complex orbitals?'.format(
        os.path.basename(str(orb.source.filepath or self._filename)), desc, n_pairs
      )
      ans = self._confirm_re_im_pairing(msg)
      apply_single_molden_re_im_pairing(orb, accept=ans)
    if (orb is not None) and (getattr(orb, 'source', None) is not None) and orb.source.filepath:
      self._filename = orb.source.filepath
    self._full_display_path = self._display_source_path(orb)
    self.orbitals = orb
    self._full_display_title = str(self.orbitals.title) if (self.orbitals and self.orbitals.title) else ''
    self._update_filename_label()
    if (self.otherfile):
      f = self.otherfile
      self.otherfile = None
      self.filename = f
    # Enable warning after the first file has been loaded
    self.textureDock._transparency_warning = True

  # Return a string with orbital information for the drop-down list
  def orb_to_list(self, n, orb, sym_num=None):
    if ('label' in orb):
      return '{0}'.format(orb['label'])
    else:
      num = orb.get('num', n)
      # Build irrep and local numbering
      if (self.nosym):
        numsym = ''
      else:
        m = sym_num if (sym_num is not None) else orb.get('_sym_num')
        if (m is None):
          m = sum(1 for o in self.MO[:n] if (o['sym'] == orb['sym']))
        numsym = ' [{0}, {1}]'.format(orb['sym'], m)
      # Add new type if it has been modified
      tp = orb['type']
      if (('newtype' in orb) and (orb['newtype'] != tp)):
        tp += u'→' + orb['newtype']
      return u'{0}{1}: {2:.4f} ({3:.4f}) {4}'.format(num, numsym, orb['ene'], orb['occup'], tp)

  def populate_orbitals(self):
    prev = self.orbital
    self.orbitalButton.blockSignals(True)
    was_updates = self.orbitalButton.updatesEnabled()
    if was_updates:
      self.orbitalButton.setUpdatesEnabled(False)
    try:
      self.orbitalButton.clear()
      self._grid_esp_sources = {}
      self._grid_dens_map = {}
      if (self.MO is None):
        return
      if (not self.nosym):
        sym_counts = {}
        for o in self.MO:
          s = o['sym']
          cnt = sym_counts.get(s, 0) + 1
          sym_counts[s] = cnt
          o['_sym_num'] = cnt
      is_sorted = self.sortedBox.isChecked()
      orblist = {}
      orbidx = {} if is_sorted else None
      irrep_sel = self.irrep
      all_irrep = (irrep_sel == 'All')
      comp_mask = None
      filter_txt = str(getattr(self, '_comp_filter_text', '') or '').strip()
      if ((not self.isGrid) and (self.orbitals is not None) and bool(filter_txt)):
        try:
          comp_mask, _ = self.orbitals.evaluate_composition_filter(
            filter_txt, min_weight=float(self._comp_filter_min_pct) / 100.0, mo_list=self.MO,
          )
          self._comp_filter_error = None
        except ValueError as err_f:
          self._comp_filter_error = str(err_f)
          comp_mask = np.zeros(len(self.MO), dtype=bool)
      else:
        self._comp_filter_error = None

      for i, o in enumerate(self.MO):
        if o.get('hide'):
          continue
        if (not all_irrep) and (o['sym'] != irrep_sel):
          continue
        if (comp_mask is not None) and (not bool(comp_mask[i])):
          continue
        k = i + 1
        orblist[k] = self.orb_to_list(k, o, sym_num=o.get('_sym_num'))
        if is_sorted:
          occ = float(o['occup'])
          ene = float(o['ene'])
          ene_k = -np.inf if (ene != ene) else ene
          sgn_k = -1.0 if (occ < 0.0 or (occ == 0.0 and np.copysign(1.0, occ) < 0.0)) else 1.0
          if all_irrep:
            orbidx[k] = (-snap(occ), ene_k, sgn_k)
          else:
            orbidx[k] = (-snap(occ), ene_k, sgn_k, o['sym'])

      self._update_comp_filter_feedback(filter_txt, len(orblist), len(self.MO))

      if self.isGrid and (self.orbitals is not None):
        srcs = self.orbitals.list_esp_density_sources()
        self._grid_dens_map = {s[0]: s for s in srcs}
        if all_irrep:
          for idx_s, s_info in enumerate(srcs):
            key_esp = _ESP_ORB_BASE - (len(srcs) - 1 - idx_s)
            self._grid_esp_sources[key_esp] = s_info
            if s_info[2]:
              esp_lbl = 'Difference ESP' if (len(srcs) == 1) else 'Difference ESP ({0})'.format(s_info[1])
            else:
              esp_lbl = 'Electrostatic potential' if (len(srcs) == 1) else 'Electrostatic potential ({0})'.format(s_info[1])
            orblist[key_esp] = esp_lbl
      if all_irrep and (comp_mask is None):
        if ((not self.isGrid) and any((o['occup'] != 0.0) for o in self.MO)):
          base_dens, is_so = parse_density_label(self.dens)
          is_it_spin = (base_dens == 'State') and (not is_so) and (not bool(self.orbitals.MO_b)) and any((o['occup'] < -1e-4) for o in self.MO)
          if (base_dens == 'State'):
            if (not is_it_spin):
              orblist[0] = 'Density'
              orblist[_ESP_ORB_BASE] = 'Electrostatic potential'
              if self.orbitals.has_unpaired_density():
                orblist[-9] = 'Unpaired density'
            if ((not is_so) and (is_it_spin or ('beta' in self.spinlist))):
              orblist[-1] = 'Spin density'
          elif (base_dens == 'Spin'):
            orblist[-3] = 'Spin density'
          elif ((base_dens == 'Difference') or ((self.dens == 'WFA') and ('_NDO' in self.rootButton.currentText()))):
            orblist[-3] = 'Difference density'
            orblist[-4] = 'Attachment density'
            orblist[-5] = 'Detachment density'
            orblist[_ESP_ORB_BASE] = 'Difference ESP'
          elif ('hole' in self.spinlist):
            if self.orbitals.has_transition_phase():
              orblist[-8] = 'Transition density'
            if (self.spin == 'hole'):
              orblist[-7] = 'Hole density'
            elif (self.spin == 'particle'):
              orblist[-5] = 'Particle density'
            orblist[-3] = 'Unrelaxed diff. density'
          elif ((self.dens == 'WFA') and ('_NO' in self.rootButton.currentText())):
            orblist[0] = 'Density'
            orblist[_ESP_ORB_BASE] = 'Electrostatic potential'
            if self.orbitals.has_unpaired_density():
              orblist[-9] = 'Unpaired density'
      if is_sorted:
        for k in orblist.keys():
          if (k not in orbidx):
            orbidx[k] = (-np.inf, float(k), 0.0)
        orbsort = sorted(orbidx.keys(), key=orbidx.__getitem__)
      else:
        orbsort = sorted(orblist.keys())
      add_item = self.orbitalButton.addItem
      for k in orbsort:
        add_item(orblist[k], k)
      if (len(orbsort) == 0):
        self.orbitalButton.setEnabled(False)
        new = -1
      else:
        self.orbitalButton.setEnabled(True)
        was_orb = (prev is None) or (prev > 0)
        if (prev is None):
          prev = 1
        new = self.orbitalButton.findData(prev)
        if ((new < 0) and ('hole' in self.spinlist)):
          swap_map = {-7: -5, -5: -7}
          if (prev in swap_map):
            prev = swap_map[prev]
            new = self.orbitalButton.findData(prev)
        if (new < 0) and (prev <= _ESP_ORB_BASE):
          for cand in (-1, -3, 0, 1):
            new = self.orbitalButton.findData(cand)
            if (new >= 0):
              break
        if (new < 0):
          if was_orb:
            new = self.orbitalButton.findData(1)
            if (new < 0):
              for idx_cb in range(self.orbitalButton.count()):
                d_cb = self.orbitalButton.itemData(idx_cb)
                try:
                  d_cb = int(d_cb.toPyObject() if hasattr(d_cb, 'toPyObject') else d_cb)
                except Exception:
                  d_cb = None
                if (d_cb is not None) and (d_cb > 0):
                  new = idx_cb
                  break
          else:
            for cand in (0, -3, -1):
              new = self.orbitalButton.findData(cand)
              if (new >= 0):
                break
        if (new < 0):
          new = 0
        self.orbitalButton.setCurrentIndex(new)
    finally:
      if was_updates:
        self.orbitalButton.setUpdatesEnabled(True)
      self.orbitalButton.blockSignals(False)
    self.update_mosaic_button()
    self.update_qtaim_button()
    self.update_omega_button()
    self.orbitalButton.currentIndexChanged.emit(new)
    if ((self.mosaicWindow is not None) and self.mosaicWindow.isVisible()):
      self.mosaicWindow.sync()
    if ((self.qtaimWindow is not None) and self.qtaimWindow.isVisible()):
      self.qtaimWindow.sync()
    if ((self.volumeWindow is not None) and self.volumeWindow.isVisible()):
      self.volumeWindow.sync_from_main()
    if ((not getattr(self, '_syncing_omega', False)) and (self.omegaWindow is not None) and self.omegaWindow.isVisible()):
      self.omegaWindow.sync()

  def build_notes(self):
    notes = []
    if (self.orbitals.MO_b):
      alphaMO = self.orbitals.MO_a
    else:
      alphaMO = self.orbitals.MO
    for i,orb in enumerate([j for i in zip_longest(alphaMO, self.orbitals.MO_b) for j in i]):
      if (orb is None):
        continue
      note = {}
      if ('label' in orb):
        note['name'] = orb['label']
      else:
        if (i%2 == 0):
          num = '{0}'.format(i//2+1)
        else:
          num = '{0}b'.format(i//2+1)
        if (self.nosym):
          note['name'] = '#{0} {1:.4f} {2}'.format(num, orb['ene'], orb['type'])
        else:
          note['name'] = '#{0} [{1}] {2:.4f} {3}'.format(num, orb['sym'], orb['ene'], orb['type'])
      note['occup'] = orb['occup']
      # This could be nice, but it's not so good when changing states or density types
      #note['density'] = orb['occup'] != 0
      note['density'] = True
      note['note'] = ''
      notes.append(note)
    for i,note in enumerate(notes):
      try:
        note['note'] = self.orbitals.notes[i]
      except:
        pass
    self.notes = notes

  def build_ao_notes(self):
    self.notes = [
      {'name': orb.get('label', '#{0}'.format(i + 1)), 'occup': 0.0, 'density': False, 'note': ''}
      for i, orb in enumerate(self.orbitals.MO)
    ]

  def initial_orbital(self):
    if normalize_density_label(self.dens).startswith('Transition'):
      self.orbital = 1
      return
    thr = 1e-6
    if (len(self.orbitals.MO_b) > 0):
      maxocc = 1.0
    else:
      maxocc = 2.0
    maxene = -np.inf
    orb = -10
    if (self.MO is None):
      MO = self.orbitals.MO if (self.orbitals.MO) else self.orbitals.MO_a
    else:
      MO = self.MO
    for i,o in enumerate(MO):
      if ((o['occup']+thr >= maxocc/2) and (o['ene'] >= maxene)):
        orb = i+1
        maxene = o['ene']
    if (orb < 0):
      orb = 1
    self.orbital = orb

  def new_mol(self):
    # Assign nuclear radii
    r = np.array([c['Z'] for c in self.orbitals.centers])
    try:
      r = np.cbrt(r)
    except AttributeError:
      r = np.power(r, 1.0/3)
    r[r<0.5] = 0.5
    # Create VTK objects
    not_reset = bool(self.orbitals.source.is_overlay)
    if (not not_reset) or any((i >= len(self.orbitals.centers)) for i in self._cond_atoms):
      self._cond_atoms = set()
    self._sync_cond_atoms_box()
    if ((not not_reset) or (len(self._show_names) != len(self.orbitals.centers))):
      if (self.namesBox.checkState() == Qt.PartiallyChecked):
        self.namesBox.blockSignals(True)
        self.namesBox.setCheckState(Qt.Unchecked)
        self.namesBox.setTristate(False)
        self.namesBox.blockSignals(False)
      self._show_names = [self.namesBox.checkState() == Qt.Checked] * len(self.orbitals.centers)
    # Add actor for molecule (nb = no basis)
    has_basis_list = [not isEmpty(c.get('basis', [0])) for c in self.orbitals.centers]
    pt = vtk.vtkPeriodicTable()
    self._atom_xyz = np.array([c['xyz'] for c in self.orbitals.centers])
    self._atom_r_vdw = np.array([0.3*pt.GetVDWRadius(c['Z']) for c in self.orbitals.centers])
    self._atom_r_nuc = 0.1*r
    self._atom_has_basis = np.array(has_basis_list, dtype=bool)
    pbc = self.orbitals.pbc if self.isPeriodicGrid else None
    lattice = self.orbitals.lattice if self.isPeriodicGrid else None
    mol, mol_nb, self._mol_interbond_mappers = build_molecule_actors(self.orbitals.centers, has_basis_list, pbc=pbc, lattice=lattice)
    self.mol = mol
    self.mol_nb = mol_nb
    self._cell_atom_names = {(0, 0, 0): list(self._show_names)}
    self.set_representation(self.moleculeButton.currentIndex())
    # Add actor for names
    l = vtk.vtkLabeledDataMapper()
    l.SetLabelModeToLabelFieldData()
    l.SetFieldDataName('labels')
    l.GetLabelTextProperty().SetColor(0, 0, 0)
    if (self.sansBoldFont is not None):
      l.GetLabelTextProperty().SetFontFamily(vtk.VTK_FONT_FILE)
      l.GetLabelTextProperty().SetFontFile(self.sansBoldFont)
    else:
      l.GetLabelTextProperty().ItalicOff()
      l.GetLabelTextProperty().BoldOn()
    l.GetLabelTextProperty().ShadowOn()
    l.GetLabelTextProperty().SetJustificationToCentered()
    l.GetLabelTextProperty().SetVerticalJustificationToCentered()
    self.names = vtk.vtkActor2D()
    self.names.SetMapper(l)
    self.update_names()

  def new_box(self, align=False):
    if (align or self.autoAlignAction.isChecked()):
      self.align_box()
    else:
      self.transform[:] = np.eye(4).flatten().tolist()
    self.boxSize = None
    self.boxSize = self.default_box()[0]

  def default_box(self, clearance=4.0):
    return default_box(self.orbitals, self.transform, clearance=clearance)

  def reset_box(self):
    box, center = self.default_box()
    # Force rebuild if center changes
    c = np.array(self.transform[:])[[3,7,11]]
    center = np.round(center, 6)
    if (np.linalg.norm(center-c) > 1e-5):
      self.transform[3] = center[0]
      self.transform[7] = center[1]
      self.transform[11] = center[2]
      self.boxSize = None
    self.boxSize = box

  def align_box(self):
    if (self.transformDock.alignButton.isEnabled()):
      t = self.transformDock.align()
      self.transform[:] = np.round(t.flatten(), decimals=6).tolist()

  def build_grid(self):
    if (self.isGrid):
      # For precomputed grids, just take the defined grid
      lims = np.array([self.orbitals.orig, self.orbitals.end])
      ngrid = self.orbitals.ngrid
      boxSize = lims[1,:]-lims[0,:]
      matrix = self.orbitals.transform.flatten()
      # Fill up the box size and transformation boxes with the values that would reproduce this grid
      # Since the number of grid points is controlled by a single parameter,
      # we have to scale the axes according to the number of grid divisions
      # and modify the transformation accordingly; out of the infinite
      # possible scalings, we chose the one that will make the determinant
      # of the transformation equal to 1.
      t = vtk.vtkTransform()
      t.SetMatrix(matrix)
      ng = [n-1 for n in ngrid]
      f = np.cbrt(abs(t.GetMatrix().Determinant())*np.prod(boxSize)/np.prod(ng))
      bSize = [np.round(f*n, decimals=2) for n in ng]
      m = np.copy(matrix).reshape(4, 4)
      m[0:3,0] *= boxSize[0]/bSize[0]
      m[0:3,1] *= boxSize[1]/bSize[1]
      m[0:3,2] *= boxSize[2]/bSize[2]
      midpoint = 0.5*(lims[0,:]+lims[1,:])
      m[0:3,3] = t.TransformPoint(midpoint)-self.orbitals.geomcenter
      self.transformDock.set_boxes(np.round(m.flatten(), decimals=6))
      self.boxSizeBox.blockSignals(True)
      self.boxSizeBox.setText('{0}, {1}, {2}'.format(*bSize))
      self.boxSizeBox.blockSignals(False)
    else:
      if (self.boxSize is None):
        return
      boxSize = self.boxSize
      lims = np.array([[-0.5*x for x in self.boxSize], [0.5*x for x in self.boxSize]])
      # Get the actual number of points according to the maximum set on the UI
      ngrid = box_grid_shape(boxSize, self.gridPoints)
      matrix = self.transform[:]
      matrix[3]  += self.orbitals.geomcenter[0]
      matrix[7]  += self.orbitals.geomcenter[1]
      matrix[11] += self.orbitals.geomcenter[2]
      self.transformDock.set_boxes()
    self.gridPointsBox.blockSignals(True)
    self.gridPointsBox.setText('{0}'.format(np.max(ngrid)))
    self.gridPointsBox.blockSignals(False)
    self.update_cache(ngrid)
    if (self.mosaicWindow is not None):
      self.mosaicWindow.clear_cache()
    grid = vtk.vtkImageData()
    grid.SetOrigin(lims[0,:])
    grid.SetSpacing([b/(n-1) for b,n in zip(boxSize, ngrid)])
    grid.SetDimensions(ngrid)
    transform = vtk.vtkTransform()
    transform.SetMatrix(matrix)
    self.xyz = vtk.vtkTransformFilter()
    self.xyz.SetTransform(transform)
    try:
      self.xyz.SetInputData(grid)
    except AttributeError:
      self.xyz.SetInput(grid)
    self.xyz.Update()
    o = vtk.vtkStructuredGridOutlineFilter()
    o.SetInputConnection(self.xyz.GetOutputPort())
    m = vtk.vtkPolyDataMapper()
    m.SetInputConnection(o.GetOutputPort())
    self.box = vtk.vtkActor()
    self.box.SetMapper(m)
    self.box.GetProperty().SetColor(1, 1, 1)
    set_opacity_wrapper(self.box, 0.5)
    self.build_axes()
    self.toggle_box()
    self.build_surface()

  def build_axes(self):
    bounds = self.box.GetBounds()
    grid = self.xyz.GetOutput()
    ngrid = [0, 0, 0]
    grid.GetDimensions(ngrid)
    o = np.zeros(3)
    ox = np.zeros(3)
    oy = np.zeros(3)
    oz = np.zeros(3)
    grid.GetPoint(0, 0, 0, o)
    grid.GetPoint(ngrid[0]-1, 0, 0, ox)
    grid.GetPoint(0, ngrid[1]-1, 0, oy)
    grid.GetPoint(0, 0, ngrid[2]-1, oz)
    nx = (ox-o)/(ngrid[0]-1)
    ny = (oy-o)/(ngrid[1]-1)
    nz = (oz-o)/(ngrid[2]-1)
    axisX = vtk.vtkAxisActor()
    axisX.SetAxisBaseForX(nx)
    axisX.SetAxisBaseForY(ny)
    axisX.SetAxisBaseForZ(nz)
    axisX.GetAxisMainLineProperty().SetOpacity(0)
    axisX.SetMajorTickSize(0.5)
    axisX.MinorTicksVisibleOff()
    axisX.SetBounds(bounds)
    axisX.SetPoint1(o)
    axisX.SetPoint2(ox)
    axisX.SetAxisTypeToX()
    axisX.GetAxisMajorTicksProperty().SetColor(1, 0.8, 0.8)
    axisX.SetRange(0, ngrid[0]-1)
    axisY = vtk.vtkAxisActor()
    axisY.SetAxisBaseForX(nx)
    axisY.SetAxisBaseForY(ny)
    axisY.SetAxisBaseForZ(nz)
    axisY.GetAxisMainLineProperty().SetOpacity(0)
    axisY.SetMajorTickSize(0.5)
    axisY.MinorTicksVisibleOff()
    axisY.SetBounds(bounds)
    axisY.SetPoint1(o)
    axisY.SetPoint2(oy)
    axisY.SetAxisTypeToY()
    axisY.GetAxisMajorTicksProperty().SetColor(0.8, 1, 0.8)
    axisY.SetRange(0, ngrid[1]-1)
    axisZ = vtk.vtkAxisActor()
    axisZ.SetAxisBaseForX(nx)
    axisZ.SetAxisBaseForY(ny)
    axisZ.SetAxisBaseForZ(nz)
    axisZ.GetAxisMainLineProperty().SetOpacity(0)
    axisZ.SetMajorTickSize(0.5)
    axisZ.MinorTicksVisibleOff()
    axisZ.SetBounds(bounds)
    axisZ.SetPoint1(o)
    axisZ.SetPoint2(oz)
    axisZ.SetAxisTypeToZ()
    axisZ.GetAxisMajorTicksProperty().SetColor(0.8, 0.8, 1)
    axisZ.SetRange(0, ngrid[2]-1)
    self.axes = vtk.vtkAssembly()
    self.axes.AddPart(axisX)
    self.axes.AddPart(axisY)
    self.axes.AddPart(axisZ)

  def _close_memmap(self, attr):
    mm = getattr(self, attr, None)
    if (mm is not None):
      filename = mm.filename
      try:
        mm._mmap.close()
      except Exception:
        pass
      delattr(self, attr)
      try:
        os.remove(filename)
      except OSError:
        pass
    setattr(self, attr, None)

  def get_mo_precomp(self):
    if (getattr(self, '_mo_cache', None) is None):
      return None
    return [self._mo_list, self._mo_cache]

  def update_cache(self, ngrid):
    self.scratchsize['rec'] = None
    self._close_memmap('_cache_file')
    self._close_memmap('_mo_cache')
    self._mo_list = None
    self._close_memmap('_dens_cache')
    self._dens_list = None
    if ((self.orbitals is None) or self.isGrid):
      return
    nbas = sum(self.orbitals.N_bas)
    full_npoints = int(np.prod(ngrid))
    size = nbas * full_npoints
    mintype = 'float32'
    total_mos = max(1, len(self.orbitals.MO) + len(self.orbitals.MO_a) + len(self.orbitals.MO_b))
    rec_mos = min(total_mos, 25)
    self.scratchsize['rec'] = (nbas + rec_mos) * full_npoints * np.dtype(mintype).itemsize
    if (not self.use_scratch):
      return
    if (size * np.dtype(mintype).itemsize <= self.scratchsize['max']):
      # Full AO cache fits (ncomp=1 initially; expanded to 5 on demand for analytical Laplacian)
      if ((nbas + rec_mos) * full_npoints * np.dtype('float64').itemsize <= self.scratchsize['max']):
        dtype = 'float64'
      else:
        dtype = mintype
      itemsize = np.dtype(dtype).itemsize
      ao_bytes = size * itemsize
      self._cache_file = np.memmap(os.path.join(self._tmpdir, '{0}.cache'.format(__appname__.lower())), dtype=dtype, mode='w+', shape=(1, nbas, full_npoints))
      self._cache_file[:, :, 0] = np.nan
      rem_bytes = self.scratchsize['max'] - ao_bytes
      grid_bytes = int(full_npoints * itemsize)
      maxmos = min(total_mos, 50, rem_bytes // grid_bytes) if (grid_bytes > 0) else 0
      if (maxmos > 0):
        self._mo_cache = np.memmap(os.path.join(self._tmpdir, '{0}.mo_cache'.format(__appname__.lower())), dtype=dtype, mode='w+', shape=(maxmos, full_npoints))
        self._mo_list = [[None, None, i] for i in range(maxmos)]
        rem_bytes -= maxmos * grid_bytes
      dens_row_bytes = int((full_npoints + 1) * itemsize)
      maxdens = min(10, rem_bytes // dens_row_bytes) if (dens_row_bytes > 0) else 0
      if (maxdens > 0):
        self._dens_cache = np.memmap(os.path.join(self._tmpdir, '{0}.dens_cache'.format(__appname__.lower())), dtype=dtype, mode='w+', shape=(maxdens, full_npoints + 1))
        self._dens_cache[:, 0] = np.nan
        self._dens_list = [['', i] for i in range(maxdens)]
    else:
      # Full AO cache does not fit: allocate an LRU cache for computed MO grids
      if (rec_mos * full_npoints * np.dtype('float64').itemsize <= self.scratchsize['max']):
        dtype = 'float64'
      else:
        dtype = mintype
      itemsize = np.dtype(dtype).itemsize
      grid_bytes = int(full_npoints * itemsize)
      total_slots = (self.scratchsize['max'] // grid_bytes) if (grid_bytes > 0) else 0
      maxmos = min(total_mos, 50, total_slots)
      if (maxmos > 0):
        self._mo_cache = np.memmap(os.path.join(self._tmpdir, '{0}.mo_cache'.format(__appname__.lower())), dtype=dtype, mode='w+', shape=(maxmos, full_npoints))
        self._mo_list = [[None, None, i] for i in range(maxmos)]
      rem_bytes = self.scratchsize['max'] - maxmos * grid_bytes
      dens_row_bytes = int((full_npoints + 1) * itemsize)
      maxdens = min(10, rem_bytes // dens_row_bytes) if (dens_row_bytes > 0) else 0
      if (maxdens > 0):
        self._dens_cache = np.memmap(os.path.join(self._tmpdir, '{0}.dens_cache'.format(__appname__.lower())), dtype=dtype, mode='w+', shape=(maxdens, full_npoints + 1))
        self._dens_cache[:, 0] = np.nan
        self._dens_list = [['', i] for i in range(maxdens)]
    if (self.qtaimWindow is not None):
      self.qtaimWindow.enforce_disk_budget()

  def scratchstring(self):
    if (self._cache_file is None):
      s_act = 0
    else:
      s_act = self._cache_file.nbytes / 2**20
    if (getattr(self, '_mo_cache', None) is not None):
      s_act += self._mo_cache.nbytes / 2**20
    if (self._dens_cache is not None):
      s_act += self._dens_cache.nbytes / 2**20
    for sub_dir in ('cupy_cache', 'analysis_cache'):
      c_dir = os.path.join(self._tmpdir, sub_dir)
      if os.path.isdir(c_dir):
        for root_d, _, files in os.walk(c_dir):
          for fn in files:
            try:
              s_act += os.path.getsize(os.path.join(root_d, fn)) / 2**20
            except OSError:
              pass
    s_max = 0
    if (self.scratchsize['max'] is not None):
      s_max = self.scratchsize['max'] / 2**20
    s_rec = 0
    if (self.scratchsize['rec'] is not None):
      s_rec = np.ceil(self.scratchsize['rec'] / 2**20)
    return 'max: {0:.2f}, used: {1:.2f}, rec: {2:.0f}, in MiB'.format(s_max, s_act, s_rec)

  def config_scratch(self):
    dialog = ScratchDialog(self)
    exec_qt(dialog)
  def set_scratch(self, dialog):
    size = parse_size(dialog.sizeBox.text())
    if (size is None):
      self.show_error('Invalid size')
    else:
      self.use_scratch = dialog.scratchBox.isChecked()
      self.scratchsize['max'] = size
      self.toggle_cache(self.use_scratch)
      dialog.accept()

  def config_compute(self):
    dialog = ComputeDialog(self)
    exec_qt(dialog)

  def set_compute(self, dialog):
    self.compute_backend = dialog.selected_backend()
    self.compute_threads = int(dialog.threadsBox.value())
    set_compute_options(self.compute_backend, self.compute_threads)
    dialog.accept()

  def toggle_cache(self, enabled):
    if (enabled):
      if (self.xyz is None):
        return
      try:
        ngrid = [0, 0, 0]
        self.xyz.GetInput().GetDimensions(ngrid)
        self.update_cache(ngrid)
      except:
        raise
    else:
      self._close_memmap('_cache_file')
      self._close_memmap('_mo_cache')
      self._mo_list = None
      self._close_memmap('_dens_cache')
      self._dens_list = None
      if (self.qtaimWindow is not None):
        self.qtaimWindow.purge_disk_cache()

  def config_bgcolor(self):
    dialog = BGColorDialog(self)
    exec_qt(dialog)

  def set_bgcolors(self, dialog):
    self.bgcolorbytype = dialog.typeBox.isChecked()
    background_color['F'] = dialog.FColorButton.color.getRgbF()[0:3]
    background_color['I'] = dialog.IColorButton.color.getRgbF()[0:3]
    background_color['1'] = dialog.R1ColorButton.color.getRgbF()[0:3]
    background_color['2'] = dialog.R2ColorButton.color.getRgbF()[0:3]
    background_color['3'] = dialog.R3ColorButton.color.getRgbF()[0:3]
    background_color['S'] = dialog.SColorButton.color.getRgbF()[0:3]
    background_color['D'] = dialog.DColorButton.color.getRgbF()[0:3]
    background_color['?'] = dialog.mainColorButton.color.getRgbF()[0:3]
    dialog.accept()
    self.typeButtonGroup_changed()

  def config_lights(self):
    dialog = LightsDialog(self)
    exec_qt(dialog)

  def set_lights(self, dialog):
    try:
      light = self.ren.GetLights().GetItemAsObject(0)
      (e, a) = (float(dialog.light1e.text()), float(dialog.light1a.text()))
      light.SetPosition(self.light_pos(e, a))
      light.SetIntensity(float(dialog.light1w.text()))
      light = self.ren.GetLights().GetItemAsObject(1)
      (e, a) = (float(dialog.light2e.text()), float(dialog.light2a.text()))
      light.SetPosition(self.light_pos(e, a))
      light.SetIntensity(float(dialog.light2w.text()))
      light = self.ren.GetLights().GetItemAsObject(2)
      (e, a) = (float(dialog.light3e.text()), float(dialog.light3a.text()))
      light.SetPosition(self.light_pos(e, a))
      light.SetIntensity(float(dialog.light3w.text()))
    except:
      pass
    dialog.accept()
    self.vtk_update()

  def build_surface(self, esp_only=False):
    if (self.xyz is None):
      return
    if (self.otherfile):
      return
    if (self.isGrid):
      self.setStatus('Reading...')
    else:
      self.setStatus('Computing ESP...' if esp_only else 'Computing...')
    self.cancelButton.setEnabled(True)
    self.cancelButton.show()
    if (self._computeVolumeThread is not None):
      if self._computeVolumeThread.isRunning():
        try:
          self._computeVolumeThread.finished.disconnect(self.volume_computed)
        except Exception:
          pass
        self.interrupt.put(True)
        self._computeVolumeThread.wait()
        self.interrupt.put(False)
      else:
        self._computeVolumeThread.wait()
    dens_type = ''
    dt = self._orbital_item_text(self.orbital) or self.orbitalButton.currentText()
    if (self.orbital is not None) and (self.orbital <= _ESP_ORB_BASE):
      dens_type = 'esp_diff' if self.is_difference_density_mode() else 'esp'
    elif (dt == 'Transition density'):
      dens_type = 'transition'
    elif (dt == 'Unrelaxed diff. density'):
      dens_type = 'unrelaxed'
    elif (dt == 'Hole density'):
      dens_type = 'conditional_hole' if self._cond_atoms else 'hole'
    elif (dt == 'Particle density'):
      dens_type = 'conditional_particle' if self._cond_atoms else 'particle'
    elif (dt == 'Attachment density'):
      dens_type = 'attachment'
    elif (dt == 'Detachment density'):
      dens_type = 'detachment'
    elif (dt == 'Unpaired density'):
      dens_type = 'unpaired'
    want_surf_esp = (
      self.is_esp_colorable_density()
      and (self._color_source_mode() == 'esp')
      and (self.isGrid or (not self._has_cached_esp_3d_grid()))
    )
    grid_esp_info = None
    if self.isGrid and (self.orbital is not None):
      if (self.orbital <= _ESP_ORB_BASE):
        s_info = self._grid_esp_sources.get(self.orbital)
        if (s_info is not None):
          grid_esp_info = (s_info[0], s_info[3])
      elif want_surf_esp and (self.orbital >= 1):
        s_info = self._grid_dens_map.get(self.orbital - 1)
        if (s_info is not None):
          grid_esp_info = (s_info[0], s_info[3])
    self._computeVolumeThread = ComputeVolume(
      self, cache=self._cache_file, dens_type=dens_type, cond_atoms=self._cond_atoms,
      want_surface_esp=want_surf_esp, grid_esp_info=grid_esp_info, esp_only=esp_only
    )
    self._computeVolumeThread.disable_list = [
      self.setScratchAction, self.setComputeAction, self.densityTypeGroup,
      self.rootGroup, self.irrepGroup, self.orbitalGroup, self.espMapGroup,
      self.mosaicButton, self.boxSizeGroup, self.gridPointsGroup, self.cellsGroup,
      self.fitBoxAction, self.pasteGridAction, self.transformDock
    ]
    self._computeVolumeThread.status_msg.connect(self.setStatus)
    self._computeVolumeThread.finished.connect(self.volume_computed)
    self._computeVolumeThread.start()

  def _apply_volume_scalars(self, points, flat_raw=None):
    self._volume_data_seq += 1
    pd = points.GetPointData()
    if (self._complex_volume_data is not None):
      comp, _, _ = self.get_effective_sign_spec()
      if (comp not in ('abs_phase', 're', 'im', 'rot')):
        comp = 'abs_phase'
      self._active_complex_comp = comp
      if (comp == 'abs_phase'):
        mag = np.ascontiguousarray(np.abs(self._complex_volume_data), dtype=np.float64)
        vtkmo = numpy_support.numpy_to_vtk(mag, 1, vtk.VTK_DOUBLE)
        vtkmo.SetName('Values')
        pd.SetScalars(vtkmo)
        re_im = np.empty((self._complex_volume_data.size, 2), dtype=np.float32)
        re_im[:, 0] = np.real(self._complex_volume_data)
        re_im[:, 1] = np.imag(self._complex_volume_data)
        vtk_ri = numpy_support.numpy_to_vtk(re_im, 1, vtk.VTK_FLOAT)
        vtk_ri.SetName('ComplexReIm')
        pd.AddArray(vtk_ri)
      elif (comp == 'rot'):
        pd.RemoveArray('ComplexReIm')
        th = self._complex_phase
        rot_v = np.real(self._complex_volume_data) * np.cos(th) + np.imag(self._complex_volume_data) * np.sin(th)
        vtkmo = numpy_support.numpy_to_vtk(np.ascontiguousarray(rot_v, dtype=np.float64), 1, vtk.VTK_DOUBLE)
        vtkmo.SetName('Values')
        pd.SetScalars(vtkmo)
      elif (comp == 'im'):
        pd.RemoveArray('ComplexReIm')
        im_v = np.ascontiguousarray(np.imag(self._complex_volume_data), dtype=np.float64)
        vtkmo = numpy_support.numpy_to_vtk(im_v, 1, vtk.VTK_DOUBLE)
        vtkmo.SetName('Values')
        pd.SetScalars(vtkmo)
      else:
        pd.RemoveArray('ComplexReIm')
        re_v = np.ascontiguousarray(np.real(self._complex_volume_data), dtype=np.float64)
        vtkmo = numpy_support.numpy_to_vtk(re_v, 1, vtk.VTK_DOUBLE)
        vtkmo.SetName('Values')
        pd.SetScalars(vtkmo)
    else:
      self._active_complex_comp = None
      pd.RemoveArray('ComplexReIm')
      vtkmo = numpy_support.numpy_to_vtk(flat_raw, 1, vtk.VTK_DOUBLE)
      vtkmo.SetName('Values')
      pd.SetScalars(vtkmo)
    points.Modified()
    if (self._periodic_norm_filter is not None):
      self._periodic_norm_filter.Modified()
    if (self._periodic_nodes_norm_filter is not None):
      self._periodic_nodes_norm_filter.Modified()

  def volume_computed(self):
    self.cancelButton.setEnabled(False)
    self.cancelButton.hide()
    if bool(getattr(self._computeVolumeThread, 'esp_only', False)):
      esp_1d = getattr(self._computeVolumeThread, 'esp_grid_data', None)
      self._computeVolumeThread.quit()
      self._computeVolumeThread.wait()
      if bool(self.interrupt):
        self.interrupt.put(False)
        fallback_src = self._prev_color_source if (self._prev_color_source != 'esp') else 'none'
        self._select_color_source_silent(fallback_src)
        self._prev_color_source = fallback_src
        self._apply_surface_color_mode()
        if (self.orbitals is not None) and (self.MO is not None):
          self.set_panel()
        self.setStatus('Interrupted.', force=True)
        self.vtk_update()
        return
      if (not self.isGrid) and (esp_1d is not None):
        self._store_esp_3d_grid(esp_1d)
      self._prev_color_source = self._color_source_mode()
      self._apply_surface_color_mode()
      if (self.orbitals is not None) and (self.MO is not None):
        self.set_panel()
      self.setStatus('Ready.', force=True)
      self.vtk_update()
      return
    points = self.xyz.GetInput()
    raw_data = self._computeVolumeThread.data
    esp_grid_data = getattr(self._computeVolumeThread, 'esp_grid_data', None)
    self._computeVolumeThread.quit()
    self._computeVolumeThread.wait()
    is_cplx = False
    if isinstance(raw_data, np.ndarray):
      flat_raw = np.ascontiguousarray(raw_data.flatten('F'))
      is_cplx = bool(np.iscomplexobj(flat_raw) and np.any(np.abs(flat_raw.imag) > np.finfo(float).eps))
      if is_cplx:
        self._complex_volume_data = flat_raw
        self._complex_phase = common_phase(flat_raw)
      else:
        self._complex_volume_data = None
        self._complex_phase = None
        if np.iscomplexobj(flat_raw):
          flat_raw = np.ascontiguousarray(flat_raw.real, dtype=np.float64)
        else:
          flat_raw = np.ascontiguousarray(flat_raw, dtype=np.float64)
    else:
      self._complex_volume_data = None
      self._complex_phase = None
      if isinstance(raw_data, str):
        self.show_error(raw_data)
      flat_raw = 1e-6*(np.random.rand(points.GetNumberOfPoints())-0.5)
    if self.is_unsigned_density_orbital() and (not is_cplx) and (self.orbitals is not None) and hasattr(self.orbitals, 'has_complex_mos') and self.orbitals.has_complex_mos():
      self._set_sign_combo_mode(True)
    else:
      self._set_sign_combo_mode(is_cplx)
    self._apply_volume_scalars(points, flat_raw)
    was_newgrid = bool(self._newgrid)
    if (self._newgrid):
      self.ready = False
      self._newgrid = False
      transform = self.xyz.GetTransform()
      # Create the isosurface and nodal surface
      pipe = IsosurfacePipeline(points, transform)
      self._periodic_norm_filter = pipe.norm_filter
      self._periodic_nodes_norm_filter = pipe.nodes_norm_filter
      self._phase_surface_filter = pipe.phase_filter
      self._surface_geom_port = pipe.output_port
      cf = vtkPeriodicProbeCoordsFilter()
      cf.SetInputConnection(self._surface_geom_port)
      probe = vtk.vtkProbeFilter()
      probe.PassPointArraysOn()
      try:
        probe.ComputeToleranceOff()
        probe.SetTolerance(1e-6)
      except AttributeError:
        pass
      probe.SetInputConnection(cf.GetOutputPort())
      rf = vtkRestoreProbedGeometryFilter()
      rf.SetInputConnection(probe.GetOutputPort())
      self._esp_to_grid_filter = cf
      self._esp_probe_filter = probe
      self._esp_surface_filter = rf
      self._bound_vtk_color_source = None
      self._esp_last_probed_mtime = None
      self.surface = make_surface_actor(self._surface_geom_port, self.textureDock, self.lut, self.opacity)
      self.nodes = make_nodes_actor(pipe.nodes_port)
    pbc_cfg = self.orbitals.pbc if self.isPeriodicGrid else (False, False, False)
    ushape_cfg = self.orbitals.unique_shape if self.isPeriodicGrid else None
    if (self._periodic_norm_filter is not None):
      self._periodic_norm_filter.configure(points, pbc_cfg, ushape_cfg)
    if (self._periodic_nodes_norm_filter is not None):
      self._periodic_nodes_norm_filter.configure(points, pbc_cfg, ushape_cfg)
    if was_newgrid and self.isPeriodicGrid and (self._cell_counts != (1, 1, 1)):
      self._rebuild_periodic_clones()
    # If interrupted the surface is probably incomplete
    if (self.interrupt):
      self.surface.GetMapper().SetScalarVisibility(False)
      self.surface.GetProperty().SetColor(1.0, 0.8, 1.0)
      self.surface.GetProperty().SetSpecularColor(self.textureDock.specularcolor)
      self._update_esp_ui_visibility()
      self._update_esp_bar_visibility()
    else:
      if (not self.isGrid):
        if (esp_grid_data is not None):
          self._store_esp_3d_grid(esp_grid_data)
        elif (
          (self.orbital is not None)
          and (self.orbital <= _ESP_ORB_BASE)
          and (not self.is_difference_density_mode())
          and isinstance(raw_data, np.ndarray)
        ):
          self._store_esp_3d_grid(raw_data)
      self.update_range()
      self._apply_surface_color_mode()
    if (self.interrupt):
      self.update_range()
    self.toggle_surface()
    self.toggle_nodes()
    self.ready = True
    enabled = (self.orbital is not None) and (self.orbital > 0) and (not self.isGrid) and (not self.is_ao_view())
    self.type_setEnabled(enabled)
    self.set_typeButtonGroup()
    self.set_panel()
    if (self.interrupt):
      self.interrupt.put(False)
      self.setStatus('Interrupted.', force=True)
    else:
      self.setStatus('Ready.', force=True)
    if ((self.qtaimWindow is not None) and self.qtaimWindow.isVisible()):
      self.qtaimWindow.sync()
    if ((self.volumeWindow is not None) and self.volumeWindow.isVisible()):
      self.volumeWindow.sync_from_main()

  def update_range(self):
    minval, maxval = self.xyz.GetInput().GetScalarRange()
    if (minval == 0.0) and (maxval == 0.0):
      cur_iso = float(self.isovalue) if ((self.isovalue is not None) and (self.isovalue > 0.0)) else 0.05
      self._minval = min(1e-6, cur_iso)
      self._maxval = max(1.0, cur_iso * 1.1)
      self.isovalue = cur_iso
      return
    if (maxval*minval < 0):
      maxval = max(abs(minval), abs(maxval))
      minval = 0.0
    else:
      minval, maxval = (min(abs(minval), abs(maxval)), max(abs(minval), abs(maxval)))
    if (maxval == 0):
      maxval = 1.0
    if (minval < 100):
      maxval = min(maxval, 100)
    if (maxval == minval):
      maxval *= 1.1
    if (minval == 0):
      arr = numpy_support.vtk_to_numpy(self.xyz.GetInput().GetPointData().GetScalars())
      min_pos = np.inf
      step = 65536
      for i0 in range(0, arr.size, step):
        sub = np.abs(arr[i0:i0 + step])
        v = float(np.nanmin(sub))
        if (v < min_pos):
          min_pos = v
          if (min_pos <= 1e-6 * maxval):
            break
      floor_frac = 1e-7 if ((self.orbital is not None) and (self.orbital <= _ESP_ORB_BASE)) else 1e-6
      minval = max(min_pos if np.isfinite(min_pos) else 0.0, floor_frac * maxval)
    self._minval, self._maxval = (minval, maxval)
    self.isovalue = self.isovalue

  def densityTypeButton_changed(self, value):
    if (value >= 0):
      self.dens = str(self.densityTypeButton.currentText())

  def rootButton_changed(self, value):
    if (value >= 0):
      index = self.rootButton.currentIndex()
      try:
        self.root = self.rootButton.itemData(index).toPyObject()
      except AttributeError:
        self.root = self.rootButton.itemData(index)

  def irrepButton_changed(self, value):
    if (value >= 0):
      self.irrep = self.irrepButton.currentText()

  @property
  def show_lowdin(self):
    return bool(self._show_lowdin)

  def set_show_lowdin(self, checked):
    val = bool(checked)
    if (val == self._show_lowdin) and (self.lowdinBox.isChecked() == val) and (self.listDock.lowdinBox.isChecked() == val):
      return
    self._show_lowdin = val
    for cb in (self.lowdinBox, self.listDock.lowdinBox):
      if (cb.isChecked() != val):
        cb.blockSignals(True)
        cb.setChecked(val)
        cb.blockSignals(False)
    self.listDock.update_comp_visibility()
    if (self.mosaicWindow is not None):
      self.mosaicWindow.refresh_tile_tooltips()
    if (self.orbitals is not None) and (self.MO is not None):
      self.set_panel()
      self.vtk_update()

  def _set_filter_widget_visual(self, box, has_error, tip_msg):
    pal = QPalette(box.palette())
    if has_error:
      pal.setColor(QPalette.Text, QColor('#b00020'))
    else:
      pal.setColor(QPalette.Text, self.style().standardPalette().color(QPalette.Text))
    box.setPalette(pal)
    box.setToolTip(tip_msg)

  def _reset_comp_filter_silent(self):
    self._comp_filter_text = ''
    self._comp_filter_error = None
    default_tip = 'Filter orbitals by Löwdin atomic/l-shell composition (e.g. "Ni d", "C1-C4 p", "O >= 30%")'
    for box in (self.filterBox, self.listDock.filterBox):
      box.blockSignals(True)
      box.setText('')
      box.blockSignals(False)
      self._set_filter_widget_visual(box, False, default_tip)

  def _update_comp_filter_feedback(self, filter_txt, n_matched, n_total):
    default_tip = 'Filter orbitals by Löwdin atomic/l-shell composition (e.g. "Ni d", "C1-C4 p", "O >= 30%")'
    if (not filter_txt):
      has_err = False
      tip = default_tip
    elif (self._comp_filter_error is not None):
      has_err = True
      tip = 'Filter error: {0}'.format(self._comp_filter_error)
    elif (n_matched == 0):
      has_err = True
      tip = 'No orbitals match filter "{0}" (0/{1})'.format(filter_txt, n_total)
    else:
      has_err = False
      tip = 'Matched {0} of {1} orbitals'.format(n_matched, n_total)
    for box in (self.filterBox, self.listDock.filterBox):
      self._set_filter_widget_visual(box, has_err, tip)

  def set_composition_filter(self, text=None, min_pct=None):
    new_txt = self._comp_filter_text if (text is None) else str(text).strip()
    new_pct = self._comp_filter_min_pct if (min_pct is None) else int(min_pct)
    if (new_txt == self._comp_filter_text) and (new_pct == self._comp_filter_min_pct):
      return
    self._comp_filter_text = new_txt
    self._comp_filter_min_pct = new_pct
    for box, spn in ((self.filterBox, self.filterMinSpin), (self.listDock.filterBox, self.listDock.filterMinSpin)):
      if (box.text().strip() != new_txt):
        box.blockSignals(True)
        box.setText(new_txt)
        box.blockSignals(False)
      if (spn.value() != new_pct):
        spn.blockSignals(True)
        spn.setValue(new_pct)
        spn.blockSignals(False)
    self.populate_orbitals()
    self.listDock.apply_filter()
    if (self.mosaicWindow is not None):
      self.mosaicWindow.apply_main_composition_filter()
    if (self._comp_filter_error is not None):
      self.setStatus('Filter error: {0}'.format(self._comp_filter_error), force=True)
    elif new_txt:
      matched_cnt = self.orbitalButton.count() if self.orbitalButton.isEnabled() else 0
      self.setStatus('Filter "{0}": {1} orbital(s) matched.'.format(new_txt, matched_cnt), force=True)

  def on_comp_filter_edited(self):
    self.set_composition_filter(text=self.filterBox.text())

  def on_comp_filter_min_changed(self, val):
    self.set_composition_filter(min_pct=int(val))

  def clear_comp_filter(self):
    if self.filterBox.text() or self._comp_filter_text:
      self.set_composition_filter(text='')
      self.setStatus('Ready.', force=True)

  def orbitalButton_changed(self, value):
    if (value < 0):
      return
    try:
      self.orbital = self.orbitalButton.currentData()
    except AttributeError:
      index = self.orbitalButton.currentIndex()
      if (index < 0):
        self.orbital = None
      else:
        try:
          self.orbital, _ = self.orbitalButton.itemData(index).toInt()
        except AttributeError:
          self.orbital = self.orbitalButton.itemData(index)

  def spinButton_changed(self, value):
    if (value >= 0):
      self.spin = self.spinButton.currentText()

  def isovalueSlider_changed(self, value):
    logrange = np.log(self._maxval/self._minval)
    reldist = (value - self.isovalueSlider.minimum())/(self.isovalueSlider.maximum() - self.isovalueSlider.minimum())
    new = self._minval * np.exp(reldist*logrange)
    self.isovalue = new

  def isovalueBox_changed(self, fix=False):
    try:
      value = float(self.isovalueBox.text())
      assert 0.0 < value
      if (not fix):
        self.isovalue = value
    except:
      pass
    if (fix):
      fix_box(self.isovalueBox, '{0:.4g}'.format(self.isovalue))

  def opacitySlider_changed(self, value):
    new = (value - self.opacitySlider.minimum())/(self.opacitySlider.maximum() - self.opacitySlider.minimum())
    self.opacity = new

  def opacityBox_changed(self, fix=False):
    try:
      value = float(self.opacityBox.text())
      assert 0.0 <= value <= 1.0
      if (not fix):
        self.opacity = value
    except:
      pass
    if (fix):
      fix_box(self.opacityBox, '{0:.2f}'.format(self.opacity))

  def collapse_options(self):
    toggle_options_collapse(self)

  def _toggle_dock(self, dock, checked):
    if checked:
      if (dock in getattr(self, '_default_float_docks', ())):
        self._default_float_docks.discard(dock)
        if (not dock.isFloating()):
          dock.setFloating(True)
      dock.show()
      if dock.isFloating():
        if hasattr(dock, 'set_pos'):
          dock.set_pos()
        dock.raise_()
        dock.activateWindow()
    else:
      dock.hide()

  def show_list(self):
    self._toggle_dock(self.listDock, self.listButton.isChecked())

  def show_volume_window(self):
    if (self.volumeWindow is None):
      from pegamoid.volume import VolumeWindow
      self.volumeWindow = VolumeWindow(self)
    self.volumeWindow.show()
    self.volumeWindow.raise_()
    self.volumeWindow.activateWindow()
    self.volumeWindow.sync_from_main(force=True)

  def show_mosaic(self):
    if (self.mosaicButton.isChecked()):
      if (self.mosaicWindow is None):
        from pegamoid.mosaic import MosaicWindow
        self.mosaicWindow = MosaicWindow(self)
      if (not self.mosaicWindow.prepare_to_open()):
        self.mosaicButton.setChecked(False)
        return
      self.mosaicWindow.set_pos()
      self.mosaicWindow.show()
      self.mosaicWindow.activateWindow()
      self.mosaicWindow.sync()
    elif (self.mosaicWindow is not None):
      self.mosaicWindow.hide()

  def update_mosaic_button(self):
    has_orbs = (self.MO is not None) and any((not o.get('hide')) for o in self.MO)
    self.mosaicButton.setEnabled(has_orbs)

  def show_qtaim(self):
    if (self.qtaimButton.isChecked()):
      if (self.qtaimWindow is None):
        qm = _get_qtaim_mod()
        self.qtaimWindow = qm.QTAIMWindow(self)
      self.qtaimWindow.prepare_for_show()
      self.qtaimWindow.set_pos()
      self.qtaimWindow.show()
      self.qtaimWindow.activateWindow()
      self.qtaimWindow.finish_vtk_show()
      self.qtaimWindow.sync()
    elif (self.qtaimWindow is not None):
      self.qtaimWindow.hide()

  def update_qtaim_button(self):
    has_dens = (self.orbitals is not None) and (len(_get_qtaim_mod().list_state_densities(self.orbitals, self.isGrid)) > 0)
    self.qtaimButton.setEnabled(has_dens)
    try:
      it = self.moleculeButton.model().item(2)
      if (it is not None):
        it.setEnabled(has_dens)
    except Exception:
      pass
    if (not has_dens):
      if (self.moleculeButton.currentIndex() == 2):
        self._clear_qtaim_mol(revert_combo=True)
        if (self.mol is not None):
          self.set_representation(self._last_std_molecule_rep)
          self.update_names()
      if (self.qtaimWindow is not None) and self.qtaimWindow.isVisible():
        self.qtaimWindow.hide()

  def show_omega(self):
    if (self.omegaButton.isChecked()):
      if (self.omegaWindow is None):
        from pegamoid.omega import OmegaWindow
        self.omegaWindow = OmegaWindow(self)
      self.omegaWindow.set_pos()
      self.omegaWindow.show()
      self.omegaWindow.activateWindow()
      self.omegaWindow.sync()
    elif (self.omegaWindow is not None):
      self.omegaWindow.hide()

  def update_omega_button(self):
    has_ct = (
      (not self.isGrid)
      and (self.orbitals is not None)
      and bool(list_transition_choices(self.orbitals))
    )
    self.omegaButton.setEnabled(has_ct)
    if (not has_ct) and (self.omegaWindow is not None) and self.omegaWindow.isVisible():
      self.omegaWindow.hide()

  def show_texture(self):
    self._toggle_dock(self.textureDock, self.textureButton.isChecked())

  def toggle_surface(self):
    if (self.surface is None):
      return
    if (getattr(self, 'textureDock', None) is not None) and self.textureDock.is_volume_mode and (not bool(self.interrupt)):
      set_actor_group_visibility(self.surface, self._surface_clones, False)
      self.sync_volume_representation(render=False)
    else:
      if (self._volume_pipe is not None):
        self._volume_pipe.set_visibility(False)
      set_actor_group_visibility(self.surface, self._surface_clones, self.surfaceBox.isChecked())
    self._update_esp_bar_visibility()
    self.vtk_update()

  def sign_changed(self):
    idx = self.signButton.currentIndex()
    if (idx >= 0):
      if getattr(self, '_sign_combo_is_complex', False):
        self._saved_complex_sign_idx = idx
      else:
        self._saved_real_sign_idx = idx
    if (self._complex_volume_data is not None) and (self.xyz is not None):
      comp, _, _ = self.get_effective_sign_spec()
      if (comp != self._active_complex_comp):
        self._apply_volume_scalars(self.xyz.GetInput(), None)
        self.update_range()
        self._apply_surface_color_mode()
        self.toggle_nodes()
    self.isovalue += 0

  def toggle_nodes(self):
    if (self.nodes is None):
      self.nodesBox.setEnabled(False)
      return
    abs_phase = self._is_complex_abs_phase_active()
    self.nodesBox.setEnabled(not abs_phase)
    show_nodes = (not abs_phase) and bool(self.nodesBox.isChecked())
    set_actor_group_visibility(self.nodes, self._nodes_clones, show_nodes)
    self.vtk_update()

  def _restore_qtaim_disabled_widgets(self):
    if (self._qtaim_disabled_widgets is not None):
      for w, was_en in self._qtaim_disabled_widgets:
        w.setEnabled(was_en)
      self._qtaim_disabled_widgets = None
    vol_busy = (getattr(self, '_computeVolumeThread', None) is not None) and self._computeVolumeThread.isRunning()
    if (not vol_busy) and (getattr(self, 'cancelButton', None) is not None):
      self.cancelButton.setEnabled(False)
      self.cancelButton.hide()

  def _cancel_qtaim_mol_worker(self):
    if (self._qtaimMolWorker is not None):
      try:
        self._qtaimMolWorker.progress.disconnect(self._on_qtaim_mol_progress)
      except Exception:
        pass
      try:
        self._qtaimMolWorker.finished_result.disconnect(self._on_qtaim_mol_finished)
      except Exception:
        pass
      if self._qtaimMolWorker.isRunning():
        self._qtaimMolWorker.cancel()
        self._qtaimMolWorker.quit()
        self._qtaimMolWorker.wait(2000)
      self._qtaimMolWorker = None
    self._restore_qtaim_disabled_widgets()

  def _clear_qtaim_mol(self, revert_combo=False):
    self._cancel_qtaim_mol_worker()
    self._remove_actor_list('_qtaim_mol_clones')
    ren = getattr(self, 'ren', None)
    if (ren is not None):
      for act in self._qtaim_mol_actors:
        ren.RemoveActor(act)
    self._qtaim_mol_actors = []
    self._qtaim_mol_data = None
    self._cell_nna_names = {}
    if revert_combo and (getattr(self, 'moleculeButton', None) is not None) and (self.moleculeButton.currentIndex() == 2):
      self.moleculeButton.blockSignals(True)
      self.moleculeButton.setCurrentIndex(self._last_std_molecule_rep)
      self.moleculeButton.blockSignals(False)

  def _prompt_qtaim_molecule_dialog(self, choices, matched_choice):
    qm = _get_qtaim_mod()
    dlg = qm.QTAIMMoleculeDialog(
      self,
      choices=choices,
      need_density_choice=(matched_choice is None),
      preselect_choice=matched_choice,
    )
    if (exec_qt(dlg) != QDialog.Accepted):
      return None
    return matched_choice if (matched_choice is not None) else dlg.selected_choice()

  def _extract_density_grid_info_if_ready(self, choice):
    if (choice is None) or self.isGrid or (self.xyz is None):
      return None
    mode, key, _ = choice
    busy = (self._computeVolumeThread is not None) and self._computeVolumeThread.isRunning()
    img_src = self.xyz.GetInput()
    scalars = img_src.GetPointData().GetScalars() if (img_src is not None) else None
    base_d, is_so_d = parse_density_label(self.dens)
    canon_d = '{0} (SO)'.format(base_d) if is_so_d else base_d
    matches_state = (
      (mode == 'SCF')
      or ((mode in ('State', 'State (SO)')) and (canon_d == mode) and (self.root == key))
      or ((mode == 'WFA') and (self.dens == 'WFA') and (self.root == key))
    )
    if busy or (not matches_state) or (self.orbital != 0) or (scalars is None):
      return None
    ngrid = [0, 0, 0]
    img_src.GetDimensions(ngrid)
    ngrid = tuple(int(n) for n in ngrid)
    if (scalars.GetNumberOfTuples() != int(np.prod(ngrid))):
      return None
    orig = np.array(img_src.GetOrigin(), dtype=np.float64)
    spacing = np.array(img_src.GetSpacing(), dtype=np.float64)
    mat_src = self.xyz.GetTransform().GetMatrix()
    T = np.array([[mat_src.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=np.float64)
    r0 = T[0:3, 3] + np.dot(T[0:3, 0:3], orig)
    A = T[0:3, 0:3] * spacing[None, :]
    rho_3d = np.reshape(numpy_support.vtk_to_numpy(scalars).astype(np.float64, copy=True), ngrid, order='F')
    return {'rho_3d': rho_3d, 'r0': r0, 'step_matrix': A}

  def set_qtaim_representation(self, mol_data, preserve_by_cp_idx=False):
    if (mol_data is None):
      return
    self._cancel_qtaim_mol_worker()

    # Preserve existing NNA label visibility at matching positions (or cp_idx across periodic shifts), else initialize from namesBox
    prev_nna = []
    prev_nna_by_id = {}
    prev_cell_nna = dict(self._cell_nna_names)
    if (self._qtaim_mol_data is not None):
      old_show = self._qtaim_mol_data.get('nna_show') or {}
      for attr in (self._qtaim_mol_data.get('attractors') or []):
        if (attr['type'] == 'NNA'):
          ocid = int(attr['cp_idx'])
          ovis = bool(old_show.get(ocid, False))
          prev_nna.append((ocid, attr['xyz'], ovis))
          prev_nna_by_id[ocid] = ovis
    all_checked = (self.namesBox.checkState() == Qt.Checked)
    nna_show = mol_data.get('nna_show')
    if (nna_show is None):
      nna_show = {}
      mol_data['nna_show'] = nna_show
    new_cell_nna = {}
    cells_cur, t_vecs_cur = (
      self.orbitals.cell_translations(self._cell_counts)
      if self.isPeriodicGrid else ([(0, 0, 0)], [np.zeros(3, dtype=np.float64)])
    )
    for attr in (mol_data.get('attractors') or []):
      if (attr['type'] == 'NNA'):
        cid = int(attr['cp_idx'])
        matched_val = None
        matched_old_cid = None
        if preserve_by_cp_idx and (cid in prev_nna_by_id):
          matched_val = prev_nna_by_id[cid]
          matched_old_cid = cid
        else:
          for old_cid, p_xyz, p_vis in prev_nna:
            if (float(np.linalg.norm(attr['xyz'] - p_xyz)) < 0.05):
              matched_val = p_vis
              matched_old_cid = old_cid
              break
        nna_show[cid] = matched_val if (matched_val is not None) else all_checked
        for c_key in cells_cur:
          if (c_key == (0, 0, 0)):
            new_cell_nna[(c_key, cid)] = bool(nna_show[cid])
          elif (matched_old_cid is not None) and ((c_key, matched_old_cid) in prev_cell_nna):
            new_cell_nna[(c_key, cid)] = bool(prev_cell_nna[(c_key, matched_old_cid)])
          else:
            new_cell_nna[(c_key, cid)] = all_checked
    self._cell_nna_names = new_cell_nna

    self._remove_actor_list('_qtaim_mol_clones')
    if (self.ren is not None):
      for act in self._qtaim_mol_actors:
        self.ren.RemoveActor(act)
    self._qtaim_mol_data = mol_data
    self._qtaim_mol_actors = _get_qtaim_mod().make_qtaim_representation_actors(mol_data)
    if (self.ren is not None):
      for act in self._qtaim_mol_actors:
        self.ren.AddActor(act)
      if self.isPeriodicGrid and (self._cell_counts != (1, 1, 1)):
        for q_act in self._qtaim_mol_actors:
          q_clones = clone_translated_actors(q_act, t_vecs_cur)
          for act in q_clones:
            self.ren.AddActor(act)
          self._qtaim_mol_clones.extend(q_clones)

    cur_idx = self.moleculeButton.currentIndex()
    if (cur_idx in (0, 1, 3, 4)):
      self._last_std_molecule_rep = cur_idx
    if (cur_idx != 2):
      self.moleculeButton.blockSignals(True)
      self.moleculeButton.setCurrentIndex(2)
      self.moleculeButton.blockSignals(False)

    if (self.mol is not None):
      self.set_representation(2)
    self.update_names()
    if ((self.mosaicWindow is not None) and self.mosaicWindow.isVisible()):
      self.mosaicWindow.sync(live_only=True)

  def _on_qtaim_mol_progress(self, msg):
    self.setStatus(msg)

  def _on_qtaim_mol_finished(self, res, err_msg):
    sender = self.sender()
    if (sender is not None) and (sender is not self._qtaimMolWorker):
      return
    if (self._qtaimMolWorker is not None):
      self._qtaimMolWorker.quit()
      self._qtaimMolWorker.wait()
      self._qtaimMolWorker = None
    self._restore_qtaim_disabled_widgets()

    if (res is None):
      self.moleculeButton.blockSignals(True)
      self.moleculeButton.setCurrentIndex(self._last_std_molecule_rep)
      self.moleculeButton.blockSignals(False)
      if (self.mol is not None):
        self.set_representation(self._last_std_molecule_rep)
      if (err_msg == 'Interrupted.'):
        self.setStatus('Interrupted.', force=True)
      else:
        self.setStatus('Ready.', force=True)
        if err_msg:
          self.show_error(err_msg)
      self.vtk_update()
      return

    mol_data = _get_qtaim_mod().build_qtaim_representation_data(
      res['cps'],
      visible_cp_types=('NCP', 'NNA', 'BCP'),
      bond_paths=res.get('bond_paths'),
      shift_steps=(self.orbitals.cell_shift_steps if self.isPeriodicGrid else None),
    )
    self.set_qtaim_representation(mol_data)
    self.setStatus('Ready.', force=True)

  def molecule_changed(self, new):
    if (new in (0, 1, 3, 4)):
      self._last_std_molecule_rep = int(new)
      if (self.mol is None):
        return
      self.set_representation(new)
      self.update_names()
      if ((self.mosaicWindow is not None) and self.mosaicWindow.isVisible()):
        self.mosaicWindow.sync(live_only=True)
      return

    if (new != 2):
      return

    if (self.mol is None) or (self.orbitals is None):
      self.moleculeButton.blockSignals(True)
      self.moleculeButton.setCurrentIndex(self._last_std_molecule_rep)
      self.moleculeButton.blockSignals(False)
      return

    # Reuse already-computed QTAIM representation for the current file without re-prompting
    if (self._qtaim_mol_data is not None):
      self.set_representation(2)
      self.update_names()
      if ((self.mosaicWindow is not None) and self.mosaicWindow.isVisible()):
        self.mosaicWindow.sync(live_only=True)
      return

    qm = _get_qtaim_mod()
    choices, matched_choice = qm.resolve_active_main_density(self)
    if (not choices):
      self.moleculeButton.blockSignals(True)
      self.moleculeButton.setCurrentIndex(self._last_std_molecule_rep)
      self.moleculeButton.blockSignals(False)
      return

    chosen = self._prompt_qtaim_molecule_dialog(choices, matched_choice)
    if (chosen is None):
      self.moleculeButton.blockSignals(True)
      self.moleculeButton.setCurrentIndex(self._last_std_molecule_rep)
      self.moleculeButton.blockSignals(False)
      return

    # Reuse CPs and bond paths immediately if QTAIMWindow already computed this exact state density
    sig = qm.compute_main_density_signature(self, chosen)
    qw = self.qtaimWindow
    cached_st = qw.get_cached_qtaim_state(sig) if (qw is not None) else None
    if (
      (cached_st is not None)
      and (cached_st.get('cps') is not None)
      and (cached_st.get('bond_paths') is not None)
    ):
      mol_data = qm.build_qtaim_representation_data(
        cached_st['cps'],
        visible_cp_types=('NCP', 'NNA', 'BCP'),
        bond_paths=cached_st['bond_paths'],
        shift_steps=(self.orbitals.cell_shift_steps if self.isPeriodicGrid else None),
      )
      self.set_qtaim_representation(mol_data)
      return

    field = qm.build_field_for_choice(self, chosen)
    if (field is None) or (field.is_analytical and (field.occups.size == 0)):
      self.moleculeButton.blockSignals(True)
      self.moleculeButton.setCurrentIndex(self._last_std_molecule_rep)
      self.moleculeButton.blockSignals(False)
      self.show_error('No occupied orbitals in the selected density.')
      return

    grid_info = self._extract_density_grid_info_if_ready(chosen)
    self._cancel_qtaim_mol_worker()
    dis_list = [self.loadAction, self.saveMenu, self.clearAction, self.fileButton, self.moleculeGroup, self.cellsGroup]
    self._qtaim_disabled_widgets = [(w, w.isEnabled()) for w in dis_list]
    for w in dis_list:
      w.setEnabled(False)
    self.cancelButton.setEnabled(True)
    self.cancelButton.show()
    self.setStatus('Computing QTAIM molecular graph...', force=True)

    self._qtaimMolWorker = qm.QTAIMGraphWorker(field, grid_info=grid_info, accuracy='Medium', parent=self)
    self._qtaimMolWorker.progress.connect(self._on_qtaim_mol_progress)
    self._qtaimMolWorker.finished_result.connect(self._on_qtaim_mol_finished)
    self._qtaimMolWorker.start()

  def set_representation(self, rep):
    in_qtaim = (rep == 2)
    set_actor_group_visibility(None, self._qtaim_mol_actors, in_qtaim)
    set_actor_group_visibility(None, self._qtaim_mol_clones, in_qtaim)
    if (rep == 4):
      set_actor_group_visibility(self.mol, self._mol_clones, False)
      set_actor_group_visibility(None, self._mol_interbond_actors, False)
      set_actor_group_visibility(self.mol_nb, self._mol_nb_clones, False)
      self._update_cond_highlight()
    else:
      set_actor_group_visibility(self.mol, self._mol_clones, not in_qtaim)
      set_actor_group_visibility(None, self._mol_interbond_actors, rep in (0, 1))
      set_molecule_mappers(self.mol, self.mol_nb, rep)
      self.toggleMM(self.hideMMAction.isChecked())

  def update_names(self):
    if ((self.names is None) or (self.orbitals is None)):
      return
    hide_mm = self.hideMMAction.isChecked()
    pts = vtk.vtkPoints()
    vtkl = vtk.vtkStringArray()
    vtkl.SetName('labels')
    shown_active = []
    if self.isPeriodicGrid:
      cells, t_vecs = self.orbitals.cell_translations(self._cell_counts)
    else:
      cells, t_vecs = ([(0, 0, 0)], [np.zeros(3, dtype=np.float64)])
    self._cell_atom_names[(0, 0, 0)] = list(self._show_names)
    in_qtaim = (self.moleculeButton.currentIndex() == 2) and (self._qtaim_mol_data is not None)
    nna_show = (self._qtaim_mol_data.get('nna_show') or {}) if in_qtaim else {}
    nna_attrs = [a for a in (self._qtaim_mol_data.get('attractors') or []) if (a['type'] == 'NNA')] if in_qtaim else []
    for c_key, t_vec in zip(cells, t_vecs):
      cell_shows = self._show_names if (c_key == (0, 0, 0)) else self._cell_atom_names.get(c_key, self._show_names)
      for c, show, has_b in zip(self.orbitals.centers, cell_shows, self._atom_has_basis):
        if (has_b or (not hide_mm)):
          shown_active.append(bool(show))
          if show:
            pts.InsertNextPoint(*(c['xyz'] + t_vec))
            vtkl.InsertNextValue(c['name'])
      if in_qtaim:
        for attr in nna_attrs:
          cid = int(attr['cp_idx'])
          if (c_key == (0, 0, 0)):
            s_nna = bool(nna_show.get(cid, False))
          else:
            s_nna = bool(self._cell_nna_names.get((c_key, cid), nna_show.get(cid, False)))
          shown_active.append(s_nna)
          if s_nna:
            pts.InsertNextPoint(*(attr['xyz'] + t_vec))
            vtkl.InsertNextValue(attr['label'])
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.GetPointData().AddArray(vtkl)
    l = self.names.GetMapper()
    try:
      l.SetInputData(pd)
    except AttributeError:
      l.SetInput(pd)
    self.namesBox.blockSignals(True)
    if (shown_active and all(shown_active)):
      self.namesBox.setCheckState(Qt.Checked)
      self.namesBox.setTristate(False)
    elif (any(shown_active)):
      self.namesBox.setCheckState(Qt.PartiallyChecked)
    else:
      self.namesBox.setCheckState(Qt.Unchecked)
      self.namesBox.setTristate(False)
    self.namesBox.blockSignals(False)
    if (any(shown_active)):
      self.names.VisibilityOn()
    else:
      self.names.VisibilityOff()
    self.vtk_update()

  def toggle_names(self, state=None):
    if (self.names is None):
      return
    apply_all = False
    if (state is not None):
      if (state == Qt.PartiallyChecked):
        self.namesBox.blockSignals(True)
        self.namesBox.setCheckState(Qt.Checked)
        self.namesBox.setTristate(False)
        self.namesBox.blockSignals(False)
      else:
        self.namesBox.setTristate(False)
      apply_all = True
    elif (self.namesBox.checkState() != Qt.PartiallyChecked):
      apply_all = True
    if apply_all:
      checked = (self.namesBox.checkState() == Qt.Checked)
      n_at = len(self.orbitals.centers)
      self._show_names = [checked] * n_at
      for c_key in list(self._cell_atom_names.keys()):
        self._cell_atom_names[c_key] = [checked] * n_at
      self._cell_atom_names[(0, 0, 0)] = list(self._show_names)
      for k in list(self._cell_nna_names.keys()):
        self._cell_nna_names[k] = checked
      if (self._qtaim_mol_data is not None):
        nna_show = self._qtaim_mol_data.get('nna_show')
        if (nna_show is not None):
          for k in list(nna_show.keys()):
            nna_show[k] = checked
    self.update_names()

  _DIPOLE_COMBO_MODES = ('none', 'file', 'computed')

  def _set_dipole_item_enabled(self, idx, enabled):
    try:
      model = self.dipoleButton.model()
      it = model.item(idx) if (model is not None) else None
      if (it is not None):
        it.setEnabled(bool(enabled))
    except Exception:
      pass

  def dipole_mode(self):
    idx = self.dipoleButton.currentIndex()
    return self._DIPOLE_COMBO_MODES[idx] if (0 <= idx < len(self._DIPOLE_COMBO_MODES)) else 'none'

  def update_dipole(self, render=True):
    orb = self.orbitals
    has_file = bool((orb is not None) and hasattr(orb, 'has_file_dipole_available') and orb.has_file_dipole_available())
    has_comp = bool((orb is not None) and hasattr(orb, 'has_computed_dipole_available') and orb.has_computed_dipole_available())
    self._set_dipole_item_enabled(1, has_file)
    self._set_dipole_item_enabled(2, has_comp)
    if (not has_file) and (not has_comp):
      self._current_dipole = None
      self.dipole = None
      self.dipoleButton.blockSignals(True)
      self.dipoleButton.setCurrentIndex(0)
      self.dipoleButton.blockSignals(False)
      self.dipoleGroup.setEnabled(False)
      self.dipoleButton.setToolTip(format_dipole_tooltip(None))
      if render:
        if (orb is not None) and (self.MO is not None):
          self.set_panel()
        if self.ready:
          self.vtk_update()
      return
    self.dipoleGroup.setEnabled(True)
    if (self._dipole_pref == 'file') and has_file:
      eff_mode = 'file'
    elif (self._dipole_pref == 'computed') and has_comp:
      eff_mode = 'computed'
    else:
      eff_mode = 'none'
    target_idx = self._DIPOLE_COMBO_MODES.index(eff_mode)
    if (self.dipoleButton.currentIndex() != target_idx):
      self.dipoleButton.blockSignals(True)
      self.dipoleButton.setCurrentIndex(target_idx)
      self.dipoleButton.blockSignals(False)
    if (eff_mode == 'none'):
      self._current_dipole = None
      self.dipole = None
      self.dipoleButton.setToolTip(format_dipole_tooltip(None))
      if render:
        if (self.MO is not None):
          self.set_panel()
        if self.ready:
          self.vtk_update()
      return
    if self.isGrid:
      src = None
      if (self.orbital is not None) and (self.orbital >= 1):
        cand_src = self.orbital - 1
        if any((s[0] == cand_src) for s in orb.list_dipole_sources()):
          src = cand_src
      dip = orb.compute_dipole(source=src, mode=eff_mode)
    else:
      dip = orb.compute_dipole(mode=eff_mode)
    self._current_dipole = dip
    self.dipoleButton.setToolTip(format_dipole_tooltip(dip))
    self.dipole = build_dipole_actor(dip)
    if render:
      if (self.MO is not None):
        self.set_panel()
      if (self.ren is not None) and (self.dipole is not None):
        self.ren.ResetCameraClippingRange()
      if self.ready:
        self.vtk_update()

  def on_dipole_changed(self, index):
    if (index < 0):
      return
    self._dipole_pref = self.dipole_mode()
    self.update_dipole(render=True)

  def next_dipole(self):
    if (not self.dipoleGroup.isEnabled()) or (not self.dipoleButton.isEnabled()):
      return
    cnt = self.dipoleButton.count()
    cur = self.dipoleButton.currentIndex()
    model = self.dipoleButton.model()
    for step in range(1, cnt + 1):
      idx = (cur + step) % cnt
      it = model.item(idx) if (model is not None) else None
      if (it is None) or it.isEnabled():
        self.dipoleButton.setCurrentIndex(idx)
        break

  def left_button_press(self, obj, event):
    if (self.iren.GetShiftKey() or self.iren.GetControlKey() or self.iren.GetAltKey()):
      self._click_pos = None
    else:
      self._click_pos = self.iren.GetEventPosition()
    obj.OnLeftButtonDown()

  def left_button_release(self, obj, event):
    obj.OnLeftButtonUp()
    if (self._click_pos is None):
      return
    pos = self.iren.GetEventPosition()
    click_pos = self._click_pos
    self._click_pos = None
    if ((pos[0] - click_pos[0])**2 + (pos[1] - click_pos[1])**2 <= 9):
      self.pick_atom(*pos)

  def pick_atom(self, x, y, ren=None):
    if ((self.orbitals is None) or (self.mol is None) or (self.names is None)):
      return
    if (ren is None):
      ren = self.ren
    if self.isPeriodicGrid:
      cells, t_vecs = self.orbitals.cell_translations(self._cell_counts)
    else:
      cells, t_vecs = ([(0, 0, 0)], [np.zeros(3, dtype=np.float64)])
    rep = self.moleculeButton.currentIndex()
    if (rep == 2):
      if (self._qtaim_mol_data is None):
        return
      attrs = self._qtaim_mol_data.get('attractors') or []
      hide_mm = self.hideMMAction.isChecked()
      has_nb = (not hide_mm) and (self._atom_xyz is not None) and (self._atom_has_basis is not None) and bool(np.any(~self._atom_has_basis))
      if (not attrs) and (not has_nb):
        return
      ren.SetDisplayPoint(x, y, 0.0)
      ren.DisplayToWorld()
      p0 = np.array(ren.GetWorldPoint())
      if (p0[3] == 0.0):
        return
      p0 = p0[:3] / p0[3]
      ren.SetDisplayPoint(x, y, 1.0)
      ren.DisplayToWorld()
      p1 = np.array(ren.GetWorldPoint())
      if (p1[3] == 0.0):
        return
      p1 = p1[:3] / p1[3]
      d = p1 - p0
      norm = np.linalg.norm(d)
      if (norm == 0.0):
        return
      d /= norm

      nna_show = self._qtaim_mol_data.get('nna_show')
      if (nna_show is None):
        nna_show = {}
        self._qtaim_mol_data['nna_show'] = nna_show

      nb_radii = None
      if has_nb:
        nb_radii = np.where(self._atom_has_basis, 0.0, self._atom_r_nuc)
        if self.is_conditional_density_mode():
          nb_radii = np.where(self._atom_has_basis, 0.0, np.maximum(self._atom_r_nuc, 0.24))

      best_t = np.inf
      best_cell = None
      best_attr = None
      best_nb_idx = None
      for c_key, t_vec in zip(cells, t_vecs):
        cell_shows = self._show_names if (c_key == (0, 0, 0)) else self._cell_atom_names.get(c_key, self._show_names)
        for attr in attrs:
          a_idx = attr.get('atom_idx')
          if (attr['type'] == 'NCP') and (a_idx is not None) and (0 <= int(a_idx) < len(cell_shows)):
            lbl_shown = bool(cell_shows[int(a_idx)])
          else:
            cid = int(attr['cp_idx'])
            lbl_shown = bool(nna_show.get(cid, False)) if (c_key == (0, 0, 0)) else bool(self._cell_nna_names.get((c_key, cid), nna_show.get(cid, False)))

          if attr.get('visible', True):
            semi = np.maximum(attr['semi_axes'] * 1.25, 1e-6)
          elif lbl_shown:
            semi = np.array([0.12, 0.12, 0.12], dtype=np.float64)
          else:
            continue

          vec = attr['evecs']
          o_loc = np.dot(vec.T, p0 - (attr['xyz'] + t_vec)) / semi
          d_loc = np.dot(vec.T, d) / semi
          qa = float(np.dot(d_loc, d_loc))
          qb = float(np.dot(o_loc, d_loc))
          qc = float(np.dot(o_loc, o_loc)) - 1.0
          disc = qb * qb - qa * qc
          if (qa > 0.0) and (disc >= 0.0):
            t_hit = (-qb - np.sqrt(disc)) / qa
            if (t_hit < 0.0):
              t_hit = (-qb + np.sqrt(disc)) / qa
            if (0.0 <= t_hit < best_t):
              best_t = t_hit
              best_cell = c_key
              best_attr = attr
              best_nb_idx = None

        if (nb_radii is not None):
          v = (self._atom_xyz + t_vec[None, :]) - p0
          t_proj = np.dot(v, d)
          b2 = np.einsum('ij,ij->i', v, v) - t_proj**2
          r2 = nb_radii**2
          hit = (nb_radii > 0.0) & (b2 <= r2) & (t_proj >= 0.0)
          if np.any(hit):
            delta = np.sqrt(np.maximum(0.0, r2 - b2))
            t_near = t_proj - delta
            t_hit = np.where(hit, np.where(t_near >= 0.0, t_near, t_proj + delta), np.inf)
            idx = int(np.argmin(t_hit))
            t_val = float(t_hit[idx])
            if (0.0 <= t_val < best_t):
              best_t = t_val
              best_cell = c_key
              best_attr = None
              best_nb_idx = idx

      if (best_nb_idx is not None) and (best_cell is not None):
        if self.is_conditional_density_mode():
          self._toggle_cond_atom(best_nb_idx)
          return
        if (best_cell == (0, 0, 0)):
          self._show_names[best_nb_idx] = not self._show_names[best_nb_idx]
          self._cell_atom_names[(0, 0, 0)] = list(self._show_names)
        else:
          cur_list = list(self._cell_atom_names.get(best_cell, self._show_names))
          cur_list[best_nb_idx] = not cur_list[best_nb_idx]
          self._cell_atom_names[best_cell] = cur_list
        self.update_names()
      elif (best_attr is not None) and (best_cell is not None):
        a_idx = best_attr.get('atom_idx')
        if self.is_conditional_density_mode():
          if (best_attr['type'] == 'NCP') and (a_idx is not None) and (0 <= int(a_idx) < len(self._show_names)):
            self._toggle_cond_atom(int(a_idx))
          return
        if (best_attr['type'] == 'NCP') and (a_idx is not None) and (0 <= int(a_idx) < len(self._show_names)):
          ai = int(a_idx)
          if (best_cell == (0, 0, 0)):
            self._show_names[ai] = not self._show_names[ai]
            self._cell_atom_names[(0, 0, 0)] = list(self._show_names)
          else:
            cur_list = list(self._cell_atom_names.get(best_cell, self._show_names))
            cur_list[ai] = not cur_list[ai]
            self._cell_atom_names[best_cell] = cur_list
          self.update_names()
        elif (best_attr['type'] == 'NNA'):
          cid = int(best_attr['cp_idx'])
          if (best_cell == (0, 0, 0)):
            nna_show[cid] = not bool(nna_show.get(cid, False))
            self._cell_nna_names[((0, 0, 0), cid)] = bool(nna_show[cid])
          else:
            cur_v = bool(self._cell_nna_names.get((best_cell, cid), nna_show.get(cid, False)))
            self._cell_nna_names[(best_cell, cid)] = not cur_v
          self.update_names()
      return

    ren.SetDisplayPoint(x, y, 0.0)
    ren.DisplayToWorld()
    p0 = np.array(ren.GetWorldPoint())
    if (p0[3] == 0.0):
      return
    p0 = p0[:3] / p0[3]
    ren.SetDisplayPoint(x, y, 1.0)
    ren.DisplayToWorld()
    p1 = np.array(ren.GetWorldPoint())
    if (p1[3] == 0.0):
      return
    p1 = p1[:3] / p1[3]
    d = p1 - p0
    norm = np.linalg.norm(d)
    if (norm == 0.0):
      return
    d /= norm
    hide_mm = self.hideMMAction.isChecked()
    in_cond = self.is_conditional_density_mode()
    cond_sel = np.array([(i in self._cond_atoms) for i in range(len(self.orbitals.centers))], dtype=bool) if in_cond else None
    best_t = np.inf
    best_cell = None
    best_idx = None
    for c_key, t_vec in zip(cells, t_vecs):
      cell_shows = self._show_names if (c_key == (0, 0, 0)) else self._cell_atom_names.get(c_key, self._show_names)
      shown = np.array(cell_shows, dtype=bool)
      if (rep == 0):
        radii = np.where(shown & (self._atom_r_vdw == 0.0), self._atom_r_nuc, self._atom_r_vdw)
        if in_cond:
          radii = np.where(cond_sel, np.maximum(1.32 * np.maximum(self._atom_r_vdw, self._atom_r_nuc), 0.28), radii)
      elif (rep == 1):
        radii = np.where(self._atom_has_basis, 0.075, self._atom_r_nuc)
        if in_cond:
          radii = np.maximum(radii, 0.26)
      elif (rep == 3):
        radii = self._atom_r_nuc.copy()
        if in_cond:
          radii = np.maximum(radii, 0.24)
      else:
        radii = np.where(shown, self._atom_r_nuc, 0.0)
        if in_cond:
          radii = np.where(cond_sel, np.maximum(radii, 0.24), radii)
      if hide_mm:
        radii = np.where(self._atom_has_basis, radii, 0.0)
      if (not np.any(radii > 0.0)):
        continue
      v = (self._atom_xyz + t_vec[None, :]) - p0
      t_proj = np.dot(v, d)
      b2 = np.einsum('ij,ij->i', v, v) - t_proj**2
      r2 = radii**2
      hit = (radii > 0.0) & (b2 <= r2) & (t_proj >= 0.0)
      if (not np.any(hit)):
        continue
      t_hit = np.where(hit, t_proj - np.sqrt(np.maximum(0.0, r2 - b2)), np.inf)
      idx = int(np.argmin(t_hit))
      if (t_hit[idx] < best_t):
        best_t = float(t_hit[idx])
        best_cell = c_key
        best_idx = idx
    if (best_cell is not None) and (best_idx is not None):
      if in_cond:
        self._toggle_cond_atom(best_idx)
        return
      if (best_cell == (0, 0, 0)):
        self._show_names[best_idx] = not self._show_names[best_idx]
        self._cell_atom_names[(0, 0, 0)] = list(self._show_names)
      else:
        cur_list = list(self._cell_atom_names.get(best_cell, self._show_names))
        cur_list[best_idx] = not cur_list[best_idx]
        self._cell_atom_names[best_cell] = cur_list
      self.update_names()

  def toggle_box(self):
    if (self.box is None):
      return
    vis = self.boxBox.isChecked()
    set_actor_group_visibility(self.box, self._box_clones, vis)
    if (self.axes is not None):
      self.axes.SetVisibility(bool(vis))
    self.vtk_update()

  def reset_type(self):
    if self.is_ao_view():
      return
    orb = self.MO[self.orbital-1]
    orb.pop('newtype', None)
    self.set_typeButtonGroup()

  def type_setEnabled(self, enabled):
    self.typeLabel.setEnabled(enabled)
    self.typeGroup.setEnabled(enabled)
    self.resetButton.setEnabled(enabled)

  def typeButtonGroup_changed(self):
    try:
      tp = str(self.typeButtonGroup.checkedButton().text())
    except AttributeError:
      tp = '?'
    tp = tp.replace('&', '')
    if ((self.orbital is None) or (self.MO is None)):
      return
    if ((self.orbital > 0) and (not self.is_ao_view())):
      orb = self.MO[self.orbital-1]
      item = self.orbitalButton.findData(self.orbital)
      old = orb['type']
      if (tp == old):
        orb.pop('newtype', None)
      else:
        orb['newtype'] = tp
      self.orbitalButton.setItemText(item, self.orb_to_list(self.orbital, orb))
    self.update_mosaic_button()
    self.ren.SetBackground(*background_color[tp if self.bgcolorbytype else '?'])
    self.vtk_update()
    self.set_panel()

  def set_typeButtonGroup(self):
    init = self.typeButtonGroup.checkedId()
    if ((self.orbital is None) or (self.MO is None)):
      tp = '?'
    else:
      if (self.orbital < 1):
        tp = ''
      else:
        orb = self.MO[self.orbital-1]
        try:
          tp = orb.get('newtype', orb['type'])
        except:
          tp = ''
    if (tp == 'F'):
      self.frozenButton.setChecked(True)
    elif (tp == 'I'):
      self.inactiveButton.setChecked(True)
    elif (tp == '1'):
      self.RAS1Button.setChecked(True)
    elif (tp == '2'):
      self.RAS2Button.setChecked(True)
    elif (tp == '3'):
      self.RAS3Button.setChecked(True)
    elif (tp == 'S'):
      self.secondaryButton.setChecked(True)
    elif (tp == 'D'):
      self.deletedButton.setChecked(True)
    else:
      self.typeButtonGroup.setExclusive(False)
      for b in self.typeButtonGroup.buttons():
        b.setChecked(False)
      self.typeButtonGroup.setExclusive(True)
    if (self.typeButtonGroup.checkedId() != init):
      self.typeButtonGroup_changed()

  def _panel_color_by_suffix(self):
    if (not self.is_esp_colors_active()):
      return ''
    mode = self._color_source_mode()
    if (mode == 'ext') and (self._ext_color_data is not None):
      return ', colored by {0}'.format(self._ext_color_data['panel_label'])
    if self._current_esp_include_nuc():
      return ', colored by ESP'
    return ', colored by electronic ESP'

  def set_panel(self):
    # Update the description text
    if (self.orbital is None):
      tp = ''
    elif (self.orbital > 0):
      tp = self.MO[self.orbital-1]['type']
    elif (self.orbital < 1):
      tp = '2'
    else:
      tp = '?'
    text = ''
    try:
      if (len(self.MO) == len(self.orbitals.base_MO[0])):
        modified = not np.allclose(self.MO[self.orbital-1]['coeff'], self.orbitals.base_MO[0][self.orbital-1]['coeff'])
      else:
        modified = True
    except (TypeError, KeyError, AttributeError):
      modified = False
    base_dens, is_so = parse_density_label(self.dens)
    so_tag = ' (SO)' if is_so else (' (SF)' if getattr(self.orbitals, 'has_so', False) else '')
    if self.is_ao_view():
      if (hasattr(self.orbitals, 'N_bas') and (len(self.orbitals.N_bas) > 1)):
        bmode = 'atom-centered' if (self.root == 'atom') else 'symmetry-adapted'
        text = '{0} ({1})\n'.format(self.dens, bmode)
      else:
        text = '{0}\n'.format(self.dens)
    elif (self.rootGroup.isEnabled()):
      if is_so or (self.orbitals.wf in ['PT2', 'SI']):
        state = 'State'
      else:
        state = 'Root'
      if (len(self.MO) == 0):
        text = 'Nothing\n'
      elif ((not modified) and (self.orbital > 0) and (not is_so)):
        if (self.orbitals.wf == 'PT2'):
          text = 'Reference\n'
        else:
          text = 'State average{0}\n'.format(so_tag)
      elif (base_dens in ['State', 'Spin']):
        if (self.root == 0):
          if (self.orbitals.wf == 'PT2') and (not is_so):
            text = 'Reference\n'
          elif is_so or (self.orbitals.wf == 'SI'):
            text = 'Average{0}\n'.format(so_tag)
          else:
            text = 'State average{0}\n'.format(so_tag)
        else:
          text = '{0}{1} {2}\n'.format(state, so_tag, self.rootButton.currentText().split(':')[0])
      elif (base_dens == 'Difference'):
        text = 'Difference{0} from {1} {2} to {3}\n'.format(so_tag, state.lower(), *self.rootButton.currentText().split(u' → '))
      elif (base_dens.startswith('Transition')):
        ttype = self.spin
        if ('alpha' in self.dens):
          ttype = 'alpha, {0}'.format(ttype)
        elif ('beta' in self.dens):
          ttype = 'beta, {0}'.format(ttype)
        rt_txt = self.rootButton.currentText()
        parts = rt_txt.split(u' → ')
        if (len(parts) == 2):
          text = 'Transition{0} ({1}) from {2} {3} to {4}\n'.format(so_tag, ttype, state.lower(), *parts)
        else:
          text = 'Transition{0} ({1}) ({2})\n'.format(so_tag, ttype, rt_txt)
      elif (base_dens == 'WFA'):
        text = 'WFA ({0})'.format(self.rootButton.currentText())
        if (self.spin):
          text += ' ({0})'.format(self.spin)
        text += '\n'
    cells_sfx = u' [{0}×{1}×{2} cells]'.format(*self._cell_counts) if (self.isPeriodicGrid and (self._cell_counts != (1, 1, 1))) else ''
    if (self.orbital is None):
      pass
    elif ((self.orbital <= 0) and (len(self.MO) > 0)):
      lbl_cur = self.orbitalButton.currentText()
      if self.is_conditional_density_mode() and self._cond_atoms:
        frag_str = format_atom_selection(self._cond_atoms)
        lbl_cur = '{0} [atoms: {1}]'.format(lbl_cur, frag_str)
      elif (self.orbital <= _ESP_ORB_BASE) and (not self.is_difference_density_mode()) and (not self._current_esp_include_nuc()):
        lbl_cur = '{0}, electronic only'.format(lbl_cur)
      text += '{0} ({1:.4f} electrons){2}{3}'.format(lbl_cur, self.orbitals.total_occup, self._panel_color_by_suffix(), cells_sfx)
    else:
      if (self.orbital is not None):
        orb = self.MO[self.orbital-1]
        tp = orb.get('newtype', orb['type'])
        if ('label' in orb):
          text += '{0}{1}{2}'.format(orb['label'], self._panel_color_by_suffix(), cells_sfx)
        else:
          if (self.nosym):
            sym = ''
          else:
            m = orb.get('_sym_num')
            if (m is None):
              m = sum(1 for o in self.MO[:self.orbital] if (o['sym'] == orb['sym']))
            sym = ' [{0}, {1}]'.format(orb['sym'], m)
          text += '#{0}{1}   E: {2:.6f}   occ: {3:.4f}   {4}{5}'.format(self.orbital, sym, orb['ene'], orb['occup'], tp, cells_sfx)
        if (self.show_lowdin and (not self.isGrid) and (not self.is_ao_view())):
          comp_info = self.orbitals.compute_mo_compositions(mo_list=self.MO)
          if (0 <= self.orbital - 1 < len(comp_info['summaries'])):
            comp_sum = comp_info['summaries'][self.orbital - 1]
            if comp_sum:
              text += u'\nLöwdin: {0}'.format(comp_sum)
    if ((self.dipole_mode() != 'none') and (self._current_dipole is not None)):
      dip_sum = format_dipole_summary(self._current_dipole)
      if dip_sum:
        text += '\n' + dip_sum
    # Update the counts
    irrep = [i for i in self.orbitals.irrep if (i != 'z')]
    nsym = len(irrep)
    sym_map = {s: idx for idx, s in enumerate(irrep)}
    types = {k:[0]*nsym for k in ['F', 'I', '1', '2', '3', 'S', 'D']}
    for o in self.MO:
      idx = sym_map.get(o['sym'])
      if (idx is not None):
        tp = o.get('newtype', o['type'])
        if (tp in types):
          types[tp][idx] += 1
    text += '\n' + '   '.join(['{0}: {1}'.format(i, ','.join(map(str, types[i]))) for i in ['F', 'I', '1', '2', '3', 'S', 'D'] if (sum(types[i]) > 0)])
    if (self.panel is None):
      self.panel = vtk.vtkTextActor()
      if (self.monoFont is not None):
        self.panel.GetTextProperty().SetFontFamily(vtk.VTK_FONT_FILE)
        self.panel.GetTextProperty().SetFontFile(self.monoFont)
      self.panel.GetTextProperty().SetFontSize(12)
      self.panel.GetTextProperty().SetLineSpacing(1.2)
      self.panel.GetTextProperty().SetBackgroundOpacity(0.1)
      self.panel.SetPosition(5, 5)
      self.panel.SetWidth(300)
      self.panel.SetHeight(300)
    self.panel.SetInput(text)
    self.vtk_update()

  def boxSizeBox_changed(self):
    try:
      value = [float(i) for i in re.split(r'[ ,]+', str(self.boxSizeBox.text()).strip())]
      assert (len(value) == 3) and all([i > 0 for i in value])
      self.boxSize = value
      self.boxSizeBox.blockSignals(True)
      self.boxSizeBox.setText('{0}, {1}, {2}'.format(*self.boxSize))
      self.boxSizeBox.blockSignals(False)
    except Exception as e:
      self.boxSizeBox.blockSignals(True)
      if (self.boxSize is None):
        self.boxSizeBox.setText('')
      else:
        self.boxSizeBox.setText('{0}, {1}, {2}'.format(*self.boxSize))
      self.boxSizeBox.blockSignals(False)

  def edit_transform(self):
    self._toggle_dock(self.transformDock, self.transformButton.isChecked())

  def gridPointsBox_changed(self):
    try:
      value = int(self.gridPointsBox.text())
      assert 2 <= value <= 200
      self.gridPoints = value
    except:
      self.gridPointsBox.blockSignals(True)
      if (self.gridPoints is None):
        self.gridPointsBox.setText('')
      else:
        self.gridPointsBox.setText('{0}'.format(self.gridPoints))
      self.gridPointsBox.blockSignals(False)

  def cancel(self):
    if ((self._qtaimMolWorker is not None) and self._qtaimMolWorker.isRunning()):
      self._qtaimMolWorker.cancel()
    elif ((self._computeVolumeThread is not None) and self._computeVolumeThread.isRunning()):
      self.interrupt.put(True)
    elif ((self.mosaicWindow is not None) and self.mosaicWindow._computing):
      self.interrupt.put(True)
    elif ((self.qtaimWindow is not None) and self.qtaimWindow.is_computing()):
      self.qtaimWindow.cancel_computation()

  def _writer_context(self):
    in_ao = (self.orbitals is not None) and self.is_ao_view()
    has_vol = (self._surface_actor is not None)
    return WriterContext(in_ao_view=in_ao, has_volume=has_vol)

  def _update_save_actions(self):
    ctx = self._writer_context()
    data = getattr(self, '_orbitals', None)
    for fmt_id, act in self._writer_actions.items():
      writer = get_writer(fmt_id)
      act.setEnabled((writer is not None) and writer.can_write(data, ctx))
    if hasattr(self, 'overwriteAction'):
      self.overwriteAction.setEnabled(can_overwrite(data, ctx))

  def refresh_save_menu(self):
    sep_action = None
    for act in list(self.saveMenu.actions()):
      if act.isSeparator() or (act is self.screenshotAction):
        sep_action = act
        break
      self.saveMenu.removeAction(act)
    for act in self._writer_actions.values():
      try:
        act.triggered.disconnect()
      except Exception:
        pass
    self._writer_actions = OrderedDict()
    for writer in get_writers():
      act = getattr(self, writer.legacy_action_attr, None) if writer.legacy_action_attr else None
      if (act is None):
        act = QAction(writer.menu_text, self)
        if writer.shortcut:
          act.setShortcut(QKeySequence(writer.shortcut))
      else:
        act.setText(writer.menu_text)
      act.setToolTip(writer.tooltip)
      act.triggered.connect(partial(self.save_as_format, writer.format_id))
      if (sep_action is not None):
        self.saveMenu.insertAction(sep_action, act)
      else:
        self.saveMenu.addAction(act)
      self._writer_actions[writer.format_id] = act
    self._update_save_actions()

  def _extract_current_volume_payload(self):
    data = self.xyz.GetInput()
    ngrid = [0, 0, 0]
    data.GetDimensions(ngrid)
    spacing = data.GetSpacing()
    orig = [float(v) for v in data.GetOrigin()] + [1.0]
    transform = self.xyz.GetTransform().GetMatrix()
    transform.MultiplyPoint(orig, orig)
    origin = np.array(orig[0:3], dtype=np.float64)
    step_matrix = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
      axis = [0.0, 0.0, 0.0, 0.0]
      axis[i] = float(spacing[i])
      axis = transform.MultiplyPoint(axis)
      step_matrix[:, i] = axis[0:3]
    if (self.orbital is not None) and (self.orbital > 0):
      try:
        note = ' {0}'.format(self.notes[self.orbital - 1]['note'])
      except Exception:
        note = ''
    else:
      note = ''
    comp_tag = ''
    if (self._complex_volume_data is not None):
      comp_eff = self.get_effective_sign_spec()[0]
      if (comp_eff == 'rot'):
        comp_tag = ' [Re(exp(-i*{0:.6f})*phi)]'.format(self._complex_phase)
      else:
        comp_tag = {'abs_phase': ' [|phi|]', 're': ' [Re]', 'im': ' [Im]'}.get(comp_eff, '')
    elif self.is_conditional_density_mode() and self._cond_atoms:
      frag_str = format_atom_selection(self._cond_atoms)
      comp_tag = ' [atoms: {0}]'.format(frag_str)
    vol = numpy_support.vtk_to_numpy(data.GetPointData().GetScalars()).reshape(ngrid[::-1]).T
    if self.isPeriodicGrid:
      vol = self.orbitals.native_volume(vol)
    return VolumePayload(
      centers=self.orbitals.centers,
      origin=origin,
      step_matrix=step_matrix,
      volume=vol,
      comment1='File generated by {0} from {1}'.format(__appname__, self._display_source_path()),
      comment2='{0}{1} {2}'.format(self.orbitalButton.currentText(), comp_tag, note),
    )

  def save_as_format(self, format_id, filename=None):
    writer = get_writer(format_id)
    if (writer is None):
      return
    ctx = self._writer_context()
    if (not writer.can_write(self.orbitals, ctx)):
      return
    if (not isinstance(filename, str)) or (not filename):
      flt = get_save_dialog_filter(format_id, all_files_first=True)
      result = QFileDialog.getSaveFileName(self, writer.dialog_title, '', flt)
      try:
        filename, _ = result
      except ValueError:
        filename = result
    if (not filename):
      return
    try:
      if (writer.target_kind == 'volume'):
        payload = self._extract_current_volume_payload()
        writer.write(str(filename), payload, tmpdir=self._tmpdir)
      else:
        notes = [n['note'] for n in self.notes] if (self.notes is not None) else None
        writer.write(
          str(filename), self.orbitals,
          notes=notes, active_mo=self.MO,
          source_label=self.filename, tmpdir=self._tmpdir,
        )
    except Exception as e:
      error = 'Error writing {0} file {1}:\n{2}'.format(writer.format_id, filename, e)
      traceback.print_exc()
      self.show_error(error)

  def write_hdf5(self, filename=None):
    self.save_as_format('hdf5', filename=(filename if isinstance(filename, str) else None))

  def _write_hdf5(self, filename):
    self.save_as_format('hdf5', filename=str(filename))

  def write_inporb(self, filename=None):
    self.save_as_format('inporb', filename=(filename if isinstance(filename, str) else None))

  def _write_inporb(self, filename):
    self.save_as_format('inporb', filename=str(filename))

  def write_cube(self, filename=None):
    self.save_as_format('cube', filename=(filename if isinstance(filename, str) else None))

  def overwrite(self):
    ctx = self._writer_context()
    writer = get_overwrite_writer(self.orbitals, ctx)
    if (writer is None):
      return
    target_path = self.orbitals.file
    message = 'Are you sure you want to overwrite the current file?<br/>{}'.format(target_path)
    if (QMessageBox.question(self, 'Overwrite?', message, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes):
      return
    self.save_as_format(writer.format_id, filename=target_path)

  def prev_dens(self):
    if (not self.densityTypeButton.isEnabled()):
      return
    self.densityTypeButton.setEnabled(False)
    index = self.densityTypeButton.currentIndex()
    if (index > 0):
      self.densityTypeButton.setCurrentIndex(index-1)
    self.densityTypeButton.setEnabled(True)

  def next_dens(self):
    if (not self.densityTypeButton.isEnabled()):
      return
    self.densityTypeButton.setEnabled(False)
    index = self.densityTypeButton.currentIndex()
    if (index < self.densityTypeButton.count()-1):
      self.densityTypeButton.setCurrentIndex(index+1)
    self.densityTypeButton.setEnabled(True)

  def prev_root(self):
    if (not self.rootButton.isEnabled()):
      return
    self.rootButton.setEnabled(False)
    index = self.rootButton.currentIndex()
    if (index > 0):
      self.rootButton.setCurrentIndex(index-1)
    self.rootButton.setEnabled(True)

  def next_root(self):
    if (not self.rootButton.isEnabled()):
      return
    self.rootButton.setEnabled(False)
    index = self.rootButton.currentIndex()
    if (index < self.rootButton.count()-1):
      self.rootButton.setCurrentIndex(index+1)
    self.rootButton.setEnabled(True)

  def prev_irrep(self):
    if (not self.irrepButton.isEnabled()):
      return
    self.irrepButton.setEnabled(False)
    index = self.irrepButton.currentIndex()
    if (index > 0):
      self.irrepButton.setCurrentIndex(index-1)
    self.irrepButton.setEnabled(True)

  def next_irrep(self):
    if (not self.irrepButton.isEnabled()):
      return
    self.irrepButton.setEnabled(False)
    index = self.irrepButton.currentIndex()
    if (index < self.irrepButton.count()-1):
      self.irrepButton.setCurrentIndex(index+1)
    self.irrepButton.setEnabled(True)

  def prev_orbital(self):
    if (not self.orbitalButton.isEnabled()):
      return
    self.orbitalButton.setEnabled(False)
    index = self.orbitalButton.currentIndex()
    if (index > 0):
      self.orbitalButton.setCurrentIndex(index-1)
    self.orbitalButton.setEnabled(True)

  def next_orbital(self):
    if (not self.orbitalButton.isEnabled()):
      return
    self.orbitalButton.setEnabled(False)
    index = self.orbitalButton.currentIndex()
    if (index < self.orbitalButton.count()-1):
      self.orbitalButton.setCurrentIndex(index+1)
    self.orbitalButton.setEnabled(True)

  def select_alpha(self):
    if (not self.spinButton.isEnabled()):
      return
    index = self.spinButton.findText('alpha')
    if (index < 0):
      index = self.spinButton.findText('hole')
    if (index >= 0):
      self.spinButton.setCurrentIndex(index)

  def select_beta(self):
    if (not self.spinButton.isEnabled()):
      return
    index = self.spinButton.findText('beta')
    if (index < 0):
      index = self.spinButton.findText('particle')
    if (index >= 0):
      self.spinButton.setCurrentIndex(index)

  def select_natural(self):
    if (not self.spinButton.isEnabled()):
      return
    index = self.spinButton.findText('—')
    if (index >= 0):
      self.spinButton.setCurrentIndex(index)

  def increase_isovalue(self, more=False):
    if (not self.isovalueSlider.isEnabled()):
      return
    value = self.isovalueSlider.value()
    if (more):
      step = self.isovalueSlider.pageStep()
    else:
      step = self.isovalueSlider.singleStep()
    self.isovalueSlider.setValue(value+step)

  def decrease_isovalue(self, more=False):
    if (not self.isovalueSlider.isEnabled()):
      return
    value = self.isovalueSlider.value()
    if (more):
      step = self.isovalueSlider.pageStep()
    else:
      step = self.isovalueSlider.singleStep()
    self.isovalueSlider.setValue(value-step)

  def increase_opacity(self, more=False):
    if (not self.opacitySlider.isEnabled()):
      return
    value = self.opacitySlider.value()
    if (more):
      step = self.opacitySlider.pageStep()
    else:
      step = self.opacitySlider.singleStep()
    self.opacitySlider.setValue(value+step)

  def decrease_opacity(self, more=False):
    if (not self.opacitySlider.isEnabled()):
      return
    value = self.opacitySlider.value()
    if (more):
      step = self.opacitySlider.pageStep()
    else:
      step = self.opacitySlider.singleStep()
    self.opacitySlider.setValue(value-step)

  def prev_sign(self):
    if (not self.signButton.isEnabled()):
      return
    index = self.signButton.currentIndex()
    index = (index-1) % self.signButton.count()
    self.signButton.setCurrentIndex(index)

  def next_sign(self):
    if (not self.signButton.isEnabled()):
      return
    index = self.signButton.currentIndex()
    index = (index+1) % self.signButton.count()
    self.signButton.setCurrentIndex(index)

  def _step_molecule(self, delta, wrap=True):
    if (not self.moleculeButton.isEnabled()):
      return
    cnt = self.moleculeButton.count()
    cur = self.moleculeButton.currentIndex()
    model = self.moleculeButton.model()
    skip_qtaim = (self._qtaim_mol_data is None)
    if wrap:
      for step in range(1, cnt + 1):
        idx = (cur + delta * step) % cnt
        if skip_qtaim and (idx == 2):
          continue
        it = model.item(idx) if (model is not None) else None
        if (it is None) or it.isEnabled():
          self.moleculeButton.setCurrentIndex(idx)
          break
    else:
      idx = cur + delta
      while (0 <= idx < cnt):
        if (not (skip_qtaim and (idx == 2))):
          it = model.item(idx) if (model is not None) else None
          if (it is None) or it.isEnabled():
            self.moleculeButton.setCurrentIndex(idx)
            break
        idx += delta

  def prev_molecule(self):
    self._step_molecule(-1, wrap=True)

  def next_molecule(self):
    self._step_molecule(1, wrap=True)

  def show_file_info(self):
    if (self.orbitals is None):
      return
    if (self.fileInfoDialog is None):
      self.fileInfoDialog = FileInfoDialog(self)
    self.fileInfoDialog.set_info(self.orbitals)
    self.fileInfoDialog.show()
    self.fileInfoDialog.raise_()
    self.fileInfoDialog.activateWindow()

  def show_keys(self):
    if (self.keymess is None):
      self.keymess = ScrollMessageBox(self)
    self.keymess.show()
    self.keymess.activateWindow()

  def show_about(self):
    python_version = sys.version
    vtk_version = vtk.vtkVersion.GetVTKVersion()
    env = []
    for var in ['PEGAMOID_NO_QGL', 'PEGAMOID_MAXSCRATCH', 'PEGAMOID_THREADS', 'PEGAMOID_BACKEND', 'PEGAMOID_DISABLE_OPACITY', 'PEGAMOID_NUMERICAL_LAPLACIAN', 'PEGAMOID_DEBUG']:
      val = os.environ.get(var, None)
      if val:
        env.append('{0}={1}'.format(var, val))
    if env:
      env = '<p>' + '<br/>'.join(env) + '</p>'
    else:
      env = ''
    QMessageBox.about(self, 'About {0}'.format(__appname__),
                      u'''<h2>{0} v{1}</h2>
                      <p>An orbital viewer ideal for OpenMolcas.<br>
                      {2}, {3}</p>
                      <p>{0} can open wavefunction files in <i>HDF5</i>, <i>TREXIO</i>, <i>FCHK</i>, <i>Molden</i>, <i>ORCA JSON</i>, <i>WFX</i> and <i>WFN</i> formats,
                      and volumetric files in <i>Luscus</i>, <i>grid</i>, <i>cube</i>, <i>XSF</i> and <i>VASP</i> (<i>CHGCAR</i>, <i>ELFCAR</i>, <i>LOCPOT</i>) formats;
                      after loading an HDF5 file, it can also read files in <i>InpOrb</i> format.<br>
                      It can modify orbital types and save the result in <i>HDF5</i> and <i>InpOrb</i> formats, or save the volume data in formatted <i>cube</i> format.</p>
                      <p>Use and redistribute under the terms of the GNU General Public License.</p>
                      <p><b>Python</b>: {4}<br>
                      <b>Qt API</b>: {5}<br>
                      <b>VTK</b>: {6}<br>
                      <b>Compute</b>: {7}</p>
                      {8}
                      <p>Settings stored in: {9}</p>
                      '''.format(__appname__, __version__, __copyright__, __author__, python_version, QtVersion, vtk_version, compute_summary(), env, self.settings.fileName())
                      )

  def show_screenshot(self):
    if (self.screenshot is None):
      self.screenshot = TakeScreenshot(self)
      self.screenshot.set_custom_width(qt_to_py(self.settings.value('Screenshots/width', ''), str))
      self.screenshot.set_custom_height(qt_to_py(self.settings.value('Screenshots/height', ''), str))
      self.screenshot.transparentBox.setChecked(qt_to_bool(self.settings.value('Screenshots/transparent', 'true')))
      self.screenshot.panelBox.setChecked(qt_to_bool(self.settings.value('Screenshots/panel', 'false')))
    self.screenshot.sync_default_size(force=True)
    self.screenshot.show()
    self.screenshot.raise_()
    self.screenshot.activateWindow()

  def show_error(self, error):
    msg = QMessageBox()
    msg.setIcon(QMessageBox.Critical)
    msg.setText(error)
    msg.setWindowTitle('Error')
    msg.setStandardButtons(QMessageBox.Ok)
    exec_qt(msg)
    del msg

  def orthographic(self, enabled):
    if (self.ren is None):
      return
    set_camera_orthographic(self.ren.GetActiveCamera(), enabled)
    self.vtk_update()

  def reset_camera(self, restore=False, align=False):
    reset_vtk_camera(self.ren, restore=restore, align=align, transform=self.transform)
    self.vtk_update()

  def copy_camera(self):
    return copy_camera_to_clipboard(self)

  def paste_camera(self, text=None):
    return paste_camera_from_clipboard(self, text=text)

  def current_grid_spec(self):
    if (self.orbitals is None):
      return None
    if self.isGrid:
      return GridSpec(self.orbitals.origin, self.orbitals.step_matrix, self.orbitals.ngrid)
    if (self.boxSize is None) or (self.gridPoints is None):
      return None
    return GridSpec.from_box(self.boxSize, self.gridPoints, transform=self.transform, center=self.orbitals.geomcenter)

  def copy_grid(self):
    gs = self.current_grid_spec()
    if (gs is None):
      return None
    grid_str = format_grid(gs)
    cb = QApplication.clipboard()
    if (cb is not None):
      cb.setText(grid_str)
    self.setStatus('Grid specification copied to clipboard.', force=True)
    return grid_str

  def paste_grid(self, text=None):
    if (self.orbitals is None):
      return False
    if self.isGrid:
      self.show_error('Cannot apply a grid specification to a precomputed grid file.')
      return False
    if (not isinstance(text, str)):
      cb = QApplication.clipboard()
      text = cb.text() if (cb is not None) else ''
    text = str(text or '').strip()
    if (not text):
      self.show_error('Clipboard does not contain a grid specification.')
      return False
    try:
      gs = parse_grid(text)
    except ValueError as e:
      self.show_error('Invalid grid specification in clipboard:\n{0}'.format(e))
      return False
    box_size, points, transform_16 = grid_to_box_transform(gs, geomcenter=self.orbitals.geomcenter)
    self._transform = list(transform_16)
    self._boxSize = list(box_size)
    self._gridPoints = int(points)
    self.boxSizeBox.blockSignals(True)
    self.boxSizeBox.setText('{0}, {1}, {2}'.format(*self._boxSize))
    self.boxSizeBox.blockSignals(False)
    self.gridPointsBox.blockSignals(True)
    self.gridPointsBox.setText('{0}'.format(self._gridPoints))
    self.gridPointsBox.blockSignals(False)
    self.transformDock.set_boxes(self._transform)
    self.build_grid()
    self.setStatus('Grid specification applied.', force=True)
    return True

  def toggleMM(self, value):
    show_nb = not (value or (self.moleculeButton.currentIndex() == 4))
    set_actor_group_visibility(self.mol_nb, self._mol_nb_clones, show_nb)
    self._update_cond_highlight()
    self.update_names()
    self.vtk_update()

  def toggleAA(self, value):
    self.ren.SetUseFXAA(value)
    self.vtk_update()

  def toggle_axis_widget(self, value):
    if (not getattr(self.vtkWidget, '_offscreen_noop', False)):
      self.axisWidget.SetEnabled(value)
      if (value):
        try:
          self.axisWidget.InteractiveOff()
        except AttributeError:
          pass
    self.vtk_update()

  def sync_mosaic_camera(self, obj=None, event=None):
    if (self._syncing):
      return
    if ((self.mosaicWindow is not None) and self.mosaicWindow.isVisible()) or (
      (self.volumeWindow is not None) and self.volumeWindow.isVisible() and self.volumeWindow.linkCamCheck.isChecked()
    ):
      if (not self._mosaic_sync_pending):
        self._mosaic_sync_pending = True
        QTimer.singleShot(0, self._do_sync_mosaic_camera)

  def _do_sync_mosaic_camera(self):
    self._mosaic_sync_pending = False
    if (self._syncing):
      return
    need_m = (self.mosaicWindow is not None) and self.mosaicWindow.isVisible()
    need_v = (self.volumeWindow is not None) and self.volumeWindow.isVisible() and self.volumeWindow.linkCamCheck.isChecked()
    if need_m or need_v:
      self._syncing = True
      try:
        if need_m:
          self.mosaicWindow.render_live_views()
        if need_v:
          self.volumeWindow.sync_camera_from_main()
        self.vtkWidget.GetRenderWindow().MakeCurrent()
      finally:
        self._syncing = False

  def vtk_update(self):
    if (self.ready):
      self.ren.ResetCameraClippingRange()
      self.vtkWidget.GetRenderWindow().Render()
      if ((self.mosaicWindow is not None) and self.mosaicWindow.isVisible()):
        self.mosaicWindow.sync(live_only=True)
      if ((self.qtaimWindow is not None) and self.qtaimWindow.isVisible()):
        self.qtaimWindow.sync_scene_from_main()
      if ((self.volumeWindow is not None) and self.volumeWindow.isVisible()):
        self.volumeWindow.sync_appearance_from_main()

