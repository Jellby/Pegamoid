################################################################################
# Interactive 3D Volume Rendering testing window for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import math
import os
import numpy as np

from pegamoid.importqt import (
  Qt, QSize, QColor, QPainter, QPen, QBrush, QLinearGradient, QPainterPath,
  QMainWindow, QWidget, QFrame, QScrollArea, QGroupBox, QGridLayout,
  QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QCheckBox, QSlider,
  QPushButton, QSplitter, QFileDialog, QSizePolicy,
)
from pegamoid.functions import background_color
from pegamoid.vtk_tools import (
  vtk, numpy_support, set_opacity_wrapper, clone_translated_actors,
  clone_intercell_bond_actors, make_image_contour_filter,
  attach_volume_lighting_shader,
)
from pegamoid.widgets import SimpleVTK
from pegamoid.render import (
  build_molecule_actors, set_molecule_mappers,
  tile_periodic_dimensions, tile_periodic_array,
  volume_world_scales, VOL_GRAD_REF_STEP, filter_safe_tf_nodes,
)


# Curated color palettes: list of (t in [0, 1], (r, g, b))
_UNSIGNED_PALETTES = {
  'Viridis': [
    (0.00, (0.267, 0.005, 0.329)),
    (0.25, (0.230, 0.322, 0.546)),
    (0.50, (0.128, 0.567, 0.551)),
    (0.75, (0.369, 0.789, 0.383)),
    (1.00, (0.993, 0.906, 0.144)),
  ],
  'Inferno': [
    (0.00, (0.001, 0.000, 0.014)),
    (0.25, (0.342, 0.062, 0.429)),
    (0.50, (0.735, 0.216, 0.330)),
    (0.75, (0.978, 0.558, 0.035)),
    (1.00, (0.988, 0.998, 0.645)),
  ],
  'Plasma': [
    (0.00, (0.050, 0.030, 0.528)),
    (0.25, (0.494, 0.012, 0.658)),
    (0.50, (0.798, 0.280, 0.470)),
    (0.75, (0.973, 0.586, 0.252)),
    (1.00, (0.940, 0.975, 0.131)),
  ],
  'Blue-White': [
    (0.00, (0.05, 0.18, 0.45)),
    (0.45, (0.18, 0.55, 0.90)),
    (0.80, (0.72, 0.90, 1.00)),
    (1.00, (1.00, 1.00, 1.00)),
  ],
  'Grayscale': [
    (0.00, (0.15, 0.15, 0.15)),
    (0.50, (0.60, 0.60, 0.60)),
    (1.00, (1.00, 1.00, 1.00)),
  ],
}

_SIGNED_PALETTES = {
  'Cool-Warm': ((0.18, 0.42, 0.95), (0.92, 0.22, 0.18)),
  'Purple-Teal': ((0.62, 0.22, 0.88), (0.08, 0.72, 0.65)),
  'Cyan-Amber': ((0.06, 0.78, 0.95), (0.98, 0.58, 0.08)),
}

_TF_MODES = (
  ('power', 'Power (|v|^γ)'),
  ('prob', 'Probability (|φ|²)'),
  ('log', 'Logarithmic (log |v|)'),
  ('gaussian', 'Gaussian shell'),
  ('sigmoid', 'Sigmoid (soft step)'),
  ('multishell', 'Multi-shell (3 bands)'),
)

_MAIN_PALETTE_LABEL = u'Main (+/\u2212)'
_GAMMA_LOG_MIN = math.log10(0.05)
_GAMMA_LOG_MAX = math.log10(20.0)
_UNIT_LOG_MIN = math.log10(0.01)
_UNIT_LOG_MAX = math.log10(50.0)

_PRESETS = (
  ('Soft Cloud', {
    'tf_mode': 'power', 'vmin_frac': 0.30, 'vmax_frac': 4.0, 'opacity': 0.35,
    'gamma': 1.4, 'unit_dist': 1.2, 'blend': 'Composite', 'shade': False,
    'ambient': 0.30, 'diffuse': 0.75, 'specular': 0.25, 'spec_pow': 25.0,
    'grad_op': False, 'grad_cut': 0.15, 'bg': 'Sync main', 'palette': _MAIN_PALETTE_LABEL,
    'boost': 1.0, 'interp': 'Linear', 'jitter': True, 'auto_sample': True,
  }),
  ('Probability (|φ|²)', {
    'tf_mode': 'prob', 'vmin_frac': 0.25, 'vmax_frac': 4.5, 'opacity': 0.45,
    'gamma': 1.0, 'unit_dist': 1.0, 'blend': 'Composite', 'shade': False,
    'ambient': 0.30, 'diffuse': 0.75, 'specular': 0.25, 'spec_pow': 25.0,
    'grad_op': False, 'grad_cut': 0.15, 'bg': 'Sync main', 'palette': _MAIN_PALETTE_LABEL,
    'boost': 1.0, 'interp': 'Linear', 'jitter': True, 'auto_sample': True,
  }),
  ('Glowing (Additive)', {
    'tf_mode': 'prob', 'vmin_frac': 0.20, 'vmax_frac': 5.0, 'opacity': 0.18,
    'gamma': 1.2, 'unit_dist': 1.2, 'blend': 'Additive', 'shade': False,
    'ambient': 0.30, 'diffuse': 0.75, 'specular': 0.25, 'spec_pow': 25.0,
    'grad_op': False, 'grad_cut': 0.15, 'bg': 'Black', 'palette': _MAIN_PALETTE_LABEL,
    'boost': 1.3, 'interp': 'Linear', 'jitter': True, 'auto_sample': True,
  }),
  ('Shaded Volume', {
    'tf_mode': 'sigmoid', 'vmin_frac': 0.55, 'vmax_frac': 2.5, 'opacity': 0.75,
    'gamma': 2.2, 'unit_dist': 0.8, 'blend': 'Composite', 'shade': True,
    'ambient': 0.30, 'diffuse': 0.75, 'specular': 0.25, 'spec_pow': 25.0,
    'grad_op': True, 'grad_cut': 0.15, 'bg': 'Sync main', 'palette': _MAIN_PALETTE_LABEL,
    'boost': 1.0, 'interp': 'Linear', 'jitter': True, 'auto_sample': True,
  }),
  ('Electron Density (Log)', {
    'tf_mode': 'log', 'vmin_frac': 0.04, 'vmax_frac': 40.0, 'opacity': 0.45,
    'gamma': 1.3, 'unit_dist': 1.5, 'blend': 'Composite', 'shade': False,
    'ambient': 0.30, 'diffuse': 0.75, 'specular': 0.25, 'spec_pow': 25.0,
    'grad_op': False, 'grad_cut': 0.15, 'bg': 'Black', 'palette': 'Inferno',
    'boost': 1.15, 'interp': 'Linear', 'jitter': True, 'auto_sample': True,
  }),
  ('Nested Shells', {
    'tf_mode': 'multishell', 'vmin_frac': 0.40, 'vmax_frac': 8.0, 'opacity': 0.50,
    'gamma': 1.8, 'unit_dist': 1.0, 'blend': 'Composite', 'shade': True,
    'ambient': 0.35, 'diffuse': 0.70, 'specular': 0.20, 'spec_pow': 20.0,
    'grad_op': False, 'grad_cut': 0.15, 'bg': 'Dark gray', 'palette': _MAIN_PALETTE_LABEL,
    'boost': 1.0, 'interp': 'Linear', 'jitter': True, 'auto_sample': True,
  }),
  ('X-Ray / MIP', {
    'tf_mode': 'power', 'vmin_frac': 0.15, 'vmax_frac': 6.0, 'opacity': 0.85,
    'gamma': 0.9, 'unit_dist': 1.0, 'blend': 'Maximum Intensity (MIP)', 'shade': False,
    'ambient': 0.30, 'diffuse': 0.75, 'specular': 0.25, 'spec_pow': 25.0,
    'grad_op': False, 'grad_cut': 0.15, 'bg': 'Black', 'palette': _MAIN_PALETTE_LABEL,
    'boost': 1.1, 'interp': 'Linear', 'jitter': True, 'auto_sample': True,
  }),
)


def _phase_rgb(angles, texture=None):
  """Map phase angles in [-pi, pi] to RGB in [0, 1]^3 using TextureDock cyclic colors."""
  if (texture is not None) and all(hasattr(texture, a) for a in ('negcolor', 'negicolor', 'poscolor', 'posicolor')):
    c0 = np.asarray(texture.negcolor, dtype=np.float64)    # -pi
    c1 = np.asarray(texture.negicolor, dtype=np.float64)   # -pi/2
    c2 = np.asarray(texture.poscolor, dtype=np.float64)    # 0
    c3 = np.asarray(texture.posicolor, dtype=np.float64)   # +pi/2
  else:
    c0 = np.array([0.85, 0.15, 0.15], dtype=np.float64)
    c1 = np.array([0.85, 0.75, 0.10], dtype=np.float64)
    c2 = np.array([0.15, 0.45, 0.95], dtype=np.float64)
    c3 = np.array([0.10, 0.78, 0.55], dtype=np.float64)
  u = (np.asarray(angles, dtype=np.float64) + math.pi) * (2.0 / math.pi)  # [0, 4]
  u = np.mod(u, 4.0)
  idx = np.floor(u).astype(np.int32) % 4
  frac = (u - np.floor(u))[:, None]
  stops = np.stack([c0, c1, c2, c3, c0], axis=0)
  return (1.0 - frac) * stops[idx] + frac * stops[idx + 1]


def _sample_palette(stops, t):
  t = float(np.clip(t, 0.0, 1.0))
  for i in range(len(stops) - 1):
    t0, c0 = stops[i]
    t1, c1 = stops[i + 1]
    if (t <= t1) or (i == len(stops) - 2):
      w = (t - t0) / max(t1 - t0, 1e-12)
      w = float(np.clip(w, 0.0, 1.0))
      return (
        c0[0] + w * (c1[0] - c0[0]),
        c0[1] + w * (c1[1] - c0[1]),
        c0[2] + w * (c1[2] - c0[2]),
      )
  return stops[-1][1]


def evaluate_opacity_curve(abs_vals, tf_mode, v_min, v_max, peak_opacity, gamma):
  """Evaluate opacity alpha in [0, peak_opacity] for non-negative |v| array."""
  a = np.asarray(abs_vals, dtype=np.float64)
  vmin = max(float(v_min), 1e-9)
  vmax = max(float(v_max), vmin * 1.05)
  g = max(0.05, float(gamma))
  op = float(np.clip(peak_opacity, 0.0, 1.0))

  if (tf_mode == 'power'):
    t = np.clip((a - vmin) / (vmax - vmin), 0.0, 1.0)
    out = np.where(a <= vmin, 0.0, op * (t ** g))
  elif (tf_mode == 'prob'):
    # Physical |phi|^2 scaling normalized across [vmin^2, vmax^2]
    a2 = a * a
    v0 = vmin * vmin
    v1 = vmax * vmax
    t = np.clip((a2 - v0) / max(v1 - v0, 1e-18), 0.0, 1.0)
    out = np.where(a <= vmin, 0.0, op * (t ** g))
  elif (tf_mode == 'log'):
    lmin = math.log10(vmin)
    lmax = math.log10(vmax)
    la = np.log10(np.maximum(a, 1e-12))
    t = np.clip((la - lmin) / max(lmax - lmin, 1e-9), 0.0, 1.0)
    out = np.where(a <= vmin, 0.0, op * (t ** g))
  elif (tf_mode == 'gaussian'):
    # Shell centered around geom-mean / v_min with log-space width controlled by gamma
    l0 = math.log10(vmin)
    l1 = math.log10(vmax)
    lc = 0.5 * (l0 + l1)
    sigma = max(0.04, 0.35 * (l1 - l0) / g)
    la = np.log10(np.maximum(a, 1e-12))
    out = op * np.exp(-0.5 * ((la - lc) / sigma) ** 2)
    out = np.where(a < 0.25 * vmin, 0.0, out)
  elif (tf_mode == 'sigmoid'):
    l0 = math.log10(vmin)
    l1 = math.log10(vmax)
    lc = 0.5 * (l0 + l1)
    k = 6.0 * g / max(l1 - l0, 0.1)
    la = np.log10(np.maximum(a, 1e-12))
    sig = 1.0 / (1.0 + np.exp(-np.clip(k * (la - lc), -40.0, 40.0)))
    # Smoothly zero below vmin
    gate = np.clip((a - 0.5 * vmin) / max(0.5 * vmin, 1e-9), 0.0, 1.0)
    out = op * sig * gate
  elif (tf_mode == 'multishell'):
    l0 = math.log10(vmin)
    l1 = math.log10(vmax)
    centers = (l0 + 0.12 * (l1 - l0), l0 + 0.50 * (l1 - l0), l0 + 0.88 * (l1 - l0))
    weights = (0.45, 0.72, 1.00)
    sigma = max(0.03, 0.14 * (l1 - l0) / max(0.4, g))
    la = np.log10(np.maximum(a, 1e-12))
    out = np.zeros_like(a)
    for lc, w in zip(centers, weights):
      out = np.maximum(out, (op * w) * np.exp(-0.5 * ((la - lc) / sigma) ** 2))
    out = np.where(a < 0.35 * vmin, 0.0, out)
  else:
    t = np.clip((a - vmin) / (vmax - vmin), 0.0, 1.0)
    out = np.where(a <= vmin, 0.0, op * t)

  return np.clip(out, 0.0, 1.0)


class TransferFunctionPreview(QWidget):
  """Compact 1D preview showing log(|v|) histogram, active color bar, and opacity curve."""

  def __init__(self, parent=None):
    super().__init__(parent)
    self.setMinimumHeight(74)
    self.setMaximumHeight(74)
    self._hist = None
    self._curve_x = None
    self._curve_y = None
    self._color_stops = None
    self._range_log = (-4.0, 0.0)
    self._vmin = 0.01
    self._vmax = 0.20

  def set_preview_data(self, hist, range_log, vmin, vmax, curve_x, curve_y, color_stops):
    self._hist = hist
    self._range_log = range_log
    self._vmin = vmin
    self._vmax = vmax
    self._curve_x = curve_x
    self._curve_y = curve_y
    self._color_stops = color_stops
    self.update()

  def paintEvent(self, event):
    p = QPainter(self)
    p.setRenderHint(QPainter.Antialiasing, True)
    rect = self.rect().adjusted(1, 1, -1, -1)
    bar_h = 12
    plot_r = rect.adjusted(0, 0, 0, -(bar_h + 3))
    bar_r = rect.adjusted(0, plot_r.height() + 3, 0, 0)

    # Background
    p.fillRect(plot_r, QColor(28, 30, 36))

    # Histogram bars
    if (self._hist is not None) and (len(self._hist) > 0):
      nb = len(self._hist)
      bw = float(plot_r.width()) / float(nb)
      p.setPen(Qt.NoPen)
      p.setBrush(QBrush(QColor(115, 130, 155, 110)))
      for i, h_val in enumerate(self._hist):
        if (h_val > 0.0):
          bh = max(1.0, float(h_val) * (plot_r.height() - 4))
          p.drawRect(int(plot_r.left() + i * bw), int(plot_r.bottom() - bh), max(1, int(math.ceil(bw))), int(bh))

    # v_min and v_max vertical markers
    l0, l1 = self._range_log
    span = max(l1 - l0, 1e-6)
    for val, col in ((self._vmin, QColor(250, 204, 21, 180)), (self._vmax, QColor(56, 189, 248, 180))):
      if (val > 0.0):
        u = (math.log10(val) - l0) / span
        if (0.0 <= u <= 1.0):
          x_px = int(round(plot_r.left() + u * plot_r.width()))
          p.setPen(QPen(col, 1, Qt.DashLine))
          p.drawLine(x_px, plot_r.top() + 1, x_px, plot_r.bottom() - 1)

    # Opacity curve
    if (self._curve_x is not None) and (self._curve_y is not None) and (len(self._curve_x) >= 2):
      path = QPainterPath()
      for idx, (ux, uy) in enumerate(zip(self._curve_x, self._curve_y)):
        x_px = plot_r.left() + float(ux) * plot_r.width()
        y_px = plot_r.bottom() - 2.0 - float(uy) * (plot_r.height() - 6.0)
        if (idx == 0):
          path.moveTo(x_px, y_px)
        else:
          path.lineTo(x_px, y_px)
      p.setPen(QPen(QColor(255, 255, 255), 1.8))
      p.setBrush(Qt.NoBrush)
      p.drawPath(path)

    # Color strip
    grad = QLinearGradient(bar_r.left(), 0, bar_r.right(), 0)
    if self._color_stops:
      for t_pos, rgb in self._color_stops:
        grad.setColorAt(float(np.clip(t_pos, 0.0, 1.0)), QColor.fromRgbF(
          float(np.clip(rgb[0], 0.0, 1.0)),
          float(np.clip(rgb[1], 0.0, 1.0)),
          float(np.clip(rgb[2], 0.0, 1.0)),
        ))
    else:
      grad.setColorAt(0.0, QColor(40, 100, 220))
      grad.setColorAt(0.5, QColor(240, 240, 240))
      grad.setColorAt(1.0, QColor(220, 60, 40))
    p.fillRect(bar_r, QBrush(grad))
    p.setPen(QPen(QColor(110, 115, 125), 1))
    p.drawRect(plot_r)
    p.drawRect(bar_r)
    p.end()


class VolumeWindow(QMainWindow):
  """Experimental live 3D volume rendering window for testing transfer functions & shading."""

  def __init__(self, parent=None, init_opengl=None):
    super().__init__(parent)
    self.setObjectName('PegamoidVolumeWindow')
    self.setWindowTitle('Pegamoid – Volume Rendering (Test)')
    self.setWindowFlags((self.windowFlags() | Qt.Window | Qt.WindowMinMaxButtonsHint) & ~Qt.WindowContextHelpButtonHint)
    if (parent is not None) and hasattr(parent, 'icon'):
      self.setWindowIcon(parent.icon)
    self.resize(1120, 740)

    if (init_opengl is None):
      init_opengl = (os.environ.get('QT_QPA_PLATFORM', '') != 'offscreen') or ('VTK_DEFAULT_OPENGL_WINDOW' in os.environ)
    self._opengl_enabled = bool(init_opengl)
    self._shutting_down_vtk = False
    self._syncing_ui = False
    self._syncing_cam = False
    self.ready = False

    # Data state mirrored from MainWindow
    self._scalar_arr = None       # 1D/3D float32 numpy values
    self._complex_arr = None      # optional complex128 array for phase coloring
    self._img_data = None         # vtkImageData (1-comp float32 or 4-comp uint8 RGBA)
    self._vol_transform = None    # vtkTransform from MainWindow
    self._is_signed = True
    self._is_complex = False
    self._data_abs_max = 1.0
    self._log_min = -4.0
    self._log_max = 0.0
    self._hist_bins = None
    self._cell_counts = (1, 1, 1)
    self._lattice = None
    self._pbc = (False, False, False)
    self._unique_shape = None
    self._base_ngrid = None
    self._tile_info = None
    self._data_signature = None

    # VTK objects
    self.vtkWidget = None
    self.ren = None
    self.iren = None
    self._volume_actor = None
    self._volume_clones = []
    self._volume_mapper = None
    self._volume_prop = None
    self._mol_actor = None
    self._mol_nb_actor = None
    self._mol_clones = []
    self._mol_interbond_actors = []
    self._box_actor = None
    self._iso_actors = []
    self._iso_clones = []
    self._last_mol_sig = None

    self._build_ui()
    self._init_vtk()
    self._connect_signals()
    self.ready = True

  # --- UI Construction ---

  def _make_slider_row(self, layout, row, label_text, min_i, max_i, init_i, fmt_fn, tooltip=''):
    lbl = QLabel(label_text)
    sld = QSlider(Qt.Horizontal)
    sld.setRange(min_i, max_i)
    sld.setValue(init_i)
    if tooltip:
      lbl.setToolTip(tooltip)
      sld.setToolTip(tooltip)
    val_lbl = QLabel(fmt_fn(init_i))
    val_lbl.setMinimumWidth(58)
    val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    layout.addWidget(lbl, row, 0)
    layout.addWidget(sld, row, 1)
    layout.addWidget(val_lbl, row, 2)
    return (sld, val_lbl)

  def _build_ui(self):
    central = QWidget(self)
    self.setCentralWidget(central)
    root_lay = QHBoxLayout(central)
    root_lay.setContentsMargins(4, 4, 4, 4)
    root_lay.setSpacing(6)

    splitter = QSplitter(Qt.Horizontal, central)
    root_lay.addWidget(splitter)

    # Left: 3D viewport frame
    self.frame = QFrame(splitter)
    self.frame.setMinimumSize(420, 360)
    self.frame.setFrameShape(QFrame.Panel)
    self.frame.setFrameShadow(QFrame.Sunken)
    frame_lay = QVBoxLayout(self.frame)
    frame_lay.setContentsMargins(0, 0, 0, 0)
    splitter.addWidget(self.frame)

    # Right: scrollable controls panel
    scroll = QScrollArea(splitter)
    scroll.setWidgetResizable(True)
    scroll.setMinimumWidth(335)
    scroll.setMaximumWidth(420)
    panel = QWidget()
    p_lay = QVBoxLayout(panel)
    p_lay.setContentsMargins(6, 6, 6, 6)
    p_lay.setSpacing(6)
    scroll.setWidget(panel)
    splitter.addWidget(scroll)
    splitter.setStretchFactor(0, 3)
    splitter.setStretchFactor(1, 1)

    # 1) Field info & Presets
    grp_pre = QGroupBox('Field & Presets')
    gl_pre = QVBoxLayout(grp_pre)
    gl_pre.setSpacing(4)
    self.fieldInfoLabel = QLabel('No volume loaded.')
    self.fieldInfoLabel.setWordWrap(True)
    gl_pre.addWidget(self.fieldInfoLabel)
    row_pre = QHBoxLayout()
    row_pre.addWidget(QLabel('Preset:'))
    self.presetCombo = QComboBox()
    self.presetCombo.addItem('(Custom)')
    for pname, _ in _PRESETS:
      self.presetCombo.addItem(pname)
    row_pre.addWidget(self.presetCombo, 1)
    gl_pre.addLayout(row_pre)
    self.tfPreview = TransferFunctionPreview()
    gl_pre.addWidget(self.tfPreview)
    p_lay.addWidget(grp_pre)

    # 2) Transfer function & Opacity
    grp_tf = QGroupBox('Transfer Function & Opacity')
    gl_tf = QGridLayout(grp_tf)
    gl_tf.setSpacing(4)
    gl_tf.addWidget(QLabel('Curve:'), 0, 0)
    self.tfModeCombo = QComboBox()
    for key, lbl in _TF_MODES:
      self.tfModeCombo.addItem(lbl, key)
    gl_tf.addWidget(self.tfModeCombo, 0, 1, 1, 2)

    gl_tf.addWidget(QLabel('Sign:'), 1, 0)
    self.signCombo = QComboBox()
    self.signCombo.addItem(u'+ & \u2212', 'both')
    self.signCombo.addItem('+', 'pos')
    self.signCombo.addItem(u'\u2212', 'neg')
    self.signCombo.addItem(u'|ϕ| (phase)', 'phase')
    gl_tf.addWidget(self.signCombo, 1, 1, 1, 2)

    self.vminSlider, self.vminLabel = self._make_slider_row(
      gl_tf, 2, 'Min |v|:', 0, 1000, 300, lambda _: '0.010',
      'Values below Min |v| are fully transparent (log scale)',
    )
    self.vmaxSlider, self.vmaxLabel = self._make_slider_row(
      gl_tf, 3, 'Max |v|:', 0, 1000, 750, lambda _: '0.200',
      'Values at or above Max |v| reach peak opacity (log scale)',
    )
    self.opacitySlider, self.opacityLabel = self._make_slider_row(
      gl_tf, 4, 'Peak opacity:', 1, 100, 35, lambda v: '{0:.2f}'.format(v / 100.0),
      'Maximum alpha value of the opacity transfer function',
    )
    self.gammaSlider, self.gammaLabel = self._make_slider_row(
      gl_tf, 5, 'Gamma / width:', 0, 1000, self._log_val_to_slider(1.4, _GAMMA_LOG_MIN, _GAMMA_LOG_MAX),
      lambda _: '1.40',
      'Exponent (Power/Log), sharpness (Sigmoid), or shell tightness (Gaussian/Multi-shell) [0.05 – 20, log scale]',
    )
    self.unitDistSlider, self.unitDistLabel = self._make_slider_row(
      gl_tf, 6, 'Unit dist (a₀):', 0, 1000, self._log_val_to_slider(1.2, _UNIT_LOG_MIN, _UNIT_LOG_MAX),
      lambda _: '1.20',
      'VTK ScalarOpacityUnitDistance: smaller = optically denser per bohr [0.01 – 50, log scale]',
    )
    p_lay.addWidget(grp_tf)

    # 3) Coloring
    grp_col = QGroupBox('Coloring')
    gl_col = QGridLayout(grp_col)
    gl_col.setSpacing(4)
    gl_col.addWidget(QLabel('Palette:'), 0, 0)
    self.paletteCombo = QComboBox()
    self.paletteCombo.addItem(_MAIN_PALETTE_LABEL)
    for k in _SIGNED_PALETTES:
      self.paletteCombo.addItem(k)
    for k in _UNSIGNED_PALETTES:
      self.paletteCombo.addItem(k)
    gl_col.addWidget(self.paletteCombo, 0, 1, 1, 2)
    self.boostSlider, self.boostLabel = self._make_slider_row(
      gl_col, 1, 'Brightness:', 20, 400, 100, lambda v: '{0:.2f}x'.format(v / 100.0),
      'Scale RGB brightness (useful for Additive blending on dark backgrounds)',
    )
    p_lay.addWidget(grp_col)

    # 4) Blending, Mapper & Sampling
    grp_map = QGroupBox('Ray Casting & Blending')
    gl_map = QGridLayout(grp_map)
    gl_map.setSpacing(4)
    gl_map.addWidget(QLabel('Blend:'), 0, 0)
    self.blendCombo = QComboBox()
    for b in ('Composite', 'Additive', 'Maximum Intensity (MIP)', 'Average Intensity'):
      self.blendCombo.addItem(b)
    gl_map.addWidget(self.blendCombo, 0, 1, 1, 2)

    gl_map.addWidget(QLabel('Mapper:'), 1, 0)
    self.mapperCombo = QComboBox()
    for m in ('Auto (Smart)', 'GPU Ray Cast', 'CPU Ray Cast'):
      self.mapperCombo.addItem(m)
    gl_map.addWidget(self.mapperCombo, 1, 1, 1, 2)

    gl_map.addWidget(QLabel('Interp.:'), 2, 0)
    self.interpCombo = QComboBox()
    for it in ('Nearest', 'Linear', 'Cubic'):
      self.interpCombo.addItem(it)
    self.interpCombo.setCurrentText('Linear')
    gl_map.addWidget(self.interpCombo, 2, 1, 1, 2)

    self.jitterBox = QCheckBox('Ray jittering (reduce banding)')
    self.jitterBox.setChecked(True)
    gl_map.addWidget(self.jitterBox, 3, 0, 1, 3)

    self.autoSampleBox = QCheckBox('Auto sample distance')
    self.autoSampleBox.setChecked(True)
    gl_map.addWidget(self.autoSampleBox, 4, 0, 1, 3)

    self.sampleDistSlider, self.sampleDistLabel = self._make_slider_row(
      gl_map, 5, 'Step (a₀):', 2, 50, 10, lambda v: '{0:.2f}'.format(v / 100.0),
      'Manual ray-marching sample step size when Auto sample distance is off',
    )
    self.sampleDistSlider.setEnabled(False)
    p_lay.addWidget(grp_map)

    # 5) Shading & Gradient Opacity
    grp_sh = QGroupBox('Shading & Gradient Opacity')
    gl_sh = QGridLayout(grp_sh)
    gl_sh.setSpacing(4)
    self.shadeBox = QCheckBox('Enable 3D gradient shading')
    self.shadeBox.setChecked(False)
    gl_sh.addWidget(self.shadeBox, 0, 0, 1, 3)

    self.ambientSlider, self.ambientLabel = self._make_slider_row(
      gl_sh, 1, 'Ambient:', 0, 100, 30, lambda v: '{0:.2f}'.format(v / 100.0),
    )
    self.diffuseSlider, self.diffuseLabel = self._make_slider_row(
      gl_sh, 2, 'Diffuse:', 0, 100, 75, lambda v: '{0:.2f}'.format(v / 100.0),
    )
    self.specularSlider, self.specularLabel = self._make_slider_row(
      gl_sh, 3, 'Specular:', 0, 100, 25, lambda v: '{0:.2f}'.format(v / 100.0),
    )
    self.specPowSlider, self.specPowLabel = self._make_slider_row(
      gl_sh, 4, 'Spec. power:', 1, 100, 25, lambda v: '{0:d}'.format(v),
    )

    self.gradOpBox = QCheckBox('Gradient opacity (enhance edges)')
    self.gradOpBox.setChecked(False)
    gl_sh.addWidget(self.gradOpBox, 5, 0, 1, 3)
    self.gradCutSlider, self.gradCutLabel = self._make_slider_row(
      gl_sh, 6, 'Grad. thresh:', 1, 100, 15, lambda v: '{0:.2f}'.format(v / 100.0),
      'Relative |∇v| threshold below which uniform interiors become transparent',
    )
    self._update_shading_controls_enabled()
    p_lay.addWidget(grp_sh)

    # 6) Scene & Overlays
    grp_sc = QGroupBox('Scene & Comparison')
    gl_sc = QGridLayout(grp_sc)
    gl_sc.setSpacing(4)
    gl_sc.addWidget(QLabel('Background:'), 0, 0)
    self.bgCombo = QComboBox()
    for bg in ('Sync main', 'Black', 'Dark gray', 'White'):
      self.bgCombo.addItem(bg)
    gl_sc.addWidget(self.bgCombo, 0, 1, 1, 2)

    gl_sc.addWidget(QLabel('Molecule:'), 1, 0)
    self.molCombo = QComboBox()
    for m in ('Sync main', 'Balls & Sticks', 'Sticks', 'Nuclei', 'None'):
      self.molCombo.addItem(m)
    gl_sc.addWidget(self.molCombo, 1, 1, 1, 2)

    self.boxCheck = QCheckBox('Grid box')
    self.isoOverlayCheck = QCheckBox('Isosurface overlay')
    self.isoOverlayCheck.setToolTip('Overlay a translucent/wireframe isosurface at the main window isovalue for comparison')
    self.depthPeelCheck = QCheckBox('Depth peeling')
    self.depthPeelCheck.setChecked(False)
    self.depthPeelCheck.setToolTip('Toggle renderer depth peeling to test interaction with translucent geometry')
    self.linkCamCheck = QCheckBox('Link camera')
    self.linkCamCheck.setChecked(True)
    gl_sc.addWidget(self.boxCheck, 2, 0)
    gl_sc.addWidget(self.isoOverlayCheck, 2, 1, 1, 2)
    gl_sc.addWidget(self.depthPeelCheck, 3, 0)
    gl_sc.addWidget(self.linkCamCheck, 3, 1, 1, 2)

    btn_row = QHBoxLayout()
    self.refreshBtn = QPushButton('Refresh')
    self.syncCamBtn = QPushButton('Sync camera')
    self.savePngBtn = QPushButton('Save PNG...')
    btn_row.addWidget(self.refreshBtn)
    btn_row.addWidget(self.syncCamBtn)
    btn_row.addWidget(self.savePngBtn)
    gl_sc.addLayout(btn_row, 4, 0, 1, 3)
    p_lay.addWidget(grp_sc)

    p_lay.addStretch(1)
    self.statusBar().showMessage('Ready.')

  def _init_vtk(self):
    try:
      self.vtkWidget = SimpleVTK(self.frame, stereo=0)
    except TypeError:
      self.vtkWidget = SimpleVTK(self.frame, Qt.WindowFlags(), stereo=0)
    self.frame.layout().addWidget(self.vtkWidget)

    rw = self.vtkWidget.GetRenderWindow()
    rw.SetAlphaBitPlanes(1)
    rw.SetMultiSamples(0)
    self.ren = vtk.vtkRenderer()
    self.ren.SetUseDepthPeeling(False)
    if hasattr(self.ren, 'SetUseDepthPeelingForVolumes'):
      self.ren.SetUseDepthPeelingForVolumes(False)
    self.ren.SetMaximumNumberOfPeels(16)
    rw.AddRenderer(self.ren)
    self.iren = rw.GetInteractor()
    style = vtk.vtkInteractorStyleTrackballCamera()
    self.iren.SetInteractorStyle(style)
    if self._opengl_enabled:
      self.vtkWidget.Initialize()
    rw.AddObserver(vtk.vtkCommand.EndEvent, self._on_end_render)

    self._volume_mapper = vtk.vtkSmartVolumeMapper()
    self._volume_prop = vtk.vtkVolumeProperty()
    self._volume_prop.SetInterpolationTypeToLinear()
    self._volume_actor = vtk.vtkVolume()
    self._volume_actor.SetMapper(self._volume_mapper)
    self._volume_actor.SetProperty(self._volume_prop)
    attach_volume_lighting_shader(self._volume_actor)
    self.ren.AddViewProp(self._volume_actor)
    self._volume_actor.SetVisibility(False)

  def _connect_signals(self):
    self.presetCombo.currentIndexChanged.connect(self._on_preset_changed)
    self.tfModeCombo.currentIndexChanged.connect(self._on_tf_param_changed)
    self.signCombo.currentIndexChanged.connect(self._on_sign_changed)
    for sld in (self.vminSlider, self.vmaxSlider, self.opacitySlider, self.gammaSlider, self.unitDistSlider, self.boostSlider):
      sld.valueChanged.connect(self._on_tf_param_changed)
    self.paletteCombo.currentIndexChanged.connect(self._on_tf_param_changed)

    self.blendCombo.currentIndexChanged.connect(self._on_mapper_param_changed)
    self.mapperCombo.currentIndexChanged.connect(self._on_mapper_param_changed)
    self.interpCombo.currentIndexChanged.connect(self._on_mapper_param_changed)
    self.jitterBox.toggled.connect(self._on_mapper_param_changed)
    self.autoSampleBox.toggled.connect(self._on_auto_sample_toggled)
    self.sampleDistSlider.valueChanged.connect(self._on_mapper_param_changed)

    self.shadeBox.toggled.connect(self._on_shading_param_changed)
    self.gradOpBox.toggled.connect(self._on_shading_param_changed)
    for sld in (self.ambientSlider, self.diffuseSlider, self.specularSlider, self.specPowSlider, self.gradCutSlider):
      sld.valueChanged.connect(self._on_shading_param_changed)

    self.bgCombo.currentIndexChanged.connect(self._on_scene_param_changed)
    self.molCombo.currentIndexChanged.connect(self._on_scene_param_changed)
    self.boxCheck.toggled.connect(self._on_scene_param_changed)
    self.isoOverlayCheck.toggled.connect(self._on_scene_param_changed)
    self.depthPeelCheck.toggled.connect(self._on_scene_param_changed)
    self.refreshBtn.clicked.connect(lambda: self.sync_from_main(force=True))
    self.syncCamBtn.clicked.connect(self.sync_camera_from_main)
    self.savePngBtn.clicked.connect(self.save_png)

  # --- Slider value conversions ---

  @staticmethod
  def _log_slider_to_val(slider_pos, log_min, log_max):
    u = float(slider_pos) / 1000.0
    return 10.0 ** (log_min + u * (log_max - log_min))

  @staticmethod
  def _log_val_to_slider(val, log_min, log_max):
    v = max(float(val), 10.0 ** log_min)
    span = max(log_max - log_min, 1e-6)
    u = (math.log10(v) - log_min) / span
    return int(round(np.clip(u, 0.0, 1.0) * 1000.0))

  def _slider_to_val(self, slider_pos):
    return self._log_slider_to_val(slider_pos, self._log_min, self._log_max)

  def _val_to_slider(self, val):
    return self._log_val_to_slider(val, self._log_min, self._log_max)

  def _current_vmin(self):
    return self._slider_to_val(self.vminSlider.value())

  def _current_vmax(self):
    return max(self._slider_to_val(self.vmaxSlider.value()), self._current_vmin() * 1.05)

  def _current_gamma(self):
    return self._log_slider_to_val(self.gammaSlider.value(), _GAMMA_LOG_MIN, _GAMMA_LOG_MAX)

  def _current_unit_dist(self):
    return self._log_slider_to_val(self.unitDistSlider.value(), _UNIT_LOG_MIN, _UNIT_LOG_MAX)

  def _format_val(self, v):
    if (v >= 10.0):
      return '{0:.1f}'.format(v)
    if (v >= 0.01):
      return '{0:.3f}'.format(v)
    return '{0:.1e}'.format(v)

  def _format_param(self, v):
    if (v >= 10.0):
      return '{0:.1f}'.format(v)
    if (v >= 0.1):
      return '{0:.2f}'.format(v)
    return '{0:.3f}'.format(v)

  def _update_slider_labels(self):
    self.vminLabel.setText(self._format_val(self._current_vmin()))
    self.vmaxLabel.setText(self._format_val(self._current_vmax()))
    self.opacityLabel.setText('{0:.2f}'.format(self.opacitySlider.value() / 100.0))
    self.gammaLabel.setText(self._format_param(self._current_gamma()))
    self.unitDistLabel.setText(self._format_param(self._current_unit_dist()))
    self.boostLabel.setText('{0:.2f}x'.format(self.boostSlider.value() / 100.0))
    self.sampleDistLabel.setText('{0:.2f}'.format(self.sampleDistSlider.value() / 100.0))
    self.ambientLabel.setText('{0:.2f}'.format(self.ambientSlider.value() / 100.0))
    self.diffuseLabel.setText('{0:.2f}'.format(self.diffuseSlider.value() / 100.0))
    self.specularLabel.setText('{0:.2f}'.format(self.specularSlider.value() / 100.0))
    self.specPowLabel.setText('{0:d}'.format(self.specPowSlider.value()))
    self.gradCutLabel.setText('{0:.2f}'.format(self.gradCutSlider.value() / 100.0))

  def _update_shading_controls_enabled(self):
    sh = self.shadeBox.isChecked()
    for w in (self.ambientSlider, self.diffuseSlider, self.specularSlider, self.specPowSlider):
      w.setEnabled(sh)
    self.gradCutSlider.setEnabled(self.gradOpBox.isChecked())

  # --- MainWindow Synchronization ---

  def _clear_clones(self, attr):
    lst = getattr(self, attr, None)
    if lst and (self.ren is not None):
      for act in lst:
        self.ren.RemoveViewProp(act)
    setattr(self, attr, [])

  def _clear_iso_actors(self):
    self._clear_clones('_iso_clones')
    if (self.ren is not None):
      for act in self._iso_actors:
        self.ren.RemoveActor(act)
    self._iso_actors = []

  def _clear_mol_actors(self):
    self._clear_clones('_mol_clones')
    if (self.ren is not None):
      for act in (self._mol_actor, self._mol_nb_actor):
        if (act is not None):
          self.ren.RemoveActor(act)
      for act in self._mol_interbond_actors:
        self.ren.RemoveActor(act)
    self._mol_actor = None
    self._mol_nb_actor = None
    self._mol_interbond_actors = []

  def _clear_box_actor(self):
    if (self._box_actor is not None) and (self.ren is not None):
      self.ren.RemoveActor(self._box_actor)
    self._box_actor = None

  def sync_from_main(self, force=False):
    main = self.parent()
    if (main is None) or (getattr(main, 'xyz', None) is None) or (getattr(main, 'orbitals', None) is None):
      self._volume_actor.SetVisibility(False)
      self._clear_clones('_volume_clones')
      self._clear_iso_actors()
      self.fieldInfoLabel.setText('No volume loaded in main window.')
      self.vtk_update()
      return

    src_img = main.xyz.GetInput()
    if (src_img is None) or (src_img.GetPointData().GetScalars() is None):
      return

    ngrid = [0, 0, 0]
    src_img.GetDimensions(ngrid)
    spacing = tuple(float(s) for s in src_img.GetSpacing())
    origin = tuple(float(o) for o in src_img.GetOrigin())
    src_tr = main.xyz.GetTransform()
    mat4 = tuple(src_tr.GetMatrix().GetElement(r, c) for r in range(4) for c in range(4)) if (src_tr is not None) else None

    raw_scalars = numpy_support.vtk_to_numpy(src_img.GetPointData().GetScalars())
    arr_f32 = np.ascontiguousarray(raw_scalars, dtype=np.float32)
    cplx = getattr(main, '_complex_volume_data', None)
    is_cplx = (cplx is not None) and (np.asarray(cplx).size == arr_f32.size)
    self._complex_arr = np.asarray(cplx, dtype=np.complex128).ravel() if is_cplx else None
    self._is_complex = is_cplx
    self._scalar_arr = arr_f32

    abs_arr = np.abs(self._complex_arr) if is_cplx else np.abs(arr_f32)
    vmin_raw = float(np.min(arr_f32))
    vmax_raw = float(np.max(arr_f32))
    abs_max = float(np.max(abs_arr)) if (abs_arr.size > 0) else 1.0
    abs_max = max(abs_max, 1e-6)
    self._is_signed = (not is_cplx) and (vmin_raw < -1e-6 * abs_max) and (vmax_raw > 1e-6 * abs_max)
    self._data_abs_max = abs_max

    # Compute log range and histogram for TF preview
    pos_nz = abs_arr[abs_arr > 1e-8 * abs_max]
    if (pos_nz.size > 0):
      p05 = float(np.percentile(pos_nz, 5))
      self._log_min = max(-6.0, min(math.log10(max(p05, 1e-6)), math.log10(abs_max) - 2.0))
    else:
      self._log_min = -4.0
    self._log_max = max(self._log_min + 1.0, math.log10(abs_max))
    if (pos_nz.size > 0):
      h, _ = np.histogram(np.log10(pos_nz), bins=64, range=(self._log_min, self._log_max))
      h_log = np.log1p(h.astype(np.float64))
      h_max = float(np.max(h_log))
      self._hist_bins = (h_log / h_max) if (h_max > 0.0) else np.zeros(64)
    else:
      self._hist_bins = np.zeros(64)

    # Copy transform
    tr = vtk.vtkTransform()
    if (src_tr is not None):
      tr.DeepCopy(src_tr)
    self._vol_transform = tr

    # Periodic info
    is_per = bool(getattr(main, 'isPeriodicGrid', False))
    self._cell_counts = tuple(getattr(main, 'cell_counts', (1, 1, 1))) if is_per else (1, 1, 1)
    self._lattice = getattr(main.orbitals, 'lattice', None) if is_per else None
    self._pbc = tuple(getattr(main.orbitals, 'pbc', (False, False, False))) if is_per else (False, False, False)
    self._unique_shape = tuple(getattr(main.orbitals, 'unique_shape', ngrid)) if is_per else None
    self._base_ngrid = (int(ngrid[0]), int(ngrid[1]), int(ngrid[2]))

    # Update field info label
    orb_txt = main.orbitalButton.currentText() if hasattr(main, 'orbitalButton') else ''
    iso_main = float(getattr(main, 'isovalue', 0.05))
    self.fieldInfoLabel.setText(
      '<b>{0}</b><br>Grid: {1}×{2}×{3} &nbsp; Range: [{4:.3g}, {5:.3g}] &nbsp; Iso: {6:.3g}'.format(
        orb_txt or 'Volume', ngrid[0], ngrid[1], ngrid[2], vmin_raw, vmax_raw, iso_main
      )
    )

    # Check if this is a brand-new field (auto-initialize sensible v_min / v_max / sign)
    new_sig = (id(main.orbitals), orb_txt, tuple(ngrid), self._is_signed, self._is_complex)
    first_for_field = (new_sig != self._data_signature)
    self._data_signature = new_sig

    if first_for_field:
      self._syncing_ui = True
      if self._is_complex:
        self.signCombo.setCurrentIndex(3)  # |phi| (phase)
      else:
        self.signCombo.setCurrentIndex(0 if self._is_signed else 1)
      # Anchor default vmin / vmax around main's current isovalue
      v0 = min(max(0.30 * iso_main, 10.0 ** self._log_min), abs_max * 0.5)
      v1 = min(max(4.0 * iso_main, v0 * 3.0), abs_max)
      self.vminSlider.setValue(self._val_to_slider(v0))
      self.vmaxSlider.setValue(self._val_to_slider(v1))
      self._syncing_ui = False

    # Build vtkImageData and molecule/box/iso actors
    self._rebuild_volume_image(ngrid, origin, spacing)
    self._sync_molecule_from_main()
    self._rebuild_box_actor(ngrid, origin, spacing)
    self._rebuild_iso_overlay(src_img, iso_main)
    self._apply_lights_and_bg_from_main()
    self._update_mapper_and_shading(render=False)
    self._update_transfer_function(render=False)
    if first_for_field or force:
      self.sync_camera_from_main(render=False)
    self.vtk_update()

  def _use_phase_rgba(self):
    return self._is_complex and (self.signCombo.currentData() == 'phase') and (self._complex_arr is not None)

  def _rebuild_volume_image(self, ngrid, origin, spacing):
    base_dims = (int(ngrid[0]), int(ngrid[1]), int(ngrid[2]))
    self._base_ngrid = base_dims
    tile_info = tile_periodic_dimensions(base_dims, self._cell_counts, self._pbc, self._unique_shape)
    self._tile_info = tile_info
    target_dims = tile_info[0] if (tile_info is not None) else base_dims
    img = vtk.vtkImageData()
    img.SetDimensions(*target_dims)
    img.SetOrigin(*origin)
    img.SetSpacing(*spacing)
    if self._use_phase_rgba():
      rgba = self._build_phase_rgba_array()
      vtk_arr = numpy_support.numpy_to_vtk(rgba, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
      vtk_arr.SetNumberOfComponents(4)
      vtk_arr.SetName('RGBA')
      img.GetPointData().SetScalars(vtk_arr)
    else:
      arr_v = self._scalar_arr
      if (tile_info is not None):
        arr_v = np.ascontiguousarray(tile_periodic_array(arr_v, base_dims, *tile_info), dtype=np.float32)
      vtk_arr = numpy_support.numpy_to_vtk(arr_v, deep=True, array_type=vtk.VTK_FLOAT)
      vtk_arr.SetName('Values')
      img.GetPointData().SetScalars(vtk_arr)
    self._img_data = img
    self._volume_mapper.SetInputData(img)
    self._volume_actor.SetUserTransform(self._vol_transform)
    self._volume_actor.SetVisibility(True)
    if (tile_info is not None):
      self._clear_clones('_volume_clones')
    else:
      self._rebuild_volume_clones()

  def _build_phase_rgba_array(self):
    z = self._complex_arr
    if (self._tile_info is not None) and (self._base_ngrid is not None):
      z = tile_periodic_array(z, self._base_ngrid, *self._tile_info)
    mag = np.abs(z)
    ang = np.angle(z)
    tf_mode = self.tfModeCombo.currentData()
    alpha = evaluate_opacity_curve(
      mag, tf_mode, self._current_vmin(), self._current_vmax(),
      self.opacitySlider.value() / 100.0, self._current_gamma(),
    )
    main = self.parent()
    td = getattr(main, 'textureDock', None) if (main is not None) else None
    rgb = _phase_rgb(ang, texture=td)
    boost = self.boostSlider.value() / 100.0
    rgb = np.clip(rgb * boost, 0.0, 1.0)
    rgba = np.empty((z.size, 4), dtype=np.uint8)
    rgba[:, :3] = np.round(rgb * 255.0).astype(np.uint8)
    rgba[:, 3] = np.round(alpha * 255.0).astype(np.uint8)
    return rgba

  def _rebuild_volume_clones(self):
    self._clear_clones('_volume_clones')
    if (self._lattice is None) or (self._cell_counts == (1, 1, 1)):
      return
    na, nb, nc = self._cell_counts
    L = np.asarray(self._lattice, dtype=np.float64)
    clones = []
    for ia in range(na):
      for ib in range(nb):
        for ic in range(nc):
          if (ia == 0) and (ib == 0) and (ic == 0):
            continue
          shift = ia * L[:, 0] + ib * L[:, 1] + ic * L[:, 2]
          tr = vtk.vtkTransform()
          tr.PostMultiply()
          if (self._vol_transform is not None):
            tr.SetMatrix(self._vol_transform.GetMatrix())
          tr.Translate(float(shift[0]), float(shift[1]), float(shift[2]))
          vol_c = vtk.vtkVolume()
          vol_c.SetMapper(self._volume_mapper)
          vol_c.SetProperty(self._volume_prop)
          attach_volume_lighting_shader(vol_c)
          vol_c.SetUserTransform(tr)
          self.ren.AddViewProp(vol_c)
          clones.append(vol_c)
    self._volume_clones = clones

  def _sync_molecule_from_main(self):
    main = self.parent()
    if (main is None) or (getattr(main, 'orbitals', None) is None):
      self._clear_mol_actors()
      return
    orb = main.orbitals
    centers = getattr(orb, 'centers', None) or []
    shift_steps = tuple(getattr(orb, 'cell_shift_steps', (0, 0, 0))) if getattr(main, 'isPeriodicGrid', False) else (0, 0, 0)
    mol_sig = (id(orb), len(centers), self._cell_counts, shift_steps)
    if (mol_sig != self._last_mol_sig) or (self._mol_actor is None):
      self._clear_mol_actors()
      if centers:
        has_b = [bool(c.get('bf_ids', True)) if hasattr(orb, 'N_bas') else True for c in centers]
        pbc = getattr(orb, 'pbc', None) if getattr(main, 'isPeriodicGrid', False) else None
        ma, mnb, inter = build_molecule_actors(centers, has_b, pbc=pbc, lattice=self._lattice)
        self._mol_actor = ma
        self._mol_nb_actor = mnb
        self.ren.AddActor(ma)
        self.ren.AddActor(mnb)
        if (self._lattice is not None) and (self._cell_counts != (1, 1, 1)):
          self._mol_interbond_actors = clone_intercell_bond_actors(
            inter, self._cell_counts, pbc, self._lattice, base_property=ma.GetProperty(), visible=True,
          )
          for act in self._mol_interbond_actors:
            self.ren.AddActor(act)
          L = np.asarray(self._lattice, dtype=np.float64).reshape(3, 3)
          na, nb, nc = self._cell_counts
          shifts = [
            ia * L[:, 0] + ib * L[:, 1] + ic * L[:, 2]
            for ia in range(na) for ib in range(nb) for ic in range(nc)
            if (ia or ib or ic)
          ]
          clones = clone_translated_actors(ma, shifts) + clone_translated_actors(mnb, shifts)
          for act in clones:
            self.ren.AddActor(act)
          self._mol_clones = clones
      self._last_mol_sig = mol_sig
    self._apply_molecule_visibility()

  def _effective_molecule_rep(self):
    """Return Pegamoid molecule rep index (0=Balls&Sticks, 1=Sticks, 3=Nuclei, 4=None)."""
    choice = self.molCombo.currentText()
    if (choice == 'Balls & Sticks'):
      return 0
    if (choice == 'Sticks'):
      return 1
    if (choice == 'Nuclei'):
      return 3
    if (choice == 'None'):
      return 4
    # Sync main
    main = self.parent()
    if (main is not None) and hasattr(main, 'moleculeButton'):
      m_rep = int(main.moleculeButton.currentIndex())
      if (m_rep == 2):  # QTAIM in main -> Sticks here
        return 1
      return m_rep
    return 0

  def _apply_molecule_visibility(self):
    rep = self._effective_molecule_rep()
    vis = (rep != 4)
    main = self.parent()
    hide_mm = bool(getattr(main, 'hideMMAction', None) is not None and main.hideMMAction.isChecked())
    if (self._mol_actor is not None) and (self._mol_nb_actor is not None):
      if vis:
        set_molecule_mappers(self._mol_actor, self._mol_nb_actor, rep)
      self._mol_actor.SetVisibility(vis)
      self._mol_nb_actor.SetVisibility(vis and (not hide_mm))
    for act in self._mol_interbond_actors:
      act.SetVisibility(vis and (rep in (0, 1)))
    for act in self._mol_clones:
      if (self._mol_nb_actor is not None) and (act.GetMapper() is self._mol_nb_actor.GetMapper()):
        act.SetVisibility(vis and (not hide_mm))
      else:
        act.SetVisibility(vis)

  def _rebuild_box_actor(self, ngrid, origin, spacing):
    self._clear_box_actor()
    img_b = vtk.vtkImageData()
    img_b.SetDimensions(int(ngrid[0]), int(ngrid[1]), int(ngrid[2]))
    img_b.SetOrigin(*origin)
    img_b.SetSpacing(*spacing)
    tf = vtk.vtkTransformFilter()
    tf.SetTransform(self._vol_transform)
    tf.SetInputData(img_b)
    o = vtk.vtkStructuredGridOutlineFilter()
    o.SetInputConnection(tf.GetOutputPort())
    m = vtk.vtkPolyDataMapper()
    m.SetInputConnection(o.GetOutputPort())
    act = vtk.vtkActor()
    act.SetMapper(m)
    act.GetProperty().SetColor(0.75, 0.75, 0.75)
    set_opacity_wrapper(act, 0.45)
    act.SetVisibility(self.boxCheck.isChecked())
    self.ren.AddActor(act)
    self._box_actor = act

  def _rebuild_iso_overlay(self, src_img, isovalue):
    self._clear_iso_actors()
    if (not self.isoOverlayCheck.isChecked()) or (src_img is None):
      return
    c_plus, c_minus = self._get_signed_colors()
    vals = [(+abs(isovalue), c_plus)]
    if self._is_signed:
      vals.append((-abs(isovalue), c_minus))
    for iv, col in vals:
      cf = make_image_contour_filter()
      cf.SetInputData(src_img)
      cf.SetValue(0, float(iv))
      tf = vtk.vtkTransformPolyDataFilter()
      tf.SetTransform(self._vol_transform)
      tf.SetInputConnection(cf.GetOutputPort())
      m = vtk.vtkPolyDataMapper()
      m.ScalarVisibilityOff()
      m.SetInputConnection(tf.GetOutputPort())
      act = vtk.vtkActor()
      act.SetMapper(m)
      act.GetProperty().SetRepresentationToWireframe()
      act.GetProperty().SetColor(*col)
      set_opacity_wrapper(act, 0.35)
      self.ren.AddActor(act)
      self._iso_actors.append(act)

  def _get_signed_colors(self):
    pal = self.paletteCombo.currentText()
    if (pal in _SIGNED_PALETTES):
      c_p, c_m = _SIGNED_PALETTES[pal]
    else:
      main = self.parent()
      td = getattr(main, 'textureDock', None) if (main is not None) else None
      if (td is not None) and hasattr(td, 'plusColorButton') and hasattr(td, 'minusColorButton'):
        c_p = tuple(td.plusColorButton.color.getRgbF()[:3])
        c_m = tuple(td.minusColorButton.color.getRgbF()[:3])
      else:
        c_p = (0.15, 0.45, 0.95)
        c_m = (0.95, 0.25, 0.18)
    boost = self.boostSlider.value() / 100.0
    c_p = tuple(min(1.0, c * boost) for c in c_p)
    c_m = tuple(min(1.0, c * boost) for c in c_m)
    return (c_p, c_m)

  def _apply_lights_and_bg_from_main(self):
    main = self.parent()
    bg_choice = self.bgCombo.currentText()
    if (bg_choice == 'Black'):
      self.ren.SetBackground(0.0, 0.0, 0.0)
    elif (bg_choice == 'Dark gray'):
      self.ren.SetBackground(0.12, 0.13, 0.16)
    elif (bg_choice == 'White'):
      self.ren.SetBackground(1.0, 1.0, 1.0)
    elif (main is not None) and (getattr(main, 'ren', None) is not None):
      self.ren.SetBackground(*main.ren.GetBackground())
    else:
      self.ren.SetBackground(*background_color['?'])

    if (main is not None) and (getattr(main, 'ren', None) is not None):
      src_lights = main.ren.GetLights()
      dst_lights = self.ren.GetLights()
      if (src_lights.GetNumberOfItems() != dst_lights.GetNumberOfItems()):
        self.ren.RemoveAllLights()
        for _ in range(src_lights.GetNumberOfItems()):
          lt = vtk.vtkLight()
          lt.SetLightTypeToCameraLight()
          self.ren.AddLight(lt)
        dst_lights = self.ren.GetLights()
      for i in range(src_lights.GetNumberOfItems()):
        s_lt = src_lights.GetItemAsObject(i)
        d_lt = dst_lights.GetItemAsObject(i)
        d_lt.SetDiffuseColor(*s_lt.GetDiffuseColor())
        d_lt.SetAmbientColor(*s_lt.GetAmbientColor())
        d_lt.SetSpecularColor(*s_lt.GetSpecularColor())
        d_lt.SetIntensity(s_lt.GetIntensity())
        d_lt.SetPosition(*s_lt.GetPosition())
        d_lt.SetFocalPoint(*s_lt.GetFocalPoint())
        d_lt.SetLightTypeToCameraLight()

  def sync_camera_from_main(self, render=True):
    main = self.parent()
    if (main is None) or (getattr(main, 'ren', None) is None) or (self.ren is None):
      return
    self._syncing_cam = True
    try:
      sc = main.ren.GetActiveCamera()
      dc = self.ren.GetActiveCamera()
      dc.SetPosition(*sc.GetPosition())
      dc.SetFocalPoint(*sc.GetFocalPoint())
      dc.SetViewUp(*sc.GetViewUp())
      dc.SetParallelProjection(sc.GetParallelProjection())
      dc.SetParallelScale(sc.GetParallelScale())
      dc.SetViewAngle(sc.GetViewAngle())
      self.ren.ResetCameraClippingRange()
    finally:
      self._syncing_cam = False
    if render:
      self.vtk_update()

  def _on_end_render(self, *_):
    if self._syncing_cam or (not self.linkCamCheck.isChecked()):
      return
    main = self.parent()
    if (main is None) or (getattr(main, 'ren', None) is None) or (not main.isVisible()):
      return
    # Do not push camera back unless this window is active/focused
    if (not self.isActiveWindow()):
      return
    self._syncing_cam = True
    try:
      sc = self.ren.GetActiveCamera()
      dc = main.ren.GetActiveCamera()
      dc.SetPosition(*sc.GetPosition())
      dc.SetFocalPoint(*sc.GetFocalPoint())
      dc.SetViewUp(*sc.GetViewUp())
      dc.SetParallelProjection(sc.GetParallelProjection())
      dc.SetParallelScale(sc.GetParallelScale())
      dc.SetViewAngle(sc.GetViewAngle())
      main.vtk_update()
    finally:
      self._syncing_cam = False

  # --- Transfer Functions, Mapper & Shading ---

  def _update_transfer_function(self, render=True):
    self._update_slider_labels()
    if (self._scalar_arr is None):
      return

    tf_mode = self.tfModeCombo.currentData()
    v_min = self._current_vmin()
    v_max = self._current_vmax()
    peak_op = self.opacitySlider.value() / 100.0
    gamma = self._current_gamma()
    unit_d = self._current_unit_dist()
    sp = self._img_data.GetSpacing() if (self._img_data is not None) else (1.0, 1.0, 1.0)
    k_tr, _ = volume_world_scales(sp, self._vol_transform)
    eff_unit_d = max(1e-4, unit_d / k_tr)
    sign_mode = self.signCombo.currentData()
    pal_name = self.paletteCombo.currentText()
    boost = self.boostSlider.value() / 100.0

    # Preview curve over [log_min, log_max]
    n_prev = 128
    u_prev = np.linspace(0.0, 1.0, n_prev)
    abs_prev = 10.0 ** (self._log_min + u_prev * (self._log_max - self._log_min))
    op_prev = evaluate_opacity_curve(abs_prev, tf_mode, v_min, v_max, peak_op, gamma)

    if self._use_phase_rgba():
      # 4-component RGBA volume: IndependentComponentsOff, opacity encoded directly in alpha channel
      self._volume_prop.IndependentComponentsOff()
      rgba = self._build_phase_rgba_array()
      if (self._img_data is not None) and (self._img_data.GetNumberOfScalarComponents() == 4):
        vtk_arr = numpy_support.numpy_to_vtk(rgba, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        vtk_arr.SetNumberOfComponents(4)
        vtk_arr.SetName('RGBA')
        self._img_data.GetPointData().SetScalars(vtk_arr)
        self._img_data.Modified()
      otf = vtk.vtkPiecewiseFunction()
      otf.AddPoint(0.0, 0.0)
      otf.AddPoint(255.0, 1.0)
      self._volume_prop.SetScalarOpacity(0, otf)
      self._volume_prop.SetScalarOpacityUnitDistance(eff_unit_d)
      # Preview rainbow bar
      main = self.parent()
      td = getattr(main, 'textureDock', None) if (main is not None) else None
      stops = [(i / 12.0, tuple(_phase_rgb(np.array([-math.pi + 2.0 * math.pi * i / 12.0]), texture=td)[0])) for i in range(13)]
      self.tfPreview.set_preview_data(self._hist_bins, (self._log_min, self._log_max), v_min, v_max, u_prev, op_prev, stops)
    else:
      self._volume_prop.IndependentComponentsOn()
      smax = max(self._data_abs_max, v_max * 1.05)
      # Build dense log-spaced nodes so thin shells and log ramps stay exact
      pos_nodes = np.unique(np.concatenate([
        np.array([0.0, 0.25 * v_min, 0.5 * v_min, 0.98 * v_min, v_min]),
        np.geomspace(max(v_min, 1e-8), smax, 96),
      ]))
      pos_op = evaluate_opacity_curve(pos_nodes, tf_mode, v_min, v_max, peak_op, gamma)
      pos_op[0] = 0.0
      min_dx = max(smax / 8192.0, 1e-12)
      safe_x, safe_op = filter_safe_tf_nodes(pos_nodes[1:], pos_op[1:], min_dx)

      otf = vtk.vtkPiecewiseFunction()
      ctf = vtk.vtkColorTransferFunction()

      want_pos = (sign_mode in ('both', 'pos', 'phase'))
      want_neg = (sign_mode in ('both', 'neg')) and self._is_signed

      if (pal_name in _UNSIGNED_PALETTES):
        stops_u = _UNSIGNED_PALETTES[pal_name]
        l0 = math.log10(max(v_min, 1e-8))
        l1 = math.log10(max(v_max, v_min * 1.05))
        def _col_for_mag(mv):
          if (tf_mode == 'log'):
            t = (math.log10(max(mv, 1e-12)) - l0) / max(l1 - l0, 1e-9)
          else:
            t = (mv - v_min) / max(v_max - v_min, 1e-12)
          rgb = _sample_palette(stops_u, t)
          return tuple(min(1.0, c * boost) for c in rgb)
        otf.AddPoint(0.0, 0.0)
        ctf.AddRGBPoint(0.0, *_col_for_mag(v_min))
        for xf, af in zip(safe_x, safe_op):
          if (xf < min_dx):
            continue
          col = _col_for_mag(xf)
          otf.AddPoint(xf, af if want_pos else 0.0)
          ctf.AddRGBPoint(xf, *col)
          if self._is_signed:
            otf.AddPoint(-xf, af if want_neg else 0.0)
            ctf.AddRGBPoint(-xf, *col)
        prev_stops = [(t, tuple(min(1.0, c * boost) for c in rgb)) for t, rgb in stops_u]
      else:
        c_p, c_m = self._get_signed_colors()
        otf.AddPoint(0.0, 0.0)
        mid = tuple(0.5 * (a + b) for a, b in zip(c_p, c_m))
        ctf.AddRGBPoint(0.0, *mid)
        eps_z = max(min_dx, 0.02 * v_min)
        ctf.AddRGBPoint(eps_z, *c_p)
        if self._is_signed:
          ctf.AddRGBPoint(-eps_z, *c_m)
        for xf, af in zip(safe_x, safe_op):
          if (xf < min_dx):
            continue
          otf.AddPoint(xf, af if want_pos else 0.0)
          ctf.AddRGBPoint(xf, *c_p)
          if self._is_signed:
            otf.AddPoint(-xf, af if want_neg else 0.0)
            ctf.AddRGBPoint(-xf, *c_m)
        if self._is_signed and want_pos and want_neg:
          prev_stops = [(0.0, c_m), (0.48, c_m), (0.52, c_p), (1.0, c_p)]
        elif want_neg and (not want_pos):
          prev_stops = [(0.0, c_m), (1.0, c_m)]
        else:
          prev_stops = [(0.0, c_p), (1.0, c_p)]

      self._volume_prop.SetColor(ctf)
      self._volume_prop.SetScalarOpacity(otf)
      self._volume_prop.SetScalarOpacityUnitDistance(eff_unit_d)
      self.tfPreview.set_preview_data(self._hist_bins, (self._log_min, self._log_max), v_min, v_max, u_prev, op_prev, prev_stops)

    if render:
      self.vtk_update()

  def _update_mapper_and_shading(self, render=True):
    self._update_slider_labels()
    self._update_shading_controls_enabled()

    m = self._volume_mapper
    p = self._volume_prop
    if (m is None) or (p is None):
      return

    # Blend mode
    blend = self.blendCombo.currentText()
    if (blend == 'Additive'):
      m.SetBlendModeToAdditive()
    elif (blend == 'Maximum Intensity (MIP)'):
      m.SetBlendModeToMaximumIntensity()
    elif (blend == 'Average Intensity'):
      m.SetBlendModeToAverageIntensity()
    else:
      m.SetBlendModeToComposite()

    # Mapper backend
    mp = self.mapperCombo.currentText()
    if (mp == 'GPU Ray Cast'):
      m.SetRequestedRenderModeToGPU()
    elif (mp == 'CPU Ray Cast'):
      m.SetRequestedRenderModeToRayCast()
    else:
      m.SetRequestedRenderModeToDefault()

    # Interpolation
    interp = self.interpCombo.currentText()
    if (interp == 'Nearest'):
      p.SetInterpolationTypeToNearest()
      if hasattr(m, 'SetInterpolationModeToNearestNeighbor'):
        m.SetInterpolationModeToNearestNeighbor()
    elif (interp == 'Cubic'):
      p.SetInterpolationTypeToLinear()
      if hasattr(m, 'SetInterpolationModeToCubic'):
        m.SetInterpolationModeToCubic()
    else:
      p.SetInterpolationTypeToLinear()
      if hasattr(m, 'SetInterpolationModeToLinear'):
        m.SetInterpolationModeToLinear()

    # Jittering & sample step
    if hasattr(m, 'SetUseJittering'):
      m.SetUseJittering(1 if self.jitterBox.isChecked() else 0)
    auto_s = self.autoSampleBox.isChecked()
    m.SetAutoAdjustSampleDistances(1 if auto_s else 0)
    sp = self._img_data.GetSpacing() if (self._img_data is not None) else (1.0, 1.0, 1.0)
    k_tr, h_world = volume_world_scales(sp, self._vol_transform)
    if (not auto_s):
      m.SetSampleDistance(max(1e-4, (self.sampleDistSlider.value() / 100.0) / k_tr))

    # Shading
    if self.shadeBox.isChecked():
      p.ShadeOn()
      p.SetAmbient(self.ambientSlider.value() / 100.0)
      p.SetDiffuse(self.diffuseSlider.value() / 100.0)
      p.SetSpecular(self.specularSlider.value() / 100.0)
      p.SetSpecularPower(float(self.specPowSlider.value()))
    else:
      p.ShadeOff()

    # Gradient opacity (scaled by h_world for grid-resolution invariance)
    if self.gradOpBox.isChecked():
      p.DisableGradientOpacityOff()
      grad_scale = h_world / VOL_GRAD_REF_STEP
      g_cut = (self.gradCutSlider.value() / 100.0) * max(self._current_vmax(), 1e-4) * grad_scale
      gotf = vtk.vtkPiecewiseFunction()
      gotf.AddPoint(0.0, 0.0)
      gotf.AddPoint(0.5 * g_cut, 0.05)
      gotf.AddPoint(g_cut, 1.0)
      gotf.AddPoint(10.0 * max(g_cut, 1.0), 1.0)
      p.SetGradientOpacity(gotf)
    else:
      p.DisableGradientOpacityOn()

    if render:
      self.vtk_update()

  # --- Slots ---

  def _on_preset_changed(self, idx):
    if self._syncing_ui or (idx <= 0):
      return
    _, cfg = _PRESETS[idx - 1]
    self._syncing_ui = True
    try:
      tf_i = self.tfModeCombo.findData(cfg['tf_mode'])
      if (tf_i >= 0):
        self.tfModeCombo.setCurrentIndex(tf_i)
      main = self.parent()
      iso_ref = float(getattr(main, 'isovalue', 0.05)) if (main is not None) else 0.05
      if (not self._is_signed) and (cfg['tf_mode'] == 'log'):
        iso_ref = max(iso_ref, 0.05)
      v0 = min(max(cfg['vmin_frac'] * iso_ref, 10.0 ** self._log_min), self._data_abs_max * 0.6)
      v1 = min(max(cfg['vmax_frac'] * iso_ref, v0 * 2.0), self._data_abs_max)
      self.vminSlider.setValue(self._val_to_slider(v0))
      self.vmaxSlider.setValue(self._val_to_slider(v1))
      self.opacitySlider.setValue(int(round(cfg['opacity'] * 100)))
      self.gammaSlider.setValue(self._log_val_to_slider(cfg['gamma'], _GAMMA_LOG_MIN, _GAMMA_LOG_MAX))
      self.unitDistSlider.setValue(self._log_val_to_slider(cfg['unit_dist'], _UNIT_LOG_MIN, _UNIT_LOG_MAX))
      self.boostSlider.setValue(int(round(cfg.get('boost', 1.0) * 100)))
      bi = self.blendCombo.findText(cfg['blend'])
      if (bi >= 0):
        self.blendCombo.setCurrentIndex(bi)
      pi = self.paletteCombo.findText(cfg['palette'])
      if (pi >= 0):
        self.paletteCombo.setCurrentIndex(pi)
      bg_i = self.bgCombo.findText(cfg['bg'])
      if (bg_i >= 0):
        self.bgCombo.setCurrentIndex(bg_i)
      ii = self.interpCombo.findText(cfg.get('interp', 'Linear'))
      if (ii >= 0):
        self.interpCombo.setCurrentIndex(ii)
      self.autoSampleBox.setChecked(bool(cfg.get('auto_sample', True)))
      self.sampleDistSlider.setEnabled(not self.autoSampleBox.isChecked())
      self.shadeBox.setChecked(bool(cfg['shade']))
      self.ambientSlider.setValue(int(round(cfg.get('ambient', 0.30) * 100)))
      self.diffuseSlider.setValue(int(round(cfg.get('diffuse', 0.75) * 100)))
      self.specularSlider.setValue(int(round(cfg.get('specular', 0.25) * 100)))
      self.specPowSlider.setValue(int(round(cfg.get('spec_pow', 25.0))))
      self.gradOpBox.setChecked(bool(cfg.get('grad_op', False)))
      self.gradCutSlider.setValue(int(round(cfg.get('grad_cut', 0.15) * 100)))
      self.jitterBox.setChecked(bool(cfg.get('jitter', True)))
    finally:
      self._syncing_ui = False

    self._apply_lights_and_bg_from_main()
    self._update_mapper_and_shading(render=False)
    self._update_transfer_function(render=True)

  def _on_sign_changed(self, _idx):
    if self._syncing_ui:
      return
    main = self.parent()
    if (main is not None) and (getattr(main, 'xyz', None) is not None):
      src_img = main.xyz.GetInput()
      if (src_img is not None):
        ngrid = [0, 0, 0]
        src_img.GetDimensions(ngrid)
        self._rebuild_volume_image(ngrid, src_img.GetOrigin(), src_img.GetSpacing())
    self._update_transfer_function(render=True)

  def _mark_custom_preset(self):
    self._syncing_ui = True
    self.presetCombo.setCurrentIndex(0)
    self._syncing_ui = False

  def _on_tf_param_changed(self, *_):
    if self._syncing_ui:
      return
    self._mark_custom_preset()
    self._update_transfer_function(render=True)

  def _on_auto_sample_toggled(self, checked):
    self.sampleDistSlider.setEnabled(not checked)
    self._on_mapper_param_changed()

  def _on_mapper_param_changed(self, *_):
    if self._syncing_ui:
      return
    self._mark_custom_preset()
    self._update_mapper_and_shading(render=True)

  def _on_shading_param_changed(self, *_):
    if self._syncing_ui:
      return
    self._mark_custom_preset()
    self._update_mapper_and_shading(render=True)

  def _on_scene_param_changed(self, *_):
    if self._syncing_ui:
      return
    if (self.sender() is self.bgCombo):
      self._mark_custom_preset()
    self._apply_lights_and_bg_from_main()
    self._apply_molecule_visibility()
    if (self._box_actor is not None):
      self._box_actor.SetVisibility(self.boxCheck.isChecked())
    dp_on = bool(self.depthPeelCheck.isChecked())
    self.ren.SetUseDepthPeeling(dp_on)
    if hasattr(self.ren, 'SetUseDepthPeelingForVolumes'):
      self.ren.SetUseDepthPeelingForVolumes(dp_on)
    main = self.parent()
    if (main is not None) and (getattr(main, 'xyz', None) is not None):
      self._rebuild_iso_overlay(main.xyz.GetInput(), float(getattr(main, 'isovalue', 0.05)))
    self.vtk_update()

  def save_png(self):
    fn, _ = QFileDialog.getSaveFileName(self, 'Save Volume Render PNG', '', 'PNG image (*.png)')
    if (not fn):
      return
    if (not fn.lower().endswith('.png')):
      fn += '.png'
    rw = self.vtkWidget.GetRenderWindow()
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGBA()
    w2i.ReadFrontBufferOff()
    w2i.Update()
    wr = vtk.vtkPNGWriter()
    wr.SetFileName(fn)
    wr.SetInputConnection(w2i.GetOutputPort())
    wr.Write()
    self.statusBar().showMessage('Saved {0}'.format(os.path.basename(fn)), 4000)

  def sync_appearance_from_main(self):
    if (not self.ready) or (not self.isVisible()) or self._syncing_cam:
      return
    self._apply_lights_and_bg_from_main()
    self._apply_molecule_visibility()
    if (self._scalar_arr is not None):
      self._update_transfer_function(render=False)
    self.vtk_update()

  def vtk_update(self):
    if (not self.ready) or (not self._opengl_enabled) or (self.vtkWidget is None) or (self.ren is None):
      return
    rw = self.vtkWidget.GetRenderWindow()
    if (rw is None):
      return
    self.ren.ResetCameraClippingRange()
    rw.Render()
    main = self.parent()
    if (main is not None) and (getattr(main, 'vtkWidget', None) is not None):
      try:
        main.vtkWidget.GetRenderWindow().MakeCurrent()
      except Exception:
        pass

  def closeEvent(self, event):
    self._shutting_down_vtk = True
    try:
      if (self.vtkWidget is not None):
        self.vtkWidget.Finalize()
    except Exception:
      pass
    main = self.parent()
    if (main is not None) and (getattr(main, 'volumeWindow', None) is self):
      main.volumeWindow = None
    event.accept()
