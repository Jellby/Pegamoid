################################################################################
# Interactive Omega_{AB} electron-hole charge-transfer matrix window for Pegamoid
################################################################################
# License: GPL v3.0
# © 2026, Ignacio Fdez. Galván
################################################################################

import math
import os.path
import numpy as np

from pegamoid.importqt import (
  Qt, QtCore, QRectF, QSize, QColor, QCursor, QFont, QFontMetricsF, QImage, QPixmap,
  QKeySequence, QLinearGradient, QPainter, QPalette, QPen, QBrush, QAction,
  QApplication, QMainWindow, QWidget, QFrame, QLabel, QCheckBox, QComboBox,
  QFileDialog, QShortcut, QWhatsThis, QHBoxLayout, QVBoxLayout, QSizePolicy,
  QStyle, QToolTip, qt_to_qsize,
)
from pegamoid.functions import qt_to_py, qt_to_bool, list_pad
from pegamoid.orbitals import (
  OMEGA_PALETTES, omega_palette_rgb, write_omega_csv, format_ct_summary,
  list_transition_choices, format_atom_selection,
)
from pegamoid.widgets import LineEditWithButton, MenuTT, ScrollMessageBox, set_tab_order


def _fmt_minus(txt):
  return str(txt).replace('-', u'−')


def _wrap_friendly_summary(txt):
  if (not txt) or ('   |   ' not in txt):
    return txt
  return u'   |   '.join(part.replace(' ', u'\u00a0') for part in txt.split('   |   '))


class _ElidedLabel(QLabel):

  def __init__(self, text='', parent=None):
    super().__init__('', parent)
    self._full_text = ''
    self.setMinimumWidth(0)
    self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
    self.setText(text)

  def setText(self, text):
    self._full_text = str(text or '')
    self._sync_elided()

  def fullText(self):
    return self._full_text

  def resizeEvent(self, event):
    super().resizeEvent(event)
    self._sync_elided()

  def _sync_elided(self):
    avail = self.width() - 2
    if (avail <= 0):
      super().setText(self._full_text)
      self.setToolTip('')
      return
    elided = QFontMetricsF(self.font()).elidedText(self._full_text, Qt.ElideRight, float(avail))
    super().setText(elided)
    self.setToolTip(self._full_text if (elided != self._full_text) else '')


format_ct_descriptors_summary = format_ct_summary


_OMEGA_HELP_HTML = u'''
<p><b>Overview</b><br>
Displays the Löwdin-partitioned electron–hole correlation matrix <b>&Omega;<sub>AB</sub></b>
(<i>Om_formula = 2</i>; Plasser &amp; Lischka, <i>J. Chem. Theory Comput.</i> 2012, <b>8</b>, 2777;
Plasser, <i>J. Chem. Phys.</i> 2020, <b>152</b>, 084108) for natural transition orbitals (NTOs).
Rows correspond to the <b>hole (A)</b> and columns to the <b>particle (B)</b>.
The right bars show marginal hole populations <b>q<sub>h</sub>(A) = &sum;<sub>B</sub> &Omega;<sub>AB</sub></b>
and the bottom bars show marginal particle populations <b>q<sub>p</sub>(B) = &sum;<sub>A</sub> &Omega;<sub>AB</sub></b>.</p>

<p><b>Descriptors</b><br>
&nbsp;&nbsp;<b>&Omega;</b>: Total NTO weight &sum;<sub>k</sub> w<sub>k</sub> = &sum;<sub>A,B</sub> &Omega;<sub>AB</sub><br>
&nbsp;&nbsp;<b>CT</b>: Off-diagonal charge-transfer fraction (&sum;<sub>A&ne;B</sub> &Omega;<sub>AB</sub>) / &Omega;
(<b>atom</b> gives the ungrouped atom-by-atom value)<br>
&nbsp;&nbsp;<b>net</b>: Directional net charge transfer &frac12; &sum;<sub>A</sub> |q<sub>p</sub>(A) &minus; q<sub>h</sub>(A)| / &Omega;<br>
&nbsp;&nbsp;<b>PR_NTO</b>: NTO participation ratio &Omega;<sup>2</sup> / &sum;<sub>k</sub> w<sub>k</sub><sup>2</sup><br>
&nbsp;&nbsp;<b>PR (h, p)</b>: Average, hole (<b>h</b>), and particle (<b>p</b>) fragment participation ratios
(&Omega;<sup>2</sup> / &sum;<sub>A</sub> q<sub>A</sub><sup>2</sup>)<br>
&nbsp;&nbsp;<b>COH</b>: Electron–hole coherence length &Omega;<sup>2</sup> / (PR &sum;<sub>A,B</sub> &Omega;<sub>AB</sub><sup>2</sup>)<br>
&nbsp;&nbsp;<b>d(h&rarr;e)</b>: Separation between hole and particle centroids |⟨<b>R</b><sub>p</sub>⟩ &minus; ⟨<b>R</b><sub>h</sub>⟩|<br>
&nbsp;&nbsp;<b>d_exc</b>: RMS electron–hole separation (exciton size)
[(&sum;<sub>A,B</sub> &Omega;<sub>AB</sub><sup>atom</sup> |<b>R</b><sub>A</sub> &minus; <b>R</b><sub>B</sub>|<sup>2</sup>) / &Omega;]<sup>1/2</sup></p>

<p><b>Grouping Modes</b><br>
&nbsp;&nbsp;<b>Atoms</b>: One row/column per basis-bearing atom<br>
&nbsp;&nbsp;<b>Heavy (+H)</b>: Each non-hydrogen atom grouped with covalently bonded H atoms<br>
&nbsp;&nbsp;<b>Elements</b>: Atoms grouped by chemical element<br>
&nbsp;&nbsp;<b>Custom</b>: Semicolon-separated fragment definitions using 1-based indices, ranges, atom labels,
or element symbols (e.g. <code>Ring = 1-6; Carbonyl = O7, O8</code>). Any unassigned basis-bearing atoms are grouped into <b>Rest</b>.</p>

<p><b>3D Conditional-Density Preview &amp; Shortcuts</b><br>
&nbsp;&nbsp;<b>Click Hole row A</b> (or <b>q<sub>h</sub></b> bar): Preview <b>Particle density</b> in 3D with hole restricted to A<br>
&nbsp;&nbsp;<b>Click Particle column B</b> (or <b>q<sub>p</sub></b> bar): Preview <b>Hole density</b> in 3D with particle restricted to B<br>
&nbsp;&nbsp;<b>Ctrl+Click</b> / <b>Shift+Click</b>: Toggle or range-select multiple rows or columns (synchronized with atom selection in the 3D window); click empty space or clear all to return to unconditional density<br>
&nbsp;&nbsp;<b>Shift+PgUp</b> / <b>Shift+PgDown</b>: Switch to previous / next transition (<b>Root</b>)<br>
&nbsp;&nbsp;<b>Alt+PgUp</b> / <b>Alt+PgDown</b>: Switch to previous / next transition <b>Set</b> (when multiple sets are available)<br>
&nbsp;&nbsp;<b>Ctrl+P</b>: Save &Omega;<sub>AB</sub> plot as PNG image<br>
&nbsp;&nbsp;<b>Shift+C</b> / <b>Ctrl+W</b>: Close this window<br>
&nbsp;&nbsp;<b>F1</b> / <b>Shift+F1</b>: Show this help window / &ldquo;What&rsquo;s This?&rdquo; widget help</p>
'''


class OmegaCanvas(QWidget):

  def __init__(self, window, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.omega_win = window
    self.ct_data = None
    self.normalized = True
    self.palette_name = 'Blue'
    self.show_values = True
    self.selected_kind = None  # 'hole_row' | 'particle_col' | None
    self.selected_indices = set()
    self._selection_anchor = None
    self.hovered = None
    self._layout_cache = None
    self._base_pixmap_cache = None
    self.setMouseTracking(True)
    self.setMinimumSize(300, 260)
    self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

  def set_data(self, ct_data):
    prev_n = len(self.ct_data['labels']) if (self.ct_data is not None) else -1
    self.ct_data = ct_data
    new_n = len(ct_data['labels']) if (ct_data is not None) else 0
    if (new_n != prev_n):
      self.selected_kind = None
      self.selected_indices = set()
      self._selection_anchor = None
      self.hovered = None
    elif self.selected_indices:
      self.selected_indices = {i for i in self.selected_indices if (0 <= i < new_n)}
      if (not self.selected_indices):
        self.selected_kind = None
        self._selection_anchor = None
      elif (self._selection_anchor not in self.selected_indices):
        self._selection_anchor = min(self.selected_indices)
    self.update()

  def _compute_layout(self, width, height, top_extra=0.0):
    ct = self.ct_data
    if (ct is None) or (not ct['labels']):
      return None
    labels = ct['labels']
    n = len(labels)
    compact = min(1.0, max(0.68, min(float(width), float(height)) / 540.0))
    font_base = QFont(self.font())
    lbl_pt = max(6, min(10, int(round((11 - (n // 12)) * compact))))
    font_lbl = QFont(font_base)
    font_lbl.setPointSize(lbl_pt)
    fm = QFontMetricsF(font_lbl)

    max_lbl_w = max((fm.horizontalAdvance(lbl) for lbl in labels), default=24.0)
    tilt_top = (n > 6) or (max_lbl_w > 42.0 * compact)
    left_lbl_w = min(115.0 * compact, max(30.0, max_lbl_w + 8.0))
    if tilt_top:
      top_lbl_h = min(96.0 * compact, max(32.0, 0.72 * max_lbl_w + 12.0))
    else:
      top_lbl_h = max(20.0, fm.height() + 6.0)

    axis_title_w = 20.0 * compact
    axis_title_h = 20.0 * compact
    bar_thick = round(42.0 * compact)
    bar_gap = round(8.0 * compact)
    cbar_gap = round(24.0 * compact)
    cbar_w = max(11.0, round(15.0 * compact))
    cbar_lbl_w = round(50.0 * compact)
    pad = round(10.0 * compact)

    left_m = pad + axis_title_w + left_lbl_w
    top_m = pad + top_extra + axis_title_h + top_lbl_h
    right_m = pad + bar_gap + bar_thick + cbar_gap + cbar_w + cbar_lbl_w
    bot_m = pad + bar_gap + bar_thick + 6.0

    avail_w = max(48.0, float(width) - left_m - right_m)
    avail_h = max(48.0, float(height) - top_m - bot_m)
    side = max(40.0, min(avail_w, avail_h))
    cell = side / float(n)

    total_used_w = left_m + side + right_m
    total_used_h = top_m + side + bot_m
    x0 = left_m + max(0.0, 0.5 * (float(width) - total_used_w))
    y0 = top_m + max(0.0, 0.5 * (float(height) - total_used_h))

    return {
      'n': n,
      'x0': x0,
      'y0': y0,
      'side': side,
      'cell': cell,
      'compact': compact,
      'tilt_top': tilt_top,
      'left_lbl_w': left_lbl_w,
      'top_lbl_h': top_lbl_h,
      'bar_gap': bar_gap,
      'bar_thick': bar_thick,
      'cbar_x': x0 + side + bar_gap + bar_thick + cbar_gap,
      'cbar_w': cbar_w,
      'cbar_lbl_w': cbar_lbl_w,
      'font_lbl': font_lbl,
      'lbl_pt': lbl_pt,
    }

  def _draw_labels_and_overlays(self, painter, lay, labels, interactive_overlays=True):
    n = lay['n']
    x0 = lay['x0']
    y0 = lay['y0']
    side = lay['side']
    cell = lay['cell']

    step_lbl = 1 if (cell >= 11.0) else max(1, int(math.ceil(11.0 / max(cell, 1.0))))
    for r in range(0, n, step_lbl):
      ry = y0 + r * cell
      is_sel_r = interactive_overlays and (self.selected_kind == 'hole_row') and (r in self.selected_indices)
      is_hov_r = interactive_overlays and (self.hovered is not None) and (self.hovered[1] == r)
      f_cur = QFont(lay['font_lbl'])
      f_cur.setBold(bool(is_sel_r or is_hov_r))
      painter.setFont(f_cur)
      painter.setPen(QColor(175, 82, 0) if is_sel_r else (QColor(15, 75, 145) if is_hov_r else QColor(32, 36, 44)))
      lrect = QRectF(x0 - lay['left_lbl_w'] - 4.0, ry, lay['left_lbl_w'], max(cell, 12.0))
      elided_r = QFontMetricsF(f_cur).elidedText(labels[r], Qt.ElideRight, lay['left_lbl_w'])
      painter.drawText(lrect, Qt.AlignRight | Qt.AlignVCenter, elided_r)

    for c in range(0, n, step_lbl):
      cx = x0 + c * cell
      is_sel_c = interactive_overlays and (self.selected_kind == 'particle_col') and (c in self.selected_indices)
      is_hov_c = interactive_overlays and (self.hovered is not None) and (self.hovered[2] == c)
      f_cur = QFont(lay['font_lbl'])
      f_cur.setBold(bool(is_sel_c or is_hov_c))
      painter.setFont(f_cur)
      painter.setPen(QColor(175, 82, 0) if is_sel_c else (QColor(15, 75, 145) if is_hov_c else QColor(32, 36, 44)))
      if lay['tilt_top']:
        painter.save()
        painter.translate(cx + 0.5 * cell, y0 - 4.0)
        painter.rotate(-42.0)
        max_top_w = lay['top_lbl_h'] * 1.35
        elided_c = QFontMetricsF(f_cur).elidedText(labels[c], Qt.ElideRight, max_top_w)
        painter.drawText(QRectF(0.0, -0.5 * max(cell, 14.0), max_top_w, max(cell, 14.0)),
                         Qt.AlignLeft | Qt.AlignVCenter, elided_c)
        painter.restore()
      else:
        trect = QRectF(cx, y0 - lay['top_lbl_h'] - 2.0, cell, lay['top_lbl_h'])
        elided_c = QFontMetricsF(f_cur).elidedText(labels[c], Qt.ElideRight, max(cell, 16.0))
        painter.drawText(trect, Qt.AlignHCenter | Qt.AlignBottom, elided_c)

    if interactive_overlays and (self.hovered is not None):
      hk, hr, hc = self.hovered
      painter.setBrush(Qt.NoBrush)
      painter.setPen(QPen(QColor(30, 115, 200, 190), 1.8))
      if (hk == 'cell') and (0 <= hr < n) and (0 <= hc < n):
        painter.drawRect(QRectF(x0 + hc * cell + 0.8, y0 + hr * cell + 0.8, cell - 1.6, cell - 1.6))
      elif (hk == 'hole_row') and (0 <= hr < n):
        painter.drawRect(QRectF(x0 + 0.8, y0 + hr * cell + 0.8, side - 1.6, cell - 1.6))
      elif (hk == 'particle_col') and (0 <= hc < n):
        painter.drawRect(QRectF(x0 + hc * cell + 0.8, y0 + 0.8, cell - 1.6, side - 1.6))

    if interactive_overlays and self.selected_indices:
      painter.setBrush(Qt.NoBrush)
      sel_pen = QPen(QColor(235, 145, 0), 2.5)
      painter.setPen(sel_pen)
      if (self.selected_kind == 'hole_row'):
        for sr in sorted(self.selected_indices):
          if (0 <= sr < n):
            painter.drawRect(QRectF(x0 + 1.0, y0 + sr * cell + 1.0, side - 2.0, cell - 2.0))
      elif (self.selected_kind == 'particle_col'):
        for sc in sorted(self.selected_indices):
          if (0 <= sc < n):
            painter.drawRect(QRectF(x0 + sc * cell + 1.0, y0 + 1.0, cell - 2.0, side - 2.0))

  def _draw_into_painter(self, painter, width, height, title_text=None, subtitle_text=None,
                         interactive_overlays=True, skip_labels_and_overlays=False):
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.TextAntialiasing, True)
    painter.fillRect(QRectF(0.0, 0.0, float(width), float(height)), QColor(250, 250, 252))

    ct = self.ct_data
    if (ct is None) or (not ct['labels']):
      painter.setPen(QColor(110, 110, 118))
      painter.drawText(QRectF(8.0, 0.0, max(40.0, float(width) - 16.0), float(height)),
                       Qt.AlignCenter | Qt.TextWordWrap,
                       'No transition orbitals available.')
      return None

    top_extra = 0.0
    if title_text:
      f_title = QFont(self.font())
      f_title.setPointSize(11)
      f_title.setBold(True)
      painter.setFont(f_title)
      painter.setPen(QColor(25, 28, 36))
      painter.drawText(QRectF(12.0, 8.0, float(width) - 24.0, 22.0), Qt.AlignCenter, title_text)
      top_extra += 24.0
    if subtitle_text:
      f_sub = QFont(self.font())
      f_sub.setPointSize(8)
      painter.setFont(f_sub)
      painter.setPen(QColor(70, 76, 88))
      fm_sub = QFontMetricsF(f_sub)
      if (fm_sub.horizontalAdvance(subtitle_text) > float(width) - 24.0) and ('   |   ' in subtitle_text):
        parts = subtitle_text.split('   |   ')
        mid = max(1, (len(parts) + 1) // 2)
        sub_lines = ['   |   '.join(parts[:mid]), '   |   '.join(parts[mid:])]
      else:
        sub_lines = [subtitle_text]
      for sl_txt in sub_lines:
        painter.drawText(QRectF(12.0, 8.0 + top_extra, float(width) - 24.0, 18.0), Qt.AlignCenter, sl_txt)
        top_extra += 17.0
      top_extra += 3.0

    lay = self._compute_layout(width, height, top_extra=top_extra)
    if (lay is None):
      return None

    labels = ct['labels']
    n = lay['n']
    x0 = lay['x0']
    y0 = lay['y0']
    side = lay['side']
    cell = lay['cell']
    compact = lay['compact']

    if self.normalized:
      disp_mat = 100.0 * np.asarray(ct['normalized'], dtype=np.float64)
      row_vals = 100.0 * np.asarray(ct['hole_fractions'], dtype=np.float64)
      col_vals = 100.0 * np.asarray(ct['particle_fractions'], dtype=np.float64)
      unit_title = u'% of Ω'
    else:
      disp_mat = np.asarray(ct['matrix'], dtype=np.float64)
      row_vals = np.asarray(ct['hole_populations'], dtype=np.float64)
      col_vals = np.asarray(ct['particle_populations'], dtype=np.float64)
      unit_title = u'Ω_AB'

    vmax = float(np.max(disp_mat)) if (disp_mat.size > 0) else 0.0
    scale_max = vmax if (vmax > 1e-12) else (100.0 if self.normalized else 1.0)
    norm_t = np.clip(disp_mat / scale_max, 0.0, 1.0)
    rgb_cells = omega_palette_rgb(norm_t, self.palette_name)

    # 1. Matrix cells and optional numeric annotations
    show_nums = bool(self.show_values) and (cell >= 22.0) and (n <= 24)
    if show_nums:
      f_val = QFont(self.font())
      f_val.setPointSize(max(6, min(9, int(cell * 0.24))))
      painter.setFont(f_val)
    grid_pen = QPen(QColor(210, 214, 222), 0.8)

    for r in range(n):
      ry = y0 + r * cell
      for c in range(n):
        cx = x0 + c * cell
        rc, gc, bc = rgb_cells[r, c]
        qcol = QColor(int(round(rc * 255.0)), int(round(gc * 255.0)), int(round(bc * 255.0)))
        crect = QRectF(cx, ry, cell, cell)
        painter.fillRect(crect, qcol)
        painter.setPen(grid_pen)
        painter.drawRect(crect)
        if show_nums:
          val = float(disp_mat[r, c])
          thr_txt = 0.1 if self.normalized else 0.001
          if (val >= thr_txt):
            if self.normalized:
              v_str = '{0:.0f}'.format(val) if (((val >= 9.95) and (cell < 54.0)) or (cell < 34.0)) else '{0:.1f}'.format(val)
            else:
              v_str = '{0:.2f}'.format(val) if (cell < 44.0) else '{0:.3f}'.format(val)
            lum = 0.299 * rc + 0.587 * gc + 0.114 * bc
            painter.setPen(QColor(248, 249, 252) if (lum < 0.52) else QColor(22, 25, 32))
            painter.drawText(crect, Qt.AlignCenter, v_str)

    painter.setPen(QPen(QColor(70, 76, 88), 1.2))
    painter.setBrush(Qt.NoBrush)
    painter.drawRect(QRectF(x0, y0, side, side))

    # Axis titles
    f_ax = QFont(self.font())
    f_ax.setPointSize(max(7, int(round(9 * compact))))
    f_ax.setBold(True)
    painter.setFont(f_ax)
    painter.setPen(QColor(40, 46, 58))
    painter.drawText(QRectF(x0, y0 - lay['top_lbl_h'] - 22.0 * compact, side, 18.0), Qt.AlignCenter, 'Particle (B)')
    painter.save()
    painter.translate(x0 - lay['left_lbl_w'] - 14.0 * compact, y0 + 0.5 * side)
    painter.rotate(-90.0)
    painter.drawText(QRectF(-0.5 * side, -12.0, side, 18.0), Qt.AlignCenter, 'Hole (A)')
    painter.restore()

    # 3. Marginal Hole (right) and Particle (bottom) population bars
    max_marg = max(float(np.max(row_vals)) if row_vals.size else 0.0,
                   float(np.max(col_vals)) if col_vals.size else 0.0, 1e-12)
    bx0 = x0 + side + lay['bar_gap']
    bw = lay['bar_thick']
    painter.setPen(QPen(QColor(195, 200, 210), 0.8))
    painter.setBrush(QColor(238, 240, 245))
    painter.drawRect(QRectF(bx0, y0, bw, side))
    for r in range(n):
      frac_r = min(1.0, max(0.0, float(row_vals[r]) / max_marg))
      if (frac_r > 0.0):
        brect = QRectF(bx0, y0 + r * cell + 1.0, bw * frac_r, max(1.0, cell - 2.0))
        painter.fillRect(brect, QColor(217, 108, 67))
    f_sm = QFont(self.font())
    f_sm.setPointSize(max(6, int(round(7 * compact))))
    f_sm.setBold(True)
    painter.setFont(f_sm)
    painter.setPen(QColor(135, 58, 28))
    painter.drawText(QRectF(bx0 - 4.0, y0 - 16.0, bw + 8.0, 15.0), Qt.AlignCenter, u'q_h')

    py0 = y0 + side + lay['bar_gap']
    ph = lay['bar_thick']
    painter.setPen(QPen(QColor(195, 200, 210), 0.8))
    painter.setBrush(QColor(238, 240, 245))
    painter.drawRect(QRectF(x0, py0, side, ph))
    for c in range(n):
      frac_c = min(1.0, max(0.0, float(col_vals[c]) / max_marg))
      if (frac_c > 0.0):
        prect = QRectF(x0 + c * cell + 1.0, py0, max(1.0, cell - 2.0), ph * frac_c)
        painter.fillRect(prect, QColor(46, 125, 184))
    painter.setPen(QColor(28, 86, 136))
    painter.drawText(QRectF(bx0 - 2.0, py0, bw + 8.0, 15.0), Qt.AlignLeft | Qt.AlignVCenter, u'q_p')

    # 4. Colorbar legend on far right
    cb_x = lay['cbar_x']
    cb_w = lay['cbar_w']
    grad = QLinearGradient(QtCore.QPointF(cb_x, y0 + side), QtCore.QPointF(cb_x, y0))
    stops = OMEGA_PALETTES.get(self.palette_name, OMEGA_PALETTES['Blue'])
    for st_pos, (sr_c, sg_c, sb_c) in stops:
      grad.setColorAt(float(st_pos), QColor(int(round(sr_c * 255.0)), int(round(sg_c * 255.0)), int(round(sb_c * 255.0))))
    painter.fillRect(QRectF(cb_x, y0, cb_w, side), QBrush(grad))
    painter.setPen(QPen(QColor(80, 86, 98), 1.0))
    painter.setBrush(Qt.NoBrush)
    painter.drawRect(QRectF(cb_x, y0, cb_w, side))

    f_cb = QFont(self.font())
    f_cb.setPointSize(max(7, int(round(8 * compact))))
    f_cb.setBold(True)
    painter.setFont(f_cb)
    painter.setPen(QColor(40, 46, 58))
    painter.drawText(QRectF(cb_x - 4.0, y0 - 18.0, cb_w + 54.0, 16.0), Qt.AlignLeft | Qt.AlignVCenter, unit_title)

    f_cb.setBold(False)
    painter.setFont(f_cb)
    n_ticks = 5
    for k_t in range(n_ticks):
      frac_t = float(k_t) / float(n_ticks - 1)
      ty = y0 + side * (1.0 - frac_t)
      tval = frac_t * scale_max
      painter.setPen(QPen(QColor(80, 86, 98), 1.0))
      painter.drawLine(QtCore.QPointF(cb_x + cb_w, ty), QtCore.QPointF(cb_x + cb_w + 4.0, ty))
      if self.normalized:
        t_str = '{0:.0f}%'.format(tval) if (scale_max >= 40.0) else '{0:.1f}%'.format(tval)
      else:
        t_str = '{0:.3g}'.format(tval)
      painter.setPen(QColor(40, 46, 58))
      painter.drawText(QRectF(cb_x + cb_w + 4.0, ty - 8.0, lay['cbar_lbl_w'] + 6.0, 16.0), Qt.AlignLeft | Qt.AlignVCenter, _fmt_minus(t_str))

    if (not skip_labels_and_overlays):
      self._draw_labels_and_overlays(painter, lay, labels, interactive_overlays=interactive_overlays)

    return lay

  def paintEvent(self, event):
    w = self.width()
    h = self.height()
    painter = QPainter(self)
    ct = self.ct_data
    if (ct is None) or (not ct['labels']) or (w <= 0) or (h <= 0):
      self._layout_cache = self._draw_into_painter(painter, w, h)
      painter.end()
      return

    dpr = float(self.devicePixelRatioF()) if hasattr(self, 'devicePixelRatioF') else 1.0
    if (dpr <= 0.0):
      dpr = 1.0
    font_key = self.font().toString() if hasattr(self.font(), 'toString') else str(self.font().pointSize())
    cache_key = (
      w, h, round(dpr, 4), id(ct),
      bool(self.normalized), str(self.palette_name), bool(self.show_values), font_key,
    )
    cached = self._base_pixmap_cache
    if (cached is None) or (cached[0] != cache_key):
      pw = max(1, int(round(w * dpr)))
      ph = max(1, int(round(h * dpr)))
      pm = QPixmap(pw, ph)
      if hasattr(pm, 'setDevicePixelRatio'):
        pm.setDevicePixelRatio(dpr)
      pm_painter = QPainter(pm)
      lay = self._draw_into_painter(
        pm_painter, w, h, interactive_overlays=False, skip_labels_and_overlays=True,
      )
      pm_painter.end()
      cached = (cache_key, pm, lay)
      self._base_pixmap_cache = cached

    _, pm, lay = cached
    painter.drawPixmap(0, 0, pm)
    if (lay is not None):
      painter.setRenderHint(QPainter.Antialiasing, True)
      painter.setRenderHint(QPainter.TextAntialiasing, True)
      self._draw_labels_and_overlays(painter, lay, ct['labels'], interactive_overlays=True)
    self._layout_cache = lay
    painter.end()

  def render_to_qimage(self, width=900, height=780, title_text=None, subtitle_text=None):
    img = QImage(int(width), int(height), QImage.Format_ARGB32)
    painter = QPainter(img)
    self._draw_into_painter(
      painter, int(width), int(height),
      title_text=title_text, subtitle_text=subtitle_text, interactive_overlays=False,
    )
    painter.end()
    return img

  def hit_test(self, pos):
    lay = self._layout_cache
    if (lay is None):
      lay = self._compute_layout(self.width(), self.height())
    if (lay is None):
      return None
    x = float(pos.x())
    y = float(pos.y())
    x0 = lay['x0']
    y0 = lay['y0']
    side = lay['side']
    cell = lay['cell']
    n = lay['n']

    in_x = (x0 <= x < x0 + side)
    in_y = (y0 <= y < y0 + side)
    if in_x and in_y:
      c = min(n - 1, max(0, int((x - x0) / cell)))
      r = min(n - 1, max(0, int((y - y0) / cell)))
      return ('cell', r, c)

    bx0 = x0 + side + lay['bar_gap']
    if in_y and ((x0 - lay['left_lbl_w'] - 12.0 <= x < x0) or (bx0 <= x <= bx0 + lay['bar_thick'])):
      r = min(n - 1, max(0, int((y - y0) / cell)))
      return ('hole_row', r, -1)

    py0 = y0 + side + lay['bar_gap']
    if in_x and ((y0 - lay['top_lbl_h'] - 8.0 <= y < y0) or (py0 <= y <= py0 + lay['bar_thick'])):
      c = min(n - 1, max(0, int((x - x0) / cell)))
      return ('particle_col', -1, c)

    return None

  def _tooltip_for_hit(self, hit):
    ct = self.ct_data
    if (hit is None) or (ct is None):
      return ''
    kind, r, c = hit
    labels = ct['labels']
    if (kind == 'cell'):
      return u'{0} → {1}: Ω_AB = {2:.4f} ({3:.1f}%)'.format(
        labels[r], labels[c], float(ct['matrix'][r, c]), 100.0 * float(ct['normalized'][r, c]),
      )
    if (kind == 'hole_row'):
      return u'Hole {0}: q_h = {1:.4f} ({2:.1f}%)'.format(
        labels[r], float(ct['hole_populations'][r]), 100.0 * float(ct['hole_fractions'][r]),
      )
    if (kind == 'particle_col'):
      return u'Particle {0}: q_p = {1:.4f} ({2:.1f}%)'.format(
        labels[c], float(ct['particle_populations'][c]), 100.0 * float(ct['particle_fractions'][c]),
      )
    return ''

  def set_selection(self, kind, indices, anchor=None):
    new_idx = set(int(i) for i in (indices or ()))
    new_kind = kind if (new_idx and (kind in ('hole_row', 'particle_col'))) else None
    if (new_kind is None):
      new_idx = set()
      new_anchor = None
    else:
      new_anchor = anchor if (anchor in new_idx) else min(new_idx)
    if (self.selected_kind == new_kind) and (self.selected_indices == new_idx) and (self._selection_anchor == new_anchor):
      return
    self.selected_kind = new_kind
    self.selected_indices = new_idx
    self._selection_anchor = new_anchor
    self.update()

  def mouseMoveEvent(self, event):
    hit = self.hit_test(event.pos())
    if (hit != self.hovered):
      self.hovered = hit
      clickable = (hit is not None) and (hit[0] in ('hole_row', 'particle_col'))
      self.setCursor(Qt.PointingHandCursor if clickable else Qt.ArrowCursor)
      self.update()
    if (hit is not None):
      QToolTip.showText(event.globalPos(), self._tooltip_for_hit(hit), self)
    else:
      QToolTip.hideText()
    super().mouseMoveEvent(event)

  def leaveEvent(self, event):
    if (self.hovered is not None):
      self.hovered = None
      self.setCursor(Qt.ArrowCursor)
      self.update()
    super().leaveEvent(event)

  def mousePressEvent(self, event):
    if (event.button() == Qt.LeftButton):
      hit = self.hit_test(event.pos())
      if (hit is None):
        if self.selected_indices:
          self.click_hit(None, -1, -1)
        return
      if (hit[0] in ('hole_row', 'particle_col')):
        ctrl = bool(event.modifiers() & Qt.ControlModifier)
        shift = bool(event.modifiers() & Qt.ShiftModifier)
        self.click_hit(hit[0], hit[1], hit[2], ctrl=ctrl, shift=shift)
      return
    super().mousePressEvent(event)

  def click_hit(self, kind, row, col, ctrl=False, shift=False):
    if (self.ct_data is None):
      return
    n = len(self.ct_data['labels'])
    if (kind is None):
      if (not self.selected_indices):
        return
      self.selected_kind = None
      self.selected_indices = set()
      self._selection_anchor = None
      self.update()
      self.omega_win.handle_matrix_selection(None, set())
      return
    if (kind == 'hole_row'):
      if (not (0 <= row < n)):
        return
      idx = int(row)
    elif (kind == 'particle_col'):
      if (not (0 <= col < n)):
        return
      idx = int(col)
    else:
      return

    if shift and (self.selected_kind == kind) and (self._selection_anchor is not None):
      lo = min(self._selection_anchor, idx)
      hi = max(self._selection_anchor, idx)
      rng = set(range(lo, hi + 1))
      new_idx = (set(self.selected_indices) | rng) if ctrl else rng
      new_anchor = self._selection_anchor
    elif ctrl and (self.selected_kind == kind):
      new_idx = set(self.selected_indices)
      if (idx in new_idx):
        new_idx.remove(idx)
        new_anchor = min(new_idx) if new_idx else None
      else:
        new_idx.add(idx)
        new_anchor = idx
    else:
      new_idx = {idx}
      new_anchor = idx

    self.selected_kind = kind if new_idx else None
    self.selected_indices = new_idx
    self._selection_anchor = new_anchor
    self.update()
    self.omega_win.handle_matrix_selection(self.selected_kind, self.selected_indices)


class OmegaWindow(QMainWindow):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.pos = False
    self._saved_size = None
    self._custom_spec = ''
    self._custom_error = None
    self._transition_sets = []
    self._selected_dens = None
    self._selected_root = None
    self._orb_id = None
    self.ct_data = None
    self.helpmess = None
    self.init_UI()

  def init_UI(self):
    self.setObjectName('PegamoidOmegaWindow')
    self.setWindowRole('omega')
    self.setWindowFlags((self.windowFlags() | Qt.Window | Qt.WindowMinMaxButtonsHint) & ~Qt.WindowContextHelpButtonHint)
    self.setWindowTitle(u'Pegamoid – Ω_AB Charge-Transfer Matrix')
    self.resize(680, 650)

    main_menu = self.menuBar()
    main_menu.setNativeMenuBar(False)
    self.fileMenu = MenuTT('&File', main_menu)
    self.exportCsvAction = QAction('Export &CSV...', self)
    self.exportCsvAction.setToolTip(u'Export Ω_AB matrix to CSV')
    self.screenshotAction = QAction('&Save PNG image...', self)
    self.screenshotAction.setShortcut(QKeySequence('Ctrl+P'))
    self.screenshotAction.setToolTip(u'Save Ω_AB plot as PNG')
    self.closeAction = QAction('&Close', self)
    self.closeAction.setShortcuts([QKeySequence('Shift+C'), QKeySequence(QKeySequence.Close)])
    self.closeAction.setToolTip(u'Close the Ω_AB charge-transfer matrix window')
    self.fileMenu.addAction(self.exportCsvAction)
    self.fileMenu.addAction(self.screenshotAction)
    self.fileMenu.addSeparator()
    self.fileMenu.addAction(self.closeAction)
    main_menu.addMenu(self.fileMenu)

    self.helpMenu = MenuTT('&Help', main_menu)
    self.helpAction = QAction(u'Ω_AB &Help', self)
    self.helpAction.setShortcut(QKeySequence(QKeySequence.HelpContents))
    self.helpAction.setToolTip(u'Show help and descriptor definitions for the Ω_AB matrix')
    self.widgetHelpAction = QAction("&What's This?", self)
    self.widgetHelpAction.setShortcuts([QKeySequence('Shift+F1'), QKeySequence('Ctrl+Shift+W')])
    self.widgetHelpAction.setToolTip('Show more help about a particular interface item')
    self.helpMenu.addAction(self.helpAction)
    self.helpMenu.addAction(self.widgetHelpAction)
    main_menu.addMenu(self.helpMenu)

    central = QWidget(self)
    self.setCentralWidget(central)
    main_layout = QVBoxLayout(central)
    main_layout.setContentsMargins(8, 6, 8, 4)
    main_layout.setSpacing(5)

    # Top row 1: [Set (only if >1)] [Root] <stretch> [Scale] [Palette]
    top_row = QHBoxLayout()
    top_row.setSpacing(6)

    self.setLabel = QLabel('Set:', self)
    self.setCombo = QComboBox(self)
    self.setCombo.setToolTip('Select transition set (Alt+PgUp / Alt+PgDown)')
    self.setCombo.setWhatsThis('Select which transition density set is analyzed when multiple transition sets are available.<br>Keys: <b>Alt+PgUp</b>, <b>Alt+PgDown</b>')
    self.setCombo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
    self.setLabel.hide()
    self.setCombo.hide()
    top_row.addWidget(self.setLabel)
    top_row.addWidget(self.setCombo)

    self.rootLabel = QLabel('Root:', self)
    self.rootCombo = QComboBox(self)
    self.rootCombo.setToolTip('Select transition (Shift+PgUp / Shift+PgDown)')
    self.rootCombo.setWhatsThis('Select which electronic transition (root pair or excited state) to display in the Ω_AB charge-transfer matrix.<br>Keys: <b>Shift+PgUp</b>, <b>Shift+PgDown</b>')
    self.rootCombo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
    top_row.addWidget(self.rootLabel)
    top_row.addWidget(self.rootCombo)

    top_row.addStretch(1)

    self.scaleCombo = QComboBox(self)
    self.scaleCombo.addItem(u'% of Ω', True)
    self.scaleCombo.addItem(u'Ω_AB', False)
    self.scaleCombo.setToolTip(u'Show % of Ω or raw Ω_AB weights')
    self.scaleCombo.setWhatsThis('Toggle whether matrix cells and marginal bars show normalized percentages (% of Ω) or raw Löwdin Ω_AB weights.')
    top_row.addWidget(self.scaleCombo)

    self.paletteCombo = QComboBox(self)
    for p_name in OMEGA_PALETTES:
      self.paletteCombo.addItem(p_name, p_name)
    self.paletteCombo.setToolTip('Color palette')
    self.paletteCombo.setWhatsThis('Select the color palette used to shade the Ω_AB heatmap cells and marginal population bars.')
    top_row.addWidget(self.paletteCombo)

    main_layout.addLayout(top_row)

    # Top row 2: [Group] [Fragments: customBox (only when Group == Custom)] <stretch> [Values]
    grp_row = QHBoxLayout()
    grp_row.setSpacing(6)
    grp_row.addWidget(QLabel('Group:', self))
    self.groupingCombo = QComboBox(self)
    self.groupingCombo.addItem('Atoms', 'atoms')
    self.groupingCombo.addItem('Heavy (+H)', 'heavy')
    self.groupingCombo.addItem('Elements', 'elements')
    self.groupingCombo.addItem('Custom', 'custom')
    self.groupingCombo.setToolTip('Atom or fragment grouping')
    self.groupingCombo.setWhatsThis('Choose how basis-bearing atoms are grouped into rows (hole A) and columns (particle B): individual atoms, heavy atoms with bonded hydrogens, chemical elements, or custom user-defined fragments.')
    grp_row.addWidget(self.groupingCombo)

    self.customRowWidget = QWidget(self)
    cust_row = QHBoxLayout(self.customRowWidget)
    cust_row.setContentsMargins(2, 0, 0, 0)
    cust_row.setSpacing(5)
    cust_row.addWidget(QLabel('Fragments:', self.customRowWidget))
    self.customBox = LineEditWithButton(self.customRowWidget)
    self.customBox.setButton(u'×')
    self.customBox.button.setToolTip('Clear custom fragments')
    self.customBox.button.setWhatsThis('Clear the custom fragment specification.')
    self.customBox.setMinimumWidth(70)
    self.customBox.setPlaceholderText('e.g. CO = C1, O2; H2 = H3, H4')
    self.customBox.setToolTip('Custom fragments (e.g. CO = C1, O2; H2 = H3, H4)')
    self.customBox.setWhatsThis('Semicolon-separated custom fragment definitions using 1-based indices, ranges, atom labels, or element symbols (e.g. <code>CO = C1, O2; H2 = H3, H4</code>). Any unassigned basis-bearing atoms are collected into <b>Rest</b>.')
    cust_row.addWidget(self.customBox, 1)
    self.customRowWidget.hide()
    grp_row.addWidget(self.customRowWidget, 1)

    self._grpStretch = QWidget(self)
    self._grpStretch.setMinimumWidth(0)
    grp_row.addWidget(self._grpStretch, 1)

    self.valuesBox = QCheckBox('Values:', self)
    self.valuesBox.setLayoutDirection(Qt.RightToLeft)
    self.valuesBox.setChecked(True)
    self.valuesBox.setToolTip('Show values inside cells')
    self.valuesBox.setWhatsThis('If checked, numeric Ω_AB weights (or % of Ω) are drawn inside the heatmap cells.')
    grp_row.addWidget(self.valuesBox)

    main_layout.addLayout(grp_row)

    # Summary descriptors banner (legend in Help window, wraps cleanly at narrow widths)
    desc_frame = QFrame(self)
    desc_frame.setFrameShape(QFrame.StyledPanel)
    desc_layout = QHBoxLayout(desc_frame)
    desc_layout.setContentsMargins(8, 4, 8, 4)
    self.summaryLabel = QLabel('', desc_frame)
    self.summaryLabel.setWordWrap(True)
    self.summaryLabel.setMinimumWidth(80)
    self.summaryLabel.setTextInteractionFlags(Qt.TextSelectableByMouse)
    self.summaryLabel.setWhatsThis('Summary charge-transfer and exciton descriptors for the selected transition (Ω, CT, net CT, PR_NTO, PR, COH, d(h→e), and d_exc). Press <b>F1</b> for definitions.')
    desc_layout.addWidget(self.summaryLabel)
    main_layout.addWidget(desc_frame)

    # Central interactive heatmap canvas
    self.canvas = OmegaCanvas(self, self)
    self.canvas.setWhatsThis('Interactive Ω_AB correlation matrix. Click a Hole row (or q_h bar) to preview the conditional particle density in 3D, or a Particle column (or q_p bar) to preview the conditional hole density. Use Ctrl+Click or Shift+Click to select multiple rows or columns; click empty space to return to unconditional density.')
    main_layout.addWidget(self.canvas, 1)

    # Dedicated eliding status line in the status bar so long messages never force window width
    self.selectionLabel = _ElidedLabel('Click a Hole row or Particle column to preview its 3D density (Ctrl/Shift+click for multiple).', self)
    self.selectionLabel.setTextInteractionFlags(Qt.TextSelectableByMouse)
    self.statusBar().addWidget(self.selectionLabel, 1)

    # Shortcuts matching MainWindow for stepping roots / sets
    self.prevRootShortcut = QShortcut(QKeySequence('Shift+PgUp'), self)
    self.prevRootShortcut.activated.connect(lambda: self._step_combo(self.rootCombo, -1))
    self.nextRootShortcut = QShortcut(QKeySequence('Shift+PgDown'), self)
    self.nextRootShortcut.activated.connect(lambda: self._step_combo(self.rootCombo, +1))
    self.prevSetShortcut = QShortcut(QKeySequence('Alt+PgUp'), self)
    self.prevSetShortcut.activated.connect(lambda: self._step_combo(self.setCombo, -1))
    self.nextSetShortcut = QShortcut(QKeySequence('Alt+PgDown'), self)
    self.nextSetShortcut.activated.connect(lambda: self._step_combo(self.setCombo, +1))

    set_tab_order([
      self.setCombo, self.rootCombo, self.scaleCombo, self.paletteCombo,
      self.groupingCombo, self.customBox, self.valuesBox,
    ])

    # Restore saved preferences
    p = self.parent()
    if (p is not None) and hasattr(p, 'settings'):
      sz = qt_to_qsize(p.settings.value('Omega/size'))
      if (sz is not None):
        self._saved_size = sz
        self.resize(sz)
      saved_grp = qt_to_py(p.settings.value('Omega/grouping', 'atoms'), str)
      idx_g = self.groupingCombo.findData(saved_grp)
      if (idx_g >= 0) and (saved_grp != 'custom'):
        self.groupingCombo.setCurrentIndex(idx_g)
      saved_norm = qt_to_bool(p.settings.value('Omega/normalized', 'true'))
      self.scaleCombo.setCurrentIndex(0 if saved_norm else 1)
      self.canvas.normalized = saved_norm
      saved_pal = qt_to_py(p.settings.value('Omega/palette', 'Blue'), str)
      idx_p = self.paletteCombo.findData(saved_pal)
      if (idx_p >= 0):
        self.paletteCombo.setCurrentIndex(idx_p)
        self.canvas.palette_name = saved_pal
      saved_vals = qt_to_bool(p.settings.value('Omega/show_values', 'true'))
      self.valuesBox.setChecked(saved_vals)
      self.canvas.show_values = saved_vals

    self.setCombo.currentIndexChanged.connect(self._on_set_combo_changed)
    self.rootCombo.currentIndexChanged.connect(self._on_root_combo_changed)
    self.groupingCombo.currentIndexChanged.connect(self._on_grouping_changed)
    self.customBox.editingFinished.connect(self._on_custom_edited)
    self.customBox.button.clicked.connect(self._on_custom_cleared)
    self.scaleCombo.currentIndexChanged.connect(self._on_scale_changed)
    self.paletteCombo.currentIndexChanged.connect(self._on_palette_changed)
    self.valuesBox.toggled.connect(self._on_values_toggled)
    self.exportCsvAction.triggered.connect(self.export_csv)
    self.screenshotAction.triggered.connect(self.save_png)
    self.closeAction.triggered.connect(self.close)
    self.helpAction.triggered.connect(self.show_help)
    self.widgetHelpAction.triggered.connect(QWhatsThis.enterWhatsThisMode)

  @staticmethod
  def _step_combo(combo, delta):
    if (not combo.isEnabled()) or (combo.count() <= 1):
      return
    nxt = combo.currentIndex() + int(delta)
    if (0 <= nxt < combo.count()):
      combo.setCurrentIndex(nxt)

  def show_help(self):
    if (self.helpmess is None):
      self.helpmess = ScrollMessageBox(
        self,
        title=u'Charge-transfer matrix (Ω_AB) help',
        html=_OMEGA_HELP_HTML,
        min_size=(340, 220),
        initial_size=(580, 560),
      )
    self.helpmess.show()
    self.helpmess.raise_()
    self.helpmess.activateWindow()

  def set_pos(self):
    if (not self.pos):
      p = self.parent()
      if (p is not None):
        avail = None
        try:
          ps = QApplication.primaryScreen()
          scr = ps.virtualSiblingAt(QCursor.pos()) if (ps is not None) else None
          if (scr is None):
            scr = ps
          if (scr is not None):
            avail = scr.availableGeometry()
        except Exception:
          avail = None
        pg = p.frameGeometry()
        tx = pg.right() + 12
        ty = pg.top()
        if (avail is not None) and avail.isValid():
          if (tx + self.width() > avail.right()):
            tx = max(avail.left(), avail.right() - self.width())
          ty = max(avail.top(), min(ty, avail.bottom() - self.height()))
        self.move(tx, ty)
      self.pos = True

  def save_window_settings(self):
    p = self.parent()
    if (p is None) or (not hasattr(p, 'settings')):
      return
    sz = self._saved_size if (self.isMinimized() or self.isMaximized()) else QSize(self.size())
    if (sz is not None) and sz.isValid():
      p.settings.setValue('Omega/size', sz)
    grp = self.current_grouping_mode()
    if (grp != 'custom'):
      p.settings.setValue('Omega/grouping', grp)
    p.settings.setValue('Omega/normalized', bool(self.canvas.normalized))
    p.settings.setValue('Omega/palette', str(self.canvas.palette_name))
    p.settings.setValue('Omega/show_values', bool(self.canvas.show_values))

  def resizeEvent(self, event):
    super().resizeEvent(event)
    if self.isVisible() and (not self.isMinimized()) and (not self.isMaximized()):
      self._saved_size = QSize(self.size())

  def closeEvent(self, event):
    self.save_window_settings()
    if (self.helpmess is not None):
      self.helpmess.close()
    p = self.parent()
    if (p is not None) and hasattr(p, 'omegaButton') and p.omegaButton.isChecked():
      p.omegaButton.blockSignals(True)
      p.omegaButton.setChecked(False)
      p.omegaButton.blockSignals(False)
    super().closeEvent(event)

  def hideEvent(self, event):
    p = self.parent()
    if (p is not None) and (not p.isMinimized()) and hasattr(p, 'omegaButton') and p.omegaButton.isChecked():
      p.omegaButton.blockSignals(True)
      p.omegaButton.setChecked(False)
      p.omegaButton.blockSignals(False)
    super().hideEvent(event)

  def current_grouping_mode(self):
    d = self.groupingCombo.currentData()
    return str(d) if (d is not None) else 'atoms'

  def _combo_item_data(self, combo, idx):
    if (idx < 0) or (idx >= combo.count()):
      return None
    d = combo.itemData(idx)
    try:
      return d.toPyObject()
    except AttributeError:
      return d

  def _populate_root_combo_for_set(self, set_name, target_root=None):
    roots_for_set = []
    for s_lbl, items in self._transition_sets:
      if (s_lbl == set_name):
        roots_for_set = items
        break
    self.rootCombo.blockSignals(True)
    self.rootCombo.clear()
    sel_idx = 0
    for idx_r, (r_key, r_lbl) in enumerate(roots_for_set):
      self.rootCombo.addItem(r_lbl, r_key)
      if (r_key == target_root):
        sel_idx = idx_r
    if roots_for_set:
      self.rootCombo.setCurrentIndex(sel_idx)
      self._selected_root = roots_for_set[sel_idx][0]
    else:
      self._selected_root = None
    self.rootCombo.setEnabled(len(roots_for_set) > 1)
    self.rootCombo.setSizeAdjustPolicy(QComboBox.AdjustToContentsOnFirstShow)
    self.rootCombo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
    self.rootCombo.blockSignals(False)

  def _refresh_transition_selectors(self):
    p = self.parent()
    orb = getattr(p, 'orbitals', None) if ((p is not None) and (not p.isGrid)) else None
    if (id(orb) != self._orb_id):
      self._orb_id = id(orb)
      self._selected_dens = None
      self._selected_root = None
    choices = list_transition_choices(orb) if (orb is not None) else []
    self._transition_sets = choices
    if (not choices):
      self.setCombo.blockSignals(True)
      self.setCombo.clear()
      self.setCombo.blockSignals(False)
      self.rootCombo.blockSignals(True)
      self.rootCombo.clear()
      self.rootCombo.blockSignals(False)
      self.setLabel.hide()
      self.setCombo.hide()
      self.rootCombo.setEnabled(False)
      self._selected_dens = None
      self._selected_root = None
      return False

    set_map = dict(choices)
    # Follow MainWindow whenever MainWindow is on one of the available transition / WFA NTO selections
    main_dens = getattr(p, 'dens', None)
    main_root = getattr(p, 'root', None)
    if (main_dens in set_map) and any((rk == main_root) for rk, _ in set_map[main_dens]):
      target_dens = main_dens
      target_root = main_root
    elif (self._selected_dens in set_map) and any((rk == self._selected_root) for rk, _ in set_map[self._selected_dens]):
      target_dens = self._selected_dens
      target_root = self._selected_root
    else:
      target_dens = choices[0][0]
      target_root = choices[0][1][0][0]

    multi_sets = (len(choices) > 1)
    self.setLabel.setVisible(multi_sets)
    self.setCombo.setVisible(multi_sets)
    self.setCombo.blockSignals(True)
    self.setCombo.clear()
    set_idx = 0
    for idx_s, (s_lbl, _) in enumerate(choices):
      self.setCombo.addItem(s_lbl, s_lbl)
      if (s_lbl == target_dens):
        set_idx = idx_s
    self.setCombo.setCurrentIndex(set_idx)
    self.setCombo.setEnabled(multi_sets)
    self.setCombo.blockSignals(False)

    self._selected_dens = choices[set_idx][0]
    self._populate_root_combo_for_set(self._selected_dens, target_root=target_root)
    return True

  def _on_set_combo_changed(self, idx):
    if (idx < 0):
      return
    new_set = str(self._combo_item_data(self.setCombo, idx) or '')
    if (not new_set):
      return
    prev_root_txt = self.rootCombo.currentText()
    self._selected_dens = new_set
    # Preserve matching root text (e.g. '1 → 2') when switching between Transition (SF) and Transition (SO)
    target_root = self._selected_root
    for s_lbl, items in self._transition_sets:
      if (s_lbl == new_set):
        for rk, rlbl in items:
          if (rlbl == prev_root_txt):
            target_root = rk
            break
        break
    self._populate_root_combo_for_set(new_set, target_root=target_root)
    self._apply_user_transition_change()

  def _on_root_combo_changed(self, idx):
    if (idx < 0):
      return
    self._selected_root = self._combo_item_data(self.rootCombo, idx)
    self._apply_user_transition_change()

  def _apply_user_transition_change(self):
    p = self.parent()
    if (
      (p is not None)
      and (not p.isGrid)
      and (p.orbitals is not None)
      and (not p.is_ao_view())
      and p.orbitals.is_transition_nto_mode()
      and (self._selected_dens is not None)
      and hasattr(p, 'select_transition_from_omega')
    ):
      p.select_transition_from_omega(self._selected_dens, self._selected_root)
    self._recompute_current_ct()

  def _set_custom_box_visual(self, err_msg):
    pal = QPalette(self.customBox.palette())
    if err_msg:
      pal.setColor(QPalette.Text, QColor('#b00020'))
      self.customBox.setToolTip('Fragment error: {0}'.format(err_msg))
    else:
      pal.setColor(QPalette.Text, self.style().standardPalette().color(QPalette.Text))
      self.customBox.setToolTip('Custom fragments (e.g. CO = C1, O2; H2 = H3, H4)')
    self.customBox.setPalette(pal)

  def _default_custom_template(self):
    p = self.parent()
    if (p is None) or p.isGrid or (p.orbitals is None) or (self._selected_dens is None):
      return ''
    try:
      ct_tmp = p.orbitals.compute_charge_transfer_for_selection(
        self._selected_dens, self._selected_root, fragments='heavy',
      )
      if (len(ct_tmp['fragments']) > 1):
        return '; '.join('{0} = {1}'.format(fd['label'], fd['spec']) for fd in ct_tmp['fragments'])
      ct_tmp = p.orbitals.compute_charge_transfer_for_selection(
        self._selected_dens, self._selected_root, fragments='atoms',
      )
      return '; '.join('{0} = {1}'.format(fd['label'], fd['spec']) for fd in ct_tmp['fragments'])
    except Exception:
      return ''

  def _on_grouping_changed(self, _idx=None):
    is_cust = (self.current_grouping_mode() == 'custom')
    self.customRowWidget.setVisible(is_cust)
    self._grpStretch.setVisible(not is_cust)
    if is_cust and (not str(self.customBox.text()).strip()):
      tmpl = self._default_custom_template()
      if tmpl:
        self.customBox.blockSignals(True)
        self.customBox.setText(tmpl)
        self.customBox.blockSignals(False)
        self._custom_spec = tmpl
    self._recompute_current_ct()

  def _on_custom_edited(self):
    self._custom_spec = str(self.customBox.text()).strip()
    self._recompute_current_ct()

  def _on_custom_cleared(self):
    self.customBox.setText('')
    self._custom_spec = ''
    self._set_custom_box_visual(None)
    if (self.current_grouping_mode() == 'custom'):
      self.groupingCombo.setCurrentIndex(0)

  def _on_scale_changed(self, _idx=None):
    self.canvas.normalized = bool(self.scaleCombo.currentData())
    self.canvas.update()

  def _on_palette_changed(self, _idx=None):
    self.canvas.palette_name = str(self.paletteCombo.currentData() or 'Blue')
    self.canvas.update()

  def _on_values_toggled(self, checked):
    self.canvas.show_values = bool(checked)
    self.canvas.update()

  def _transition_title(self):
    if (self._selected_dens is None):
      return ''
    rt_txt = self.rootCombo.currentText()
    return '{0} ({1})'.format(self._selected_dens, rt_txt) if rt_txt else str(self._selected_dens)

  def sync(self):
    if (not self._refresh_transition_selectors()):
      self.ct_data = None
      self.canvas.set_data(None)
      self.summaryLabel.setText('No paired hole/particle transition orbitals available.')
      self.exportCsvAction.setEnabled(False)
      self.screenshotAction.setEnabled(False)
      return
    self._recompute_current_ct()

  def _recompute_current_ct(self):
    p = self.parent()
    if (p is None) or p.isGrid or (p.orbitals is None) or (self._selected_dens is None):
      return

    mask = None
    same_as_main = (getattr(p, 'dens', None) == self._selected_dens) and (getattr(p, 'root', None) == self._selected_root)
    if same_as_main and (p.notes is not None) and (not all(n['density'] for n in p.notes)):
      raw_m = [bool(n['density']) for n in p.notes]
      list_pad(raw_m, len(p.orbitals.MO_a), True)
      mask = [i for j in zip(raw_m, raw_m) for i in j]

    grp = self.current_grouping_mode()
    frag_arg = grp
    if (grp == 'custom'):
      spec_txt = str(self.customBox.text()).strip()
      frag_arg = spec_txt if spec_txt else 'atoms'

    try:
      ct = p.orbitals.compute_charge_transfer_for_selection(
        self._selected_dens, self._selected_root, fragments=frag_arg, mask=mask,
      )
      self._custom_error = None
      if (grp == 'custom'):
        self._set_custom_box_visual(None)
    except ValueError as err:
      self._custom_error = str(err)
      if (grp == 'custom'):
        self._set_custom_box_visual(self._custom_error)
      if (self.ct_data is None):
        ct = p.orbitals.compute_charge_transfer_for_selection(
          self._selected_dens, self._selected_root, fragments='atoms', mask=mask,
        )
      else:
        return

    self.ct_data = ct
    tr_title = self._transition_title()
    self.setWindowTitle(
      u'Pegamoid – Ω_AB Matrix [{0}]'.format(tr_title)
      if tr_title else u'Pegamoid – Ω_AB Matrix'
    )
    self.summaryLabel.setText(_wrap_friendly_summary(format_ct_descriptors_summary(ct)))
    self.canvas.set_data(ct)
    self.sync_selection_from_main()
    self.exportCsvAction.setEnabled(True)
    self.screenshotAction.setEnabled(True)

  def _update_selection_label_for(self, kind, sel_idx, atoms_override=None):
    ct = self.ct_data
    if (ct is None) or (not sel_idx):
      return
    labels = ct['labels']
    frags = ct['fragments']
    sorted_idx = sorted(sel_idx)
    if (len(sorted_idx) <= 6):
      frag_lbls = ', '.join(labels[i] for i in sorted_idx)
    else:
      frag_lbls = ', '.join(labels[i] for i in sorted_idx[:6]) + ', ...'
    atom_set = set(atoms_override) if (atoms_override is not None) else {a for i in sorted_idx for a in frags[i]['atoms']}
    spec_txt = format_atom_selection(atom_set)
    if (kind == 'hole_row'):
      q_sum = sum(float(ct['hole_populations'][i]) for i in sorted_idx)
      pct_sum = 100.0 * sum(float(ct['hole_fractions'][i]) for i in sorted_idx)
      self.selectionLabel.setText(
        u'Hole {0} (atoms {1}): q_h = {2:.4f} ({3:.1f}%) → Particle density'.format(
          frag_lbls, spec_txt, q_sum, pct_sum,
        )
      )
    elif (kind == 'particle_col'):
      q_sum = sum(float(ct['particle_populations'][i]) for i in sorted_idx)
      pct_sum = 100.0 * sum(float(ct['particle_fractions'][i]) for i in sorted_idx)
      self.selectionLabel.setText(
        u'Particle {0} (atoms {1}): q_p = {2:.4f} ({3:.1f}%) → Hole density'.format(
          frag_lbls, spec_txt, q_sum, pct_sum,
        )
      )

  def sync_selection_from_main(self):
    p = self.parent()
    ct = self.ct_data
    if (p is None) or p.isGrid or (ct is None):
      self.canvas.set_selection(None, (), anchor=None)
      return
    same_as_main = (getattr(p, 'dens', None) == self._selected_dens) and (getattr(p, 'root', None) == self._selected_root)
    if (not same_as_main) or (not p.is_conditional_density_mode()):
      self.canvas.set_selection(None, (), anchor=None)
      self.selectionLabel.setText('Click a Hole row or Particle column to preview its 3D density (Ctrl/Shift+click for multiple).')
      return

    dt = p._orbital_item_text(p.orbital)
    if (dt == 'Particle density'):
      kind = 'hole_row'
      partner_lbl = 'hole'
    elif (dt == 'Hole density'):
      kind = 'particle_col'
      partner_lbl = 'particle'
    else:
      self.canvas.set_selection(None, (), anchor=None)
      return

    cond_atoms = set(getattr(p, '_cond_atoms', ()))
    if (not cond_atoms):
      self.canvas.set_selection(None, (), anchor=None)
      self.selectionLabel.setText(u'No {0} fragments selected → Unconditional {1}.'.format(partner_lbl, dt))
      return

    frags = ct['fragments']
    sel_idx = {
      i for i, fd in enumerate(frags)
      if fd['atoms'] and bool(set(fd['atoms']) & cond_atoms)
    }
    if (not sel_idx):
      self.canvas.set_selection(None, (), anchor=None)
      self.selectionLabel.setText('Click a Hole row or Particle column to preview its 3D density (Ctrl/Shift+click for multiple).')
      return

    cur_anchor = self.canvas._selection_anchor if ((self.canvas.selected_kind == kind) and (self.canvas._selection_anchor in sel_idx)) else min(sel_idx)
    self.canvas.set_selection(kind, sel_idx, anchor=cur_anchor)
    self._update_selection_label_for(kind, sel_idx, atoms_override=cond_atoms)

  def handle_matrix_selection(self, kind, sel_idx):
    ct = self.ct_data
    p = self.parent()
    if (ct is None) or (p is None):
      return
    frags = ct['fragments']
    sel_d = self._selected_dens
    sel_r = self._selected_root

    if (kind not in ('hole_row', 'particle_col')) or (not sel_idx):
      if p.is_conditional_density_mode():
        cur_dt = p._orbital_item_text(p.orbital)
        cond_kind = 'conditional_particle' if (cur_dt == 'Particle density') else 'conditional_hole'
        partner_lbl = 'hole' if (cur_dt == 'Particle density') else 'particle'
        self.selectionLabel.setText(u'No {0} fragments selected → Unconditional {1}.'.format(partner_lbl, cur_dt))
        p.preview_conditional_density(cond_kind, (), dens=sel_d, root=sel_r)
      else:
        self.selectionLabel.setText('Click a Hole row or Particle column to preview its 3D density (Ctrl/Shift+click for multiple).')
      return

    sorted_idx = sorted(sel_idx)
    atoms = sorted({int(a) for i in sorted_idx for a in frags[i]['atoms']})
    self._update_selection_label_for(kind, sel_idx, atoms_override=atoms)
    cond_kind = 'conditional_particle' if (kind == 'hole_row') else 'conditional_hole'
    p.preview_conditional_density(cond_kind, atoms, dens=sel_d, root=sel_r)

  def export_csv(self, filename=None):
    if (self.ct_data is None):
      return
    if (not isinstance(filename, str)) or (not filename):
      res = QFileDialog.getSaveFileName(self, u'Export Ω_AB matrix as CSV', '', 'CSV files (*.csv);;All files (*)')
      try:
        filename, _ = res
      except ValueError:
        filename = res
    if (not filename):
      return
    try:
      write_omega_csv(str(filename), self.ct_data, normalized=bool(self.canvas.normalized))
      p = self.parent()
      if (p is not None) and hasattr(p, 'setStatus'):
        p.setStatus('Saved {0}'.format(filename), force=True)
    except Exception as e:
      p = self.parent()
      if (p is not None) and hasattr(p, 'show_error'):
        p.show_error('Error writing CSV file {0}:\n{1}'.format(filename, e))

  def save_png(self, filename=None, width=920, height=820):
    if (self.ct_data is None):
      return
    if (not isinstance(filename, str)) or (not filename):
      res = QFileDialog.getSaveFileName(self, u'Save Ω_AB plot as PNG', '', 'PNG images (*.png);;All files (*)')
      try:
        filename, _ = res
      except ValueError:
        filename = res
    if (not filename):
      return
    p = self.parent()
    src_lbl = p._display_source_path() if ((p is not None) and hasattr(p, '_display_source_path')) else ''
    tr_lbl = self._transition_title()
    title_txt = u'{0} — {1}'.format(os.path.basename(src_lbl), tr_lbl) if (src_lbl and tr_lbl) else (tr_lbl or os.path.basename(src_lbl))
    sub_txt = format_ct_descriptors_summary(self.ct_data)
    img = self.canvas.render_to_qimage(width=int(width), height=int(height), title_text=title_txt, subtitle_text=sub_txt)
    if (not img.save(str(filename), 'PNG')):
      if (p is not None) and hasattr(p, 'show_error'):
        p.show_error('Error saving PNG file {0}'.format(filename))
      return
    if (p is not None) and hasattr(p, 'setStatus'):
      p.setStatus('Saved {0}'.format(filename), force=True)
