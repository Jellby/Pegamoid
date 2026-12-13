################################################################################
# Qt-free scene building and offscreen PNG rendering for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import numpy as np

from pegamoid.functions import def_background_color, qt_to_py, qt_to_bool, common_phase, classify_common_phase
from pegamoid.orbitals import angstrom
from pegamoid.vtk_tools import (
  vtk, numpy_support, AOIShader, vtkRenameArrayFilter, set_opacity_wrapper, make_image_contour_filter,
  vtkPeriodicGradientNormalsFilter, vtkComplexPhaseFilter, build_cyclic_phase_lut, build_phase_sign_lut,
  clone_translated_actors, build_periodic_intercell_bond_mappers, clone_intercell_bond_actors,
  check_vtk_opengl, format_opengl_error,
)

# Molecule representations (indices as in the GUI combo box)
MOLECULE_REPRESENTATIONS = {'balls': 0, 'sticks': 1, 'nuclei': 3, 'none': 4}
_MOLECULE_LABELS = {0: 'Balls&Sticks', 1: 'Sticks', 3: 'Nuclei', 4: 'None'}

COLOR_PRESETS = {
  'GBS': {
    'negcolor': (222/255, 119/255, 61/255), 'zerocolor': (172/255, 189/255, 208/255),
    'poscolor': (204/255, 222/255, 61/255), 'negicolor': (148/255, 92/255, 222/255),
    'posicolor': (61/255, 196/255, 180/255), 'specularcolor': (172/255, 189/255, 208/255),
  },
  'B&W': {
    'negcolor': (20/255, 20/255, 20/255), 'zerocolor': (128/255, 128/255, 128/255),
    'poscolor': (235/255, 235/255, 235/255), 'negicolor': (96/255, 118/255, 148/255),
    'posicolor': (168/255, 146/255, 118/255), 'specularcolor': (255/255, 255/255, 255/255),
  },
  'RGB': {
    'negcolor': (200/255, 60/255, 60/255), 'zerocolor': (60/255, 200/255, 60/255),
    'poscolor': (60/255, 120/255, 200/255), 'negicolor': (165/255, 60/255, 200/255),
    'posicolor': (60/255, 190/255, 75/255), 'specularcolor': (200/255, 200/255, 200/255),
  },
  'CMY': {
    'negcolor': (220/255, 0/255, 220/255), 'zerocolor': (0/255, 220/255, 220/255),
    'poscolor': (220/255, 220/255, 0/255), 'negicolor': (230/255, 75/255, 30/255),
    'posicolor': (0/255, 205/255, 180/255), 'specularcolor': (128/255, 220/255, 128/255),
  },
}

_FONT_PATHS_CACHE = None


# Locate the Droid fonts used for labels and panels (None where not found)
def resolve_fonts():
  global _FONT_PATHS_CACHE
  if (_FONT_PATHS_CACHE is not None):
    return _FONT_PATHS_CACHE

  def _first_existing(paths):
    for p in paths:
      if os.path.isfile(p):
        return p
    return None

  sans = _first_existing((
    '/usr/share/fonts/google-droid-sans-fonts/DroidSans.ttf',
    '/usr/share/fonts/truetype/droid/DroidSans.ttf',
    '/usr/share/fonts/droid/DroidSans.ttf',
  ))
  sans_bold = _first_existing((
    '/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf',
    '/usr/share/fonts/truetype/droid/DroidSans-Bold.ttf',
    '/usr/share/fonts/droid/DroidSans-Bold.ttf',
  ))
  mono = _first_existing((
    '/usr/share/fonts/google-droid-sans-mono-fonts/DroidSansMono.ttf',
    '/usr/share/fonts/truetype/droid/DroidSansMono.ttf',
    '/usr/share/fonts/droid/DroidSansMono.ttf',
  ))
  if (sans is None) or (sans_bold is None) or (mono is None):
    try:
      from ttfquery._scriptregistry import registry
      if (sans is None):
        try:
          sans = registry.fontFile('Droid Sans')
        except KeyError:
          pass
      if (sans_bold is None):
        try:
          sans_bold = registry.fontFile('Droid Sans Bold')
        except KeyError:
          pass
      if (mono is None):
        try:
          mono = registry.fontFile('Droid Sans Mono')
        except KeyError:
          pass
    except ImportError:
      pass
  _FONT_PATHS_CACHE = (sans, sans_bold, mono)
  return _FONT_PATHS_CACHE


def light_pos(elevation, azimuth):
  e = np.deg2rad(elevation)
  a = np.deg2rad(azimuth)
  return [np.cos(e)*np.sin(a), np.sin(e), np.cos(e)*np.cos(a)]


DEFAULT_LIGHTS = (
  (light_pos(45, 45), 1.0),
  (light_pos(-30, -60), 0.6),
  (light_pos(-30, 60), 0.5),
)


# Read-only access to the GUI settings (None if Qt is not available)
def _open_qsettings():
  for mod in ('qtpy.QtCore', 'PyQt6.QtCore', 'PyQt5.QtCore', 'PySide6.QtCore', 'PySide2.QtCore'):
    try:
      qtcore = __import__(mod, fromlist=['QSettings'])
      return qtcore.QSettings('Pegamoid', 'Pegamoid')
    except Exception:
      continue
  return None


class Appearance(object):
  """Visual parameters for rendering (colors, material, lights, molecule...).

  Attribute names match those of the GUI texture dock, so an ``Appearance``
  can be used wherever the GUI passes its texture settings.
  """

  def __init__(self, **kwargs):
    for k, v in COLOR_PRESETS['GBS'].items():
      setattr(self, k, tuple(v))
    self.ambient = 0.0
    self.diffuse = 0.7
    self.dpower = 1.0
    self.specular = 0.7
    self.power = 3.0
    self.shift = 0.0
    self.transparency = 0.0
    self.fresnel = 0.0
    self.interpolation = 1 # smooth
    self.representation = 2 # surface
    self.size = 1
    self.background_colors = dict(def_background_color)
    self.background_by_type = True
    self.lights = [(list(p), float(i)) for p, i in DEFAULT_LIGHTS]
    self.molecule = 0
    self.names = False
    self.opacity = 1.0
    self.nodes = False
    self.box = False
    self.antialias = False
    self.orthographic = False
    self.grid_points = 30
    self.backend = None
    self.threads = None
    for k, v in kwargs.items():
      if (not hasattr(self, k)):
        raise AttributeError('Unknown appearance parameter: {0}'.format(k))
      setattr(self, k, v)

  def copy(self, **kwargs):
    new = Appearance()
    new.__dict__.update({k: (dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)) for k, v in self.__dict__.items()})
    for k, v in kwargs.items():
      if (not hasattr(new, k)):
        raise AttributeError('Unknown appearance parameter: {0}'.format(k))
      setattr(new, k, v)
    return new

  def set_preset(self, name):
    for k, v in COLOR_PRESETS[name].items():
      setattr(self, k, tuple(v))

  def background(self, orb_type='?'):
    key = orb_type if (self.background_by_type and (orb_type in self.background_colors)) else '?'
    return tuple(self.background_colors[key])

  # Defaults updated with the settings saved by the GUI (never modified here)
  @classmethod
  def from_settings(cls):
    app = cls()
    s = _open_qsettings()
    if (s is None):
      return app

    def _val(key, default=None):
      try:
        return s.value(key, default)
      except Exception:
        return default

    def _tuple(key):
      v = qt_to_py(_val(key), str)
      if (v in (None, 'None', '')):
        return None
      try:
        return tuple(map(float, v.split()))
      except ValueError:
        return None

    try:
      mol = qt_to_py(_val('molecule_type', ''), str)
      for idx, lbl in _MOLECULE_LABELS.items():
        if (mol == lbl):
          app.molecule = idx
      app.names = qt_to_bool(_val('names', 'false'))
      app.opacity = qt_to_py(_val('opacity', '1.0'), float)
      app.nodes = qt_to_bool(_val('nodal_surface', 'false'))
      app.box = qt_to_bool(_val('box', 'false'))
      app.antialias = qt_to_bool(_val('antialiasing', 'false'))
      app.orthographic = qt_to_bool(_val('orthographic', 'false'))
      app.grid_points = qt_to_py(_val('grid_points', '30'), int)
      app.backend = qt_to_py(_val('compute_backend', 'auto'), str)
      app.threads = qt_to_py(_val('threads', ''), str) or None
      s.beginGroup('Texture')
      for key, dflt in (('ambient', '0.0'), ('diffuse', '0.7'), ('dpower', '1.0'), ('specular', '0.7'),
                        ('power', '3.0'), ('shift', '0.0'), ('transparency', '0.0'), ('fresnel', '0.0')):
        setattr(app, key, qt_to_py(_val(key, dflt), float))
      for key, items in (('interpolation', ('Flat', 'Smooth')), ('representation', ('Points', 'Wireframe', 'Surface'))):
        v = qt_to_py(_val(key, ''), str)
        if (v in items):
          setattr(app, key, items.index(v))
      app.size = qt_to_py(_val('size', 1), int)
      for key in ('negcolor', 'zerocolor', 'poscolor', 'negicolor', 'posicolor', 'specularcolor'):
        v = _tuple(key)
        if (v is not None):
          setattr(app, key, v)
      s.endGroup()
      for key, tp in (('bgcolor', '?'), ('bgFcolor', 'F'), ('bgIcolor', 'I'), ('bg1color', '1'), ('bg2color', '2'),
                      ('bg3color', '3'), ('bgScolor', 'S'), ('bgDcolor', 'D')):
        v = _tuple(key)
        if (v is not None):
          app.background_colors[tp] = v
      app.background_by_type = qt_to_bool(_val('bgtype', 'true'))
      for i in range(3):
        v = _tuple('light{0}'.format(i + 1))
        if (v is not None) and (len(v) >= 4):
          app.lights[i] = (list(v[0:3]), float(v[3]))
    except Exception:
      pass
    return app


#===============================================================================
# Builders shared by the GUI and the offscreen renderer

def make_lights(lights=DEFAULT_LIGHTS):
  out = []
  for pos, intensity in lights:
    light = vtk.vtkLight()
    light.SetColor(1.0, 1.0, 1.0)
    light.SetIntensity(float(intensity))
    light.SetPosition(*pos)
    light.SetLightTypeToCameraLight()
    out.append(light)
  return out


def set_renderer_lights(ren, lights):
  ren.AutomaticLightCreationOff()
  ren.RemoveAllLights()
  for light in lights:
    ren.AddLight(light)


def make_sign_lut(negcolor, zerocolor, poscolor, lut=None):
  if (lut is None):
    lut = vtk.vtkLookupTable()
  lut.SetNumberOfTableValues(3)
  lut.SetTableValue(0, *negcolor)
  lut.SetTableValue(1, *zerocolor)
  lut.SetTableValue(2, *poscolor)
  lut.SetTableRange(-np.finfo(float).eps, np.finfo(float).eps)
  lut.SetNanColor(1, 1, 1, 1)
  return lut


def make_phase_lut(texture, lut=None):
  if (lut is None):
    lut = vtk.vtkLookupTable()
    lut.SetNanColor(1, 1, 1, 1)
  build_cyclic_phase_lut(lut, texture.negcolor, texture.negicolor, texture.poscolor, texture.posicolor)
  lut.Modified()
  return lut


# Color stops (positions, RGB) for continuous surface coloring palettes
def esp_palette_stops(palette, texture=None, invert=False):
  if (palette == 'Rainbow'):
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    cols = np.array([
      [0.88, 0.08, 0.08],
      [0.95, 0.85, 0.10],
      [0.15, 0.80, 0.20],
      [0.10, 0.82, 0.90],
      [0.10, 0.20, 0.88],
    ], dtype=np.float64)
  elif (palette == 'Texture') and (texture is not None):
    stops = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    cols = np.array([list(texture.negcolor), list(texture.zerocolor), list(texture.poscolor)], dtype=np.float64)
  else:
    stops = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    cols = np.array([
      [0.80, 0.08, 0.10],
      [1.00, 1.00, 1.00],
      [0.08, 0.20, 0.82],
    ], dtype=np.float64)
  if invert:
    stops = (1.0 - stops)[::-1]
    cols = cols[::-1]
  return (stops, cols)


def fill_continuous_lut(lut, stops, cols, vmin, vmax, ts=None):
  if (ts is None):
    ts = np.linspace(0.0, 1.0, 256)
  r_ch = np.interp(ts, stops, cols[:, 0])
  g_ch = np.interp(ts, stops, cols[:, 1])
  b_ch = np.interp(ts, stops, cols[:, 2])
  lut.SetNumberOfTableValues(len(ts))
  for idx in range(len(ts)):
    lut.SetTableValue(idx, float(r_ch[idx]), float(g_ch[idx]), float(b_ch[idx]), 1.0)
  lut.SetTableRange(float(vmin), float(vmax))
  lut.Modified()
  return lut


# Molecule actors: (atoms+bonds actor, actor for centers without basis, inter-cell bond mappers)
def build_molecule_actors(centers, has_basis_list, pbc=None, lattice=None):
  r = np.array([c['Z'] for c in centers], dtype=np.float64)
  r = np.cbrt(r)
  r[r < 0.5] = 0.5
  mol = vtk.vtkMolecule()
  mol_nb = vtk.vtkMolecule()
  vtkr = vtk.vtkDoubleArray()
  vtkr.SetName('radii')
  vtkr_nb = vtk.vtkDoubleArray()
  vtkr_nb.SetName('radii')
  # Change coordinates to angstrom for setting bonds
  inv_ang = 1.0 / angstrom
  for i, (c, has_b) in enumerate(zip(centers, has_basis_list)):
    xyz = np.asarray(c['xyz'], dtype=np.float64)
    if (not has_b):
      mol_nb.AppendAtom(c['Z'], *xyz)
      vtkr_nb.InsertNextValue(0.1*r[i])
    else:
      mol.AppendAtom(c['Z'], *(xyz*inv_ang))
      vtkr.InsertNextValue(0.1*r[i])
  bp = vtk.vtkSimpleBondPerceiver()
  bp.SetInputData(mol)
  bp.Update()
  molb = vtk.vtkMolecule()
  molb.DeepCopy(bp.GetOutput())
  pt = vtk.vtkPeriodicTable()
  # Fix default bonds
  for i in range(molb.GetNumberOfBonds()):
    bond = molb.GetBond(i)
    Z1 = bond.GetBeginAtom().GetAtomicNumber()
    Z2 = bond.GetEndAtom().GetAtomicNumber()
    # Remove (hide) bonds with ghost and MM atoms
    if ((Z1 < 1) or (Z2 < 1)):
      molb.SetBondOrder(i, 0)
    # Fix missing radii being taken as 1e38 (use 1.6 instead)
    r1 = pt.GetCovalentRadius(Z1)
    r1 = 1.6 if (r1 > 10.0) else r1
    r2 = pt.GetCovalentRadius(Z2)
    r2 = 1.6 if (r2 > 10.0) else r2
    if (bond.GetLength() > r1+r2+bp.GetTolerance()):
      molb.SetBondOrder(i, 0)
  # Change coordinates back to bohr
  for i in range(molb.GetNumberOfAtoms()):
    xyz = np.array(molb.GetAtomPosition(i))*angstrom
    molb.SetAtomPosition(i, *xyz)
  molb.GetVertexData().AddArray(vtkr)
  mol_nb.GetVertexData().AddArray(vtkr_nb)
  mm = vtk.vtkMoleculeMapper()
  mm.SetInputData(molb)
  mm.SetRenderAtoms(True)
  mm.SetAtomicRadiusScaleFactor(0.3)
  mm.SetBondRadius(0.075)
  mm.SetAtomicRadiusTypeToVDWRadius()
  mm.SetRenderBonds(True)
  mm_nb = vtk.vtkMoleculeMapper()
  mm_nb.SetInputData(mol_nb)
  mm_nb.SetRenderAtoms(True)
  mm_nb.SetAtomicRadiusScaleFactor(0.3)
  mm_nb.SetRenderBonds(False)
  mol_actor = vtk.vtkActor()
  mol_actor.SetMapper(mm)
  mol_nb_actor = vtk.vtkActor()
  mol_nb_actor.SetMapper(mm_nb)
  set_opacity_wrapper(mol_nb_actor, 0.3)
  if (pbc is not None) and any(pbc) and (lattice is not None):
    interbond = build_periodic_intercell_bond_mappers(centers, has_basis_list, pbc, lattice, angstrom, bond_radius=0.075)
  else:
    interbond = []
  return (mol_actor, mol_nb_actor, interbond)


# Set atom/bond rendering of the molecule mappers for a representation index
def set_molecule_mappers(mol_actor, mol_nb_actor, rep):
  mm = mol_actor.GetMapper()
  mm_nb = mol_nb_actor.GetMapper()
  if (rep == 0):
    mm.SetAtomicRadiusTypeToVDWRadius()
    mm.SetAtomicRadiusScaleFactor(0.3)
    mm.SetRenderBonds(True)
    mm_nb.SetAtomicRadiusTypeToVDWRadius()
  elif (rep == 1):
    mm.SetAtomicRadiusTypeToUnitRadius()
    mm.SetAtomicRadiusScaleFactor(0.075)
    mm.SetRenderBonds(True)
    mm_nb.SetAtomicRadiusTypeToCustomArrayRadius()
  elif (rep == 3):
    mm.SetAtomicRadiusTypeToCustomArrayRadius()
    mm.SetRenderBonds(False)
    mm_nb.SetAtomicRadiusTypeToCustomArrayRadius()


class IsosurfacePipeline(object):
  """Isosurface of an image (in grid coordinates) transformed to world coordinates,
  with positive and negative parts split for correct normals, complex phase
  computation, and the nodal (zero) surface.
  """

  def __init__(self, image, transform):
    c = make_image_contour_filter()
    c.SetInputData(image)
    self.contour = c
    self.norm_filter = vtkPeriodicGradientNormalsFilter()
    self.norm_filter.SetInputConnection(c.GetOutputPort())
    t = vtk.vtkTransformPolyDataFilter()
    t.SetTransform(transform)
    t.SetInputConnection(self.norm_filter.GetOutputPort())
    # split positive and negative parts to get good normals
    pos = vtk.vtkClipPolyData()
    pos.SetInputConnection(t.GetOutputPort())
    neg = vtk.vtkClipPolyData()
    neg.InsideOutOn()
    neg.SetInputConnection(t.GetOutputPort())
    rvneg = vtk.vtkReverseSense()
    rvneg.SetInputConnection(neg.GetOutputPort())
    rvneg.ReverseCellsOn()
    rvneg.ReverseNormalsOn()
    fix_normals = vtkRenameArrayFilter()
    fix_normals.SetInputConnection(rvneg.GetOutputPort())
    fix_normals.SetIndex(1)
    fix_normals.SetName('Normals')
    tot = vtk.vtkAppendPolyData()
    tot.AddInputConnection(pos.GetOutputPort())
    tot.AddInputConnection(fix_normals.GetOutputPort())
    rv = vtk.vtkReverseSense()
    rv.SetInputConnection(tot.GetOutputPort())
    rv.SetReverseCells(transform.GetMatrix().Determinant() < 0)
    self.phase_filter = vtkComplexPhaseFilter()
    self.phase_filter.SetInputConnection(rv.GetOutputPort())
    self.output_port = self.phase_filter.GetOutputPort()
    # nodal surface
    cn = make_image_contour_filter()
    cn.SetInputData(image)
    cn.SetNumberOfContours(1)
    cn.SetValue(0, 0.0)
    self.nodes_norm_filter = vtkPeriodicGradientNormalsFilter()
    self.nodes_norm_filter.SetInputConnection(cn.GetOutputPort())
    tn = vtk.vtkTransformPolyDataFilter()
    tn.SetTransform(transform)
    tn.SetInputConnection(self.nodes_norm_filter.GetOutputPort())
    rvn = vtk.vtkReverseSense()
    rvn.SetInputConnection(tn.GetOutputPort())
    rvn.SetReverseCells(transform.GetMatrix().Determinant() < 0)
    # Keep references to the last filters, output ports do not own their producers
    self.nodes_filter = rvn
    self.nodes_port = rvn.GetOutputPort()

  def configure_periodic(self, image, pbc=(False, False, False), unique_shape=None):
    self.norm_filter.configure(image, pbc, unique_shape)
    self.nodes_norm_filter.configure(image, pbc, unique_shape)

  def set_values(self, values):
    self.contour.SetNumberOfContours(len(values))
    for i, v in enumerate(values):
      self.contour.SetValue(i, float(v))


# Surface actor with the Pegamoid material; `texture` provides the material
# attributes (GUI texture dock or Appearance)
def make_surface_actor(input_port, texture, lut, opacity=1.0):
  actor = vtk.vtkActor()
  sh = AOIShader(texture=texture)
  if isinstance(sh, vtk.vtkOpenGLPolyDataMapper):
    m = sh
  else:
    m = vtk.vtkOpenGLPolyDataMapper()
    actor.SetShaderProperty(sh)
  m.AddObserver(vtk.vtkCommand.UpdateShaderEvent, sh.update_shader)
  m.SetInputConnection(input_port)
  m.UseLookupTableScalarRangeOn()
  m.SetLookupTable(lut)
  actor.SetMapper(m)
  apply_surface_material(actor, texture, opacity)
  return actor


def apply_surface_material(actor, texture, opacity=None):
  prop = actor.GetProperty()
  prop.SetColor(texture.zerocolor)
  if (opacity is not None):
    set_opacity_wrapper(actor, opacity)
  prop.SetAmbient(texture.ambient)
  prop.SetDiffuse(texture.diffuse)
  prop.SetSpecular(texture.specular)
  prop.SetSpecularPower(texture.power)
  prop.SetSpecularColor(texture.specularcolor)
  prop.SetInterpolation(texture.interpolation)
  prop.SetRepresentation(texture.representation)
  prop.SetLineWidth(texture.size)
  prop.SetPointSize(texture.size)


def make_nodes_actor(input_port):
  mn = vtk.vtkPolyDataMapper()
  mn.SetInputConnection(input_port)
  mn.ScalarVisibilityOff()
  nodes = vtk.vtkActor()
  nodes.SetMapper(mn)
  nodes.GetProperty().SetColor(1, 1, 1)
  set_opacity_wrapper(nodes, 0.5)
  return nodes


def make_labels_actor(points, labels, bold_font=None):
  pts = vtk.vtkPoints()
  vtkl = vtk.vtkStringArray()
  vtkl.SetName('labels')
  for p, lbl in zip(points, labels):
    pts.InsertNextPoint(*p)
    vtkl.InsertNextValue(str(lbl))
  pd = vtk.vtkPolyData()
  pd.SetPoints(pts)
  pd.GetPointData().AddArray(vtkl)
  l = vtk.vtkLabeledDataMapper()
  l.SetInputData(pd)
  l.SetLabelModeToLabelFieldData()
  l.SetFieldDataName('labels')
  tp = l.GetLabelTextProperty()
  tp.SetColor(0, 0, 0)
  if (bold_font is not None):
    tp.SetFontFamily(vtk.VTK_FONT_FILE)
    tp.SetFontFile(bold_font)
  else:
    tp.ItalicOff()
    tp.BoldOn()
  tp.ShadowOn()
  tp.SetJustificationToCentered()
  tp.SetVerticalJustificationToCentered()
  actor = vtk.vtkActor2D()
  actor.SetMapper(l)
  return actor


def make_panel_actor(text, mono_font=None, scale=1.0):
  panel = vtk.vtkTextActor()
  tp = panel.GetTextProperty()
  if (mono_font is not None):
    tp.SetFontFamily(vtk.VTK_FONT_FILE)
    tp.SetFontFile(mono_font)
  tp.SetFontSize(max(6, int(round(12 * scale))))
  tp.SetLineSpacing(1.2)
  tp.SetBackgroundOpacity(0.1)
  panel.SetPosition(int(round(5 * scale)), int(round(5 * scale)))
  panel.SetInput(text)
  return panel


#===============================================================================
# Offscreen rendering

# Render window for offscreen use; without a display server prefer EGL directly
# (avoids a failed X connection attempt) when VTK supports it
def _offscreen_render_window():
  env_key = 'VTK_DEFAULT_OPENGL_WINDOW'
  if (not os.environ.get('DISPLAY')) and (not os.environ.get('WAYLAND_DISPLAY')) and (env_key not in os.environ):
    os.environ[env_key] = 'vtkEGLRenderWindow'
    try:
      rw = vtk.vtkRenderWindow()
    finally:
      os.environ.pop(env_key, None)
    if (rw.GetClassName() != 'vtkEGLRenderWindow'):
      rw = vtk.vtkRenderWindow()
  else:
    rw = vtk.vtkRenderWindow()
  ok, reason = check_vtk_opengl(rw, require_window=False)
  if (not ok):
    raise RuntimeError(format_opengl_error(reason, interactive=False))
  return rw


_VIEWS = {
  'z': ((0, 0, 1), (0, 1, 0)), '-z': ((0, 0, -1), (0, 1, 0)),
  'x': ((1, 0, 0), (0, 0, 1)), '-x': ((-1, 0, 0), (0, 0, 1)),
  'y': ((0, 1, 0), (0, 0, 1)), '-y': ((0, -1, 0), (0, 0, 1)),
}


def _image_from_grid(values_3d, grid):
  lims0, spacing, m = grid.vtk_geometry_info()
  img = vtk.vtkImageData()
  img.SetOrigin(*lims0)
  img.SetSpacing(*spacing)
  img.SetDimensions(*grid.shape)
  tr = vtk.vtkTransform()
  tr.SetMatrix(np.asarray(m, dtype=np.float64).flatten().tolist())
  return (img, tr)


def _set_scalars(img, flat, name='Values'):
  arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(flat, dtype=np.float64), deep=1, array_type=vtk.VTK_DOUBLE)
  arr.SetName(name)
  img.GetPointData().SetScalars(arr)
  return arr


# Trilinear interpolation of a volume on `grid` at world points (NaN outside)
def interpolate_volume(values_3d, grid, pts, pbc=(False, False, False)):
  vals = np.asarray(values_3d, dtype=np.float64)
  inv = np.linalg.inv(grid.axes)
  f = np.dot(np.asarray(pts, dtype=np.float64) - grid.origin[np.newaxis, :], inv.T)
  shape = np.array(vals.shape)
  out = np.zeros(len(f))
  valid = np.ones(len(f), dtype=bool)
  i0 = np.zeros((len(f), 3), dtype=np.int64)
  t = np.zeros((len(f), 3))
  for d in range(3):
    n = shape[d]
    x = f[:, d]
    if pbc[d]:
      x = np.mod(x, n - 1) if (n > 1) else np.zeros_like(x)
    else:
      valid &= (x >= -1e-9) & (x <= n - 1 + 1e-9)
      x = np.clip(x, 0, n - 1)
    i = np.minimum(np.floor(x).astype(np.int64), max(n - 2, 0))
    i0[:, d] = i
    t[:, d] = x - i
  for dx in (0, 1):
    for dy in (0, 1):
      for dz in (0, 1):
        w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
        ii = np.minimum(i0[:, 0] + dx, shape[0] - 1)
        jj = np.minimum(i0[:, 1] + dy, shape[1] - 1)
        kk = np.minimum(i0[:, 2] + dz, shape[2] - 1)
        out += w * vals[ii, jj, kk]
  out[~valid] = np.nan
  return out


# Combine renders on white and black backgrounds into an RGBA image with transparency
def transparent_image(white_background, black_background):
  wdata = numpy_support.vtk_to_numpy(white_background.GetPointData().GetScalars()).astype(float)
  bdata = numpy_support.vtk_to_numpy(black_background.GetPointData().GetScalars()).astype(float)
  if (bdata.shape[1] == 3):
    output = np.hstack((bdata, np.ones((bdata.shape[0], 1))))
  else:
    output = np.array(bdata, copy=True)
  alpha = 255 - (wdata[:,0:3].max(1) - bdata[:,0:3].max(1))
  mask = alpha > 0
  output[:,0:3] *= 255/np.where(mask[:,np.newaxis], alpha[:,np.newaxis], 255)
  output[:,3] = alpha
  oi = vtk.vtkImageData()
  oi.CopyStructure(black_background)
  oi.GetPointData().SetScalars(numpy_support.numpy_to_vtk(output, 1, vtk.VTK_UNSIGNED_CHAR))
  return oi


def render_scene(values, grid, centers, filename, isovalue=0.05, sign='both', signed=True, component='auto',
                 appearance=None, size=(800, 600), transparent=False, view='z', rotate=None, zoom=1.0,
                 molecule=None, names=None, box=None, nodes=None, opacity=None, color_by=None,
                 color_range=None, palette='Red-White-Blue', invert_palette=False, cells=(1, 1, 1),
                 pbc=(False, False, False), lattice=None, unique_shape=None, orb_type='?', panel=None,
                 has_basis=None):
  """Render an isosurface of `values` (3D array on `grid`) with the molecule to a PNG file.

  See :func:`pegamoid.api.render_png` for the meaning of the parameters.
  """
  app = appearance if (appearance is not None) else Appearance()
  fonts = resolve_fonts()
  vol = np.asarray(values)
  if (vol.shape != tuple(grid.shape)):
    vol = np.reshape(vol, grid.shape, order='F')
  flat = vol.ravel(order='F')
  img, tr = _image_from_grid(vol, grid)

  # Scalars and coloring mode
  is_cplx = bool(np.iscomplexobj(flat) and np.any(np.abs(flat.imag) > np.finfo(float).eps))
  theta = None
  comp = 'real'
  if is_cplx:
    comp = str(component or 'auto').lower()
    if (comp in ('auto', 'abs', 'abs_phase', 'phase')):
      theta = common_phase(flat) if (comp == 'auto') else None
      comp = classify_common_phase(theta) or 'abs_phase'
    if (comp == 'abs_phase'):
      _set_scalars(img, np.abs(flat))
      re_im = np.empty((flat.size, 2), dtype=np.float32)
      re_im[:, 0] = flat.real
      re_im[:, 1] = flat.imag
      ri = numpy_support.numpy_to_vtk(re_im, deep=1, array_type=vtk.VTK_FLOAT)
      ri.SetName('ComplexReIm')
      img.GetPointData().AddArray(ri)
    elif (comp == 'rot'):
      _set_scalars(img, flat.real * np.cos(theta) + flat.imag * np.sin(theta))
    elif (comp == 'im'):
      _set_scalars(img, flat.imag)
    else:
      comp = 're'
      _set_scalars(img, flat.real)
  else:
    _set_scalars(img, np.real(flat))

  ren = vtk.vtkRenderer()
  ren.UseDepthPeelingOn()
  ren.SetMaximumNumberOfPeels(20)
  set_renderer_lights(ren, make_lights(app.lights))
  ren.SetBackground(*app.background(orb_type))
  ren.SetUseFXAA(bool(app.antialias))

  pipe = IsosurfacePipeline(img, tr)
  pipe.configure_periodic(img, pbc, unique_shape)
  if (not signed) or (comp == 'abs_phase'):
    vals = [isovalue]
  else:
    sign = str(sign)
    vals = []
    if (sign in ('both', '+', 'pos', '+-', '+&-')):
      vals.append(isovalue)
    if (sign in ('both', '-', 'neg', '+-', '+&-')):
      vals.append(-isovalue)
  pipe.set_values(vals)

  if (comp == 'abs_phase'):
    lut = make_phase_lut(app)
  elif (comp == 'rot'):
    lut = build_phase_sign_lut(vtk.vtkLookupTable(), make_phase_lut(app), theta, app.zerocolor)
  elif (comp == 'im'):
    lut = make_sign_lut(app.negicolor, app.zerocolor, app.posicolor)
  else:
    lut = make_sign_lut(app.negcolor, app.zerocolor, app.poscolor)
  op = app.opacity if (opacity is None) else float(opacity)
  surf = make_surface_actor(pipe.output_port, app, lut, op)
  m = surf.GetMapper()
  m.InterpolateScalarsBeforeMappingOff()
  if (comp == 'abs_phase'):
    m.SetScalarModeToUsePointFieldData()
    m.SelectColorArray('Phase')
  else:
    m.SetScalarModeToDefault()
  m.SetScalarVisibility(bool(signed))

  bar = None
  if (color_by is not None):
    cvals, cgrid, cpbc = color_by
    pipe.phase_filter.Update()
    poly = vtk.vtkPolyData()
    poly.DeepCopy(pipe.phase_filter.GetOutput())
    pts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()) if (poly.GetNumberOfPoints() > 0) else np.zeros((0, 3))
    esp = interpolate_volume(cvals, cgrid, pts, pbc=cpbc)
    arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(esp), deep=1, array_type=vtk.VTK_DOUBLE)
    arr.SetName('ESP')
    poly.GetPointData().AddArray(arr)
    finite = esp[np.isfinite(esp)]
    if (color_range is None):
      vlim = float(np.max(np.abs(finite))) if finite.size else 0.05
      vlim = vlim if (vlim > 1e-12) else 1e-6
      vmin, vmax = (-vlim, vlim)
    else:
      vmin, vmax = (float(color_range[0]), float(color_range[1]))
    stops, cols = esp_palette_stops(palette, app, invert_palette)
    elut = fill_continuous_lut(vtk.vtkLookupTable(), stops, cols, vmin, vmax)
    elut.SetNanColor(0.5, 0.5, 0.5, 1.0)
    m.SetInputData(poly)
    m.SetLookupTable(elut)
    m.UseLookupTableScalarRangeOn()
    m.SetScalarModeToUsePointFieldData()
    m.SelectColorArray('ESP')
    m.InterpolateScalarsBeforeMappingOn()
    m.SetScalarVisibility(True)

  t_vecs = []
  if any(pbc) and (lattice is not None):
    counts = tuple(max(1, int(c)) if pbc[d] else 1 for d, c in enumerate(cells))
    L = np.asarray(lattice, dtype=np.float64)
    for ia in range(counts[0]):
      for ib in range(counts[1]):
        for ic in range(counts[2]):
          if (ia, ib, ic) != (0, 0, 0):
            t_vecs.append(ia * L[:, 0] + ib * L[:, 1] + ic * L[:, 2])
  else:
    counts = (1, 1, 1)

  ren.AddActor(surf)
  for act in clone_translated_actors(surf, t_vecs):
    ren.AddActor(act)
  if (nodes if (nodes is not None) else app.nodes) and signed and (comp != 'abs_phase'):
    nd = make_nodes_actor(pipe.nodes_port)
    ren.AddActor(nd)
    for act in clone_translated_actors(nd, t_vecs):
      ren.AddActor(act)

  # Molecule
  rep = app.molecule if (molecule is None) else molecule
  if isinstance(rep, str):
    rep = MOLECULE_REPRESENTATIONS[rep]
  if has_basis is None:
    has_basis = [True] * len(centers)
  if centers and (rep != 4):
    mol, mol_nb, interbond = build_molecule_actors(centers, has_basis, pbc=pbc, lattice=lattice)
    set_molecule_mappers(mol, mol_nb, rep)
    for act in [mol, mol_nb]:
      ren.AddActor(act)
      for cl in clone_translated_actors(act, t_vecs):
        ren.AddActor(cl)
    if (rep in (0, 1)) and interbond:
      for act in clone_intercell_bond_actors(interbond, counts, pbc, lattice, base_property=mol.GetProperty(), visible=True):
        ren.AddActor(act)
  if (names if (names is not None) else app.names) and centers:
    pts = []
    lbls = []
    for v in [np.zeros(3)] + list(t_vecs):
      for c in centers:
        pts.append(np.asarray(c['xyz']) + v)
        lbls.append(c['name'])
    ren.AddActor2D(make_labels_actor(pts, lbls, fonts[1]))
  if (box if (box is not None) else app.box):
    o = vtk.vtkImageDataOutlineFilter() if hasattr(vtk, 'vtkImageDataOutlineFilter') else vtk.vtkOutlineFilter()
    o.SetInputData(img)
    to = vtk.vtkTransformPolyDataFilter()
    to.SetTransform(tr)
    to.SetInputConnection(o.GetOutputPort())
    bm = vtk.vtkPolyDataMapper()
    bm.SetInputConnection(to.GetOutputPort())
    ba = vtk.vtkActor()
    ba.SetMapper(bm)
    ba.GetProperty().SetColor(1, 1, 1)
    set_opacity_wrapper(ba, 0.5)
    ren.AddActor(ba)

  width, height = int(size[0]), int(size[1])
  scale = min(width, height) / 600.0
  if panel:
    ren.AddActor2D(make_panel_actor(panel, fonts[2], scale=scale))

  # Camera
  cam = ren.GetActiveCamera()
  direction, up = _VIEWS.get(str(view), _VIEWS['z'])
  cam.SetFocalPoint(0, 0, 0)
  cam.SetPosition(*direction)
  cam.SetViewUp(*up)
  ren.ResetCamera()
  if rotate:
    cam.Azimuth(float(rotate[0]))
    cam.Elevation(float(rotate[1]))
    cam.OrthogonalizeViewUp()
    ren.ResetCamera()
  if app.orthographic:
    cam.ParallelProjectionOn()
    ren.ResetCamera()
  if (zoom is not None) and (float(zoom) != 1.0):
    cam.Zoom(float(zoom))

  rw = _offscreen_render_window()
  rw.SetOffScreenRendering(1)
  rw.SetAlphaBitPlanes(1)
  rw.SetMultiSamples(0)
  rw.SetSize(width, height)
  rw.AddRenderer(ren)
  ren.ResetCameraClippingRange()

  def _grab():
    rw.Render()
    w = vtk.vtkWindowToImageFilter()
    w.SetInput(rw)
    w.SetInputBufferTypeToRGB()
    w.ReadFrontBufferOff()
    w.Update()
    out = vtk.vtkImageData()
    out.DeepCopy(w.GetOutput())
    return out

  if transparent:
    c = ren.GetBackground()
    ren.SetBackground(0, 0, 0)
    black = _grab()
    ren.SetBackground(1, 1, 1)
    white = _grab()
    ren.SetBackground(c)
    image = transparent_image(white, black)
  else:
    image = _grab()
  writer = vtk.vtkPNGWriter()
  writer.SetFileName(str(filename))
  writer.SetCompressionLevel(9)
  writer.SetInputData(image)
  writer.Write()
  rw.Finalize()
  return filename
