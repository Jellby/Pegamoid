################################################################################
# Qt-free scene building and offscreen PNG rendering for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

from collections import OrderedDict
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import numpy as np

from pegamoid.functions import def_background_color, qt_to_py, qt_to_bool, common_phase, classify_common_phase
from pegamoid.orbitals import angstrom, OMEGA_PALETTES, omega_palette_rgb, format_ct_summary
from pegamoid.vtk_tools import (
  vtk, numpy_support, AOIShader, aoi_shader_supported, sync_aoi_shader,
  attach_volume_lighting_shader, sync_volume_shader_uniforms, set_volume_refract_active,
  SceneBackgroundCapture, SceneRefractionController,
  REP_POINTS, REP_WIREFRAME, REP_SURFACE, REP_VOLUME,
  VOL_INTERP_LINEAR, VOL_INTERP_CUBIC, VOL_INTERP_NONE,
  vtkRenameArrayFilter, set_opacity_wrapper, make_image_contour_filter,
  vtkPeriodicGradientNormalsFilter, vtkComplexPhaseFilter,
  eval_cyclic_phase_rgb, build_cyclic_phase_lut, build_phase_sign_lut,
  clone_translated_actors, build_periodic_intercell_bond_mappers, clone_intercell_bond_actors,
  check_vtk_opengl, format_opengl_error, gui_opengl_in_use,
)

# Molecule representations (indices as in the GUI combo box)
MOLECULE_REPRESENTATIONS = {'balls': 0, 'sticks': 1, 'qtaim': 2, 'nuclei': 3, 'none': 4}
_MOLECULE_LABELS = {0: 'Balls&Sticks', 1: 'Sticks', 2: 'QTAIM', 3: 'Nuclei', 4: 'None'}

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

VOLUME_PRESETS = {
  'cloud': {
    'vol_ambient': 1.00, 'vol_diffuse': 0.00, 'vol_specular': 0.00, 'vol_power': 10.0,
    'vol_transparency': 0.55, 'vol_fuzziness': 0.65, 'vol_grad_opacity': 0.00, 'vol_unit_dist': 1.20,
    'refraction': 0.00, 'blur': 0.35,
  },
  'soft': {
    'vol_ambient': 0.40, 'vol_diffuse': 0.65, 'vol_specular': 0.15, 'vol_power': 15.0,
    'vol_transparency': 0.45, 'vol_fuzziness': 0.50, 'vol_grad_opacity': 0.10, 'vol_unit_dist': 1.00,
    'refraction': 0.25, 'blur': 0.20,
  },
  'shaded': {
    'vol_ambient': 0.30, 'vol_diffuse': 0.75, 'vol_specular': 0.25, 'vol_power': 25.0,
    'vol_transparency': 0.25, 'vol_fuzziness': 0.30, 'vol_grad_opacity': 0.15, 'vol_unit_dist': 0.80,
    'refraction': 0.00, 'blur': 0.00,
  },
  'solid': {
    'vol_ambient': 0.20, 'vol_diffuse': 0.80, 'vol_specular': 0.50, 'vol_power': 40.0,
    'vol_transparency': 0.05, 'vol_fuzziness': 0.10, 'vol_grad_opacity': 0.20, 'vol_unit_dist': 0.50,
    'refraction': 0.00, 'blur': 0.00,
  },
}

_FONT_PATHS_CACHE = None


# Locate Unicode TrueType fonts used for labels, legends, and panels (None where not found).
# Prefer DejaVu Sans / DejaVu Sans Mono (complete Greek, subscript, math, and arrow coverage
# with matching '+' and '−' glyph widths) before falling back to FreeFont or legacy Droid fonts.
def _mpl_ttf_dir():
  try:
    spec = importlib.util.find_spec('matplotlib')
    if (spec is not None) and spec.submodule_search_locations:
      d = os.path.join(list(spec.submodule_search_locations)[0], 'mpl-data', 'fonts', 'ttf')
      if os.path.isdir(d):
        return d
  except Exception:
    pass
  return None


def _fc_match_ttf(pattern):
  fc = shutil.which('fc-match')
  if (not fc):
    return None
  try:
    out = subprocess.check_output([fc, '-f', '%{file}', pattern], stderr=subprocess.DEVNULL, timeout=1.5)
    p = out.decode('utf-8', errors='ignore').strip()
    if p and p.lower().endswith('.ttf') and os.path.isfile(p):
      return p
  except Exception:
    pass
  return None


def resolve_fonts():
  global _FONT_PATHS_CACHE
  if (_FONT_PATHS_CACHE is not None):
    return _FONT_PATHS_CACHE

  def _first_existing(paths):
    for p in paths:
      if p and os.path.isfile(p):
        return p
    return None

  mpl_dir = _mpl_ttf_dir()
  win_dir = os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts')

  sans_candidates = [
    '/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/TTF/DejaVuSans.ttf',
    '/usr/share/fonts/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/DejaVuSans.ttf',
    os.path.join(sys.prefix, 'fonts', 'DejaVuSans.ttf'),
    os.path.join(sys.prefix, 'share', 'fonts', 'DejaVuSans.ttf'),
    os.path.join(sys.prefix, 'share', 'fonts', 'truetype', 'dejavu', 'DejaVuSans.ttf'),
    os.path.join(mpl_dir, 'DejaVuSans.ttf') if mpl_dir else None,
    '/usr/share/fonts/dejavu-lgc-sans-fonts/DejaVuLGCSans.ttf',
    '/usr/share/fonts/gnu-free/FreeSans.ttf',
    '/usr/share/fonts/truetype/freefont/FreeSans.ttf',
    os.path.join(win_dir, 'segoeui.ttf'),
    os.path.join(win_dir, 'arial.ttf'),
    '/Library/Fonts/Arial Unicode.ttf',
    '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
    '/System/Library/Fonts/Supplemental/Arial.ttf',
    '/usr/share/fonts/google-droid-sans-fonts/DroidSans.ttf',
    '/usr/share/fonts/truetype/droid/DroidSans.ttf',
    '/usr/share/fonts/droid/DroidSans.ttf',
  ]
  bold_candidates = [
    '/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/TTF/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/truetype/DejaVuSans-Bold.ttf',
    os.path.join(sys.prefix, 'fonts', 'DejaVuSans-Bold.ttf'),
    os.path.join(sys.prefix, 'share', 'fonts', 'DejaVuSans-Bold.ttf'),
    os.path.join(sys.prefix, 'share', 'fonts', 'truetype', 'dejavu', 'DejaVuSans-Bold.ttf'),
    os.path.join(mpl_dir, 'DejaVuSans-Bold.ttf') if mpl_dir else None,
    '/usr/share/fonts/dejavu-lgc-sans-fonts/DejaVuLGCSans-Bold.ttf',
    '/usr/share/fonts/gnu-free/FreeSansBold.ttf',
    '/usr/share/fonts/truetype/freefont/FreeSansBold.ttf',
    os.path.join(win_dir, 'segoeuib.ttf'),
    os.path.join(win_dir, 'arialbd.ttf'),
    '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
    '/Library/Fonts/Arial Unicode.ttf',
    '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
    '/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf',
    '/usr/share/fonts/truetype/droid/DroidSans-Bold.ttf',
    '/usr/share/fonts/droid/DroidSans-Bold.ttf',
  ]
  mono_candidates = [
    '/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
    '/usr/share/fonts/TTF/DejaVuSansMono.ttf',
    '/usr/share/fonts/dejavu/DejaVuSansMono.ttf',
    '/usr/share/fonts/truetype/DejaVuSansMono.ttf',
    os.path.join(sys.prefix, 'fonts', 'DejaVuSansMono.ttf'),
    os.path.join(sys.prefix, 'share', 'fonts', 'DejaVuSansMono.ttf'),
    os.path.join(sys.prefix, 'share', 'fonts', 'truetype', 'dejavu', 'DejaVuSansMono.ttf'),
    os.path.join(mpl_dir, 'DejaVuSansMono.ttf') if mpl_dir else None,
    '/usr/share/fonts/dejavu-lgc-sans-mono-fonts/DejaVuLGCSansMono.ttf',
    '/usr/share/fonts/google-noto/NotoSansMono-Regular.ttf',
    '/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf',
    '/usr/share/fonts/gnu-free/FreeMono.ttf',
    '/usr/share/fonts/truetype/freefont/FreeMono.ttf',
    os.path.join(win_dir, 'consola.ttf'),
    os.path.join(win_dir, 'cour.ttf'),
    '/System/Library/Fonts/Supplemental/Courier New.ttf',
    '/usr/share/fonts/google-droid-sans-mono-fonts/DroidSansMono.ttf',
    '/usr/share/fonts/truetype/droid/DroidSansMono.ttf',
    '/usr/share/fonts/droid/DroidSansMono.ttf',
  ]

  sans = _first_existing(sans_candidates)
  sans_bold = _first_existing(bold_candidates)
  mono = _first_existing(mono_candidates)

  if (sans is None) or (sans_bold is None) or (mono is None):
    try:
      from ttfquery._scriptregistry import registry
      if (sans is None):
        for name in ('DejaVu Sans', 'FreeSans', 'Droid Sans'):
          try:
            sans = registry.fontFile(name)
            if sans and os.path.isfile(sans):
              break
          except KeyError:
            pass
      if (sans_bold is None):
        for name in ('DejaVu Sans Bold', 'FreeSans Bold', 'Droid Sans Bold'):
          try:
            sans_bold = registry.fontFile(name)
            if sans_bold and os.path.isfile(sans_bold):
              break
          except KeyError:
            pass
      if (mono is None):
        for name in ('DejaVu Sans Mono', 'Noto Sans Mono', 'FreeMono', 'Droid Sans Mono'):
          try:
            mono = registry.fontFile(name)
            if mono and os.path.isfile(mono):
              break
          except KeyError:
            pass
    except ImportError:
      pass

  if (sans is None):
    sans = _fc_match_ttf('DejaVu Sans:style=Book') or _fc_match_ttf('sans-serif')
  if (sans_bold is None):
    sans_bold = _fc_match_ttf('DejaVu Sans:style=Bold') or _fc_match_ttf('sans-serif:style=Bold')
  if (mono is None):
    mono = _fc_match_ttf('DejaVu Sans Mono:style=Book') or _fc_match_ttf('monospace')

  _FONT_PATHS_CACHE = (sans, sans_bold, mono)
  return _FONT_PATHS_CACHE


def light_pos(elevation, azimuth):
  e = np.deg2rad(elevation)
  a = np.deg2rad(azimuth)
  return [np.cos(e)*np.sin(a), np.sin(e), np.cos(e)*np.cos(a)]


def _fmt_cam_float(val):
  f = float(val)
  if (abs(f) < 1e-14):
    f = 0.0
  return '{0:.8g}'.format(f)


def camera_to_dict(cam):
  """Extract camera parameters from a ``vtk.vtkCamera`` as a plain dictionary."""
  return {
    'position': tuple(float(v) for v in cam.GetPosition()),
    'focal_point': tuple(float(v) for v in cam.GetFocalPoint()),
    'view_up': tuple(float(v) for v in cam.GetViewUp()),
    'parallel_scale': float(cam.GetParallelScale()),
    'view_angle': float(cam.GetViewAngle()),
    'orthographic': bool(cam.GetParallelProjection()),
  }


def parse_camera(spec):
  """Parse a camera specification (string, dict, or ``vtk.vtkCamera``) into a normalized dict.

  Accepted string forms:
  - ``pos=px,py,pz:focal=fx,fy,fz:up=ux,uy,uz:scale=s:angle=a:proj=persp|ortho``
    (separators ``:``, ``;`` or whitespace; omitted fields keep defaults)
  - 9 to 12 comma/semicolon/whitespace-separated numbers:
    ``px,py,pz, fx,fy,fz, ux,uy,uz[, scale[, angle[, ortho]]]``
  - JSON object with ``position``/``pos``, ``focal_point``/``focal``, ``view_up``/``up``,
    ``parallel_scale``/``scale``, ``view_angle``/``angle``, ``orthographic``/``proj``.
  """
  if (spec is None):
    raise ValueError('Empty camera specification')
  if hasattr(spec, 'GetPosition') and hasattr(spec, 'GetFocalPoint'):
    raw = camera_to_dict(spec)
  elif isinstance(spec, dict):
    raw = dict(spec)
  elif isinstance(spec, (list, tuple, np.ndarray)):
    vals = [float(x) for x in np.asarray(spec, dtype=np.float64).reshape(-1)]
    if (len(vals) not in (9, 10, 11, 12)):
      raise ValueError('Camera sequence must have 9 to 12 numbers (got {0})'.format(len(vals)))
    raw = {
      'position': vals[0:3],
      'focal_point': vals[3:6],
      'view_up': vals[6:9],
    }
    if (len(vals) >= 10):
      raw['parallel_scale'] = vals[9]
    if (len(vals) >= 11):
      raw['view_angle'] = vals[10]
    if (len(vals) >= 12):
      if (vals[11] not in (0.0, 1.0)):
        raise ValueError('Positional orthographic flag must be 0 or 1 (got {0})'.format(vals[11]))
      raw['orthographic'] = bool(int(vals[11]))
  elif isinstance(spec, str):
    txt = spec.strip()
    if txt.startswith('--camera'):
      txt = txt[len('--camera'):].lstrip()
      if txt.startswith('='):
        txt = txt[1:].lstrip()
    if (len(txt) >= 2) and (txt[0] == txt[-1]) and (txt[0] in ("'", '"')):
      txt = txt[1:-1].strip()
    if (not txt):
      raise ValueError('Empty camera specification')
    if txt.startswith('{'):
      try:
        obj = json.loads(txt)
      except Exception as e:
        raise ValueError('Invalid camera JSON: {0}'.format(e))
      if (not isinstance(obj, dict)):
        raise ValueError('Camera JSON must be an object')
      raw = obj
    elif ('=' in txt):
      raw = {}
      for tok in re.split(r'[:;\s]+', txt):
        if (not tok):
          continue
        if ('=' not in tok):
          raise ValueError('Invalid camera token {0!r} (expected key=value)'.format(tok))
        k, v = tok.split('=', 1)
        raw[k.strip()] = v.strip()
    else:
      parts = [p for p in re.split(r'[,:;\s]+', txt) if p]
      try:
        vals = [float(p) for p in parts]
      except ValueError:
        raise ValueError('Invalid numeric camera specification: {0!r}'.format(spec))
      return parse_camera(vals)
  else:
    raise ValueError('Unsupported camera specification type: {0}'.format(type(spec).__name__))

  def _vec3(val, name):
    if isinstance(val, str):
      parts = [p for p in re.split(r'[,\s]+', val.strip()) if p]
      if (len(parts) != 3):
        raise ValueError('Camera {0} requires 3 numbers (got {1!r})'.format(name, val))
      try:
        arr = np.array([float(p) for p in parts], dtype=np.float64)
      except ValueError:
        raise ValueError('Invalid camera {0}: {1!r}'.format(name, val))
    else:
      try:
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
      except Exception:
        raise ValueError('Invalid camera {0}: {1!r}'.format(name, val))
      if (arr.size != 3):
        raise ValueError('Camera {0} requires 3 numbers (got {1})'.format(name, arr.size))
    if (not np.all(np.isfinite(arr))):
      raise ValueError('Camera {0} must be finite'.format(name))
    return (float(arr[0]), float(arr[1]), float(arr[2]))

  def _scalar(val, name):
    try:
      f = float(val)
    except (TypeError, ValueError):
      raise ValueError('Invalid camera {0}: {1!r}'.format(name, val))
    if (not math.isfinite(f)):
      raise ValueError('Camera {0} must be finite'.format(name))
    return f

  def _parse_ortho(val, is_proj_key=False):
    if isinstance(val, (bool, np.bool_)):
      return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)) and (not is_proj_key):
      if (float(val) in (0.0, 1.0)):
        return bool(int(val))
    s = str(val).strip().lower()
    if is_proj_key:
      if (s in ('ortho', 'orthographic', 'parallel')):
        return True
      if (s in ('persp', 'perspective')):
        return False
      raise ValueError("Camera projection must be 'persp' or 'ortho' (got {0!r})".format(val))
    if (s in ('1', 'true', 'yes', 'on', 'ortho', 'orthographic', 'parallel')):
      return True
    if (s in ('0', 'false', 'no', 'off', 'persp', 'perspective')):
      return False
    raise ValueError('Invalid camera orthographic flag: {0!r}'.format(val))

  pos = None
  focal = (0.0, 0.0, 0.0)
  up = None
  pscale = None
  vangle = 30.0
  ortho = None

  for k_raw, v in raw.items():
    k = str(k_raw).strip().lower().replace('-', '_')
    if (v is None):
      continue
    if (k in ('pos', 'position')):
      pos = _vec3(v, 'position')
    elif (k in ('focal', 'focal_point', 'focus')):
      focal = _vec3(v, 'focal_point')
    elif (k in ('up', 'view_up')):
      up = _vec3(v, 'view_up')
    elif (k in ('scale', 'parallel_scale')):
      pscale = _scalar(v, 'parallel_scale')
    elif (k in ('angle', 'view_angle', 'fov')):
      vangle = _scalar(v, 'view_angle')
    elif (k in ('proj', 'projection')):
      ortho = _parse_ortho(v, is_proj_key=True)
    elif (k in ('ortho', 'orthographic', 'parallel_projection')):
      ortho = _parse_ortho(v, is_proj_key=False)
    else:
      raise ValueError('Unknown camera parameter {0!r}'.format(k_raw))

  if (pos is None):
    raise ValueError("Camera specification requires 'pos' (position)")

  view_vec = np.asarray(pos, dtype=np.float64) - np.asarray(focal, dtype=np.float64)
  dist = float(np.linalg.norm(view_vec))
  if (dist <= 1e-12):
    raise ValueError('Camera position and focal point cannot coincide')

  if (up is None):
    cand = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if (float(np.linalg.norm(np.cross(view_vec, cand))) <= 1e-6 * dist):
      cand = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    up = (float(cand[0]), float(cand[1]), float(cand[2]))
  else:
    up_arr = np.asarray(up, dtype=np.float64)
    up_norm = float(np.linalg.norm(up_arr))
    if (up_norm <= 1e-12) or (float(np.linalg.norm(np.cross(view_vec, up_arr))) <= 1e-10 * dist * up_norm):
      raise ValueError('Camera up vector cannot be zero or parallel to the viewing direction')
    up_unit = up_arr / up_norm
    up = (float(up_unit[0]), float(up_unit[1]), float(up_unit[2]))

  if (pscale is not None) and (pscale <= 0.0):
    raise ValueError('Camera parallel scale must be positive (got {0})'.format(pscale))
  if not (0.0 < vangle < 180.0):
    raise ValueError('Camera view angle must be between 0 and 180 degrees (got {0})'.format(vangle))

  return {
    'position': pos,
    'focal_point': focal,
    'view_up': up,
    'parallel_scale': pscale,
    'view_angle': vangle,
    'orthographic': ortho,
  }


def format_camera(cam):
  """Serialize a ``vtk.vtkCamera`` or camera dict/string into a compact CLI-ready string."""
  d = parse_camera(cam)
  pos = d['position']
  fp = d['focal_point']
  up = d['view_up']
  vang = d['view_angle'] if (d['view_angle'] is not None) else 30.0
  pscale = d['parallel_scale']
  if (pscale is None):
    dist = float(np.linalg.norm(np.asarray(pos, dtype=np.float64) - np.asarray(fp, dtype=np.float64)))
    pscale = dist * math.tan(math.radians(0.5 * float(vang)))
  proj = 'ortho' if bool(d['orthographic']) else 'persp'
  return 'pos={0}:focal={1}:up={2}:scale={3}:angle={4}:proj={5}'.format(
    ','.join(_fmt_cam_float(v) for v in pos),
    ','.join(_fmt_cam_float(v) for v in fp),
    ','.join(_fmt_cam_float(v) for v in up),
    _fmt_cam_float(pscale),
    _fmt_cam_float(vang),
    proj,
  )


def apply_camera_to_vtk(vtk_cam, cam_spec, default_orthographic=None):
  """Apply a parsed or string camera specification to ``vtk_cam`` and return the resolved dict."""
  d = parse_camera(cam_spec)
  pos = d['position']
  fp = d['focal_point']
  up = d['view_up']
  vang = float(d['view_angle'] if (d['view_angle'] is not None) else 30.0)
  ortho = d['orthographic']
  if (ortho is None):
    ortho = bool(default_orthographic) if (default_orthographic is not None) else bool(vtk_cam.GetParallelProjection())
  pscale = d['parallel_scale']
  if (pscale is None):
    dist = float(np.linalg.norm(np.asarray(pos, dtype=np.float64) - np.asarray(fp, dtype=np.float64)))
    pscale = dist * math.tan(math.radians(0.5 * vang))

  vtk_cam.SetFocalPoint(*fp)
  vtk_cam.SetPosition(*pos)
  vtk_cam.SetViewUp(*up)
  vtk_cam.OrthogonalizeViewUp()
  vtk_cam.SetViewAngle(vang)
  vtk_cam.SetParallelScale(float(pscale))
  if ortho:
    vtk_cam.ParallelProjectionOn()
  else:
    vtk_cam.ParallelProjectionOff()
  d = dict(d, orthographic=bool(ortho), parallel_scale=float(pscale), view_angle=vang)
  return d


def set_camera_orthographic(vtk_cam, enabled):
  """Toggle orthographic/perspective projection on ``vtk_cam``, preserving focal-plane size."""
  if (vtk_cam is None):
    return
  tan_half = math.tan(math.radians(0.5 * vtk_cam.GetViewAngle()))
  if enabled:
    if (not vtk_cam.GetParallelProjection()) and (tan_half > 0.0):
      dist = vtk_cam.GetDistance()
      if (dist > 0.0):
        vtk_cam.SetParallelScale(dist * tan_half)
    vtk_cam.ParallelProjectionOn()
  else:
    if vtk_cam.GetParallelProjection() and (tan_half > 0.0):
      pscale = vtk_cam.GetParallelScale()
      dist = vtk_cam.GetDistance()
      if (pscale > 0.0) and (dist > 0.0):
        vtk_cam.Dolly(dist * tan_half / pscale)
    vtk_cam.ParallelProjectionOff()


def reset_vtk_camera(ren, restore=False, align=False, transform=None):
  """Fit ``ren`` camera to scene bounds, optionally restoring default or transform-aligned pose."""
  if (ren is None):
    return
  if restore:
    cam = ren.GetActiveCamera()
    cam.SetFocalPoint(0.0, 0.0, 0.0)
    if align and (transform is not None):
      vec = np.reshape(transform, (4, 4))[0:3, 0:3]
      nrm = np.linalg.norm(vec, axis=0)
      nrm = np.where(nrm > 1e-12, nrm, 1.0)
      vec = vec / nrm
      cam.SetPosition(*vec[:, 2])
      cam.SetViewUp(*vec[:, 1])
    else:
      cam.SetPosition(0.0, 0.0, 10.0)
      cam.SetViewUp(0.0, 1.0, 0.0)
  ren.ResetCamera()


def make_axis_orientation_widget(ren, iren):
  """Create the 3D axis orientation overlay widget (CameraOrientationWidget with AxesActor fallback)."""
  try:
    w = vtk.vtkCameraOrientationWidget()
    w.SetParentRenderer(ren)
    rep = w.GetRepresentation()
    col = vtk.vtkPropCollection()
    rep.GetActors(col)
    if (col.GetNumberOfItems() > 0):
      container = col.GetItemAsObject(0)
      container.ForceOpaqueOn()
      container.SetPosition(0.0, 0.0, -1.5)
    return w
  except AttributeError:
    axes = vtk.vtkAxesActor()
    w = vtk.vtkOrientationMarkerWidget()
    w.SetOrientationMarker(axes)
    w.SetInteractor(iren)
    w.SetViewport(0.8, 0.8, 1.0, 1.0)
    return w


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
    self.refraction = 0.0
    self.blur = 0.0
    self.interpolation = 1 # smooth
    self.representation = REP_SURFACE # surface
    self.size = 1
    self.vol_interpolation = VOL_INTERP_LINEAR
    for k, v in VOLUME_PRESETS['shaded'].items():
      setattr(self, k, v)
    self.background_colors = dict(def_background_color)
    self.background_by_type = True
    self.lights = [(list(p), float(i)) for p, i in DEFAULT_LIGHTS]
    self.molecule = 0
    self.names = False
    self.opacity = 1.0
    self.nodes = False
    self.box = False
    self.lowdin = False
    self.dipole = 'none'
    self.antialias = False
    self.orthographic = False
    self.sorted = False
    self.mosaic_tile_size = 220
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

  def set_volume_preset(self, name):
    for k, v in VOLUME_PRESETS[name].items():
      setattr(self, k, v)

  @property
  def is_volume_mode(self):
    return (int(self.representation) == REP_VOLUME)

  @property
  def surface_representation(self):
    return REP_SURFACE if (int(self.representation) == REP_VOLUME) else int(self.representation)

  @property
  def surface_interpolation(self):
    return int(self.interpolation)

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
        if (mol == lbl) and (idx != 2):
          app.molecule = idx
      app.names = qt_to_bool(_val('names', 'false'))
      app.opacity = qt_to_py(_val('opacity', '1.0'), float)
      app.nodes = qt_to_bool(_val('nodal_surface', 'false'))
      app.box = qt_to_bool(_val('box', 'false'))
      app.lowdin = qt_to_bool(_val('lowdin', 'false'))
      app.sorted = qt_to_bool(_val('sorted', 'false'))
      app.mosaic_tile_size = max(32, qt_to_py(_val('Screenshots/mosaic_tile_height', '220'), int))
      app.antialias = qt_to_bool(_val('antialiasing', 'false'))
      app.orthographic = qt_to_bool(_val('orthographic', 'false'))
      app.grid_points = qt_to_py(_val('grid_points', '30'), int)
      app.backend = qt_to_py(_val('compute_backend', 'auto'), str)
      app.threads = qt_to_py(_val('threads', ''), str) or None
      s.beginGroup('Texture')
      for key, dflt in (('ambient', '0.0'), ('diffuse', '0.7'), ('dpower', '1.0'), ('specular', '0.7'),
                        ('power', '3.0'), ('shift', '0.0'), ('transparency', '0.0'), ('fresnel', '0.0'),
                        ('refraction', '0.0'), ('blur', '0.0'),
                        ('vol_ambient', '0.3'), ('vol_diffuse', '0.75'), ('vol_specular', '0.25'),
                        ('vol_power', '25.0'), ('vol_transparency', '0.25'), ('vol_fuzziness', '0.3'),
                        ('vol_grad_opacity', '0.15'), ('vol_unit_dist', '0.8')):
        setattr(app, key, qt_to_py(_val(key, dflt), float))
      for key, items in (
        ('interpolation', ('Flat', 'Smooth')),
        ('vol_interpolation', ('None', 'Linear', 'Cubic')),
        ('representation', ('Points', 'Wireframe', 'Surface', 'Volume')),
      ):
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
  pal = str(palette or '').replace(u'–', '-')
  if (pal == 'Rainbow'):
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    cols = np.array([
      [0.88, 0.08, 0.08],
      [0.95, 0.85, 0.10],
      [0.15, 0.80, 0.20],
      [0.10, 0.82, 0.90],
      [0.10, 0.20, 0.88],
    ], dtype=np.float64)
  elif (pal == 'Blue-Green-Red'):
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    cols = np.array([
      [0.10, 0.20, 0.88],
      [0.10, 0.82, 0.90],
      [0.15, 0.80, 0.20],
      [0.95, 0.85, 0.10],
      [0.88, 0.08, 0.08],
    ], dtype=np.float64)
  elif (pal == 'Texture') and (texture is not None):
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


SCALAR_BAR_WIDTH_PX = 19
UNICODE_MINUS = u'\u2212'
_UNICODE_FALLBACKS = {
  u'\u2082': u'2',
  u'\u03bb': u'lambda',
  u'\u03c1': u'rho',
  u'\u2212': u'-',
}


def format_scalar_bar_value(val, span=1.0):
  """Format a scalar bar tick value in English ('.' decimal) using Unicode minus ('−')."""
  v = float(val)
  tol = 1e-12 * max(abs(float(span)), 1e-30)
  if (abs(v) <= tol):
    return u'0'
  return u'{0:+.3g}'.format(v).replace(u'-', UNICODE_MINUS)


def update_scalar_bar_labels(bar_lut, vmin, vmax, n_labels=5):
  """Populate ``bar_lut`` annotations with locale-independent tick labels."""
  if (bar_lut is None):
    return []
  n = max(2, int(n_labels))
  lo = float(vmin)
  hi = float(vmax)
  span = hi - lo
  bar_lut.ResetAnnotations()
  labels = []
  for idx in range(n):
    if (idx == 0):
      v = lo
    elif (idx == (n - 1)):
      v = hi
    else:
      v = lo + (float(idx) / float(n - 1)) * span
    lbl = format_scalar_bar_value(v, span)
    bar_lut.SetAnnotation(vtk.vtkVariant(v), lbl)
    labels.append((v, lbl))
  bar_lut.Modified()
  return labels


_VTK_GLYPH_SUPPORT_CACHE = {}
_VTK_STRING_RGBA_CACHE = OrderedDict()
_VTK_STRING_RGBA_CACHE_MAX = 512


def _vtk_prop_supports_glyph(tprop, ch):
  try:
    ck = (
      int(tprop.GetFontFamily()),
      str(tprop.GetFontFile() or ''),
      bool(tprop.GetBold()),
      bool(tprop.GetItalic()),
      ch,
    )
    cached = _VTK_GLYPH_SUPPORT_CACHE.get(ck)
    if (cached is not None):
      return cached
    tr = vtk.vtkTextRenderer.GetInstance()
    if (tr is None):
      return True
    b_ref = [0, 0, 0, 0]
    b_chk = [0, 0, 0, 0]
    if (not tr.GetBoundingBox(tprop, u'AA', b_ref, 72)):
      res = True
    elif (not tr.GetBoundingBox(tprop, u'A' + ch + u'A', b_chk, 72)):
      res = False
    else:
      res = (b_chk[1] - b_chk[0]) > (b_ref[1] - b_ref[0])
    _VTK_GLYPH_SUPPORT_CACHE[ck] = res
    return res
  except Exception:
    return True


def sanitize_vtk_text_for_prop(tprop, text):
  s = u'{0}'.format(text if (text is not None) else u'')
  if s.isascii():
    return s
  for ch, repl in _UNICODE_FALLBACKS.items():
    if (ch in s) and (not _vtk_prop_supports_glyph(tprop, ch)):
      s = s.replace(ch, repl)
  return s


def set_scalar_bar_title(bar, title):
  if (bar is None):
    return
  bar.SetTitle(sanitize_vtk_text_for_prop(bar.GetTitleTextProperty(), title))


def make_scalar_bar_actor(bar_lut, title, bold_font=None, n_labels=5):
  """Build a bottom-right legend bar using Python-formatted tick annotations."""
  bar = vtk.vtkScalarBarActor()
  bar.SetLookupTable(bar_lut)
  bar.SetNumberOfLabels(int(n_labels))
  bar.SetLabelFormat('%+.3g')
  bar.SetPosition(0.875, 0.022)
  bar.SetWidth(0.095)
  bar.SetHeight(0.30)
  try:
    bar.DrawTickLabelsOff()
    bar.DrawAnnotationsOn()
    bar.SetTextPositionToPrecedeScalarBar()
    bar.SetAnnotationLeaderPadding(0.0)
    bar.SetAnnotationTextScaling(False)
  except AttributeError:
    pass
  try:
    bar.UnconstrainedFontSizeOn()
    bar.SetMaximumWidthInPixels(SCALAR_BAR_WIDTH_PX)
    bar.SetVerticalTitleSeparation(8)
    bar.SetBarRatio(1.0)
  except AttributeError:
    pass
  if (bold_font is None):
    bold_font = resolve_fonts()[1]
  tprops = [(bar.GetTitleTextProperty(), 16), (bar.GetLabelTextProperty(), 15)]
  if hasattr(bar, 'GetAnnotationTextProperty'):
    tprops.append((bar.GetAnnotationTextProperty(), 15))
  for tprop, fsz in tprops:
    if (bold_font is not None):
      tprop.SetFontFamily(vtk.VTK_FONT_FILE)
      tprop.SetFontFile(bold_font)
    tprop.SetFontSize(fsz)
    tprop.SetColor(1.0, 1.0, 1.0)
    tprop.ItalicOff()
    tprop.BoldOn()
    tprop.ShadowOn()
  set_scalar_bar_title(bar, title)
  return bar


def _measure_vtk_text_width(tprop, text, default_w):
  if (not text) or (tprop is None):
    return float(default_w)
  try:
    tr = vtk.vtkTextRenderer.GetInstance()
    if (tr is not None):
      bbox = [0, 0, 0, 0]
      if tr.GetBoundingBox(tprop, u'{0}'.format(text), bbox, 72) and (bbox[1] >= bbox[0]):
        return float(bbox[1] - bbox[0] + 1)
  except Exception:
    pass
  return float(default_w)


def sync_scalar_bar_position(bar, rw):
  """Position ``bar`` near the bottom-right corner with uniform ~14 px margin."""
  if (bar is None) or (rw is None):
    return
  try:
    rw_w, rw_h = rw.GetSize()
  except Exception:
    return
  if (rw_w <= 64) or (rw_h <= 64):
    return
  try:
    bar_w_px = float(bar.GetMaximumWidthInPixels())
  except AttributeError:
    bar_w_px = float(SCALAR_BAR_WIDTH_PX)
  scale = max(0.5, bar_w_px / float(SCALAR_BAR_WIDTH_PX))
  eff_bar_w_px = min(float(bar.GetWidth()) * float(rw_w), bar_w_px)

  max_label_w = 59.0 * scale
  lut = bar.GetLookupTable()
  annot_prop = bar.GetAnnotationTextProperty() if hasattr(bar, 'GetAnnotationTextProperty') else bar.GetLabelTextProperty()
  if (lut is not None) and hasattr(lut, 'GetNumberOfAnnotatedValues'):
    n_ann = int(lut.GetNumberOfAnnotatedValues())
    if (n_ann > 0):
      max_label_w = max(
        _measure_vtk_text_width(annot_prop, lut.GetAnnotation(i), 24.0 * scale)
        for i in range(n_ann)
      )

  title_w = _measure_vtk_text_width(bar.GetTitleTextProperty(), bar.GetTitle(), 88.0 * scale)
  text_pad = float(bar.GetTextPad()) if hasattr(bar, 'GetTextPad') else (4.0 * scale)
  body_right_px = eff_bar_w_px + text_pad + max_label_w
  title_right_px = 0.5 * eff_bar_w_px + 0.5 * title_w
  right_extent_px = max(body_right_px, title_right_px)
  margin_x_px = 14.0 * scale

  pos_x = max(0.40, (float(rw_w) - right_extent_px - margin_x_px) / float(rw_w))
  pos_y = max(0.005, min(0.15, (14.0 * scale) / float(rw_h)))
  cur_x, cur_y = bar.GetPosition()
  if (abs(cur_x - pos_x) > 1e-4) or (abs(cur_y - pos_y) > 1e-4):
    bar.SetPosition(pos_x, pos_y)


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
  elif (rep == 2):
    mm_nb.SetAtomicRadiusTypeToCustomArrayRadius()
  elif (rep == 3):
    mm.SetAtomicRadiusTypeToCustomArrayRadius()
    mm.SetRenderBonds(False)
    mm_nb.SetAtomicRadiusTypeToCustomArrayRadius()


def _append_arrow_segment(appender, p_start, p_end, double_headed=False,
                          shaft_r=0.06, tip_r=0.18, tip_len=0.44, res=32):
  vec = np.asarray(p_end, dtype=np.float64) - np.asarray(p_start, dtype=np.float64)
  L = float(np.linalg.norm(vec))
  if (L <= 1e-6):
    return
  u_hat = vec / L
  max_frac = 0.34 if double_headed else 0.44
  eff_tip = min(float(tip_len), max_frac * L)
  ratio = eff_tip / float(tip_len) if (tip_len > 0.0) else 1.0
  eff_tip_r = float(tip_r) * ratio
  eff_shaft_r = min(float(shaft_r), 0.45 * eff_tip_r)

  s0 = np.asarray(p_start, dtype=np.float64) + ((eff_tip * u_hat) if double_headed else 0.0)
  s1 = np.asarray(p_end, dtype=np.float64) - (eff_tip * u_hat)
  if (float(np.linalg.norm(s1 - s0)) > 1e-6):
    line = vtk.vtkLineSource()
    line.SetPoint1(*s0)
    line.SetPoint2(*s1)
    tube = vtk.vtkTubeFilter()
    tube.SetInputConnection(line.GetOutputPort())
    tube.SetRadius(eff_shaft_r)
    tube.SetNumberOfSides(int(res))
    tube.CappingOn()
    tube.Update()
    appender.AddInputData(tube.GetOutput())

  cone_f = vtk.vtkConeSource()
  cone_f.SetHeight(eff_tip)
  cone_f.SetRadius(eff_tip_r)
  cone_f.SetResolution(int(res))
  cone_f.SetDirection(*u_hat)
  cone_f.SetCenter(*(np.asarray(p_end, dtype=np.float64) - 0.5 * eff_tip * u_hat))
  cone_f.CappingOn()
  cone_f.Update()
  appender.AddInputData(cone_f.GetOutput())

  if double_headed:
    cone_b = vtk.vtkConeSource()
    cone_b.SetHeight(eff_tip)
    cone_b.SetRadius(eff_tip_r)
    cone_b.SetResolution(int(res))
    cone_b.SetDirection(*(-u_hat))
    cone_b.SetCenter(*(np.asarray(p_start, dtype=np.float64) + 0.5 * eff_tip * u_hat))
    cone_b.CappingOn()
    cone_b.Update()
    appender.AddInputData(cone_b.GetOutput())


# Build a 3D VTK actor for a permanent/difference dipole (single-headed ->) or
# transition dipole (double-headed <->, plus polarization ellipse for complex SO transitions)
def build_dipole_actor(dipole_info, scale=3.0, color=None):
  if (dipole_info is None):
    return None
  mag = float(dipole_info.get('magnitude_au', 0.0))
  is_charged = bool(dipole_info.get('is_charged', False))
  if (mag < 1e-4) and (not is_charged):
    return None

  r0 = np.asarray(dipole_info['origin'], dtype=np.float64)
  kind = str(dipole_info.get('kind', 'permanent'))
  is_trans = (kind == 'transition')
  u1 = np.asarray(dipole_info.get('major_au', np.real(dipole_info['vector_au'])), dtype=np.float64)
  u2 = np.asarray(dipole_info.get('minor_au', np.zeros(3)), dtype=np.float64)
  n1 = float(np.linalg.norm(u1))
  if (n1 <= 1e-12) and (not is_charged):
    return None

  appender = vtk.vtkAppendPolyData()
  if (mag >= 1e-4) and (n1 > 1e-12):
    L_vis = min(16.0, max(0.85, float(scale) * mag))
    vis_factor = L_vis / mag
    a1 = 0.5 * vis_factor * u1
    a2 = 0.5 * vis_factor * u2

    _append_arrow_segment(
      appender, r0 - a1, r0 + a1, double_headed=is_trans,
      shaft_r=0.06, tip_r=0.18, tip_len=0.44, res=32,
    )
    sph_r = 0.085
  else:
    a1 = np.zeros(3, dtype=np.float64)
    a2 = np.zeros(3, dtype=np.float64)
    sph_r = 0.14

  sph = vtk.vtkSphereSource()
  sph.SetCenter(*r0)
  sph.SetRadius(sph_r)
  sph.SetThetaResolution(20)
  sph.SetPhiResolution(20)
  sph.Update()
  appender.AddInputData(sph.GetOutput())

  if (mag >= 1e-4) and (n1 > 1e-12) and is_trans and bool(dipole_info.get('is_elliptical', False)):
    n2 = float(np.linalg.norm(u2))
    if (n2 >= 0.20 * n1):
      _append_arrow_segment(
        appender, r0 - a2, r0 + a2, double_headed=True,
        shaft_r=0.045, tip_r=0.135, tip_len=0.33, res=24,
      )
    n_seg = 96
    pts = vtk.vtkPoints()
    pts.SetNumberOfPoints(n_seg)
    for k in range(n_seg):
      ang = (2.0 * math.pi * k) / n_seg
      pt = r0 + a1 * math.cos(ang) + a2 * math.sin(ang)
      pts.SetPoint(k, float(pt[0]), float(pt[1]), float(pt[2]))
    lines = vtk.vtkCellArray()
    lines.InsertNextCell(n_seg + 1)
    for k in range(n_seg):
      lines.InsertCellPoint(k)
    lines.InsertCellPoint(0)
    loop_pd = vtk.vtkPolyData()
    loop_pd.SetPoints(pts)
    loop_pd.SetLines(lines)
    ell_tube = vtk.vtkTubeFilter()
    ell_tube.SetInputData(loop_pd)
    ell_tube.SetRadius(0.038)
    ell_tube.SetNumberOfSides(20)
    ell_tube.Update()
    appender.AddInputData(ell_tube.GetOutput())

  norms = vtk.vtkPolyDataNormals()
  norms.SetInputConnection(appender.GetOutputPort())
  norms.ComputePointNormalsOn()
  norms.SplittingOn()
  norms.SetFeatureAngle(45.0)
  norms.Update()

  mapper = vtk.vtkPolyDataMapper()
  mapper.SetInputData(norms.GetOutput())
  mapper.ScalarVisibilityOff()

  actor = vtk.vtkActor()
  actor.SetMapper(mapper)
  rgb = tuple(color) if (color is not None) else ((0.72, 0.16, 0.78) if is_trans else (0.92, 0.45, 0.05))
  prop = actor.GetProperty()
  prop.SetColor(*rgb)
  prop.SetAmbient(0.25)
  prop.SetDiffuse(0.75)
  prop.SetSpecular(0.35)
  prop.SetSpecularPower(24.0)
  return actor


def build_oriented_isosurface_port(input_port, det_neg, invert_normals=False, nonneg=False):
  """Orient isosurface cells and normals for world-space rendering.
  Returns ``(last_filter, output_port)``; callers should keep a reference to
  ``last_filter`` when needed since VTK output ports do not own their producers.
  """
  if invert_normals:
    rv_inv = vtk.vtkReverseSense()
    rv_inv.SetInputConnection(input_port)
    rv_inv.ReverseCellsOn()
    rv_inv.ReverseNormalsOn()
    fix_inv = vtkRenameArrayFilter()
    fix_inv.SetInputConnection(rv_inv.GetOutputPort())
    fix_inv.SetIndex(1)
    fix_inv.SetName('Normals')
    rv = vtk.vtkReverseSense()
    rv.SetInputConnection(fix_inv.GetOutputPort())
    rv.SetReverseCells(det_neg)
  elif nonneg:
    rv = vtk.vtkReverseSense()
    rv.SetInputConnection(input_port)
    rv.SetReverseCells(det_neg)
  else:
    # split positive and negative parts to get good normals
    pos = vtk.vtkClipPolyData()
    pos.SetInputConnection(input_port)
    neg = vtk.vtkClipPolyData()
    neg.InsideOutOn()
    neg.SetInputConnection(input_port)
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
    rv.SetReverseCells(det_neg)
  return rv, rv.GetOutputPort()


class IsosurfacePipeline(object):
  """Isosurface of an image (in grid coordinates) transformed to world coordinates,
  with positive and negative parts split for correct normals, complex phase
  computation, and the nodal (zero) surface.
  """

  def __init__(self, image, transform, invert_normals=False):
    c = make_image_contour_filter()
    c.SetInputData(image)
    self.contour = c
    self.norm_filter = vtkPeriodicGradientNormalsFilter()
    self.norm_filter.SetInputConnection(c.GetOutputPort())
    t = vtk.vtkTransformPolyDataFilter()
    t.SetTransform(transform)
    t.SetInputConnection(self.norm_filter.GetOutputPort())
    det_neg = (transform.GetMatrix().Determinant() < 0)
    self._orient_filter, orient_port = build_oriented_isosurface_port(
      t.GetOutputPort(), det_neg, invert_normals=invert_normals,
    )
    self.phase_filter = vtkComplexPhaseFilter()
    self.phase_filter.SetInputConnection(orient_port)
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
    rvn.SetReverseCells(det_neg)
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


def attach_aoi_shader_mapper(actor, input_port, texture, lut, shader_property=None):
  rep = getattr(texture, 'surface_representation', getattr(texture, 'representation', None))
  interp = getattr(texture, 'surface_interpolation', getattr(texture, 'interpolation', None))
  enabled = aoi_shader_supported(rep, interp)
  if (shader_property is not None) and (not issubclass(AOIShader, vtk.vtkOpenGLPolyDataMapper)):
    sh = shader_property
    m = vtk.vtkOpenGLPolyDataMapper()
    actor.SetShaderProperty(sh)
    if isinstance(sh, AOIShader):
      sh.set_enabled(enabled)
      m.AddObserver(vtk.vtkCommand.UpdateShaderEvent, sh.update_shader)
  else:
    sh = AOIShader(texture=texture, enabled=enabled)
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
  return m


# Surface actor with the Pegamoid material; `texture` provides the material
# attributes (GUI texture dock or Appearance)
def make_surface_actor(input_port, texture, lut, opacity=1.0):
  actor = vtk.vtkActor()
  attach_aoi_shader_mapper(actor, input_port, texture, lut)
  apply_surface_material(actor, texture, opacity)
  return actor


def evaluate_sigmoid_opacity(abs_vals, isovalue, fuzziness, peak_opacity):
  """Evaluate a log-space sigmoid opacity curve centered at ``isovalue``.

  Width in log10(|v|) decades scales smoothly with ``fuzziness >= 0``
  from a crisp step (0.0) to a broad cloud, with height ``peak_opacity``.
  """
  a = np.asarray(abs_vals, dtype=np.float64)
  op = float(np.clip(peak_opacity, 0.0, 1.0))
  if (op <= 0.0):
    return np.zeros_like(a)
  iso = max(float(isovalue), 1e-12)
  f = max(float(fuzziness), 0.0)
  w = 0.005 + 0.45 * (f * f)
  lc = math.log10(iso)
  la = np.log10(np.maximum(a, 1e-30))
  z = np.clip((la - lc) / w, -40.0, 40.0)
  sig = 1.0 / (1.0 + np.exp(-z))
  low_cut = lc - 4.5 * w
  high_cut = lc - 3.0 * w
  gate = np.clip((la - low_cut) / max(high_cut - low_cut, 1e-9), 0.0, 1.0)
  out = op * sig * gate
  return np.where(a <= 0.0, 0.0, np.clip(out, 0.0, 1.0))


def map_values_through_lut_rgb(values, lut):
  """Vectorized mapping of scalar ``values`` through a ``vtkLookupTable`` to ``(N, 3)`` sRGB in ``[0, 1]``."""
  vals = np.asarray(values, dtype=np.float64).ravel()
  vmin, vmax = lut.GetTableRange()
  tbl = numpy_support.vtk_to_numpy(lut.GetTable())
  n_tbl = tbl.shape[0]
  if (n_tbl == 0):
    return np.zeros((vals.size, 3), dtype=np.float64)
  rgb_tbl = tbl[:, :3].astype(np.float64) / 255.0
  nan_col = np.asarray(lut.GetNanColor()[:3], dtype=np.float64)
  span = float(vmax - vmin)
  if (span <= 0.0):
    idx = np.zeros(vals.size, dtype=np.int64)
  else:
    t = np.clip((vals - vmin) / span, 0.0, 1.0)
    idx = np.clip(np.rint(t * (n_tbl - 1)).astype(np.int64), 0, n_tbl - 1)
  bad = ~np.isfinite(vals)
  if np.any(bad):
    idx = np.where(bad, 0, idx)
  out = rgb_tbl[idx]
  if np.any(bad):
    out[bad] = nan_col
  return out


MAX_TILED_VOLUME_VOXELS = 32000000
MAX_TILED_VOLUME_AXIS = 1024
VOL_GRAD_REF_STEP = 0.35


def volume_world_scales(spacing, transform=None):
  """Return ``(k_tr, h_world)`` for a volume image and optional ``UserTransform``.

  ``k_tr`` is the mean linear scale of ``transform`` (world units per dataset
  unit), and ``h_world`` is the mean physical voxel step size (world units per
  grid index step).
  """
  sp = tuple(max(abs(float(s)), 1e-12) for s in spacing)
  if (transform is not None):
    mat = transform.GetMatrix()
    norms = [
      math.sqrt(sum(float(mat.GetElement(r, c)) ** 2 for r in range(3)))
      for c in range(3)
    ]
    k_tr = max(sum(norms) / 3.0, 1e-12)
    h_world = max(sum(sp[c] * norms[c] for c in range(3)) / 3.0, 1e-12)
  else:
    k_tr = 1.0
    h_world = max(sum(sp) / 3.0, 1e-12)
  return (k_tr, h_world)


def tile_periodic_dimensions(dims, cell_counts, pbc, unique_shape=None,
                             max_voxels=MAX_TILED_VOLUME_VOXELS, max_axis=MAX_TILED_VOLUME_AXIS):
  """Compute supercell grid dimensions ``(out_dims, u_dims, eff_counts)`` for
  seamless single-volume periodic tiling, or ``None`` if no tiling is needed
  or if the tiled volume would exceed texture/memory limits.
  """
  if (not cell_counts) or (not pbc) or (not any(pbc)):
    return None
  eff_counts = tuple(max(1, int(cell_counts[d])) if pbc[d] else 1 for d in range(3))
  if (eff_counts == (1, 1, 1)):
    return None
  out_dims = []
  u_dims = []
  for d in range(3):
    nd = int(dims[d])
    if pbc[d] and (eff_counts[d] > 1) and (nd > 1):
      if (unique_shape is not None) and (1 <= int(unique_shape[d]) <= nd):
        ud = int(unique_shape[d])
      else:
        ud = nd - 1
      out_dims.append(eff_counts[d] * ud + 1)
      u_dims.append(ud)
    else:
      out_dims.append(nd)
      u_dims.append(nd)
  if any((n > int(max_axis)) for n in out_dims):
    return None
  if (int(out_dims[0]) * int(out_dims[1]) * int(out_dims[2]) > int(max_voxels)):
    return None
  return (tuple(out_dims), tuple(u_dims), eff_counts)


def tile_periodic_array(arr_1d, dims, out_dims, u_dims, eff_counts):
  """Tile a Fortran-ordered 3D scalar/complex array seamlessly across periodic images."""
  tiled = np.reshape(arr_1d, dims, order='F')
  for d in range(3):
    if (eff_counts[d] > 1):
      idx_d = np.arange(out_dims[d], dtype=np.intp) % u_dims[d]
      tiled = np.take(tiled, idx_d, axis=d)
  return np.ascontiguousarray(tiled.ravel(order='F'))


def filter_safe_tf_nodes(xs, ys, min_dx):
  """Drop consecutive 1D transfer-function nodes closer than ``min_dx`` so
  VTK's ``EstimateMinNumberOfSamples()`` cannot overflow 32-bit int.
  """
  out_x = []
  out_y = []
  last_x = None
  for x, y in zip(xs, ys):
    xf = float(x)
    yf = float(y)
    if (last_x is None) or ((xf - last_x) >= min_dx):
      out_x.append(xf)
      out_y.append(yf)
      last_x = xf
  if (len(xs) > 0) and (len(out_x) > 0) and (float(xs[-1]) > out_x[-1]):
    if ((float(xs[-1]) - out_x[-1]) >= min_dx):
      out_x.append(float(xs[-1]))
      out_y.append(float(ys[-1]))
    else:
      out_x[-1] = float(xs[-1])
      out_y[-1] = float(ys[-1])
  return (out_x, out_y)


class VolumePipeline(object):
  """Reusable 3D sigmoid volume rendering pipeline (``vtkOpenGLGPUVolumeRayCastMapper``
  with ``vtkSmartVolumeMapper`` fallback + ``vtkVolume``).

  Handles real signed/unsigned scalar volumes, complex phase RGBA volumes,
  ESP / external-grid RGBA volumes, seamless periodic supercell tiling
  (with clone fallback only for oversized supercells), and optional
  background refraction/blur.
  """

  def __init__(self, transform=None):
    self.image = vtk.vtkImageData()
    if hasattr(vtk, 'vtkOpenGLGPUVolumeRayCastMapper'):
      self.mapper = vtk.vtkOpenGLGPUVolumeRayCastMapper()
    else:
      self.mapper = vtk.vtkSmartVolumeMapper()
    self.mapper.SetInputData(self.image)
    self.mapper.SetBlendModeToComposite()
    if hasattr(self.mapper, 'SetUseJittering'):
      self.mapper.SetUseJittering(1)
    self.mapper.SetAutoAdjustSampleDistances(1)
    self.prop = vtk.vtkVolumeProperty()
    self.prop.SetInterpolationTypeToLinear()
    self.actor = vtk.vtkVolume()
    self.actor.SetMapper(self.mapper)
    self.actor.SetProperty(self.prop)
    self._shader_attached = attach_volume_lighting_shader(self.actor)
    self._shader_uniforms = None
    self._bg_capture = None
    self._refract_active = False
    self._bg_obs_tags = []
    self._base_transform = None
    if (transform is not None):
      tr = vtk.vtkTransform()
      tr.DeepCopy(transform)
      self._base_transform = tr
      self.actor.SetUserTransform(tr)
    self.clones = []
    self.is_tiled = False
    self._abs_max = 1.0
    self._scalar_sig = None

  def set_bg_capture(self, bg_capture):
    self._bg_capture = bg_capture
    if (bg_capture is None) or self._bg_obs_tags:
      return
    def _on_start(caller, event):
      cap = self._bg_capture
      if self._refract_active and (cap is not None) and cap.valid:
        cap.bind_color()

    @vtk.calldata_type(vtk.VTK_OBJECT)
    def _on_update(caller, event, prog=None):
      cap = self._bg_capture
      if self._refract_active and (cap is not None) and cap.valid and (prog is not None):
        u = cap.bind_color()
        if (u >= 0):
          prog.SetUniformi('pg_bgTex', u)

    def _on_end(caller, event):
      cap = self._bg_capture
      if (cap is not None):
        cap.deactivate()

    self._bg_obs_tags = [
      self.mapper.AddObserver(vtk.vtkCommand.VolumeMapperRenderStartEvent, _on_start),
      self.mapper.AddObserver(vtk.vtkCommand.UpdateShaderEvent, _on_update),
      self.mapper.AddObserver(vtk.vtkCommand.VolumeMapperRenderEndEvent, _on_end),
    ]

  def set_refract_active(self, active):
    self._refract_active = bool(active)
    if self._shader_attached:
      set_volume_refract_active(self.actor, self._refract_active)
      for cl in self.clones:
        set_volume_refract_active(cl, self._refract_active)

  def set_visibility(self, visible):
    vis = bool(visible)
    self.actor.SetVisibility(vis)
    for cl in self.clones:
      cl.SetVisibility(vis)

  def remove_clones(self, ren):
    if (ren is not None):
      for cl in self.clones:
        ren.RemoveViewProp(cl)
    self.clones = []

  def remove_from_renderer(self, ren):
    self.remove_clones(ren)
    if (ren is not None):
      ren.RemoveViewProp(self.actor)

  def sync_clones(self, ren, translations):
    self.remove_clones(ren)
    if (not translations):
      return
    vis = bool(self.actor.GetVisibility())
    for vec in translations:
      tr = vtk.vtkTransform()
      tr.PostMultiply()
      if (self._base_transform is not None):
        tr.SetMatrix(self._base_transform.GetMatrix())
      tr.Translate(float(vec[0]), float(vec[1]), float(vec[2]))
      cl = vtk.vtkVolume()
      cl.SetMapper(self.mapper)
      cl.SetProperty(self.prop)
      attach_volume_lighting_shader(cl)
      if (self._shader_uniforms is not None):
        sync_volume_shader_uniforms(cl, **self._shader_uniforms)
      cl.SetUserTransform(tr)
      cl.SetVisibility(vis)
      if (ren is not None):
        ren.AddViewProp(cl)
      self.clones.append(cl)

  def sync(self, template_img, transform, texture, isovalue, opacity=1.0,
           signed=True, comp='real', pos_on=True, neg_on=True, theta=None,
           raw_arr=None, complex_arr=None, color_vals=None, color_lut=None,
           data_token=None, cell_counts=None, pbc=None, unique_shape=None):
    if (template_img is None):
      return
    ngrid = [0, 0, 0]
    template_img.GetDimensions(ngrid)
    base_dims = (int(ngrid[0]), int(ngrid[1]), int(ngrid[2]))
    base_size = base_dims[0] * base_dims[1] * base_dims[2]
    tile_info = tile_periodic_dimensions(base_dims, cell_counts, pbc, unique_shape)
    use_tiled = (tile_info is not None)
    self.is_tiled = use_tiled
    target_dims = tile_info[0] if use_tiled else base_dims

    origin = tuple(float(o) for o in template_img.GetOrigin())
    spacing = tuple(float(s) for s in template_img.GetSpacing())
    if (tuple(self.image.GetDimensions()) != target_dims):
      self.image.SetDimensions(*target_dims)
    if (tuple(self.image.GetOrigin()) != origin):
      self.image.SetOrigin(*origin)
    if (tuple(self.image.GetSpacing()) != spacing):
      self.image.SetSpacing(*spacing)
    if (transform is not None):
      tr = vtk.vtkTransform()
      tr.DeepCopy(transform)
      self._base_transform = tr
      self.actor.SetUserTransform(tr)

    iso = max(float(isovalue), 1e-12)
    vol_amb = float(getattr(texture, 'vol_ambient', 0.30))
    vol_dif = float(getattr(texture, 'vol_diffuse', 0.75))
    vol_spc = float(getattr(texture, 'vol_specular', 0.25))
    vol_pwr = float(getattr(texture, 'vol_power', 25.0))
    vol_trans = float(getattr(texture, 'vol_transparency', 0.25))
    vol_fuzz = float(getattr(texture, 'vol_fuzziness', 0.30))
    vol_grad = float(getattr(texture, 'vol_grad_opacity', 0.15))
    vol_unit = max(0.01, float(getattr(texture, 'vol_unit_dist', 0.80)))
    vol_interp = int(getattr(texture, 'vol_interpolation', VOL_INTERP_LINEAR))
    vol_refr = max(0.0, float(getattr(texture, 'refraction', 0.0) or 0.0))
    vol_blur = max(0.0, float(getattr(texture, 'blur', 0.0) or 0.0))
    eff_tr = transform if (transform is not None) else self._base_transform
    k_tr, h_world = volume_world_scales(spacing, eff_tr)
    eff_unit = max(1e-4, vol_unit / k_tr)

    peak_op = float(np.clip((1.0 - vol_trans) * float(opacity), 0.0, 1.0))
    use_shade = (vol_dif > 1e-6) or (vol_spc > 1e-6)
    rgb_scale = 1.0 if use_shade else float(np.clip(vol_amb, 0.0, 1.0))

    # Interpolation mode
    if (vol_interp == VOL_INTERP_NONE):
      self.prop.SetInterpolationTypeToNearest()
      if hasattr(self.mapper, 'SetInterpolationModeToNearestNeighbor'):
        self.mapper.SetInterpolationModeToNearestNeighbor()
    elif (vol_interp == VOL_INTERP_CUBIC):
      self.prop.SetInterpolationTypeToLinear()
      if hasattr(self.mapper, 'SetInterpolationModeToCubic'):
        self.mapper.SetInterpolationModeToCubic()
    else:
      self.prop.SetInterpolationTypeToLinear()
      if hasattr(self.mapper, 'SetInterpolationModeToLinear'):
        self.mapper.SetInterpolationModeToLinear()

    use_esp_rgba = (color_vals is not None) and (color_lut is not None)
    use_phase_rgba = (not use_esp_rgba) and (complex_arr is not None) and (comp == 'abs_phase')

    if use_esp_rgba or use_phase_rgba:
      if use_esp_rgba:
        c_arr = np.asarray(color_vals).ravel()
        if use_tiled and (c_arr.size == base_size):
          c_arr = tile_periodic_array(c_arr, base_dims, *tile_info)
        rgb = map_values_through_lut_rgb(c_arr, color_lut)
        if (raw_arr is not None):
          abs_v = np.abs(np.asarray(raw_arr).ravel())
        else:
          sc = template_img.GetPointData().GetScalars()
          abs_v = np.abs(numpy_support.vtk_to_numpy(sc).ravel()) if (sc is not None) else np.zeros(base_size)
        if use_tiled and (abs_v.size == base_size):
          abs_v = tile_periodic_array(abs_v, base_dims, *tile_info)
      else:
        z_arr = np.asarray(complex_arr, dtype=np.complex128).ravel()
        if use_tiled and (z_arr.size == base_size):
          z_arr = tile_periodic_array(z_arr, base_dims, *tile_info)
        rgb = eval_cyclic_phase_rgb(
          np.angle(z_arr),
          texture.negcolor, texture.negicolor, texture.poscolor, texture.posicolor,
        )
        abs_v = np.abs(z_arr)
      if (not use_shade):
        rgb = np.clip(rgb * rgb_scale, 0.0, 1.0)
      alpha = evaluate_sigmoid_opacity(abs_v, iso, vol_fuzz, peak_op)
      rgba = np.empty((abs_v.size, 4), dtype=np.uint8)
      rgba[:, :3] = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
      rgba[:, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
      vtk_arr = numpy_support.numpy_to_vtk(rgba, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
      vtk_arr.SetNumberOfComponents(4)
      vtk_arr.SetName('RGBA')
      self.image.GetPointData().SetScalars(vtk_arr)
      self.image.Modified()
      self._scalar_sig = None

      self.prop.IndependentComponentsOff()
      otf = vtk.vtkPiecewiseFunction()
      otf.AddPoint(0.0, 0.0)
      otf.AddPoint(255.0, 1.0)
      self.prop.SetScalarOpacity(0, otf)
      self.prop.SetScalarOpacityUnitDistance(eff_unit)
      is_rgba_mode = True
    else:
      sc_vtk = template_img.GetPointData().GetScalars()
      tile_sig = (tile_info[0], tile_info[1], tile_info[2]) if use_tiled else None
      if (raw_arr is not None):
        r_np = np.asarray(raw_arr).ravel()
        if np.iscomplexobj(r_np):
          if (comp == 'rot') and (theta is not None):
            vals_1d = r_np.real * math.cos(theta) + r_np.imag * math.sin(theta)
          elif (comp == 'im'):
            vals_1d = r_np.imag
          else:
            vals_1d = r_np.real
        else:
          vals_1d = r_np
        sig_key = ('raw', data_token, id(raw_arr), base_dims, tile_sig, comp, theta)
      elif (complex_arr is not None):
        z_np = np.asarray(complex_arr).ravel()
        if (comp == 'rot') and (theta is not None):
          vals_1d = z_np.real * math.cos(theta) + z_np.imag * math.sin(theta)
        elif (comp == 'im'):
          vals_1d = z_np.imag
        else:
          vals_1d = z_np.real
        sig_key = ('cplx', data_token, id(complex_arr), base_dims, tile_sig, comp, theta)
      else:
        vals_1d = numpy_support.vtk_to_numpy(sc_vtk).ravel() if (sc_vtk is not None) else np.zeros(base_size, dtype=np.float32)
        sig_key = ('img', data_token, id(sc_vtk), int(sc_vtk.GetMTime()) if (sc_vtk is not None) else 0, base_dims, tile_sig)

      if (sig_key != self._scalar_sig):
        if use_tiled and (vals_1d.size == base_size):
          vals_1d = tile_periodic_array(vals_1d, base_dims, *tile_info)
        arr_f32 = np.ascontiguousarray(vals_1d, dtype=np.float32)
        self._abs_max = max(float(np.max(np.abs(arr_f32))) if (arr_f32.size > 0) else 1.0, 1e-6)
        vtk_arr = numpy_support.numpy_to_vtk(arr_f32, deep=True, array_type=vtk.VTK_FLOAT)
        vtk_arr.SetName('Values')
        self.image.GetPointData().SetScalars(vtk_arr)
        self.image.Modified()
        self._scalar_sig = sig_key

      if (not signed):
        c_pos = tuple(texture.zerocolor[:3])
        c_neg = c_pos
      elif (comp == 'im'):
        c_pos = tuple(texture.posicolor[:3])
        c_neg = tuple(texture.negicolor[:3])
      elif (comp == 'rot') and (theta is not None):
        c_pos = tuple(eval_cyclic_phase_rgb(np.array([theta]), texture.negcolor, texture.negicolor, texture.poscolor, texture.posicolor)[0])
        c_neg = tuple(eval_cyclic_phase_rgb(np.array([theta + math.pi]), texture.negcolor, texture.negicolor, texture.poscolor, texture.posicolor)[0])
      else:
        c_pos = tuple(texture.poscolor[:3])
        c_neg = tuple(texture.negcolor[:3])
      if (not use_shade):
        c_pos = tuple(min(1.0, c * rgb_scale) for c in c_pos)
        c_neg = tuple(min(1.0, c * rgb_scale) for c in c_neg)

      w = 0.005 + 0.45 * (max(float(vol_fuzz), 0.0) ** 2)
      lc = math.log10(iso)
      max_log = math.log10(max(self._abs_max * 1.05, iso * 2.0))
      lo_log = max(lc - 4.6 * w, -12.0)
      hi_trans = min(lc + 4.5 * w, max_log)
      if (hi_trans <= lo_log):
        hi_trans = max_log
      trans_logs = np.linspace(lo_log, hi_trans, 80)
      if (max_log > hi_trans):
        tail_logs = np.linspace(hi_trans, max_log, 16)
        pos_nodes = np.unique(10.0 ** np.concatenate([trans_logs, tail_logs]))
      else:
        pos_nodes = np.unique(10.0 ** trans_logs)
      pos_op = evaluate_sigmoid_opacity(pos_nodes, iso, vol_fuzz, peak_op)

      want_pos = bool(pos_on) if signed else True
      want_neg = bool(neg_on) if signed else False

      otf = vtk.vtkPiecewiseFunction()
      ctf = vtk.vtkColorTransferFunction()
      min_dx = max(self._abs_max / 8192.0, 1e-12)
      safe_x, safe_op = filter_safe_tf_nodes(pos_nodes, pos_op, min_dx)
      otf.AddPoint(0.0, 0.0)
      mid = tuple(0.5 * (a + b) for a, b in zip(c_pos, c_neg))
      ctf.AddRGBPoint(0.0, *mid)
      eps_z = max(min_dx, min(1e-7, 0.5 * float(pos_nodes[0])))
      ctf.AddRGBPoint(eps_z, *c_pos)
      if signed:
        ctf.AddRGBPoint(-eps_z, *c_neg)
      for xf, af in zip(safe_x, safe_op):
        if (xf < min_dx):
          continue
        otf.AddPoint(xf, af if want_pos else 0.0)
        ctf.AddRGBPoint(xf, *c_pos)
        if signed:
          otf.AddPoint(-xf, af if want_neg else 0.0)
          ctf.AddRGBPoint(-xf, *c_neg)
      if (len(safe_x) == 0) or (safe_x[-1] < min_dx):
        hi_x = max(self._abs_max * 1.05, min_dx)
        otf.AddPoint(hi_x, peak_op if want_pos else 0.0)
        ctf.AddRGBPoint(hi_x, *c_pos)
        if signed:
          otf.AddPoint(-hi_x, peak_op if want_neg else 0.0)
          ctf.AddRGBPoint(-hi_x, *c_neg)

      self.prop.IndependentComponentsOn()
      self.prop.SetColor(ctf)
      self.prop.SetScalarOpacity(otf)
      self.prop.SetScalarOpacityUnitDistance(eff_unit)
      is_rgba_mode = False

    # Shading
    if use_shade:
      self.prop.ShadeOn()
      self.prop.SetAmbient(vol_amb)
      self.prop.SetDiffuse(vol_dif)
      self.prop.SetSpecular(vol_spc)
      self.prop.SetSpecularPower(vol_pwr)
    else:
      self.prop.ShadeOff()

    # Gradient opacity & analytical GPU shader uniforms
    grad_scale = h_world / VOL_GRAD_REF_STEP
    use_analytical_tf = (not is_rgba_mode) and bool(self._shader_attached)
    if use_analytical_tf:
      self.prop.DisableGradientOpacityOn()
      pg_grad_cut = (vol_grad * max(2.5 * iso, 1e-12) * grad_scale) if (vol_grad > 1e-6) else 0.0
      self._shader_uniforms = dict(
        use_analytical_tf=True,
        isovalue=iso,
        fuzziness=vol_fuzz,
        peak_opacity=peak_op,
        unit_dist=eff_unit,
        want_pos=want_pos,
        want_neg=want_neg,
        pos_color=c_pos,
        neg_color=c_neg,
        grad_cut=pg_grad_cut,
        refraction=vol_refr,
        blur=vol_blur,
      )
    else:
      self._shader_uniforms = dict(
        use_analytical_tf=False,
        refraction=vol_refr,
        blur=vol_blur,
      )
      if (vol_grad > 1e-6):
        self.prop.DisableGradientOpacityOff()
        g_cut = (vol_grad * 128.0 * grad_scale) if is_rgba_mode else (vol_grad * max(2.5 * iso, 1e-12) * grad_scale)
        gotf = vtk.vtkPiecewiseFunction()
        gotf.AddPoint(0.0, 0.0)
        gotf.AddPoint(0.5 * g_cut, 0.05)
        gotf.AddPoint(g_cut, 1.0)
        gotf.AddPoint(10.0 * max(g_cut, 1.0), 1.0)
        self.prop.SetGradientOpacity(gotf)
      else:
        self.prop.DisableGradientOpacityOn()

    if self._shader_attached:
      sync_volume_shader_uniforms(self.actor, **self._shader_uniforms)
      for cl in self.clones:
        sync_volume_shader_uniforms(cl, **self._shader_uniforms)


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
  surf_rep = REP_SURFACE if (int(texture.representation) == REP_VOLUME) else int(texture.representation)
  surf_interp = int(getattr(texture, 'surface_interpolation', texture.interpolation))
  prop.SetInterpolation(surf_interp)
  prop.SetRepresentation(surf_rep)
  sync_aoi_shader(actor, surf_rep, surf_interp)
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

def _display_is_remote():
  # 'host:N' (e.g. SSH X forwarding 'localhost:10.0') vs. local ':N', 'unix:N'
  # or a socket path ('/private/tmp/.../org.xquartz:0')
  host = os.environ.get('DISPLAY', '').rpartition(':')[0]
  return bool(host) and (host != 'unix') and (not host.startswith('/'))


# EGL avoids a failed X connection without a display server, and GLX over a
# forwarded X connection (very slow: every frame travels over the network).
# Never mixed with an interactive GLX window: VTK renders garbage with both.
def _prefer_egl_offscreen():
  if ('VTK_DEFAULT_OPENGL_WINDOW' in os.environ) or os.environ.get('WAYLAND_DISPLAY') or gui_opengl_in_use():
    return False
  return (not os.environ.get('DISPLAY')) or _display_is_remote()


# Initialized vtkEGLRenderWindow, or None if unavailable. EGL_PLATFORM=device
# (unless set by the user) keeps libEGL from contacting the X server; the
# default platform is tried if that fails.
def _new_egl_render_window():
  platforms = ('device', None) if (os.environ.get('EGL_PLATFORM') is None) else (os.environ['EGL_PLATFORM'],)
  for platform in platforms:
    rw = _try_egl_render_window(platform)
    if (rw is not None):
      return rw
  return None


def _try_egl_render_window(platform):
  saved = {k: os.environ.get(k) for k in ('VTK_DEFAULT_OPENGL_WINDOW', 'EGL_PLATFORM')}
  os.environ['VTK_DEFAULT_OPENGL_WINDOW'] = 'vtkEGLRenderWindow'
  if (platform is not None):
    os.environ['EGL_PLATFORM'] = platform
  rw = None
  try:
    rw = vtk.vtkRenderWindow()
    if (rw.GetClassName() != 'vtkEGLRenderWindow'):
      return None
    rw.SetOffScreenRendering(1)
    rw.SetAlphaBitPlanes(1)
    rw.SetMultiSamples(0)
    rw.SetSize(1, 1)
    rw.Initialize()
    if rw.SupportsOpenGL():
      return rw
  except Exception:
    pass
  finally:
    for k, v in saved.items():
      if (v is None):
        os.environ.pop(k, None)
      else:
        os.environ[k] = v
  if (rw is not None):
    try:
      rw.Finalize()
    except Exception:
      pass
  return None


# Render window for offscreen use (EGL when preferable and available),
# checked for a usable OpenGL context
def _offscreen_render_window():
  rw = _new_egl_render_window() if _prefer_egl_offscreen() else None
  if (rw is None):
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


def _rgba_from_black_white_u8(w_rgb, b_rgb):
  w_f = w_rgb.astype(np.float64)
  b_f = b_rgb.astype(np.float64)
  alpha = 255.0 - (w_f[..., :3].max(axis=-1) - b_f[..., :3].max(axis=-1))
  mask = alpha > 0.0
  out = np.empty(b_rgb.shape[:-1] + (4,), dtype=np.uint8)
  scale = 255.0 / np.where(mask, alpha, 255.0)[..., np.newaxis]
  out[..., :3] = (b_f[..., :3] * scale).astype(np.uint8)
  out[..., 3] = alpha.astype(np.uint8)
  return out


# Combine renders on white and black backgrounds into an RGBA image with transparency
def transparent_image(white_background, black_background):
  w_u8 = numpy_support.vtk_to_numpy(white_background.GetPointData().GetScalars())
  b_u8 = numpy_support.vtk_to_numpy(black_background.GetPointData().GetScalars())
  output = _rgba_from_black_white_u8(w_u8[:, :3], b_u8[:, :3])
  oi = vtk.vtkImageData()
  oi.CopyStructure(black_background)
  oi.GetPointData().SetScalars(numpy_support.numpy_to_vtk(output, 1, vtk.VTK_UNSIGNED_CHAR))
  return oi


def compute_periodic_translations(cells, pbc, lattice):
  """Return ``(counts, t_vecs)`` for periodic cell replication (excluding the origin)."""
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
  return counts, t_vecs


def _apply_volume_scalars(img, flat, component='auto'):
  """Populate ``img`` scalars (and optional ``ComplexReIm`` array) from ``flat``.
  Returns ``(comp, theta)`` where ``comp`` is one of ``'real'``, ``'re'``,
  ``'im'``, ``'rot'``, or ``'abs_phase'``.
  """
  img.GetPointData().RemoveArray('ComplexReIm')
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
  return comp, theta


def _contour_values_for_sign(isovalue, sign, signed, comp):
  if (not signed) or (comp == 'abs_phase'):
    return [isovalue]
  s_str = str(sign)
  vals = []
  if (s_str in ('both', '+', 'pos', '+-', '+&-')):
    vals.append(isovalue)
  if (s_str in ('both', '-', 'neg', '+-', '+&-')):
    vals.append(-isovalue)
  return vals


def _add_offscreen_molecule_and_labels(ren, centers, has_basis, rep, qtaim_mol_data, show_names,
                                       bold_font, t_vecs, counts, pbc, lattice,
                                       label_font_size=None):
  if isinstance(rep, str):
    rep = MOLECULE_REPRESENTATIONS[rep.strip().lower()]
  if (has_basis is None):
    has_basis = [True] * len(centers)
  if (rep == 2) and (qtaim_mol_data is not None):
    from pegamoid.qtaim_vtk import make_qtaim_representation_actors
    for act in make_qtaim_representation_actors(qtaim_mol_data):
      ren.AddActor(act)
      for cl in clone_translated_actors(act, t_vecs):
        ren.AddActor(cl)
    if centers and any(not b for b in has_basis):
      mol, mol_nb, _ = build_molecule_actors(centers, has_basis)
      set_molecule_mappers(mol, mol_nb, 2)
      ren.AddActor(mol_nb)
      for cl in clone_translated_actors(mol_nb, t_vecs):
        ren.AddActor(cl)
  elif centers and (rep != 4):
    eff_rep = 0 if (rep == 2) else rep
    mol, mol_nb, interbond = build_molecule_actors(centers, has_basis, pbc=pbc, lattice=lattice)
    set_molecule_mappers(mol, mol_nb, eff_rep)
    for act in [mol, mol_nb]:
      ren.AddActor(act)
      for cl in clone_translated_actors(act, t_vecs):
        ren.AddActor(cl)
    if (eff_rep in (0, 1)) and interbond:
      for act in clone_intercell_bond_actors(interbond, counts, pbc, lattice, base_property=mol.GetProperty(), visible=True):
        ren.AddActor(act)
  if show_names:
    pts = []
    lbls = []
    if (rep == 2) and (qtaim_mol_data is not None) and qtaim_mol_data.get('attractors'):
      att_atoms = {
        int(att['atom_idx'])
        for att in qtaim_mol_data['attractors']
        if (att.get('atom_idx') is not None) and (0 <= int(att['atom_idx']) < len(centers))
      }
      for v in [np.zeros(3)] + list(t_vecs):
        for att in qtaim_mol_data['attractors']:
          a_idx = att.get('atom_idx')
          nm = centers[a_idx]['name'] if ((a_idx is not None) and (0 <= a_idx < len(centers))) else att.get('label', '')
          pts.append(np.asarray(att['xyz']) + v)
          lbls.append(nm)
        for idx_c, (c, has_b) in enumerate(zip(centers, has_basis)):
          if (not has_b) and (idx_c not in att_atoms):
            pts.append(np.asarray(c['xyz']) + v)
            lbls.append(c['name'])
    elif centers:
      for v in [np.zeros(3)] + list(t_vecs):
        for c in centers:
          pts.append(np.asarray(c['xyz']) + v)
          lbls.append(c['name'])
    if pts:
      lbl_act = make_labels_actor(pts, lbls, bold_font)
      if (label_font_size is not None):
        lbl_act.GetMapper().GetLabelTextProperty().SetFontSize(int(label_font_size))
      ren.AddViewProp(lbl_act)


def make_box_outline_filter(img, tr):
  o = vtk.vtkImageDataOutlineFilter() if hasattr(vtk, 'vtkImageDataOutlineFilter') else vtk.vtkOutlineFilter()
  o.SetInputData(img)
  to = vtk.vtkTransformPolyDataFilter()
  to.SetTransform(tr)
  to.SetInputConnection(o.GetOutputPort())
  return to


def make_box_outline_actor(img, tr, line_width=None, outline_filter=None):
  to = outline_filter if (outline_filter is not None) else make_box_outline_filter(img, tr)
  bm = vtk.vtkPolyDataMapper()
  bm.SetInputConnection(to.GetOutputPort())
  ba = vtk.vtkActor()
  ba.SetMapper(bm)
  ba.GetProperty().SetColor(1, 1, 1)
  if (line_width is not None):
    ba.GetProperty().SetLineWidth(float(line_width))
  set_opacity_wrapper(ba, 0.5)
  return ba


def configure_offscreen_camera(ren, camera=None, view='z', rotate=None, zoom=1.0,
                               orthographic=False, reset_bounds=None):
  """Configure the active camera of an offscreen renderer."""
  cam = ren.GetActiveCamera()
  def _reset():
    if (reset_bounds is not None):
      ren.ResetCamera(*reset_bounds)
    else:
      ren.ResetCamera()
  if (camera is not None):
    apply_camera_to_vtk(cam, camera, default_orthographic=orthographic)
    if rotate:
      cam.Azimuth(float(rotate[0]))
      cam.Elevation(float(rotate[1]))
      cam.OrthogonalizeViewUp()
    if (zoom is not None) and (float(zoom) != 1.0):
      cam.Zoom(float(zoom))
  else:
    direction, up = _VIEWS.get(str(view), _VIEWS['z'])
    cam.SetFocalPoint(0, 0, 0)
    cam.SetPosition(*direction)
    cam.SetViewUp(*up)
    _reset()
    if rotate:
      cam.Azimuth(float(rotate[0]))
      cam.Elevation(float(rotate[1]))
      cam.OrthogonalizeViewUp()
      _reset()
    if orthographic:
      cam.ParallelProjectionOn()
      _reset()
    if (zoom is not None) and (float(zoom) != 1.0):
      cam.Zoom(float(zoom))


def capture_renderer_to_png(ren, filename, size, transparent=False, on_finalize=None):
  """Render ``ren`` offscreen at ``size=(width, height)`` and write a PNG file."""
  width, height = int(size[0]), int(size[1])
  rw = _offscreen_render_window()
  rw.SetOffScreenRendering(1)
  rw.SetAlphaBitPlanes(1)
  rw.SetMultiSamples(0)
  rw.SetSize(width, height)
  rw.AddRenderer(ren)
  ren.ResetCameraClippingRange()

  w2i = vtk.vtkWindowToImageFilter()
  w2i.SetInput(rw)
  w2i.SetInputBufferTypeToRGB()
  w2i.ReadFrontBufferOff()

  def _grab():
    rw.Render()
    w2i.Modified()
    w2i.Update()
    out = vtk.vtkImageData()
    out.DeepCopy(w2i.GetOutput())
    return out

  try:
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
    writer.SetCompressionLevel(5)
    writer.SetInputData(image)
    writer.Write()
  finally:
    if (on_finalize is not None):
      try:
        on_finalize(rw)
      except Exception:
        pass
    rw.Finalize()
  return filename


def render_scene(values, grid, centers, filename, isovalue=0.05, sign='both', signed=True, component='auto',
                 appearance=None, size=(800, 600), transparent=False, view='z', rotate=None, zoom=1.0,
                 camera=None, molecule=None, names=None, box=None, nodes=None, opacity=None, color_by=None,
                 color_range=None, palette='Red-White-Blue', invert_palette=False, cells=(1, 1, 1),
                 pbc=(False, False, False), lattice=None, unique_shape=None, orb_type='?', panel=None,
                 has_basis=None, dipole=None, invert_normals=False, qtaim_mol_data=None):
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
  comp, theta = _apply_volume_scalars(img, flat, component=component)

  ren = vtk.vtkRenderer()
  ren.UseDepthPeelingOn()
  if hasattr(ren, 'UseDepthPeelingForVolumesOn'):
    ren.UseDepthPeelingForVolumesOn()
  ren.SetMaximumNumberOfPeels(20)
  set_renderer_lights(ren, make_lights(app.lights))
  ren.SetBackground(*app.background(orb_type))
  ren.SetUseFXAA(bool(app.antialias))

  op = app.opacity if (opacity is None) else float(opacity)
  counts, t_vecs = compute_periodic_translations(cells, pbc, lattice)
  is_vol_rep = (int(app.representation) == REP_VOLUME)

  pipe = IsosurfacePipeline(img, tr, invert_normals=bool(invert_normals))
  pipe.configure_periodic(img, pbc, unique_shape)

  if is_vol_rep:
    s_str = str(sign)
    pos_on = (not signed) or (comp == 'abs_phase') or (s_str in ('both', '+', 'pos', '+-', '+&-'))
    neg_on = bool(signed) and (comp != 'abs_phase') and (s_str in ('both', '-', 'neg', '+-', '+&-'))
    color_vals_v = None
    color_lut_v = None
    if (color_by is not None):
      tile_info_v = tile_periodic_dimensions(img.GetDimensions(), counts, pbc, unique_shape)
      pts_img = img
      abs_v_for_shell = np.abs(flat)
      if (tile_info_v is not None):
        pts_img = vtk.vtkImageData()
        pts_img.SetDimensions(*tile_info_v[0])
        pts_img.SetOrigin(*img.GetOrigin())
        pts_img.SetSpacing(*img.GetSpacing())
        abs_v_for_shell = tile_periodic_array(abs_v_for_shell, tuple(img.GetDimensions()), *tile_info_v)
      tf_pts = vtk.vtkTransformFilter()
      tf_pts.SetTransform(tr)
      tf_pts.SetInputData(pts_img)
      tf_pts.Update()
      pts = numpy_support.vtk_to_numpy(tf_pts.GetOutput().GetPoints().GetData())
      if callable(color_by):
        esp = np.asarray(color_by(pts), dtype=np.float64)
      else:
        cvals, cgrid, cpbc = color_by
        esp = interpolate_volume(cvals, cgrid, pts, pbc=cpbc)
      finite_mask = np.isfinite(esp)
      if (color_range is None):
        shell_mask = finite_mask & (abs_v_for_shell >= 0.5 * isovalue) & (abs_v_for_shell <= 2.0 * isovalue)
        if not np.any(shell_mask):
          shell_mask = finite_mask & (abs_v_for_shell >= 0.5 * isovalue)
        sample_esp = esp[shell_mask] if np.any(shell_mask) else esp[finite_mask]
        vlim = float(np.max(np.abs(sample_esp))) if sample_esp.size else 0.05
        vlim = vlim if (vlim > 1e-12) else 1e-6
        vmin, vmax = (-vlim, vlim)
      else:
        vmin, vmax = (float(color_range[0]), float(color_range[1]))
      stops, cols = esp_palette_stops(palette, app, invert_palette)
      color_lut_v = fill_continuous_lut(vtk.vtkLookupTable(), stops, cols, vmin, vmax)
      color_lut_v.SetNanColor(0.5, 0.5, 0.5, 1.0)
      color_vals_v = esp
    vpipe = VolumePipeline(tr)
    vpipe.sync(
      img, tr, app, isovalue, opacity=op, signed=bool(signed), comp=comp,
      pos_on=pos_on, neg_on=neg_on, theta=theta,
      raw_arr=flat, complex_arr=(flat if np.iscomplexobj(flat) else None),
      color_vals=color_vals_v, color_lut=color_lut_v,
      cell_counts=counts, pbc=pbc, unique_shape=unique_shape,
    )
    ren.AddViewProp(vpipe.actor)
    if (not vpipe.is_tiled):
      vpipe.sync_clones(ren, t_vecs)
  else:
    pipe.set_values(_contour_values_for_sign(isovalue, sign, signed, comp))

    if (comp == 'abs_phase'):
      lut = make_phase_lut(app)
    elif (comp == 'rot'):
      lut = build_phase_sign_lut(vtk.vtkLookupTable(), make_phase_lut(app), theta, app.zerocolor)
    elif (comp == 'im'):
      lut = make_sign_lut(app.negicolor, app.zerocolor, app.posicolor)
    else:
      lut = make_sign_lut(app.negcolor, app.zerocolor, app.poscolor)
    surf = make_surface_actor(pipe.output_port, app, lut, op)
    m = surf.GetMapper()
    m.InterpolateScalarsBeforeMappingOff()
    if (comp == 'abs_phase'):
      m.SetScalarModeToUsePointFieldData()
      m.SelectColorArray('Phase')
    else:
      m.SetScalarModeToDefault()
    m.SetScalarVisibility(bool(signed))

    if (color_by is not None):
      pipe.phase_filter.Update()
      poly = vtk.vtkPolyData()
      poly.DeepCopy(pipe.phase_filter.GetOutput())
      pts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()) if (poly.GetNumberOfPoints() > 0) else np.zeros((0, 3))
      if callable(color_by):
        esp = np.asarray(color_by(pts), dtype=np.float64)
      else:
        cvals, cgrid, cpbc = color_by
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

    ren.AddActor(surf)
    for act in clone_translated_actors(surf, t_vecs):
      ren.AddActor(act)
  if (nodes if (nodes is not None) else app.nodes) and signed and (comp != 'abs_phase'):
    nd = make_nodes_actor(pipe.nodes_port)
    ren.AddActor(nd)
    for act in clone_translated_actors(nd, t_vecs):
      ren.AddActor(act)

  # Molecule and labels
  rep = app.molecule if (molecule is None) else molecule
  _add_offscreen_molecule_and_labels(
    ren, centers, has_basis, rep, qtaim_mol_data,
    bool(names if (names is not None) else app.names),
    fonts[1], t_vecs, counts, pbc, lattice,
  )
  if (box if (box is not None) else app.box):
    ba = make_box_outline_actor(img, tr)
    ren.AddActor(ba)
    for cl in clone_translated_actors(ba, t_vecs):
      ren.AddActor(cl)
  if (dipole is not None):
    dip_act = dipole if isinstance(dipole, vtk.vtkActor) else build_dipole_actor(dipole)
    if (dip_act is not None):
      ren.AddActor(dip_act)

  width, height = int(size[0]), int(size[1])
  scale = min(width, height) / 600.0
  if panel:
    ren.AddViewProp(make_panel_actor(panel, fonts[2], scale=scale))

  configure_offscreen_camera(
    ren, camera=camera, view=view, rotate=rotate, zoom=zoom, orthographic=app.orthographic,
  )
  refract_ctrl = None
  rf_val = max(0.0, float(getattr(app, 'refraction', 0.0) or 0.0))
  bl_val = max(0.0, float(getattr(app, 'blur', 0.0) or 0.0))
  if ((rf_val > 1e-6) or (bl_val > 1e-6)) and (op > 1e-6) and SceneBackgroundCapture.supported():
    if is_vol_rep:
      refract_ctrl = SceneRefractionController(ren, lambda _vp=vpipe: {'mode': 'volume', 'vpipe': _vp})
    elif (int(app.representation) == REP_SURFACE) and ((float(app.transparency) > 1e-6) or (op < 1.0 - 1e-6)):
      refract_ctrl = SceneRefractionController(ren, lambda _s=surf: {'mode': 'surface', 'actor': _s})
  return capture_renderer_to_png(
    ren, filename, (width, height), transparent=transparent,
    on_finalize=(refract_ctrl.release if (refract_ctrl is not None) else None),
  )


def _rasterize_vtk_string_rgba(text, font_file, font_size, rgb_u8=(0, 0, 0), bold=False):
  if (not text):
    return np.zeros((0, 0, 4), dtype=np.uint8)
  fsz = max(5, int(font_size))
  rgb_key = (int(rgb_u8[0]), int(rgb_u8[1]), int(rgb_u8[2]))
  ck = (str(text), str(font_file or ''), fsz, rgb_key, bool(bold))
  cached = _VTK_STRING_RGBA_CACHE.get(ck)
  if (cached is not None):
    _VTK_STRING_RGBA_CACHE.move_to_end(ck)
    return cached
  tr = vtk.vtkTextRenderer.GetInstance()
  if (tr is None):
    return np.zeros((0, 0, 4), dtype=np.uint8)
  tp = vtk.vtkTextProperty()
  if font_file:
    tp.SetFontFamily(vtk.VTK_FONT_FILE)
    tp.SetFontFile(font_file)
  tp.SetFontSize(fsz)
  tp.SetColor(rgb_key[0] / 255.0, rgb_key[1] / 255.0, rgb_key[2] / 255.0)
  tp.ItalicOff()
  if bold:
    tp.BoldOn()
  else:
    tp.BoldOff()
  out_img = vtk.vtkImageData()
  dims = [0, 0]
  txt = sanitize_vtk_text_for_prop(tp, text)
  if (not tr.RenderString(tp, txt, out_img, dims, 72)) or (dims[0] <= 0) or (dims[1] <= 0):
    res = np.zeros((0, 0, 4), dtype=np.uint8)
  else:
    iw, ih, _ = out_img.GetDimensions()
    buf = numpy_support.vtk_to_numpy(out_img.GetPointData().GetScalars()).reshape(ih, iw, 4)
    res = buf[:dims[1], :dims[0], :].copy()
  res.flags.writeable = False
  _VTK_STRING_RGBA_CACHE[ck] = res
  if (len(_VTK_STRING_RGBA_CACHE) > _VTK_STRING_RGBA_CACHE_MAX):
    _VTK_STRING_RGBA_CACHE.popitem(last=False)
  return res


def _alpha_blit_rgba(dst, src, x0, y0_bottom, max_w=None):
  if (src is None) or (src.size == 0):
    return
  sh, sw = src.shape[0], src.shape[1]
  if (max_w is not None) and (sw > int(max_w)):
    sw = max(0, int(max_w))
    src = src[:, :sw, :]
  if (sh <= 0) or (sw <= 0):
    return
  ix0, iy0 = int(x0), int(y0_bottom)
  dx0 = max(0, ix0)
  dy0 = max(0, iy0)
  dx1 = min(dst.shape[1], ix0 + sw)
  dy1 = min(dst.shape[0], iy0 + sh)
  if (dx1 <= dx0) or (dy1 <= dy0):
    return
  s_sub = src[(dy0 - iy0):(dy1 - iy0), (dx0 - ix0):(dx1 - ix0)].astype(np.float32)
  d_sub = dst[dy0:dy1, dx0:dx1].astype(np.float32)
  a_s = s_sub[:, :, 3:4] / 255.0
  a_d = d_sub[:, :, 3:4] / 255.0
  a_out = a_s + a_d * (1.0 - a_s)
  safe_a = np.where(a_out > 1e-6, a_out, 1.0)
  rgb_out = (s_sub[:, :, :3] * a_s + d_sub[:, :, :3] * a_d * (1.0 - a_s)) / safe_a
  out = np.empty_like(d_sub)
  out[:, :, :3] = np.where(a_out > 1e-6, rgb_out, 0.0)
  out[:, :, 3:4] = a_out * 255.0
  dst[dy0:dy1, dx0:dx1] = np.clip(np.rint(out), 0, 255).astype(np.uint8)


def render_mosaic_scene(tiles, grid, centers, filename, columns=None, tile_size=None, paired=False,
                        isovalue=0.05, sign='both', component='auto', appearance=None,
                        transparent=False, view='z', rotate=None, zoom=1.0, camera=None,
                        molecule=None, qtaim_mol_data=None, names=None, box=None, nodes=None,
                        opacity=None, cells=(1, 1, 1), pbc=(False, False, False), lattice=None,
                        unique_shape=None, panel=False, has_basis=None):
  """Render a multi-orbital / multi-volume mosaic PNG image offscreen (Qt-free)."""
  tiles = list(tiles or ())
  if (not tiles):
    raise ValueError('No orbitals or volumes to render in mosaic')
  app = appearance if (appearance is not None) else Appearance()
  fonts = resolve_fonts()

  s = int(tile_size if (tile_size is not None) else getattr(app, 'mosaic_tile_size', 220))
  if (s < 16):
    raise ValueError('Mosaic tile_size must be at least 16 pixels (got {0})'.format(s))
  is_paired = bool(paired) or any((t.get('values2') is not None) for t in tiles)
  n_tiles = len(tiles)
  if (columns is None):
    cols = max(1, min(n_tiles, int(math.ceil(math.sqrt(0.5 * n_tiles))) if is_paired else int(math.ceil(math.sqrt(n_tiles)))))
  else:
    if (int(columns) < 1):
      raise ValueError('Mosaic columns must be >= 1 (got {0})'.format(columns))
    cols = max(1, min(n_tiles, int(columns)))
  rows = (n_tiles + cols - 1) // cols

  scale = float(s) / 220.0
  arrow_w = int(round(24.0 * scale)) if is_paired else 0
  tile_w = (2 * s + arrow_w) if is_paired else s
  tile_h = s
  img_w = cols * tile_w
  img_h = rows * tile_h

  img, tr = _image_from_grid(np.zeros(grid.shape, dtype=np.float64), grid)
  counts, t_vecs = compute_periodic_translations(cells, pbc, lattice)

  ren = vtk.vtkRenderer()
  ren.UseDepthPeelingOn()
  if hasattr(ren, 'UseDepthPeelingForVolumesOn'):
    ren.UseDepthPeelingForVolumesOn()
  ren.SetMaximumNumberOfPeels(20)
  set_renderer_lights(ren, make_lights(app.lights))
  ren.SetUseFXAA(bool(app.antialias))

  # Shared molecule, labels, and optional box outline
  rep = app.molecule if (molecule is None) else molecule
  _add_offscreen_molecule_and_labels(
    ren, centers, has_basis, rep, qtaim_mol_data,
    bool(names if (names is not None) else app.names),
    fonts[1], t_vecs, counts, pbc, lattice,
    label_font_size=max(6, int(round(12.0 * scale))),
  )

  to_box = make_box_outline_filter(img, tr)
  to_box.Update()
  base_b = list(to_box.GetOutput().GetBounds())
  scene_bounds = list(base_b)
  for v_off in t_vecs:
    for ax in range(3):
      sh = float(v_off[ax])
      scene_bounds[2 * ax] = min(scene_bounds[2 * ax], base_b[2 * ax] + sh)
      scene_bounds[2 * ax + 1] = max(scene_bounds[2 * ax + 1], base_b[2 * ax + 1] + sh)
  act_col = ren.GetActors()
  act_col.InitTraversal()
  for _ in range(act_col.GetNumberOfItems()):
    ab = act_col.GetNextActor().GetBounds()
    if (ab is not None) and (ab[0] <= ab[1]):
      for idx_b in range(0, 6, 2):
        scene_bounds[idx_b] = min(scene_bounds[idx_b], ab[idx_b])
        scene_bounds[idx_b + 1] = max(scene_bounds[idx_b + 1], ab[idx_b + 1])

  if (box if (box is not None) else app.box):
    ba = make_box_outline_actor(img, tr, line_width=max(1.0, float(app.size) * scale), outline_filter=to_box)
    ren.AddActor(ba)
    for cl in clone_translated_actors(ba, t_vecs):
      ren.AddActor(cl)

  # Configure shared camera across all tiles
  configure_offscreen_camera(
    ren, camera=camera, view=view, rotate=rotate, zoom=zoom,
    orthographic=app.orthographic, reset_bounds=scene_bounds,
  )

  # Reusable isosurface or volume pipeline and actors
  op = app.opacity if (opacity is None) else float(opacity)
  want_nodes = bool(nodes if (nodes is not None) else app.nodes)
  sign_lut = make_sign_lut(app.negcolor, app.zerocolor, app.poscolor)
  imag_lut = make_sign_lut(app.negicolor, app.zerocolor, app.posicolor)
  phase_lut = make_phase_lut(app)
  is_vol_rep = (int(app.representation) == REP_VOLUME)

  pipe = IsosurfacePipeline(img, tr, invert_normals=False)
  pipe.configure_periodic(img, pbc, unique_shape)
  vpipe = None
  m = None
  if is_vol_rep:
    vpipe = VolumePipeline(tr)
    ren.AddViewProp(vpipe.actor)
    if (tile_periodic_dimensions(img.GetDimensions(), counts, pbc, unique_shape) is None):
      vpipe.sync_clones(ren, t_vecs)
  else:
    surf = make_surface_actor(pipe.output_port, app, sign_lut, op)
    surf.GetProperty().SetLineWidth(max(1.0, float(app.size) * scale))
    surf.GetProperty().SetPointSize(max(1.0, float(app.size) * scale))
    m = surf.GetMapper()
    ren.AddActor(surf)
    surf_clones = clone_translated_actors(surf, t_vecs)
    for cl in surf_clones:
      ren.AddActor(cl)

  nd_act = None
  nd_clones = []
  if want_nodes:
    nd_act = make_nodes_actor(pipe.nodes_port)
    ren.AddActor(nd_act)
    nd_clones = clone_translated_actors(nd_act, t_vecs)
    for cl in nd_clones:
      ren.AddActor(cl)

  rw = _offscreen_render_window()
  rw.SetOffScreenRendering(1)
  rw.SetAlphaBitPlanes(1)
  rw.SetMultiSamples(0)
  rw.SetSize(s, s)
  rw.AddRenderer(ren)

  w2i = vtk.vtkWindowToImageFilter()
  w2i.SetInput(rw)
  w2i.SetInputBufferTypeToRGB()
  w2i.ReadFrontBufferOff()

  def _grab_rgb_u8(copy=True):
    rw.Render()
    w2i.Modified()
    w2i.Update()
    arr = numpy_support.vtk_to_numpy(w2i.GetOutput().GetPointData().GetScalars()).reshape(s, s, 3)
    return arr.copy() if copy else arr

  subtile_seq = [0]

  def _render_subtile(arr_vals, t_signed, t_iso, bg_f):
    subtile_seq[0] += 1
    vol_arr = np.asarray(arr_vals)
    if (vol_arr.shape != tuple(grid.shape)):
      vol_arr = np.reshape(vol_arr, grid.shape, order='F')
    flat = vol_arr.ravel(order='F')
    comp, theta = _apply_volume_scalars(img, flat, component=component)

    eff_iso = float(isovalue if (t_iso is None) else t_iso)
    if is_vol_rep:
      s_str = str(sign)
      pos_on = (not t_signed) or (comp == 'abs_phase') or (s_str in ('both', '+', 'pos', '+-', '+&-'))
      neg_on = bool(t_signed) and (comp != 'abs_phase') and (s_str in ('both', '-', 'neg', '+-', '+&-'))
      vpipe.sync(
        img, tr, app, eff_iso, opacity=op, signed=bool(t_signed), comp=comp,
        pos_on=pos_on, neg_on=neg_on, theta=theta,
        raw_arr=flat, complex_arr=(flat if np.iscomplexobj(flat) else None),
        data_token=subtile_seq[0],
        cell_counts=counts, pbc=pbc, unique_shape=unique_shape,
      )
    else:
      pipe.set_values(_contour_values_for_sign(eff_iso, sign, t_signed, comp))

      if (comp == 'abs_phase'):
        m.SetLookupTable(phase_lut)
        m.SetScalarModeToUsePointFieldData()
        m.SelectColorArray('Phase')
      elif (comp == 'rot'):
        m.SetLookupTable(build_phase_sign_lut(vtk.vtkLookupTable(), phase_lut, theta, app.zerocolor))
        m.SetScalarModeToDefault()
      elif (comp == 'im'):
        m.SetLookupTable(imag_lut)
        m.SetScalarModeToDefault()
      else:
        m.SetLookupTable(sign_lut)
        m.SetScalarModeToDefault()
      m.InterpolateScalarsBeforeMappingOff()
      m.SetScalarVisibility(bool(t_signed))

    if (nd_act is not None):
      vis_n = bool(want_nodes and t_signed and (comp != 'abs_phase'))
      nd_act.SetVisibility(vis_n)
      for cl in nd_clones:
        cl.SetVisibility(vis_n)

    ren.ResetCameraClippingRange(*scene_bounds)
    if transparent:
      ren.SetBackground(0, 0, 0)
      b_rgb = _grab_rgb_u8(copy=True)
      ren.SetBackground(1, 1, 1)
      w_rgb = _grab_rgb_u8(copy=False)
      return _rgba_from_black_white_u8(w_rgb, b_rgb)
    ren.SetBackground(*bg_f)
    rgb = _grab_rgb_u8(copy=False)
    out = np.empty((s, s, 4), dtype=np.uint8)
    out[:, :, :3] = rgb
    out[:, :, 3] = 255
    return out

  bg_def = app.background('?')
  bg_def_u8 = [int(round(max(0.0, min(1.0, c)) * 255.0)) for c in bg_def]
  if transparent:
    canvas = np.zeros((img_h, img_w, 4), dtype=np.uint8)
  else:
    canvas = np.full((img_h, img_w, 4), bg_def_u8 + [255], dtype=np.uint8)

  show_labels = bool(panel)
  arrow_cache = {}
  lbl_font_sz = max(7, int(round(11.0 * scale)))
  arrow_font_sz = max(8, int(round(16.0 * scale)))
  pad_x = max(2, int(round(4.0 * scale)))
  pad_y = max(3, int(round(5.0 * scale)))

  try:
    for k, t in enumerate(tiles):
      r = k // cols
      c = k % cols
      x0 = c * tile_w
      y0 = (rows - 1 - r) * tile_h
      t_orb_type = str(t.get('orb_type') or '?')
      bg_f = app.background(t_orb_type)
      bg_u8 = [int(round(max(0.0, min(1.0, ch)) * 255.0)) for ch in bg_f]
      if (not transparent):
        canvas[y0:(y0 + tile_h), x0:(x0 + tile_w), :3] = bg_u8
        canvas[y0:(y0 + tile_h), x0:(x0 + tile_w), 3] = 255

      t_signed = bool(t.get('signed', True))
      t_iso = t.get('isovalue')
      sub1 = _render_subtile(t['values'], t_signed, t_iso, bg_f)
      canvas[y0:(y0 + s), x0:(x0 + s), :] = sub1

      dark_bg = (not transparent) and ((0.299 * bg_f[0] + 0.587 * bg_f[1] + 0.114 * bg_f[2]) < 0.25)
      fg_rgb = (240, 240, 240) if dark_bg else (0, 0, 0)

      if (t.get('values2') is not None):
        sub2 = _render_subtile(t['values2'], t_signed, t_iso, bg_f)
        canvas[y0:(y0 + s), (x0 + s + arrow_w):(x0 + 2 * s + arrow_w), :] = sub2
        if (fg_rgb not in arrow_cache):
          arrow_cache[fg_rgb] = _rasterize_vtk_string_rgba(u'→', fonts[1], arrow_font_sz, rgb_u8=fg_rgb, bold=True)
        arr_buf = arrow_cache[fg_rgb]
        if (arr_buf.size > 0):
          ah, aw = arr_buf.shape[0], arr_buf.shape[1]
          ax = x0 + s + max(0, (arrow_w - aw) // 2)
          ay = y0 + max(0, (s - ah) // 2)
          _alpha_blit_rgba(canvas, arr_buf, ax, ay)

      if show_labels:
        lbl_txt = str(t.get('label') or '').strip()
        if lbl_txt:
          lbl_buf = _rasterize_vtk_string_rgba(lbl_txt, fonts[2], lbl_font_sz, rgb_u8=fg_rgb, bold=False)
          _alpha_blit_rgba(canvas, lbl_buf, x0 + pad_x, y0 + pad_y, max_w=(tile_w - 2 * pad_x))
  finally:
    rw.Finalize()

  out_vtk = vtk.vtkImageData()
  out_vtk.SetDimensions(img_w, img_h, 1)
  if transparent:
    flat_out = np.ascontiguousarray(canvas.reshape(-1, 4))
  else:
    flat_out = np.ascontiguousarray(canvas[:, :, :3].reshape(-1, 3))
  sc = numpy_support.numpy_to_vtk(flat_out, deep=1, array_type=vtk.VTK_UNSIGNED_CHAR)
  out_vtk.GetPointData().SetScalars(sc)
  writer = vtk.vtkPNGWriter()
  writer.SetFileName(str(filename))
  writer.SetCompressionLevel(5)
  writer.SetInputData(out_vtk)
  writer.Write()
  return filename


def render_omega_scene(ct_data, filename, normalized=True, palette='Blue', show_values=True,
                       title=None, subtitle=True, size=(920, 820), transparent=False):
  """Render a 2D Omega_{AB} electron-hole correlation matrix PNG offscreen (Qt-free)."""
  if (ct_data is None) or (not ct_data.get('labels')):
    raise ValueError('Empty charge-transfer matrix data')
  img_w = max(320, int(size[0]))
  img_h = max(320, int(size[1]))
  fonts = resolve_fonts()
  font_reg = fonts[0]
  font_bold = fonts[1] or fonts[0]

  p_key = 'Blue'
  p_low = str(palette or 'Blue').strip().lower()
  valid_pals = [k for k in OMEGA_PALETTES if (k.lower() == p_low)]
  if valid_pals:
    p_key = valid_pals[0]
  elif palette is not None:
    raise ValueError('Unknown Omega palette {0!r} (choose from {1})'.format(
      palette, ', '.join(OMEGA_PALETTES.keys())))

  canvas = np.zeros((img_h, img_w, 4), dtype=np.uint8)
  if (not transparent):
    canvas[:, :, 0] = 250
    canvas[:, :, 1] = 250
    canvas[:, :, 2] = 252
    canvas[:, :, 3] = 255

  def _fill_top(x, y_top, w, h, rgba):
    ix0 = max(0, int(round(x)))
    ix1 = min(img_w, int(round(x + w)))
    iy_t0 = max(0, int(round(y_top)))
    iy_t1 = min(img_h, int(round(y_top + h)))
    if (ix1 > ix0) and (iy_t1 > iy_t0):
      canvas[(img_h - iy_t1):(img_h - iy_t0), ix0:ix1] = rgba

  def _stroke_top(x, y_top, w, h, rgba, lw=1):
    lw = max(1, int(lw))
    _fill_top(x, y_top, w, lw, rgba)
    _fill_top(x, y_top + h - lw, w, lw, rgba)
    _fill_top(x, y_top, lw, h, rgba)
    _fill_top(x + w - lw, y_top, lw, h, rgba)

  def _blit_top(src, x, y_top, max_w=None):
    if (src is None) or (src.size == 0):
      return
    y0_bot = img_h - int(round(y_top)) - src.shape[0]
    _alpha_blit_rgba(canvas, src, int(round(x)), y0_bot, max_w=max_w)

  def _rot90_ccw(src):
    if (src is None) or (src.size == 0):
      return src
    return np.ascontiguousarray(src[::-1, :, :].transpose(1, 0, 2))

  scale = min(img_w, img_h) / 820.0
  top_extra = 0.0
  if title:
    t_buf = _rasterize_vtk_string_rgba(str(title), font_bold, max(10, int(round(16.0 * scale))), rgb_u8=(25, 28, 36), bold=True)
    if (t_buf.size > 0):
      _blit_top(t_buf, max(8.0, 0.5 * (img_w - t_buf.shape[1])), 10.0 * scale, max_w=(img_w - 16))
      top_extra += t_buf.shape[0] + 8.0 * scale
  sub_txt = format_ct_summary(ct_data) if (subtitle is True) else (str(subtitle) if subtitle else '')
  if sub_txt:
    sub_fsz = max(8, int(round(11.0 * scale)))
    s_buf = _rasterize_vtk_string_rgba(sub_txt, font_reg, sub_fsz, rgb_u8=(70, 76, 88), bold=False)
    if (s_buf.shape[1] > img_w - 24) and ('   |   ' in sub_txt):
      parts = sub_txt.split('   |   ')
      mid = max(1, (len(parts) + 1) // 2)
      sub_lines = ['   |   '.join(parts[:mid]), '   |   '.join(parts[mid:])]
    else:
      sub_lines = [sub_txt]
    for sl_txt in sub_lines:
      sl_buf = s_buf if (len(sub_lines) == 1) else _rasterize_vtk_string_rgba(sl_txt, font_reg, sub_fsz, rgb_u8=(70, 76, 88), bold=False)
      if (sl_buf.size > 0):
        _blit_top(sl_buf, max(8.0, 0.5 * (img_w - sl_buf.shape[1])), 10.0 * scale + top_extra, max_w=(img_w - 16))
        top_extra += sl_buf.shape[0] + 5.0 * scale
    top_extra += 5.0 * scale

  labels = list(ct_data['labels'])
  n = len(labels)
  lbl_fsz = max(8, min(14, int(round((14.0 - (n // 10)) * scale))))
  lbl_imgs = [_rasterize_vtk_string_rgba(lbl, font_reg, lbl_fsz, rgb_u8=(32, 36, 44), bold=False) for lbl in labels]
  max_lbl_w = float(max((im.shape[1] for im in lbl_imgs if im.size), default=24))
  max_lbl_h = float(max((im.shape[0] for im in lbl_imgs if im.size), default=14))
  vertical_top = (n > 6) or (max_lbl_w > 54.0 * scale)

  left_lbl_w = min(140.0 * scale, max(38.0 * scale, max_lbl_w + 10.0 * scale))
  top_lbl_h = min(120.0 * scale, max(30.0 * scale, (max_lbl_w + 10.0 * scale) if vertical_top else (max_lbl_h + 10.0 * scale)))
  ax_title_fsz = max(9, int(round(13.0 * scale)))
  part_title_buf = _rasterize_vtk_string_rgba('Particle (B)', font_bold, ax_title_fsz, rgb_u8=(40, 46, 58), bold=True)
  hole_title_buf = _rot90_ccw(_rasterize_vtk_string_rgba('Hole (A)', font_bold, ax_title_fsz, rgb_u8=(40, 46, 58), bold=True))

  axis_title_w = float(hole_title_buf.shape[1] if hole_title_buf.size else 18) + 10.0 * scale
  axis_title_h = float(part_title_buf.shape[0] if part_title_buf.size else 18) + 8.0 * scale
  bar_thick = 46.0 * scale
  bar_gap = 10.0 * scale
  cbar_gap = 28.0 * scale
  cbar_w = max(12.0, 16.0 * scale)
  cbar_lbl_w = 62.0 * scale
  pad = 14.0 * scale

  left_m = pad + axis_title_w + left_lbl_w
  top_m = pad + top_extra + axis_title_h + top_lbl_h
  right_m = pad + bar_gap + bar_thick + cbar_gap + cbar_w + cbar_lbl_w
  bot_m = pad + bar_gap + bar_thick + 8.0 * scale

  avail_w = max(60.0, float(img_w) - left_m - right_m)
  avail_h = max(60.0, float(img_h) - top_m - bot_m)
  side = max(40.0, min(avail_w, avail_h))
  cell = side / float(n)
  x0 = left_m + max(0.0, 0.5 * (float(img_w) - (left_m + side + right_m)))
  y0 = top_m + max(0.0, 0.5 * (float(img_h) - (top_m + side + bot_m)))

  if normalized:
    disp_mat = 100.0 * np.asarray(ct_data['normalized'], dtype=np.float64)
    row_vals = 100.0 * np.asarray(ct_data['hole_fractions'], dtype=np.float64)
    col_vals = 100.0 * np.asarray(ct_data['particle_fractions'], dtype=np.float64)
    unit_title = u'% of Ω'
  else:
    disp_mat = np.asarray(ct_data['matrix'], dtype=np.float64)
    row_vals = np.asarray(ct_data['hole_populations'], dtype=np.float64)
    col_vals = np.asarray(ct_data['particle_populations'], dtype=np.float64)
    unit_title = u'Ω_AB'

  vmax = float(np.max(disp_mat)) if (disp_mat.size > 0) else 0.0
  scale_max = vmax if (vmax > 1e-12) else (100.0 if normalized else 1.0)
  norm_t = np.clip(disp_mat / scale_max, 0.0, 1.0)
  rgb_cells = omega_palette_rgb(norm_t, p_key)

  show_nums = bool(show_values) and (cell >= 24.0 * scale) and (n <= 24)
  val_fsz = max(7, min(12, int(round(cell * 0.25))))
  txt_cache = {}
  grid_rgba = np.array([210, 214, 222, 255], dtype=np.uint8)

  row_of_y = np.full(img_h, -1, dtype=np.int32)
  row_border_y = np.zeros(img_h, dtype=np.bool_)
  for r in range(n):
    ry = y0 + r * cell
    iy0 = max(0, int(round(ry)))
    iy1 = min(img_h, int(round(ry + cell)))
    if (iy1 > iy0):
      by0 = img_h - iy1
      by1 = img_h - iy0
      row_of_y[by0:by1] = r
      row_border_y[by0] = True
      row_border_y[by1 - 1] = True

  col_of_x = np.full(img_w, -1, dtype=np.int32)
  col_border_x = np.zeros(img_w, dtype=np.bool_)
  for c in range(n):
    cx = x0 + c * cell
    ix0 = max(0, int(round(cx)))
    ix1 = min(img_w, int(round(cx + cell)))
    if (ix1 > ix0):
      col_of_x[ix0:ix1] = c
      col_border_x[ix0] = True
      col_border_x[ix1 - 1] = True

  ys_valid = np.flatnonzero(row_of_y >= 0)
  xs_valid = np.flatnonzero(col_of_x >= 0)
  if (ys_valid.size > 0) and (xs_valid.size > 0):
    yb0, yb1 = int(ys_valid[0]), int(ys_valid[-1]) + 1
    xb0, xb1 = int(xs_valid[0]), int(xs_valid[-1]) + 1
    rgba_cells = np.empty((n, n, 4), dtype=np.uint8)
    rgba_cells[:, :, :3] = np.clip(np.rint(rgb_cells * 255.0), 0, 255).astype(np.uint8)
    rgba_cells[:, :, 3] = 255
    sub_cells = rgba_cells[row_of_y[yb0:yb1, np.newaxis], col_of_x[np.newaxis, xb0:xb1]]
    bmask = row_border_y[yb0:yb1, np.newaxis] | col_border_x[np.newaxis, xb0:xb1]
    sub_cells[bmask] = grid_rgba
    canvas[yb0:yb1, xb0:xb1] = sub_cells

  if show_nums:
    thr_txt = 0.1 if normalized else 0.001
    rs_nz, cs_nz = np.nonzero(disp_mat >= thr_txt)
    for idx_nz in range(rs_nz.size):
      r = int(rs_nz[idx_nz])
      c = int(cs_nz[idx_nz])
      val = float(disp_mat[r, c])
      if normalized:
        v_str = '{0:.0f}'.format(val) if (((val >= 9.95) and (cell < 54.0 * scale)) or (cell < 34.0 * scale)) else '{0:.1f}'.format(val)
      else:
        v_str = '{0:.2f}'.format(val) if (cell < 44.0 * scale) else '{0:.3f}'.format(val)
      rc, gc, bc = rgb_cells[r, c]
      lum = 0.299 * rc + 0.587 * gc + 0.114 * bc
      fg = (248, 249, 252) if (lum < 0.52) else (22, 25, 32)
      ck = (v_str, fg)
      vb = txt_cache.get(ck)
      if (vb is None):
        vb = _rasterize_vtk_string_rgba(v_str, font_reg, val_fsz, rgb_u8=fg, bold=False)
        txt_cache[ck] = vb
      if vb.size:
        cx = x0 + c * cell
        ry = y0 + r * cell
        _blit_top(vb, cx + 0.5 * (cell - vb.shape[1]), ry + 0.5 * (cell - vb.shape[0]))

  _stroke_top(x0, y0, side, side, np.array([70, 76, 88, 255], dtype=np.uint8), lw=max(1, int(round(1.4 * scale))))

  # Row & column labels + axis titles
  step_lbl = 1 if (cell >= 12.0) else max(1, int(math.ceil(12.0 / max(cell, 1.0))))
  for r in range(0, n, step_lbl):
    im = lbl_imgs[r]
    if im.size:
      ry = y0 + r * cell
      _blit_top(im, x0 - 6.0 * scale - min(im.shape[1], left_lbl_w), ry + 0.5 * (cell - im.shape[0]), max_w=left_lbl_w)

  for c in range(0, n, step_lbl):
    im = lbl_imgs[c]
    if im.size:
      cx = x0 + c * cell
      if vertical_top:
        im_v = _rot90_ccw(im)
        _blit_top(im_v, cx + 0.5 * (cell - im_v.shape[1]), y0 - 6.0 * scale - im_v.shape[0])
      else:
        _blit_top(im, cx + 0.5 * (cell - im.shape[1]), y0 - 6.0 * scale - im.shape[0])

  if part_title_buf.size:
    _blit_top(part_title_buf, x0 + 0.5 * (side - part_title_buf.shape[1]), y0 - top_lbl_h - part_title_buf.shape[0] - 8.0 * scale)
  if hole_title_buf.size:
    _blit_top(hole_title_buf, x0 - left_lbl_w - hole_title_buf.shape[1] - 12.0 * scale, y0 + 0.5 * (side - hole_title_buf.shape[0]))

  # Marginal population bars (right: Hole q_h, bottom: Particle q_p)
  max_marg = max(float(np.max(row_vals)) if row_vals.size else 0.0,
                 float(np.max(col_vals)) if col_vals.size else 0.0, 1e-12)
  bx0 = x0 + side + bar_gap
  _fill_top(bx0, y0, bar_thick, side, np.array([238, 240, 245, 255], dtype=np.uint8))
  _stroke_top(bx0, y0, bar_thick, side, np.array([195, 200, 210, 255], dtype=np.uint8), lw=1)
  hole_bar_rgba = np.array([217, 108, 67, 255], dtype=np.uint8)
  for r in range(n):
    fr = min(1.0, max(0.0, float(row_vals[r]) / max_marg))
    if (fr > 0.0):
      _fill_top(bx0, y0 + r * cell + 1.0, bar_thick * fr, max(1.0, cell - 2.0), hole_bar_rgba)
  qh_buf = _rasterize_vtk_string_rgba('q_h', font_bold, max(8, int(round(10.0 * scale))), rgb_u8=(135, 58, 28), bold=True)
  if qh_buf.size:
    _blit_top(qh_buf, bx0 + 0.5 * (bar_thick - qh_buf.shape[1]), y0 - qh_buf.shape[0] - 5.0 * scale)

  py0 = y0 + side + bar_gap
  _fill_top(x0, py0, side, bar_thick, np.array([238, 240, 245, 255], dtype=np.uint8))
  _stroke_top(x0, py0, side, bar_thick, np.array([195, 200, 210, 255], dtype=np.uint8), lw=1)
  part_bar_rgba = np.array([46, 125, 184, 255], dtype=np.uint8)
  for c in range(n):
    fc = min(1.0, max(0.0, float(col_vals[c]) / max_marg))
    if (fc > 0.0):
      _fill_top(x0 + c * cell + 1.0, py0, max(1.0, cell - 2.0), bar_thick * fc, part_bar_rgba)
  qp_buf = _rasterize_vtk_string_rgba('q_p', font_bold, max(8, int(round(10.0 * scale))), rgb_u8=(28, 86, 136), bold=True)
  if qp_buf.size:
    _blit_top(qp_buf, bx0 + 2.0 * scale, py0 + 2.0 * scale)

  # Colorbar on far right
  cb_x = bx0 + bar_thick + cbar_gap
  cb_ix0 = max(0, int(round(cb_x)))
  cb_ix1 = min(img_w, int(round(cb_x + cbar_w)))
  cb_iy0 = max(0, int(round(y0)))
  cb_iy1 = min(img_h, int(round(y0 + side)))
  if (cb_ix1 > cb_ix0) and (cb_iy1 > cb_iy0):
    cb_h = cb_iy1 - cb_iy0
    ts_bar = np.linspace(0.0, 1.0, cb_h)
    rgb_bar = np.clip(np.rint(omega_palette_rgb(ts_bar, p_key) * 255.0), 0, 255).astype(np.uint8)
    rgba_bar = np.empty((cb_h, 4), dtype=np.uint8)
    rgba_bar[:, :3] = rgb_bar
    rgba_bar[:, 3] = 255
    canvas[(img_h - cb_iy1):(img_h - cb_iy0), cb_ix0:cb_ix1] = rgba_bar[:, np.newaxis, :]
  _stroke_top(cb_x, y0, cbar_w, side, np.array([80, 86, 98, 255], dtype=np.uint8), lw=1)

  ut_buf = _rasterize_vtk_string_rgba(unit_title, font_bold, max(8, int(round(11.0 * scale))), rgb_u8=(40, 46, 58), bold=True)
  if ut_buf.size:
    _blit_top(ut_buf, cb_x - 2.0 * scale, y0 - ut_buf.shape[0] - 5.0 * scale)

  tick_fsz = max(8, int(round(10.5 * scale)))
  tick_rgba = np.array([80, 86, 98, 255], dtype=np.uint8)
  for k_t in range(5):
    frac_t = float(k_t) / 4.0
    ty = y0 + side * (1.0 - frac_t)
    tval = frac_t * scale_max
    _fill_top(cb_x + cbar_w, ty, 4.0 * scale, 1.0, tick_rgba)
    if normalized:
      t_str = '{0:.0f}%'.format(tval) if (scale_max >= 40.0) else '{0:.1f}%'.format(tval)
    else:
      t_str = '{0:.3g}'.format(tval)
    t_str = t_str.replace('-', u'−')
    tk_buf = _rasterize_vtk_string_rgba(t_str, font_reg, tick_fsz, rgb_u8=(40, 46, 58), bold=False)
    if tk_buf.size:
      _blit_top(tk_buf, cb_x + cbar_w + 6.0 * scale, ty - 0.5 * tk_buf.shape[0])

  out_vtk = vtk.vtkImageData()
  out_vtk.SetDimensions(img_w, img_h, 1)
  if transparent:
    flat_out = np.ascontiguousarray(canvas.reshape(-1, 4))
  else:
    flat_out = np.ascontiguousarray(canvas[:, :, :3].reshape(-1, 3))
  sc = numpy_support.numpy_to_vtk(flat_out, deep=1, array_type=vtk.VTK_UNSIGNED_CHAR)
  out_vtk.GetPointData().SetScalars(sc)
  writer = vtk.vtkPNGWriter()
  writer.SetFileName(str(filename))
  writer.SetCompressionLevel(5)
  writer.SetInputData(out_vtk)
  writer.Write()
  return filename
