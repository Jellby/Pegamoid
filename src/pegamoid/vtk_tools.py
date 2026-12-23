################################################################################
# VTK shader, filter, and pipeline utilities for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import sys
import types


def _build_vtk_namespace():
  if ('vtk' in sys.modules):
    import vtk as _vtk_full
    from vtk.util import numpy_support as _np_sup
    return (_vtk_full, _np_sup)
  try:
    import vtkmodules.vtkRenderingUI
    import vtkmodules.vtkRenderingOpenGL2
    import vtkmodules.vtkDomainsChemistryOpenGL2
    import vtkmodules.vtkInteractionStyle
    import vtkmodules.vtkInteractionWidgets
    import vtkmodules.vtkRenderingFreeType
    import vtkmodules.vtkCommonCore as _cc
    import vtkmodules.vtkCommonMath as _cm
    import vtkmodules.vtkCommonTransforms as _ct
    import vtkmodules.vtkCommonDataModel as _cdm
    import vtkmodules.vtkCommonExecutionModel as _cem
    import vtkmodules.vtkFiltersCore as _fc
    import vtkmodules.vtkFiltersGeneral as _fg
    import vtkmodules.vtkFiltersFlowPaths as _ffp
    import vtkmodules.vtkFiltersModeling as _fm
    import vtkmodules.vtkFiltersSources as _fs
    import vtkmodules.vtkFiltersProgrammable as _fp
    import vtkmodules.vtkImagingCore as _ic
    import vtkmodules.vtkDomainsChemistry as _dc
    import vtkmodules.vtkRenderingCore as _rc
    import vtkmodules.vtkRenderingUI as _rui
    import vtkmodules.vtkRenderingOpenGL2 as _rogl
    import vtkmodules.vtkRenderingAnnotation as _ra
    import vtkmodules.vtkRenderingLabel as _rl
    import vtkmodules.vtkInteractionStyle as _is
    import vtkmodules.vtkInteractionWidgets as _iw
    from vtkmodules.util import numpy_support as _np_sup
    from vtkmodules.util.misc import calldata_type as _calldata_type

    class _LazyVTKModule(types.ModuleType):
      _all_loaded = False

      def __getattr__(self, name):
        if name.startswith('__') and name.endswith('__'):
          raise AttributeError(name)
        for mod_name in ('vtkmodules.vtkIOImage', 'vtkmodules.vtkIOExport'):
          try:
            sub = __import__(mod_name, fromlist=[name])
            if hasattr(sub, name):
              val = getattr(sub, name)
              self.__dict__[name] = val
              return val
          except ImportError:
            pass
        if (not self._all_loaded):
          self._all_loaded = True
          import vtkmodules.all as _vall
          for k, v in _vall.__dict__.items():
            if not k.startswith('_'):
              self.__dict__.setdefault(k, v)
          if (name in self.__dict__):
            return self.__dict__[name]
        raise AttributeError("module 'vtk' has no attribute {0!r}".format(name))

    ns = _LazyVTKModule('pegamoid._vtk')
    ns.calldata_type = _calldata_type
    for sub in (_cc, _cm, _ct, _cdm, _cem, _fc, _fg, _ffp, _fm, _fs, _fp, _ic, _dc, _rc, _rui, _rogl, _ra, _rl, _is, _iw):
      for k, v in sub.__dict__.items():
        if not k.startswith('_'):
          ns.__dict__[k] = v
    return (ns, _np_sup)
  except ImportError:
    import vtk as _vtk_full
    from vtk.util import numpy_support as _np_sup
    return (_vtk_full, _np_sup)


vtk, numpy_support = _build_vtk_namespace()

_vtk_orig_output_window = None
_vtk_err_observer_tag = None
_vtk_err_observer_win = None
_vtk_err_callback = None


def configure_vtk_diagnostics(debug=False):
  """Hide non-error VTK diagnostics unless ``debug`` is True, keeping VTK errors visible."""
  global _vtk_orig_output_window, _vtk_err_observer_tag, _vtk_err_observer_win, _vtk_err_callback
  try:
    vtk.vtkObject.GlobalWarningDisplayOn()
  except Exception:
    pass
  if hasattr(vtk, 'vtkLogger'):
    try:
      level = vtk.vtkLogger.VERBOSITY_INFO if debug else vtk.vtkLogger.VERBOSITY_ERROR
      vtk.vtkLogger.SetStderrVerbosity(level)
    except Exception:
      pass
    try:
      ow = vtk.vtkOutputWindow.GetInstance()
      if (ow is not None):
        if debug and hasattr(ow, 'SetDisplayModeToDefault'):
          ow.SetDisplayModeToDefault()
        elif (not debug) and hasattr(ow, 'SetDisplayModeToNever'):
          ow.SetDisplayModeToNever()
    except Exception:
      pass
    return

  # Legacy VTK (without vtkLogger): keep only ErrorEvent messages on stderr when not debugging
  try:
    ow = vtk.vtkOutputWindow.GetInstance()
    if debug:
      if (_vtk_err_observer_win is not None) and (_vtk_err_observer_tag is not None):
        try:
          _vtk_err_observer_win.RemoveObserver(_vtk_err_observer_tag)
        except Exception:
          pass
      _vtk_err_observer_tag = None
      _vtk_err_observer_win = None
      _vtk_err_callback = None
      if (_vtk_orig_output_window is not None):
        vtk.vtkOutputWindow.SetInstance(_vtk_orig_output_window)
        ow = _vtk_orig_output_window
        _vtk_orig_output_window = None
      if (ow is not None) and hasattr(ow, 'SetDisplayModeToDefault'):
        ow.SetDisplayModeToDefault()
    else:
      if (_vtk_err_observer_win is not None) and (_vtk_err_observer_tag is not None):
        return
      if (ow is not None) and hasattr(ow, 'SetDisplayModeToNever'):
        target_ow = ow
        target_ow.SetDisplayModeToNever()
      else:
        _vtk_orig_output_window = ow
        target_ow = vtk.vtkStringOutputWindow()
        vtk.vtkOutputWindow.SetInstance(target_ow)

      def _on_vtk_error(obj, ev, calldata=''):
        if calldata:
          try:
            sys.stderr.write(str(calldata))
            if (not str(calldata).endswith('\n')):
              sys.stderr.write('\n')
            sys.stderr.flush()
          except Exception:
            pass

      cb = vtk.calldata_type(vtk.VTK_STRING)(_on_vtk_error) if hasattr(vtk, 'calldata_type') else _on_vtk_error
      _vtk_err_callback = cb
      _vtk_err_observer_win = target_ow
      _vtk_err_observer_tag = target_ow.AddObserver('ErrorEvent', cb)
  except Exception:
    pass


from pegamoid import is_debug as _pegamoid_is_debug
configure_vtk_diagnostics(debug=_pegamoid_is_debug())

IMAGE_CONTOUR_TYPES = (
  (vtk.vtkFlyingEdges3D, vtk.vtkContourFilter)
  if hasattr(vtk, 'vtkFlyingEdges3D')
  else (vtk.vtkContourFilter,)
)


def make_image_contour_filter():
  if hasattr(vtk, 'vtkFlyingEdges3D'):
    fe = vtk.vtkFlyingEdges3D()
    fe.ComputeNormalsOn()
    fe.ComputeGradientsOff()
    fe.ComputeScalarsOn()
    if hasattr(fe, 'InterpolateAttributesOn'):
      fe.InterpolateAttributesOn()
    return fe
  return vtk.vtkContourFilter()


# Wrapper to set VTK opacity, with a couple of workarounds
def set_opacity_wrapper(obj, val):
  if os.environ.get('PEGAMOID_DISABLE_OPACITY', None):
    # When opacity does not work correctly, set to 1 (except when intended to be 0)
    if val < 1e-6:
      obj.GetProperty().SetOpacity(0)
    else:
      obj.GetProperty().SetOpacity(1)
  else:
    # Set it always lower than 1, to make sure textures with transparency work correctly
    obj.GetProperty().SetOpacity(min(1-1e-6, val))


def get_input_type(mapper, algtype):
  obj = mapper
  while (not isinstance(obj, algtype)):
    obj = obj.GetInputAlgorithm()
  return obj


# Fix for VTK bug 17715
class vtkRenameArrayFilter(vtk.vtkProgrammableFilter):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.idx = None
    self.name = None
    self.SetExecuteMethod(self.rename_array)
  def SetIndex(self, idx):
    self.idx = idx
  def SetName(self, name):
    self.name = name
  def rename_array(self):
    input = self.GetInput()
    output = self.GetOutput()
    output.ShallowCopy(input)
    pd = output.GetPointData()
    if (self.name == 'Normals') and (pd.GetNormals() is not None):
      pd.GetNormals().SetName(self.name)
    elif (self.idx is not None) and (pd.GetNumberOfArrays() >= self.idx+1):
      pd.GetArray(self.idx).SetName(self.name)


# A shader with angle-of-incidence (aoi) dependent transparency
# (not affecting specular highlights)
#
# The basic formula here is:
#
#   aoi_opacity = p*x / ((p-1)*x + 1)
#
# where x is the angle normalized to [0,1] between the surface normal
# and the camera and p >= 0 is a parameter. This maps the range [0,1] into
# [0,1], with the property that the slope at 0 is p and at 1 it is 1/p.
# It is also a "symmetric" function in the sense that if f(x) = y, then
# f(1-y) = 1-x.
#   If abs(fresnelPower) = 0, aoi_opacity = 1
#   If abs(fresnelPower) ∈ (0,1], p = aoiPower
#   If abs(fresnelPower) ∈ (1,2], p = 1/(2-aoiPower)
# This latter part allows mapping the [2,1) range "symmetric" to (0,1],
# such that if the slopes at 0 and 1 for fresnelPower = 1-d are 1-d and
# 1/(1-d), the slopes for fresnelPower = 1+d are 1/(1-d) and 1-d.
#   If fresnelPower < 0, the results are inverted: p -> 1/p, y -> 1-y.
try:
  # VTK >= 9.0
  ShaderClass = vtk.vtkOpenGLShaderProperty
except AttributeError:
  # VTK < 9.0
  ShaderClass = vtk.vtkOpenGLPolyDataMapper


REP_POINTS = 0
REP_WIREFRAME = 1
REP_SURFACE = 2
REP_VOLUME = 3

VOL_INTERP_NONE = 0
VOL_INTERP_LINEAR = 1
VOL_INTERP_CUBIC = 2


def aoi_shader_supported(representation, interpolation, vtk_major=None):
  """Return whether AOIShader can shade the given representation/interpolation.

  Volume rendering (REP_VOLUME == 3) does not use polydata shaders.
  Point primitives (VTK_POINTS == 0) have no faces to synthesize flat normals
  under flat shading (VTK_FLAT == 0), and VTK < 9 does not light point
  primitives at all; fall back to VTK's built-in shading in those cases.
  """
  if (representation is None):
    return True
  rep_i = int(representation)
  if (rep_i == REP_VOLUME):
    return False
  if (rep_i != REP_POINTS):
    return True
  if (vtk_major is None):
    vtk_major = vtk.vtkVersion().GetVTKMajorVersion()
  if (int(vtk_major) < 9):
    return False
  return (interpolation is not None) and (int(interpolation) != 0)


class AOIShader(ShaderClass):
  _SHADER_REPLACEMENTS = (
    (
      '//VTK::Color::Dec',
      '''\
//VTK::Color::Dec
#define PI2 1.57079632679
uniform float diffusePowerUniform;
uniform float specularMultUniform;
uniform float fresnelPowerUniform;
uniform float transparencyUniform;
uniform float modelShiftUniform;
uniform sampler2D pg_bgTex;
uniform sampler2D pg_bgDepth;
uniform vec2 pg_invWinSize;
uniform vec4 pg_projA;
uniform vec2 pg_projB;
uniform float pg_refractUniform;
uniform float pg_blurUniform;
uniform float pg_useBgRefractUniform;
uniform float pg_refractOpacityUniform;
float p = clamp(abs(fresnelPowerUniform), 0.0, 2.0);

float pg_hash(vec2 co) {
  return fract(sin(dot(co, vec2(127.1, 311.7))) * 43758.5453);
}

float pg_winToEyeZ(float winZ) {
  float ndcZ = (2.0 * winZ - gl_DepthRange.near - gl_DepthRange.far) / max(gl_DepthRange.diff, 1e-6);
  float denom = pg_projA.z - ndcZ * pg_projB.x;
  return (ndcZ * pg_projB.y - pg_projA.w) / ((abs(denom) > 1e-12) ? denom : 1e-12);
}

vec2 pg_eyeToUv(vec3 eyeP) {
  float cw = pg_projB.x * eyeP.z + pg_projB.y;
  float invW = 1.0 / max(abs(cw), 1e-12);
  return vec2(pg_projA.x * eyeP.x, pg_projA.y * eyeP.y) * invW * 0.5 + 0.5;
}

float rgb2luma(in vec3 Color) {
  return dot(Color, vec3(0.299, 0.587, 0.114));
}

float transparency(in vec3 vNorm, in vec3 vCam) {
  if (transparencyUniform < 1e-20) {
    return 0.0;
  } else {
    float x, aoiop;
    float cosAngle = clamp(dot(vNorm, vCam), 0.0, 1.0);
    if (abs(cosAngle) < 0.75) {
      x = clamp(abs(acos(cosAngle)/PI2), 0.0, 1.0);
    } else {
      // sine is more accurate for small angles
      float sinAngle = clamp(length(cross(vNorm, vCam)), 0.0, 1.0);
      x = clamp(abs(asin(sinAngle)/PI2), 0.0, 1.0);
    }
    if (p < 1e-20) {
      aoiop = 0.0;
    } else if (p > 1.0) {
      if (fresnelPowerUniform < 0.0) {;
        aoiop = (x - 1.0) / ((p - 1.0) * x - 1.0);
      } else {
        aoiop = x / ((p - 1.0) * x - (p - 2.0));
      }
    } else {
      if (fresnelPowerUniform < 0.0) {;
        aoiop = p * (x - 1.0) / ((p - 1.0) * x - p);
      } else {
        aoiop = p * x / ((p - 1.0) * x + 1.0);
      }
    }
    return clamp(transparencyUniform * (1.0 - aoiop), 0.0, 1.0);
  }
}
''',
    ),
    (
      '//VTK::Light::Dec',
      '''\
//VTK::Light::Dec

vec3 slerp(in vec3 Vec1, in vec3 Vec2, in float t) {
  float cosAngle = clamp(dot(Vec1, Vec2), 0.0, 1.0);
  if (abs(t) < 1e-4) return Vec1;
  if (abs(1.0 - t) < 1e-4) return Vec2;
  if (1.0 - abs(cosAngle) < 1e-4) {
    if (t < 0.5) {
      return Vec1;
    } else {
      return Vec2;
    }
  }
  float Omega = acos(cosAngle);
  vec3 vOut = sin((1.0 - t) * Omega) * Vec1 + sin(t * Omega) * Vec2;
  return normalize(vOut);
}

vec2 light_components(in vec3 vNorm, in vec3 vLight, in vec3 vCam, in vec3 cLight) {
  const float f = -0.5/1.2;
  vec2 cOut;
  float cosAngle;
  // Diffuse component
  cosAngle = clamp(dot(vNorm, vLight), 0.0, 1.0);
  cOut.x = pow(cosAngle, clamp(diffusePowerUniform, 1.0e-6, 1.0));
  // Specular component, interpolated according to model
  vec3 vInt = slerp(vCam, vNorm, modelShiftUniform);
  cosAngle = clamp(dot(reflect(-vLight, vNorm), vInt), 0.0, 1.0);
  cOut.y = pow(cosAngle, specularPowerUniform) + f * modelShiftUniform * pow(cosAngle, 0.25*specularPowerUniform);
  return cOut * rgb2luma(cLight); // color ignored, only luminosity matters
}
''',
    ),
    (
      '//VTK::Light::Impl',
      '''\
//VTK::Light_Replaced::Impl
  vec3 vCamera = normalize(-vertexVC.xyz);
  vec2 fact = light_components(normalVCVSOutput, -lightDirectionVC0, vCamera, lightColor0)
            + light_components(normalVCVSOutput, -lightDirectionVC1, vCamera, lightColor1)
            + light_components(normalVCVSOutput, -lightDirectionVC2, vCamera, lightColor2);
  vec3 diffuse = fact.x * diffuseColor;
  vec3 specular = fact.y * specularColor * specularMultUniform;
  vec3 color = ambientColor + diffuse + specular;
  float alpha = 1.0;
  // Opacity component, interpolated according to model
  if (transparencyUniform >= 1e-20) {
    float aoi_alpha;
    float ibv_alpha;
    if (modelShiftUniform < 1.0) {
      aoi_alpha = 1.0 - transparency(normalVCVSOutput, vCamera);
    }
    if (modelShiftUniform > 0.0) {
      float diff = 1.0 - fact.x * diffuseIntensity;
      ibv_alpha = (1.0 - transparencyUniform * diff) / clamp(abs(dot(normalVCVSOutput, vCamera)), 0.1, 1.0);
      ibv_alpha = clamp(ibv_alpha, 0.0, 1.0);
      if (!gl_FrontFacing) ibv_alpha = 5e-2;
    }
    if (modelShiftUniform == 1.0) {
      alpha = ibv_alpha;
    } else if (modelShiftUniform == 0.0) {
      alpha = aoi_alpha;
    } else {
      alpha = mix(aoi_alpha, ibv_alpha, modelShiftUniform);
    }
    color += (1.0 - modelShiftUniform) * (1.0 - alpha) * specular;
    alpha += (1.0 - modelShiftUniform) * clamp(rgb2luma(specular), 0.0, 1.0);
  }
  float effAlpha = clamp(alpha * opacityUniform, 0.0, 1.0);
  if (pg_useBgRefractUniform > 0.5) {
    float pg_op = clamp(pg_refractOpacityUniform, 0.0, 1.0);
    float pg_effA = clamp(alpha * pg_op, 0.0, 1.0);
    if (pg_effA < 0.999) {
      float pg_vis = clamp(pg_op * 5.0, 0.0, 1.0);
      vec2 pg_uv = gl_FragCoord.xy * pg_invWinSize;
      vec2 pg_uvC = clamp(pg_uv, vec2(0.001), vec2(0.999));
      float pg_minDim = min(1.0 / max(pg_invWinSize.x, 1e-6), 1.0 / max(pg_invWinSize.y, 1e-6));
      vec3 pg_P0 = vertexVC.xyz;
      vec3 pg_vInto = (pg_projB.y > 0.5) ? vec3(0.0, 0.0, -1.0) : normalize(pg_P0);
      vec3 pg_vN = normalize(normalVCVSOutput);
      float pg_cosI = clamp(dot(pg_vN, -pg_vInto), 0.0, 1.0);
      float pg_clipW0 = max(abs(pg_projB.x * pg_P0.z + pg_projB.y), 1e-6);
      float pg_eyeScale = min(2.0 / max(abs(pg_projA.x), 1e-6), 2.0 / max(abs(pg_projA.y), 1e-6)) * pg_clipW0;
      vec2 pg_bend = -pg_vN.xy * pg_cosI * pg_refractUniform * pg_vis * 0.45;
      vec2 pg_uvOff = pg_uvC;
      float pg_cD = texture2D(pg_bgDepth, pg_uvC).r;
      float pg_cGap = (pg_cD < 0.9999) ? max(pg_P0.z - pg_winToEyeZ(pg_cD), 0.0) : 10.0;
      float pg_blurGap = smoothstep(0.05, 0.75, pg_cGap);
      if (dot(pg_bend, pg_bend) > 1e-10) {
        vec3 pg_rayD = vec3(pg_vInto.xy + pg_bend, pg_vInto.z);
        float pg_dCap = 0.28 * pg_eyeScale;
        float pg_dBg = min(1.8, 0.14 * pg_eyeScale);
        float pg_d0 = (pg_cD < 0.9999) ? (smoothstep(0.05, 0.35, pg_cGap) * min(pg_cGap, pg_dCap)) : pg_dBg;
        vec2 pg_u1 = (pg_d0 > 1e-4) ? clamp(pg_eyeToUv(pg_P0 + pg_d0 * pg_rayD), vec2(0.001), vec2(0.999)) : pg_uvC;
        float pg_sD1 = texture2D(pg_bgDepth, pg_u1).r;
        if (pg_sD1 < 0.9999) {
          float pg_g1 = pg_P0.z - pg_winToEyeZ(pg_sD1);
          vec2 pg_dStep = pg_u1 - pg_uvC;
          float pg_dLen = length(pg_dStep);
          bool pg_fgRim = false;
          if (pg_dLen > 1e-6) {
            vec2 pg_uIn = clamp(pg_u1 + (pg_dStep / pg_dLen) * 2.5 * pg_invWinSize, vec2(0.001), vec2(0.999));
            float pg_dIn = texture2D(pg_bgDepth, pg_uIn).r;
            if (pg_dIn < 0.9999 && (pg_P0.z - pg_winToEyeZ(pg_dIn)) <= 0.04) {
              pg_fgRim = true;
            }
          }
          if (pg_g1 > 0.12 && !pg_fgRim) {
            pg_uvOff = pg_u1;
            pg_blurGap = smoothstep(0.05, 0.75, pg_g1);
          }
        } else {
          pg_uvOff = pg_u1;
          pg_blurGap = 1.0;
        }
      }
      float pg_rad = pg_blurUniform * pg_vis * pg_blurGap * 14.0 * clamp(pg_minDim / 600.0, 0.5, 4.0);
      vec3 pg_bgCol = vec3(0.0);
      if (pg_rad > 0.25) {
        float pg_ang0 = pg_hash(gl_FragCoord.xy) * 6.2831853;
        float pg_wSum = 0.0;
        for (int pg_k = 0; pg_k < 16; pg_k++) {
          float pg_r = sqrt((float(pg_k) + 0.5) / 16.0) * pg_rad;
          float pg_a = pg_ang0 + float(pg_k) * 2.3999632;
          vec2 pg_sUv = clamp(pg_uvOff + vec2(cos(pg_a), sin(pg_a)) * pg_r * pg_invWinSize, vec2(0.001), vec2(0.999));
          float pg_sD = texture2D(pg_bgDepth, pg_sUv).r;
          if (pg_sD >= gl_FragCoord.z - 2e-4) {
            pg_bgCol += texture2D(pg_bgTex, pg_sUv).rgb;
            pg_wSum += 1.0;
          }
        }
        pg_bgCol = (pg_wSum > 0.0) ? (pg_bgCol / pg_wSum) : texture2D(pg_bgTex, pg_uvOff).rgb;
      } else {
        vec2 pg_ht = 0.5 * pg_invWinSize;
        float pg_dMin = min(
          min(texture2D(pg_bgDepth, clamp(pg_uvOff + vec2(-pg_ht.x, -pg_ht.y), vec2(0.001), vec2(0.999))).r,
              texture2D(pg_bgDepth, clamp(pg_uvOff + vec2( pg_ht.x, -pg_ht.y), vec2(0.001), vec2(0.999))).r),
          min(texture2D(pg_bgDepth, clamp(pg_uvOff + vec2(-pg_ht.x,  pg_ht.y), vec2(0.001), vec2(0.999))).r,
              texture2D(pg_bgDepth, clamp(pg_uvOff + vec2( pg_ht.x,  pg_ht.y), vec2(0.001), vec2(0.999))).r)
        );
        float pg_dCur = texture2D(pg_bgDepth, pg_uvOff).r;
        vec2 pg_fUv = (pg_dMin < pg_dCur - 1e-3) ? ((floor(pg_uvOff / pg_invWinSize) + 0.5) * pg_invWinSize) : pg_uvOff;
        pg_bgCol = texture2D(pg_bgTex, clamp(pg_fUv, vec2(0.001), vec2(0.999))).rgb;
      }
      fragOutput0 = vec4(mix(pg_bgCol, color, pg_effA), 1.0);
    } else {
      fragOutput0 = vec4(color, 1.0);
    }
  } else {
    fragOutput0 = vec4(color, effAlpha);
  }
''',
    ),
  )

  def __init__(self, *args, **kwargs):
    self.texture = kwargs.pop('texture', None)
    enabled = kwargs.pop('enabled', True)
    super().__init__(*args, **kwargs)
    self.DiffusePower = 1.0
    self.SpecularMult = 1.0
    self.Transparency = 0.0
    self.Fresnel = 0.0
    self.ModelShift = 0.0
    self.Refraction = 0.0
    self.Blur = 0.0
    self._bg_capture = None
    self._refract_pass = False
    self._refract_opacity = 1.0
    self._refract_proj_a = (1.0, 1.0, -1.0, -1.0)
    self._refract_proj_b = (-1.0, 0.0)
    self._aoi_enabled = False
    if enabled:
      self.set_enabled(True)

  @property
  def enabled(self):
    return self._aoi_enabled

  def set_bg_capture(self, bg_capture):
    self._bg_capture = bg_capture

  def set_refract_pass(self, active, opacity=1.0, proj_a=None, proj_b=None):
    self._refract_pass = bool(active)
    self._refract_opacity = float(opacity)
    if (proj_a is not None):
      self._refract_proj_a = tuple(float(v) for v in proj_a)
    if (proj_b is not None):
      self._refract_proj_b = tuple(float(v) for v in proj_b)

  def _apply_replacements(self):
    for tag, code in self._SHADER_REPLACEMENTS:
      self.AddShaderReplacement(vtk.vtkShader.Fragment, tag, True, code, False)

  def _clear_replacements(self):
    if hasattr(self, 'ClearAllShaderReplacements'):
      self.ClearAllShaderReplacements()
    else:
      for tag, _ in self._SHADER_REPLACEMENTS:
        self.ClearShaderReplacement(vtk.vtkShader.Fragment, tag, True)

  def set_enabled(self, enabled):
    enabled = bool(enabled)
    if (enabled == self._aoi_enabled):
      return
    if enabled:
      self._apply_replacements()
    else:
      self._clear_replacements()
    self._aoi_enabled = enabled
    self.Modified()

  @vtk.calldata_type(vtk.VTK_OBJECT)
  def update_shader(self, caller, event, program):
    if (not self._aoi_enabled):
      return
    try:
      self.DiffusePower = self.texture.dpower
      self.SpecularMult = max(self.texture.specular, 1.0)
      self.Transparency = self.texture.transparency
      self.Fresnel = self.texture.fresnel
      self.ModelShift = self.texture.shift
    except Exception:
      pass
    try:
      self.Refraction = max(0.0, float(getattr(self.texture, 'refraction', 0.0) or 0.0))
      self.Blur = max(0.0, float(getattr(self.texture, 'blur', 0.0) or 0.0))
    except Exception:
      self.Refraction = 0.0
      self.Blur = 0.0
    if (program is not None):
      program.SetUniformf('diffusePowerUniform', self.DiffusePower)
      program.SetUniformf('specularMultUniform', self.SpecularMult)
      program.SetUniformf('transparencyUniform', self.Transparency)
      program.SetUniformf('fresnelPowerUniform', self.Fresnel)
      program.SetUniformf('modelShiftUniform', self.ModelShift)
      cap = self._bg_capture
      use_refract = (
        self._refract_pass
        and (cap is not None)
        and cap.valid
        and ((self.Refraction > 1e-6) or (self.Blur > 1e-6))
      )
      if use_refract:
        u_col = cap.bind_color()
        u_dep = cap.bind_depth()
        if (u_col >= 0) and (u_dep >= 0):
          program.SetUniformf('pg_useBgRefractUniform', 1.0)
          program.SetUniformf('pg_refractOpacityUniform', self._refract_opacity)
          program.SetUniformi('pg_bgTex', u_col)
          program.SetUniformi('pg_bgDepth', u_dep)
          program.SetUniform2f('pg_invWinSize', [1.0 / max(cap.width, 1), 1.0 / max(cap.height, 1)])
          program.SetUniform4f('pg_projA', list(self._refract_proj_a))
          program.SetUniform2f('pg_projB', list(self._refract_proj_b))
          program.SetUniformf('pg_refractUniform', self.Refraction)
          program.SetUniformf('pg_blurUniform', self.Blur)
        else:
          use_refract = False
      if (not use_refract):
        program.SetUniformf('pg_useBgRefractUniform', 0.0)
        program.SetUniformf('pg_refractOpacityUniform', 1.0)
        program.SetUniform2f('pg_invWinSize', [1.0, 1.0])
        program.SetUniform4f('pg_projA', [1.0, 1.0, -1.0, -1.0])
        program.SetUniform2f('pg_projB', [-1.0, 0.0])
        program.SetUniformf('pg_refractUniform', 0.0)
        program.SetUniformf('pg_blurUniform', 0.0)


def get_aoi_shader(actor):
  if (actor is None):
    return None
  if hasattr(actor, 'GetShaderProperty'):
    sh = actor.GetShaderProperty()
    if isinstance(sh, AOIShader):
      return sh
  m = actor.GetMapper()
  if isinstance(m, AOIShader):
    return m
  return None


def sync_aoi_shader(actor, representation=None, interpolation=None):
  sh = get_aoi_shader(actor)
  if (sh is None):
    return
  if (representation is None) or (interpolation is None):
    prop = actor.GetProperty()
    if (prop is not None):
      if (representation is None):
        representation = prop.GetRepresentation()
      if (interpolation is None):
        interpolation = prop.GetInterpolation()
  sh.set_enabled(aoi_shader_supported(representation, interpolation))


# Fragment-shader replacements for vtkVolume (VTK >= 9) that fix:
#  1. High-dynamic-range transfer functions (e.g., electron densities with huge
#     nuclear cusps and tiny valence isovalues): evaluates sigmoid opacity,
#     sign-based color, and gradient opacity analytically from the raw GL_R32F
#     3D texture without 1D LUT quantization or VTK int32 table overflow.
#  2. Eye-space normal matrix transpose(eyeToTex) instead of VTK's
#     in_textureToEye (which misrotates normals on rotated/sheared grids).
#  3. Sign-oriented one-sided lighting so both + and - lobes match Surface
#     shadow orientation, plus tinted multi-light ambient fill.
_VOLUME_SYSTEM_DEC_GLSL = '''\
//VTK::System::Dec
uniform sampler2D pg_bgTex;
vec2 pg_refractAccum = vec2(0.0);
vec3 pg_posSum = vec3(0.0);
float pg_posW = 0.0;
vec3 pg_hitPos = vec3(0.0);
bool pg_haveHit = false;
bool pg_continuing = false;

float pg_volHash(vec2 co) {
  return fract(sin(dot(co, vec2(127.1, 311.7))) * 43758.5453);
}
'''

_VOLUME_OPACITY_TARGET_GLSL = 'return texture2D(in_opacityTransferFunc_0[0], vec2(scalar.w, 0)).r;'

_VOLUME_OPACITY_BODY_GLSL = '''\
  if (pg_useAnalyticalTF == 0)
  {
    return texture2D(in_opacityTransferFunc_0[0], vec2(scalar.w, 0)).r;
  }
  float pg_rawR = texture3D(in_volume[0], g_dataPos).r;
  float pg_rng = in_scalarsRange[0][1] - in_scalarsRange[0][0];
  float pg_sVal = (abs(pg_rng * in_volume_scale[0].r - 1.0) < 1e-3)
                ? pg_rawR
                : (in_scalarsRange[0][0] + pg_rng * (pg_rawR * in_volume_scale[0].r + in_volume_bias[0].r));
  float pg_want = (pg_sVal >= 0.0) ? pg_wantPos : pg_wantNeg;
  if (pg_want <= 0.5)
  {
    return 0.0;
  }
  float pg_a = abs(pg_sVal);
  if (pg_a <= 0.0 || pg_peakOp <= 0.0)
  {
    return 0.0;
  }
  float pg_w = 0.005 + 0.45 * pg_fuzz * pg_fuzz;
  float pg_lc = log(max(pg_iso, 1e-30)) * 0.4342944819032518;
  float pg_la = log(max(pg_a, 1e-30)) * 0.4342944819032518;
  float pg_z = clamp((pg_la - pg_lc) / pg_w, -40.0, 40.0);
  float pg_sig = 1.0 / (1.0 + exp(-pg_z));
  float pg_low = pg_lc - 4.5 * pg_w;
  float pg_high = pg_lc - 3.0 * pg_w;
  float pg_gate = clamp((pg_la - pg_low) / max(pg_high - pg_low, 1e-9), 0.0, 1.0);
  float pg_aUnit = clamp(pg_peakOp * pg_sig * pg_gate, 0.0, 1.0);
  if (pg_aUnit <= 0.0)
  {
    return 0.0;
  }
  float pg_ratio = in_sampleDistance / max(pg_unitDist, 1e-6);
  return 1.0 - pow(max(1.0 - pg_aUnit, 0.0), pg_ratio);
'''

_VOLUME_LIGHTING_EXIT_GLSL = '''\
  {
    vec3 pg_baseRgb = color.rgb;
    float pg_sVal = 1.0;
    vec3 pg_dgRaw = vec3(0.0);
    bool pg_haveRaw = false;
    if (pg_useAnalyticalTF != 0)
    {
      float pg_rawR = texture3D(in_volume[0], g_dataPos).r;
      float pg_rng = in_scalarsRange[0][1] - in_scalarsRange[0][0];
      bool pg_isFloatTex = (abs(pg_rng * in_volume_scale[0].r - 1.0) < 1e-3);
      pg_sVal = pg_isFloatTex
              ? pg_rawR
              : (in_scalarsRange[0][0] + pg_rng * (pg_rawR * in_volume_scale[0].r + in_volume_bias[0].r));
      pg_baseRgb = (pg_sVal >= 0.0) ? pg_posColor : pg_negColor;
      if (pg_isFloatTex)
      {
        vec3 pg_g1 = vec3(
          texture3D(in_volume[0], g_dataPos + vec3(in_cellStep[0].x, 0.0, 0.0)).r,
          texture3D(in_volume[0], g_dataPos + vec3(0.0, in_cellStep[0].y, 0.0)).r,
          texture3D(in_volume[0], g_dataPos + vec3(0.0, 0.0, in_cellStep[0].z)).r
        );
        vec3 pg_g2 = vec3(
          texture3D(in_volume[0], g_dataPos - vec3(in_cellStep[0].x, 0.0, 0.0)).r,
          texture3D(in_volume[0], g_dataPos - vec3(0.0, in_cellStep[0].y, 0.0)).r,
          texture3D(in_volume[0], g_dataPos - vec3(0.0, 0.0, in_cellStep[0].z)).r
        );
        pg_dgRaw = (pg_g1 - pg_g2) * 0.5;
        pg_haveRaw = true;
      }
      if (pg_gradCut > 0.0)
      {
        float pg_avgSp = (in_cellSpacing[0].x + in_cellSpacing[0].y + in_cellSpacing[0].z) / 3.0;
        vec3 pg_dgNorm = pg_haveRaw
                       ? (pg_dgRaw * (pg_avgSp / in_cellSpacing[0]))
                       : vec3(0.0);
        float pg_gMag = length(pg_dgNorm);
        float pg_gOp = (pg_gMag <= 0.5 * pg_gradCut)
                     ? (0.05 * pg_gMag / max(0.5 * pg_gradCut, 1e-30))
                     : (0.05 + 0.95 * clamp((pg_gMag - 0.5 * pg_gradCut) / max(0.5 * pg_gradCut, 1e-30), 0.0, 1.0));
        finalColor.a *= pg_gOp;
      }
    }
#ifdef TOTAL_NUMBER_LIGHTS
    mat3 pg_eyeToTex3 = mat3(in_inverseTextureDatasetMatrix[0])
                      * mat3(in_inverseVolumeMatrix[0])
                      * mat3(in_inverseModelViewMatrix);
    vec3 pg_gradU = pg_haveRaw
                  ? (pg_dgRaw / in_cellStep[0])
                  : (shading_gradient.xyz * (in_cellSpacing[0] / in_cellStep[0]));
    vec3 pg_nEye = transpose(pg_eyeToTex3) * pg_gradU;
    float pg_nLen = length(pg_nEye);
    vec3 pg_normal = (pg_nLen > 1e-24) ? (pg_nEye / pg_nLen) : vec3(0.0);
    if (pg_useAnalyticalTF == 0)
    {
      float pg_sNorm = texture3D(in_volume[0], g_dataPos)[component]
                     * in_volume_scale[0][component] + in_volume_bias[0][component];
      pg_sVal = in_scalarsRange[component][0]
              + (in_scalarsRange[component][1] - in_scalarsRange[component][0]) * pg_sNorm;
    }
    if (pg_sVal < 0.0)
    {
      pg_normal = -pg_normal;
    }
    vec3 pg_viewDir = (in_projectionMatrix[3][3] == 1.0)
                    ? vec3(0.0, 0.0, 1.0)
                    : normalize(-g_fragWorldPos.xyz);
    vec3 pg_diff = vec3(0.0);
    vec3 pg_spec = vec3(0.0);
#if NUMBER_POS_LIGHTS > 0
    for (int pg_p = 0; pg_p < NUMBER_POS_LIGHTS; pg_p++)
    {
      vec3 pg_lDir = g_fragWorldPos.xyz - in_lightPosition[pg_p];
      float pg_dist = length(pg_lDir);
      pg_lDir = (pg_dist > 1e-12) ? (pg_lDir / pg_dist) : vec3(0.0, 0.0, -1.0);
      float pg_att = 1.0 / (in_lightAttenuation[pg_p].x
                          + in_lightAttenuation[pg_p].y * pg_dist
                          + in_lightAttenuation[pg_p].z * pg_dist * pg_dist);
      if (in_lightConeAngle[pg_p] <= 90.0)
      {
        float pg_cone = dot(pg_lDir, in_lightDirection[pg_p]);
        if (pg_cone >= cos(radians(in_lightConeAngle[pg_p])))
        {
          pg_att *= pow(pg_cone, in_lightExponent[pg_p]);
        }
        else
        {
          pg_att = 0.0;
        }
      }
      float pg_nDotL = dot(pg_normal, pg_lDir);
      if (pg_nDotL > 0.0)
      {
        pg_diff += (pg_att * pg_nDotL) * in_lightDiffuseColor[pg_p];
        vec3 pg_r = normalize(2.0 * pg_nDotL * pg_normal - pg_lDir);
        float pg_rDotV = dot(-pg_viewDir, pg_r);
        if (pg_rDotV > 0.0)
        {
          pg_spec += (pg_att * pow(pg_rDotV, in_shininess[lightingComponent]))
                   * in_lightSpecularColor[pg_p];
        }
      }
    }
#endif
    for (int pg_d = NUMBER_POS_LIGHTS; pg_d < TOTAL_NUMBER_LIGHTS; pg_d++)
    {
      vec3 pg_lDir = in_lightDirection[pg_d];
      float pg_nDotL = dot(pg_normal, pg_lDir);
      if (pg_nDotL > 0.0)
      {
        pg_diff += pg_nDotL * in_lightDiffuseColor[pg_d];
        vec3 pg_r = normalize(2.0 * pg_nDotL * pg_normal - pg_lDir);
        float pg_rDotV = dot(-pg_viewDir, pg_r);
        if (pg_rDotV > 0.0)
        {
          pg_spec += pow(pg_rDotV, in_shininess[lightingComponent])
                   * in_lightSpecularColor[pg_d];
        }
      }
    }
    finalColor.xyz = in_ambient[lightingComponent] * pg_baseRgb
                   + in_diffuse[lightingComponent] * pg_diff * pg_baseRgb
                   + in_specular[lightingComponent] * pg_spec;
#else
    if (pg_useAnalyticalTF != 0)
    {
      finalColor.xyz = pg_baseRgb;
    }
#endif
    if (!pg_continuing && pg_useBgRefract != 0 && (pg_refractStrength > 0.0 || pg_blurStrength > 0.0) && finalColor.a > 1e-4 && g_currentT <= g_terminatePointMax)
    {
      float pg_wStep = (1.0 - g_fragColor.a) * finalColor.a;
      float pg_wFront = pg_wStep * exp(-6.0 * g_fragColor.a);
      pg_posSum += (g_dataPos - g_rayJitter) * pg_wFront;
      pg_posW   += pg_wFront;
      if (!pg_haveHit && (g_fragColor.a + pg_wStep) > 0.04)
      {
        pg_hitPos = g_dataPos - g_rayJitter;
        pg_haveHit = true;
      }
      if (pg_refractStrength > 0.0)
      {
#ifdef TOTAL_NUMBER_LIGHTS
        vec3 pg_nOut = -pg_normal;
        float pg_frontDot = max(dot(pg_nOut, pg_viewDir), 0.0);
#else
        vec3 pg_nOut = vec3(0.0);
        float pg_frontDot = 0.0;
        vec3 pg_dgRef = pg_dgRaw;
        bool pg_haveRefG = pg_haveRaw;
        if (!pg_haveRefG)
        {
          vec3 pg_a1 = vec3(
            texture3D(in_volume[0], g_dataPos + vec3(in_cellStep[0].x, 0.0, 0.0)).a,
            texture3D(in_volume[0], g_dataPos + vec3(0.0, in_cellStep[0].y, 0.0)).a,
            texture3D(in_volume[0], g_dataPos + vec3(0.0, 0.0, in_cellStep[0].z)).a
          );
          vec3 pg_a2 = vec3(
            texture3D(in_volume[0], g_dataPos - vec3(in_cellStep[0].x, 0.0, 0.0)).a,
            texture3D(in_volume[0], g_dataPos - vec3(0.0, in_cellStep[0].y, 0.0)).a,
            texture3D(in_volume[0], g_dataPos - vec3(0.0, 0.0, in_cellStep[0].z)).a
          );
          pg_dgRef = (pg_a1 - pg_a2) * 0.5;
          pg_haveRefG = true;
        }
        if (pg_haveRefG)
        {
          mat3 pg_e2tR = mat3(in_inverseTextureDatasetMatrix[0])
                       * mat3(in_inverseVolumeMatrix[0])
                       * mat3(in_inverseModelViewMatrix);
          vec3 pg_nER = transpose(pg_e2tR) * (pg_dgRef / in_cellStep[0]);
          float pg_nlR = length(pg_nER);
          if (pg_nlR > 1e-24)
          {
            pg_nOut = -(pg_nER / pg_nlR);
            if (pg_useAnalyticalTF != 0 && pg_sVal < 0.0) { pg_nOut = -pg_nOut; }
            vec4 pg_eyeP = in_modelViewMatrix * in_volumeMatrix[0] * in_textureDatasetMatrix[0] * vec4(g_dataPos, 1.0);
            vec3 pg_vDR = (in_projectionMatrix[3][3] == 1.0)
                        ? vec3(0.0, 0.0, 1.0)
                        : normalize(-pg_eyeP.xyz);
            pg_frontDot = max(dot(pg_nOut, pg_vDR), 0.0);
          }
        }
#endif
        float pg_rw = pg_wStep * pg_frontDot;
        pg_refractAccum += pg_nOut.xy * pg_rw;
      }
    }
  }
'''

_VOLUME_FINALIZE_EXIT_GLSL = '''\
  if (pg_useBgRefract != 0 && (pg_refractStrength > 0.0 || pg_blurStrength > 0.0) && g_fragColor.a > 1e-3 && pg_posW > 1e-4)
  {
    vec4 pg_frontFrag = g_fragColor;
    vec2 pg_uv = (gl_FragCoord.xy - in_windowLowerLeftCorner) * in_inverseWindowSize;
    vec2 pg_uvC = clamp(pg_uv, vec2(0.001), vec2(0.999));
    float pg_centerDepth = texture2D(in_depthSampler, pg_uvC).x;
    mat4 pg_texAdjToEye = in_modelViewMatrix * in_volumeMatrix[0] * inverse(ip_inverseTextureDataAdjusted);
    vec3 pg_meanPos = pg_posSum / pg_posW;
    vec3 pg_refPos = pg_haveHit ? pg_hitPos : pg_meanPos;
    vec4 pg_hitEye = pg_texAdjToEye * vec4(pg_refPos, 1.0);
    pg_hitEye /= max(abs(pg_hitEye.w), 1e-12);
    vec4 pg_hitClip = in_projectionMatrix * pg_hitEye;
    float pg_hitNdcZ = pg_hitClip.z / max(abs(pg_hitClip.w), 1e-12);
    float pg_hitWinZ = 0.5 * (gl_DepthRange.diff * pg_hitNdcZ + gl_DepthRange.near + gl_DepthRange.far);

    vec4 pg_meanEye4 = pg_texAdjToEye * vec4(pg_meanPos, 1.0);
    vec3 pg_P0 = pg_meanEye4.xyz / max(abs(pg_meanEye4.w), 1e-12);
    vec3 pg_vInto = (in_projectionMatrix[3][3] > 0.5) ? vec3(0.0, 0.0, -1.0) : normalize(pg_P0);
    vec4 pg_clip0 = in_projectionMatrix * vec4(pg_P0, 1.0);
    float pg_eyeScale = min(2.0 / max(abs(in_projectionMatrix[0][0]), 1e-6), 2.0 / max(abs(in_projectionMatrix[1][1]), 1e-6)) * max(abs(pg_clip0.w), 1e-6);

    float pg_cGap = 10.0;
    if (pg_centerDepth < 0.9999)
    {
      vec4 pg_cNdc = WindowToNDC(gl_FragCoord.x, gl_FragCoord.y, pg_centerDepth);
      vec4 pg_cEye = in_inverseProjectionMatrix * pg_cNdc;
      float pg_cEyeZ = pg_cEye.z / max(abs(pg_cEye.w), 1e-12);
      pg_cGap = max(pg_P0.z - pg_cEyeZ, 0.0);
    }

    vec2 pg_bend = -pg_refractAccum * pg_refractStrength * 0.70;
    vec2 pg_uvOff = pg_uvC;
    float pg_dstDepth = pg_centerDepth;
    float pg_blurGap = smoothstep(0.05, 0.75, pg_cGap);
    if (dot(pg_bend, pg_bend) > 1e-10)
    {
      vec3 pg_rayD = vec3(pg_vInto.xy + pg_bend, pg_vInto.z);
      float pg_dCap = 0.28 * pg_eyeScale;
      float pg_dBg = min(1.8, 0.14 * pg_eyeScale);
      float pg_d0 = (pg_centerDepth < 0.9999) ? (smoothstep(0.05, 0.35, pg_cGap) * min(pg_cGap, pg_dCap)) : pg_dBg;

      vec2 pg_u1 = pg_uvC;
      if (pg_d0 > 1e-4)
      {
        vec4 pg_c1 = in_projectionMatrix * vec4(pg_P0 + pg_d0 * pg_rayD, 1.0);
        pg_u1 = clamp((pg_c1.xy / max(abs(pg_c1.w), 1e-12)) * 0.5 + 0.5, vec2(0.001), vec2(0.999));
      }
      float pg_sD1 = texture2D(in_depthSampler, pg_u1).x;
      if (pg_sD1 < 0.9999)
      {
        float pg_n1 = (2.0 * pg_sD1 - gl_DepthRange.near - gl_DepthRange.far) / max(gl_DepthRange.diff, 1e-6);
        vec4 pg_e1 = in_inverseProjectionMatrix * vec4(pg_u1 * 2.0 - 1.0, pg_n1, 1.0);
        float pg_g1 = pg_P0.z - pg_e1.z / max(abs(pg_e1.w), 1e-12);
        vec2 pg_dStep = pg_u1 - pg_uvC;
        float pg_dLen = length(pg_dStep);
        bool pg_fgRim = false;
        if (pg_dLen > 1e-6)
        {
          vec2 pg_uIn = clamp(pg_u1 + (pg_dStep / pg_dLen) * 2.5 * in_inverseWindowSize, vec2(0.001), vec2(0.999));
          float pg_dIn = texture2D(in_depthSampler, pg_uIn).x;
          if (pg_dIn < 0.9999)
          {
            float pg_nIn = (2.0 * pg_dIn - gl_DepthRange.near - gl_DepthRange.far) / max(gl_DepthRange.diff, 1e-6);
            vec4 pg_eIn = in_inverseProjectionMatrix * vec4(pg_uIn * 2.0 - 1.0, pg_nIn, 1.0);
            if ((pg_P0.z - pg_eIn.z / max(abs(pg_eIn.w), 1e-12)) <= 0.04)
            {
              pg_fgRim = true;
            }
          }
        }
        if (pg_g1 > 0.12 && !pg_fgRim)
        {
          pg_uvOff = pg_u1;
          pg_dstDepth = pg_sD1;
          pg_blurGap = smoothstep(0.05, 0.75, pg_g1);
        }
      }
      else
      {
        pg_uvOff = pg_u1;
        pg_dstDepth = 1.0;
        pg_blurGap = 1.0;
      }
    }

    float pg_opScale = smoothstep(0.02, 0.22, pg_frontFrag.a);
    float pg_minDim = min(1.0 / max(in_inverseWindowSize.x, 1e-6), 1.0 / max(in_inverseWindowSize.y, 1e-6));
    float pg_rad = pg_blurStrength * pg_opScale * pg_blurGap * 11.0 * clamp(pg_minDim / 600.0, 0.5, 4.0);
    bool pg_canContinue = (pg_centerDepth < 0.9999)
                       && (pg_frontFrag.a < g_opacityThreshold)
                       && all(greaterThanEqual(g_dataPos, in_texMin[0]))
                       && all(lessThanEqual(g_dataPos, in_texMax[0]));

    if (pg_rad > 0.25)
    {
      float pg_guardD = min(pg_hitWinZ, pg_centerDepth) - 2e-4;
      float pg_ang0 = pg_volHash(gl_FragCoord.xy) * 6.2831853;
      vec3 pg_compSum = vec3(0.0);
      float pg_wSum = 0.0;
      bool pg_haveFull = false;
      vec4 pg_fullFrag = pg_frontFrag;
      for (int pg_k = 0; pg_k < 16; pg_k++)
      {
        float pg_r = sqrt((float(pg_k) + 0.5) / 16.0) * pg_rad;
        float pg_a = pg_ang0 + float(pg_k) * 2.3999632;
        vec2 pg_sUv = clamp(pg_uvOff + vec2(cos(pg_a), sin(pg_a)) * pg_r * in_inverseWindowSize, vec2(0.001), vec2(0.999));
        float pg_sDepth = texture2D(in_depthSampler, pg_sUv).x;
        if (pg_sDepth >= pg_guardD)
        {
          vec3 pg_tapBg = texture2D(pg_bgTex, pg_sUv).rgb;
          if (pg_canContinue && pg_sDepth > pg_centerDepth + 2e-3)
          {
            if (!pg_haveFull)
            {
              pg_continuing = true;
              g_exit = false;
              g_terminatePointMax = 1e9;
              g_fragColor = vec4(0.0);
              castRay(-1.0, -1.0);
              vec4 pg_bF = g_fragColor;
              pg_bF.rgb = pg_bF.rgb * in_scale + in_bias * pg_bF.a;
              pg_fullFrag = pg_frontFrag + (1.0 - pg_frontFrag.a) * pg_bF;
              pg_haveFull = true;
            }
            pg_compSum += pg_fullFrag.rgb + (1.0 - pg_fullFrag.a) * pg_tapBg;
          }
          else
          {
            pg_compSum += pg_frontFrag.rgb + (1.0 - pg_frontFrag.a) * pg_tapBg;
          }
          pg_wSum += 1.0;
        }
      }
      vec3 pg_outRgb = (pg_wSum > 0.0)
                     ? (pg_compSum / pg_wSum)
                     : (pg_frontFrag.rgb + (1.0 - pg_frontFrag.a) * texture2D(pg_bgTex, pg_uvC).rgb);
      fragOutput0 = vec4(pg_outRgb, 1.0);
    }
    else if (dot(pg_bend, pg_bend) > 1e-10)
    {
      vec4 pg_volCol = pg_frontFrag;
      if (pg_canContinue && pg_dstDepth > pg_centerDepth + 2e-3)
      {
        float pg_newMax = 1e9;
        bool pg_doRun = true;
        if (pg_dstDepth < 0.9999)
        {
          vec4 pg_tNdc = WindowToNDC(gl_FragCoord.x, gl_FragCoord.y, pg_dstDepth);
          vec4 pg_tTex = ip_inverseTextureDataAdjusted
                       * in_inverseVolumeMatrix[0]
                       * in_inverseModelViewMatrix
                       * in_inverseProjectionMatrix
                       * pg_tNdc;
          vec3 pg_tPos = pg_tTex.xyz / max(abs(pg_tTex.w), 1e-12);
          float pg_rem = dot(pg_tPos - g_dataPos, g_dirStep) / max(dot(g_dirStep, g_dirStep), 1e-12);
          if (pg_rem > 0.5)
          {
            pg_newMax = g_currentT + pg_rem;
          }
          else
          {
            pg_doRun = false;
          }
        }
        if (pg_doRun)
        {
          pg_continuing = true;
          g_exit = false;
          g_terminatePointMax = pg_newMax;
          g_fragColor = vec4(0.0);
          castRay(-1.0, -1.0);
          vec4 pg_bF = g_fragColor;
          pg_bF.rgb = pg_bF.rgb * in_scale + in_bias * pg_bF.a;
          pg_volCol = pg_frontFrag + (1.0 - pg_frontFrag.a) * pg_bF;
        }
      }
      vec2 pg_ht = 0.5 * in_inverseWindowSize;
      float pg_dMin = min(
        min(texture2D(in_depthSampler, clamp(pg_uvOff + vec2(-pg_ht.x, -pg_ht.y), vec2(0.001), vec2(0.999))).x,
            texture2D(in_depthSampler, clamp(pg_uvOff + vec2( pg_ht.x, -pg_ht.y), vec2(0.001), vec2(0.999))).x),
        min(texture2D(in_depthSampler, clamp(pg_uvOff + vec2(-pg_ht.x,  pg_ht.y), vec2(0.001), vec2(0.999))).x,
            texture2D(in_depthSampler, clamp(pg_uvOff + vec2( pg_ht.x,  pg_ht.y), vec2(0.001), vec2(0.999))).x)
      );
      vec2 pg_fUv = (pg_dMin < pg_dstDepth - 1e-3) ? ((floor(pg_uvOff / in_inverseWindowSize) + 0.5) * in_inverseWindowSize) : pg_uvOff;
      vec3 pg_bgCol = texture2D(pg_bgTex, clamp(pg_fUv, vec2(0.001), vec2(0.999))).rgb;
      fragOutput0 = vec4(pg_volCol.rgb + (1.0 - pg_volCol.a) * pg_bgCol, 1.0);
    }
  }
  //VTK::RenderToImage::Exit
'''


def sync_volume_shader_uniforms(volume_actor, use_analytical_tf=False, isovalue=0.05,
                                fuzziness=0.3, peak_opacity=0.75, unit_dist=0.8,
                                want_pos=True, want_neg=True,
                                pos_color=(1.0, 1.0, 1.0), neg_color=(1.0, 1.0, 1.0),
                                grad_cut=0.0, refraction=0.0, blur=0.0, use_bg_refract=None):
  """Update the custom fragment uniforms used by ``attach_volume_lighting_shader``."""
  if (volume_actor is None) or (not hasattr(volume_actor, 'GetShaderProperty')):
    return False
  sp = volume_actor.GetShaderProperty()
  if (sp is None) or (not hasattr(sp, 'GetFragmentCustomUniforms')):
    return False
  u = sp.GetFragmentCustomUniforms()
  if (u is None):
    return False
  u.SetUniformi('pg_useAnalyticalTF', 1 if use_analytical_tf else 0)
  u.SetUniformf('pg_iso', max(float(isovalue), 1e-30))
  u.SetUniformf('pg_fuzz', float(fuzziness))
  u.SetUniformf('pg_peakOp', float(peak_opacity))
  u.SetUniformf('pg_unitDist', max(float(unit_dist), 1e-6))
  u.SetUniformf('pg_wantPos', 1.0 if want_pos else 0.0)
  u.SetUniformf('pg_wantNeg', 1.0 if want_neg else 0.0)
  u.SetUniform3f('pg_posColor', [float(pos_color[0]), float(pos_color[1]), float(pos_color[2])])
  u.SetUniform3f('pg_negColor', [float(neg_color[0]), float(neg_color[1]), float(neg_color[2])])
  u.SetUniformf('pg_gradCut', max(float(grad_cut), 0.0))
  u.SetUniformf('pg_refractStrength', max(float(refraction), 0.0))
  u.SetUniformf('pg_blurStrength', max(float(blur), 0.0))
  if (use_bg_refract is not None):
    u.SetUniformi('pg_useBgRefract', 1 if use_bg_refract else 0)
  return True


def set_volume_refract_active(volume_actor, active):
  """Enable or disable background refraction/blur compositing on a ``vtkVolume``."""
  if (volume_actor is None) or (not hasattr(volume_actor, 'GetShaderProperty')):
    return False
  sp = volume_actor.GetShaderProperty()
  if (sp is None) or (not hasattr(sp, 'GetFragmentCustomUniforms')):
    return False
  u = sp.GetFragmentCustomUniforms()
  if (u is None):
    return False
  u.SetUniformi('pg_useBgRefract', 1 if active else 0)
  return True


def attach_volume_lighting_shader(volume_actor):
  """Attach the one-sided, sign-aware, transform-corrected lighting,
  analytical sigmoid TF, and optional refraction/blur shader replacements
  to a ``vtkVolume`` (no-op on VTK < 9 without shader properties).
  """
  if (volume_actor is None) or (not hasattr(volume_actor, 'GetShaderProperty')):
    return False
  sp = volume_actor.GetShaderProperty()
  if (sp is None) or (not hasattr(sp, 'AddFragmentShaderReplacement')) or (not hasattr(sp, 'GetFragmentCustomUniforms')):
    return False
  sp.AddFragmentShaderReplacement(
    '//VTK::System::Dec', False, _VOLUME_SYSTEM_DEC_GLSL, False
  )
  sp.AddFragmentShaderReplacement(
    _VOLUME_OPACITY_TARGET_GLSL, False, _VOLUME_OPACITY_BODY_GLSL, False
  )
  sp.AddFragmentShaderReplacement(
    '//VTK::ComputeLighting::Exit', False, _VOLUME_LIGHTING_EXIT_GLSL, False
  )
  sp.AddFragmentShaderReplacement(
    '//VTK::RenderToImage::Exit', False, _VOLUME_FINALIZE_EXIT_GLSL, False
  )
  sync_volume_shader_uniforms(volume_actor, use_analytical_tf=False, use_bg_refract=False)
  return True


class SceneBackgroundCapture(object):
  """Pure-VTK 9 GPU-to-GPU color and depth framebuffer capture for refraction/blur."""

  @staticmethod
  def supported():
    return hasattr(vtk, 'vtkTextureObject')

  def __init__(self):
    self._color_tex = None
    self._depth_tex = None
    self._rw = None
    self.width = 0
    self.height = 0
    self.valid = False

  def _ensure_textures(self, rw, w, h, need_depth):
    if (self._rw is not None) and (self._rw is not rw):
      self.release(self._rw)
    self._rw = rw
    if (self._color_tex is None):
      tex = vtk.vtkTextureObject()
      tex.SetContext(rw)
      tex.SetMinificationFilter(vtk.vtkTextureObject.Linear)
      tex.SetMagnificationFilter(vtk.vtkTextureObject.Linear)
      tex.SetWrapS(vtk.vtkTextureObject.ClampToEdge)
      tex.SetWrapT(vtk.vtkTextureObject.ClampToEdge)
      self._color_tex = tex
    if (self._color_tex.GetWidth() != w) or (self._color_tex.GetHeight() != h):
      self._color_tex.Allocate2D(w, h, 4, vtk.VTK_UNSIGNED_CHAR)
    if need_depth:
      if (self._depth_tex is None):
        dtex = vtk.vtkTextureObject()
        dtex.SetContext(rw)
        dtex.SetMinificationFilter(vtk.vtkTextureObject.Nearest)
        dtex.SetMagnificationFilter(vtk.vtkTextureObject.Nearest)
        dtex.SetWrapS(vtk.vtkTextureObject.ClampToEdge)
        dtex.SetWrapT(vtk.vtkTextureObject.ClampToEdge)
        self._depth_tex = dtex
      if (self._depth_tex.GetWidth() != w) or (self._depth_tex.GetHeight() != h):
        self._depth_tex.AllocateDepth(w, h, vtk.vtkTextureObject.Float32)

  def capture(self, rw, capture_depth=True):
    self.valid = False
    if (not self.supported()) or (rw is None) or (not hasattr(rw, 'GetRenderFramebuffer')):
      return False
    fbo = rw.GetRenderFramebuffer()
    if (fbo is None):
      return False
    w, h = rw.GetSize()
    if hasattr(fbo, 'GetColorAttachmentAsTextureObject'):
      ctex = fbo.GetColorAttachmentAsTextureObject(0)
      if (ctex is not None) and (ctex.GetWidth() > 0) and (ctex.GetHeight() > 0):
        w, h = int(ctex.GetWidth()), int(ctex.GetHeight())
    if (w <= 0) or (h <= 0):
      return False
    self._ensure_textures(rw, w, h, bool(capture_depth))
    st = rw.GetState() if hasattr(rw, 'GetState') else None
    pushed = False
    if (st is not None) and hasattr(st, 'PushReadFramebufferBinding'):
      st.PushReadFramebufferBinding()
      pushed = True
    try:
      fbo.Bind(fbo.GetReadMode())
      self._color_tex.CopyFromFrameBuffer(0, 0, 0, 0, w, h)
      if capture_depth and (self._depth_tex is not None):
        self._depth_tex.CopyFromFrameBuffer(0, 0, 0, 0, w, h)
    finally:
      if pushed:
        st.PopReadFramebufferBinding()
      else:
        fbo.UnBind(fbo.GetReadMode())
    self.width = int(w)
    self.height = int(h)
    self.valid = True
    return True

  def bind_color(self):
    if (not self.valid) or (self._color_tex is None):
      return -1
    if (self._color_tex.GetTextureUnit() < 0):
      self._color_tex.Activate()
    else:
      self._color_tex.Bind()
    return int(self._color_tex.GetTextureUnit())

  def bind_depth(self):
    if (not self.valid) or (self._depth_tex is None):
      return -1
    if (self._depth_tex.GetTextureUnit() < 0):
      self._depth_tex.Activate()
    else:
      self._depth_tex.Bind()
    return int(self._depth_tex.GetTextureUnit())

  def deactivate(self):
    if (self._color_tex is not None) and (self._color_tex.GetTextureUnit() >= 0):
      self._color_tex.Deactivate()
    if (self._depth_tex is not None) and (self._depth_tex.GetTextureUnit() >= 0):
      self._depth_tex.Deactivate()

  def invalidate(self):
    self.valid = False

  def release(self, rw=None):
    target_rw = rw if (rw is not None) else self._rw
    try:
      self.deactivate()
    except Exception:
      pass
    for attr in ('_color_tex', '_depth_tex'):
      tex = getattr(self, attr)
      if (tex is not None):
        if (target_rw is not None):
          try:
            tex.ReleaseGraphicsResources(target_rw)
          except Exception:
            pass
        setattr(self, attr, None)
    self._rw = None
    self.width = 0
    self.height = 0
    self.valid = False


class SceneRefractionController(object):
  """Two-pass ``StartEvent``/``EndEvent`` controller on a ``vtkRenderer`` that
  captures the scene behind a translucent Surface or Volume before Pass 2.

  ``get_state_fn()`` returns either ``None`` (no-op, zero overhead) or a dict:
  - ``{'mode': 'surface', 'actor': surf_actor}``
  - ``{'mode': 'volume', 'vpipe': volume_pipeline}``
  """

  def __init__(self, ren, get_state_fn):
    self._ren = ren
    self._get_state_fn = get_state_fn
    self.capture = SceneBackgroundCapture()
    self._capturing = False
    self._active_pass = None
    self._start_tag = None
    self._end_tag = None
    if (ren is not None) and SceneBackgroundCapture.supported():
      self._start_tag = ren.AddObserver(vtk.vtkCommand.StartEvent, self._on_start)
      self._end_tag = ren.AddObserver(vtk.vtkCommand.EndEvent, self._on_end)

  def _cleanup_active_pass(self):
    self.capture.deactivate()
    ap = self._active_pass
    self._active_pass = None
    if (ap is None):
      return
    kind = ap[0]
    if (kind == 'surface'):
      _, surf, sh, saved_op = ap
      if (surf is not None):
        prop = surf.GetProperty()
        if (prop is not None):
          prop.FrontfaceCullingOff()
          prop.BackfaceCullingOff()
          prop.SetOpacity(saved_op)
      if (sh is not None):
        sh.set_refract_pass(False)
    elif (kind == 'volume'):
      _, vpipe, was_dp_vol = ap
      if (vpipe is not None):
        vpipe.set_refract_active(False)
      if (was_dp_vol is not None) and (self._ren is not None) and hasattr(self._ren, 'SetUseDepthPeelingForVolumes'):
        self._ren.SetUseDepthPeelingForVolumes(was_dp_vol)

  def _on_start(self, caller, event):
    if self._capturing:
      return
    self._cleanup_active_pass()
    if (self._ren is None) or (self._get_state_fn is None):
      return
    st = self._get_state_fn()
    if (not st):
      return
    rw = self._ren.GetRenderWindow()
    if (rw is None):
      return
    mode = st.get('mode')
    self._capturing = True
    hidden_2d = []
    try:
      col2d = self._ren.GetActors2D()
      if (col2d is not None):
        col2d.InitTraversal()
        for _ in range(col2d.GetNumberOfItems()):
          a2 = col2d.GetNextActor2D()
          if (a2 is not None) and a2.GetVisibility():
            a2.VisibilityOff()
            hidden_2d.append(a2)
      if (mode == 'surface'):
        surf = st.get('actor')
        sh = get_aoi_shader(surf)
        prop = surf.GetProperty() if (surf is not None) else None
        if (sh is not None) and sh.enabled and (prop is not None):
          saved_op = float(prop.GetOpacity())
          sh.set_bg_capture(self.capture)
          sh.set_refract_pass(False)
          prop.FrontfaceCullingOn()
          prop.BackfaceCullingOff()
          self._ren.Render()
          ok = self.capture.capture(rw, capture_depth=True)
          if ok:
            proj_a = None
            proj_b = None
            cam = self._ren.GetActiveCamera()
            if (cam is not None):
              aspect = float(self.capture.width) / max(float(self.capture.height), 1.0)
              if hasattr(self._ren, 'GetTiledAspectRatio'):
                ta = float(self._ren.GetTiledAspectRatio())
                if (ta > 0.0):
                  aspect = ta
              pm = cam.GetProjectionTransformMatrix(aspect, -1.0, 1.0)
              proj_a = (pm.GetElement(0, 0), pm.GetElement(1, 1), pm.GetElement(2, 2), pm.GetElement(2, 3))
              proj_b = (pm.GetElement(3, 2), pm.GetElement(3, 3))
            prop.FrontfaceCullingOff()
            prop.BackfaceCullingOn()
            prop.SetOpacity(1.0)
            sh.set_refract_pass(True, opacity=saved_op, proj_a=proj_a, proj_b=proj_b)
            self._active_pass = ('surface', surf, sh, saved_op)
          else:
            prop.FrontfaceCullingOff()
            prop.BackfaceCullingOff()
            sh.set_refract_pass(False)
      elif (mode == 'volume'):
        vpipe = st.get('vpipe')
        if (vpipe is not None):
          vpipe.set_bg_capture(self.capture)
          vpipe.set_refract_active(False)
          vpipe.set_visibility(False)
          self._ren.Render()
          ok = self.capture.capture(rw, capture_depth=False)
          vpipe.set_visibility(True)
          if ok:
            was_dp_vol = None
            if hasattr(self._ren, 'GetUseDepthPeelingForVolumes'):
              was_dp_vol = bool(self._ren.GetUseDepthPeelingForVolumes())
              self._ren.UseDepthPeelingForVolumesOff()
            vpipe.set_refract_active(True)
            self._active_pass = ('volume', vpipe, was_dp_vol)
    finally:
      for a2 in hidden_2d:
        a2.VisibilityOn()
      self._capturing = False

  def _on_end(self, caller, event):
    if self._capturing:
      return
    self._cleanup_active_pass()

  def release(self, rw=None):
    self._cleanup_active_pass()
    if (self._ren is not None):
      if (self._start_tag is not None):
        try:
          self._ren.RemoveObserver(self._start_tag)
        except Exception:
          pass
        self._start_tag = None
      if (self._end_tag is not None):
        try:
          self._ren.RemoveObserver(self._end_tag)
        except Exception:
          pass
        self._end_tag = None
    self.capture.release(rw)


#===============================================================================
# Periodic referenced actor clones, inter-cell covalent bond mappers, and
# periodic boundary normal / color-probe VTK filters.

import numpy as _np


def clone_translated_actors(base_actor, translations):
  if (base_actor is None) or (not translations):
    return []
  mapper = base_actor.GetMapper()
  if (mapper is None):
    return []
  prop = base_actor.GetProperty()
  sh_prop = base_actor.GetShaderProperty() if hasattr(base_actor, 'GetShaderProperty') else None
  vis = bool(base_actor.GetVisibility())
  clones = []
  for t_vec in translations:
    tx, ty, tz = float(t_vec[0]), float(t_vec[1]), float(t_vec[2])
    if (tx * tx + ty * ty + tz * tz) <= 1.0e-20:
      continue
    act = vtk.vtkActor()
    act.SetMapper(mapper)
    if (prop is not None):
      act.SetProperty(prop)
    if (sh_prop is not None):
      act.SetShaderProperty(sh_prop)
    act.SetPosition(tx, ty, tz)
    act.SetVisibility(vis)
    clones.append(act)
  return clones


def set_actor_group_visibility(base_actor, clone_actors, visible):
  vis = bool(visible)
  if (base_actor is not None):
    base_actor.SetVisibility(vis)
  if clone_actors:
    for act in clone_actors:
      act.SetVisibility(vis)


def build_periodic_intercell_bond_mappers(centers, has_basis_list, pbc, lattice, angstrom_scale, bond_radius=0.075):
  pbc_flags = tuple(bool(b) for b in (pbc or (False, False, False)))
  if (not centers) or (lattice is None) or (not any(pbc_flags)):
    return []
  L = _np.asarray(lattice, dtype=_np.float64).reshape(3, 3)
  inv_ang = 1.0 / float(angstrom_scale)
  pt = vtk.vtkPeriodicTable()
  tol_ang = float(vtk.vtkSimpleBondPerceiver().GetTolerance())

  active_atoms = []
  for c, has_b in zip(centers, has_basis_list):
    z = int(c.get('Z', 0))
    if bool(has_b) and (z >= 1):
      rcov = float(pt.GetCovalentRadius(z))
      if (rcov > 10.0):
        rcov = 1.6
      active_atoms.append((z, _np.asarray(c['xyz'], dtype=_np.float64).reshape(3), rcov))

  if (not active_atoms):
    return []

  coords = _np.array([a[1] for a in active_atoms], dtype=_np.float64)
  zs = [a[0] for a in active_atoms]
  rcovs = _np.array([a[2] for a in active_atoms], dtype=_np.float64)
  pair_cut_bohr = ((rcovs[:, None] + rcovs[None, :]) + tol_ang) * float(angstrom_scale)
  pair_cut2 = pair_cut_bohr * pair_cut_bohr

  rngs = [(-1, 0, 1) if pbc_flags[d] else (0,) for d in range(3)]
  out = []
  for da in rngs[0]:
    for db in rngs[1]:
      for dc in rngs[2]:
        dn = (da, db, dc)
        if (dn <= (0, 0, 0)):
          continue
        shift_bohr = da * L[:, 0] + db * L[:, 1] + dc * L[:, 2]
        diff = (coords[None, :, :] + shift_bohr[None, None, :]) - coords[:, None, :]
        d2 = _np.einsum('ijk,ijk->ij', diff, diff)
        ii, jj = _np.nonzero((d2 > 1.0e-4) & (d2 <= pair_cut2))
        if (ii.size == 0):
          continue
        mol = vtk.vtkMolecule()
        atom_map = {}
        for idx_i, idx_j in zip(ii.tolist(), jj.tolist()):
          k0 = (0, idx_i)
          if (k0 not in atom_map):
            p0 = coords[idx_i]
            atom_map[k0] = mol.AppendAtom(zs[idx_i], float(p0[0]), float(p0[1]), float(p0[2]))
          k1 = (1, idx_j)
          if (k1 not in atom_map):
            p1 = coords[idx_j] + shift_bohr
            atom_map[k1] = mol.AppendAtom(zs[idx_j], float(p1[0]), float(p1[1]), float(p1[2]))
          mol.AppendBond(atom_map[k0], atom_map[k1], 1)
        mm = vtk.vtkMoleculeMapper()
        mm.SetInputData(mol)
        mm.SetRenderAtoms(False)
        mm.SetRenderBonds(True)
        mm.SetBondRadius(float(bond_radius))
        out.append((dn, mm))
  return out


def clone_intercell_bond_actors(interbond_mappers, cell_counts, pbc, lattice, base_property=None, visible=True):
  if (not interbond_mappers) or (lattice is None):
    return []
  pbc_flags = tuple(bool(b) for b in (pbc or (False, False, False)))
  na = max(1, int(cell_counts[0])) if pbc_flags[0] else 1
  nb = max(1, int(cell_counts[1])) if pbc_flags[1] else 1
  nc = max(1, int(cell_counts[2])) if pbc_flags[2] else 1
  if (na == 1) and (nb == 1) and (nc == 1):
    return []
  L = _np.asarray(lattice, dtype=_np.float64).reshape(3, 3)
  vis = bool(visible)
  actors = []
  for dn, mm in interbond_mappers:
    da, db, dc = dn
    ia_lo, ia_hi = max(0, -da), min(na, na - da)
    ib_lo, ib_hi = max(0, -db), min(nb, nb - db)
    ic_lo, ic_hi = max(0, -dc), min(nc, nc - dc)
    if (ia_lo >= ia_hi) or (ib_lo >= ib_hi) or (ic_lo >= ic_hi):
      continue
    for ia in range(ia_lo, ia_hi):
      for ib in range(ib_lo, ib_hi):
        for ic in range(ic_lo, ic_hi):
          t_vec = ia * L[:, 0] + ib * L[:, 1] + ic * L[:, 2]
          act = vtk.vtkActor()
          act.SetMapper(mm)
          if (base_property is not None):
            act.SetProperty(base_property)
          act.SetPosition(float(t_vec[0]), float(t_vec[1]), float(t_vec[2]))
          act.SetVisibility(vis)
          actors.append(act)
  return actors


class vtkPeriodicGradientNormalsFilter(vtk.vtkProgrammableFilter):
  """Compute seamless periodic central-difference index-space normals (-grad_u f)
  for contour surfaces on periodic grids so opposite cell faces have identical
  vertex normals under Phong / AOIShader shading.
  """

  def __init__(self, image_data=None, pbc=(False, False, False), unique_shape=None):
    super().__init__()
    self._image_data = image_data
    self._pbc = tuple(bool(b) for b in pbc)
    self._unique_shape = tuple(int(n) for n in unique_shape) if (unique_shape is not None) else None
    self._cached_mtime = None
    self._cached_gu = None
    self.SetExecuteMethod(self._execute)

  def configure(self, image_data, pbc, unique_shape):
    self._image_data = image_data
    self._pbc = tuple(bool(b) for b in pbc)
    self._unique_shape = tuple(int(n) for n in unique_shape) if (unique_shape is not None) else None
    self._cached_mtime = None
    self._cached_gu = None
    self.Modified()

  def _ensure_gradient_grid(self):
    img = self._image_data
    if (img is None):
      return None
    scalars = img.GetPointData().GetScalars()
    if (scalars is None):
      return None
    mt = (img.GetMTime(), scalars.GetMTime(), self._pbc, self._unique_shape)
    if (self._cached_mtime == mt) and (self._cached_gu is not None):
      return self._cached_gu
    dims = [0, 0, 0]
    img.GetDimensions(dims)
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    if (nx < 2) or (ny < 2) or (nz < 2):
      return None
    spac = _np.asarray(img.GetSpacing(), dtype=_np.float64)
    arr = numpy_support.vtk_to_numpy(scalars)
    if (arr.size != nx * ny * nz):
      return None
    vol_closed = _np.reshape(arr, (nx, ny, nz), order='F')
    ux = (self._unique_shape[0] if (self._unique_shape is not None) else (nx - 1)) if self._pbc[0] else nx
    uy = (self._unique_shape[1] if (self._unique_shape is not None) else (ny - 1)) if self._pbc[1] else ny
    uz = (self._unique_shape[2] if (self._unique_shape is not None) else (nz - 1)) if self._pbc[2] else nz
    vol_u = vol_closed[:ux, :uy, :uz]

    gu = _np.empty((ux, uy, uz, 3), dtype=_np.float64)
    for ax, is_p in enumerate(self._pbc):
      inv_sp = 1.0 / (spac[ax] if (abs(float(spac[ax])) > 1.0e-18) else 1.0)
      if is_p:
        gu[..., ax] = (0.5 * inv_sp) * (_np.roll(vol_u, -1, axis=ax) - _np.roll(vol_u, 1, axis=ax))
      else:
        g_ax = _np.empty_like(vol_u, dtype=_np.float64)
        sl_mid = [slice(None), slice(None), slice(None)]
        sl_hi = [slice(None), slice(None), slice(None)]
        sl_lo = [slice(None), slice(None), slice(None)]
        sl_mid[ax] = slice(1, -1)
        sl_hi[ax] = slice(2, None)
        sl_lo[ax] = slice(None, -2)
        if (vol_u.shape[ax] >= 3):
          g_ax[tuple(sl_mid)] = 0.5 * (vol_u[tuple(sl_hi)] - vol_u[tuple(sl_lo)])
        s0 = [slice(None), slice(None), slice(None)]
        s1 = [slice(None), slice(None), slice(None)]
        s0[ax] = 0
        s1[ax] = 1
        g_ax[tuple(s0)] = vol_u[tuple(s1)] - vol_u[tuple(s0)]
        sn1 = [slice(None), slice(None), slice(None)]
        sn2 = [slice(None), slice(None), slice(None)]
        sn1[ax] = -1
        sn2[ax] = -2
        g_ax[tuple(sn1)] = vol_u[tuple(sn1)] - vol_u[tuple(sn2)]
        gu[..., ax] = g_ax * inv_sp

    # Pad periodic upper faces back to closed dimensions so [0..N_u] trilinear lookup is seamless
    pad_w = tuple((0, 1 if (self._pbc[d] and (dims[d] == (ux, uy, uz)[d] + 1)) else 0) for d in range(3)) + ((0, 0),)
    if any((pw[1] > 0) for pw in pad_w):
      gu_closed = _np.pad(gu, pad_w, mode='wrap')
    else:
      gu_closed = gu
    self._cached_mtime = mt
    self._cached_shape = (gu_closed.shape[0], gu_closed.shape[1], gu_closed.shape[2])
    self._cached_gu = _np.ascontiguousarray(gu_closed.reshape(-1, 3), dtype=_np.float32)
    return self._cached_gu

  def _execute(self):
    inp = self.GetPolyDataInput()
    out = self.GetPolyDataOutput()
    if (inp is None):
      return
    out.ShallowCopy(inp)
    if (not any(self._pbc)) or (inp.GetNumberOfPoints() == 0):
      return
    gu_flat = self._ensure_gradient_grid()
    if (gu_flat is None):
      return
    gx_n, gy_n, gz_n = self._cached_shape
    ext = self._image_data.GetExtent()
    ext0 = _np.array([ext[0], ext[2], ext[4]], dtype=_np.float32)
    orig = _np.asarray(self._image_data.GetOrigin(), dtype=_np.float32)
    spac = _np.asarray(self._image_data.GetSpacing(), dtype=_np.float32)
    inv_spac = _np.where(_np.abs(spac) > 1.0e-18, 1.0 / spac, 1.0).astype(_np.float32)
    pts = numpy_support.vtk_to_numpy(inp.GetPoints().GetData())
    u = (pts - orig[None, :]) * inv_spac[None, :] - ext0[None, :]
    for d in range(3):
      if self._pbc[d] and (self._unique_shape is not None):
        per = _np.float32(self._unique_shape[d])
        u[:, d] = _np.mod(u[:, d], per)

    ux = _np.clip(u[:, 0], _np.float32(0.0), _np.float32(max(0, gx_n - 1)))
    uy = _np.clip(u[:, 1], _np.float32(0.0), _np.float32(max(0, gy_n - 1)))
    uz = _np.clip(u[:, 2], _np.float32(0.0), _np.float32(max(0, gz_n - 1)))
    i0 = _np.minimum(_np.floor(ux).astype(_np.int32), max(0, gx_n - 2))
    j0 = _np.minimum(_np.floor(uy).astype(_np.int32), max(0, gy_n - 2))
    k0 = _np.minimum(_np.floor(uz).astype(_np.int32), max(0, gz_n - 2))
    tx = (ux - i0)[:, None]
    ty = (uy - j0)[:, None]
    tz = (uz - k0)[:, None]
    omx = _np.float32(1.0) - tx
    omy = _np.float32(1.0) - ty
    omz = _np.float32(1.0) - tz

    s_x = gy_n * gz_n
    s_y = gz_n
    s_xy = s_x + s_y
    base = (i0 * gy_n + j0) * gz_n + k0

    c00 = gu_flat[base] * omx + gu_flat[base + s_x] * tx
    c10 = gu_flat[base + s_y] * omx + gu_flat[base + s_xy] * tx
    c01 = gu_flat[base + 1] * omx + gu_flat[base + s_x + 1] * tx
    c11 = gu_flat[base + s_y + 1] * omx + gu_flat[base + s_xy + 1] * tx
    g_interp = -((c00 * omy + c10 * ty) * omz + (c01 * omy + c11 * ty) * tz)
    nrm = _np.sqrt(_np.sum(g_interp * g_interp, axis=1, keepdims=True))
    old_nrm_vtk = inp.GetPointData().GetNormals()
    if (old_nrm_vtk is not None) and (old_nrm_vtk.GetNumberOfTuples() == pts.shape[0]):
      fallback = numpy_support.vtk_to_numpy(old_nrm_vtk)
      good = (nrm[:, 0] > 1.0e-12)
      out_nrm = _np.array(fallback, dtype=_np.float32, copy=True)
      out_nrm[good] = g_interp[good] / nrm[good]
    else:
      out_nrm = g_interp / _np.maximum(nrm, _np.float32(1.0e-12))
    vtk_nrm = numpy_support.numpy_to_vtk(
      _np.ascontiguousarray(out_nrm, dtype=_np.float32),
      deep=1, array_type=vtk.VTK_FLOAT,
    )
    vtk_nrm.SetName('Normals')
    out.GetPointData().SetNormals(vtk_nrm)


class vtkPeriodicProbeCoordsFilter(vtk.vtkProgrammableFilter):
  """Transform world-space surface vertices into a color grid's index space,
  applying an optional cell translation offset and wrapping coordinates modulo
  unique_shape[d] along periodic axes before VTK trilinear probing.
  """

  def __init__(self):
    super().__init__()
    self._tr_to_grid = None
    self._pbc = (False, False, False)
    self._unique_shape = None
    self._world_shift = _np.zeros(3, dtype=_np.float64)
    self._has_shift = False
    self.SetExecuteMethod(self._execute)

  def configure(self, tr_to_grid, pbc=(False, False, False), unique_shape=None, world_shift=None):
    self._tr_to_grid = tr_to_grid
    self._pbc = tuple(bool(b) for b in (pbc or (False, False, False)))
    self._unique_shape = tuple(int(n) for n in unique_shape) if (unique_shape is not None) else None
    if (world_shift is not None):
      self._world_shift = _np.asarray(world_shift, dtype=_np.float64).reshape(3).copy()
      self._has_shift = bool(_np.dot(self._world_shift, self._world_shift) > 1.0e-20)
    else:
      self._world_shift = _np.zeros(3, dtype=_np.float64)
      self._has_shift = False
    self.Modified()

  def _execute(self):
    inp = self.GetPolyDataInput()
    out = self.GetPolyDataOutput()
    if (inp is None):
      return
    out.ShallowCopy(inp)
    if (self._tr_to_grid is None) or (inp.GetNumberOfPoints() == 0):
      return
    orig_data = inp.GetPoints().GetData()
    saved_pts = orig_data.NewInstance()
    saved_pts.ShallowCopy(orig_data)
    saved_pts.SetName('_PegamoidOrigPoints')
    out.GetPointData().AddArray(saved_pts)
    pts = numpy_support.vtk_to_numpy(orig_data)
    mat = self._tr_to_grid.GetMatrix()
    M = _np.array([[mat.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=_np.float64)
    offset = M[0:3, 3] + (_np.dot(M[0:3, 0:3], self._world_shift) if self._has_shift else 0.0)
    u = _np.dot(pts, M[0:3, 0:3].T) + offset[None, :]
    if any(self._pbc) and (self._unique_shape is not None):
      for d in range(3):
        if self._pbc[d] and (self._unique_shape[d] > 0):
          per = float(self._unique_shape[d])
          u[:, d] = _np.mod(u[:, d], per)
    new_pts = vtk.vtkPoints()
    new_pts.SetData(numpy_support.numpy_to_vtk(
      _np.ascontiguousarray(u, dtype=_np.float32),
      deep=1, array_type=vtk.VTK_FLOAT,
    ))
    out.SetPoints(new_pts)


class vtkRestoreProbedGeometryFilter(vtk.vtkProgrammableFilter):
  """Restore the original local world-space vertex positions saved by
  vtkPeriodicProbeCoordsFilter after vtkProbeFilter attaches 'ESP' and
  'vtkValidPointMask'.
  """

  def __init__(self):
    super().__init__()
    self.SetExecuteMethod(self._execute)

  def _execute(self):
    inp = self.GetPolyDataInput()
    out = self.GetPolyDataOutput()
    if (inp is None):
      return
    out.ShallowCopy(inp)
    pd = out.GetPointData()
    orig_arr = pd.GetArray('_PegamoidOrigPoints')
    if (orig_arr is not None):
      restored_pts = vtk.vtkPoints()
      restored_pts.SetData(orig_arr)
      out.SetPoints(restored_pts)
      pd.RemoveArray('_PegamoidOrigPoints')


class vtkComplexPhaseFilter(vtk.vtkProgrammableFilter):
  """Compute vertex phase angle phi = atan2(Im, Re) in [-pi, pi] from an
  interpolated 2-component 'ComplexReIm' PointData array after isosurface
  contouring, avoiding branch-cut interpolation artifacts across +-pi.
  """

  def __init__(self):
    super().__init__()
    self.SetExecuteMethod(self._execute)

  def _execute(self):
    inp = self.GetPolyDataInput()
    out = self.GetPolyDataOutput()
    if (inp is None):
      return
    out.ShallowCopy(inp)
    re_im_vtk = inp.GetPointData().GetArray('ComplexReIm')
    if (re_im_vtk is None) or (re_im_vtk.GetNumberOfComponents() < 2):
      out.GetPointData().RemoveArray('Phase')
      return
    npts = inp.GetNumberOfPoints()
    if (npts == 0) or (re_im_vtk.GetNumberOfTuples() != npts):
      vtk_ph = vtk.vtkFloatArray()
      vtk_ph.SetNumberOfComponents(1)
      vtk_ph.SetName('Phase')
      out.GetPointData().AddArray(vtk_ph)
      return
    re_im = numpy_support.vtk_to_numpy(re_im_vtk)
    phase = _np.arctan2(re_im[:, 1], re_im[:, 0])
    vtk_ph = numpy_support.numpy_to_vtk(
      _np.ascontiguousarray(phase, dtype=_np.float32),
      deep=1, array_type=vtk.VTK_FLOAT,
    )
    vtk_ph.SetName('Phase')
    out.GetPointData().AddArray(vtk_ph)


class vtkPointScalarEvalFilter(vtk.vtkProgrammableFilter):
  """Evaluate a Python scalar callback fn(pts_nx3) -> vals_n on the world-space
  vertices of a vtkPolyData mesh and attach it as a PointData array (no-op when
  disabled).
  """

  def __init__(self):
    super().__init__()
    self._eval_fn = None
    self._array_name = 'SignLambda2Rho'
    self.SetExecuteMethod(self._execute)

  def set_evaluator(self, eval_fn, array_name='SignLambda2Rho'):
    changed = (self._eval_fn is not eval_fn) or (self._array_name != str(array_name))
    self._eval_fn = eval_fn
    self._array_name = str(array_name)
    if changed:
      self.Modified()

  def _execute(self):
    inp = self.GetPolyDataInput()
    out = self.GetPolyDataOutput()
    if (inp is None):
      return
    out.ShallowCopy(inp)
    if (self._eval_fn is None):
      out.GetPointData().RemoveArray(self._array_name)
      return
    npts = inp.GetNumberOfPoints()
    if (npts == 0):
      vtk_sc = vtk.vtkDoubleArray()
      vtk_sc.SetNumberOfComponents(1)
      vtk_sc.SetName(self._array_name)
      out.GetPointData().AddArray(vtk_sc)
      return
    pts = numpy_support.vtk_to_numpy(inp.GetPoints().GetData())
    vals = _np.ascontiguousarray(self._eval_fn(pts), dtype=_np.float64)
    vtk_sc = numpy_support.numpy_to_vtk(vals, deep=1, array_type=vtk.VTK_DOUBLE)
    vtk_sc.SetName(self._array_name)
    out.GetPointData().AddArray(vtk_sc)


def _srgb_to_oklab(rgb):
  c = _np.clip(_np.asarray(rgb, dtype=_np.float64), 0.0, 1.0)
  lin = _np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
  l = 0.4122214708 * lin[..., 0] + 0.5363325363 * lin[..., 1] + 0.0514459929 * lin[..., 2]
  m = 0.2119034982 * lin[..., 0] + 0.6806995451 * lin[..., 1] + 0.1073969566 * lin[..., 2]
  s = 0.0883024619 * lin[..., 0] + 0.2817188376 * lin[..., 1] + 0.6299787005 * lin[..., 2]
  l_ = _np.cbrt(_np.maximum(l, 0.0))
  m_ = _np.cbrt(_np.maximum(m, 0.0))
  s_ = _np.cbrt(_np.maximum(s, 0.0))
  L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
  a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
  b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
  return _np.stack([L, a, b], axis=-1)


def _oklab_to_srgb(lab):
  L = lab[..., 0]
  a = lab[..., 1]
  b = lab[..., 2]
  l_ = L + 0.3963377774 * a + 0.2158037573 * b
  m_ = L - 0.1055613458 * a - 0.0638541728 * b
  s_ = L - 0.0894841775 * a - 1.2914855480 * b
  l = l_ * l_ * l_
  m = m_ * m_ * m_
  s = s_ * s_ * s_
  r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
  g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
  bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
  lin = _np.clip(_np.stack([r, g, bl], axis=-1), 0.0, 1.0)
  srgb = _np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
  return _np.clip(srgb, 0.0, 1.0)


def _interp_oklab_quadrant(lab0, lab1, t_vec):
  t = _np.asarray(t_vec, dtype=_np.float64)[:, None]
  cart = (1.0 - t) * lab0[None, :] + t * lab1[None, :]
  c0 = float(_np.hypot(lab0[1], lab0[2]))
  c1 = float(_np.hypot(lab1[1], lab1[2]))
  w_polar = min(1.0, max(0.0, min(c0, c1) / 0.04))
  if (w_polar <= 1.0e-6):
    return cart
  h0 = float(_np.arctan2(lab0[2], lab0[1]))
  h1 = float(_np.arctan2(lab1[2], lab1[1]))
  dh = (h1 - h0 + _np.pi) % (2.0 * _np.pi) - _np.pi
  c_t = (1.0 - t[:, 0]) * c0 + t[:, 0] * c1
  h_t = h0 + t[:, 0] * dh
  polar = _np.stack([cart[:, 0], c_t * _np.cos(h_t), c_t * _np.sin(h_t)], axis=-1)
  return (1.0 - w_polar) * cart + w_polar * polar


def _build_cyclic_phase_table(negcolor, negicolor, poscolor, posicolor, n_per_quadrant=64):
  """Return an ``(4*nq + 1, 3)`` float64 sRGB table spanning ``[-pi, +pi]``
  with chroma-preserving Oklab interpolation between the 4 cardinal phase colors.
  """
  nq = max(4, int(n_per_quadrant))
  n_tot = 4 * nq + 1
  anchors_rgb = _np.array([
    negcolor[:3],
    negicolor[:3],
    poscolor[:3],
    posicolor[:3],
    negcolor[:3],
  ], dtype=_np.float64)
  anchors_lab = _srgb_to_oklab(anchors_rgb)
  t_sub = _np.linspace(0.0, 1.0, nq, endpoint=False)
  rgb_all = _np.empty((n_tot, 3), dtype=_np.float64)
  for q in range(4):
    lab_q = _interp_oklab_quadrant(anchors_lab[q], anchors_lab[q + 1], t_sub)
    rgb_all[q * nq:(q + 1) * nq] = _oklab_to_srgb(lab_q)
    rgb_all[q * nq] = _np.clip(anchors_rgb[q], 0.0, 1.0)
  rgb_all[-1] = _np.clip(anchors_rgb[4], 0.0, 1.0)
  return rgb_all


def eval_cyclic_phase_rgb(angles, negcolor, negicolor, poscolor, posicolor, n_per_quadrant=64):
  """Vectorized lookup of phase angles in ``[-pi, +pi]`` to ``(N, 3)`` sRGB in ``[0, 1]``."""
  rgb_all = _build_cyclic_phase_table(negcolor, negicolor, poscolor, posicolor, n_per_quadrant=n_per_quadrant)
  n_steps = rgb_all.shape[0] - 1
  ang = (_np.asarray(angles, dtype=_np.float64).ravel() + _np.pi) % (2.0 * _np.pi)
  pos = ang * (float(n_steps) / (2.0 * _np.pi))
  idx0 = _np.floor(pos).astype(_np.int64) % n_steps
  frac = (pos - _np.floor(pos))[:, _np.newaxis]
  return (1.0 - frac) * rgb_all[idx0] + frac * rgb_all[idx0 + 1]


def build_cyclic_phase_lut(lut, negcolor, negicolor, poscolor, posicolor, n_per_quadrant=64):
  """Populate a cyclic vtkLookupTable over [-pi, +pi] with exact cardinal colors
  at -pi (negcolor), -pi/2 (negicolor), 0 (poscolor), +pi/2 (posicolor), +pi (negcolor),
  using chroma-preserving Oklab interpolation between cardinal phases.
  """
  nq = max(4, int(n_per_quadrant))
  rgb_all = _build_cyclic_phase_table(negcolor, negicolor, poscolor, posicolor, n_per_quadrant=nq)
  n_tot = rgb_all.shape[0]
  half_step = _np.pi / float(4 * nq)

  lut.SetNumberOfTableValues(n_tot)
  lut.SetTableRange(-_np.pi - half_step, _np.pi + half_step)
  for idx in range(n_tot):
    lut.SetTableValue(idx, float(rgb_all[idx, 0]), float(rgb_all[idx, 1]), float(rgb_all[idx, 2]), 1.0)
  lut.Build()
  return lut


def build_phase_sign_lut(lut, phase_lut, theta, zerocolor):
  """Populate a 3-entry (negative, zero, positive) vtkLookupTable for a real field g
  displayed as exp(i*theta)*g: positive values get the phase color at theta and
  negative values the phase color at theta + pi.
  """
  def _phase_rgb(ang):
    ang = (ang + _np.pi) % (2.0 * _np.pi) - _np.pi
    rgb = [0.0, 0.0, 0.0]
    phase_lut.GetColor(ang, rgb)
    return rgb
  lut.SetNumberOfTableValues(3)
  lut.SetTableValue(0, *_phase_rgb(theta + _np.pi), 1.0)
  lut.SetTableValue(1, *zerocolor[:3], 1.0)
  lut.SetTableValue(2, *_phase_rgb(theta), 1.0)
  lut.SetTableRange(-_np.finfo(float).eps, _np.finfo(float).eps)
  lut.SetNanColor(1, 1, 1, 1)
  lut.Modified()
  return lut


_GUI_OPENGL_VERIFIED = False


# An interactive (window-system) OpenGL window exists in this process
def gui_opengl_in_use():
  return _GUI_OPENGL_VERIFIED


def check_vtk_opengl(rw, require_window=False):
  """Verify that `rw` has a usable OpenGL 3.2+ rendering context.

  Returns `(ok, reason)`. When `require_window=True` (interactive Qt widget via
  `QVTKRenderWindowInteractor`), offscreen-only fallback classes (`vtkEGLRenderWindow`,
  `vtkOSOpenGLRenderWindow`) cannot attach to a native widget handle and indicate that
  the window-system OpenGL backend failed to initialize.
  """
  global _GUI_OPENGL_VERIFIED
  if (rw is None):
    return (False, 'VTK failed to create a render window.')
  cls_name = rw.GetClassName()
  if isinstance(rw, getattr(vtk, 'vtkGenericOpenGLRenderWindow', ())):
    # QOpenGLWidget-based interactive window (PyQt6/PySide6)
    if require_window:
      _GUI_OPENGL_VERIFIED = True
    return (True, '')
  if require_window and (cls_name in ('vtkEGLRenderWindow', 'vtkOSOpenGLRenderWindow')):
    return (
      False,
      'VTK could not initialize a window-system OpenGL 3.2+ context and fell back to '
      '{0}, which cannot render inside an interactive Qt window.'.format(cls_name),
    )
  if require_window and _GUI_OPENGL_VERIFIED:
    return (True, '')
  if (cls_name == 'vtkOSOpenGLRenderWindow'):
    # vtkOSOpenGLRenderWindow.SupportsOpenGL() returns 1 even when libOSMesa is missing;
    # Initialize() + GetGenericContext() checks whether an OSMesa context was created.
    rw.Initialize()
    if (not rw.GetGenericContext()):
      return (False, 'VTK fell back to vtkOSOpenGLRenderWindow, but libOSMesa is not available.')
    return (True, '')
  ver = vtk.vtkVersion()
  already_probed = (
    ('VTK_DEFAULT_OPENGL_WINDOW' not in os.environ)
    and ((ver.GetVTKMajorVersion(), ver.GetVTKMinorVersion()) >= (9, 4))
  )
  if (not already_probed) and (not rw.SupportsOpenGL()):
    return (False, 'VTK ({0}) could not initialize a valid OpenGL 3.2+ context.'.format(cls_name))
  if require_window:
    _GUI_OPENGL_VERIFIED = True
  return (True, '')


def format_opengl_error(reason, interactive=True):
  hdr = (
    'Pegamoid could not initialize an interactive OpenGL 3.2+ rendering context.'
    if interactive else
    'Pegamoid could not initialize an offscreen OpenGL 3.2+ rendering context.'
  )
  lines = [hdr]
  if reason:
    lines.append(reason)
  if interactive:
    lines.append(
      'Please verify that hardware or software OpenGL 3.2+ is working (e.g. `glxinfo -B` on Linux/WSL).'
    )
    if os.environ.get('CONDA_PREFIX'):
      lines.append(
        'Detected a Conda environment: an older bundled `$CONDA_PREFIX/lib/libstdc++.so.6` often prevents '
        'system Mesa/WSLg OpenGL drivers from loading (try `conda install -c conda-forge libstdcxx-ng` '
        'or a non-Conda Python environment).'
      )
    if os.environ.get('WSL_DISTRO_NAME') or os.environ.get('WSL_INTEROP'):
      lines.append(
        'Detected WSL: ensure WSL2 with WSLg is up to date (`wsl --update`), or install and run '
        'Pegamoid natively on Windows outside WSL.'
      )
  else:
    lines.append(
      'Install an EGL-capable GPU/Mesa driver or `libOSMesa` (or `vtk-osmesa`) for headless rendering.'
    )
  return '\n'.join(lines)
