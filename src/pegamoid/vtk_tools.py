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
    if (output.GetPointData().GetNumberOfArrays() >= self.idx+1):
      output.GetPointData().GetArray(self.idx).SetName(self.name)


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


class AOIShader(ShaderClass):
  def __init__(self, *args, **kwargs):
    self.texture = kwargs.pop('texture', None)
    super().__init__(*args, **kwargs)
    self.DiffusePower = 1.0
    self.SpecularMult = 1.0
    self.Transparency = 0.0
    self.Fresnel = 0.0
    self.ModelShift = 0.0
    self.AddShaderReplacement(vtk.vtkShader.Fragment,
      '//VTK::Color::Dec', True, # Before doing standard replacements
      '''\
//VTK::Color::Dec
#define PI2 1.57079632679
uniform float diffusePowerUniform;
uniform float specularMultUniform;
uniform float fresnelPowerUniform;
uniform float transparencyUniform;
uniform float modelShiftUniform;
float p = clamp(abs(fresnelPowerUniform), 0.0, 2.0);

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
      False
    )
    self.AddShaderReplacement(vtk.vtkShader.Fragment,
      '//VTK::Light::Dec', True, # Before doing standard replacements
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
      False
    )
    self.AddShaderReplacement(vtk.vtkShader.Fragment,
      '//VTK::Light::Impl', True, # Before doing standard replacements (which are prevented)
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
  fragOutput0 = vec4(color, alpha * opacityUniform);
''',
      False
    )

  @vtk.calldata_type(vtk.VTK_OBJECT)
  def update_shader(self, caller, event, program):
    try:
      self.DiffusePower = self.texture.dpower
      self.SpecularMult = max(self.texture.specular, 1.0)
      self.Transparency = self.texture.transparency
      self.Fresnel = self.texture.fresnel
      self.ModelShift = self.texture.shift
    except:
      pass
    if (program is not None):
      program.SetUniformf('diffusePowerUniform', self.DiffusePower)
      program.SetUniformf('specularMultUniform', self.SpecularMult)
      program.SetUniformf('transparencyUniform', self.Transparency)
      program.SetUniformf('fresnelPowerUniform', self.Fresnel)
      program.SetUniformf('modelShiftUniform', self.ModelShift)
