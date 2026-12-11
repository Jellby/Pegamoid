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
