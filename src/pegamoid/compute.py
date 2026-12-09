################################################################################
# Multithreaded CPU, Numba JIT, and GPU (CuPy / PyTorch) orbital evaluation
################################################################################
# License: GPL v3.0
# © 2026, Ignacio Fdez. Galván
################################################################################

import os
import sys
import math
import struct
import hashlib
import atexit
import ctypes
import tempfile
import threading
import contextlib
import importlib.util
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import numpy as np

try:
  from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:
  _threadpool_limits = None

try:
  from threadpoolctl import ThreadpoolController as _ThreadpoolController
except ImportError:
  _ThreadpoolController = None


_BLAS_SYMBOLS = (
  ('openblas_get_num_threads64_', 'openblas_set_num_threads64_'),
  ('openblas_get_num_threads', 'openblas_set_num_threads'),
  ('scipy_openblas_get_num_threads64_', 'scipy_openblas_set_num_threads64_'),
  ('scipy_openblas_get_num_threads', 'scipy_openblas_set_num_threads'),
  ('MKL_Get_Max_Threads', 'MKL_Set_Num_Threads'),
  ('bli_thread_get_num_threads', 'bli_thread_set_num_threads'),
)
_blas_scanned_paths = set()
_blas_seen_addrs = set()
_blas_controllers = []
_tp_controller = None
_blas_last_mod_count = -1
_blas_lock = threading.Lock()


def _iter_loaded_lib_paths():
  paths = set()
  if os.path.exists('/proc/self/maps'):
    try:
      with open('/proc/self/maps', 'r') as f:
        for line in f:
          parts = line.strip().split(None, 5)
          if (len(parts) == 6) and parts[5].startswith('/'):
            paths.add(parts[5])
    except OSError:
      pass
  elif (sys.platform == 'darwin'):
    try:
      libc = ctypes.CDLL(None)
      cnt_fn = libc._dyld_image_count
      cnt_fn.restype = ctypes.c_uint32
      name_fn = libc._dyld_get_image_name
      name_fn.argtypes = [ctypes.c_uint32]
      name_fn.restype = ctypes.c_char_p
      for i in range(cnt_fn()):
        raw = name_fn(i)
        if raw:
          paths.add(raw.decode('utf-8', errors='ignore'))
    except Exception:
      pass
  elif (os.name == 'nt'):
    try:
      from ctypes import wintypes
      kernel32 = ctypes.windll.kernel32
      psapi = ctypes.windll.psapi
      hproc = kernel32.GetCurrentProcess()
      hmods = (wintypes.HMODULE * 1024)()
      needed = wintypes.DWORD()
      if psapi.EnumProcessModules(hproc, ctypes.byref(hmods), ctypes.sizeof(hmods), ctypes.byref(needed)):
        count = min(1024, needed.value // ctypes.sizeof(wintypes.HMODULE))
        buf = ctypes.create_unicode_buffer(1024)
        for i in range(count):
          if psapi.GetModuleFileNameExW(hproc, hmods[i], buf, 1024):
            paths.add(buf.value)
    except Exception:
      pass
  return paths


def _get_blas_controllers():
  global _blas_last_mod_count, _tp_controller
  mod_count = len(sys.modules)
  if (mod_count == _blas_last_mod_count):
    return _blas_controllers
  with _blas_lock:
    if (mod_count == _blas_last_mod_count):
      return _blas_controllers
    for path in _iter_loaded_lib_paths():
      if (path in _blas_scanned_paths):
        continue
      _blas_scanned_paths.add(path)
      base = os.path.basename(path).lower()
      if not any(k in base for k in ('blas', 'mkl', 'blis')):
        continue
      if not os.path.isfile(path):
        continue
      try:
        lib = ctypes.CDLL(path)
      except OSError:
        continue
      for gname, sname in _BLAS_SYMBOLS:
        if hasattr(lib, gname) and hasattr(lib, sname):
          try:
            gfn = getattr(lib, gname)
            sfn = getattr(lib, sname)
            addr = ctypes.cast(sfn, ctypes.c_void_p).value
            if (addr in _blas_seen_addrs):
              continue
            gfn.argtypes = []
            gfn.restype = ctypes.c_int
            sfn.argtypes = [ctypes.c_int]
            sfn.restype = None
            _blas_seen_addrs.add(addr)
            _blas_controllers.append((gfn, sfn))
          except Exception:
            pass
    if (_ThreadpoolController is not None):
      try:
        _tp_controller = _ThreadpoolController()
      except Exception:
        _tp_controller = None
    _blas_last_mod_count = mod_count
  return _blas_controllers


@contextlib.contextmanager
def _limit_blas_threads(n):
  limit = max(1, int(n))
  saved = []
  ctls = _get_blas_controllers()
  for gfn, sfn in ctls:
    try:
      prev = int(gfn())
      if (prev != limit):
        sfn(limit)
        saved.append((sfn, prev))
    except Exception:
      pass
  try:
    if ctls:
      yield
    elif (_tp_controller is not None):
      with _tp_controller.limit(limits=limit):
        yield
    elif (_threadpool_limits is not None):
      with _threadpool_limits(limits=limit):
        yield
    else:
      yield
  finally:
    for sfn, prev in saved:
      try:
        sfn(max(1, prev))
      except Exception:
        pass


_applied_thread_state = (None, -1)


def _apply_global_thread_limits(threads):
  global _applied_thread_state
  limit = max(1, int(threads))
  mod_cnt = len(sys.modules)
  if (_applied_thread_state == (limit, mod_cnt)):
    return
  _applied_thread_state = (limit, mod_cnt)
  for var in (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'BLIS_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS',
  ):
    os.environ[var] = str(limit)
  for _, sfn in _get_blas_controllers():
    try:
      sfn(limit)
    except Exception:
      pass
  if (_threadpool_limits is not None):
    try:
      _threadpool_limits(limits=limit)
    except Exception:
      pass
  vtk_mod = sys.modules.get('vtk')
  if (vtk_mod is not None) and hasattr(vtk_mod, 'vtkSMPTools'):
    smp = vtk_mod.vtkSMPTools
    try:
      if hasattr(smp, 'GetBackend') and (smp.GetBackend() != 'Sequential') and hasattr(smp, 'Initialize'):
        smp.Initialize(limit)
    except Exception:
      pass
  torch_mod = sys.modules.get('torch')
  if (torch_mod is not None) and hasattr(torch_mod, 'set_num_threads'):
    try:
      torch_mod.set_num_threads(limit)
    except Exception:
      pass


def parse_threads(val):
  if (val is None):
    return None
  try:
    n = int(str(val).strip())
    if (n >= 1):
      return n
  except (ValueError, TypeError):
    pass
  return None


try:
  from pegamoid import _INITIAL_OMP_THREADS
except ImportError:
  _INITIAL_OMP_THREADS = os.environ.get('OMP_NUM_THREADS')


def default_threads():
  ncpu = os.cpu_count() or 1
  env_t = parse_threads(os.environ.get('PEGAMOID_THREADS'))
  if (env_t is not None):
    return env_t
  omp_t = parse_threads(_INITIAL_OMP_THREADS)
  if (omp_t is not None):
    return min(ncpu, omp_t)
  return min(4, ncpu)


def normalize_backend_name(name):
  if (name is None):
    return 'auto'
  s = str(name).strip().lower()
  if (s in ('auto', 'cupy', 'torch', 'numba', 'numpy', 'gpu', 'cpu')):
    return s
  return 'auto'


_config = {
  'backend': normalize_backend_name(os.environ.get('PEGAMOID_BACKEND', 'auto')),
  'threads': default_threads(),
  'scratch_dir': None,
}
_apply_global_thread_limits(_config['threads'])

_probe_cache = {}
_numba_kernels = None
_compiled_ready = {
  'numpy': True,
  'numba': False,
  'cupy': False,
  'torch': False,
}


def _notify_status(callback, text, force=False):
  if (callback is None):
    return
  if force:
    try:
      callback(text, force=True)
      return
    except TypeError:
      pass
  callback(text)


def _probe_cupy():
  if ('cupy' in _probe_cache):
    return _probe_cache['cupy']
  info = {'available': False, 'device': None, 'module': None}
  if (importlib.util.find_spec('cupy') is not None):
    try:
      if ('CUPY_CACHE_DIR' not in os.environ):
        home = os.path.expanduser('~')
        cupy_dir = os.path.join(home, '.cupy')
        target_check = cupy_dir if os.path.exists(cupy_dir) else home
        if (not os.access(target_check, os.W_OK)):
          cupy_cache = os.path.join(tempfile.gettempdir(), 'pegamoid_cupy_{0}'.format(os.getuid() if hasattr(os, 'getuid') else 'cache'))
          os.makedirs(cupy_cache, exist_ok=True)
          os.environ['CUPY_CACHE_DIR'] = cupy_cache
      import cupy as cp
      if (cp.cuda.runtime.getDeviceCount() > 0):
        dev_id = cp.cuda.Device().id
        buf = (cp.zeros(4, dtype=cp.float64) - 1.0).get()
        if (buf.shape == (4,)) and np.allclose(buf, -1.0):
          props = cp.cuda.runtime.getDeviceProperties(dev_id)
          dev_name = props.get('name', b'GPU')
          if isinstance(dev_name, bytes):
            dev_name = dev_name.decode('utf-8', errors='replace')
          info = {'available': True, 'device': dev_name, 'module': cp}
    except Exception:
      pass
  _probe_cache['cupy'] = info
  return info


def _probe_torch():
  if ('torch' in _probe_cache):
    return _probe_cache['torch']
  info = {'available': False, 'device': None, 'module': None, 'torch_device': 'cuda'}
  if (importlib.util.find_spec('torch') is not None):
    try:
      import torch
      if (torch.cuda.is_available()):
        buf = torch.empty(4, dtype=torch.float64, device='cuda').cpu().numpy()
        if (buf.shape == (4,)):
          dev_name = torch.cuda.get_device_name(0)
          info = {'available': True, 'device': dev_name, 'module': torch, 'torch_device': 'cuda'}
    except Exception:
      pass
  _probe_cache['torch'] = info
  return info


def _probe_numba():
  if ('numba' in _probe_cache):
    return _probe_cache['numba']
  info = {'available': False, 'device': 'CPU', 'module': None}
  if (importlib.util.find_spec('numba') is not None):
    try:
      import numba
      info = {'available': True, 'device': 'CPU (Numba {0})'.format(numba.__version__), 'module': numba}
    except Exception:
      pass
  _probe_cache['numba'] = info
  return info


def get_available_backends():
  return {
    'cupy': _probe_cupy(),
    'torch': _probe_torch(),
    'numba': _probe_numba(),
    'numpy': {'available': True, 'device': 'CPU (NumPy {0})'.format(np.__version__), 'module': np},
  }


def resolve_backend(requested=None):
  req = normalize_backend_name(_config['backend'] if (requested is None) else requested)
  if (req == 'numpy'):
    return 'numpy'
  if (req == 'numba'):
    return 'numba' if _probe_numba()['available'] else 'numpy'
  if (req == 'cpu'):
    return 'numba' if _probe_numba()['available'] else 'numpy'
  if (req == 'cupy'):
    if _probe_cupy()['available']:
      return 'cupy'
    return resolve_backend('cpu')
  if (req == 'torch'):
    if _probe_torch()['available']:
      return 'torch'
    return resolve_backend('cpu')
  if (req == 'gpu'):
    if _probe_cupy()['available']:
      return 'cupy'
    if _probe_torch()['available']:
      return 'torch'
    return resolve_backend('cpu')
  # 'auto': prefer GPU (cupy -> torch), then CPU (numba -> numpy)
  if _probe_cupy()['available']:
    return 'cupy'
  if _probe_torch()['available']:
    return 'torch'
  if _probe_numba()['available']:
    return 'numba'
  return 'numpy'


def set_compute_options(backend=None, threads=None, scratch_dir=None):
  if (backend is not None):
    _config['backend'] = normalize_backend_name(backend)
  if (threads is not None):
    t = parse_threads(threads)
    if (t is not None):
      _config['threads'] = t
      _apply_global_thread_limits(t)
  if (scratch_dir is not None):
    _config['scratch_dir'] = scratch_dir


def get_compute_options():
  return (_config['backend'], _config['threads'])


def is_gpu_backend(backend=None):
  return resolve_backend(backend) in ('cupy', 'torch')


def needs_compilation(backend=None):
  return not _compiled_ready.get(resolve_backend(backend), True)


def compute_summary():
  active = resolve_backend()
  cfg_b = _config['backend']
  threads = _config['threads']
  if (active == 'cupy'):
    dev = _probe_cupy()['device']
    desc = 'GPU / CuPy ({0})'.format(dev)
  elif (active == 'torch'):
    dev = _probe_torch()['device']
    desc = 'GPU / PyTorch ({0})'.format(dev)
  elif (active == 'numba'):
    desc = 'CPU / Numba ({0} thread{1})'.format(threads, '' if (threads == 1) else 's')
  else:
    desc = 'CPU / NumPy ({0} thread{1})'.format(threads, '' if (threads == 1) else 's')
  if (cfg_b == 'auto'):
    return 'Auto -> {0}'.format(desc)
  return desc


def _compute_prim_rcut2(e, max_abs_c0, max_l_2p, l):
  if ((e <= 0.0) or (max_abs_c0 == 0.0)):
    return 0.0
  # Upper bound on |C0 * r^(l + 2p) * (1 + 2*(2l+3+2p)*e + 4*e^2*r^2) * exp(-e * r^2)| < 1e-16
  pref = max_abs_c0 * (1.0 + 2.0 * (2 * l + 3 + max_l_2p) * e + 4.0 * e * e)
  half_pow = (max_l_2p // 2) + 2
  u = max(42.0, float(half_pow + 2))
  for _ in range(40):
    r2 = u / e
    r_fac = (r2 ** half_pow) if (r2 > 1.0) else 1.0
    val = pref * r_fac * math.exp(-u)
    if (val < 1e-16):
      return r2
    u += 6.0
  return u / e


class CompiledBasis(object):

  def __init__(self, orb):
    self.nbas = int(sum(orb.N_bas))
    self._gpu_data = {}

    centers_xyz = []
    center_cl_ranges = []
    center_rcut2 = []

    cl_groups = []
    # Flat arrays for Numba
    nb_cl_l = []
    nb_cl_rcut2 = []
    nb_cl_prim_start = []
    nb_cl_prim_end = []
    nb_cl_sh_start = []
    nb_cl_sh_end = []
    nb_cl_ang_start = []
    nb_cl_ang_end = []

    nb_prim_exp = []
    nb_prim_rcut2 = []

    nb_sh_p = []
    nb_sh_c_start = []
    nb_sh_c0 = []
    nb_sh_c1 = []
    nb_sh_c2 = []

    nb_ang_cart = []
    nb_ang_t_start = []
    nb_ang_t_end = []
    nb_term_c = []
    nb_term_lx = []
    nb_term_ly = []
    nb_term_lz = []

    # Mapping from (ang_global_idx, local_shell_idx) -> global bf index (-1 if unused)
    nb_ang_sh_bf_rows = []
    max_shells_per_cl = 1
    max_l = 0

    f = 0
    for c in orb.centers:
      # Map out all basis functions on this center in exact _eval_ao order
      c_subshells = []
      for l, ll in enumerate(c['basis']):
        nshells = len(ll)
        if (nshells == 0):
          continue
        ang_map = {}
        ang_list = []
        bf_entries = []
        for m in range(-l, l * (l + 1) // 2 + 1):
          for s, p in enumerate(ll):
            if ((l, s) in c['cart']):
              cart = True
            else:
              cart = False
              if (m > l):
                continue
            key = (m, cart)
            if (key not in ang_map):
              ang_map[key] = len(ang_list)
              ang_list.append(key)
            bf_entries.append((ang_map[key], s, f))
            f += 1
        if bf_entries:
          c_subshells.append((l, ll, ang_list, bf_entries))

      if (not c_subshells):
        continue

      cl_start = len(cl_groups)
      c_max_rcut2 = 0.0
      centers_xyz.append(np.asarray(c['xyz'], dtype=np.float64))

      for l, ll, ang_list, bf_entries in c_subshells:
        max_l = max(max_l, l)
        nshells = len(ll)
        max_shells_per_cl = max(max_shells_per_cl, nshells)

        # Unique primitive exponents across shells of this (center, l)
        exp_list = []
        exp_map = {}
        for s, p in enumerate(ll):
          for e, coeff in p[1]:
            if (coeff != 0.0):
              ef = float(e)
              if (ef not in exp_map):
                exp_map[ef] = len(exp_list)
                exp_list.append(ef)
        nprim = len(exp_list)
        e_arr = np.array(exp_list, dtype=np.float64)

        C0 = np.zeros((nshells, nprim), dtype=np.float64)
        C1 = np.zeros((nshells, nprim), dtype=np.float64)
        C2 = np.zeros((nshells, nprim), dtype=np.float64)
        p_arr = np.zeros(nshells, dtype=np.int32)

        for s, p in enumerate(ll):
          p_pow = int(p[0])
          p_arr[s] = p_pow
          if (p_pow > 0):
            m_frac = Fraction(2 * l + 1, 2 * l + 4 * p_pow + 1)
            for ii in range(2 * l + 1, 2 * l + 4 * p_pow, 2):
              m_frac /= ii
            m_cont = math.sqrt(float(m_frac))
          else:
            m_cont = 1.0
          for e, coeff in p[1]:
            if (coeff != 0.0):
              ef = float(e)
              k = exp_map[ef]
              norm = ((2.0 * ef) ** (3 + 2 * l) / (math.pi ** 3)) ** 0.25
              if (p_pow > 0):
                norm *= m_cont * ((4.0 * ef) ** p_pow)
              nc0 = float(coeff) * norm
              C0[s, k] += nc0
              C1[s, k] -= nc0 * ef
              C2[s, k] += nc0 * ef * ef

        prim_rcut2 = np.zeros(nprim, dtype=np.float64)
        max_l_2p = int(l + 2 * np.max(p_arr))
        for k in range(nprim):
          max_c0 = float(np.max(np.abs(C0[:, k]))) if (nshells > 0) else 0.0
          prim_rcut2[k] = _compute_prim_rcut2(e_arr[k], max_c0, max_l_2p, l)
        cl_rc2 = float(np.max(prim_rcut2)) if (nprim > 0) else 0.0
        c_max_rcut2 = max(c_max_rcut2, cl_rc2)

        # Monomial table for vectorized NumPy / GPU angular evaluation
        mono_list = []
        mono_map = {}
        nang = len(ang_list)
        ang_terms_raw = []
        ang_cart_flags = np.zeros(nang, dtype=np.bool_)
        for a_idx, (m, cart) in enumerate(ang_list):
          ang_cart_flags[a_idx] = cart
          if cart:
            ly = int(math.floor((math.sqrt(8 * (m + l) + 1) - 1) / 2))
            lz = m + l - ly * (ly + 1) // 2
            lx = l - ly
            ly -= lz
            terms = [[math.sqrt(2.0 ** l), [lx, ly, lz]]]
          else:
            terms = orb.sph_c[l][m]
          ang_terms_raw.append(terms)
          for tc, (lx, ly, lz) in terms:
            mkey = (int(lx), int(ly), int(lz))
            if (mkey not in mono_map):
              mono_map[mkey] = len(mono_list)
              mono_list.append(mkey)

        nmono = len(mono_list)
        T_mat = np.zeros((nang, nmono), dtype=np.float64)
        for a_idx, terms in enumerate(ang_terms_raw):
          for tc, (lx, ly, lz) in terms:
            q = mono_map[(int(lx), int(ly), int(lz))]
            T_mat[a_idx, q] += float(tc)
        mono_lxyz = np.array(mono_list, dtype=np.int32).reshape(nmono, 3) if (nmono > 0) else np.zeros((0, 3), dtype=np.int32)

        bf_a = np.array([e[0] for e in bf_entries], dtype=np.int32)
        bf_s = np.array([e[1] for e in bf_entries], dtype=np.int32)
        bf_f = np.array([e[2] for e in bf_entries], dtype=np.int32)
        f0 = int(bf_f[0])
        f1 = int(bf_f[-1]) + 1
        is_grid = bool(
          (len(bf_f) == nang * nshells)
          and np.array_equal(bf_a, np.repeat(np.arange(nang), nshells))
          and np.array_equal(bf_s, np.tile(np.arange(nshells), nang))
        )

        cl_groups.append({
          'center_idx': len(centers_xyz) - 1,
          'l': l,
          'rcut2': cl_rc2,
          'e_arr': e_arr,
          'prim_rcut2': prim_rcut2,
          'p_arr': p_arr,
          'has_contaminants': bool(np.any(p_arr > 0)),
          'C0': C0,
          'C1': C1,
          'C2': C2,
          'T_mat': T_mat,
          'mono_lxyz': mono_lxyz,
          'ang_cart': ang_cart_flags,
          'has_cart': bool(np.any(ang_cart_flags)),
          'bf_a': bf_a,
          'bf_s': bf_s,
          'bf_f': bf_f,
          'f0': f0,
          'f1': f1,
          'is_grid': is_grid,
          'bf_triples': [(int(bf_a[i]), int(bf_s[i]), int(bf_f[i] - f0)) for i in range(len(bf_f))],
        })

        # Populate flat Numba tables
        p_start = len(nb_prim_exp)
        nb_prim_exp.extend(e_arr.tolist())
        nb_prim_rcut2.extend(prim_rcut2.tolist())
        p_end = len(nb_prim_exp)

        sh_start = len(nb_sh_p)
        for s in range(nshells):
          nb_sh_p.append(int(p_arr[s]))
          nb_sh_c_start.append(len(nb_sh_c0))
          nb_sh_c0.extend(C0[s].tolist())
          nb_sh_c1.extend(C1[s].tolist())
          nb_sh_c2.extend(C2[s].tolist())
        sh_end = len(nb_sh_p)

        ang_start = len(nb_ang_cart)
        bf_lookup = {(e[0], e[1]): e[2] for e in bf_entries}
        for a_idx, terms in enumerate(ang_terms_raw):
          nb_ang_cart.append(bool(ang_cart_flags[a_idx]))
          t0 = len(nb_term_c)
          for tc, (lx, ly, lz) in terms:
            nb_term_c.append(float(tc))
            nb_term_lx.append(int(lx))
            nb_term_ly.append(int(ly))
            nb_term_lz.append(int(lz))
          t1 = len(nb_term_c)
          nb_ang_t_start.append(t0)
          nb_ang_t_end.append(t1)
          row = [-1] * nshells
          for s in range(nshells):
            row[s] = bf_lookup.get((a_idx, s), -1)
          nb_ang_sh_bf_rows.append(row)
        ang_end = len(nb_ang_cart)

        nb_cl_l.append(int(l))
        nb_cl_rcut2.append(cl_rc2)
        nb_cl_prim_start.append(p_start)
        nb_cl_prim_end.append(p_end)
        nb_cl_sh_start.append(sh_start)
        nb_cl_sh_end.append(sh_end)
        nb_cl_ang_start.append(ang_start)
        nb_cl_ang_end.append(ang_end)

      cl_end = len(cl_groups)
      center_cl_ranges.append((cl_start, cl_end))
      center_rcut2.append(c_max_rcut2)

    assert f == self.nbas, (f, self.nbas)

    nc = len(centers_xyz)
    self.centers_xyz = np.array(centers_xyz, dtype=np.float64).reshape(nc, 3) if (nc > 0) else np.zeros((0, 3), dtype=np.float64)
    self.center_cl_ranges = center_cl_ranges
    self.center_rcut2 = np.array(center_rcut2, dtype=np.float64)
    self.cl_groups = cl_groups
    self.max_l = max_l
    self.max_shells_per_cl = max_shells_per_cl

    # Finalize flat Numba arrays
    self.nb_center_cl_start = np.array([r[0] for r in center_cl_ranges], dtype=np.int32)
    self.nb_center_cl_end = np.array([r[1] for r in center_cl_ranges], dtype=np.int32)
    self.nb_cl_l = np.array(nb_cl_l, dtype=np.int32)
    self.nb_cl_rcut2 = np.array(nb_cl_rcut2, dtype=np.float64)
    self.nb_cl_prim_start = np.array(nb_cl_prim_start, dtype=np.int32)
    self.nb_cl_prim_end = np.array(nb_cl_prim_end, dtype=np.int32)
    self.nb_cl_sh_start = np.array(nb_cl_sh_start, dtype=np.int32)
    self.nb_cl_sh_end = np.array(nb_cl_sh_end, dtype=np.int32)
    self.nb_cl_ang_start = np.array(nb_cl_ang_start, dtype=np.int32)
    self.nb_cl_ang_end = np.array(nb_cl_ang_end, dtype=np.int32)

    self.nb_prim_exp = np.array(nb_prim_exp, dtype=np.float64)
    self.nb_prim_rcut2 = np.array(nb_prim_rcut2, dtype=np.float64)
    self.nb_sh_p = np.array(nb_sh_p, dtype=np.int32)
    self.nb_sh_c_start = np.array(nb_sh_c_start, dtype=np.int32)
    self.nb_sh_c0 = np.array(nb_sh_c0, dtype=np.float64)
    self.nb_sh_c1 = np.array(nb_sh_c1, dtype=np.float64)
    self.nb_sh_c2 = np.array(nb_sh_c2, dtype=np.float64)

    self.nb_ang_cart = np.array(nb_ang_cart, dtype=np.bool_)
    self.nb_ang_t_start = np.array(nb_ang_t_start, dtype=np.int32)
    self.nb_ang_t_end = np.array(nb_ang_t_end, dtype=np.int32)
    self.nb_term_c = np.array(nb_term_c, dtype=np.float64)
    self.nb_term_lx = np.array(nb_term_lx, dtype=np.int32)
    self.nb_term_ly = np.array(nb_term_ly, dtype=np.int32)
    self.nb_term_lz = np.array(nb_term_lz, dtype=np.int32)

    nang_tot = len(nb_ang_sh_bf_rows)
    ang_sh_bf = np.full((nang_tot, max_shells_per_cl), -1, dtype=np.int32)
    for ia, row in enumerate(nb_ang_sh_bf_rows):
      ang_sh_bf[ia, :len(row)] = row
    self.nb_ang_sh_bf = ang_sh_bf


def get_compiled_basis(orb):
  cb = getattr(orb, '_compiled_basis', None)
  if ((cb is None) or (getattr(orb, '_compiled_centers_id', None) != id(orb.centers))):
    cb = CompiledBasis(orb)
    orb._compiled_basis = cb
    orb._compiled_centers_id = id(orb.centers)
  return cb


# ==============================================================================
# 1. Multithreaded Vectorized NumPy Backend
# ==============================================================================

def _active_runs(mask):
  runs = []
  n = mask.shape[0]
  i = 0
  while (i < n):
    if mask[i]:
      j = i + 1
      while (j < n) and mask[j]:
        j += 1
      runs.append((i, j))
      i = j
    else:
      i += 1
  return runs


def _grid_view(out_ao, comp, f0, f1, p0, p1, nang, nsh, npts):
  sub = out_ao[comp, f0:f1, p0:p1]
  s_bf, s_pt = sub.strides
  return np.lib.stride_tricks.as_strided(sub, shape=(nang, nsh, npts), strides=(nsh * s_bf, s_bf, s_pt))


def _numpy_eval_ao_slice(cb, x, y, z, todo_bf, der, out_ao, p0, p1):
  xs = x[p0:p1]
  ys = y[p0:p1]
  zs = z[p0:p1]
  npts = p1 - p0
  if (npts <= 0):
    return

  all_todo = bool(todo_bf.all())
  ones = np.ones(npts, dtype=np.float64)

  for ic in range(cb.centers_xyz.shape[0]):
    cl0, cl1 = cb.center_cl_ranges[ic]
    c_f0 = cb.cl_groups[cl0]['f0']
    c_f1 = cb.cl_groups[cl1 - 1]['f1']
    if all_todo:
      c_all = True
      c_todo = None
    else:
      c_todo = todo_bf[c_f0:c_f1]
      if (not c_todo.any()):
        continue
      c_all = bool(c_todo.all())

    cxyz = cb.centers_xyz[ic]
    x0 = xs - cxyz[0]
    y0 = ys - cxyz[1]
    z0 = zs - cxyz[2]
    r2 = x0 * x0 + y0 * y0 + z0 * z0
    r2_min = float(r2.min())

    if (r2_min > cb.center_rcut2[ic]):
      if c_all:
        out_ao[:, c_f0:c_f1, p0:p1] = 0.0
      else:
        for r0, r1 in _active_runs(c_todo):
          out_ao[:, c_f0 + r0:c_f0 + r1, p0:p1] = 0.0
      continue

    max_lc = 0
    for cl_idx in range(cl0, cl1):
      g = cb.cl_groups[cl_idx]
      if (g['l'] > max_lc) and (c_all or todo_bf[g['f0']:g['f1']].any()):
        max_lc = g['l']

    xp = [ones]
    yp = [ones]
    zp = [ones]
    if (max_lc >= 1):
      xp.append(x0)
      yp.append(y0)
      zp.append(z0)
      for _ in range(2, max_lc + 1):
        xp.append(xp[-1] * x0)
        yp.append(yp[-1] * y0)
        zp.append(zp[-1] * z0)

    neg_r2 = -r2[np.newaxis, :]

    for cl_idx in range(cl0, cl1):
      g = cb.cl_groups[cl_idx]
      f0 = g['f0']
      f1 = g['f1']
      if c_all:
        all_sub = True
        sub_todo = None
      else:
        sub_todo = todo_bf[f0:f1]
        if (not sub_todo.any()):
          continue
        all_sub = bool(sub_todo.all())

      if (r2_min > g['rcut2']):
        if all_sub:
          out_ao[:, f0:f1, p0:p1] = 0.0
        else:
          for r0, r1 in _active_runs(sub_todo):
            out_ao[:, f0 + r0:f0 + r1, p0:p1] = 0.0
        continue

      prim_keep = (r2_min <= g['prim_rcut2'])
      if prim_keep.all():
        e_keep = g['e_arr']
        C0_k = g['C0']
        C1_k = g['C1']
        C2_k = g['C2']
      elif (not prim_keep.any()):
        if all_sub:
          out_ao[:, f0:f1, p0:p1] = 0.0
        else:
          for r0, r1 in _active_runs(sub_todo):
            out_ao[:, f0 + r0:f0 + r1, p0:p1] = 0.0
        continue
      else:
        e_keep = g['e_arr'][prim_keep]
        C0_k = g['C0'][:, prim_keep]
        C1_k = g['C1'][:, prim_keep] if (der > 0) else None
        C2_k = g['C2'][:, prim_keep] if (der > 1) else None

      G_exp = np.exp(e_keep[:, np.newaxis] * neg_r2)
      rad0 = np.dot(C0_k, G_exp)
      if (der > 0):
        rad1 = np.dot(C1_k, G_exp)
        if (der > 1):
          rad2 = np.dot(C2_k, G_exp)

      if g['has_contaminants']:
        for s_idx, p_pow in enumerate(g['p_arr']):
          if (p_pow > 0):
            prad = r2 ** p_pow
            if (der > 0):
              prad1 = p_pow * (r2 ** (p_pow - 1)) if (p_pow > 1) else np.full(npts, float(p_pow), dtype=np.float64)
              if (der > 1):
                prad2 = (p_pow * (p_pow - 1)) * (r2 ** (p_pow - 2)) if (p_pow > 2) else (np.full(npts, 2.0, dtype=np.float64) if (p_pow == 2) else 0.0)
                rad2[s_idx] = prad2 * rad0[s_idx] + 2.0 * prad1 * rad1[s_idx] + prad * rad2[s_idx]
              rad1[s_idx] = prad1 * rad0[s_idx] + prad * rad1[s_idx]
            rad0[s_idx] = prad * rad0[s_idx]

      l = g['l']
      R0 = rad0
      if (der > 0):
        R1 = 2.0 * rad1
        if (der == 2):
          R2 = (2.0 * (2 * l + 3)) * rad1 + 4.0 * r2[np.newaxis, :] * rad2
        elif (der >= 3):
          Q2 = 4.0 * rad2

      mono_lxyz = g['mono_lxyz']
      nmono = mono_lxyz.shape[0]
      T_mat = g['T_mat']
      M0 = np.empty((nmono, npts), dtype=np.float64)
      for q in range(nmono):
        lx, ly, lz = mono_lxyz[q]
        np.multiply(xp[lx], yp[ly], out=M0[q])
        if (lz > 0):
          np.multiply(M0[q], zp[lz], out=M0[q])
      ang0 = np.dot(T_mat, M0)

      use_grid = g['is_grid'] and all_sub
      nang = ang0.shape[0]
      nsh = R0.shape[0]

      if (der == 0):
        if use_grid:
          v0 = _grid_view(out_ao, 0, f0, f1, p0, p1, nang, nsh, npts)
          np.multiply(ang0[:, np.newaxis, :], R0[np.newaxis, :, :], out=v0, casting='same_kind')
        else:
          for ia, is_sh, lf in g['bf_triples']:
            if (all_sub or sub_todo[lf]):
              np.multiply(ang0[ia], R0[is_sh], out=out_ao[0, f0 + lf, p0:p1], casting='same_kind')
      else:
        if (l > 0):
          Mdx = np.zeros((nmono, npts), dtype=np.float64)
          Mdy = np.zeros((nmono, npts), dtype=np.float64)
          Mdz = np.zeros((nmono, npts), dtype=np.float64)
          for q in range(nmono):
            lx, ly, lz = mono_lxyz[q]
            if (lx > 0):
              Mdx[q] = (lx * xp[lx - 1]) * (yp[ly] * zp[lz])
            if (ly > 0):
              Mdy[q] = (ly * yp[ly - 1]) * (xp[lx] * zp[lz])
            if (lz > 0):
              Mdz[q] = (lz * zp[lz - 1]) * (xp[lx] * yp[ly])
          ang_dx = np.dot(T_mat, Mdx)
          ang_dy = np.dot(T_mat, Mdy)
          ang_dz = np.dot(T_mat, Mdz)

        if (der == 2) and g['has_cart'] and (l >= 2):
          Mlap = np.zeros((nmono, npts), dtype=np.float64)
          for q in range(nmono):
            lx, ly, lz = mono_lxyz[q]
            if (lx > 1):
              Mlap[q] += (lx * (lx - 1) * xp[lx - 2]) * (yp[ly] * zp[lz])
            if (ly > 1):
              Mlap[q] += (ly * (ly - 1) * yp[ly - 2]) * (xp[lx] * zp[lz])
            if (lz > 1):
              Mlap[q] += (lz * (lz - 1) * zp[lz - 2]) * (xp[lx] * yp[ly])
          ang_lap_all = np.dot(T_mat, Mlap)
          ang_lap_all[~g['ang_cart']] = 0.0
        else:
          ang_lap_all = None

        if (der >= 3) and (l >= 2):
          M2 = np.zeros((nmono, 6, npts), dtype=np.float64)
          for q in range(nmono):
            lx, ly, lz = mono_lxyz[q]
            if (lx > 1):
              M2[q, 0] = (lx * (lx - 1) * xp[lx - 2]) * (yp[ly] * zp[lz])
            if (lx > 0) and (ly > 0):
              M2[q, 1] = (lx * ly * xp[lx - 1]) * (yp[ly - 1] * zp[lz])
            if (lx > 0) and (lz > 0):
              M2[q, 2] = (lx * lz * xp[lx - 1]) * (yp[ly] * zp[lz - 1])
            if (ly > 1):
              M2[q, 3] = (ly * (ly - 1) * yp[ly - 2]) * (xp[lx] * zp[lz])
            if (ly > 0) and (lz > 0):
              M2[q, 4] = (ly * lz * yp[ly - 1]) * (xp[lx] * zp[lz - 1])
            if (lz > 1):
              M2[q, 5] = (lz * (lz - 1) * zp[lz - 2]) * (xp[lx] * yp[ly])
          ang_d2 = np.dot(T_mat, M2.reshape(nmono, 6 * npts)).reshape(nang, 6, npts)
        else:
          ang_d2 = None

        if use_grid:
          a3 = ang0[:, np.newaxis, :]
          r0_3 = R0[np.newaxis, :, :]
          ar1 = a3 * R1[np.newaxis, :, :]
          v0 = _grid_view(out_ao, 0, f0, f1, p0, p1, nang, nsh, npts)
          v1 = _grid_view(out_ao, 1, f0, f1, p0, p1, nang, nsh, npts)
          v2 = _grid_view(out_ao, 2, f0, f1, p0, p1, nang, nsh, npts)
          v3 = _grid_view(out_ao, 3, f0, f1, p0, p1, nang, nsh, npts)
          np.multiply(a3, r0_3, out=v0, casting='same_kind')
          if (l == 0):
            np.multiply(x0[np.newaxis, np.newaxis, :], ar1, out=v1, casting='same_kind')
            np.multiply(y0[np.newaxis, np.newaxis, :], ar1, out=v2, casting='same_kind')
            np.multiply(z0[np.newaxis, np.newaxis, :], ar1, out=v3, casting='same_kind')
          else:
            v1[:] = ang_dx[:, np.newaxis, :] * r0_3 + x0[np.newaxis, np.newaxis, :] * ar1
            v2[:] = ang_dy[:, np.newaxis, :] * r0_3 + y0[np.newaxis, np.newaxis, :] * ar1
            v3[:] = ang_dz[:, np.newaxis, :] * r0_3 + z0[np.newaxis, np.newaxis, :] * ar1
          if (der == 2):
            v4 = _grid_view(out_ao, 4, f0, f1, p0, p1, nang, nsh, npts)
            if (ang_lap_all is not None):
              v4[:] = ang_lap_all[:, np.newaxis, :] * r0_3 + a3 * R2[np.newaxis, :, :]
            else:
              np.multiply(a3, R2[np.newaxis, :, :], out=v4, casting='same_kind')
          elif (der >= 3):
            v4 = _grid_view(out_ao, 4, f0, f1, p0, p1, nang, nsh, npts)
            v5 = _grid_view(out_ao, 5, f0, f1, p0, p1, nang, nsh, npts)
            v6 = _grid_view(out_ao, 6, f0, f1, p0, p1, nang, nsh, npts)
            v7 = _grid_view(out_ao, 7, f0, f1, p0, p1, nang, nsh, npts)
            v8 = _grid_view(out_ao, 8, f0, f1, p0, p1, nang, nsh, npts)
            v9 = _grid_view(out_ao, 9, f0, f1, p0, p1, nang, nsh, npts)
            r1_3 = R1[np.newaxis, :, :]
            aq2 = a3 * Q2[np.newaxis, :, :]
            xx3 = (x0 * x0)[np.newaxis, np.newaxis, :]
            xy3 = (x0 * y0)[np.newaxis, np.newaxis, :]
            xz3 = (x0 * z0)[np.newaxis, np.newaxis, :]
            yy3 = (y0 * y0)[np.newaxis, np.newaxis, :]
            yz3 = (y0 * z0)[np.newaxis, np.newaxis, :]
            zz3 = (z0 * z0)[np.newaxis, np.newaxis, :]
            if (l == 0):
              v4[:] = ar1 + xx3 * aq2
              v5[:] = xy3 * aq2
              v6[:] = xz3 * aq2
              v7[:] = ar1 + yy3 * aq2
              v8[:] = yz3 * aq2
              v9[:] = ar1 + zz3 * aq2
            elif (l == 1):
              x3 = x0[np.newaxis, np.newaxis, :]
              y3 = y0[np.newaxis, np.newaxis, :]
              z3 = z0[np.newaxis, np.newaxis, :]
              adx3 = ang_dx[:, np.newaxis, :]
              ady3 = ang_dy[:, np.newaxis, :]
              adz3 = ang_dz[:, np.newaxis, :]
              v4[:] = (2.0 * x3 * adx3 + a3) * r1_3 + xx3 * aq2
              v5[:] = (y3 * adx3 + x3 * ady3) * r1_3 + xy3 * aq2
              v6[:] = (z3 * adx3 + x3 * adz3) * r1_3 + xz3 * aq2
              v7[:] = (2.0 * y3 * ady3 + a3) * r1_3 + yy3 * aq2
              v8[:] = (z3 * ady3 + y3 * adz3) * r1_3 + yz3 * aq2
              v9[:] = (2.0 * z3 * adz3 + a3) * r1_3 + zz3 * aq2
            else:
              x3 = x0[np.newaxis, np.newaxis, :]
              y3 = y0[np.newaxis, np.newaxis, :]
              z3 = z0[np.newaxis, np.newaxis, :]
              adx3 = ang_dx[:, np.newaxis, :]
              ady3 = ang_dy[:, np.newaxis, :]
              adz3 = ang_dz[:, np.newaxis, :]
              v4[:] = ang_d2[:, 0, np.newaxis, :] * r0_3 + (2.0 * x3 * adx3 + a3) * r1_3 + xx3 * aq2
              v5[:] = ang_d2[:, 1, np.newaxis, :] * r0_3 + (y3 * adx3 + x3 * ady3) * r1_3 + xy3 * aq2
              v6[:] = ang_d2[:, 2, np.newaxis, :] * r0_3 + (z3 * adx3 + x3 * adz3) * r1_3 + xz3 * aq2
              v7[:] = ang_d2[:, 3, np.newaxis, :] * r0_3 + (2.0 * y3 * ady3 + a3) * r1_3 + yy3 * aq2
              v8[:] = ang_d2[:, 4, np.newaxis, :] * r0_3 + (z3 * ady3 + y3 * adz3) * r1_3 + yz3 * aq2
              v9[:] = ang_d2[:, 5, np.newaxis, :] * r0_3 + (2.0 * z3 * adz3 + a3) * r1_3 + zz3 * aq2
        else:
          for ia, is_sh, lf in g['bf_triples']:
            if (all_sub or sub_todo[lf]):
              bf_idx = f0 + lf
              a0v = ang0[ia]
              r0v = R0[is_sh]
              ar1v = a0v * R1[is_sh]
              np.multiply(a0v, r0v, out=out_ao[0, bf_idx, p0:p1], casting='same_kind')
              if (l == 0):
                np.multiply(x0, ar1v, out=out_ao[1, bf_idx, p0:p1], casting='same_kind')
                np.multiply(y0, ar1v, out=out_ao[2, bf_idx, p0:p1], casting='same_kind')
                np.multiply(z0, ar1v, out=out_ao[3, bf_idx, p0:p1], casting='same_kind')
              else:
                out_ao[1, bf_idx, p0:p1] = ang_dx[ia] * r0v + x0 * ar1v
                out_ao[2, bf_idx, p0:p1] = ang_dy[ia] * r0v + y0 * ar1v
                out_ao[3, bf_idx, p0:p1] = ang_dz[ia] * r0v + z0 * ar1v
              if (der == 2):
                if (ang_lap_all is not None):
                  out_ao[4, bf_idx, p0:p1] = ang_lap_all[ia] * r0v + a0v * R2[is_sh]
                else:
                  np.multiply(a0v, R2[is_sh], out=out_ao[4, bf_idx, p0:p1], casting='same_kind')
              elif (der >= 3):
                r1v = R1[is_sh]
                aq2v = a0v * Q2[is_sh]
                if (l == 0):
                  out_ao[4, bf_idx, p0:p1] = ar1v + (x0 * x0) * aq2v
                  out_ao[5, bf_idx, p0:p1] = (x0 * y0) * aq2v
                  out_ao[6, bf_idx, p0:p1] = (x0 * z0) * aq2v
                  out_ao[7, bf_idx, p0:p1] = ar1v + (y0 * y0) * aq2v
                  out_ao[8, bf_idx, p0:p1] = (y0 * z0) * aq2v
                  out_ao[9, bf_idx, p0:p1] = ar1v + (z0 * z0) * aq2v
                elif (l == 1):
                  adxv = ang_dx[ia]
                  adyv = ang_dy[ia]
                  adzv = ang_dz[ia]
                  out_ao[4, bf_idx, p0:p1] = (2.0 * x0 * adxv + a0v) * r1v + (x0 * x0) * aq2v
                  out_ao[5, bf_idx, p0:p1] = (y0 * adxv + x0 * adyv) * r1v + (x0 * y0) * aq2v
                  out_ao[6, bf_idx, p0:p1] = (z0 * adxv + x0 * adzv) * r1v + (x0 * z0) * aq2v
                  out_ao[7, bf_idx, p0:p1] = (2.0 * y0 * adyv + a0v) * r1v + (y0 * y0) * aq2v
                  out_ao[8, bf_idx, p0:p1] = (z0 * adyv + y0 * adzv) * r1v + (y0 * z0) * aq2v
                  out_ao[9, bf_idx, p0:p1] = (2.0 * z0 * adzv + a0v) * r1v + (z0 * z0) * aq2v
                else:
                  adxv = ang_dx[ia]
                  adyv = ang_dy[ia]
                  adzv = ang_dz[ia]
                  out_ao[4, bf_idx, p0:p1] = ang_d2[ia, 0] * r0v + (2.0 * x0 * adxv + a0v) * r1v + (x0 * x0) * aq2v
                  out_ao[5, bf_idx, p0:p1] = ang_d2[ia, 1] * r0v + (y0 * adxv + x0 * adyv) * r1v + (x0 * y0) * aq2v
                  out_ao[6, bf_idx, p0:p1] = ang_d2[ia, 2] * r0v + (z0 * adxv + x0 * adzv) * r1v + (x0 * z0) * aq2v
                  out_ao[7, bf_idx, p0:p1] = ang_d2[ia, 3] * r0v + (2.0 * y0 * adyv + a0v) * r1v + (y0 * y0) * aq2v
                  out_ao[8, bf_idx, p0:p1] = ang_d2[ia, 4] * r0v + (z0 * adyv + y0 * adzv) * r1v + (y0 * z0) * aq2v
                  out_ao[9, bf_idx, p0:p1] = ang_d2[ia, 5] * r0v + (2.0 * z0 * adzv + a0v) * r1v + (z0 * z0) * aq2v


_shared_executor = None
_shared_executor_workers = 0
_executor_lock = threading.Lock()


def _shutdown_shared_executor():
  global _shared_executor, _shared_executor_workers
  if (_shared_executor is not None):
    try:
      _shared_executor.shutdown(wait=False)
    except Exception:
      pass
    _shared_executor = None
    _shared_executor_workers = 0


atexit.register(_shutdown_shared_executor)


def _run_numpy_slices(npts, nthreads, fn, interrupt=False, blk=None, use_blas=True):
  if (blk is None):
    blk = max(256, (npts + max(1, 2 * nthreads) - 1) // max(1, 2 * nthreads))
  ranges = [(s, min(s + blk, npts)) for s in range(0, npts, blk)]
  if ((nthreads <= 1) or (len(ranges) <= 1)):
    if use_blas:
      with _limit_blas_threads(max(1, nthreads)):
        for p0, p1 in ranges:
          if interrupt:
            return False
          fn(p0, p1)
    else:
      for p0, p1 in ranges:
        if interrupt:
          return False
        fn(p0, p1)
    return True
  pool_workers = max(1, int(nthreads))
  ctls = _get_blas_controllers() if use_blas else ()

  def _wrapped(p0, p1):
    if use_blas and (not ctls) and (_tp_controller is not None):
      with _tp_controller.limit(limits=1):
        fn(p0, p1)
    else:
      fn(p0, p1)

  def _dispatch(ex):
    futs = [ex.submit(_wrapped, p0, p1) for p0, p1 in ranges]
    for fut in as_completed(futs):
      fut.result()
      if interrupt:
        for rest in futs:
          rest.cancel()
        return False
    return True

  global _shared_executor, _shared_executor_workers
  ctx = _limit_blas_threads(1) if use_blas else contextlib.nullcontext()
  with ctx:
    if _executor_lock.acquire(blocking=False):
      try:
        if ((_shared_executor is None) or (_shared_executor_workers != pool_workers)):
          if (_shared_executor is not None):
            _shared_executor.shutdown(wait=False)
          _shared_executor = ThreadPoolExecutor(max_workers=pool_workers)
          _shared_executor_workers = pool_workers
        return _dispatch(_shared_executor)
      finally:
        _executor_lock.release()
    else:
      with ThreadPoolExecutor(max_workers=min(pool_workers, len(ranges))) as ex:
        return _dispatch(ex)


# ==============================================================================
# 2. Optional Parallel Numba JIT Backend (CPU only, never numba.cuda)
# ==============================================================================

def _get_numba_kernels():
  global _numba_kernels
  if (_numba_kernels is not None):
    return _numba_kernels

  import numba

  @numba.njit(nogil=True, fastmath=False)
  def nb_eval_ao_slice(
    x, y, z, p0_slice, p1_slice, der, todo_bf, center_active,
    centers_xyz, center_cl_start, center_cl_end, center_rcut2,
    cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
    prim_exp, prim_rcut2,
    sh_p, sh_c_start, sh_c0, sh_c1, sh_c2,
    ang_cart, ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
    ang_sh_bf, max_l, max_shells, out_ao
  ):
    BLOCK = 256
    nc = centers_xyz.shape[0]

    dx = np.empty(BLOCK, dtype=np.float64)
    dy = np.empty(BLOCK, dtype=np.float64)
    dz = np.empty(BLOCK, dtype=np.float64)
    r2 = np.empty(BLOCK, dtype=np.float64)
    xp = np.empty((max_l + 1, BLOCK), dtype=np.float64)
    yp = np.empty((max_l + 1, BLOCK), dtype=np.float64)
    zp = np.empty((max_l + 1, BLOCK), dtype=np.float64)
    xp[0, :] = 1.0
    yp[0, :] = 1.0
    zp[0, :] = 1.0

    rad0 = np.empty((max_shells, BLOCK), dtype=np.float64)
    rad1 = np.empty((max_shells, BLOCK), dtype=np.float64)
    rad2 = np.empty((max_shells, BLOCK), dtype=np.float64)
    ang0 = np.empty(BLOCK, dtype=np.float64)
    ang_dx = np.empty(BLOCK, dtype=np.float64)
    ang_dy = np.empty(BLOCK, dtype=np.float64)
    ang_dz = np.empty(BLOCK, dtype=np.float64)
    ang_lap = np.empty(BLOCK, dtype=np.float64)
    ang_dxx = np.empty(BLOCK, dtype=np.float64)
    ang_dxy = np.empty(BLOCK, dtype=np.float64)
    ang_dxz = np.empty(BLOCK, dtype=np.float64)
    ang_dyy = np.empty(BLOCK, dtype=np.float64)
    ang_dyz = np.empty(BLOCK, dtype=np.float64)
    ang_dzz = np.empty(BLOCK, dtype=np.float64)

    for p0 in range(p0_slice, p1_slice, BLOCK):
      p1 = p0 + BLOCK
      if (p1 > p1_slice):
        p1 = p1_slice
      blen = p1 - p0

      for ic in range(nc):
        if (not center_active[ic]):
          continue
        cx = centers_xyz[ic, 0]
        cy = centers_xyz[ic, 1]
        cz = centers_xyz[ic, 2]
        r2_min = 1e300
        for p in range(blen):
          vx = x[p0 + p] - cx
          vy = y[p0 + p] - cy
          vz = z[p0 + p] - cz
          vr2 = vx * vx + vy * vy + vz * vz
          dx[p] = vx
          dy[p] = vy
          dz[p] = vz
          r2[p] = vr2
          if (vr2 < r2_min):
            r2_min = vr2

        cl0 = center_cl_start[ic]
        cl1 = center_cl_end[ic]
        if (r2_min > center_rcut2[ic]):
          for cl in range(cl0, cl1):
            ns = cl_sh_end[cl] - cl_sh_start[cl]
            for ia in range(cl_ang_start[cl], cl_ang_end[cl]):
              for s in range(ns):
                bf = ang_sh_bf[ia, s]
                if (bf >= 0 and todo_bf[bf]):
                  out_ao[:, bf, p0:p1] = 0.0
          continue

        max_lc = 0
        for cl in range(cl0, cl1):
          if (r2_min <= cl_rcut2[cl] and cl_l[cl] > max_lc):
            max_lc = cl_l[cl]
        if (max_lc >= 1):
          for p in range(blen):
            xp[1, p] = dx[p]
            yp[1, p] = dy[p]
            zp[1, p] = dz[p]
          for k in range(2, max_lc + 1):
            for p in range(blen):
              xp[k, p] = xp[k - 1, p] * dx[p]
              yp[k, p] = yp[k - 1, p] * dy[p]
              zp[k, p] = zp[k - 1, p] * dz[p]

        for cl in range(cl0, cl1):
          sh0 = cl_sh_start[cl]
          sh1 = cl_sh_end[cl]
          ns = sh1 - sh0
          a0_idx = cl_ang_start[cl]
          a1_idx = cl_ang_end[cl]

          any_cl = False
          for ia in range(a0_idx, a1_idx):
            for s in range(ns):
              bf = ang_sh_bf[ia, s]
              if (bf >= 0 and todo_bf[bf]):
                any_cl = True
          if (not any_cl):
            continue

          if (r2_min > cl_rcut2[cl]):
            for ia in range(a0_idx, a1_idx):
              for s in range(ns):
                bf = ang_sh_bf[ia, s]
                if (bf >= 0 and todo_bf[bf]):
                  out_ao[:, bf, p0:p1] = 0.0
            continue

          l = cl_l[cl]
          pr0 = cl_prim_start[cl]
          pr1 = cl_prim_end[cl]
          nprim = pr1 - pr0

          for s in range(ns):
            for p in range(blen):
              rad0[s, p] = 0.0
              if (der > 0):
                rad1[s, p] = 0.0
                if (der > 1):
                  rad2[s, p] = 0.0

          for kp in range(nprim):
            gp_idx = pr0 + kp
            if (r2_min > prim_rcut2[gp_idx]):
              continue
            ek = prim_exp[gp_idx]
            if (der == 0):
              for p in range(blen):
                gk = math.exp(-ek * r2[p])
                for s in range(ns):
                  rad0[s, p] += sh_c0[sh_c_start[sh0 + s] + kp] * gk
            elif (der == 1):
              for p in range(blen):
                gk = math.exp(-ek * r2[p])
                for s in range(ns):
                  cs_idx = sh_c_start[sh0 + s] + kp
                  rad0[s, p] += sh_c0[cs_idx] * gk
                  rad1[s, p] += sh_c1[cs_idx] * gk
            else:
              for p in range(blen):
                gk = math.exp(-ek * r2[p])
                for s in range(ns):
                  cs_idx = sh_c_start[sh0 + s] + kp
                  rad0[s, p] += sh_c0[cs_idx] * gk
                  rad1[s, p] += sh_c1[cs_idx] * gk
                  rad2[s, p] += sh_c2[cs_idx] * gk

          for s in range(ns):
            p_pow = sh_p[sh0 + s]
            if (p_pow > 0):
              for p in range(blen):
                vr2 = r2[p]
                prad = 1.0
                for _ in range(p_pow):
                  prad *= vr2
                r0v = rad0[s, p]
                if (der > 0):
                  prad1 = float(p_pow)
                  for _ in range(p_pow - 1):
                    prad1 *= vr2
                  r1v = rad1[s, p]
                  if (der > 1):
                    if (p_pow > 1):
                      prad2 = float(p_pow * (p_pow - 1))
                      for _ in range(p_pow - 2):
                        prad2 *= vr2
                    else:
                      prad2 = 0.0
                    rad2[s, p] = prad2 * r0v + 2.0 * prad1 * r1v + prad * rad2[s, p]
                  rad1[s, p] = prad1 * r0v + prad * r1v
                rad0[s, p] = prad * r0v

            if (der > 0):
              if (der == 2):
                fac_l = 2.0 * (2 * l + 3)
                for p in range(blen):
                  r1v = rad1[s, p]
                  rad2[s, p] = fac_l * r1v + 4.0 * r2[p] * rad2[s, p]
                  rad1[s, p] = 2.0 * r1v
              elif (der >= 3):
                for p in range(blen):
                  rad1[s, p] = 2.0 * rad1[s, p]
                  rad2[s, p] = 4.0 * rad2[s, p]
              else:
                for p in range(blen):
                  rad1[s, p] = 2.0 * rad1[s, p]

          for ia in range(a0_idx, a1_idx):
            any_ia = False
            for s in range(ns):
              bf = ang_sh_bf[ia, s]
              if (bf >= 0 and todo_bf[bf]):
                any_ia = True
            if (not any_ia):
              continue

            t0 = ang_t_start[ia]
            t1 = ang_t_end[ia]
            is_cart = ang_cart[ia]
            for p in range(blen):
              ang0[p] = 0.0
              if (der > 0):
                ang_dx[p] = 0.0
                ang_dy[p] = 0.0
                ang_dz[p] = 0.0
                if (der == 2):
                  ang_lap[p] = 0.0
                elif (der >= 3 and l >= 2):
                  ang_dxx[p] = 0.0
                  ang_dxy[p] = 0.0
                  ang_dxz[p] = 0.0
                  ang_dyy[p] = 0.0
                  ang_dyz[p] = 0.0
                  ang_dzz[p] = 0.0

            for t in range(t0, t1):
              tc = term_c[t]
              lx = term_lx[t]
              ly = term_ly[t]
              lz = term_lz[t]
              if (der == 0):
                for p in range(blen):
                  ang0[p] += (tc * xp[lx, p]) * (yp[ly, p] * zp[lz, p])
              elif (der == 1):
                for p in range(blen):
                  yz = yp[ly, p] * zp[lz, p]
                  ang0[p] += (tc * xp[lx, p]) * yz
                  if (lx > 0):
                    ang_dx[p] += (tc * lx * xp[lx - 1, p]) * yz
                  if (ly > 0):
                    ang_dy[p] += (tc * ly * xp[lx, p]) * (yp[ly - 1, p] * zp[lz, p])
                  if (lz > 0):
                    ang_dz[p] += (tc * lz * xp[lx, p]) * (yp[ly, p] * zp[lz - 1, p])
              else:
                for p in range(blen):
                  yz = yp[ly, p] * zp[lz, p]
                  ang0[p] += (tc * xp[lx, p]) * yz
                  if (lx > 0):
                    ang_dx[p] += (tc * lx * xp[lx - 1, p]) * yz
                  if (ly > 0):
                    ang_dy[p] += (tc * ly * xp[lx, p]) * (yp[ly - 1, p] * zp[lz, p])
                  if (lz > 0):
                    ang_dz[p] += (tc * lz * xp[lx, p]) * (yp[ly, p] * zp[lz - 1, p])
                  if (der == 2 and is_cart):
                    if (lx > 1):
                      ang_lap[p] += (tc * lx * (lx - 1) * xp[lx - 2, p]) * yz
                    if (ly > 1):
                      ang_lap[p] += (tc * ly * (ly - 1) * xp[lx, p]) * (yp[ly - 2, p] * zp[lz, p])
                    if (lz > 1):
                      ang_lap[p] += (tc * lz * (lz - 1) * xp[lx, p]) * (yp[ly, p] * zp[lz - 2, p])
                  elif (der >= 3 and l >= 2):
                    if (lx > 1):
                      ang_dxx[p] += (tc * lx * (lx - 1) * xp[lx - 2, p]) * yz
                    if (lx > 0 and ly > 0):
                      ang_dxy[p] += (tc * lx * ly * xp[lx - 1, p]) * (yp[ly - 1, p] * zp[lz, p])
                    if (lx > 0 and lz > 0):
                      ang_dxz[p] += (tc * lx * lz * xp[lx - 1, p]) * (yp[ly, p] * zp[lz - 1, p])
                    if (ly > 1):
                      ang_dyy[p] += (tc * ly * (ly - 1) * xp[lx, p]) * (yp[ly - 2, p] * zp[lz, p])
                    if (ly > 0 and lz > 0):
                      ang_dyz[p] += (tc * ly * lz * xp[lx, p]) * (yp[ly - 1, p] * zp[lz - 1, p])
                    if (lz > 1):
                      ang_dzz[p] += (tc * lz * (lz - 1) * xp[lx, p]) * (yp[ly, p] * zp[lz - 2, p])

            for s in range(ns):
              bf = ang_sh_bf[ia, s]
              if (bf >= 0 and todo_bf[bf]):
                if (der == 0):
                  for p in range(blen):
                    out_ao[0, bf, p0 + p] = ang0[p] * rad0[s, p]
                elif (der == 1):
                  for p in range(blen):
                    a0v = ang0[p]
                    r0v = rad0[s, p]
                    ar1v = a0v * rad1[s, p]
                    out_ao[0, bf, p0 + p] = a0v * r0v
                    out_ao[1, bf, p0 + p] = ang_dx[p] * r0v + dx[p] * ar1v
                    out_ao[2, bf, p0 + p] = ang_dy[p] * r0v + dy[p] * ar1v
                    out_ao[3, bf, p0 + p] = ang_dz[p] * r0v + dz[p] * ar1v
                else:
                  for p in range(blen):
                    a0v = ang0[p]
                    r0v = rad0[s, p]
                    r1v = rad1[s, p]
                    ar1v = a0v * r1v
                    vx = dx[p]
                    vy = dy[p]
                    vz = dz[p]
                    out_ao[0, bf, p0 + p] = a0v * r0v
                    out_ao[1, bf, p0 + p] = ang_dx[p] * r0v + vx * ar1v
                    out_ao[2, bf, p0 + p] = ang_dy[p] * r0v + vy * ar1v
                    out_ao[3, bf, p0 + p] = ang_dz[p] * r0v + vz * ar1v
                    if (der == 2):
                      if is_cart:
                        out_ao[4, bf, p0 + p] = ang_lap[p] * r0v + a0v * rad2[s, p]
                      else:
                        out_ao[4, bf, p0 + p] = a0v * rad2[s, p]
                    elif (der >= 3):
                      aq2v = a0v * rad2[s, p]
                      if (l == 0):
                        out_ao[4, bf, p0 + p] = ar1v + vx * vx * aq2v
                        out_ao[5, bf, p0 + p] = vx * vy * aq2v
                        out_ao[6, bf, p0 + p] = vx * vz * aq2v
                        out_ao[7, bf, p0 + p] = ar1v + vy * vy * aq2v
                        out_ao[8, bf, p0 + p] = vy * vz * aq2v
                        out_ao[9, bf, p0 + p] = ar1v + vz * vz * aq2v
                      elif (l == 1):
                        adxv = ang_dx[p]
                        adyv = ang_dy[p]
                        adzv = ang_dz[p]
                        out_ao[4, bf, p0 + p] = (2.0 * vx * adxv + a0v) * r1v + vx * vx * aq2v
                        out_ao[5, bf, p0 + p] = (vy * adxv + vx * adyv) * r1v + vx * vy * aq2v
                        out_ao[6, bf, p0 + p] = (vz * adxv + vx * adzv) * r1v + vx * vz * aq2v
                        out_ao[7, bf, p0 + p] = (2.0 * vy * adyv + a0v) * r1v + vy * vy * aq2v
                        out_ao[8, bf, p0 + p] = (vz * adyv + vy * adzv) * r1v + vy * vz * aq2v
                        out_ao[9, bf, p0 + p] = (2.0 * vz * adzv + a0v) * r1v + vz * vz * aq2v
                      else:
                        adxv = ang_dx[p]
                        adyv = ang_dy[p]
                        adzv = ang_dz[p]
                        out_ao[4, bf, p0 + p] = ang_dxx[p] * r0v + (2.0 * vx * adxv + a0v) * r1v + vx * vx * aq2v
                        out_ao[5, bf, p0 + p] = ang_dxy[p] * r0v + (vy * adxv + vx * adyv) * r1v + vx * vy * aq2v
                        out_ao[6, bf, p0 + p] = ang_dxz[p] * r0v + (vz * adxv + vx * adzv) * r1v + vx * vz * aq2v
                        out_ao[7, bf, p0 + p] = ang_dyy[p] * r0v + (2.0 * vy * adyv + a0v) * r1v + vy * vy * aq2v
                        out_ao[8, bf, p0 + p] = ang_dyz[p] * r0v + (vz * adyv + vy * adzv) * r1v + vy * vz * aq2v
                        out_ao[9, bf, p0 + p] = ang_dzz[p] * r0v + (2.0 * vz * adzv + a0v) * r1v + vz * vz * aq2v

  @numba.njit(nogil=True, fastmath=False)
  def nb_contract_mo_slice(coeffs_2d, nz_idx, ao_0, p0, p1, out_mos):
    nmo = coeffs_2d.shape[0]
    nnz = nz_idx.shape[0]
    BLOCK = 512
    for b0 in range(p0, p1, BLOCK):
      b1 = b0 + BLOCK
      if (b1 > p1):
        b1 = p1
      for imo in range(nmo):
        for p in range(b0, b1):
          out_mos[imo, p] = 0.0
        for k in range(nnz):
          cval = coeffs_2d[imo, k]
          if (cval != 0.0):
            bf = nz_idx[k]
            for p in range(b0, b1):
              out_mos[imo, p] += cval * ao_0[bf, p]

  _numba_kernels = {
    'eval_ao_slice': nb_eval_ao_slice,
    'contract_mo_slice': nb_contract_mo_slice,
  }
  return _numba_kernels


def _get_center_active_mask(cb, todo_bf):
  cache = getattr(cb, '_center_active_cache', None)
  if (cache is None):
    cache = {}
    cb._center_active_cache = cache
  key = todo_bf.tobytes()
  res = cache.get(key)
  if (res is None):
    nc = cb.centers_xyz.shape[0]
    res = np.zeros(nc, dtype=np.bool_)
    for ic in range(nc):
      cl0, cl1 = cb.center_cl_ranges[ic]
      for cl_idx in range(cl0, cl1):
        if np.any(todo_bf[cb.cl_groups[cl_idx]['bf_f']]):
          res[ic] = True
          break
    if (len(cache) > 16):
      cache.clear()
    cache[key] = res
  return res


def _call_numba_eval_ao(cb, x_chunk, y_chunk, z_chunk, der, todo_bf, out_ao, threads, interrupt=False):
  nk = _get_numba_kernels()
  center_active = _get_center_active_mask(cb, todo_bf)
  npts = x_chunk.shape[0]
  fn = nk['eval_ao_slice']
  nnz_act = max(1, int(np.count_nonzero(todo_bf)))
  single_max = max(512, min(4096, (4096 * 128) // nnz_act))
  if (npts <= single_max) or (threads <= 1):
    if interrupt:
      return False
    fn(
      x_chunk, y_chunk, z_chunk, 0, npts, int(der), todo_bf, center_active,
      cb.centers_xyz, cb.nb_center_cl_start, cb.nb_center_cl_end, cb.center_rcut2,
      cb.nb_cl_l, cb.nb_cl_rcut2, cb.nb_cl_prim_start, cb.nb_cl_prim_end,
      cb.nb_cl_sh_start, cb.nb_cl_sh_end, cb.nb_cl_ang_start, cb.nb_cl_ang_end,
      cb.nb_prim_exp, cb.nb_prim_rcut2,
      cb.nb_sh_p, cb.nb_sh_c_start, cb.nb_sh_c0, cb.nb_sh_c1, cb.nb_sh_c2,
      cb.nb_ang_cart, cb.nb_ang_t_start, cb.nb_ang_t_end,
      cb.nb_term_c, cb.nb_term_lx, cb.nb_term_ly, cb.nb_term_lz,
      cb.nb_ang_sh_bf, int(cb.max_l), int(cb.max_shells_per_cl), out_ao
    )
    return True
  return _run_numpy_slices(
    npts, threads,
    lambda p0, p1: fn(
      x_chunk, y_chunk, z_chunk, p0, p1, int(der), todo_bf, center_active,
      cb.centers_xyz, cb.nb_center_cl_start, cb.nb_center_cl_end, cb.center_rcut2,
      cb.nb_cl_l, cb.nb_cl_rcut2, cb.nb_cl_prim_start, cb.nb_cl_prim_end,
      cb.nb_cl_sh_start, cb.nb_cl_sh_end, cb.nb_cl_ang_start, cb.nb_cl_ang_end,
      cb.nb_prim_exp, cb.nb_prim_rcut2,
      cb.nb_sh_p, cb.nb_sh_c_start, cb.nb_sh_c0, cb.nb_sh_c1, cb.nb_sh_c2,
      cb.nb_ang_cart, cb.nb_ang_t_start, cb.nb_ang_t_end,
      cb.nb_term_c, cb.nb_term_lx, cb.nb_term_ly, cb.nb_term_lz,
      cb.nb_ang_sh_bf, int(cb.max_l), int(cb.max_shells_per_cl), out_ao
    ),
    interrupt=interrupt, use_blas=False
  )


# ==============================================================================
# 3. Optional GPU Array Backend (CuPy / PyTorch CUDA/ROCm, float64)
# ==============================================================================

class _GPUAdapter(object):

  def __init__(self, kind):
    self.kind = kind
    if (kind == 'cupy'):
      self.xp = _probe_cupy()['module']
    else:
      tinfo = _probe_torch()
      self.torch = tinfo['module']
      self.tdev = tinfo.get('torch_device', 'cuda')

  def asarray(self, arr, dtype='float64'):
    if (self.kind == 'cupy'):
      return self.xp.asarray(arr, dtype=getattr(self.xp, dtype))
    dt = {'float64': self.torch.float64, 'int64': self.torch.int64, 'bool': self.torch.bool}[dtype]
    return self.torch.as_tensor(arr, dtype=dt, device=self.tdev)

  def zeros(self, shape, dtype='float64'):
    if (self.kind == 'cupy'):
      return self.xp.zeros(shape, dtype=getattr(self.xp, dtype))
    dt = {'float64': self.torch.float64, 'int64': self.torch.int64, 'bool': self.torch.bool}[dtype]
    return self.torch.zeros(shape, dtype=dt, device=self.tdev)

  def empty(self, shape, dtype='float64'):
    if (self.kind == 'cupy'):
      return self.xp.empty(shape, dtype=getattr(self.xp, dtype))
    dt = {'float64': self.torch.float64, 'int64': self.torch.int64, 'bool': self.torch.bool}[dtype]
    return self.torch.empty(shape, dtype=dt, device=self.tdev)

  def ones(self, shape, dtype='float64'):
    if (self.kind == 'cupy'):
      return self.xp.ones(shape, dtype=getattr(self.xp, dtype))
    dt = {'float64': self.torch.float64, 'int64': self.torch.int64, 'bool': self.torch.bool}[dtype]
    return self.torch.ones(shape, dtype=dt, device=self.tdev)

  def exp(self, a):
    return self.xp.exp(a) if (self.kind == 'cupy') else self.torch.exp(a)

  def stack(self, seq, axis=0):
    return self.xp.stack(seq, axis=axis) if (self.kind == 'cupy') else self.torch.stack(seq, dim=axis)

  def cat(self, seq, axis=0):
    return self.xp.concatenate(seq, axis=axis) if (self.kind == 'cupy') else self.torch.cat(seq, dim=axis)

  def swapaxes(self, a, ax0, ax1):
    return self.xp.swapaxes(a, ax0, ax1) if (self.kind == 'cupy') else self.torch.transpose(a, ax0, ax1)

  def contiguous(self, a):
    return self.xp.ascontiguousarray(a) if (self.kind == 'cupy') else a.contiguous()

  def matmul(self, a, b):
    return self.xp.matmul(a, b) if (self.kind == 'cupy') else self.torch.matmul(a, b)

  def min_float(self, a):
    if (self.kind == 'cupy'):
      return float(self.xp.min(a).get())
    return float(self.torch.min(a).item())

  def to_numpy(self, a):
    if (self.kind == 'cupy'):
      return self.xp.asnumpy(a)
    return a.detach().cpu().numpy()


def _get_gpu_basis_tables(cb, gpu):
  if (gpu.kind in cb._gpu_data):
    return cb._gpu_data[gpu.kind]
  tables = []
  for g in cb.cl_groups:
    mono = g['mono_lxyz']
    lx = mono[:, 0].astype(np.int64) if (mono.shape[0] > 0) else np.zeros(0, dtype=np.int64)
    ly = mono[:, 1].astype(np.int64) if (mono.shape[0] > 0) else np.zeros(0, dtype=np.int64)
    lz = mono[:, 2].astype(np.int64) if (mono.shape[0] > 0) else np.zeros(0, dtype=np.int64)
    lx1 = np.maximum(0, lx - 1)
    ly1 = np.maximum(0, ly - 1)
    lz1 = np.maximum(0, lz - 1)
    lx2 = np.maximum(0, lx - 2)
    ly2 = np.maximum(0, ly - 2)
    lz2 = np.maximum(0, lz - 2)
    c_dx = np.where(lx > 0, lx.astype(np.float64), 0.0)[:, np.newaxis]
    c_dy = np.where(ly > 0, ly.astype(np.float64), 0.0)[:, np.newaxis]
    c_dz = np.where(lz > 0, lz.astype(np.float64), 0.0)[:, np.newaxis]
    c_dxx = np.where(lx > 1, (lx * (lx - 1)).astype(np.float64), 0.0)[:, np.newaxis]
    c_dyy = np.where(ly > 1, (ly * (ly - 1)).astype(np.float64), 0.0)[:, np.newaxis]
    c_dzz = np.where(lz > 1, (lz * (lz - 1)).astype(np.float64), 0.0)[:, np.newaxis]
    c_dxy = np.where((lx > 0) & (ly > 0), (lx * ly).astype(np.float64), 0.0)[:, np.newaxis]
    c_dxz = np.where((lx > 0) & (lz > 0), (lx * lz).astype(np.float64), 0.0)[:, np.newaxis]
    c_dyz = np.where((ly > 0) & (lz > 0), (ly * lz).astype(np.float64), 0.0)[:, np.newaxis]

    bf_f = g['bf_f']
    f0, f1 = int(g['f0']), int(g['f1'])
    contig_f = (bf_f.size == (f1 - f0)) and np.array_equal(bf_f, np.arange(f0, f1, dtype=bf_f.dtype))
    idx_f_all = slice(f0, f1) if contig_f else gpu.asarray(bf_f, 'int64')

    tables.append({
      'nang': int(g['T_mat'].shape[0]),
      'e_col': gpu.asarray(g['e_arr'][:, np.newaxis], 'float64'),
      'C0': gpu.asarray(g['C0'], 'float64'),
      'C1': gpu.asarray(g['C1'], 'float64'),
      'C2': gpu.asarray(g['C2'], 'float64'),
      'T_mat': gpu.asarray(g['T_mat'], 'float64'),
      'ang_cart_mask': gpu.asarray(g['ang_cart'].astype(np.float64)[:, np.newaxis], 'float64'),
      'idx_f_all': idx_f_all,
      'idx_a_all': gpu.asarray(g['bf_a'], 'int64'),
      'idx_s_all': gpu.asarray(g['bf_s'], 'int64'),
      'sub_cache': {},
      'lx': gpu.asarray(lx, 'int64'),
      'ly': gpu.asarray(ly, 'int64'),
      'lz': gpu.asarray(lz, 'int64'),
      'lx1': gpu.asarray(lx1, 'int64'),
      'ly1': gpu.asarray(ly1, 'int64'),
      'lz1': gpu.asarray(lz1, 'int64'),
      'lx2': gpu.asarray(lx2, 'int64'),
      'ly2': gpu.asarray(ly2, 'int64'),
      'lz2': gpu.asarray(lz2, 'int64'),
      'c_dx': gpu.asarray(c_dx, 'float64'),
      'c_dy': gpu.asarray(c_dy, 'float64'),
      'c_dz': gpu.asarray(c_dz, 'float64'),
      'c_dxx': gpu.asarray(c_dxx, 'float64'),
      'c_dxy': gpu.asarray(c_dxy, 'float64'),
      'c_dxz': gpu.asarray(c_dxz, 'float64'),
      'c_dyy': gpu.asarray(c_dyy, 'float64'),
      'c_dyz': gpu.asarray(c_dyz, 'float64'),
      'c_dzz': gpu.asarray(c_dzz, 'float64'),
    })
  cb._gpu_data[gpu.kind] = tables
  return tables


def _gpu_eval_ao_chunk(cb, gpu, xs_g, ys_g, zs_g, todo_bf, der, out_ao_g):
  npts = int(xs_g.shape[0])
  tables = _get_gpu_basis_tables(cb, gpu)
  center_active = _get_center_active_mask(cb, todo_bf)
  all_todo = bool(todo_bf.all())
  ones_1d = gpu.ones((npts,), 'float64')

  for ic in range(cb.centers_xyz.shape[0]):
    if (not center_active[ic]):
      continue
    cl0, cl1 = cb.center_cl_ranges[ic]

    cxyz = cb.centers_xyz[ic]
    x0 = xs_g - float(cxyz[0])
    y0 = ys_g - float(cxyz[1])
    z0 = zs_g - float(cxyz[2])
    r2 = x0 * x0 + y0 * y0 + z0 * z0

    max_lc = 0
    for cl_idx in range(cl0, cl1):
      g = cb.cl_groups[cl_idx]
      if all_todo or np.any(todo_bf[g['bf_f']]):
        if (g['l'] > max_lc):
          max_lc = g['l']

    xp = [ones_1d]
    yp = [ones_1d]
    zp = [ones_1d]
    if (max_lc >= 1):
      xp.append(x0)
      yp.append(y0)
      zp.append(z0)
      for _ in range(2, max_lc + 1):
        xp.append(xp[-1] * x0)
        yp.append(yp[-1] * y0)
        zp.append(zp[-1] * z0)
    xp_g = gpu.stack(xp, axis=0)
    yp_g = gpu.stack(yp, axis=0)
    zp_g = gpu.stack(zp, axis=0)

    x1 = x0[None, :] if (der >= 1) else None
    y1 = y0[None, :] if (der >= 1) else None
    z1 = z0[None, :] if (der >= 1) else None
    if (der >= 3):
      xx = (x0 * x0)[None, :]
      xy = (x0 * y0)[None, :]
      xz = (x0 * z0)[None, :]
      yy = (y0 * y0)[None, :]
      yz = (y0 * z0)[None, :]
      zz = (z0 * z0)[None, :]

    for cl_idx in range(cl0, cl1):
      g = cb.cl_groups[cl_idx]
      gt = tables[cl_idx]
      bfs = g['bf_f']
      if all_todo:
        idx_f = gt['idx_f_all']
        idx_a = gt['idx_a_all']
        idx_s = gt['idx_s_all']
      else:
        mask = todo_bf[bfs]
        if mask.all():
          idx_f = gt['idx_f_all']
          idx_a = gt['idx_a_all']
          idx_s = gt['idx_s_all']
        elif (not np.any(mask)):
          continue
        else:
          mkey = mask.tobytes()
          cached_sub = gt['sub_cache'].get(mkey)
          if (cached_sub is None):
            act_f = bfs[mask]
            f_start, f_stop = int(act_f[0]), int(act_f[-1]) + 1
            sub_f = slice(f_start, f_stop) if ((act_f.size == f_stop - f_start) and np.array_equal(act_f, np.arange(f_start, f_stop, dtype=act_f.dtype))) else gpu.asarray(act_f, 'int64')
            cached_sub = (sub_f, gpu.asarray(g['bf_a'][mask], 'int64'), gpu.asarray(g['bf_s'][mask], 'int64'))
            if (len(gt['sub_cache']) > 8):
              gt['sub_cache'].clear()
            gt['sub_cache'][mkey] = cached_sub
          idx_f, idx_a, idx_s = cached_sub

      if (g['e_arr'].size == 0):
        out_ao_g[:, idx_f, :] = 0.0
        continue

      l = g['l']
      nang = gt['nang']

      G_exp = gpu.exp(-gt['e_col'] * r2[None, :])
      rad0 = gpu.matmul(gt['C0'], G_exp)
      if (der > 0):
        rad1 = gpu.matmul(gt['C1'], G_exp)
        if (der > 1):
          rad2 = gpu.matmul(gt['C2'], G_exp)

      if g['has_contaminants']:
        for s_idx, p_pow in enumerate(g['p_arr']):
          p_pow = int(p_pow)
          if (p_pow > 0):
            prad = r2 ** p_pow
            if (der > 0):
              prad1 = p_pow * (r2 ** (p_pow - 1)) if (p_pow > 1) else ones_1d * float(p_pow)
              if (der > 1):
                prad2 = (p_pow * (p_pow - 1)) * (r2 ** (p_pow - 2)) if (p_pow > 2) else (ones_1d * 2.0 if (p_pow == 2) else 0.0)
                rad2[s_idx] = prad2 * rad0[s_idx] + 2.0 * prad1 * rad1[s_idx] + prad * rad2[s_idx]
              rad1[s_idx] = prad1 * rad0[s_idx] + prad * rad1[s_idx]
            rad0[s_idx] = prad * rad0[s_idx]

      R0 = rad0
      if (der > 0):
        R1 = 2.0 * rad1
        if (der == 2):
          R2 = float(2 * (2 * l + 3)) * rad1 + 4.0 * r2[None, :] * rad2
        elif (der >= 3):
          Q2 = 4.0 * rad2

      lx_i, ly_i, lz_i = gt['lx'], gt['ly'], gt['lz']
      M0 = xp_g[lx_i] * yp_g[ly_i] * zp_g[lz_i]
      ang0 = gpu.matmul(gt['T_mat'], M0)

      if (der == 0):
        out_ao_g[0, idx_f, :] = ang0[idx_a] * R0[idx_s]
      else:
        a0 = ang0[idx_a]
        r0_sel = R0[idx_s]
        r1_sel = R1[idx_s]
        ar1 = a0 * r1_sel
        out_ao_g[0, idx_f, :] = a0 * r0_sel
        if (l == 0):
          out_ao_g[1, idx_f, :] = x1 * ar1
          out_ao_g[2, idx_f, :] = y1 * ar1
          out_ao_g[3, idx_f, :] = z1 * ar1
        else:
          lx1_i, ly1_i, lz1_i = gt['lx1'], gt['ly1'], gt['lz1']
          Mdx = gt['c_dx'] * (xp_g[lx1_i] * yp_g[ly_i] * zp_g[lz_i])
          Mdy = gt['c_dy'] * (yp_g[ly1_i] * xp_g[lx_i] * zp_g[lz_i])
          Mdz = gt['c_dz'] * (zp_g[lz1_i] * xp_g[lx_i] * yp_g[ly_i])
          Ad1 = gpu.matmul(gt['T_mat'], gpu.cat([Mdx, Mdy, Mdz], axis=1)).reshape((nang, 3, npts))
          ang_dx = Ad1[idx_a, 0, :]
          ang_dy = Ad1[idx_a, 1, :]
          ang_dz = Ad1[idx_a, 2, :]
          out_ao_g[1, idx_f, :] = ang_dx * r0_sel + x1 * ar1
          out_ao_g[2, idx_f, :] = ang_dy * r0_sel + y1 * ar1
          out_ao_g[3, idx_f, :] = ang_dz * r0_sel + z1 * ar1

        if (der == 2):
          if (g['has_cart'] and (l >= 2)):
            lx2_i, ly2_i, lz2_i = gt['lx2'], gt['ly2'], gt['lz2']
            Mlap = (
              gt['c_dxx'] * (xp_g[lx2_i] * yp_g[ly_i] * zp_g[lz_i])
              + gt['c_dyy'] * (yp_g[ly2_i] * xp_g[lx_i] * zp_g[lz_i])
              + gt['c_dzz'] * (zp_g[lz2_i] * xp_g[lx_i] * yp_g[ly_i])
            )
            ang_lap_all = gpu.matmul(gt['T_mat'], Mlap) * gt['ang_cart_mask']
            out_ao_g[4, idx_f, :] = ang_lap_all[idx_a] * r0_sel + a0 * R2[idx_s]
          else:
            out_ao_g[4, idx_f, :] = a0 * R2[idx_s]
        elif (der >= 3):
          aq2 = a0 * Q2[idx_s]
          if (l == 0):
            out_ao_g[4, idx_f, :] = ar1 + xx * aq2
            out_ao_g[5, idx_f, :] = xy * aq2
            out_ao_g[6, idx_f, :] = xz * aq2
            out_ao_g[7, idx_f, :] = ar1 + yy * aq2
            out_ao_g[8, idx_f, :] = yz * aq2
            out_ao_g[9, idx_f, :] = ar1 + zz * aq2
          elif (l == 1):
            out_ao_g[4, idx_f, :] = (2.0 * x1 * ang_dx + a0) * r1_sel + xx * aq2
            out_ao_g[5, idx_f, :] = (y1 * ang_dx + x1 * ang_dy) * r1_sel + xy * aq2
            out_ao_g[6, idx_f, :] = (z1 * ang_dx + x1 * ang_dz) * r1_sel + xz * aq2
            out_ao_g[7, idx_f, :] = (2.0 * y1 * ang_dy + a0) * r1_sel + yy * aq2
            out_ao_g[8, idx_f, :] = (z1 * ang_dy + y1 * ang_dz) * r1_sel + yz * aq2
            out_ao_g[9, idx_f, :] = (2.0 * z1 * ang_dz + a0) * r1_sel + zz * aq2
          else:
            lx2_i, ly2_i, lz2_i = gt['lx2'], gt['ly2'], gt['lz2']
            Mdxx = gt['c_dxx'] * (xp_g[lx2_i] * yp_g[ly_i] * zp_g[lz_i])
            Mdxy = gt['c_dxy'] * (xp_g[lx1_i] * yp_g[ly1_i] * zp_g[lz_i])
            Mdxz = gt['c_dxz'] * (xp_g[lx1_i] * yp_g[ly_i] * zp_g[lz1_i])
            Mdyy = gt['c_dyy'] * (yp_g[ly2_i] * xp_g[lx_i] * zp_g[lz_i])
            Mdyz = gt['c_dyz'] * (yp_g[ly1_i] * xp_g[lx_i] * zp_g[lz1_i])
            Mdzz = gt['c_dzz'] * (zp_g[lz2_i] * xp_g[lx_i] * yp_g[ly_i])
            Ad2 = gpu.matmul(gt['T_mat'], gpu.cat([Mdxx, Mdxy, Mdxz, Mdyy, Mdyz, Mdzz], axis=1)).reshape((nang, 6, npts))
            adxx = Ad2[idx_a, 0, :]
            adxy = Ad2[idx_a, 1, :]
            adxz = Ad2[idx_a, 2, :]
            adyy = Ad2[idx_a, 3, :]
            adyz = Ad2[idx_a, 4, :]
            adzz = Ad2[idx_a, 5, :]
            out_ao_g[4, idx_f, :] = adxx * r0_sel + (2.0 * x1 * ang_dx + a0) * r1_sel + xx * aq2
            out_ao_g[5, idx_f, :] = adxy * r0_sel + (y1 * ang_dx + x1 * ang_dy) * r1_sel + xy * aq2
            out_ao_g[6, idx_f, :] = adxz * r0_sel + (z1 * ang_dx + x1 * ang_dz) * r1_sel + xz * aq2
            out_ao_g[7, idx_f, :] = adyy * r0_sel + (2.0 * y1 * ang_dy + a0) * r1_sel + yy * aq2
            out_ao_g[8, idx_f, :] = adyz * r0_sel + (z1 * ang_dy + y1 * ang_dz) * r1_sel + yz * aq2
            out_ao_g[9, idx_f, :] = adzz * r0_sel + (2.0 * z1 * ang_dz + a0) * r1_sel + zz * aq2


# ==============================================================================
# 4. High-Level Dispatchers (eval_ao, eval_mo_coeffs, eval_dens)
# ==============================================================================

def _blas_dot(a, b, threads):
  with _limit_blas_threads(threads):
    return np.dot(a, b)


def ensure_backend_ready(orb, callback=None):
  backend = resolve_backend()
  if _compiled_ready.get(backend, True):
    return (backend, False)

  cb = get_compiled_basis(orb)
  nbas = max(1, cb.nbas)

  if (backend == 'numba'):
    _notify_status(callback, 'Compiling CPU kernels...', force=True)
    nk = _get_numba_kernels()
    x1 = np.zeros(1, dtype=np.float64)
    todo1 = np.zeros(cb.nbas, dtype=np.bool_)
    if (cb.nbas > 0):
      todo1[0] = True
    cact1 = np.zeros(cb.centers_xyz.shape[0], dtype=np.bool_)
    if (cact1.size > 0):
      cact1[0] = True
    ao1 = np.zeros((5, nbas, 1), dtype=np.float64)
    nk['eval_ao_slice'](
      x1, x1, x1, 0, 1, 2, todo1, cact1,
      cb.centers_xyz, cb.nb_center_cl_start, cb.nb_center_cl_end, cb.center_rcut2,
      cb.nb_cl_l, cb.nb_cl_rcut2, cb.nb_cl_prim_start, cb.nb_cl_prim_end,
      cb.nb_cl_sh_start, cb.nb_cl_sh_end, cb.nb_cl_ang_start, cb.nb_cl_ang_end,
      cb.nb_prim_exp, cb.nb_prim_rcut2,
      cb.nb_sh_p, cb.nb_sh_c_start, cb.nb_sh_c0, cb.nb_sh_c1, cb.nb_sh_c2,
      cb.nb_ang_cart, cb.nb_ang_t_start, cb.nb_ang_t_end,
      cb.nb_term_c, cb.nb_term_lx, cb.nb_term_ly, cb.nb_term_lz,
      cb.nb_ang_sh_bf, int(cb.max_l), int(cb.max_shells_per_cl), ao1
    )
    c2d_1 = np.ones((1, 1), dtype=np.float64)
    nz1 = np.zeros(1, dtype=np.int32)
    mos1 = np.zeros((1, 1), dtype=np.float64)
    nk['contract_mo_slice'](c2d_1, nz1, ao1[0], 0, 1, mos1)
    _compiled_ready['numba'] = True
    return ('numba', True)

  if (backend in ('cupy', 'torch')):
    _notify_status(callback, 'Compiling GPU kernels...', force=True)
    try:
      gpu = _GPUAdapter(backend)
      xs2 = gpu.zeros((2,), 'float64')
      todo2 = np.zeros(cb.nbas, dtype=np.bool_)
      if (cb.nbas > 0):
        todo2[0] = True
      ao2 = gpu.zeros((5, nbas, 2), 'float64')
      if (cb.nbas > 0):
        _gpu_eval_ao_chunk(cb, gpu, xs2, xs2, xs2, todo2, 2, ao2)
      c1 = gpu.ones((1, 1), 'float64')
      idx1 = gpu.zeros((1,), 'int64')
      m1 = gpu.matmul(c1, ao2[0, idx1, :])
      s1 = (c1 * (m1 * m1 + m1)).sum(axis=0)
      _ = gpu.to_numpy(s1)
      _compiled_ready[backend] = True
      return (backend, True)
    except Exception:
      _probe_cache[backend] = {'available': False, 'device': None, 'module': None}
      cb._gpu_data.pop(backend, None)
      return ensure_backend_ready(orb, callback=callback)

  return (backend, False)


def _der_ncomp(der):
  if (der <= 0):
    return 1
  if (der == 1):
    return 4
  if (der == 2):
    return 5
  return 10


def eval_ao(orb, x, y, z, active_bf, cache=None, offset=0, fill_c0=None, callback=None, interrupt=False, der=0, chunk_info=None):
  npoints = x.size
  ncomp = _der_ncomp(der)
  nbas = sum(orb.N_bas)
  active_bf = np.asarray(active_bf, dtype=np.bool_)

  if (cache is not None):
    if (cache.ndim == 2):
      cache = cache[np.newaxis, :, :]
    cache_arr = np.asarray(cache)
    use_cache = (offset + npoints <= cache.shape[2])
    use_dcache = use_cache and (cache.shape[0] >= ncomp)
  else:
    cache_arr = None
    use_cache = False
    use_dcache = False

  if use_dcache:
    ao = cache_arr[0:ncomp, :, offset:offset + npoints]
    todo_bf = active_bf & np.isnan(ao[ncomp - 1, :, 0])
    if (not np.any(todo_bf)):
      return ao
  else:
    ao = np.empty((ncomp, nbas, npoints), dtype=x.dtype)
    todo_bf = active_bf
    if (use_cache and (fill_c0 is None)):
      fill_c0 = active_bf & np.isnan(cache_arr[0, :, 0])

  if (not np.any(todo_bf)):
    return ao

  cb = get_compiled_basis(orb)
  backend, did_compile = ensure_backend_ready(orb, callback=callback)
  threads = _config['threads']
  if did_compile:
    _notify_status(callback, 'Computing (GPU) ...' if (backend in ('cupy', 'torch')) else 'Computing ...', force=True)

  x_flat = np.ascontiguousarray(x.ravel(), dtype=np.float64)
  y_flat = np.ascontiguousarray(y.ravel(), dtype=np.float64)
  z_flat = np.ascontiguousarray(z.ravel(), dtype=np.float64)

  cpu_budget = max(128, min(512, 64 * threads)) * (2 ** 20)
  mem_budget = (128 * (2 ** 20)) if (backend in ('cupy', 'torch')) else cpu_budget
  macro_pts = max(8192, min(npoints, mem_budget // max(1, ncomp * nbas * 8)))
  macro_starts = list(range(0, npoints, macro_pts))
  nmacros = len(macro_starts)

  def _restore_nan_on_interrupt():
    if (use_dcache and (offset == 0)):
      cache_arr[ncomp - 1, todo_bf, 0] = np.nan
    if (use_cache and (fill_c0 is not None) and np.any(fill_c0) and (offset == 0)):
      cache_arr[0, fill_c0, 0] = np.nan

  has_nb = _probe_numba()['available']
  gpu_min_pts = 16384 if has_nb else 4096
  use_gpu_ao = (backend in ('cupy', 'torch')) and (npoints >= gpu_min_pts)
  eff_backend = backend if use_gpu_ao else ('numba' if ((backend in ('cupy', 'torch')) and has_nb) else backend)
  if (eff_backend == 'numba') and (not _compiled_ready.get('numba', False)):
    _get_numba_kernels()
    _compiled_ready['numba'] = True

  if (eff_backend in ('cupy', 'torch')):
    gpu = _GPUAdapter(eff_backend)
    for mi, m0 in enumerate(macro_starts):
      if interrupt:
        _restore_nan_on_interrupt()
        return None
      m1 = min(m0 + macro_pts, npoints)
      if (callback is not None):
        if (chunk_info is not None):
          callback('Computing (GPU): {0}/{1} (chunk {2}/{3}) ...'.format(mi + 1, nmacros, chunk_info[0], chunk_info[1]))
        else:
          callback('Computing (GPU): {0}/{1} ...'.format(mi + 1, nmacros))
      xs_g = gpu.asarray(x_flat[m0:m1], 'float64')
      ys_g = gpu.asarray(y_flat[m0:m1], 'float64')
      zs_g = gpu.asarray(z_flat[m0:m1], 'float64')
      ao_g = gpu.empty((ncomp, nbas, m1 - m0), 'float64')
      _gpu_eval_ao_chunk(cb, gpu, xs_g, ys_g, zs_g, todo_bf, der, ao_g)
      ao_host = gpu.to_numpy(ao_g)
      ao[:, todo_bf, m0:m1] = ao_host[:, todo_bf, :]
  elif (eff_backend == 'numba'):
    for mi, m0 in enumerate(macro_starts):
      if interrupt:
        _restore_nan_on_interrupt()
        return None
      m1 = min(m0 + macro_pts, npoints)
      if (callback is not None):
        if (chunk_info is not None):
          callback('Computing: {0}/{1} (chunk {2}/{3}) ...'.format(mi + 1, nmacros, chunk_info[0], chunk_info[1]))
        else:
          callback('Computing: {0}/{1} ...'.format(mi + 1, nmacros))
      ok = _call_numba_eval_ao(cb, x_flat[m0:m1], y_flat[m0:m1], z_flat[m0:m1], der, todo_bf, ao[:, :, m0:m1], threads, interrupt=interrupt)
      if (not ok):
        _restore_nan_on_interrupt()
        return None
  else:
    for mi, m0 in enumerate(macro_starts):
      if interrupt:
        _restore_nan_on_interrupt()
        return None
      m1 = min(m0 + macro_pts, npoints)
      if (callback is not None):
        if (chunk_info is not None):
          callback('Computing: {0}/{1} (chunk {2}/{3}) ...'.format(mi + 1, nmacros, chunk_info[0], chunk_info[1]))
        else:
          callback('Computing: {0}/{1} ...'.format(mi + 1, nmacros))
      np_blk = max(4096, (m1 - m0 + max(1, threads) - 1) // max(1, threads))
      ok = _run_numpy_slices(
        m1 - m0, threads,
        lambda p0, p1, _m0=m0: _numpy_eval_ao_slice(cb, x_flat[_m0:m1], y_flat[_m0:m1], z_flat[_m0:m1], todo_bf, der, ao[:, :, _m0:m1], p0, p1),
        interrupt=interrupt, blk=np_blk
      )
      if (not ok):
        _restore_nan_on_interrupt()
        return None

  if interrupt:
    _restore_nan_on_interrupt()
    return None

  if ((not use_dcache) and use_cache and (fill_c0 is not None) and np.any(fill_c0)):
    cache_arr[0, fill_c0, offset:offset + npoints] = ao[0, fill_c0, :]

  return ao


def _extract_ao_sub(ao_2d, active_idx, p0, p1):
  if (active_idx.size == ao_2d.shape[0]):
    return np.ascontiguousarray(ao_2d[:, p0:p1], dtype=np.float64)
  return np.ascontiguousarray(ao_2d[active_idx, p0:p1], dtype=np.float64)


def _contract_mo_2d_cpu(coeffs_2d, nz_idx, ao_0, out_mos, backend, threads):
  if (nz_idx.size == 0):
    out_mos.fill(0.0)
    return
  coeffs_nz = np.ascontiguousarray(coeffs_2d[:, nz_idx], dtype=np.float64)
  npts = ao_0.shape[1]
  if ((backend == 'numba') and (coeffs_2d.shape[0] <= 4)):
    nk = _get_numba_kernels()
    fn = nk['contract_mo_slice']
    nz32 = nz_idx.astype(np.int32)
    _run_numpy_slices(npts, threads, lambda p0, p1: fn(coeffs_nz, nz32, ao_0, p0, p1, out_mos), interrupt=False)
  else:
    np_blk = max(4096, (npts + max(1, threads) - 1) // max(1, threads))
    def _slice_fn(p0, p1):
      sub_ao = _extract_ao_sub(ao_0, nz_idx, p0, p1)
      out_mos[:, p0:p1] = np.dot(coeffs_nz, sub_ao)
    _run_numpy_slices(npts, threads, _slice_fn, interrupt=False, blk=np_blk)


def _eval_mo_coeffs_raw(orb, coeffs, x, y, z, cache=None, callback=None, interrupt=False, der=0):
  coeffs = np.asarray(coeffs, dtype=np.float64)
  single = (coeffs.ndim == 1)
  ncomp = _der_ncomp(der)
  npoints = x.size
  nbas = sum(orb.N_bas)

  if single:
    out_shape = x.shape if (der == 0) else ((ncomp,) + x.shape)
    c2d = coeffs[np.newaxis, :]
  else:
    assert der == 0
    out_shape = (coeffs.shape[0], npoints)
    c2d = coeffs

  active_bf = np.any(np.abs(c2d) > orb.eps, axis=0)
  if (not np.any(active_bf)):
    return np.zeros(out_shape, dtype=x.dtype)

  nz_idx = np.flatnonzero(active_bf).astype(np.int32)
  backend, did_compile = ensure_backend_ready(orb, callback=callback)
  threads = _config['threads']
  if did_compile:
    _notify_status(callback, 'Computing (GPU) ...' if (backend in ('cupy', 'torch')) else 'Computing ...', force=True)

  x_flat = np.ascontiguousarray(x.ravel(), dtype=np.float64)
  y_flat = np.ascontiguousarray(y.ravel(), dtype=np.float64)
  z_flat = np.ascontiguousarray(z.ravel(), dtype=np.float64)

  # Direct GPU path: evaluate AOs + contract on GPU without disk memmap round-trips
  if (backend in ('cupy', 'torch')):
    cb = get_compiled_basis(orb)
    gpu = _GPUAdapter(backend)
    c_nz_g = gpu.asarray(np.ascontiguousarray(c2d[:, nz_idx]), 'float64')
    nz_g = gpu.asarray(nz_idx, 'int64')
    chunk_pts = max(8192, min(npoints, (192 * 2**20) // max(1, ncomp * nbas * 8)))
    starts = list(range(0, npoints, chunk_pts))
    if (single and (der > 0)):
      out = np.zeros((ncomp, npoints), dtype=np.float64)
    else:
      out = np.zeros((c2d.shape[0], npoints), dtype=np.float64)

    for ci, p0 in enumerate(starts):
      if interrupt:
        return np.zeros(out_shape, dtype=x.dtype)
      p1 = min(p0 + chunk_pts, npoints)
      if ((callback is not None) and (len(starts) > 1)):
        callback('Computing (GPU): chunk {0}/{1} ...'.format(ci + 1, len(starts)))
      xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
      ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
      zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
      ao_g = gpu.empty((ncomp, nbas, p1 - p0), 'float64')
      _gpu_eval_ao_chunk(cb, gpu, xs_g, ys_g, zs_g, active_bf, der, ao_g)
      if (single and (der > 0)):
        c1_g = c_nz_g[0]
        for comp in range(ncomp):
          res_g = gpu.matmul(c1_g[None, :], ao_g[comp, nz_g, :])
          out[comp, p0:p1] = gpu.to_numpy(res_g)[0]
      else:
        res_g = gpu.matmul(c_nz_g, ao_g[0, nz_g, :])
        out[:, p0:p1] = gpu.to_numpy(res_g)

    if single:
      return out.reshape(out_shape)
    return out

  # CPU path ('numba' or 'numpy')
  if (cache is not None):
    c_view = cache[np.newaxis, :, :] if (cache.ndim == 2) else cache
    full_cache = (c_view.shape[2] >= npoints) and (c_view.shape[0] >= ncomp)
  else:
    c_view = None
    full_cache = False

  if full_cache:
    ao = eval_ao(orb, x_flat, y_flat, z_flat, active_bf, cache=c_view, offset=0, callback=callback, interrupt=interrupt, der=der)
    if (ao is None):
      return np.zeros(out_shape, dtype=x.dtype)
    if (single and (der > 0)):
      out_comp = np.zeros((ncomp, npoints), dtype=np.float64)
      for comp in range(ncomp):
        _contract_mo_2d_cpu(c2d, nz_idx, ao[comp], out_comp[comp:comp + 1], backend, threads)
      return out_comp.reshape(out_shape)
    else:
      out_mos = np.zeros((c2d.shape[0], npoints), dtype=np.float64)
      _contract_mo_2d_cpu(c2d, nz_idx, ao[0], out_mos, backend, threads)
      return out_mos[0].reshape(out_shape) if single else out_mos

  # Fused per-worker path for uncached NumPy evaluation (avoids shared strided ao_buf)
  if ((c_view is None) and (backend == 'numpy')):
    cb = get_compiled_basis(orb)
    coeffs_nz = np.ascontiguousarray(c2d[:, nz_idx], dtype=np.float64)
    out = np.zeros((ncomp, npoints) if (single and (der > 0)) else (c2d.shape[0], npoints), dtype=np.float64)
    w_blk = min(32768, max(4096, (1024 * (2 ** 20)) // max(1, max(1, threads) * ncomp * nbas * 8)))
    step_pts = max(w_blk * max(1, 2 * threads), 65536)
    starts = list(range(0, npoints, step_pts))
    for ci, p0 in enumerate(starts):
      if interrupt:
        return np.zeros(out_shape, dtype=x.dtype)
      p1 = min(p0 + step_pts, npoints)
      if (callback is not None):
        if (len(starts) > 1):
          callback('Computing: chunk {0}/{1} ...'.format(ci + 1, len(starts)))
        else:
          callback('Computing ...')
      def _fused_mo_worker(s0, s1, _p0=p0):
        g0 = _p0 + s0
        g1 = _p0 + s1
        slen = s1 - s0
        loc_ao = np.empty((ncomp, nbas, slen), dtype=np.float64)
        _numpy_eval_ao_slice(cb, x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], active_bf, der, loc_ao, 0, slen)
        if (single and (der > 0)):
          for comp in range(ncomp):
            out[comp:comp + 1, g0:g1] = np.dot(coeffs_nz, _extract_ao_sub(loc_ao[comp], nz_idx, 0, slen))
        else:
          out[:, g0:g1] = np.dot(coeffs_nz, _extract_ao_sub(loc_ao[0], nz_idx, 0, slen))
      ok = _run_numpy_slices(p1 - p0, threads, _fused_mo_worker, interrupt=interrupt, blk=w_blk)
      if (not ok):
        return np.zeros(out_shape, dtype=x.dtype)
    return out.reshape(out_shape) if single else out

  # Uncached or chunked cache on CPU: evaluate in bounded-RAM spatial chunks
  fill_c0 = None
  if ((c_view is not None) and (c_view.shape[2] >= npoints) and (der > 0)):
    fill_c0 = active_bf & np.isnan(np.asarray(c_view)[0, :, 0])

  cpu_budget = max(128, min(512, 64 * threads)) * (2 ** 20)
  chunk_pts = max(4096, min(npoints, cpu_budget // max(1, ncomp * nbas * 8)))
  if ((c_view is not None) and (c_view.shape[2] < npoints)):
    chunk_pts = min(chunk_pts, max(1, c_view.shape[2] // ncomp))
  starts = list(range(0, npoints, chunk_pts))

  if (single and (der > 0)):
    out = np.zeros((ncomp, npoints), dtype=np.float64)
  else:
    out = np.zeros((c2d.shape[0], npoints), dtype=np.float64)

  ao_buf = np.empty((ncomp, nbas, min(chunk_pts, npoints)), dtype=np.float64)
  cb = get_compiled_basis(orb)

  for ci, p0 in enumerate(starts):
    if interrupt:
      if ((fill_c0 is not None) and np.any(fill_c0)):
        c_view[0, fill_c0, 0] = np.nan
      return np.zeros(out_shape, dtype=x.dtype)
    p1 = min(p0 + chunk_pts, npoints)
    blen = p1 - p0
    ao_sub = ao_buf[:, :, :blen]
    c_info = (ci + 1, len(starts)) if (len(starts) > 1) else None
    if (callback is not None):
      if (c_info is not None):
        callback('Computing: chunk {0}/{1} ...'.format(c_info[0], c_info[1]))
      else:
        callback('Computing ...')
    if (backend == 'numba'):
      ok = _call_numba_eval_ao(cb, x_flat[p0:p1], y_flat[p0:p1], z_flat[p0:p1], der, active_bf, ao_sub, threads, interrupt=interrupt)
      if (not ok):
        if ((fill_c0 is not None) and np.any(fill_c0)):
          c_view[0, fill_c0, 0] = np.nan
        return np.zeros(out_shape, dtype=x.dtype)
    else:
      np_blk = max(4096, (blen + max(1, threads) - 1) // max(1, threads))
      ok = _run_numpy_slices(
        blen, threads,
        lambda s0, s1, _p0=p0, _p1=p1, _ao=ao_sub: _numpy_eval_ao_slice(cb, x_flat[_p0:_p1], y_flat[_p0:_p1], z_flat[_p0:_p1], active_bf, der, _ao, s0, s1),
        interrupt=interrupt, blk=np_blk
      )
      if (not ok):
        if ((fill_c0 is not None) and np.any(fill_c0)):
          c_view[0, fill_c0, 0] = np.nan
        return np.zeros(out_shape, dtype=x.dtype)

    if ((fill_c0 is not None) and np.any(fill_c0)):
      np.asarray(c_view)[0, fill_c0, p0:p1] = ao_sub[0, fill_c0, :]

    if (single and (der > 0)):
      for comp in range(ncomp):
        _contract_mo_2d_cpu(c2d, nz_idx, ao_sub[comp], out[comp:comp + 1, p0:p1], backend, threads)
    else:
      _contract_mo_2d_cpu(c2d, nz_idx, ao_sub[0], out[:, p0:p1], backend, threads)

  if ((fill_c0 is not None) and np.any(fill_c0) and hasattr(cache, 'flush')):
    cache.flush()

  if single:
    return out.reshape(out_shape)
  return out


def eval_mo_coeffs(orb, coeffs, x, y, z, cache=None, precomp=None, callback=None, interrupt=False, der=0):
  if ((der != 0) or (precomp is None)):
    return _eval_mo_coeffs_raw(orb, coeffs, x, y, z, cache=cache, callback=callback, interrupt=interrupt, der=der)

  molist, mocache = precomp[0], precomp[1]
  npoints = x.size
  if ((mocache is None) or (mocache.shape[0] <= 0) or (mocache.shape[1] != npoints)):
    return _eval_mo_coeffs_raw(orb, coeffs, x, y, z, cache=cache, callback=callback, interrupt=interrupt, der=der)

  coeffs_arr = np.asarray(coeffs, dtype=np.float64)
  single = (coeffs_arr.ndim == 1)
  out_shape = x.shape if single else (coeffs_arr.shape[0], npoints)
  c2d = np.array(coeffs_arr[np.newaxis, :] if single else coeffs_arr, dtype=np.float64, copy=True)
  c2d[np.abs(c2d) <= orb.eps] = 0.0
  c2d += 0.0

  out_all = np.zeros((c2d.shape[0], npoints), dtype=x.dtype)
  miss_rows = []
  miss_keys = []

  for row_i in range(c2d.shape[0]):
    if (not np.any(c2d[row_i] != 0.0)):
      continue
    kbytes = c2d[row_i].tobytes()
    khash = hash(kbytes)
    hit_pos = None
    for li, item in enumerate(molist):
      if ((item[0] == khash) and (item[1] == kbytes)):
        hit_pos = li
        break
    if (hit_pos is not None):
      entry = molist.pop(hit_pos)
      molist.append(entry)
      out_all[row_i, :] = mocache[entry[2], :]
    else:
      miss_rows.append(row_i)
      miss_keys.append((khash, kbytes))

  if (len(miss_rows) == 0):
    return out_all[0].reshape(out_shape) if single else out_all

  if (len(miss_rows) == 1):
    out_miss = _eval_mo_coeffs_raw(
      orb, c2d[miss_rows[0]], x, y, z,
      cache=cache, callback=callback, interrupt=interrupt, der=0
    ).reshape(1, npoints)
  else:
    out_miss = _eval_mo_coeffs_raw(
      orb, c2d[miss_rows], x, y, z,
      cache=cache, callback=callback, interrupt=interrupt, der=0
    )

  if interrupt:
    return np.zeros(out_shape, dtype=x.dtype)

  for k, row_i in enumerate(miss_rows):
    out_all[row_i, :] = out_miss[k]

  nsave = min(len(miss_rows), mocache.shape[0])
  start_k = len(miss_rows) - nsave
  for k in range(start_k, len(miss_rows)):
    kh, kb = miss_keys[k]
    slot = molist.pop(0)[2]
    mocache[slot, :] = out_miss[k]
    molist.append([kh, kb, slot])

  return out_all[0].reshape(out_shape) if single else out_all


def _compute_dens_hash(MO_list, mask, spin, trans, lapl):
  h = hashlib.blake2b(digest_size=16)
  h.update(struct.pack('<???', bool(spin), bool(trans), bool(lapl)))
  if (mask is None):
    h.update(b'\x00')
  else:
    h.update(b'\x01')
    h.update(np.asarray(mask, dtype=np.uint8).tobytes())
  pack_d = struct.Struct('<d').pack
  for o in MO_list:
    if (o is None):
      h.update(b'\xff')
    else:
      h.update(b'\x01')
      h.update(pack_d(float(o['occup'])))
      c = o['coeff']
      h.update((c if c.flags['C_CONTIGUOUS'] else np.ascontiguousarray(c)).data)
  return h.digest()


def eval_dens(orb, x, y, z, cache=None, precomp=None, mask=None, spin=False, trans=False, lapl=False, callback=None, interrupt=False):
  from itertools import zip_longest
  dens = np.zeros_like(x)
  if orb.MO_b:
    MO_list = [j for i in zip_longest(orb.MO_a, orb.MO_b) for j in i]
  else:
    MO_list = orb.MO

  if (precomp is not None):
    denshash = _compute_dens_hash(MO_list, mask, spin, trans, lapl)
    denslist = precomp[0]
    try:
      idx = [i[0] for i in denslist].index(denshash)
    except ValueError:
      orb.total_occup = np.nan
    else:
      pos = denslist.pop(idx)
      denscache = precomp[1]
      orb.total_occup = denscache[pos[1], 0]
      dens = denscache[pos[1], 1:]
      denslist.append(pos)
      return dens

  occups = []
  coeffs = []
  if trans:
    coeffs_b = []
  j = 0
  for i, mo_item in enumerate(MO_list):
    if (mo_item is None):
      continue
    f = 1.0
    if (MO_list is orb.MO):
      ii = i
      s = 'n'
    else:
      ii = i // 2
      if (i % 2 == 0):
        s = 'a'
      else:
        s = 'b'
        if spin:
          f = -1.0
    if (trans and (s == 'b')):
      continue
    if ((mask is None) or (len(mask) < j + 1) or mask[j]):
      occup = f * mo_item['occup']
      if (abs(occup) > orb.eps):
        occups.append(occup)
        if trans:
          ca = orb.MO_a[ii]['coeff'][orb.bf_sort].copy()
          cb_vec = orb.MO_b[ii]['coeff'][orb.bf_sort].copy()
          ca[np.abs(ca) <= orb.eps] = 0.0
          cb_vec[np.abs(cb_vec) <= orb.eps] = 0.0
          coeffs.append(ca)
          coeffs_b.append(cb_vec)
        else:
          c = mo_item['coeff'][orb.bf_sort].copy()
          c[np.abs(c) <= orb.eps] = 0.0
          coeffs.append(c)
    j += 1

  orb.total_occup = sum(occups)
  if (len(occups) == 0):
    if (precomp is not None):
      denslist = precomp[0]
      denscache = precomp[1]
      if (denscache.shape[0] > 0):
        pos = denslist.pop(0)
        denscache[pos[1], 0] = orb.total_occup
        denscache[pos[1], 1:] = dens
        denslist.append((denshash, pos[1]))
    return dens

  occups = np.asarray(occups, dtype=np.float64)
  coeffs = np.asarray(coeffs, dtype=np.float64)
  if trans:
    coeffs_b = np.asarray(coeffs_b, dtype=np.float64)
    active_bf = np.any(coeffs != 0.0, axis=0) | np.any(coeffs_b != 0.0, axis=0)
  else:
    active_bf = np.any(coeffs != 0.0, axis=0)

  active_idx = np.flatnonzero(active_bf).astype(np.int32)
  nbas = sum(orb.N_bas)
  coeffs_nz = np.ascontiguousarray(coeffs[:, active_idx], dtype=np.float64)
  if trans:
    coeffs_b_nz = np.ascontiguousarray(coeffs_b[:, active_idx], dtype=np.float64)

  der = 2 if lapl else 0
  ncomp = 5 if lapl else 1
  npoints = x.size

  x_flat = np.ascontiguousarray(x.ravel(), dtype=np.float64)
  y_flat = np.ascontiguousarray(y.ravel(), dtype=np.float64)
  z_flat = np.ascontiguousarray(z.ravel(), dtype=np.float64)
  dens_flat = dens.ravel()

  backend, did_compile = ensure_backend_ready(orb, callback=callback)
  threads = _config['threads']
  if did_compile:
    _notify_status(callback, 'Computing (GPU) ...' if (backend in ('cupy', 'torch')) else 'Computing ...', force=True)

  # Direct GPU path
  has_numba = _probe_numba()['available']
  gpu_min_pts = 8192 if has_numba else 2048
  if ((backend in ('cupy', 'torch')) and (npoints >= gpu_min_pts)):
    cb = get_compiled_basis(orb)
    gpu = _GPUAdapter(backend)
    c_g = gpu.asarray(coeffs_nz, 'float64')
    cb_g = gpu.asarray(coeffs_b_nz, 'float64') if trans else None
    occ_g = gpu.asarray((2.0 * occups) if lapl else occups, 'float64')[:, None]
    act_g = gpu.asarray(active_idx, 'int64')

    chunk_pts = max(8192, min(npoints, (192 * 2**20) // max(1, (ncomp * nbas + ncomp * coeffs_nz.shape[0]) * 8)))
    starts = list(range(0, npoints, chunk_pts))
    for ci, p0 in enumerate(starts):
      if interrupt:
        return dens
      p1 = min(p0 + chunk_pts, npoints)
      blen = p1 - p0
      if (callback is not None):
        if (len(starts) > 1):
          callback('Computing (GPU): chunk {0}/{1} ...'.format(ci + 1, len(starts)))
        else:
          callback('Computing (GPU) ...')
      xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
      ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
      zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
      ao_g = gpu.empty((ncomp, nbas, blen), 'float64')
      _gpu_eval_ao_chunk(cb, gpu, xs_g, ys_g, zs_g, active_bf, der, ao_g)

      if trans:
        ao0_g = ao_g[0, act_g, :]
        mo_a_g = gpu.matmul(c_g, ao0_g)
        mo_b_g = gpu.matmul(cb_g, ao0_g)
        d_g = (occ_g * mo_a_g * mo_b_g).sum(axis=0)
      elif lapl:
        ao_act = ao_g[:, act_g, :]
        ao_2d = gpu.contiguous(gpu.swapaxes(ao_act, 0, 1)).reshape((active_idx.size, 5 * blen))
        M_g = gpu.matmul(c_g, ao_2d).reshape((coeffs_nz.shape[0], 5, blen))
        mo0, mo1, mo2, mo3, mo4 = M_g[:, 0, :], M_g[:, 1, :], M_g[:, 2, :], M_g[:, 3, :], M_g[:, 4, :]
        d_g = (occ_g * (mo0 * mo4 + mo1 * mo1 + mo2 * mo2 + mo3 * mo3)).sum(axis=0)
      else:
        ao0_g = ao_g[0, act_g, :]
        mo0_g = gpu.matmul(c_g, ao0_g)
        d_g = (occ_g * mo0_g * mo0_g).sum(axis=0)
      dens_flat[p0:p1] = gpu.to_numpy(d_g)

    if (precomp is not None):
      denslist = precomp[0]
      denscache = precomp[1]
      if (denscache.shape[0] > 0):
        pos = denslist.pop(0)
        denscache[pos[1], 0] = orb.total_occup
        denscache[pos[1], 1:] = dens
        denslist.append((denshash, pos[1]))
    return dens

  # Fused per-worker path for uncached NumPy density/Laplacian (avoids shared strided ao_buf)
  if ((cache is None) and ((backend == 'numpy') or ((backend in ('cupy', 'torch')) and (not has_numba)))):
    cb = get_compiled_basis(orb)
    w_lapl = (2.0 * occups) if lapl else None
    w_blk = min(32768, max(4096, (1024 * (2 ** 20)) // max(1, max(1, threads) * ncomp * nbas * 8)))
    step_pts = max(w_blk * max(1, 2 * threads), 65536)
    starts = list(range(0, npoints, step_pts))
    for ci, p0 in enumerate(starts):
      if interrupt:
        return dens
      p1 = min(p0 + step_pts, npoints)
      if (callback is not None):
        if (len(starts) > 1):
          callback('Computing: chunk {0}/{1} ...'.format(ci + 1, len(starts)))
        else:
          callback('Computing ...')
      def _fused_dens_worker(s0, s1, _p0=p0):
        g0 = _p0 + s0
        g1 = _p0 + s1
        slen = s1 - s0
        loc_ao = np.empty((ncomp, nbas, slen), dtype=np.float64)
        _numpy_eval_ao_slice(cb, x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], active_bf, der, loc_ao, 0, slen)
        if trans:
          sub = _extract_ao_sub(loc_ao[0], active_idx, 0, slen)
          ma = np.dot(coeffs_nz, sub)
          mb = np.dot(coeffs_b_nz, sub)
          dens_flat[g0:g1] = np.sum(occups[:, np.newaxis] * ma * mb, axis=0)
        elif lapl:
          m0 = np.dot(coeffs_nz, _extract_ao_sub(loc_ao[0], active_idx, 0, slen))
          m1 = np.dot(coeffs_nz, _extract_ao_sub(loc_ao[1], active_idx, 0, slen))
          m2 = np.dot(coeffs_nz, _extract_ao_sub(loc_ao[2], active_idx, 0, slen))
          m3 = np.dot(coeffs_nz, _extract_ao_sub(loc_ao[3], active_idx, 0, slen))
          m4 = np.dot(coeffs_nz, _extract_ao_sub(loc_ao[4], active_idx, 0, slen))
          dens_flat[g0:g1] = np.sum(w_lapl[:, np.newaxis] * (m0 * m4 + m1 * m1 + m2 * m2 + m3 * m3), axis=0)
        else:
          sub = _extract_ao_sub(loc_ao[0], active_idx, 0, slen)
          m0 = np.dot(coeffs_nz, sub)
          dens_flat[g0:g1] = np.sum(occups[:, np.newaxis] * m0 * m0, axis=0)
      ok = _run_numpy_slices(p1 - p0, threads, _fused_dens_worker, interrupt=interrupt, blk=w_blk)
      if (not ok):
        return dens
    if (precomp is not None):
      denslist = precomp[0]
      denscache = precomp[1]
      if (denscache.shape[0] > 0):
        pos = denslist.pop(0)
        denscache[pos[1], 0] = orb.total_occup
        denscache[pos[1], 1:] = dens
        denslist.append((denshash, pos[1]))
    return dens

  # CPU path ('numba' or cached 'numpy')
  cpu_budget = max(128, min(512, 64 * threads)) * (2 ** 20)
  fill_c0 = None
  if (cache is not None):
    if (cache.ndim == 2):
      cache = cache[np.newaxis, :, :]
    cache_chunk = cache.shape[2]
    use_dcache = (cache.shape[0] >= ncomp) and (cache_chunk >= npoints)
    if use_dcache:
      chunk_size = cache_chunk
    else:
      max_pts = cpu_budget // max(1, ncomp * nbas * 8)
      chunk_size = max(1, min(cache_chunk // ncomp if (cache_chunk < npoints) else npoints, max_pts))
      if (cache_chunk >= npoints):
        fill_c0 = active_bf & np.isnan(cache[0, :, 0])
  else:
    cache_chunk = npoints
    use_dcache = False
    max_pts = cpu_budget // max(1, ncomp * nbas * 8)
    chunk_size = max(4096, min(npoints, max_pts))

  chunk_list = list(range(0, npoints, chunk_size))
  w_lapl = (2.0 * occups) if lapl else None

  for chunk_i, start in enumerate(chunk_list):
    if interrupt:
      if ((fill_c0 is not None) and np.any(fill_c0)):
        cache[0, fill_c0, 0] = np.nan
      return dens
    if ((cache is not None) and (len(chunk_list) > 1) and (cache_chunk < npoints)):
      cache[..., 0] = np.nan
    end = min(start + chunk_size, npoints)
    offset = start if ((cache is not None) and (cache_chunk >= npoints)) else 0
    chunk_info = (chunk_i + 1, len(chunk_list)) if (len(chunk_list) > 1) else None
    ao = eval_ao(
      orb, x_flat[start:end], y_flat[start:end], z_flat[start:end], active_bf,
      cache=cache, offset=offset, fill_c0=fill_c0,
      callback=callback, interrupt=interrupt, der=der, chunk_info=chunk_info
    )
    if (ao is None):
      if ((fill_c0 is not None) and np.any(fill_c0)):
        cache[0, fill_c0, 0] = np.nan
      return dens

    blen = end - start
    out_slice = dens_flat[start:end]
    c_blk = min(16384, max(1024, (blen + max(1, threads) - 1) // max(1, threads)))

    if trans:
      def _tr_fn(p0, p1, _ao=ao[0], _out=out_slice):
        sub = _extract_ao_sub(_ao, active_idx, p0, p1)
        ma = np.dot(coeffs_nz, sub)
        mb = np.dot(coeffs_b_nz, sub)
        _out[p0:p1] = np.sum(occups[:, np.newaxis] * ma * mb, axis=0)
      _run_numpy_slices(blen, threads, _tr_fn, interrupt=False, blk=c_blk)
    elif lapl:
      def _lp_fn(p0, p1, _ao=ao, _out=out_slice):
        m0 = np.dot(coeffs_nz, _extract_ao_sub(_ao[0], active_idx, p0, p1))
        m1 = np.dot(coeffs_nz, _extract_ao_sub(_ao[1], active_idx, p0, p1))
        m2 = np.dot(coeffs_nz, _extract_ao_sub(_ao[2], active_idx, p0, p1))
        m3 = np.dot(coeffs_nz, _extract_ao_sub(_ao[3], active_idx, p0, p1))
        m4 = np.dot(coeffs_nz, _extract_ao_sub(_ao[4], active_idx, p0, p1))
        _out[p0:p1] = np.sum(w_lapl[:, np.newaxis] * (m0 * m4 + m1 * m1 + m2 * m2 + m3 * m3), axis=0)
      _run_numpy_slices(blen, threads, _lp_fn, interrupt=False, blk=c_blk)
    else:
      def _dn_fn(p0, p1, _ao=ao[0], _out=out_slice):
        sub = _extract_ao_sub(_ao, active_idx, p0, p1)
        m0 = np.dot(coeffs_nz, sub)
        _out[p0:p1] = np.sum(occups[:, np.newaxis] * m0 * m0, axis=0)
      _run_numpy_slices(blen, threads, _dn_fn, interrupt=False, blk=c_blk)

  if (precomp is not None):
    denslist = precomp[0]
    denscache = precomp[1]
    if (denscache.shape[0] > 0):
      pos = denslist.pop(0)
      denscache[pos[1], 0] = orb.total_occup
      denscache[pos[1], 1:] = dens
      denslist.append((denshash, pos[1]))
  return dens


def eval_ao_hess(orb, x, y, z, active_bf, callback=None, interrupt=False):
  x64 = np.asarray(x, dtype=np.float64)
  y64 = np.asarray(y, dtype=np.float64)
  z64 = np.asarray(z, dtype=np.float64)
  return eval_ao(orb, x64, y64, z64, active_bf, cache=None, callback=callback, interrupt=interrupt, der=3)


def _contract_qtaim_slice(ao_slice, active_idx, coeffs_nz, occups, need_hess, rho_out, grad_out, hess_out, g_out):
  nbas = ao_slice.shape[1]
  slen = ao_slice.shape[2]
  if (slen <= 0):
    return
  nnz = active_idx.size
  ao_act = ao_slice if (nnz == nbas) else ao_slice[:, active_idx, :]
  w = occups[:, np.newaxis]
  w2 = 2.0 * w
  m0 = np.dot(coeffs_nz, ao_act[0])
  mx = np.dot(coeffs_nz, ao_act[1])
  my = np.dot(coeffs_nz, ao_act[2])
  mz = np.dot(coeffs_nz, ao_act[3])
  wm0 = w2 * m0
  rho_out[:] = np.dot(occups, m0 * m0)
  grad_out[:, 0] = np.sum(wm0 * mx, axis=0)
  grad_out[:, 1] = np.sum(wm0 * my, axis=0)
  grad_out[:, 2] = np.sum(wm0 * mz, axis=0)
  if need_hess:
    mxx = np.dot(coeffs_nz, ao_act[4])
    mxy = np.dot(coeffs_nz, ao_act[5])
    mxz = np.dot(coeffs_nz, ao_act[6])
    myy = np.dot(coeffs_nz, ao_act[7])
    myz = np.dot(coeffs_nz, ao_act[8])
    mzz = np.dot(coeffs_nz, ao_act[9])
    hxx = np.sum(w2 * mx * mx + wm0 * mxx, axis=0)
    hxy = np.sum(w2 * mx * my + wm0 * mxy, axis=0)
    hxz = np.sum(w2 * mx * mz + wm0 * mxz, axis=0)
    hyy = np.sum(w2 * my * my + wm0 * myy, axis=0)
    hyz = np.sum(w2 * my * mz + wm0 * myz, axis=0)
    hzz = np.sum(w2 * mz * mz + wm0 * mzz, axis=0)
    hess_out[:, 0, 0] = hxx
    hess_out[:, 0, 1] = hxy
    hess_out[:, 1, 0] = hxy
    hess_out[:, 0, 2] = hxz
    hess_out[:, 2, 0] = hxz
    hess_out[:, 1, 1] = hyy
    hess_out[:, 1, 2] = hyz
    hess_out[:, 2, 1] = hyz
    hess_out[:, 2, 2] = hzz
    g_out[:] = 0.5 * np.sum(w * (mx * mx + my * my + mz * mz), axis=0)


def eval_qtaim_field(orb, pts, occups, coeffs_sorted, need_hess=False,
                     active_bf=None, active_idx=None, coeffs_nz=None,
                     callback=None, interrupt=False):
  pts_2d = np.ascontiguousarray(np.asarray(pts, dtype=np.float64).reshape(-1, 3), dtype=np.float64)
  npts = pts_2d.shape[0]
  rho = np.zeros(npts, dtype=np.float64)
  grad = np.zeros((npts, 3), dtype=np.float64)
  hess = np.zeros((npts, 3, 3), dtype=np.float64) if need_hess else None
  g_kin = np.zeros(npts, dtype=np.float64) if need_hess else None

  if (npts == 0):
    return (rho, grad, hess, g_kin) if need_hess else (rho, grad)

  occups = np.asarray(occups, dtype=np.float64)
  if (occups.size == 0):
    return (rho, grad, hess, g_kin) if need_hess else (rho, grad)

  if ((coeffs_nz is None) or (active_bf is None) or (active_idx is None)):
    coeffs_arr = np.asarray(coeffs_sorted, dtype=np.float64)
    active_bf = np.any(np.abs(coeffs_arr) > orb.eps, axis=0)
    active_idx = np.flatnonzero(active_bf).astype(np.int32)
    if (active_idx.size == 0):
      return (rho, grad, hess, g_kin) if need_hess else (rho, grad)
    coeffs_nz = np.ascontiguousarray(coeffs_arr[:, active_idx], dtype=np.float64)
  elif (active_idx.size == 0):
    return (rho, grad, hess, g_kin) if need_hess else (rho, grad)

  der = 3 if need_hess else 1
  ncomp = 10 if need_hess else 4
  cb = get_compiled_basis(orb)
  nbas = cb.nbas
  nmo = coeffs_nz.shape[0]

  backend, _ = ensure_backend_ready(orb, callback=callback)
  threads = _config['threads']

  x_flat = np.ascontiguousarray(pts_2d[:, 0], dtype=np.float64)
  y_flat = np.ascontiguousarray(pts_2d[:, 1], dtype=np.float64)
  z_flat = np.ascontiguousarray(pts_2d[:, 2], dtype=np.float64)

  # Direct GPU path for medium/large point batches (scaled by active basis size nnz to balance PCIe/launch overhead)
  has_numba = _probe_numba()['available']
  nnz = max(1, int(active_idx.size))
  qtaim_gpu_min_pts = max(1024, min(16384, (16384 * 96) // nnz)) if has_numba else max(512, min(4096, (4096 * 96) // nnz))
  if ((backend in ('cupy', 'torch')) and (npts >= qtaim_gpu_min_pts)):
    gpu = _GPUAdapter(backend)
    c_g = gpu.asarray(coeffs_nz, 'float64')
    w_g = gpu.asarray(occups, 'float64')[:, None]
    w2_g = 2.0 * w_g
    act_g = gpu.asarray(active_idx, 'int64')
    nnz = active_idx.size
    chunk_pts = max(4096, min(npts, (128 * (2 ** 20)) // max(1, (ncomp * nbas + ncomp * nmo) * 8)))
    for p0 in range(0, npts, chunk_pts):
      if interrupt:
        break
      p1 = min(p0 + chunk_pts, npts)
      blen = p1 - p0
      xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
      ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
      zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
      ao_g = gpu.empty((ncomp, nbas, blen), 'float64')
      _gpu_eval_ao_chunk(cb, gpu, xs_g, ys_g, zs_g, active_bf, der, ao_g)
      ao_act = ao_g if (nnz == nbas) else ao_g[:, act_g, :]
      ao_2d = gpu.contiguous(gpu.swapaxes(ao_act, 0, 1)).reshape((nnz, ncomp * blen))
      M_g = gpu.matmul(c_g, ao_2d).reshape((nmo, ncomp, blen))
      m0 = M_g[:, 0, :]
      mx = M_g[:, 1, :]
      my = M_g[:, 2, :]
      mz = M_g[:, 3, :]
      wm0 = w2_g * m0
      r_g = (w_g * m0 * m0).sum(axis=0)
      gx_g = (wm0 * mx).sum(axis=0)
      gy_g = (wm0 * my).sum(axis=0)
      gz_g = (wm0 * mz).sum(axis=0)
      if need_hess:
        mxx = M_g[:, 4, :]
        mxy = M_g[:, 5, :]
        mxz = M_g[:, 6, :]
        myy = M_g[:, 7, :]
        myz = M_g[:, 8, :]
        mzz = M_g[:, 9, :]
        hxx_g = (w2_g * mx * mx + wm0 * mxx).sum(axis=0)
        hxy_g = (w2_g * mx * my + wm0 * mxy).sum(axis=0)
        hxz_g = (w2_g * mx * mz + wm0 * mxz).sum(axis=0)
        hyy_g = (w2_g * my * my + wm0 * myy).sum(axis=0)
        hyz_g = (w2_g * my * mz + wm0 * myz).sum(axis=0)
        hzz_g = (w2_g * mz * mz + wm0 * mzz).sum(axis=0)
        gk_g = (0.5 * w_g * (mx * mx + my * my + mz * mz)).sum(axis=0)
        packed = gpu.to_numpy(gpu.stack([r_g, gx_g, gy_g, gz_g, hxx_g, hxy_g, hxz_g, hyy_g, hyz_g, hzz_g, gk_g], axis=0))
        rho[p0:p1] = packed[0]
        grad[p0:p1, 0] = packed[1]
        grad[p0:p1, 1] = packed[2]
        grad[p0:p1, 2] = packed[3]
        hess[p0:p1, 0, 0] = packed[4]
        hess[p0:p1, 0, 1] = packed[5]
        hess[p0:p1, 1, 0] = packed[5]
        hess[p0:p1, 0, 2] = packed[6]
        hess[p0:p1, 2, 0] = packed[6]
        hess[p0:p1, 1, 1] = packed[7]
        hess[p0:p1, 1, 2] = packed[8]
        hess[p0:p1, 2, 1] = packed[8]
        hess[p0:p1, 2, 2] = packed[9]
        g_kin[p0:p1] = packed[10]
      else:
        packed = gpu.to_numpy(gpu.stack([r_g, gx_g, gy_g, gz_g], axis=0))
        rho[p0:p1] = packed[0]
        grad[p0:p1, 0] = packed[1]
        grad[p0:p1, 1] = packed[2]
        grad[p0:p1, 2] = packed[3]
    return (rho, grad, hess, g_kin) if need_hess else (rho, grad)

  # Numba CPU path (also handles < qtaim_gpu_min_pts point batches when GPU is active if Numba is installed)
  if (backend == 'numba') or ((backend in ('cupy', 'torch')) and has_numba):
    if (not _compiled_ready['numba']):
      _notify_status(callback, 'Compiling Numba kernels ...', force=True)
      _get_numba_kernels()
      _compiled_ready['numba'] = True
    cpu_budget = max(64, min(256, 32 * threads)) * (2 ** 20)
    chunk_pts = max(2048, min(npts, cpu_budget // max(1, ncomp * nbas * 8)))
    ao_buf = np.empty((ncomp, nbas, min(chunk_pts, npts)), dtype=np.float64)
    for p0 in range(0, npts, chunk_pts):
      if interrupt:
        break
      p1 = min(p0 + chunk_pts, npts)
      blen = p1 - p0
      ao_sub = ao_buf[:, :, :blen]
      ok = _call_numba_eval_ao(cb, x_flat[p0:p1], y_flat[p0:p1], z_flat[p0:p1], der, active_bf, ao_sub, threads, interrupt=interrupt)
      if (not ok):
        break
      single_c_max = max(512, min(4096, (4096 * 128) // nnz))
      if ((blen <= single_c_max) or (threads <= 1)):
        with _limit_blas_threads(1):
          _contract_qtaim_slice(
            ao_sub, active_idx, coeffs_nz, occups, need_hess,
            rho[p0:p1], grad[p0:p1],
            hess[p0:p1] if need_hess else None,
            g_kin[p0:p1] if need_hess else None
          )
      else:
        c_blk = max(512, (blen + max(1, threads) - 1) // max(1, threads))
        def _nb_q_fn(s0, s1, _p0=p0, _ao=ao_sub):
          g0 = _p0 + s0
          g1 = _p0 + s1
          _contract_qtaim_slice(
            _ao[:, :, s0:s1], active_idx, coeffs_nz, occups, need_hess,
            rho[g0:g1], grad[g0:g1],
            hess[g0:g1] if need_hess else None,
            g_kin[g0:g1] if need_hess else None
          )
        _run_numpy_slices(blen, threads, _nb_q_fn, interrupt=interrupt, blk=c_blk)
    return (rho, grad, hess, g_kin) if need_hess else (rho, grad)

  # Fused per-worker NumPy CPU path (avoids GIL & Python loop thrashing on small/medium batches)
  if ((npts <= 2048) or (threads <= 1)):
    loc_ao = np.empty((ncomp, nbas, npts), dtype=np.float64)
    with _limit_blas_threads(1):
      _numpy_eval_ao_slice(cb, x_flat, y_flat, z_flat, active_bf, der, loc_ao, 0, npts)
      _contract_qtaim_slice(
        loc_ao, active_idx, coeffs_nz, occups, need_hess,
        rho, grad, hess, g_kin
      )
    return (rho, grad, hess, g_kin) if need_hess else (rho, grad)

  w_blk = min(8192, max(512, (npts + max(1, threads) - 1) // max(1, threads)))
  step_pts = max(w_blk * max(1, threads), 32768)
  for p0 in range(0, npts, step_pts):
    if interrupt:
      break
    p1 = min(p0 + step_pts, npts)
    def _np_q_worker(s0, s1, _p0=p0):
      g0 = _p0 + s0
      g1 = _p0 + s1
      slen = s1 - s0
      loc_ao = np.empty((ncomp, nbas, slen), dtype=np.float64)
      _numpy_eval_ao_slice(cb, x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], active_bf, der, loc_ao, 0, slen)
      _contract_qtaim_slice(
        loc_ao, active_idx, coeffs_nz, occups, need_hess,
        rho[g0:g1], grad[g0:g1],
        hess[g0:g1] if need_hess else None,
        g_kin[g0:g1] if need_hess else None
      )
    ok = _run_numpy_slices(p1 - p0, threads, _np_q_worker, interrupt=interrupt, blk=w_blk)
    if (not ok):
      break

  return (rho, grad, hess, g_kin) if need_hess else (rho, grad)


def eval_qtaim_rho_or_lapl(orb, pts, occups, active_bf, active_idx, coeffs_nz,
                           lapl=False, callback=None, interrupt=False):
  pts_2d = np.ascontiguousarray(np.asarray(pts, dtype=np.float64).reshape(-1, 3), dtype=np.float64)
  npts = pts_2d.shape[0]
  out = np.zeros(npts, dtype=np.float64)
  if (npts == 0):
    return out
  occups = np.asarray(occups, dtype=np.float64)
  if (occups.size == 0) or (active_idx.size == 0):
    return out

  der = 2 if lapl else 0
  ncomp = 5 if lapl else 1
  cb = get_compiled_basis(orb)
  nbas = cb.nbas
  nmo = coeffs_nz.shape[0]
  nnz = active_idx.size

  backend, _ = ensure_backend_ready(orb, callback=callback)
  threads = _config['threads']
  has_numba = _probe_numba()['available']
  gpu_min_pts = 8192 if has_numba else 2048

  x_flat = np.ascontiguousarray(pts_2d[:, 0], dtype=np.float64)
  y_flat = np.ascontiguousarray(pts_2d[:, 1], dtype=np.float64)
  z_flat = np.ascontiguousarray(pts_2d[:, 2], dtype=np.float64)

  if ((backend in ('cupy', 'torch')) and (npts >= gpu_min_pts)):
    gpu = _GPUAdapter(backend)
    c_g = gpu.asarray(coeffs_nz, 'float64')
    w_g = gpu.asarray((2.0 * occups) if lapl else occups, 'float64')[:, None]
    act_g = gpu.asarray(active_idx, 'int64')
    chunk_pts = max(8192, min(npts, (192 * (2 ** 20)) // max(1, (ncomp * nbas + ncomp * nmo) * 8)))
    starts = list(range(0, npts, chunk_pts))
    for ci, p0 in enumerate(starts):
      if bool(interrupt):
        break
      p1 = min(p0 + chunk_pts, npts)
      blen = p1 - p0
      if (callback is not None):
        lbl = 'Laplacian' if lapl else 'density'
        callback('Computing {0} (GPU): {1}/{2} ...'.format(lbl, ci + 1, len(starts)))
      xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
      ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
      zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
      ao_g = gpu.empty((ncomp, nbas, blen), 'float64')
      _gpu_eval_ao_chunk(cb, gpu, xs_g, ys_g, zs_g, active_bf, der, ao_g)
      if lapl:
        ao_act = ao_g if (nnz == nbas) else ao_g[:, act_g, :]
        ao_2d = gpu.contiguous(gpu.swapaxes(ao_act, 0, 1)).reshape((nnz, 5 * blen))
        M_g = gpu.matmul(c_g, ao_2d).reshape((nmo, 5, blen))
        m0, mx, my, mz, ml = M_g[:, 0, :], M_g[:, 1, :], M_g[:, 2, :], M_g[:, 3, :], M_g[:, 4, :]
        d_g = (w_g * (mx * mx + my * my + mz * mz + m0 * ml)).sum(axis=0)
      else:
        ao0_g = ao_g[0] if (nnz == nbas) else ao_g[0, act_g, :]
        mo_g = gpu.matmul(c_g, ao0_g)
        d_g = (w_g * mo_g * mo_g).sum(axis=0)
      out[p0:p1] = gpu.to_numpy(d_g)
    return out

  w_vec = (2.0 * occups) if lapl else occups
  chunk = 32768
  nchunks = max(1, (npts + chunk - 1) // chunk)
  for ci, start in enumerate(range(0, npts, chunk), 1):
    if bool(interrupt):
      break
    if (callback is not None):
      lbl = 'Laplacian' if lapl else 'density'
      callback('Computing {0}: {1}/{2} ...'.format(lbl, ci, nchunks))
    end = min(npts, start + chunk)
    slen = end - start
    ao = eval_ao(orb, x_flat[start:end], y_flat[start:end], z_flat[start:end], active_bf, cache=None, der=der, interrupt=interrupt)
    if (ao is None):
      break
    if lapl:
      ao_act = ao if (nnz == ao.shape[1]) else ao[:, active_idx, :]
      ao_2d = np.ascontiguousarray(np.swapaxes(ao_act, 0, 1)).reshape(nnz, 5 * slen)
      M = np.dot(coeffs_nz, ao_2d).reshape(nmo, 5, slen)
      m0, mx, my, mz, ml = M[:, 0, :], M[:, 1, :], M[:, 2, :], M[:, 3, :], M[:, 4, :]
      out[start:end] = np.dot(w_vec, mx * mx + my * my + mz * mz + m0 * ml)
    else:
      ao0 = ao[0] if (nnz == ao.shape[1]) else ao[0, active_idx, :]
      mo_vals = np.dot(coeffs_nz, ao0)
      out[start:end] = np.dot(w_vec, mo_vals * mo_vals)
  return out


_UEG_C_UNPOL = 0.3 * ((3.0 * (math.pi ** 2)) ** (2.0 / 3.0))
_UEG_C_POL = 0.3 * ((6.0 * (math.pi ** 2)) ** (2.0 / 3.0))


def _contract_spin_channel_slice(ao_act, coeffs_nz, occups):
  slen = ao_act.shape[2]
  if (slen <= 0) or (occups.size == 0) or (coeffs_nz.size == 0):
    z = np.zeros(slen, dtype=np.float64)
    return (z, z, z)
  m0 = np.dot(coeffs_nz, ao_act[0])
  mx = np.dot(coeffs_nz, ao_act[1])
  my = np.dot(coeffs_nz, ao_act[2])
  mz = np.dot(coeffs_nz, ao_act[3])
  w2 = 2.0 * occups
  rho_c = np.dot(occups, m0 * m0)
  gx_c = np.dot(w2, m0 * mx)
  gy_c = np.dot(w2, m0 * my)
  gz_c = np.dot(w2, m0 * mz)
  grad2_c = gx_c * gx_c + gy_c * gy_c + gz_c * gz_c
  tau_c = 0.5 * np.dot(occups, mx * mx + my * my + mz * mz)
  return (rho_c, grad2_c, tau_c)


def _elf_lol_from_channel_summaries(rho_a, grad2_a, tau_a, rho_b, grad2_b, tau_b, is_polarized, elf_reg):
  ra = np.maximum(rho_a, 0.0)
  ta = np.maximum(tau_a, 0.0)
  tw_a = np.zeros_like(ra)
  ma = (ra > 1e-12)
  tw_a[ma] = grad2_a[ma] / (8.0 * ra[ma])
  da = np.maximum(0.0, ta - tw_a)

  if is_polarized:
    rb = np.maximum(rho_b, 0.0)
    tb = np.maximum(tau_b, 0.0)
    tw_b = np.zeros_like(rb)
    mb = (rb > 1e-12)
    tw_b[mb] = grad2_b[mb] / (8.0 * rb[mb])
    db = np.maximum(0.0, tb - tw_b)
    rho_tot = ra + rb
    d_pauli = da + db
    g_tot = ta + tb
    d0 = _UEG_C_POL * (np.power(ra, 5.0 / 3.0) + np.power(rb, 5.0 / 3.0))
  else:
    rho_tot = ra
    d_pauli = da
    g_tot = ta
    d0 = _UEG_C_UNPOL * np.power(ra, 5.0 / 3.0)

  elf_out = np.zeros_like(rho_tot)
  m_elf = (rho_tot > 1e-12) & (d0 > 1e-20)
  if np.any(m_elf):
    chi = (d_pauli[m_elf] + elf_reg) / d0[m_elf]
    elf_out[m_elf] = 1.0 / (1.0 + chi * chi)

  lol_out = np.zeros_like(rho_tot)
  denom_lol = d0 + g_tot
  m_lol = (rho_tot > 1e-12) & (denom_lol > 1e-20)
  if np.any(m_lol):
    lol_out[m_lol] = d0[m_lol] / denom_lol[m_lol]

  return (np.clip(elf_out, 0.0, 1.0), np.clip(lol_out, 0.0, 1.0))


def eval_qtaim_elf_and_lol(orb, pts, spin_channels, elf_reg=None, callback=None, interrupt=False):
  pts_2d = np.ascontiguousarray(np.asarray(pts, dtype=np.float64).reshape(-1, 3), dtype=np.float64)
  npts = pts_2d.shape[0]
  elf_out = np.zeros(npts, dtype=np.float64)
  lol_out = np.zeros(npts, dtype=np.float64)
  if (npts == 0) or (spin_channels is None):
    return (elf_out, lol_out)

  if (elf_reg is None):
    env_reg = os.environ.get('PEGAMOID_ELF_REG', '').strip()
    if env_reg:
      try:
        elf_reg = max(0.0, float(env_reg))
      except ValueError:
        elf_reg = 1e-5
    else:
      elf_reg = 1e-5
  else:
    elf_reg = max(0.0, float(elf_reg))

  chan_a, chan_b, is_polarized = spin_channels
  occ_a = np.asarray(chan_a[0], dtype=np.float64)
  cf_a = np.asarray(chan_a[1], dtype=np.float64)
  if is_polarized and (chan_b is not None):
    occ_b = np.asarray(chan_b[0], dtype=np.float64)
    cf_b = np.asarray(chan_b[1], dtype=np.float64)
  else:
    is_polarized = False
    occ_b = np.zeros(0, dtype=np.float64)
    cf_b = np.zeros((0, 0), dtype=np.float64)

  if (occ_a.size == 0) and (occ_b.size == 0):
    return (elf_out, lol_out)

  cb = get_compiled_basis(orb)
  nbas = cb.nbas
  act_a = np.any(np.abs(cf_a) > orb.eps, axis=0) if (occ_a.size > 0) else np.zeros(nbas, dtype=np.bool_)
  act_b = np.any(np.abs(cf_b) > orb.eps, axis=0) if (is_polarized and (occ_b.size > 0)) else np.zeros(nbas, dtype=np.bool_)
  active_bf = act_a | act_b
  active_idx = np.flatnonzero(active_bf).astype(np.int32)
  nnz = int(active_idx.size)
  if (nnz == 0):
    return (elf_out, lol_out)

  cf_a_nz = np.ascontiguousarray(cf_a[:, active_idx], dtype=np.float64) if (occ_a.size > 0) else np.zeros((0, nnz), dtype=np.float64)
  cf_b_nz = np.ascontiguousarray(cf_b[:, active_idx], dtype=np.float64) if (is_polarized and (occ_b.size > 0)) else np.zeros((0, nnz), dtype=np.float64)

  backend, _ = ensure_backend_ready(orb, callback=callback)
  threads = _config['threads']
  has_numba = _probe_numba()['available']
  gpu_min_pts = max(1024, min(8192, (8192 * 96) // nnz)) if has_numba else max(512, min(2048, (2048 * 96) // nnz))

  x_flat = np.ascontiguousarray(pts_2d[:, 0], dtype=np.float64)
  y_flat = np.ascontiguousarray(pts_2d[:, 1], dtype=np.float64)
  z_flat = np.ascontiguousarray(pts_2d[:, 2], dtype=np.float64)

  if ((backend in ('cupy', 'torch')) and (npts >= gpu_min_pts)):
    gpu = _GPUAdapter(backend)
    act_g = gpu.asarray(active_idx, 'int64')
    ca_g = gpu.asarray(cf_a_nz, 'float64') if (occ_a.size > 0) else None
    wa_g = gpu.asarray(occ_a, 'float64')[:, None] if (occ_a.size > 0) else None
    wa2_g = (2.0 * wa_g) if (wa_g is not None) else None
    cb_g = gpu.asarray(cf_b_nz, 'float64') if (is_polarized and (occ_b.size > 0)) else None
    wb_g = gpu.asarray(occ_b, 'float64')[:, None] if (is_polarized and (occ_b.size > 0)) else None
    wb2_g = (2.0 * wb_g) if (wb_g is not None) else None
    nmo_tot = int(cf_a_nz.shape[0] + cf_b_nz.shape[0])
    chunk_pts = max(4096, min(npts, (160 * (2 ** 20)) // max(1, (4 * nbas + 4 * nmo_tot) * 8)))
    starts = list(range(0, npts, chunk_pts))
    for ci, p0 in enumerate(starts):
      if bool(interrupt):
        break
      p1 = min(p0 + chunk_pts, npts)
      blen = p1 - p0
      if (callback is not None):
        callback('Computing ELF/LOL (GPU): {0}/{1} ...'.format(ci + 1, len(starts)))
      xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
      ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
      zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
      ao_g = gpu.empty((4, nbas, blen), 'float64')
      _gpu_eval_ao_chunk(cb, gpu, xs_g, ys_g, zs_g, active_bf, 1, ao_g)
      ao_act = ao_g if (nnz == nbas) else ao_g[:, act_g, :]
      ao_2d = gpu.contiguous(gpu.swapaxes(ao_act, 0, 1)).reshape((nnz, 4 * blen))

      if (ca_g is not None):
        Ma_g = gpu.matmul(ca_g, ao_2d).reshape((cf_a_nz.shape[0], 4, blen))
        m0, mx, my, mz = Ma_g[:, 0, :], Ma_g[:, 1, :], Ma_g[:, 2, :], Ma_g[:, 3, :]
        wm0 = wa2_g * m0
        ra_g = (wa_g * m0 * m0).sum(axis=0)
        gx_g = (wm0 * mx).sum(axis=0)
        gy_g = (wm0 * my).sum(axis=0)
        gz_g = (wm0 * mz).sum(axis=0)
        g2a_g = gx_g * gx_g + gy_g * gy_g + gz_g * gz_g
        ta_g = (0.5 * wa_g * (mx * mx + my * my + mz * mz)).sum(axis=0)
        pa = gpu.to_numpy(gpu.stack([ra_g, g2a_g, ta_g], axis=0))
        ra_np, g2a_np, ta_np = pa[0], pa[1], pa[2]
      else:
        ra_np = np.zeros(blen, dtype=np.float64)
        g2a_np = ra_np
        ta_np = ra_np

      if is_polarized:
        if (cb_g is not None):
          Mb_g = gpu.matmul(cb_g, ao_2d).reshape((cf_b_nz.shape[0], 4, blen))
          m0, mx, my, mz = Mb_g[:, 0, :], Mb_g[:, 1, :], Mb_g[:, 2, :], Mb_g[:, 3, :]
          wm0 = wb2_g * m0
          rb_g = (wb_g * m0 * m0).sum(axis=0)
          gx_g = (wm0 * mx).sum(axis=0)
          gy_g = (wm0 * my).sum(axis=0)
          gz_g = (wm0 * mz).sum(axis=0)
          g2b_g = gx_g * gx_g + gy_g * gy_g + gz_g * gz_g
          tb_g = (0.5 * wb_g * (mx * mx + my * my + mz * mz)).sum(axis=0)
          pb = gpu.to_numpy(gpu.stack([rb_g, g2b_g, tb_g], axis=0))
          rb_np, g2b_np, tb_np = pb[0], pb[1], pb[2]
        else:
          rb_np = np.zeros(blen, dtype=np.float64)
          g2b_np = rb_np
          tb_np = rb_np
      else:
        rb_np = g2b_np = tb_np = None

      elf_out[p0:p1], lol_out[p0:p1] = _elf_lol_from_channel_summaries(
        ra_np, g2a_np, ta_np, rb_np, g2b_np, tb_np, is_polarized, elf_reg
      )
    return (elf_out, lol_out)

  chunk = 32768
  nchunks = max(1, (npts + chunk - 1) // chunk)
  single_c_max = max(512, min(4096, (4096 * 128) // nnz))
  for ci, start in enumerate(range(0, npts, chunk), 1):
    if bool(interrupt):
      break
    if (callback is not None):
      callback('Computing ELF/LOL: {0}/{1} ...'.format(ci, nchunks))
    end = min(npts, start + chunk)
    slen = end - start
    ao = eval_ao(orb, x_flat[start:end], y_flat[start:end], z_flat[start:end], active_bf, cache=None, der=1, interrupt=interrupt)
    if (ao is None):
      break
    ao_act = ao if (nnz == ao.shape[1]) else ao[:, active_idx, :]
    if ((slen <= single_c_max) or (threads <= 1)):
      with _limit_blas_threads(1):
        ra_np, g2a_np, ta_np = _contract_spin_channel_slice(ao_act, cf_a_nz, occ_a)
        if is_polarized:
          rb_np, g2b_np, tb_np = _contract_spin_channel_slice(ao_act, cf_b_nz, occ_b)
        else:
          rb_np = g2b_np = tb_np = None
    else:
      ra_np = np.empty(slen, dtype=np.float64)
      g2a_np = np.empty(slen, dtype=np.float64)
      ta_np = np.empty(slen, dtype=np.float64)
      if is_polarized:
        rb_np = np.empty(slen, dtype=np.float64)
        g2b_np = np.empty(slen, dtype=np.float64)
        tb_np = np.empty(slen, dtype=np.float64)
      else:
        rb_np = g2b_np = tb_np = None
      c_blk = max(512, (slen + max(1, threads) - 1) // max(1, threads))
      def _c_fn(s0, s1, _ao=ao_act):
        ra_np[s0:s1], g2a_np[s0:s1], ta_np[s0:s1] = _contract_spin_channel_slice(_ao[:, :, s0:s1], cf_a_nz, occ_a)
        if is_polarized:
          rb_np[s0:s1], g2b_np[s0:s1], tb_np[s0:s1] = _contract_spin_channel_slice(_ao[:, :, s0:s1], cf_b_nz, occ_b)
      _run_numpy_slices(slen, threads, _c_fn, interrupt=interrupt, blk=c_blk)

    elf_out[start:end], lol_out[start:end] = _elf_lol_from_channel_summaries(
      ra_np, g2a_np, ta_np, rb_np, g2b_np, tb_np, is_polarized, elf_reg
    )
  return (elf_out, lol_out)
