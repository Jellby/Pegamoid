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
from collections import OrderedDict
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
_ao_cuda_kernels = None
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


def _first_existing_dir(*paths):
  for p in paths:
    if p and os.path.isdir(p):
      return p
  return None


def _dir_is_writable(path):
  if (not path) or (not os.path.isdir(path)):
    return False
  try:
    fd, tmp = tempfile.mkstemp(prefix='.pegamoid_probe_', dir=path)
    try:
      os.close(fd)
    finally:
      os.unlink(tmp)
    return True
  except OSError:
    return False


def _probe_cupy():
  if ('cupy' in _probe_cache):
    return _probe_cache['cupy']
  info = {'available': False, 'device': None, 'module': None}
  if (importlib.util.find_spec('cupy') is not None):
    try:
      if ('CUPY_CACHE_DIR' not in os.environ):
        home = os.path.expanduser('~')
        cupy_dir = os.path.join(home, '.cupy')
        target_check = _first_existing_dir(os.path.join(cupy_dir, 'kernel_cache'), cupy_dir, home)
        if (not _dir_is_writable(target_check)):
          cupy_cache = os.path.join(tempfile.gettempdir(), 'pegamoid_cupy_{0}'.format(os.getuid() if hasattr(os, 'getuid') else 'cache'))
          os.makedirs(cupy_cache, mode=0o755, exist_ok=True)
          try:
            os.chmod(cupy_cache, 0o755)
          except OSError:
            pass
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
      if ('NUMBA_CACHE_DIR' not in os.environ):
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        pycache_dir = os.path.join(pkg_dir, '__pycache__')
        target_check = _first_existing_dir(pycache_dir, pkg_dir)
        if (not _dir_is_writable(target_check)):
          nb_cache = os.path.join(tempfile.gettempdir(), 'pegamoid_numba_{0}'.format(os.getuid() if hasattr(os, 'getuid') else 'cache'))
          os.makedirs(nb_cache, mode=0o755, exist_ok=True)
          try:
            os.chmod(nb_cache, 0o755)
          except OSError:
            pass
          os.environ['NUMBA_CACHE_DIR'] = nb_cache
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

def _ao_nb_eval_ao_slice(
  x, y, z, p0_slice, p1_slice, der, center_active, cl_active, bf_out_map,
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
  g_buf = np.empty(BLOCK, dtype=np.float64)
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
          if (not cl_active[cl]):
            continue
          ns = cl_sh_end[cl] - cl_sh_start[cl]
          for ia in range(cl_ang_start[cl], cl_ang_end[cl]):
            for s in range(ns):
              bf_raw = ang_sh_bf[ia, s]
              if (bf_raw >= 0):
                out_i = bf_out_map[bf_raw]
                if (out_i >= 0):
                  out_ao[:, out_i, p0:p1] = 0.0
        continue

      max_lc = 0
      for cl in range(cl0, cl1):
        if (cl_active[cl] and r2_min <= cl_rcut2[cl] and cl_l[cl] > max_lc):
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
        if (not cl_active[cl]):
          continue
        sh0 = cl_sh_start[cl]
        sh1 = cl_sh_end[cl]
        ns = sh1 - sh0
        a0_idx = cl_ang_start[cl]
        a1_idx = cl_ang_end[cl]

        if (r2_min > cl_rcut2[cl]):
          for ia in range(a0_idx, a1_idx):
            for s in range(ns):
              bf_raw = ang_sh_bf[ia, s]
              if (bf_raw >= 0):
                out_i = bf_out_map[bf_raw]
                if (out_i >= 0):
                  out_ao[:, out_i, p0:p1] = 0.0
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
          for p in range(blen):
            g_buf[p] = math.exp(-ek * r2[p])
          if (der == 0):
            for s in range(ns):
              c0 = sh_c0[sh_c_start[sh0 + s] + kp]
              if (c0 != 0.0):
                for p in range(blen):
                  rad0[s, p] += c0 * g_buf[p]
          elif (der == 1):
            for s in range(ns):
              cs_idx = sh_c_start[sh0 + s] + kp
              c0 = sh_c0[cs_idx]
              c1 = sh_c1[cs_idx]
              if ((c0 != 0.0) or (c1 != 0.0)):
                for p in range(blen):
                  gv = g_buf[p]
                  rad0[s, p] += c0 * gv
                  rad1[s, p] += c1 * gv
          else:
            for s in range(ns):
              cs_idx = sh_c_start[sh0 + s] + kp
              c0 = sh_c0[cs_idx]
              c1 = sh_c1[cs_idx]
              c2 = sh_c2[cs_idx]
              if ((c0 != 0.0) or (c1 != 0.0) or (c2 != 0.0)):
                for p in range(blen):
                  gv = g_buf[p]
                  rad0[s, p] += c0 * gv
                  rad1[s, p] += c1 * gv
                  rad2[s, p] += c2 * gv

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
            bf_raw = ang_sh_bf[ia, s]
            if (bf_raw >= 0 and bf_out_map[bf_raw] >= 0):
              any_ia = True
              break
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
            bf_raw = ang_sh_bf[ia, s]
            if (bf_raw < 0):
              continue
            bf = bf_out_map[bf_raw]
            if (bf >= 0):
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


def _ao_nb_scatter_compact_ao(loc_ao, nz_idx, p0, out_ao):
  ncomp = loc_ao.shape[0]
  nnz = loc_ao.shape[1]
  blen = loc_ao.shape[2]
  for c in range(ncomp):
    for k in range(nnz):
      bf = nz_idx[k]
      for p in range(blen):
        out_ao[c, bf, p0 + p] = loc_ao[c, k, p]


def _ao_nb_contract_mo_slice(coeffs_2d, nz_idx, ao_0, p0, p1, out_mos):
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


def _ao_nb_contract_qtaim_slice(ao_sub, s0, s1, out_off, coeffs_nz, occups, need_hess, rho_out, grad_out, hess_out, g_out):
  nmo = coeffs_nz.shape[0]
  nnz = coeffs_nz.shape[1]
  for p in range(s0, s1):
    op = out_off + (p - s0)
    r_acc = 0.0
    gx_acc = 0.0
    gy_acc = 0.0
    gz_acc = 0.0
    if need_hess:
      hxx_acc = 0.0
      hxy_acc = 0.0
      hxz_acc = 0.0
      hyy_acc = 0.0
      hyz_acc = 0.0
      hzz_acc = 0.0
      gk_acc = 0.0
      for imo in range(nmo):
        m0 = 0.0
        mx = 0.0
        my = 0.0
        mz = 0.0
        mxx = 0.0
        mxy = 0.0
        mxz = 0.0
        myy = 0.0
        myz = 0.0
        mzz = 0.0
        for k in range(nnz):
          cv = coeffs_nz[imo, k]
          if (cv != 0.0):
            m0 += cv * ao_sub[0, k, p]
            mx += cv * ao_sub[1, k, p]
            my += cv * ao_sub[2, k, p]
            mz += cv * ao_sub[3, k, p]
            mxx += cv * ao_sub[4, k, p]
            mxy += cv * ao_sub[5, k, p]
            mxz += cv * ao_sub[6, k, p]
            myy += cv * ao_sub[7, k, p]
            myz += cv * ao_sub[8, k, p]
            mzz += cv * ao_sub[9, k, p]
        w = occups[imo]
        w2 = 2.0 * w
        wm0 = w2 * m0
        r_acc += w * m0 * m0
        gx_acc += wm0 * mx
        gy_acc += wm0 * my
        gz_acc += wm0 * mz
        hxx_acc += w2 * mx * mx + wm0 * mxx
        hxy_acc += w2 * mx * my + wm0 * mxy
        hxz_acc += w2 * mx * mz + wm0 * mxz
        hyy_acc += w2 * my * my + wm0 * myy
        hyz_acc += w2 * my * mz + wm0 * myz
        hzz_acc += w2 * mz * mz + wm0 * mzz
        gk_acc += 0.5 * w * (mx * mx + my * my + mz * mz)
      hess_out[op, 0, 0] = hxx_acc
      hess_out[op, 0, 1] = hxy_acc
      hess_out[op, 1, 0] = hxy_acc
      hess_out[op, 0, 2] = hxz_acc
      hess_out[op, 2, 0] = hxz_acc
      hess_out[op, 1, 1] = hyy_acc
      hess_out[op, 1, 2] = hyz_acc
      hess_out[op, 2, 1] = hyz_acc
      hess_out[op, 2, 2] = hzz_acc
      g_out[op] = gk_acc
    else:
      for imo in range(nmo):
        m0 = 0.0
        mx = 0.0
        my = 0.0
        mz = 0.0
        for k in range(nnz):
          cv = coeffs_nz[imo, k]
          if (cv != 0.0):
            m0 += cv * ao_sub[0, k, p]
            mx += cv * ao_sub[1, k, p]
            my += cv * ao_sub[2, k, p]
            mz += cv * ao_sub[3, k, p]
        w = occups[imo]
        wm0 = 2.0 * w * m0
        r_acc += w * m0 * m0
        gx_acc += wm0 * mx
        gy_acc += wm0 * my
        gz_acc += wm0 * mz
    rho_out[op] = r_acc
    grad_out[op, 0] = gx_acc
    grad_out[op, 1] = gy_acc
    grad_out[op, 2] = gz_acc


def _ao_nb_eval_rho_grad_pt(
  px, py, pz, center_active, cl_active, compact_bf_map,
  centers_xyz, center_cl_start, center_cl_end, center_rcut2,
  cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
  prim_exp, prim_rcut2,
  sh_p, sh_c_start, sh_c0, sh_c1,
  ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
  ang_sh_bf, coeffs_nz, occups,
  xp, yp, zp, rad0, rad1, ao0, aox, aoy, aoz, hit_bfs
):
  nc = centers_xyz.shape[0]
  n_hit = 0
  for ic in range(nc):
    if (not center_active[ic]):
      continue
    vx = px - centers_xyz[ic, 0]
    vy = py - centers_xyz[ic, 1]
    vz = pz - centers_xyz[ic, 2]
    vr2 = vx * vx + vy * vy + vz * vz
    if (vr2 > center_rcut2[ic]):
      continue
    cl0 = center_cl_start[ic]
    cl1 = center_cl_end[ic]
    max_lc = 0
    any_cl = False
    for cl in range(cl0, cl1):
      if (cl_active[cl] and (vr2 <= cl_rcut2[cl])):
        any_cl = True
        if (cl_l[cl] > max_lc):
          max_lc = cl_l[cl]
    if (not any_cl):
      continue
    if (max_lc >= 1):
      xp[1] = vx
      yp[1] = vy
      zp[1] = vz
      for k in range(2, max_lc + 1):
        xp[k] = xp[k - 1] * vx
        yp[k] = yp[k - 1] * vy
        zp[k] = zp[k - 1] * vz

    for cl in range(cl0, cl1):
      if ((not cl_active[cl]) or (vr2 > cl_rcut2[cl])):
        continue
      sh0 = cl_sh_start[cl]
      sh1 = cl_sh_end[cl]
      ns = sh1 - sh0
      pr0 = cl_prim_start[cl]
      pr1 = cl_prim_end[cl]
      nprim = pr1 - pr0
      for s in range(ns):
        rad0[s] = 0.0
        rad1[s] = 0.0
      for kp in range(nprim):
        gp_idx = pr0 + kp
        if (vr2 > prim_rcut2[gp_idx]):
          continue
        gv = math.exp(-prim_exp[gp_idx] * vr2)
        for s in range(ns):
          cs_idx = sh_c_start[sh0 + s] + kp
          c0 = sh_c0[cs_idx]
          c1 = sh_c1[cs_idx]
          if ((c0 != 0.0) or (c1 != 0.0)):
            rad0[s] += c0 * gv
            rad1[s] += c1 * gv
      for s in range(ns):
        p_pow = sh_p[sh0 + s]
        if (p_pow > 0):
          prad = 1.0
          for _ in range(p_pow):
            prad *= vr2
          prad1 = float(p_pow)
          for _ in range(p_pow - 1):
            prad1 *= vr2
          r0v = rad0[s]
          rad1[s] = prad1 * r0v + prad * rad1[s]
          rad0[s] = prad * r0v
        rad1[s] *= 2.0

      a0_idx = cl_ang_start[cl]
      a1_idx = cl_ang_end[cl]
      for ia in range(a0_idx, a1_idx):
        any_ia = False
        for s in range(ns):
          bf_raw = ang_sh_bf[ia, s]
          if ((bf_raw >= 0) and (compact_bf_map[bf_raw] >= 0)):
            any_ia = True
            break
        if (not any_ia):
          continue
        a0v = 0.0
        adxv = 0.0
        adyv = 0.0
        adzv = 0.0
        for t in range(ang_t_start[ia], ang_t_end[ia]):
          tc = term_c[t]
          lx = term_lx[t]
          ly = term_ly[t]
          lz = term_lz[t]
          yz = yp[ly] * zp[lz]
          a0v += (tc * xp[lx]) * yz
          if (lx > 0):
            adxv += (tc * lx * xp[lx - 1]) * yz
          if (ly > 0):
            adyv += (tc * ly * xp[lx]) * (yp[ly - 1] * zp[lz])
          if (lz > 0):
            adzv += (tc * lz * xp[lx]) * (yp[ly] * zp[lz - 1])
        for s in range(ns):
          bf_raw = ang_sh_bf[ia, s]
          if (bf_raw < 0):
            continue
          bf = compact_bf_map[bf_raw]
          if (bf >= 0):
            r0v = rad0[s]
            ar1v = a0v * rad1[s]
            ao0[bf] = a0v * r0v
            aox[bf] = adxv * r0v + vx * ar1v
            aoy[bf] = adyv * r0v + vy * ar1v
            aoz[bf] = adzv * r0v + vz * ar1v
            hit_bfs[n_hit] = bf
            n_hit += 1

  if (n_hit == 0):
    return (0.0, 0.0, 0.0, 0.0)

  nmo = coeffs_nz.shape[0]
  nnz = coeffs_nz.shape[1]
  rho = 0.0
  gx = 0.0
  gy = 0.0
  gz = 0.0
  if (n_hit == nnz):
    for imo in range(nmo):
      m0 = 0.0
      mx = 0.0
      my = 0.0
      mz = 0.0
      for bf in range(nnz):
        cv = coeffs_nz[imo, bf]
        m0 += cv * ao0[bf]
        mx += cv * aox[bf]
        my += cv * aoy[bf]
        mz += cv * aoz[bf]
      w = occups[imo]
      wm0 = 2.0 * w * m0
      rho += w * m0 * m0
      gx += wm0 * mx
      gy += wm0 * my
      gz += wm0 * mz
  else:
    for imo in range(nmo):
      m0 = 0.0
      mx = 0.0
      my = 0.0
      mz = 0.0
      for h in range(n_hit):
        bf = hit_bfs[h]
        cv = coeffs_nz[imo, bf]
        m0 += cv * ao0[bf]
        mx += cv * aox[bf]
        my += cv * aoy[bf]
        mz += cv * aoz[bf]
      w = occups[imo]
      wm0 = 2.0 * w * m0
      rho += w * m0 * m0
      gx += wm0 * mx
      gy += wm0 * my
      gz += wm0 * mz
  return (rho, gx, gy, gz)


def _ao_nb_clip_seg_box_pt(p0x, p0y, p0z, p1x, p1y, p1z, box_r0, box_J, bnx, bny, bnz, pbc_x, pbc_y, pbc_z):
  d0x, d0y, d0z = p0x - box_r0[0], p0y - box_r0[1], p0z - box_r0[2]
  d1x, d1y, d1z = p1x - box_r0[0], p1y - box_r0[1], p1z - box_r0[2]
  u0x = box_J[0, 0] * d0x + box_J[0, 1] * d0y + box_J[0, 2] * d0z
  u0y = box_J[1, 0] * d0x + box_J[1, 1] * d0y + box_J[1, 2] * d0z
  u0z = box_J[2, 0] * d0x + box_J[2, 1] * d0y + box_J[2, 2] * d0z
  u1x = box_J[0, 0] * d1x + box_J[0, 1] * d1y + box_J[0, 2] * d1z
  u1y = box_J[1, 0] * d1x + box_J[1, 1] * d1y + box_J[1, 2] * d1z
  u1z = box_J[2, 0] * d1x + box_J[2, 1] * d1y + box_J[2, 2] * d1z
  t_hit = 1.0
  if (not pbc_x):
    du = u1x - u0x
    hi = float(bnx - 1)
    if (u1x < 0.0) and (abs(du) > 1e-15):
      t_d = -u0x / du
      if (0.0 <= t_d < t_hit):
        t_hit = t_d
    elif (u1x > hi) and (abs(du) > 1e-15):
      t_d = (hi - u0x) / du
      if (0.0 <= t_d < t_hit):
        t_hit = t_d
  if (not pbc_y):
    du = u1y - u0y
    hi = float(bny - 1)
    if (u1y < 0.0) and (abs(du) > 1e-15):
      t_d = -u0y / du
      if (0.0 <= t_d < t_hit):
        t_hit = t_d
    elif (u1y > hi) and (abs(du) > 1e-15):
      t_d = (hi - u0y) / du
      if (0.0 <= t_d < t_hit):
        t_hit = t_d
  if (not pbc_z):
    du = u1z - u0z
    hi = float(bnz - 1)
    if (u1z < 0.0) and (abs(du) > 1e-15):
      t_d = -u0z / du
      if (0.0 <= t_d < t_hit):
        t_hit = t_d
    elif (u1z > hi) and (abs(du) > 1e-15):
      t_d = (hi - u0z) / du
      if (0.0 <= t_d < t_hit):
        t_hit = t_d
  return (
    p0x + t_hit * (p1x - p0x),
    p0y + t_hit * (p1y - p0y),
    p0z + t_hit * (p1z - p0z),
  )


def _ao_nb_trace_downhill_slice(
  starts, dirs_init, s0, s1,
  center_active, cl_active, compact_bf_map,
  centers_xyz, center_cl_start, center_cl_end, center_rcut2,
  cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
  prim_exp, prim_rcut2,
  sh_p, sh_c_start, sh_c0, sh_c1,
  ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
  ang_sh_bf, max_l, max_shells, coeffs_nz, occups,
  check_box, box_r0, box_J, bnx, bny, bnz, bpbc_x, bpbc_y, bpbc_z,
  check_iso, rho_bound, has_targets, stop_targets,
  max_steps, ds_base, has_max_d2, max_d2_arr,
  pts_buf, lens_out, hit_out
):
  nnz = coeffs_nz.shape[1]
  xp = np.empty(max_l + 1, dtype=np.float64)
  yp = np.empty(max_l + 1, dtype=np.float64)
  zp = np.empty(max_l + 1, dtype=np.float64)
  xp[0] = 1.0
  yp[0] = 1.0
  zp[0] = 1.0
  rad0 = np.empty(max(1, max_shells), dtype=np.float64)
  rad1 = np.empty(max(1, max_shells), dtype=np.float64)
  ao0 = np.empty(nnz, dtype=np.float64)
  aox = np.empty(nnz, dtype=np.float64)
  aoy = np.empty(nnz, dtype=np.float64)
  aoz = np.empty(nnz, dtype=np.float64)
  hit_bfs = np.empty(nnz, dtype=np.int32)

  n_tgt = stop_targets.shape[0]
  ds_thr = max(0.065, ds_base / 0.30) + 1.0e-6
  hi_bx = float(bnx - 1)
  hi_by = float(bny - 1)
  hi_bz = float(bnz - 1)
  close_d2 = 0.018 * 0.018
  turn_d2 = 0.065 * 0.065

  for idx in range(s0, s1):
    loc = idx - s0
    cx, cy, cz = starts[idx, 0], starts[idx, 1], starts[idx, 2]
    pdx, pdy, pdz = dirs_init[idx, 0], dirs_init[idx, 1], dirs_init[idx, 2]
    pts_buf[loc, 0, 0] = cx
    pts_buf[loc, 0, 1] = cy
    pts_buf[loc, 0, 2] = cz
    plen = 1
    hit_out[loc] = -1

    rho_cur, gxc, gyc, gzc = _ao_nb_eval_rho_grad_pt(
      cx, cy, cz, center_active, cl_active, compact_bf_map,
      centers_xyz, center_cl_start, center_cl_end, center_rcut2,
      cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
      prim_exp, prim_rcut2, sh_p, sh_c_start, sh_c0, sh_c1,
      ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
      ang_sh_bf, coeffs_nz, occups, xp, yp, zp, rad0, rad1, ao0, aox, aoy, aoz, hit_bfs
    )
    if check_iso and (not (rho_cur > rho_bound)):
      lens_out[loc] = 1
      continue
    if check_box:
      dbx, dby, dbz = cx - box_r0[0], cy - box_r0[1], cz - box_r0[2]
      u0x = box_J[0, 0] * dbx + box_J[0, 1] * dby + box_J[0, 2] * dbz
      u0y = box_J[1, 0] * dbx + box_J[1, 1] * dby + box_J[1, 2] * dbz
      u0z = box_J[2, 0] * dbx + box_J[2, 1] * dby + box_J[2, 2] * dbz
      if ((not bpbc_x) and ((u0x < 0.0) or (u0x > hi_bx))) or \
         ((not bpbc_y) and ((u0y < 0.0) or (u0y > hi_by))) or \
         ((not bpbc_z) and ((u0z < 0.0) or (u0z > hi_bz))):
        lens_out[loc] = 1
        continue

    min_dst = 1.0e30
    lb_dst = 1.0e30
    if has_targets:
      min_d2 = 1.0e30
      for t in range(n_tgt):
        tdx = cx - stop_targets[t, 0]
        tdy = cy - stop_targets[t, 1]
        tdz = cz - stop_targets[t, 2]
        d2 = tdx * tdx + tdy * tdy + tdz * tdz
        if (d2 < min_d2):
          min_d2 = d2
      min_dst = math.sqrt(min_d2)
      lb_dst = min_dst

    for _ in range(max_steps):
      ds = min(ds_base, max(0.005, 0.30 * min_dst)) if (has_targets and (lb_dst <= ds_thr)) else ds_base
      n1 = max(math.sqrt(gxc * gxc + gyc * gyc + gzc * gzc), 1.0e-30)
      k1x, k1y, k1z = -gxc / n1, -gyc / n1, -gzc / n1
      hds = 0.5 * ds

      _, gx2, gy2, gz2 = _ao_nb_eval_rho_grad_pt(
        cx + hds * k1x, cy + hds * k1y, cz + hds * k1z,
        center_active, cl_active, compact_bf_map,
        centers_xyz, center_cl_start, center_cl_end, center_rcut2,
        cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
        prim_exp, prim_rcut2, sh_p, sh_c_start, sh_c0, sh_c1,
        ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
        ang_sh_bf, coeffs_nz, occups, xp, yp, zp, rad0, rad1, ao0, aox, aoy, aoz, hit_bfs
      )
      n2 = max(math.sqrt(gx2 * gx2 + gy2 * gy2 + gz2 * gz2), 1.0e-30)
      k2x, k2y, k2z = -gx2 / n2, -gy2 / n2, -gz2 / n2

      _, gx3, gy3, gz3 = _ao_nb_eval_rho_grad_pt(
        cx + hds * k2x, cy + hds * k2y, cz + hds * k2z,
        center_active, cl_active, compact_bf_map,
        centers_xyz, center_cl_start, center_cl_end, center_rcut2,
        cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
        prim_exp, prim_rcut2, sh_p, sh_c_start, sh_c0, sh_c1,
        ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
        ang_sh_bf, coeffs_nz, occups, xp, yp, zp, rad0, rad1, ao0, aox, aoy, aoz, hit_bfs
      )
      n3 = max(math.sqrt(gx3 * gx3 + gy3 * gy3 + gz3 * gz3), 1.0e-30)
      k3x, k3y, k3z = -gx3 / n3, -gy3 / n3, -gz3 / n3

      _, gx4, gy4, gz4 = _ao_nb_eval_rho_grad_pt(
        cx + ds * k3x, cy + ds * k3y, cz + ds * k3z,
        center_active, cl_active, compact_bf_map,
        centers_xyz, center_cl_start, center_cl_end, center_rcut2,
        cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
        prim_exp, prim_rcut2, sh_p, sh_c_start, sh_c0, sh_c1,
        ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
        ang_sh_bf, coeffs_nz, occups, xp, yp, zp, rad0, rad1, ao0, aox, aoy, aoz, hit_bfs
      )
      n4 = max(math.sqrt(gx4 * gx4 + gy4 * gy4 + gz4 * gz4), 1.0e-30)
      k4x, k4y, k4z = -gx4 / n4, -gy4 / n4, -gz4 / n4

      ds6 = ds / 6.0
      nx_p = cx + ds6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
      ny_p = cy + ds6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
      nz_p = cz + ds6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)

      rho_nxt, gx_nxt, gy_nxt, gz_nxt = _ao_nb_eval_rho_grad_pt(
        nx_p, ny_p, nz_p, center_active, cl_active, compact_bf_map,
        centers_xyz, center_cl_start, center_cl_end, center_rcut2,
        cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
        prim_exp, prim_rcut2, sh_p, sh_c_start, sh_c0, sh_c1,
        ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
        ang_sh_bf, coeffs_nz, occups, xp, yp, zp, rad0, rad1, ao0, aox, aoy, aoz, hit_bfs
      )
      gn_nxt = math.sqrt(gx_nxt * gx_nxt + gy_nxt * gy_nxt + gz_nxt * gz_nxt)
      dn_nxt = max(gn_nxt, 1.0e-30)
      ndx, ndy, ndz = -gx_nxt / dn_nxt, -gy_nxt / dn_nxt, -gz_nxt / dn_nxt

      if check_box:
        dbx, dby, dbz = nx_p - box_r0[0], ny_p - box_r0[1], nz_p - box_r0[2]
        u1x = box_J[0, 0] * dbx + box_J[0, 1] * dby + box_J[0, 2] * dbz
        u1y = box_J[1, 0] * dbx + box_J[1, 1] * dby + box_J[1, 2] * dbz
        u1z = box_J[2, 0] * dbx + box_J[2, 1] * dby + box_J[2, 2] * dbz
        if ((not bpbc_x) and ((u1x < 0.0) or (u1x > hi_bx))) or \
           ((not bpbc_y) and ((u1y < 0.0) or (u1y > hi_by))) or \
           ((not bpbc_z) and ((u1z < 0.0) or (u1z > hi_bz))):
          pcx, pcy, pcz = _ao_nb_clip_seg_box_pt(
            cx, cy, cz, nx_p, ny_p, nz_p, box_r0, box_J, bnx, bny, bnz, bpbc_x, bpbc_y, bpbc_z
          )
          if check_iso:
            r_clip, _, _, _ = _ao_nb_eval_rho_grad_pt(
              pcx, pcy, pcz, center_active, cl_active, compact_bf_map,
              centers_xyz, center_cl_start, center_cl_end, center_rcut2,
              cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
              prim_exp, prim_rcut2, sh_p, sh_c_start, sh_c0, sh_c1,
              ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
              ang_sh_bf, coeffs_nz, occups, xp, yp, zp, rad0, rad1, ao0, aox, aoy, aoz, hit_bfs
            )
            if (r_clip <= rho_bound) and (rho_cur > r_clip):
              t_iso = min(1.0, max(0.0, (rho_cur - rho_bound) / max(1.0e-30, rho_cur - r_clip)))
              pcx = cx + t_iso * (pcx - cx)
              pcy = cy + t_iso * (pcy - cy)
              pcz = cz + t_iso * (pcz - cz)
          pts_buf[loc, plen, 0] = pcx
          pts_buf[loc, plen, 1] = pcy
          pts_buf[loc, plen, 2] = pcz
          plen += 1
          break

      if check_iso and (rho_nxt <= rho_bound):
        t_iso = min(1.0, max(0.0, (rho_cur - rho_bound) / max(1.0e-30, rho_cur - rho_nxt)))
        pmx = cx + t_iso * (nx_p - cx)
        pmy = cy + t_iso * (ny_p - cy)
        pmz = cz + t_iso * (nz_p - cz)
        r_mid, _, _, _ = _ao_nb_eval_rho_grad_pt(
          pmx, pmy, pmz, center_active, cl_active, compact_bf_map,
          centers_xyz, center_cl_start, center_cl_end, center_rcut2,
          cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
          prim_exp, prim_rcut2, sh_p, sh_c_start, sh_c0, sh_c1,
          ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
          ang_sh_bf, coeffs_nz, occups, xp, yp, zp, rad0, rad1, ao0, aox, aoy, aoz, hit_bfs
        )
        if (r_mid > rho_bound) and (r_mid > rho_nxt):
          t2 = min(1.0, max(0.0, (r_mid - rho_bound) / max(1.0e-30, r_mid - rho_nxt)))
          pex = pmx + t2 * (nx_p - pmx)
          pey = pmy + t2 * (ny_p - pmy)
          pez = pmz + t2 * (nz_p - pmz)
        elif (r_mid < rho_bound) and (rho_cur > r_mid):
          t2 = min(1.0, max(0.0, (rho_cur - rho_bound) / max(1.0e-30, rho_cur - r_mid)))
          pex = cx + t2 * (pmx - cx)
          pey = cy + t2 * (pmy - cy)
          pez = cz + t2 * (pmz - cz)
        else:
          pex, pey, pez = pmx, pmy, pmz
        pts_buf[loc, plen, 0] = pex
        pts_buf[loc, plen, 1] = pey
        pts_buf[loc, plen, 2] = pez
        plen += 1
        break

      if has_targets:
        step_dx, step_dy, step_dz = nx_p - cx, ny_p - cy, nz_p - cz
        lb_nxt = lb_dst - math.sqrt(step_dx * step_dx + step_dy * step_dy + step_dz * step_dz)
        if (lb_nxt > ds_thr):
          lb_dst = lb_nxt
        else:
          best_t = 0
          best_d2 = 1.0e30
          for t in range(n_tgt):
            tdx = nx_p - stop_targets[t, 0]
            tdy = ny_p - stop_targets[t, 1]
            tdz = nz_p - stop_targets[t, 2]
            d2 = tdx * tdx + tdy * tdy + tdz * tdz
            if (d2 < best_d2):
              best_d2 = d2
              best_t = t
          if (best_d2 < close_d2):
            if (best_d2 > 1.0e-8):
              pts_buf[loc, plen, 0] = nx_p
              pts_buf[loc, plen, 1] = ny_p
              pts_buf[loc, plen, 2] = nz_p
              plen += 1
            pts_buf[loc, plen, 0] = stop_targets[best_t, 0]
            pts_buf[loc, plen, 1] = stop_targets[best_t, 1]
            pts_buf[loc, plen, 2] = stop_targets[best_t, 2]
            plen += 1
            hit_out[loc] = best_t
            break
          if (best_d2 < turn_d2):
            if ((pdx * ndx + pdy * ndy + pdz * ndz) < 0.0):
              pts_buf[loc, plen, 0] = stop_targets[best_t, 0]
              pts_buf[loc, plen, 1] = stop_targets[best_t, 1]
              pts_buf[loc, plen, 2] = stop_targets[best_t, 2]
              plen += 1
              hit_out[loc] = best_t
              break
          min_dst = math.sqrt(best_d2)
          lb_dst = min_dst

      pts_buf[loc, plen, 0] = nx_p
      pts_buf[loc, plen, 1] = ny_p
      pts_buf[loc, plen, 2] = nz_p
      plen += 1

      if (gn_nxt < 1.0e-11) or (rho_nxt < 1.0e-9):
        break
      if has_max_d2:
        ddx, ddy, ddz = nx_p - starts[idx, 0], ny_p - starts[idx, 1], nz_p - starts[idx, 2]
        if ((ddx * ddx + ddy * ddy + ddz * ddz) >= max_d2_arr[idx]):
          break

      cx, cy, cz = nx_p, ny_p, nz_p
      pdx, pdy, pdz = ndx, ndy, ndz
      rho_cur = rho_nxt
      gxc, gyc, gzc = gx_nxt, gy_nxt, gz_nxt

    lens_out[loc] = plen


def _ao_nb_trace_attractors_slice(
  pts_in, s0, s1,
  center_active, cl_active, compact_bf_map,
  centers_xyz, center_cl_start, center_cl_end, center_rcut2,
  cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
  prim_exp, prim_rcut2,
  sh_p, sh_c_start, sh_c0, sh_c1,
  ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
  ang_sh_bf, max_l, max_shells, coeffs_nz, occups,
  att_xyz, att_global_ids, r_trap2, r_core, max_steps, hybrid_mode, pts_end, out_res
):
  nnz = coeffs_nz.shape[1]
  xp = np.empty(max_l + 1, dtype=np.float64)
  yp = np.empty(max_l + 1, dtype=np.float64)
  zp = np.empty(max_l + 1, dtype=np.float64)
  xp[0] = 1.0
  yp[0] = 1.0
  zp[0] = 1.0
  rad0 = np.empty(max(1, max_shells), dtype=np.float64)
  rad1 = np.empty(max(1, max_shells), dtype=np.float64)
  ao0 = np.empty(nnz, dtype=np.float64)
  aox = np.empty(nnz, dtype=np.float64)
  aoy = np.empty(nnz, dtype=np.float64)
  aoz = np.empty(nnz, dtype=np.float64)
  hit_bfs = np.empty(nnz, dtype=np.int32)

  n_att = att_global_ids.shape[0]
  for pi in range(s0, s1):
    x, y, z = pts_in[pi, 0], pts_in[pi, 1], pts_in[pi, 2]
    assigned = -1
    for step_i in range(max_steps):
      bl = 0
      md2 = 1.0e30
      for a in range(n_att):
        dx, dy, dz = x - att_xyz[a, 0], y - att_xyz[a, 1], z - att_xyz[a, 2]
        d2 = dx * dx + dy * dy + dz * dz
        if (d2 < md2):
          md2 = d2
          bl = a
      if (md2 <= r_trap2[bl]):
        assigned = att_global_ids[bl]
        break

      md = math.sqrt(md2)
      if hybrid_mode:
        if (step_i < 8):
          ds_cap = 0.055
        elif (step_i < 22):
          ds_cap = 0.140
        else:
          ds_cap = 0.240
        ds = min(ds_cap, max(0.022, 0.35 * md))
      else:
        if (step_i < 10):
          ds_cap = 0.036
        elif (step_i < 22):
          ds_cap = 0.080
        elif (step_i < 44):
          ds_cap = 0.145
        else:
          ds_cap = 0.200
        ds = min(ds_cap, max(0.018, 0.32 * md))

      _, g1x, g1y, g1z = _ao_nb_eval_rho_grad_pt(
        x, y, z, center_active, cl_active, compact_bf_map,
        centers_xyz, center_cl_start, center_cl_end, center_rcut2,
        cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
        prim_exp, prim_rcut2, sh_p, sh_c_start, sh_c0, sh_c1,
        ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
        ang_sh_bf, coeffs_nz, occups, xp, yp, zp, rad0, rad1, ao0, aox, aoy, aoz, hit_bfs
      )
      gn1 = math.sqrt(g1x * g1x + g1y * g1y + g1z * g1z)
      if (not hybrid_mode) and (gn1 < 1.0e-8):
        assigned = att_global_ids[bl]
        break
      dn1 = max(gn1, 1.0e-30)
      u1x, u1y, u1z = g1x / dn1, g1y / dn1, g1z / dn1

      if (not hybrid_mode) and (step_i >= 6) and (md <= r_core[bl]):
        tnx, tny, tnz = att_xyz[bl, 0] - x, att_xyz[bl, 1] - y, att_xyz[bl, 2] - z
        rcos = (u1x * tnx + u1y * tny + u1z * tnz) / max(md, 1.0e-30)
        if (rcos >= 0.92):
          assigned = att_global_ids[bl]
          break

      if (not hybrid_mode) or (step_i < 26):
        hds = 0.5 * ds
        _, g2x, g2y, g2z = _ao_nb_eval_rho_grad_pt(
          x + hds * u1x, y + hds * u1y, z + hds * u1z,
          center_active, cl_active, compact_bf_map,
          centers_xyz, center_cl_start, center_cl_end, center_rcut2,
          cl_l, cl_rcut2, cl_prim_start, cl_prim_end, cl_sh_start, cl_sh_end, cl_ang_start, cl_ang_end,
          prim_exp, prim_rcut2, sh_p, sh_c_start, sh_c0, sh_c1,
          ang_t_start, ang_t_end, term_c, term_lx, term_ly, term_lz,
          ang_sh_bf, coeffs_nz, occups, xp, yp, zp, rad0, rad1, ao0, aox, aoy, aoz, hit_bfs
        )
        gn2 = max(math.sqrt(g2x * g2x + g2y * g2y + g2z * g2z), 1.0e-30)
        x += ds * (g2x / gn2)
        y += ds * (g2y / gn2)
        z += ds * (g2z / gn2)
      else:
        x += ds * u1x
        y += ds * u1y
        z += ds * u1z

    if (assigned < 0):
      if hybrid_mode:
        pts_end[pi, 0] = x
        pts_end[pi, 1] = y
        pts_end[pi, 2] = z
      else:
        bl = 0
        md2 = 1.0e30
        for a in range(n_att):
          dx, dy, dz = x - att_xyz[a, 0], y - att_xyz[a, 1], z - att_xyz[a, 2]
          d2 = dx * dx + dy * dy + dz * dz
          if (d2 < md2):
            md2 = d2
            bl = a
        assigned = att_global_ids[bl]
    out_res[pi] = assigned


def _nb_nci_iri_slice(rho, gn, p0, p1, rdg_c, sent, has_cut, cut_val, iri_a, want_nci, want_iri, want_raw, nci_out, iri_out, raw_out):
  four_thirds = 4.0 / 3.0
  for p in range(p0, p1):
    r = rho[p]
    if (r <= 1.0e-12):
      if want_nci:
        nci_out[p] = sent
      if want_raw:
        raw_out[p] = sent
      if want_iri:
        iri_out[p] = sent
    else:
      g = gn[p]
      if (want_nci or want_raw):
        if (has_cut and (not want_raw) and (r > cut_val)):
          nci_out[p] = sent
        else:
          v_raw = rdg_c * g / (r ** four_thirds)
          if (v_raw > sent):
            v_raw = sent
          if want_raw:
            raw_out[p] = v_raw
          if want_nci:
            nci_out[p] = sent if (has_cut and (r > cut_val)) else v_raw
      if want_iri:
        v_iri = g / (r ** iri_a)
        if (v_iri > sent):
          v_iri = sent
        iri_out[p] = v_iri


def _nb_sign_lambda2_rho_packed_slice(rho, hxx, hxy, hxz, hyy, hyz, hzz, p0, p1, two_pi_3, out):
  one_third = 1.0 / 3.0
  one_sixth = 1.0 / 6.0
  for i in range(p0, p1):
    r_pos = rho[i]
    if (r_pos <= 1.0e-12):
      out[i] = 0.0
      continue
    v_xx = hxx[i]
    v_xy = hxy[i]
    v_xz = hxz[i]
    v_yy = hyy[i]
    v_yz = hyz[i]
    v_zz = hzz[i]
    p1_v = v_xy * v_xy + v_xz * v_xz + v_yz * v_yz
    q = (v_xx + v_yy + v_zz) * one_third
    dxx = v_xx - q
    dyy = v_yy - q
    dzz = v_zz - q
    p2_v = dxx * dxx + dyy * dyy + dzz * dzz + 2.0 * p1_v
    pv = math.sqrt(p2_v * one_sixth) if (p2_v > 0.0) else 0.0
    aq = abs(q)
    thr_p = 1.0e-30 * (aq if (aq > 1.0) else 1.0)
    if (pv > thr_p):
      inv_p = 1.0 / pv
      bxx = dxx * inv_p
      byy = dyy * inv_p
      bzz = dzz * inv_p
      bxy = v_xy * inv_p
      bxz = v_xz * inv_p
      byz = v_yz * inv_p
      det_b = (
        bxx * (byy * bzz - byz * byz)
        - bxy * (bxy * bzz - byz * bxz)
        + bxz * (bxy * byz - byy * bxz)
      )
      rv = 0.5 * det_b
      if (rv < -1.0):
        rv = -1.0
      elif (rv > 1.0):
        rv = 1.0
      phi = math.acos(rv) * one_third
      lam2 = q + 2.0 * pv * math.cos(phi - two_pi_3)
    else:
      lam2 = q
    if (lam2 < 0.0):
      out[i] = -r_pos
    elif (lam2 > 0.0):
      out[i] = r_pos
    else:
      out[i] = 0.0


def _get_numba_kernels():
  global _numba_kernels, _ao_nb_eval_rho_grad_pt, _ao_nb_clip_seg_box_pt
  if (_numba_kernels is not None):
    return _numba_kernels

  numba = _probe_numba()['module']
  if (numba is None):
    import numba

  def _jit_ao(fn):
    if hasattr(fn, 'signatures'):
      return fn
    try:
      return numba.njit(nogil=True, fastmath=False, cache=True)(fn)
    except Exception:
      return numba.njit(nogil=True, fastmath=False, cache=False)(fn)

  _ao_nb_eval_rho_grad_pt = _jit_ao(_ao_nb_eval_rho_grad_pt)
  _ao_nb_clip_seg_box_pt = _jit_ao(_ao_nb_clip_seg_box_pt)

  _numba_kernels = {
    'eval_ao_slice': _jit_ao(_ao_nb_eval_ao_slice),
    'scatter_compact_ao': _jit_ao(_ao_nb_scatter_compact_ao),
    'contract_mo_slice': _jit_ao(_ao_nb_contract_mo_slice),
    'contract_qtaim_slice': _jit_ao(_ao_nb_contract_qtaim_slice),
    'eval_rho_grad_pt': _ao_nb_eval_rho_grad_pt,
    'trace_analytical_downhill': _jit_ao(_ao_nb_trace_downhill_slice),
    'trace_analytical_attractors': _jit_ao(_ao_nb_trace_attractors_slice),
    'nci_iri_slice': _jit_ao(_nb_nci_iri_slice),
    'sign_lambda2_rho_slice': _jit_ao(_nb_sign_lambda2_rho_packed_slice),
  }
  return _numba_kernels


def _get_ao_active_meta(cb, todo_bf):
  cache = getattr(cb, '_active_meta_cache', None)
  if (cache is None):
    cache = {}
    cb._active_meta_cache = cache
  key = todo_bf.tobytes()
  res = cache.get(key)
  if (res is None):
    nc = cb.centers_xyz.shape[0]
    ncl = len(cb.cl_groups)
    center_active = np.zeros(nc, dtype=np.bool_)
    cl_active = np.zeros(ncl, dtype=np.bool_)
    for ic in range(nc):
      cl0, cl1 = cb.center_cl_ranges[ic]
      any_c = False
      for cl_idx in range(cl0, cl1):
        if np.any(todo_bf[cb.cl_groups[cl_idx]['bf_f']]):
          cl_active[cl_idx] = True
          any_c = True
      if any_c:
        center_active[ic] = True
    nz_idx = np.flatnonzero(todo_bf).astype(np.int32)
    id_bf_map = np.full(cb.nbas, -1, dtype=np.int32)
    id_bf_map[nz_idx] = nz_idx
    compact_bf_map = np.full(cb.nbas, -1, dtype=np.int32)
    compact_bf_map[nz_idx] = np.arange(nz_idx.size, dtype=np.int32)
    res = (center_active, cl_active, nz_idx, id_bf_map, compact_bf_map)
    if (len(cache) > 16):
      cache.clear()
    cache[key] = res
  return res


def _get_center_active_mask(cb, todo_bf):
  return _get_ao_active_meta(cb, todo_bf)[0]


def _call_numba_eval_ao(cb, x_chunk, y_chunk, z_chunk, der, todo_bf, out_ao, threads, interrupt=False, compact=False):
  nk = _get_numba_kernels()
  center_active, cl_active, nz_idx, id_bf_map, compact_bf_map = _get_ao_active_meta(cb, todo_bf)
  npts = x_chunk.shape[0]
  nnz_act = int(nz_idx.size)
  if (nnz_act == 0) or (npts == 0):
    return True
  fn = nk['eval_ao_slice']
  bf_map = compact_bf_map if compact else id_bf_map
  ncomp = out_ao.shape[0]

  # Avoid DTLB/cache-set thrashing when writing many basis rows into large-stride output buffers
  use_buffered = (not compact) and (nnz_act > 32) and (out_ao.strides[1] > 32768)
  if use_buffered:
    scatter_fn = nk['scatter_compact_ao']
    w_blk = max(256, min(2048, 393216 // max(1, ncomp * nnz_act)))
    def _buf_worker(p0, p1):
      blen = p1 - p0
      loc_ao = np.empty((ncomp, nnz_act, blen), dtype=np.float64)
      fn(
        x_chunk[p0:p1], y_chunk[p0:p1], z_chunk[p0:p1], 0, blen, int(der),
        center_active, cl_active, compact_bf_map,
        cb.centers_xyz, cb.nb_center_cl_start, cb.nb_center_cl_end, cb.center_rcut2,
        cb.nb_cl_l, cb.nb_cl_rcut2, cb.nb_cl_prim_start, cb.nb_cl_prim_end,
        cb.nb_cl_sh_start, cb.nb_cl_sh_end, cb.nb_cl_ang_start, cb.nb_cl_ang_end,
        cb.nb_prim_exp, cb.nb_prim_rcut2,
        cb.nb_sh_p, cb.nb_sh_c_start, cb.nb_sh_c0, cb.nb_sh_c1, cb.nb_sh_c2,
        cb.nb_ang_cart, cb.nb_ang_t_start, cb.nb_ang_t_end,
        cb.nb_term_c, cb.nb_term_lx, cb.nb_term_ly, cb.nb_term_lz,
        cb.nb_ang_sh_bf, int(cb.max_l), int(cb.max_shells_per_cl), loc_ao
      )
      scatter_fn(loc_ao, nz_idx, p0, out_ao)
    return _run_numpy_slices(npts, threads, _buf_worker, interrupt=interrupt, blk=w_blk, use_blas=False)

  single_max = max(512, min(4096, (4096 * 128) // nnz_act))
  if (npts <= single_max) or (threads <= 1):
    if interrupt:
      return False
    fn(
      x_chunk, y_chunk, z_chunk, 0, npts, int(der), center_active, cl_active, bf_map,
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
      x_chunk, y_chunk, z_chunk, p0, p1, int(der), center_active, cl_active, bf_map,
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


def trace_analytical_downhill_rays_numba(
  orb, active_bf, coeffs_nz, occups, starts_c, dirs_c,
  check_box, box_r0_c, box_J_c, bnx, bny, bnz, bpbc_x, bpbc_y, bpbc_z,
  check_iso, rb_f, has_targets, stop_c, msteps_i, ds_f, has_md2, md2_c,
  interrupt_fn=None
):
  if (_config['backend'] == 'numpy') or (not _probe_numba()['available']):
    return None
  nk = _get_numba_kernels()
  nb_ray_fn = nk['trace_analytical_downhill']
  cb = get_compiled_basis(orb)
  center_active, cl_active, _, _, compact_bf_map = _get_ao_active_meta(cb, active_bf)
  n = starts_c.shape[0]
  out_paths = [starts_c[i:i + 1].copy() for i in range(n)]
  hit_target = np.full(n, -1, dtype=np.int32)
  if (n == 0):
    return (out_paths, hit_target)

  def _run_ray_slice(s0, s1):
    if (interrupt_fn is not None) and interrupt_fn():
      return
    cnt_s = s1 - s0
    pts_buf = np.empty((cnt_s, msteps_i + 2, 3), dtype=np.float64)
    lens_loc = np.empty(cnt_s, dtype=np.int32)
    hits_loc = np.full(cnt_s, -1, dtype=np.int32)
    nb_ray_fn(
      starts_c, dirs_c, int(s0), int(s1),
      center_active, cl_active, compact_bf_map,
      cb.centers_xyz, cb.nb_center_cl_start, cb.nb_center_cl_end, cb.center_rcut2,
      cb.nb_cl_l, cb.nb_cl_rcut2, cb.nb_cl_prim_start, cb.nb_cl_prim_end,
      cb.nb_cl_sh_start, cb.nb_cl_sh_end, cb.nb_cl_ang_start, cb.nb_cl_ang_end,
      cb.nb_prim_exp, cb.nb_prim_rcut2,
      cb.nb_sh_p, cb.nb_sh_c_start, cb.nb_sh_c0, cb.nb_sh_c1,
      cb.nb_ang_t_start, cb.nb_ang_t_end,
      cb.nb_term_c, cb.nb_term_lx, cb.nb_term_ly, cb.nb_term_lz,
      cb.nb_ang_sh_bf, int(cb.max_l), int(cb.max_shells_per_cl), coeffs_nz, occups,
      bool(check_box), box_r0_c, box_J_c, int(bnx), int(bny), int(bnz), bool(bpbc_x), bool(bpbc_y), bool(bpbc_z),
      bool(check_iso), float(rb_f), bool(has_targets), stop_c,
      int(msteps_i), float(ds_f), bool(has_md2), md2_c,
      pts_buf, lens_loc, hits_loc
    )
    for loc in range(cnt_s):
      out_paths[s0 + loc] = pts_buf[loc, :int(lens_loc[loc])].copy()
    hit_target[s0:s1] = hits_loc

  threads = _config['threads']
  if (n <= 1) or (threads <= 1):
    _run_ray_slice(0, n)
  else:
    blk = max(1, min(32, (n + max(1, threads) - 1) // max(1, threads)))
    _run_numpy_slices(
      n, threads, _run_ray_slice,
      interrupt=(bool(interrupt_fn()) if (interrupt_fn is not None) else False),
      blk=blk, use_blas=False
    )
  return (out_paths, hit_target)


def trace_analytical_attractors_numba(
  orb, active_bf, coeffs_nz, occups, pts_in,
  att_xyz_c, att_ids_c, r_trap2_c, r_core_c, max_steps,
  hybrid_mode=False, pts_end_out=None, interrupt_fn=None
):
  if (_config['backend'] == 'numpy') or (not _probe_numba()['available']):
    return None
  nk = _get_numba_kernels()
  nb_att = nk['trace_analytical_attractors']
  cb = get_compiled_basis(orb)
  center_active, cl_active, _, _, compact_bf_map = _get_ao_active_meta(cb, active_bf)
  n_p = pts_in.shape[0]
  out_res = np.full(n_p, -1, dtype=np.int32)
  if (n_p == 0):
    return out_res
  hm = bool(hybrid_mode)
  pts_end = pts_end_out if (pts_end_out is not None) else np.empty((max(1, n_p if hm else 1), 3), dtype=np.float64)
  threads = _config['threads']

  def _run_range(r0, r1):
    nb_att(
      pts_in, int(r0), int(r1),
      center_active, cl_active, compact_bf_map,
      cb.centers_xyz, cb.nb_center_cl_start, cb.nb_center_cl_end, cb.center_rcut2,
      cb.nb_cl_l, cb.nb_cl_rcut2, cb.nb_cl_prim_start, cb.nb_cl_prim_end,
      cb.nb_cl_sh_start, cb.nb_cl_sh_end, cb.nb_cl_ang_start, cb.nb_cl_ang_end,
      cb.nb_prim_exp, cb.nb_prim_rcut2,
      cb.nb_sh_p, cb.nb_sh_c_start, cb.nb_sh_c0, cb.nb_sh_c1,
      cb.nb_ang_t_start, cb.nb_ang_t_end,
      cb.nb_term_c, cb.nb_term_lx, cb.nb_term_ly, cb.nb_term_lz,
      cb.nb_ang_sh_bf, int(cb.max_l), int(cb.max_shells_per_cl), coeffs_nz, occups,
      att_xyz_c, att_ids_c, r_trap2_c, r_core_c, int(max_steps), hm, pts_end, out_res
    )

  if (interrupt_fn is not None):
    wave = max(128, max(1, threads) * 64)
    for w0 in range(0, n_p, wave):
      if interrupt_fn():
        return None
      w1 = min(n_p, w0 + wave)
      nw = w1 - w0
      if (nw <= 64) or (threads <= 1):
        _run_range(w0, w1)
      else:
        blk = max(64, (nw + max(1, threads) - 1) // max(1, threads))
        _run_numpy_slices(nw, threads, lambda s0, s1, _off=w0: _run_range(_off + s0, _off + s1), blk=blk, use_blas=False)
    if interrupt_fn():
      return None
  elif (n_p <= 64) or (threads <= 1):
    _run_range(0, n_p)
  else:
    blk = max(64, (n_p + max(1, threads) - 1) // max(1, threads))
    _run_numpy_slices(n_p, threads, _run_range, blk=blk, use_blas=False)
  return out_res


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

  def sqrt(self, a):
    return self.xp.sqrt(a) if (self.kind == 'cupy') else self.torch.sqrt(a)

  def abs(self, a):
    return self.xp.abs(a) if (self.kind == 'cupy') else self.torch.abs(a)

  def clip(self, a, lo, hi):
    return self.xp.clip(a, lo, hi) if (self.kind == 'cupy') else self.torch.clamp(a, min=float(lo), max=float(hi))

  def arccos(self, a):
    return self.xp.arccos(a) if (self.kind == 'cupy') else self.torch.acos(a)

  def cos(self, a):
    return self.xp.cos(a) if (self.kind == 'cupy') else self.torch.cos(a)

  def where(self, cond, x, y):
    return self.xp.where(cond, x, y) if (self.kind == 'cupy') else self.torch.where(cond, x, y)

  def maximum(self, a, b):
    if (self.kind == 'cupy'):
      return self.xp.maximum(a, b)
    if isinstance(b, (int, float)):
      return self.torch.clamp(a, min=float(b))
    return self.torch.maximum(a, b)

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
  if (gpu.kind == 'cupy') and _cupy_can_use_raw_ao(cb):
    compact_g = _cupy_eval_ao_raw_compact(cb, gpu.xp, xs_g, ys_g, zs_g, todo_bf, der)
    _, _, nz_idx, _, _ = _get_ao_active_meta(cb, todo_bf)
    if (nz_idx.size == cb.nbas):
      out_ao_g[:] = compact_g
    elif (nz_idx.size > 0):
      raw = _get_cupy_raw_basis(cb, gpu.xp)
      nz_g = raw['meta_cache'][todo_bf.tobytes()][3]
      out_ao_g[:, nz_g, :] = compact_g
    return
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


_AO_CUDA_SRC = r'''
extern "C" __global__
void eval_ao_der0_cuda(
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const double* __restrict__ zs,
    const int npts,
    const int nc,
    const int n_out,
    const int max_shells,
    const signed char* __restrict__ center_active,
    const signed char* __restrict__ cl_active,
    const int* __restrict__ bf_out_map,
    const double* __restrict__ centers_xyz,
    const int* __restrict__ center_cl_start,
    const int* __restrict__ center_cl_end,
    const double* __restrict__ center_rcut2,
    const int* __restrict__ cl_l,
    const double* __restrict__ cl_rcut2,
    const int* __restrict__ cl_prim_start,
    const int* __restrict__ cl_prim_end,
    const int* __restrict__ cl_sh_start,
    const int* __restrict__ cl_sh_end,
    const int* __restrict__ cl_ang_start,
    const int* __restrict__ cl_ang_end,
    const double* __restrict__ prim_exp,
    const double* __restrict__ prim_rcut2,
    const int* __restrict__ sh_p,
    const int* __restrict__ sh_c_start,
    const double* __restrict__ sh_c0,
    const int* __restrict__ ang_t_start,
    const int* __restrict__ ang_t_end,
    const double* __restrict__ term_c,
    const int* __restrict__ term_lx,
    const int* __restrict__ term_ly,
    const int* __restrict__ term_lz,
    const int* __restrict__ ang_sh_bf,
    double* __restrict__ out_ao
) {
    const int p = blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= npts) return;

    const double x_p = xs[p];
    const double y_p = ys[p];
    const double z_p = zs[p];

    double xp[13];
    double yp[13];
    double zp[13];
    double rad0[32];
    xp[0] = 1.0;
    yp[0] = 1.0;
    zp[0] = 1.0;

    for (int ic = 0; ic < nc; ++ic) {
        if (!center_active[ic]) continue;
        const double dx = x_p - centers_xyz[ic * 3 + 0];
        const double dy = y_p - centers_xyz[ic * 3 + 1];
        const double dz = z_p - centers_xyz[ic * 3 + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > center_rcut2[ic]) continue;

        const int cl0 = center_cl_start[ic];
        const int cl1 = center_cl_end[ic];
        int max_lc = 0;
        for (int cl = cl0; cl < cl1; ++cl) {
            if (cl_active[cl] && r2 <= cl_rcut2[cl]) {
                int lv = cl_l[cl];
                if (lv > max_lc) max_lc = lv;
            }
        }
        if (max_lc >= 1) {
            xp[1] = dx; yp[1] = dy; zp[1] = dz;
            for (int k = 2; k <= max_lc; ++k) {
                xp[k] = xp[k - 1] * dx;
                yp[k] = yp[k - 1] * dy;
                zp[k] = zp[k - 1] * dz;
            }
        }

        for (int cl = cl0; cl < cl1; ++cl) {
            if (!cl_active[cl] || r2 > cl_rcut2[cl]) continue;
            const int sh0 = cl_sh_start[cl];
            const int ns = cl_sh_end[cl] - sh0;
            const int pr0 = cl_prim_start[cl];
            const int nprim = cl_prim_end[cl] - pr0;

            for (int s = 0; s < ns; ++s) rad0[s] = 0.0;
            for (int kp = 0; kp < nprim; ++kp) {
                const int gp = pr0 + kp;
                if (r2 > prim_rcut2[gp]) continue;
                const double gk = exp(-prim_exp[gp] * r2);
                for (int s = 0; s < ns; ++s) {
                    const double c0 = sh_c0[sh_c_start[sh0 + s] + kp];
                    if (c0 != 0.0) rad0[s] += c0 * gk;
                }
            }
            for (int s = 0; s < ns; ++s) {
                const int p_pow = sh_p[sh0 + s];
                if (p_pow > 0) {
                    double prad = 1.0;
                    for (int q = 0; q < p_pow; ++q) prad *= r2;
                    rad0[s] *= prad;
                }
            }

            const int a0_i = cl_ang_start[cl];
            const int a1_i = cl_ang_end[cl];
            for (int ia = a0_i; ia < a1_i; ++ia) {
                bool any_ia = false;
                const int row_base = ia * max_shells;
                for (int s = 0; s < ns; ++s) {
                    const int bf_raw = ang_sh_bf[row_base + s];
                    if (bf_raw >= 0 && bf_out_map[bf_raw] >= 0) {
                        any_ia = true;
                        break;
                    }
                }
                if (!any_ia) continue;

                double a0v = 0.0;
                const int t0 = ang_t_start[ia];
                const int t1 = ang_t_end[ia];
                for (int t = t0; t < t1; ++t) {
                    a0v += (term_c[t] * xp[term_lx[t]]) * (yp[term_ly[t]] * zp[term_lz[t]]);
                }
                for (int s = 0; s < ns; ++s) {
                    const int bf_raw = ang_sh_bf[row_base + s];
                    if (bf_raw >= 0) {
                        const int out_i = bf_out_map[bf_raw];
                        if (out_i >= 0) {
                            out_ao[(long long)out_i * (long long)npts + (long long)p] = a0v * rad0[s];
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__
void eval_ao_der_cuda(
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const double* __restrict__ zs,
    const int npts,
    const int der,
    const int nc,
    const int n_out,
    const int max_shells,
    const signed char* __restrict__ center_active,
    const signed char* __restrict__ cl_active,
    const int* __restrict__ bf_out_map,
    const double* __restrict__ centers_xyz,
    const int* __restrict__ center_cl_start,
    const int* __restrict__ center_cl_end,
    const double* __restrict__ center_rcut2,
    const int* __restrict__ cl_l,
    const double* __restrict__ cl_rcut2,
    const int* __restrict__ cl_prim_start,
    const int* __restrict__ cl_prim_end,
    const int* __restrict__ cl_sh_start,
    const int* __restrict__ cl_sh_end,
    const int* __restrict__ cl_ang_start,
    const int* __restrict__ cl_ang_end,
    const double* __restrict__ prim_exp,
    const double* __restrict__ prim_rcut2,
    const int* __restrict__ sh_p,
    const int* __restrict__ sh_c_start,
    const double* __restrict__ sh_c0,
    const double* __restrict__ sh_c1,
    const double* __restrict__ sh_c2,
    const signed char* __restrict__ ang_cart,
    const int* __restrict__ ang_t_start,
    const int* __restrict__ ang_t_end,
    const double* __restrict__ term_c,
    const int* __restrict__ term_lx,
    const int* __restrict__ term_ly,
    const int* __restrict__ term_lz,
    const int* __restrict__ ang_sh_bf,
    double* __restrict__ out_ao
) {
    const int p = blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= npts) return;

    const double x_p = xs[p];
    const double y_p = ys[p];
    const double z_p = zs[p];
    const long long plane_stride = (long long)n_out * (long long)npts;

    double xp[13];
    double yp[13];
    double zp[13];
    double rad0[32];
    double rad1[32];
    double rad2[32];
    xp[0] = 1.0;
    yp[0] = 1.0;
    zp[0] = 1.0;

    for (int ic = 0; ic < nc; ++ic) {
        if (!center_active[ic]) continue;
        const double dx = x_p - centers_xyz[ic * 3 + 0];
        const double dy = y_p - centers_xyz[ic * 3 + 1];
        const double dz = z_p - centers_xyz[ic * 3 + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > center_rcut2[ic]) continue;

        const int cl0 = center_cl_start[ic];
        const int cl1 = center_cl_end[ic];
        int max_lc = 0;
        for (int cl = cl0; cl < cl1; ++cl) {
            if (cl_active[cl] && r2 <= cl_rcut2[cl]) {
                int lv = cl_l[cl];
                if (lv > max_lc) max_lc = lv;
            }
        }
        if (max_lc >= 1) {
            xp[1] = dx; yp[1] = dy; zp[1] = dz;
            for (int k = 2; k <= max_lc; ++k) {
                xp[k] = xp[k - 1] * dx;
                yp[k] = yp[k - 1] * dy;
                zp[k] = zp[k - 1] * dz;
            }
        }

        for (int cl = cl0; cl < cl1; ++cl) {
            if (!cl_active[cl] || r2 > cl_rcut2[cl]) continue;
            const int l = cl_l[cl];
            const int sh0 = cl_sh_start[cl];
            const int ns = cl_sh_end[cl] - sh0;
            const int pr0 = cl_prim_start[cl];
            const int nprim = cl_prim_end[cl] - pr0;

            for (int s = 0; s < ns; ++s) {
                rad0[s] = 0.0;
                rad1[s] = 0.0;
                if (der > 1) rad2[s] = 0.0;
            }
            for (int kp = 0; kp < nprim; ++kp) {
                const int gp = pr0 + kp;
                if (r2 > prim_rcut2[gp]) continue;
                const double gk = exp(-prim_exp[gp] * r2);
                if (der == 1) {
                    for (int s = 0; s < ns; ++s) {
                        const int cs = sh_c_start[sh0 + s] + kp;
                        rad0[s] += sh_c0[cs] * gk;
                        rad1[s] += sh_c1[cs] * gk;
                    }
                } else {
                    for (int s = 0; s < ns; ++s) {
                        const int cs = sh_c_start[sh0 + s] + kp;
                        rad0[s] += sh_c0[cs] * gk;
                        rad1[s] += sh_c1[cs] * gk;
                        rad2[s] += sh_c2[cs] * gk;
                    }
                }
            }

            for (int s = 0; s < ns; ++s) {
                const int p_pow = sh_p[sh0 + s];
                if (p_pow > 0) {
                    double prad = 1.0;
                    for (int q = 0; q < p_pow; ++q) prad *= r2;
                    const double r0v = rad0[s];
                    double prad1 = (double)p_pow;
                    for (int q = 0; q < p_pow - 1; ++q) prad1 *= r2;
                    const double r1v = rad1[s];
                    if (der > 1) {
                        double prad2 = 0.0;
                        if (p_pow > 1) {
                            prad2 = (double)(p_pow * (p_pow - 1));
                            for (int q = 0; q < p_pow - 2; ++q) prad2 *= r2;
                        }
                        rad2[s] = prad2 * r0v + 2.0 * prad1 * r1v + prad * rad2[s];
                    }
                    rad1[s] = prad1 * r0v + prad * r1v;
                    rad0[s] = prad * r0v;
                }
                if (der == 2) {
                    const double r1v = rad1[s];
                    rad2[s] = (double)(2 * (2 * l + 3)) * r1v + 4.0 * r2 * rad2[s];
                    rad1[s] = 2.0 * r1v;
                } else if (der >= 3) {
                    rad1[s] *= 2.0;
                    rad2[s] *= 4.0;
                } else {
                    rad1[s] *= 2.0;
                }
            }

            const int a0_i = cl_ang_start[cl];
            const int a1_i = cl_ang_end[cl];
            for (int ia = a0_i; ia < a1_i; ++ia) {
                bool any_ia = false;
                const int row_base = ia * max_shells;
                for (int s = 0; s < ns; ++s) {
                    const int bf_raw = ang_sh_bf[row_base + s];
                    if (bf_raw >= 0 && bf_out_map[bf_raw] >= 0) {
                        any_ia = true;
                        break;
                    }
                }
                if (!any_ia) continue;

                const bool is_cart = (ang_cart[ia] != 0);
                double a0v = 0.0, adxv = 0.0, adyv = 0.0, adzv = 0.0;
                double alap = 0.0;
                double adxx = 0.0, adxy = 0.0, adxz = 0.0, adyy = 0.0, adyz = 0.0, adzz = 0.0;

                const int t0 = ang_t_start[ia];
                const int t1 = ang_t_end[ia];
                for (int t = t0; t < t1; ++t) {
                    const double tc = term_c[t];
                    const int lx = term_lx[t];
                    const int ly = term_ly[t];
                    const int lz = term_lz[t];
                    const double yz = yp[ly] * zp[lz];
                    a0v += (tc * xp[lx]) * yz;
                    if (lx > 0) adxv += (tc * (double)lx * xp[lx - 1]) * yz;
                    if (ly > 0) adyv += (tc * (double)ly * xp[lx]) * (yp[ly - 1] * zp[lz]);
                    if (lz > 0) adzv += (tc * (double)lz * xp[lx]) * (yp[ly] * zp[lz - 1]);
                    if (der == 2 && is_cart) {
                        if (lx > 1) alap += (tc * (double)(lx * (lx - 1)) * xp[lx - 2]) * yz;
                        if (ly > 1) alap += (tc * (double)(ly * (ly - 1)) * xp[lx]) * (yp[ly - 2] * zp[lz]);
                        if (lz > 1) alap += (tc * (double)(lz * (lz - 1)) * xp[lx]) * (yp[ly] * zp[lz - 2]);
                    } else if (der >= 3 && l >= 2) {
                        if (lx > 1) adxx += (tc * (double)(lx * (lx - 1)) * xp[lx - 2]) * yz;
                        if (lx > 0 && ly > 0) adxy += (tc * (double)(lx * ly) * xp[lx - 1]) * (yp[ly - 1] * zp[lz]);
                        if (lx > 0 && lz > 0) adxz += (tc * (double)(lx * lz) * xp[lx - 1]) * (yp[ly] * zp[lz - 1]);
                        if (ly > 1) adyy += (tc * (double)(ly * (ly - 1)) * xp[lx]) * (yp[ly - 2] * zp[lz]);
                        if (ly > 0 && lz > 0) adyz += (tc * (double)(ly * lz) * xp[lx]) * (yp[ly - 1] * zp[lz - 1]);
                        if (lz > 1) adzz += (tc * (double)(lz * (lz - 1)) * xp[lx]) * (yp[ly] * zp[lz - 2]);
                    }
                }

                for (int s = 0; s < ns; ++s) {
                    const int bf_raw = ang_sh_bf[row_base + s];
                    if (bf_raw < 0) continue;
                    const int out_i = bf_out_map[bf_raw];
                    if (out_i < 0) continue;
                    const long long base = (long long)out_i * (long long)npts + (long long)p;
                    const double r0v = rad0[s];
                    const double r1v = rad1[s];
                    const double ar1v = a0v * r1v;
                    out_ao[base] = a0v * r0v;
                    out_ao[plane_stride + base] = adxv * r0v + dx * ar1v;
                    out_ao[2LL * plane_stride + base] = adyv * r0v + dy * ar1v;
                    out_ao[3LL * plane_stride + base] = adzv * r0v + dz * ar1v;
                    if (der == 2) {
                        out_ao[4LL * plane_stride + base] = is_cart ? (alap * r0v + a0v * rad2[s]) : (a0v * rad2[s]);
                    } else if (der >= 3) {
                        const double aq2v = a0v * rad2[s];
                        if (l == 0) {
                            out_ao[4LL * plane_stride + base] = ar1v + dx * dx * aq2v;
                            out_ao[5LL * plane_stride + base] = dx * dy * aq2v;
                            out_ao[6LL * plane_stride + base] = dx * dz * aq2v;
                            out_ao[7LL * plane_stride + base] = ar1v + dy * dy * aq2v;
                            out_ao[8LL * plane_stride + base] = dy * dz * aq2v;
                            out_ao[9LL * plane_stride + base] = ar1v + dz * dz * aq2v;
                        } else if (l == 1) {
                            out_ao[4LL * plane_stride + base] = (2.0 * dx * adxv + a0v) * r1v + dx * dx * aq2v;
                            out_ao[5LL * plane_stride + base] = (dy * adxv + dx * adyv) * r1v + dx * dy * aq2v;
                            out_ao[6LL * plane_stride + base] = (dz * adxv + dx * adzv) * r1v + dx * dz * aq2v;
                            out_ao[7LL * plane_stride + base] = (2.0 * dy * adyv + a0v) * r1v + dy * dy * aq2v;
                            out_ao[8LL * plane_stride + base] = (dz * adyv + dy * adzv) * r1v + dy * dz * aq2v;
                            out_ao[9LL * plane_stride + base] = (2.0 * dz * adzv + a0v) * r1v + dz * dz * aq2v;
                        } else {
                            out_ao[4LL * plane_stride + base] = adxx * r0v + (2.0 * dx * adxv + a0v) * r1v + dx * dx * aq2v;
                            out_ao[5LL * plane_stride + base] = adxy * r0v + (dy * adxv + dx * adyv) * r1v + dx * dy * aq2v;
                            out_ao[6LL * plane_stride + base] = adxz * r0v + (dz * adxv + dx * adzv) * r1v + dx * dz * aq2v;
                            out_ao[7LL * plane_stride + base] = adyy * r0v + (2.0 * dy * adyv + a0v) * r1v + dy * dy * aq2v;
                            out_ao[8LL * plane_stride + base] = adyz * r0v + (dz * adyv + dy * adzv) * r1v + dy * dz * aq2v;
                            out_ao[9LL * plane_stride + base] = adzz * r0v + (2.0 * dz * adzv + a0v) * r1v + dz * dz * aq2v;
                        }
                    }
                }
            }
        }
    }
}
'''


def _get_ao_cuda_kernels(cp):
  global _ao_cuda_kernels
  if (_ao_cuda_kernels is not None):
    return _ao_cuda_kernels
  mod = cp.RawModule(code=_AO_CUDA_SRC)
  k0 = mod.get_function('eval_ao_der0_cuda')
  kd = mod.get_function('eval_ao_der_cuda')
  _ao_cuda_kernels = (k0, kd)
  return _ao_cuda_kernels


def _get_cupy_raw_basis(cb, cp):
  raw = cb._gpu_data.get('cupy_raw')
  if (raw is not None):
    return raw
  raw = {
    'centers_xyz': cp.asarray(np.ascontiguousarray(cb.centers_xyz, dtype=np.float64)),
    'center_cl_start': cp.asarray(cb.nb_center_cl_start, dtype=cp.int32),
    'center_cl_end': cp.asarray(cb.nb_center_cl_end, dtype=cp.int32),
    'center_rcut2': cp.asarray(cb.center_rcut2, dtype=cp.float64),
    'cl_l': cp.asarray(cb.nb_cl_l, dtype=cp.int32),
    'cl_rcut2': cp.asarray(cb.nb_cl_rcut2, dtype=cp.float64),
    'cl_prim_start': cp.asarray(cb.nb_cl_prim_start, dtype=cp.int32),
    'cl_prim_end': cp.asarray(cb.nb_cl_prim_end, dtype=cp.int32),
    'cl_sh_start': cp.asarray(cb.nb_cl_sh_start, dtype=cp.int32),
    'cl_sh_end': cp.asarray(cb.nb_cl_sh_end, dtype=cp.int32),
    'cl_ang_start': cp.asarray(cb.nb_cl_ang_start, dtype=cp.int32),
    'cl_ang_end': cp.asarray(cb.nb_cl_ang_end, dtype=cp.int32),
    'prim_exp': cp.asarray(cb.nb_prim_exp, dtype=cp.float64),
    'prim_rcut2': cp.asarray(cb.nb_prim_rcut2, dtype=cp.float64),
    'sh_p': cp.asarray(cb.nb_sh_p, dtype=cp.int32),
    'sh_c_start': cp.asarray(cb.nb_sh_c_start, dtype=cp.int32),
    'sh_c0': cp.asarray(cb.nb_sh_c0, dtype=cp.float64),
    'sh_c1': cp.asarray(cb.nb_sh_c1, dtype=cp.float64),
    'sh_c2': cp.asarray(cb.nb_sh_c2, dtype=cp.float64),
    'ang_cart': cp.asarray(cb.nb_ang_cart.astype(np.int8), dtype=cp.int8),
    'ang_t_start': cp.asarray(cb.nb_ang_t_start, dtype=cp.int32),
    'ang_t_end': cp.asarray(cb.nb_ang_t_end, dtype=cp.int32),
    'term_c': cp.asarray(cb.nb_term_c, dtype=cp.float64),
    'term_lx': cp.asarray(cb.nb_term_lx, dtype=cp.int32),
    'term_ly': cp.asarray(cb.nb_term_ly, dtype=cp.int32),
    'term_lz': cp.asarray(cb.nb_term_lz, dtype=cp.int32),
    'ang_sh_bf': cp.asarray(np.ascontiguousarray(cb.nb_ang_sh_bf, dtype=np.int32)),
    'meta_cache': {},
  }
  cb._gpu_data['cupy_raw'] = raw
  return raw


def _cupy_can_use_raw_ao(cb):
  return (int(cb.max_l) <= 12) and (int(cb.max_shells_per_cl) <= 32)


def _cupy_eval_ao_raw_compact(cb, cp, xs_g, ys_g, zs_g, todo_bf, der):
  npts = int(xs_g.shape[0])
  ncomp = _der_ncomp(der)
  center_active, cl_active, nz_idx, _, compact_bf_map = _get_ao_active_meta(cb, todo_bf)
  nnz = int(nz_idx.size)
  out_g = cp.zeros((ncomp, nnz, npts), dtype=cp.float64)
  if (nnz == 0) or (npts == 0):
    return out_g
  k0, kd = _get_ao_cuda_kernels(cp)
  raw = _get_cupy_raw_basis(cb, cp)
  mkey = todo_bf.tobytes()
  m_ent = raw['meta_cache'].get(mkey)
  if (m_ent is None):
    m_ent = (
      cp.asarray(center_active.astype(np.int8), dtype=cp.int8),
      cp.asarray(cl_active.astype(np.int8), dtype=cp.int8),
      cp.asarray(compact_bf_map, dtype=cp.int32),
      cp.asarray(nz_idx.astype(np.int64), dtype=cp.int64),
    )
    if (len(raw['meta_cache']) > 16):
      raw['meta_cache'].clear()
    raw['meta_cache'][mkey] = m_ent
  cact_g, clact_g, bfmap_g, _ = m_ent

  blk = 128
  grd = (npts + blk - 1) // blk
  nc = int(cb.centers_xyz.shape[0])
  max_sh = int(cb.max_shells_per_cl)
  if (der == 0):
    k0(
      (grd,), (blk,),
      (
        xs_g, ys_g, zs_g, np.int32(npts), np.int32(nc), np.int32(nnz), np.int32(max_sh),
        cact_g, clact_g, bfmap_g,
        raw['centers_xyz'], raw['center_cl_start'], raw['center_cl_end'], raw['center_rcut2'],
        raw['cl_l'], raw['cl_rcut2'], raw['cl_prim_start'], raw['cl_prim_end'],
        raw['cl_sh_start'], raw['cl_sh_end'], raw['cl_ang_start'], raw['cl_ang_end'],
        raw['prim_exp'], raw['prim_rcut2'],
        raw['sh_p'], raw['sh_c_start'], raw['sh_c0'],
        raw['ang_t_start'], raw['ang_t_end'],
        raw['term_c'], raw['term_lx'], raw['term_ly'], raw['term_lz'],
        raw['ang_sh_bf'], out_g
      )
    )
  else:
    kd(
      (grd,), (blk,),
      (
        xs_g, ys_g, zs_g, np.int32(npts), np.int32(der), np.int32(nc), np.int32(nnz), np.int32(max_sh),
        cact_g, clact_g, bfmap_g,
        raw['centers_xyz'], raw['center_cl_start'], raw['center_cl_end'], raw['center_rcut2'],
        raw['cl_l'], raw['cl_rcut2'], raw['cl_prim_start'], raw['cl_prim_end'],
        raw['cl_sh_start'], raw['cl_sh_end'], raw['cl_ang_start'], raw['cl_ang_end'],
        raw['prim_exp'], raw['prim_rcut2'],
        raw['sh_p'], raw['sh_c_start'], raw['sh_c0'], raw['sh_c1'], raw['sh_c2'],
        raw['ang_cart'], raw['ang_t_start'], raw['ang_t_end'],
        raw['term_c'], raw['term_lx'], raw['term_ly'], raw['term_lz'],
        raw['ang_sh_bf'], out_g
      )
    )
  return out_g


def _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, todo_bf, active_idx, der):
  if (gpu.kind == 'cupy') and _cupy_can_use_raw_ao(cb):
    return _cupy_eval_ao_raw_compact(cb, gpu.xp, xs_g, ys_g, zs_g, todo_bf, der)
  ncomp = _der_ncomp(der)
  npts = int(xs_g.shape[0])
  ao_full = gpu.empty((ncomp, cb.nbas, npts), 'float64')
  _gpu_eval_ao_chunk(cb, gpu, xs_g, ys_g, zs_g, todo_bf, der, ao_full)
  if (active_idx.size == cb.nbas):
    return ao_full
  act_g = gpu.asarray(active_idx, 'int64')
  return ao_full[:, act_g, :]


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
    cact1, clact1, _, _, cmap1 = _get_ao_active_meta(cb, todo1)
    ao1 = np.zeros((5, max(1, int(np.count_nonzero(todo1))), 1), dtype=np.float64)
    if (cb.nbas > 0):
      nk['eval_ao_slice'](
        x1, x1, x1, 0, 1, 2, cact1, clact1, cmap1,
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
    nk['scatter_compact_ao'](ao1, nz1, 0, np.zeros((5, nbas, 1), dtype=np.float64))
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
      nz2 = np.flatnonzero(todo2).astype(np.int32)
      if (cb.nbas > 0):
        _ = _gpu_eval_ao_compact(cb, gpu, xs2, xs2, xs2, todo2, nz2, 0)
        ao2 = _gpu_eval_ao_compact(cb, gpu, xs2, xs2, xs2, todo2, nz2, 2)
      else:
        ao2 = gpu.zeros((5, 1, 2), 'float64')
      c1 = gpu.ones((1, 1), 'float64')
      m1 = gpu.matmul(c1, ao2[0])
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

  nz_todo = np.flatnonzero(todo_bf).astype(np.int32)
  nnz_todo = max(1, int(nz_todo.size))
  cpu_budget = max(128, min(512, 64 * threads)) * (2 ** 20)
  mem_budget = (192 * (2 ** 20)) if (backend in ('cupy', 'torch')) else cpu_budget
  eff_rows = nnz_todo if (backend == 'cupy') else nbas
  macro_pts = max(8192, min(npoints, mem_budget // max(1, ncomp * eff_rows * 8)))
  macro_starts = list(range(0, npoints, macro_pts))
  nmacros = len(macro_starts)

  def _restore_nan_on_interrupt():
    if (use_dcache and (offset == 0)):
      cache_arr[ncomp - 1, todo_bf, 0] = np.nan
    if (use_cache and (fill_c0 is not None) and np.any(fill_c0) and (offset == 0)):
      cache_arr[0, fill_c0, 0] = np.nan

  has_nb = _probe_numba()['available']
  gpu_min_pts = 2048 if (backend == 'cupy') else (16384 if has_nb else 4096)
  use_gpu_ao = (backend in ('cupy', 'torch')) and (npoints >= gpu_min_pts)
  eff_backend = backend if use_gpu_ao else ('numba' if ((backend in ('cupy', 'torch')) and has_nb) else backend)
  if (eff_backend == 'numba') and (not _compiled_ready.get('numba', False)):
    _get_numba_kernels()
    _compiled_ready['numba'] = True

  if (eff_backend in ('cupy', 'torch')):
    gpu = _GPUAdapter(eff_backend)
    all_bf_active = (nz_todo.size == nbas)
    if ((nmacros == 1) and (not use_dcache) and all_bf_active and (ao.dtype == np.float64)):
      if interrupt:
        _restore_nan_on_interrupt()
        return None
      if (callback is not None):
        if (chunk_info is not None):
          callback('Computing (GPU): 1/1 (chunk {0}/{1}) ...'.format(chunk_info[0], chunk_info[1]))
        else:
          callback('Computing (GPU): 1/1 ...')
      xs_g = gpu.asarray(x_flat, 'float64')
      ys_g = gpu.asarray(y_flat, 'float64')
      zs_g = gpu.asarray(z_flat, 'float64')
      ao_act_g = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, todo_bf, nz_todo, der)
      ao = gpu.to_numpy(ao_act_g)
    else:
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
        ao_act_g = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, todo_bf, nz_todo, der)
        ao_host = gpu.to_numpy(ao_act_g)
        if all_bf_active:
          ao[:, :, m0:m1] = ao_host
        else:
          ao[:, todo_bf, m0:m1] = ao_host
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


def is_complex_array(arr, eps=0.0):
  if (arr is None) or (not np.iscomplexobj(arr)):
    return False
  a = np.asarray(arr)
  if (a.size == 0):
    return False
  return bool(float(np.max(np.abs(np.imag(a)))) > float(eps))


def expand_real_density_components(occups, coeffs_sorted, eps=0.0):
  occ_arr = np.asarray(occups, dtype=np.float64).reshape(-1)
  cf_raw = np.asarray(coeffs_sorted)
  if (occ_arr.size == 0) or (cf_raw.size == 0):
    nbas = cf_raw.shape[1] if (cf_raw.ndim == 2) else 0
    return (np.zeros(0, dtype=np.float64), np.zeros((0, nbas), dtype=np.float64))
  if (not is_complex_array(cf_raw, eps)):
    return (occ_arr, np.asarray(np.real(cf_raw), dtype=np.float64))
  cf_c = np.asarray(cf_raw, dtype=np.complex128)
  nbas = cf_c.shape[1]
  out_occ = []
  out_cf = []
  thr = float(eps)
  for w, row in zip(occ_arr.tolist(), cf_c):
    r_part = row.real.copy()
    i_part = row.imag.copy()
    r_part[np.abs(r_part) <= thr] = 0.0
    i_part[np.abs(i_part) <= thr] = 0.0
    has_r = bool(np.any(r_part != 0.0))
    has_i = bool(np.any(i_part != 0.0))
    if has_r:
      out_occ.append(w)
      out_cf.append(r_part)
    if has_i:
      out_occ.append(w)
      out_cf.append(i_part)
  if (not out_occ):
    return (np.zeros(0, dtype=np.float64), np.zeros((0, nbas), dtype=np.float64))
  return (np.asarray(out_occ, dtype=np.float64), np.asarray(out_cf, dtype=np.float64))


def _eval_mo_coeffs_raw(orb, coeffs, x, y, z, cache=None, callback=None, interrupt=False, der=0):
  if np.iscomplexobj(coeffs):
    c_cplx = np.asarray(coeffs, dtype=np.complex128)
    if (not is_complex_array(c_cplx, orb.eps)):
      coeffs = np.real(c_cplx)
    elif (c_cplx.ndim == 1):
      if (der == 0):
        pair = _eval_mo_coeffs_raw(
          orb, np.vstack((c_cplx.real, c_cplx.imag)), x, y, z,
          cache=cache, callback=callback, interrupt=interrupt, der=0
        )
        return (pair[0] + 1j * pair[1]).reshape(x.shape)
      re_d = _eval_mo_coeffs_raw(
        orb, c_cplx.real, x, y, z, cache=cache, callback=callback, interrupt=interrupt, der=der
      )
      if interrupt:
        return np.zeros((( _der_ncomp(der),) + x.shape), dtype=np.complex128)
      im_d = _eval_mo_coeffs_raw(
        orb, c_cplx.imag, x, y, z, cache=cache, callback=callback, interrupt=interrupt, der=der
      )
      return re_d + 1j * im_d
    else:
      assert der == 0
      m_rows = c_cplx.shape[0]
      pair = _eval_mo_coeffs_raw(
        orb, np.vstack((c_cplx.real, c_cplx.imag)), x, y, z,
        cache=cache, callback=callback, interrupt=interrupt, der=0
      )
      return pair[:m_rows] + 1j * pair[m_rows:]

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

  # Direct GPU path: evaluate compact active AOs + contract on GPU without disk memmap round-trips
  if (backend in ('cupy', 'torch')):
    cb = get_compiled_basis(orb)
    gpu = _GPUAdapter(backend)
    c_nz_g = gpu.asarray(np.ascontiguousarray(c2d[:, nz_idx]), 'float64')
    eff_rows = max(1, int(nz_idx.size)) if (backend == 'cupy') else max(1, nbas)
    chunk_pts = max(8192, min(npoints, (192 * 2**20) // max(1, (ncomp * eff_rows + c2d.shape[0]) * 8)))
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
      ao_act_g = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, active_bf, nz_idx, der)
      if (single and (der > 0)):
        c1_g = c_nz_g[0]
        for comp in range(ncomp):
          res_g = gpu.matmul(c1_g[None, :], ao_act_g[comp])
          out[comp, p0:p1] = gpu.to_numpy(res_g)[0]
      else:
        res_g = gpu.matmul(c_nz_g, ao_act_g[0])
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

  # Fused per-worker L2-resident compact path for uncached Numba evaluation
  if ((c_view is None) and (backend == 'numba')):
    cb = get_compiled_basis(orb)
    nk = _get_numba_kernels()
    fn = nk['eval_ao_slice']
    center_active, cl_active, _, _, compact_bf_map = _get_ao_active_meta(cb, active_bf)
    nnz = int(nz_idx.size)
    coeffs_nz = np.ascontiguousarray(c2d[:, nz_idx], dtype=np.float64)
    out = np.zeros((ncomp, npoints) if (single and (der > 0)) else (c2d.shape[0], npoints), dtype=np.float64)
    w_blk = max(256, min(8192, 393216 // max(1, ncomp * nnz)))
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
      def _fused_nb_mo_worker(s0, s1, _p0=p0):
        g0 = _p0 + s0
        g1 = _p0 + s1
        slen = s1 - s0
        loc_ao = np.empty((ncomp, nnz, slen), dtype=np.float64)
        fn(
          x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], 0, slen, int(der),
          center_active, cl_active, compact_bf_map,
          cb.centers_xyz, cb.nb_center_cl_start, cb.nb_center_cl_end, cb.center_rcut2,
          cb.nb_cl_l, cb.nb_cl_rcut2, cb.nb_cl_prim_start, cb.nb_cl_prim_end,
          cb.nb_cl_sh_start, cb.nb_cl_sh_end, cb.nb_cl_ang_start, cb.nb_cl_ang_end,
          cb.nb_prim_exp, cb.nb_prim_rcut2,
          cb.nb_sh_p, cb.nb_sh_c_start, cb.nb_sh_c0, cb.nb_sh_c1, cb.nb_sh_c2,
          cb.nb_ang_cart, cb.nb_ang_t_start, cb.nb_ang_t_end,
          cb.nb_term_c, cb.nb_term_lx, cb.nb_term_ly, cb.nb_term_lz,
          cb.nb_ang_sh_bf, int(cb.max_l), int(cb.max_shells_per_cl), loc_ao
        )
        if (nnz == 1):
          c0_col = coeffs_nz[:, 0:1]
          if (single and (der > 0)):
            out[:, g0:g1] = coeffs_nz[0, 0] * loc_ao[:, 0, :]
          else:
            out[:, g0:g1] = c0_col * loc_ao[0, 0:1, :]
        elif (single and (der > 0)):
          for comp in range(ncomp):
            out[comp:comp + 1, g0:g1] = np.dot(coeffs_nz, loc_ao[comp])
        else:
          out[:, g0:g1] = np.dot(coeffs_nz, loc_ao[0])
      ok = _run_numpy_slices(p1 - p0, threads, _fused_nb_mo_worker, interrupt=interrupt, blk=w_blk)
      if (not ok):
        return np.zeros(out_shape, dtype=x.dtype)
    return out.reshape(out_shape) if single else out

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

  if np.iscomplexobj(coeffs):
    c_cplx = np.asarray(coeffs, dtype=np.complex128)
    if (not is_complex_array(c_cplx, orb.eps)):
      coeffs = np.real(c_cplx)
    else:
      single = (c_cplx.ndim == 1)
      c2d_c = c_cplx[np.newaxis, :] if single else c_cplx
      m_rows = c2d_c.shape[0]
      res_2m = eval_mo_coeffs(
        orb, np.vstack((c2d_c.real, c2d_c.imag)), x, y, z,
        cache=cache, precomp=precomp, callback=callback, interrupt=interrupt, der=0
      )
      res_c = res_2m[:m_rows] + 1j * res_2m[m_rows:]
      return res_c[0].reshape(x.shape) if single else res_c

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


def _compute_dens_hash(MO_list, mask, spin, trans, lapl, esp=False, include_nuc=False, centers=None,
                       cond_kind=None, cond_atoms=None, unpaired=False):
  h = hashlib.blake2b(digest_size=16)
  h.update(struct.pack('<???', bool(spin), bool(trans), bool(lapl)))
  if esp:
    h.update(struct.pack('<??', True, bool(include_nuc)))
    if include_nuc and (centers is not None):
      pack_4d = struct.Struct('<dddd').pack
      for c in centers:
        q = float(c.get('charge', c.get('Z', 0.0)))
        if (q != 0.0):
          xyz = c['xyz']
          h.update(pack_4d(q, float(xyz[0]), float(xyz[1]), float(xyz[2])))
  if unpaired:
    h.update(b'\x02')
  elif (cond_kind is None):
    h.update(b'\x00')
  else:
    atoms_arr = np.array(sorted(set(int(a) for a in (cond_atoms or ()))), dtype='<i4')
    h.update(b'\x01' + str(cond_kind).encode('utf-8') + b'\x00')
    h.update(struct.pack('<I', atoms_arr.size))
    h.update(atoms_arr.tobytes())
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
      c = np.asarray(o['coeff'])
      h.update(b'\x02' if np.iscomplexobj(c) else b'\x01')
      h.update(pack_d(float(o['occup'])))
      h.update((c if c.flags['C_CONTIGUOUS'] else np.ascontiguousarray(c)).data)
  return h.digest()


def _store_dens_precomp(precomp, denshash, total_occup, dens):
  if (precomp is not None):
    denslist = precomp[0]
    denscache = precomp[1]
    if (denscache.shape[0] > 0):
      pos = denslist.pop(0)
      denscache[pos[1], 0] = total_occup
      denscache[pos[1], 1:] = dens
      denslist.append((denshash, pos[1]))


_IMMUTABLE_GRID_HASH_CACHE = OrderedDict()


def _as_flat_f64(arr):
  if isinstance(arr, np.ndarray) and (arr.dtype == np.float64) and (arr.ndim == 1) and arr.flags['C_CONTIGUOUS']:
    return arr
  return np.ascontiguousarray(np.asarray(arr).ravel(), dtype=np.float64)


def _compute_grid_coords_hash(x_flat, y_flat, z_flat):
  imm = (
    (x_flat.size <= 2000000)
    and (not x_flat.flags['WRITEABLE'])
    and (not y_flat.flags['WRITEABLE'])
    and (not z_flat.flags['WRITEABLE'])
  )
  if imm:
    ikey = (id(x_flat), id(y_flat), id(z_flat), x_flat.size)
    cached = _IMMUTABLE_GRID_HASH_CACHE.get(ikey)
    if (
      (cached is not None)
      and (cached[0] is x_flat)
      and (cached[1] is y_flat)
      and (cached[2] is z_flat)
    ):
      _IMMUTABLE_GRID_HASH_CACHE.move_to_end(ikey)
      return cached[3]
  h = hashlib.blake2b(digest_size=16)
  h.update(struct.pack('<Q', int(x_flat.size)))
  h.update(x_flat.data)
  h.update(y_flat.data)
  h.update(z_flat.data)
  digest = h.digest()
  if imm:
    _IMMUTABLE_GRID_HASH_CACHE[ikey] = (x_flat, y_flat, z_flat, digest)
    while (len(_IMMUTABLE_GRID_HASH_CACHE) > 4):
      _IMMUTABLE_GRID_HASH_CACHE.popitem(last=False)
  return digest


_MAX_COND_NTO_CACHE_BYTES = 128 * (2 ** 20)


def _eval_conditional_density_subspace(orb, x, y, z, cond_kind, cond_atoms, mask, cache, precomp, denshash, callback, interrupt):
  dens = np.zeros_like(x)
  occups_c, W_keep, C_resp_sorted = orb.conditional_transition_subspace(cond_kind, cond_atoms or (), mask=mask)
  orb.total_occup = float(np.sum(occups_c))
  if (occups_c.size == 0):
    _store_dens_precomp(precomp, denshash, orb.total_occup, dens)
    return dens

  npoints = x.size
  M = C_resp_sorted.shape[0]
  phi_is_cplx = np.iscomplexobj(C_resp_sorted)
  is_cplx = phi_is_cplx or ((W_keep is not None) and np.iscomplexobj(W_keep))
  nto_rows = (2 * M) if phi_is_cplx else M
  nto_bytes = int(nto_rows) * int(npoints) * 8
  if (nto_bytes > _MAX_COND_NTO_CACHE_BYTES):
    return None

  x_flat = _as_flat_f64(x)
  y_flat = _as_flat_f64(y)
  z_flat = _as_flat_f64(z)
  gdigest = _compute_grid_coords_hash(x_flat, y_flat, z_flat)

  backend, did_compile = ensure_backend_ready(orb, callback=callback)
  threads = _config['threads']
  if did_compile:
    _notify_status(callback, 'Computing (GPU) ...' if (backend in ('cupy', 'torch')) else 'Computing ...', force=True)
  has_numba = _probe_numba()['available']
  gpu_min_pts = 8192 if has_numba else 2048
  use_gpu = (backend in ('cupy', 'torch')) and (npoints >= gpu_min_pts)

  nto_cache = getattr(orb, '_cond_nto_grid_cache', None)
  gkey = ('gpu', backend, gdigest, id(C_resp_sorted)) if use_gpu else ('cpu', gdigest, id(C_resp_sorted))
  phi_entry = nto_cache.get(gkey) if (nto_cache is not None) else None

  if use_gpu:
    gpu = _GPUAdapter(backend)
    if (phi_entry is not None):
      nto_cache.move_to_end(gkey)
      phi_g = phi_entry[0]
    else:
      c_eval = np.vstack((C_resp_sorted.real, C_resp_sorted.imag)) if phi_is_cplx else C_resp_sorted
      active_bf = np.any(c_eval != 0.0, axis=0)
      nz_idx = np.flatnonzero(active_bf).astype(np.int32)
      if (nz_idx.size == 0):
        _store_dens_precomp(precomp, denshash, orb.total_occup, dens)
        return dens
      cb = get_compiled_basis(orb)
      nbas = sum(orb.N_bas)
      c_nz_g = gpu.asarray(np.ascontiguousarray(c_eval[:, nz_idx], dtype=np.float64), 'float64')
      eff_rows = max(1, int(nz_idx.size)) if (backend == 'cupy') else max(1, nbas)
      chunk_pts = max(8192, min(npoints, (192 * 2**20) // max(1, (eff_rows + nto_rows) * 8)))
      starts = list(range(0, npoints, chunk_pts))
      if (len(starts) == 1):
        if (callback is not None):
          callback('Computing (GPU) ...')
        xs_g = gpu.asarray(x_flat, 'float64')
        ys_g = gpu.asarray(y_flat, 'float64')
        zs_g = gpu.asarray(z_flat, 'float64')
        ao0_g = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, active_bf, nz_idx, 0)[0]
        phi_g = gpu.matmul(c_nz_g, ao0_g)
      else:
        phi_g = gpu.zeros((nto_rows, npoints), 'float64')
        for ci, p0 in enumerate(starts):
          if interrupt:
            return dens
          p1 = min(p0 + chunk_pts, npoints)
          if (callback is not None):
            callback('Computing (GPU): chunk {0}/{1} ...'.format(ci + 1, len(starts)))
          xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
          ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
          zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
          ao0_g = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, active_bf, nz_idx, 0)[0]
          phi_g[:, p0:p1] = gpu.matmul(c_nz_g, ao0_g)
      if interrupt:
        return dens
      if (nto_cache is not None):
        nto_cache[gkey] = (phi_g, nto_bytes)
        orb._cond_nto_grid_bytes = getattr(orb, '_cond_nto_grid_bytes', 0) + nto_bytes
        while (len(nto_cache) > 1) and (orb._cond_nto_grid_bytes > _MAX_COND_NTO_CACHE_BYTES):
          _, (_, ev_bytes) = nto_cache.popitem(last=False)
          orb._cond_nto_grid_bytes = max(0, orb._cond_nto_grid_bytes - ev_bytes)

    if (W_keep is None):
      occ_g = gpu.asarray(occups_c, 'float64')[:, None]
      if phi_is_cplx:
        pr_g, pi_g = phi_g[:M], phi_g[M:]
        d_g = (occ_g * (pr_g * pr_g + pi_g * pi_g)).sum(axis=0)
      else:
        d_g = (occ_g * (phi_g * phi_g)).sum(axis=0)
    else:
      sign = -1.0 if (cond_kind == 'conditional_hole') else 1.0
      L_H = np.sqrt(np.abs(occups_c))[:, np.newaxis] * W_keep.conj().T
      if is_cplx:
        L_c = np.asarray(L_H, dtype=np.complex128)
        Lr_g = gpu.asarray(np.ascontiguousarray(L_c.real, dtype=np.float64), 'float64')
        Li_g = gpu.asarray(np.ascontiguousarray(L_c.imag, dtype=np.float64), 'float64')
        if phi_is_cplx:
          pr_g, pi_g = phi_g[:M], phi_g[M:]
          yr_g = gpu.matmul(Lr_g, pr_g) - gpu.matmul(Li_g, pi_g)
          yi_g = gpu.matmul(Lr_g, pi_g) + gpu.matmul(Li_g, pr_g)
        else:
          yr_g = gpu.matmul(Lr_g, phi_g)
          yi_g = gpu.matmul(Li_g, phi_g)
        d_g = (yr_g * yr_g + yi_g * yi_g).sum(axis=0)
      else:
        Lr_g = gpu.asarray(np.ascontiguousarray(L_H.real, dtype=np.float64), 'float64')
        psi_g = gpu.matmul(Lr_g, phi_g)
        d_g = (psi_g * psi_g).sum(axis=0)
      if (sign < 0.0):
        d_g = -d_g

    dens.ravel()[:] = gpu.to_numpy(d_g)
    if (not interrupt):
      _store_dens_precomp(precomp, denshash, orb.total_occup, dens)
    return dens

  if (phi_entry is not None):
    nto_cache.move_to_end(gkey)
    phi_r_T, phi_i_T = phi_entry[0]
  else:
    c_eval = np.vstack((C_resp_sorted.real, C_resp_sorted.imag)) if phi_is_cplx else C_resp_sorted
    active_bf = np.any(c_eval != 0.0, axis=0)
    nz_idx = np.flatnonzero(active_bf).astype(np.int32)
    if (nz_idx.size == 0):
      _store_dens_precomp(precomp, denshash, orb.total_occup, dens)
      return dens
    if (cache is None) and ((backend == 'numba') or ((backend in ('cupy', 'torch')) and has_numba)):
      cb = get_compiled_basis(orb)
      if (not _compiled_ready.get('numba', False)):
        _get_numba_kernels()
        _compiled_ready['numba'] = True
      fn = _get_numba_kernels()['eval_ao_slice']
      center_active, cl_active, _, _, compact_bf_map = _get_ao_active_meta(cb, active_bf)
      nnz = int(nz_idx.size)
      cr_nz_T = np.ascontiguousarray(C_resp_sorted.real[:, nz_idx].T, dtype=np.float64) if phi_is_cplx else np.ascontiguousarray(C_resp_sorted[:, nz_idx].T, dtype=np.float64)
      ci_nz_T = np.ascontiguousarray(C_resp_sorted.imag[:, nz_idx].T, dtype=np.float64) if phi_is_cplx else None
      phi_r_T = np.empty((npoints, M), dtype=np.float64)
      phi_i_T = np.empty((npoints, M), dtype=np.float64) if phi_is_cplx else None
      w_blk = max(256, min(8192, 393216 // max(1, nnz + nto_rows)))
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
        def _nb_nto_worker(s0, s1, _p0=p0):
          g0 = _p0 + s0
          g1 = _p0 + s1
          slen = s1 - s0
          loc_ao = np.empty((1, nnz, slen), dtype=np.float64)
          fn(
            x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], 0, slen, 0,
            center_active, cl_active, compact_bf_map,
            cb.centers_xyz, cb.nb_center_cl_start, cb.nb_center_cl_end, cb.center_rcut2,
            cb.nb_cl_l, cb.nb_cl_rcut2, cb.nb_cl_prim_start, cb.nb_cl_prim_end,
            cb.nb_cl_sh_start, cb.nb_cl_sh_end, cb.nb_cl_ang_start, cb.nb_cl_ang_end,
            cb.nb_prim_exp, cb.nb_prim_rcut2,
            cb.nb_sh_p, cb.nb_sh_c_start, cb.nb_sh_c0, cb.nb_sh_c1, cb.nb_sh_c2,
            cb.nb_ang_cart, cb.nb_ang_t_start, cb.nb_ang_t_end,
            cb.nb_term_c, cb.nb_term_lx, cb.nb_term_ly, cb.nb_term_lz,
            cb.nb_ang_sh_bf, int(cb.max_l), int(cb.max_shells_per_cl), loc_ao
          )
          ao_T = loc_ao[0].T
          phi_r_T[g0:g1] = np.dot(ao_T, cr_nz_T)
          if (ci_nz_T is not None):
            phi_i_T[g0:g1] = np.dot(ao_T, ci_nz_T)
        if (not _run_numpy_slices(p1 - p0, threads, _nb_nto_worker, interrupt=interrupt, blk=w_blk)):
          return dens
    elif (cache is None):
      cb = get_compiled_basis(orb)
      nbas = sum(orb.N_bas)
      cr_nz_T = np.ascontiguousarray(C_resp_sorted.real[:, nz_idx].T, dtype=np.float64) if phi_is_cplx else np.ascontiguousarray(C_resp_sorted[:, nz_idx].T, dtype=np.float64)
      ci_nz_T = np.ascontiguousarray(C_resp_sorted.imag[:, nz_idx].T, dtype=np.float64) if phi_is_cplx else None
      phi_r_T = np.empty((npoints, M), dtype=np.float64)
      phi_i_T = np.empty((npoints, M), dtype=np.float64) if phi_is_cplx else None
      w_blk = min(32768, max(4096, (1024 * (2 ** 20)) // max(1, max(1, threads) * (nbas + nto_rows) * 8)))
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
        def _np_nto_worker(s0, s1, _p0=p0):
          g0 = _p0 + s0
          g1 = _p0 + s1
          slen = s1 - s0
          loc_ao = np.empty((1, nbas, slen), dtype=np.float64)
          _numpy_eval_ao_slice(cb, x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], active_bf, 0, loc_ao, 0, slen)
          ao_T = _extract_ao_sub(loc_ao[0], nz_idx, 0, slen).T
          phi_r_T[g0:g1] = np.dot(ao_T, cr_nz_T)
          if (ci_nz_T is not None):
            phi_i_T[g0:g1] = np.dot(ao_T, ci_nz_T)
        if (not _run_numpy_slices(p1 - p0, threads, _np_nto_worker, interrupt=interrupt, blk=w_blk)):
          return dens
    else:
      phi_stack = _eval_mo_coeffs_raw(
        orb, c_eval, x_flat, y_flat, z_flat,
        cache=cache, callback=callback, interrupt=interrupt, der=0,
      )
      if interrupt:
        return dens
      if (phi_stack.ndim == 1):
        phi_stack = phi_stack.reshape(1, npoints)
      if phi_is_cplx:
        phi_r_T = np.ascontiguousarray(phi_stack[:M].T, dtype=np.float64)
        phi_i_T = np.ascontiguousarray(phi_stack[M:].T, dtype=np.float64)
      else:
        phi_r_T = np.ascontiguousarray(phi_stack.T, dtype=np.float64)
        phi_i_T = None
    if interrupt:
      return dens
    if (nto_cache is not None):
      eb = int(phi_r_T.nbytes) + (0 if (phi_i_T is None) else int(phi_i_T.nbytes))
      nto_cache[gkey] = ((phi_r_T, phi_i_T), eb)
      orb._cond_nto_grid_bytes = getattr(orb, '_cond_nto_grid_bytes', 0) + eb
      while (len(nto_cache) > 1) and (orb._cond_nto_grid_bytes > _MAX_COND_NTO_CACHE_BYTES):
        _, (_, ev_bytes) = nto_cache.popitem(last=False)
        orb._cond_nto_grid_bytes = max(0, orb._cond_nto_grid_bytes - ev_bytes)

  dens_flat = dens.ravel()
  blk = 8192

  if (W_keep is None):
    w_signed = np.ascontiguousarray(occups_c, dtype=np.float64)
    if phi_is_cplx:
      def _full_c_worker(s0, s1):
        pr = phi_r_T[s0:s1]
        pi = phi_i_T[s0:s1]
        dens_flat[s0:s1] = np.dot(pr * pr + pi * pi, w_signed)
      _run_numpy_slices(npoints, threads, _full_c_worker, interrupt=interrupt, blk=blk)
    else:
      def _full_r_worker(s0, s1):
        pr = phi_r_T[s0:s1]
        dens_flat[s0:s1] = np.dot(pr * pr, w_signed)
      _run_numpy_slices(npoints, threads, _full_r_worker, interrupt=interrupt, blk=blk)
  else:
    sign = -1.0 if (cond_kind == 'conditional_hole') else 1.0
    sqrt_lam = np.sqrt(np.abs(occups_c))[:, np.newaxis]
    L_H = sqrt_lam * W_keep.conj().T
    if is_cplx:
      L_c = np.asarray(L_H, dtype=np.complex128)
      Lr_T = np.ascontiguousarray(L_c.real.T, dtype=np.float64)
      Li_T = np.ascontiguousarray(L_c.imag.T, dtype=np.float64)
      if phi_is_cplx:
        def _rot_cc_worker(s0, s1):
          pr = phi_r_T[s0:s1]
          pi = phi_i_T[s0:s1]
          yr = np.dot(pr, Lr_T) - np.dot(pi, Li_T)
          yi = np.dot(pr, Li_T) + np.dot(pi, Lr_T)
          dens_flat[s0:s1] = sign * (np.einsum('pm,pm->p', yr, yr) + np.einsum('pm,pm->p', yi, yi))
        _run_numpy_slices(npoints, threads, _rot_cc_worker, interrupt=interrupt, blk=blk)
      else:
        def _rot_cr_worker(s0, s1):
          pr = phi_r_T[s0:s1]
          yr = np.dot(pr, Lr_T)
          yi = np.dot(pr, Li_T)
          dens_flat[s0:s1] = sign * (np.einsum('pm,pm->p', yr, yr) + np.einsum('pm,pm->p', yi, yi))
        _run_numpy_slices(npoints, threads, _rot_cr_worker, interrupt=interrupt, blk=blk)
    else:
      Lr_T = np.ascontiguousarray(L_H.real.T, dtype=np.float64)
      def _rot_rr_worker(s0, s1):
        psi = np.dot(phi_r_T[s0:s1], Lr_T)
        dens_flat[s0:s1] = sign * np.einsum('pm,pm->p', psi, psi)
      _run_numpy_slices(npoints, threads, _rot_rr_worker, interrupt=interrupt, blk=blk)

  if (not interrupt):
    _store_dens_precomp(precomp, denshash, orb.total_occup, dens)
  return dens


def eval_dens(orb, x, y, z, cache=None, precomp=None, mask=None, spin=False, trans=False, lapl=False,
              cond_kind=None, cond_atoms=None, unpaired=False, callback=None, interrupt=False):
  from itertools import zip_longest
  dens = np.zeros_like(x)
  if orb.MO_b:
    MO_list = [j for i in zip_longest(orb.MO_a, orb.MO_b) for j in i]
  else:
    MO_list = orb.MO

  denshash = None
  if (precomp is not None):
    denshash = _compute_dens_hash(
      MO_list, mask, spin, trans, lapl,
      cond_kind=cond_kind, cond_atoms=cond_atoms, unpaired=unpaired,
    )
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

  if unpaired:
    u_occups, u_coeffs, _ = orb.unpaired_density_mos(mask=mask)
    occups = list(u_occups)
    coeffs = list(u_coeffs)
  elif (cond_kind is not None):
    fast_cond = _eval_conditional_density_subspace(
      orb, x, y, z, cond_kind, cond_atoms, mask, cache, precomp, denshash, callback, interrupt,
    )
    if (fast_cond is not None):
      return fast_cond
    occups_c, coeffs_c = orb.conditional_transition_mos(cond_kind, cond_atoms or (), mask=mask)
    occups = list(occups_c)
    coeffs = list(coeffs_c)
  else:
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
            ca = np.asarray(orb.MO_a[ii]['coeff'])[orb.bf_sort].copy()
            cb_vec = np.asarray(orb.MO_b[ii]['coeff'])[orb.bf_sort].copy()
            if np.iscomplexobj(ca):
              ca_r = ca.real.copy()
              ca_i = ca.imag.copy()
              ca_r[np.abs(ca_r) <= orb.eps] = 0.0
              ca_i[np.abs(ca_i) <= orb.eps] = 0.0
              ca = ca_r + 1j * ca_i if np.any(ca_i != 0.0) else ca_r
            else:
              ca[np.abs(ca) <= orb.eps] = 0.0
            if np.iscomplexobj(cb_vec):
              cb_r = cb_vec.real.copy()
              cb_i = cb_vec.imag.copy()
              cb_r[np.abs(cb_r) <= orb.eps] = 0.0
              cb_i[np.abs(cb_i) <= orb.eps] = 0.0
              cb_vec = cb_r + 1j * cb_i if np.any(cb_i != 0.0) else cb_r
            else:
              cb_vec[np.abs(cb_vec) <= orb.eps] = 0.0
            coeffs.append(ca)
            coeffs_b.append(cb_vec)
          else:
            c = np.asarray(mo_item['coeff'])[orb.bf_sort].copy()
            if np.iscomplexobj(c):
              c_r = c.real.copy()
              c_i = c.imag.copy()
              c_r[np.abs(c_r) <= orb.eps] = 0.0
              c_i[np.abs(c_i) <= orb.eps] = 0.0
              c = c_r + 1j * c_i if np.any(c_i != 0.0) else c_r
            else:
              c[np.abs(c) <= orb.eps] = 0.0
            coeffs.append(c)
      j += 1

  orb.total_occup = float(sum(occups))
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
  if trans:
    is_cplx_tr = any(np.iscomplexobj(v) for v in coeffs) or any(np.iscomplexobj(v) for v in coeffs_b)
    if is_cplx_tr:
      ca_c = np.asarray(coeffs, dtype=np.complex128)
      cb_c = np.asarray(coeffs_b, dtype=np.complex128)
      m_tr = ca_c.shape[0]
      c_stack = np.vstack((ca_c.real, ca_c.imag, cb_c.real, cb_c.imag))
      active_bf = np.any(c_stack != 0.0, axis=0)
      active_idx = np.flatnonzero(active_bf).astype(np.int32)
      nbas = sum(orb.N_bas)
      c_stack_nz = np.ascontiguousarray(c_stack[:, active_idx], dtype=np.float64)
      npoints = x.size
      x_flat = np.ascontiguousarray(x.ravel(), dtype=np.float64)
      y_flat = np.ascontiguousarray(y.ravel(), dtype=np.float64)
      z_flat = np.ascontiguousarray(z.ravel(), dtype=np.float64)
      dens_c = np.zeros(npoints, dtype=np.complex128)

      backend, did_compile = ensure_backend_ready(orb, callback=callback)
      threads = _config['threads']
      if did_compile:
        _notify_status(callback, 'Computing (GPU) ...' if (backend in ('cupy', 'torch')) else 'Computing ...', force=True)
      has_numba = _probe_numba()['available']
      gpu_min_pts = 8192 if has_numba else 2048

      if ((backend in ('cupy', 'torch')) and (npoints >= gpu_min_pts)):
        cb = get_compiled_basis(orb)
        gpu = _GPUAdapter(backend)
        c_g = gpu.asarray(c_stack_nz, 'float64')
        occ_g = gpu.asarray(occups, 'float64')[:, None]
        eff_rows = max(1, int(active_idx.size)) if (backend == 'cupy') else max(1, nbas)
        chunk_pts = max(8192, min(npoints, (192 * 2**20) // max(1, (eff_rows + c_stack_nz.shape[0]) * 8)))
        starts = list(range(0, npoints, chunk_pts))
        for ci, p0 in enumerate(starts):
          if interrupt:
            break
          p1 = min(p0 + chunk_pts, npoints)
          if (callback is not None):
            if (len(starts) > 1):
              callback('Computing (GPU): chunk {0}/{1} ...'.format(ci + 1, len(starts)))
            else:
              callback('Computing (GPU) ...')
          xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
          ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
          zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
          ao0_g = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, active_bf, active_idx, 0)[0]
          m_g = gpu.matmul(c_g, ao0_g)
          ar_g, ai_g = m_g[0:m_tr], m_g[m_tr:2 * m_tr]
          br_g, bi_g = m_g[2 * m_tr:3 * m_tr], m_g[3 * m_tr:4 * m_tr]
          dre_g = (occ_g * (br_g * ar_g + bi_g * ai_g)).sum(axis=0)
          dim_g = (occ_g * (br_g * ai_g - bi_g * ar_g)).sum(axis=0)
          dens_c.real[p0:p1] = gpu.to_numpy(dre_g)
          dens_c.imag[p0:p1] = gpu.to_numpy(dim_g)
      elif ((cache is None) and ((backend == 'numba') or ((backend in ('cupy', 'torch')) and has_numba))):
        cb = get_compiled_basis(orb)
        if (not _compiled_ready.get('numba', False)):
          _get_numba_kernels()
          _compiled_ready['numba'] = True
        fn = _get_numba_kernels()['eval_ao_slice']
        center_active, cl_active, _, _, compact_bf_map = _get_ao_active_meta(cb, active_bf)
        nnz = int(active_idx.size)
        w_blk = max(256, min(8192, 393216 // max(1, nnz + 4 * m_tr)))
        step_pts = max(w_blk * max(1, 2 * threads), 65536)
        starts = list(range(0, npoints, step_pts))
        for ci, p0 in enumerate(starts):
          if interrupt:
            break
          p1 = min(p0 + step_pts, npoints)
          if (callback is not None):
            if (len(starts) > 1):
              callback('Computing: chunk {0}/{1} ...'.format(ci + 1, len(starts)))
            else:
              callback('Computing ...')
          def _fused_nb_cplx_tr_worker(s0, s1, _p0=p0):
            g0 = _p0 + s0
            g1 = _p0 + s1
            slen = s1 - s0
            loc_ao = np.empty((1, nnz, slen), dtype=np.float64)
            fn(
              x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], 0, slen, 0,
              center_active, cl_active, compact_bf_map,
              cb.centers_xyz, cb.nb_center_cl_start, cb.nb_center_cl_end, cb.center_rcut2,
              cb.nb_cl_l, cb.nb_cl_rcut2, cb.nb_cl_prim_start, cb.nb_cl_prim_end,
              cb.nb_cl_sh_start, cb.nb_cl_sh_end, cb.nb_cl_ang_start, cb.nb_cl_ang_end,
              cb.nb_prim_exp, cb.nb_prim_rcut2,
              cb.nb_sh_p, cb.nb_sh_c_start, cb.nb_sh_c0, cb.nb_sh_c1, cb.nb_sh_c2,
              cb.nb_ang_cart, cb.nb_ang_t_start, cb.nb_ang_t_end,
              cb.nb_term_c, cb.nb_term_lx, cb.nb_term_ly, cb.nb_term_lz,
              cb.nb_ang_sh_bf, int(cb.max_l), int(cb.max_shells_per_cl), loc_ao
            )
            m_loc = np.dot(c_stack_nz, loc_ao[0])
            ar, ai = m_loc[0:m_tr], m_loc[m_tr:2 * m_tr]
            br, bi = m_loc[2 * m_tr:3 * m_tr], m_loc[3 * m_tr:4 * m_tr]
            dens_c.real[g0:g1] = np.dot(occups, br * ar + bi * ai)
            dens_c.imag[g0:g1] = np.dot(occups, br * ai - bi * ar)
          if (not _run_numpy_slices(p1 - p0, threads, _fused_nb_cplx_tr_worker, interrupt=interrupt, blk=w_blk)):
            break
      else:
        use_full_cache = (
          (cache is not None)
          and ((cache.shape[2] if (cache.ndim == 3) else cache.shape[1]) >= npoints)
        )
        if use_full_cache:
          c_view = cache[np.newaxis, :, :] if (cache.ndim == 2) else cache
          ao = eval_ao(orb, x_flat, y_flat, z_flat, active_bf, cache=c_view, offset=0, callback=callback, interrupt=interrupt, der=0)
          if (ao is not None) and (not interrupt):
            c_blk = min(16384, max(1024, (npoints + max(1, threads) - 1) // max(1, threads)))
            def _cached_cplx_tr_worker(p0, p1, _ao0=ao[0]):
              sub = _extract_ao_sub(_ao0, active_idx, p0, p1)
              m_loc = np.dot(c_stack_nz, sub)
              ar, ai = m_loc[0:m_tr], m_loc[m_tr:2 * m_tr]
              br, bi = m_loc[2 * m_tr:3 * m_tr], m_loc[3 * m_tr:4 * m_tr]
              dens_c.real[p0:p1] = np.dot(occups, br * ar + bi * ai)
              dens_c.imag[p0:p1] = np.dot(occups, br * ai - bi * ar)
            _run_numpy_slices(npoints, threads, _cached_cplx_tr_worker, interrupt=interrupt, blk=c_blk)
        else:
          cb = get_compiled_basis(orb)
          w_blk = min(32768, max(4096, (1024 * (2 ** 20)) // max(1, max(1, threads) * (nbas + 4 * m_tr) * 8)))
          step_pts = max(w_blk * max(1, 2 * threads), 65536)
          starts = list(range(0, npoints, step_pts))
          for ci, p0 in enumerate(starts):
            if interrupt:
              break
            p1 = min(p0 + step_pts, npoints)
            if (callback is not None):
              if (len(starts) > 1):
                callback('Computing: chunk {0}/{1} ...'.format(ci + 1, len(starts)))
              else:
                callback('Computing ...')
            def _fused_np_cplx_tr_worker(s0, s1, _p0=p0):
              g0 = _p0 + s0
              g1 = _p0 + s1
              slen = s1 - s0
              loc_ao = np.empty((1, nbas, slen), dtype=np.float64)
              _numpy_eval_ao_slice(cb, x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], active_bf, 0, loc_ao, 0, slen)
              sub = _extract_ao_sub(loc_ao[0], active_idx, 0, slen)
              m_loc = np.dot(c_stack_nz, sub)
              ar, ai = m_loc[0:m_tr], m_loc[m_tr:2 * m_tr]
              br, bi = m_loc[2 * m_tr:3 * m_tr], m_loc[3 * m_tr:4 * m_tr]
              dens_c.real[g0:g1] = np.dot(occups, br * ar + bi * ai)
              dens_c.imag[g0:g1] = np.dot(occups, br * ai - bi * ar)
            if (not _run_numpy_slices(p1 - p0, threads, _fused_np_cplx_tr_worker, interrupt=interrupt, blk=w_blk)):
              break

      dens_out = dens_c.reshape(x.shape)
      if (not is_complex_array(dens_out, orb.eps)):
        real_out = np.ascontiguousarray(dens_out.real, dtype=x.dtype)
        if (not interrupt):
          _store_dens_precomp(precomp, denshash, orb.total_occup, real_out.ravel())
        return real_out
      return dens_out

    coeffs = np.asarray(coeffs, dtype=np.float64)
    coeffs_b = np.asarray(coeffs_b, dtype=np.float64)
    active_bf = np.any(coeffs != 0.0, axis=0) | np.any(coeffs_b != 0.0, axis=0)
  else:
    occups, coeffs = expand_real_density_components(occups, coeffs, orb.eps)
    if (occups.size == 0):
      return dens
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
    eff_rows = max(1, int(active_idx.size)) if (backend == 'cupy') else max(1, nbas)

    chunk_pts = max(8192, min(npoints, (192 * 2**20) // max(1, (ncomp * eff_rows + ncomp * coeffs_nz.shape[0]) * 8)))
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
      ao_act = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, active_bf, active_idx, der)

      if trans:
        ao0_g = ao_act[0]
        mo_a_g = gpu.matmul(c_g, ao0_g)
        mo_b_g = gpu.matmul(cb_g, ao0_g)
        d_g = (occ_g * mo_a_g * mo_b_g).sum(axis=0)
      elif lapl:
        ao_2d = gpu.contiguous(gpu.swapaxes(ao_act, 0, 1)).reshape((active_idx.size, 5 * blen))
        M_g = gpu.matmul(c_g, ao_2d).reshape((coeffs_nz.shape[0], 5, blen))
        mo0, mo1, mo2, mo3, mo4 = M_g[:, 0, :], M_g[:, 1, :], M_g[:, 2, :], M_g[:, 3, :], M_g[:, 4, :]
        d_g = (occ_g * (mo0 * mo4 + mo1 * mo1 + mo2 * mo2 + mo3 * mo3)).sum(axis=0)
      else:
        ao0_g = ao_act[0]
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

  # Fused per-worker L2-resident compact path for uncached Numba density/Laplacian
  if ((cache is None) and ((backend == 'numba') or ((backend in ('cupy', 'torch')) and has_numba))):
    cb = get_compiled_basis(orb)
    if (not _compiled_ready.get('numba', False)):
      _get_numba_kernels()
      _compiled_ready['numba'] = True
    nk = _get_numba_kernels()
    fn = nk['eval_ao_slice']
    center_active, cl_active, _, _, compact_bf_map = _get_ao_active_meta(cb, active_bf)
    nnz = int(active_idx.size)
    w_lapl = (2.0 * occups) if lapl else None
    w_blk = max(256, min(8192, 393216 // max(1, ncomp * nnz)))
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
      def _fused_nb_dens_worker(s0, s1, _p0=p0):
        g0 = _p0 + s0
        g1 = _p0 + s1
        slen = s1 - s0
        loc_ao = np.empty((ncomp, nnz, slen), dtype=np.float64)
        fn(
          x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], 0, slen, int(der),
          center_active, cl_active, compact_bf_map,
          cb.centers_xyz, cb.nb_center_cl_start, cb.nb_center_cl_end, cb.center_rcut2,
          cb.nb_cl_l, cb.nb_cl_rcut2, cb.nb_cl_prim_start, cb.nb_cl_prim_end,
          cb.nb_cl_sh_start, cb.nb_cl_sh_end, cb.nb_cl_ang_start, cb.nb_cl_ang_end,
          cb.nb_prim_exp, cb.nb_prim_rcut2,
          cb.nb_sh_p, cb.nb_sh_c_start, cb.nb_sh_c0, cb.nb_sh_c1, cb.nb_sh_c2,
          cb.nb_ang_cart, cb.nb_ang_t_start, cb.nb_ang_t_end,
          cb.nb_term_c, cb.nb_term_lx, cb.nb_term_ly, cb.nb_term_lz,
          cb.nb_ang_sh_bf, int(cb.max_l), int(cb.max_shells_per_cl), loc_ao
        )
        if trans:
          keep = _nonzero_ao_rows(loc_ao)
          if (keep is None):
            ma = np.dot(coeffs_nz, loc_ao[0])
            mb = np.dot(coeffs_b_nz, loc_ao[0])
          else:
            ao0 = loc_ao[0, keep, :]
            ma = np.dot(coeffs_nz[:, keep], ao0)
            mb = np.dot(coeffs_b_nz[:, keep], ao0)
          dens_flat[g0:g1] = np.sum(occups[:, np.newaxis] * ma * mb, axis=0)
        elif lapl:
          ao_c, c_c = _drop_zero_ao_rows(loc_ao, coeffs_nz)
          m0 = np.dot(c_c, ao_c[0])
          m1 = np.dot(c_c, ao_c[1])
          m2 = np.dot(c_c, ao_c[2])
          m3 = np.dot(c_c, ao_c[3])
          m4 = np.dot(c_c, ao_c[4])
          dens_flat[g0:g1] = np.sum(w_lapl[:, np.newaxis] * (m0 * m4 + m1 * m1 + m2 * m2 + m3 * m3), axis=0)
        else:
          ao_c, c_c = _drop_zero_ao_rows(loc_ao, coeffs_nz)
          m0 = np.dot(c_c, ao_c[0])
          dens_flat[g0:g1] = np.sum(occups[:, np.newaxis] * m0 * m0, axis=0)
      ok = _run_numpy_slices(p1 - p0, threads, _fused_nb_dens_worker, interrupt=interrupt, blk=w_blk)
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


# Basis functions (AO rows) not exactly zero somewhere in the block, or None if
# that is nearly all of them. Zero rows (screened out at all the block's points)
# add nothing to coeffs @ ao, and for spatially compact blocks they are most of
# the GEMM work.
def _nonzero_ao_rows(ao_act):
  nbf = ao_act.shape[1]
  dense = 0.9 * nbf
  nz = ao_act[0].any(axis=1)
  for k in range(1, ao_act.shape[0]):
    if (np.count_nonzero(nz) >= dense):
      return None
    nz |= ao_act[k].any(axis=1)
  keep = np.flatnonzero(nz)
  return None if (keep.size >= dense) else keep


def _drop_zero_ao_rows(ao_act, coeffs_nz):
  keep = _nonzero_ao_rows(ao_act)
  if (keep is None):
    return (ao_act, coeffs_nz)
  return (ao_act[:, keep, :], coeffs_nz[:, keep])


# Point sub-block size for zero-AO-row compaction in the CPU contractions.
# Large point slices span most of the molecule (nearly all AO rows nonzero);
# smaller sub-blocks are spatially local, so more rows can be dropped.
_ZERO_ROW_SUBBLK = 512


def _map_subblocks(fn, ao_act, coeffs_nz, *args, **kwargs):
  # fn(ao_blk, coeffs_blk, *args) -> per-point array or tuple of per-point arrays
  npts = ao_act.shape[2]
  blk = _ZERO_ROW_SUBBLK
  if (blk <= 0) or (npts <= blk + blk // 2):
    return fn(*_drop_zero_ao_rows(ao_act, coeffs_nz), *args, **kwargs)
  nb = (npts + blk - 1) // blk
  edges = [(i * npts) // nb for i in range(nb + 1)]
  parts = [fn(*_drop_zero_ao_rows(ao_act[:, :, a:b], coeffs_nz), *args, **kwargs) for a, b in zip(edges[:-1], edges[1:])]
  if isinstance(parts[0], tuple):
    return tuple(np.concatenate(p) for p in zip(*parts))
  return np.concatenate(parts)


def _contract_qtaim_slice(ao_slice, active_idx, coeffs_nz, occups, need_hess, rho_out, grad_out, hess_out, g_out):
  nbas = ao_slice.shape[1]
  slen = ao_slice.shape[2]
  if (slen <= 0):
    return
  nnz = active_idx.size
  ao_act = ao_slice if (nnz == nbas) else ao_slice[:, active_idx, :]
  blk = _ZERO_ROW_SUBBLK
  if (blk <= 0) or (slen <= blk + blk // 2):
    edges = [0, slen]
  else:
    nb = (slen + blk - 1) // blk
    edges = [(i * slen) // nb for i in range(nb + 1)]
  for a, b in zip(edges[:-1], edges[1:]):
    ao_c, c_c = _drop_zero_ao_rows(ao_act[:, :, a:b], coeffs_nz)
    if need_hess:
      _contract_qtaim_core(ao_c, c_c, occups, True, rho_out[a:b], grad_out[a:b], hess_out[a:b], g_out[a:b])
    else:
      _contract_qtaim_core(ao_c, c_c, occups, False, rho_out[a:b], grad_out[a:b], None, None)


def _contract_qtaim_core(ao_act, coeffs_nz, occups, need_hess, rho_out, grad_out, hess_out, g_out):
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
    occups, coeffs_arr = expand_real_density_components(occups, coeffs_sorted, orb.eps)
    if (occups.size == 0):
      return (rho, grad, hess, g_kin) if need_hess else (rho, grad)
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
  if need_hess:
    qtaim_gpu_min_pts = max(256, min(2048, (2048 * 96) // nnz))
  else:
    qtaim_gpu_min_pts = max(512, min(4096, (4096 * 96) // nnz)) if has_numba else max(512, min(2048, (2048 * 96) // nnz))
  if ((backend in ('cupy', 'torch')) and (npts >= qtaim_gpu_min_pts)):
    gpu = _GPUAdapter(backend)
    c_g = gpu.asarray(coeffs_nz, 'float64')
    w_g = gpu.asarray(occups, 'float64')[:, None]
    w2_g = 2.0 * w_g
    nnz = active_idx.size
    eff_rows = max(1, int(nnz)) if (backend == 'cupy') else max(1, nbas)
    chunk_pts = max(4096, min(npts, (128 * (2 ** 20)) // max(1, (ncomp * eff_rows + ncomp * nmo) * 8)))
    for p0 in range(0, npts, chunk_pts):
      if interrupt:
        break
      p1 = min(p0 + chunk_pts, npts)
      xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
      ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
      zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
      ao_act = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, active_bf, active_idx, der)
      M_g = gpu.matmul(c_g[None, :, :], ao_act)
      m0 = M_g[0]
      mx = M_g[1]
      my = M_g[2]
      mz = M_g[3]
      wm0 = w2_g * m0
      r_g = (w_g * m0 * m0).sum(axis=0)
      gx_g = (wm0 * mx).sum(axis=0)
      gy_g = (wm0 * my).sum(axis=0)
      gz_g = (wm0 * mz).sum(axis=0)
      if need_hess:
        mxx = M_g[4]
        mxy = M_g[5]
        mxz = M_g[6]
        myy = M_g[7]
        myz = M_g[8]
        mzz = M_g[9]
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
    nk = _get_numba_kernels()
    if (not _compiled_ready['numba']):
      _compiled_ready['numba'] = True
    nb_contract_q = nk['contract_qtaim_slice']
    dummy_h = np.empty((0, 3, 3), dtype=np.float64)
    dummy_g = np.empty(0, dtype=np.float64)
    cpu_budget = max(64, min(256, 32 * threads)) * (2 ** 20)
    chunk_pts = max(2048, min(npts, cpu_budget // max(1, ncomp * nnz * 8)))
    ao_buf = np.empty((ncomp, nnz, min(chunk_pts, npts)), dtype=np.float64)
    for p0 in range(0, npts, chunk_pts):
      if interrupt:
        break
      p1 = min(p0 + chunk_pts, npts)
      blen = p1 - p0
      ao_sub = ao_buf[:, :, :blen]
      ok = _call_numba_eval_ao(cb, x_flat[p0:p1], y_flat[p0:p1], z_flat[p0:p1], der, active_bf, ao_sub, threads, interrupt=interrupt, compact=True)
      if (not ok):
        break
      if (blen <= 256):
        nb_contract_q(
          ao_sub, 0, blen, p0, coeffs_nz, occups, bool(need_hess),
          rho, grad, hess if need_hess else dummy_h, g_kin if need_hess else dummy_g
        )
        continue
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


def _rho_core(ao_s, c_s, w_vec):
  mv = np.dot(c_s, ao_s[0])
  return np.dot(w_vec, mv * mv)


def _lapl_core(ao_s, c_s, w_vec):
  m0 = np.dot(c_s, ao_s[0])
  mx = np.dot(c_s, ao_s[1])
  my = np.dot(c_s, ao_s[2])
  mz = np.dot(c_s, ao_s[3])
  ml = np.dot(c_s, ao_s[4])
  return np.dot(w_vec, mx * mx + my * my + mz * mz + m0 * ml)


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
    eff_rows = max(1, int(nnz)) if (backend == 'cupy') else max(1, nbas)
    chunk_pts = max(8192, min(npts, (192 * (2 ** 20)) // max(1, (ncomp * eff_rows + ncomp * nmo) * 8)))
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
      ao_act = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, active_bf, active_idx, der)
      if lapl:
        M_g = gpu.matmul(c_g[None, :, :], ao_act)
        m0, mx, my, mz, ml = M_g[0], M_g[1], M_g[2], M_g[3], M_g[4]
        d_g = (w_g * (mx * mx + my * my + mz * mz + m0 * ml)).sum(axis=0)
      else:
        ao0_g = ao_act[0]
        mo_g = gpu.matmul(c_g, ao0_g)
        d_g = (w_g * mo_g * mo_g).sum(axis=0)
      out[p0:p1] = gpu.to_numpy(d_g)
    return out

  w_vec = (2.0 * occups) if lapl else occups
  if (backend == 'numba') or ((backend in ('cupy', 'torch')) and has_numba):
    _get_numba_kernels()
    chunk = 32768
    nchunks = max(1, (npts + chunk - 1) // chunk)
    ao_buf = np.empty((ncomp, max(1, nnz), min(chunk, npts)), dtype=np.float64)
    single_c_max = max(512, min(4096, (4096 * 128) // max(1, nnz)))
    for ci, start in enumerate(range(0, npts, chunk), 1):
      if bool(interrupt):
        break
      if (callback is not None):
        lbl = 'Laplacian' if lapl else 'density'
        callback('Computing {0}: {1}/{2} ...'.format(lbl, ci, nchunks))
      end = min(npts, start + chunk)
      slen = end - start
      ao_sub = ao_buf[:, :, :slen]
      ok = _call_numba_eval_ao(cb, x_flat[start:end], y_flat[start:end], z_flat[start:end], der, active_bf, ao_sub, threads, interrupt=interrupt, compact=True)
      if (not ok):
        break
      if lapl:
        def _lapl_slice(ao_s):
          return _map_subblocks(_lapl_core, ao_s, coeffs_nz, w_vec)
        if ((slen <= single_c_max) or (threads <= 1)):
          with _limit_blas_threads(1):
            out[start:end] = _lapl_slice(ao_sub)
        else:
          c_blk = max(512, (slen + max(1, threads) - 1) // max(1, threads))
          _run_numpy_slices(slen, threads, lambda s0, s1, _st=start, _ao=ao_sub: out.__setitem__(slice(_st + s0, _st + s1), _lapl_slice(_ao[:, :, s0:s1])), interrupt=interrupt, blk=c_blk)
      else:
        if ((slen <= single_c_max) or (threads <= 1)):
          with _limit_blas_threads(1):
            out[start:end] = _map_subblocks(_rho_core, ao_sub, coeffs_nz, w_vec)
        else:
          c_blk = max(512, (slen + max(1, threads) - 1) // max(1, threads))
          def _rho_fn(s0, s1, _st=start, _ao=ao_sub):
            out[_st + s0:_st + s1] = _map_subblocks(_rho_core, _ao[:, :, s0:s1], coeffs_nz, w_vec)
          _run_numpy_slices(slen, threads, _rho_fn, interrupt=interrupt, blk=c_blk)
    return out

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
      m0 = np.dot(coeffs_nz, ao_act[0])
      mx = np.dot(coeffs_nz, ao_act[1])
      my = np.dot(coeffs_nz, ao_act[2])
      mz = np.dot(coeffs_nz, ao_act[3])
      ml = np.dot(coeffs_nz, ao_act[4])
      out[start:end] = np.dot(w_vec, mx * mx + my * my + mz * mz + m0 * ml)
    else:
      ao0 = ao[0] if (nnz == ao.shape[1]) else ao[0, active_idx, :]
      mo_vals = np.dot(coeffs_nz, ao0)
      out[start:end] = np.dot(w_vec, mo_vals * mo_vals)
  return out


_UEG_C_UNPOL = 0.3 * ((3.0 * (math.pi ** 2)) ** (2.0 / 3.0))
_UEG_C_POL = 0.3 * ((6.0 * (math.pi ** 2)) ** (2.0 / 3.0))


def _contract_spin_channel_slice(ao_act, coeffs_nz, occups, is_complex=False):
  return _map_subblocks(_contract_spin_channel_slice_core, ao_act, coeffs_nz, occups, is_complex=is_complex)


def _contract_spin_channel_slice_core(ao_act, coeffs_nz, occups, is_complex=False):
  slen = ao_act.shape[2]
  if (slen <= 0) or (occups.size == 0) or (coeffs_nz.size == 0):
    z = np.zeros(slen, dtype=np.float64)
    return (z, z, z)
  if (not is_complex):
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
  m_orb = occups.size
  m0 = np.dot(coeffs_nz, ao_act[0])
  mx = np.dot(coeffs_nz, ao_act[1])
  my = np.dot(coeffs_nz, ao_act[2])
  mz = np.dot(coeffs_nz, ao_act[3])
  m0_r, m0_i = m0[:m_orb], m0[m_orb:]
  mx_r, mx_i = mx[:m_orb], mx[m_orb:]
  my_r, my_i = my[:m_orb], my[m_orb:]
  mz_r, mz_i = mz[:m_orb], mz[m_orb:]
  w2 = 2.0 * occups
  rho_c = np.dot(occups, m0_r * m0_r + m0_i * m0_i)
  gx_c = np.dot(w2, m0_r * mx_r + m0_i * mx_i)
  gy_c = np.dot(w2, m0_r * my_r + m0_i * my_i)
  gz_c = np.dot(w2, m0_r * mz_r + m0_i * mz_i)
  jx_c = np.dot(occups, m0_r * mx_i - m0_i * mx_r)
  jy_c = np.dot(occups, m0_r * my_i - m0_i * my_r)
  jz_c = np.dot(occups, m0_r * mz_i - m0_i * mz_r)
  grad2_eff = (gx_c * gx_c + gy_c * gy_c + gz_c * gz_c) + 4.0 * (jx_c * jx_c + jy_c * jy_c + jz_c * jz_c)
  tau_c = 0.5 * np.dot(occups, mx_r * mx_r + my_r * my_r + mz_r * mz_r + mx_i * mx_i + my_i * my_i + mz_i * mz_i)
  return (rho_c, grad2_eff, tau_c)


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
  cf_a_raw = np.asarray(chan_a[1])
  cplx_a = (occ_a.size > 0) and is_complex_array(cf_a_raw, orb.eps)
  cf_a = np.asarray(cf_a_raw, dtype=(np.complex128 if cplx_a else np.float64)) if (occ_a.size > 0) else np.zeros((0, 0), dtype=np.float64)
  if is_polarized and (chan_b is not None):
    occ_b = np.asarray(chan_b[0], dtype=np.float64)
    cf_b_raw = np.asarray(chan_b[1])
    cplx_b = (occ_b.size > 0) and is_complex_array(cf_b_raw, orb.eps)
    cf_b = np.asarray(cf_b_raw, dtype=(np.complex128 if cplx_b else np.float64)) if (occ_b.size > 0) else np.zeros((0, 0), dtype=np.float64)
  else:
    is_polarized = False
    cplx_b = False
    occ_b = np.zeros(0, dtype=np.float64)
    cf_b = np.zeros((0, 0), dtype=np.float64)

  if (occ_a.size == 0) and (occ_b.size == 0):
    return (elf_out, lol_out)

  cb = get_compiled_basis(orb)
  nbas = cb.nbas
  act_a = (
    (np.any(np.abs(cf_a.real) > orb.eps, axis=0) | np.any(np.abs(cf_a.imag) > orb.eps, axis=0))
    if cplx_a else (np.any(np.abs(cf_a) > orb.eps, axis=0) if (occ_a.size > 0) else np.zeros(nbas, dtype=np.bool_))
  )
  act_b = (
    (np.any(np.abs(cf_b.real) > orb.eps, axis=0) | np.any(np.abs(cf_b.imag) > orb.eps, axis=0))
    if cplx_b else (np.any(np.abs(cf_b) > orb.eps, axis=0) if (is_polarized and (occ_b.size > 0)) else np.zeros(nbas, dtype=np.bool_))
  )
  active_bf = act_a | act_b
  active_idx = np.flatnonzero(active_bf).astype(np.int32)
  nnz = int(active_idx.size)
  if (nnz == 0):
    return (elf_out, lol_out)

  if (occ_a.size > 0):
    cf_a_nz = (
      np.ascontiguousarray(np.vstack((cf_a.real[:, active_idx], cf_a.imag[:, active_idx])), dtype=np.float64)
      if cplx_a else np.ascontiguousarray(cf_a[:, active_idx], dtype=np.float64)
    )
  else:
    cf_a_nz = np.zeros((0, nnz), dtype=np.float64)

  if (is_polarized and (occ_b.size > 0)):
    cf_b_nz = (
      np.ascontiguousarray(np.vstack((cf_b.real[:, active_idx], cf_b.imag[:, active_idx])), dtype=np.float64)
      if cplx_b else np.ascontiguousarray(cf_b[:, active_idx], dtype=np.float64)
    )
  else:
    cf_b_nz = np.zeros((0, nnz), dtype=np.float64)

  backend, _ = ensure_backend_ready(orb, callback=callback)
  threads = _config['threads']
  has_numba = _probe_numba()['available']
  gpu_min_pts = max(512, min(4096, (4096 * 96) // nnz)) if has_numba else max(512, min(2048, (2048 * 96) // nnz))

  x_flat = np.ascontiguousarray(pts_2d[:, 0], dtype=np.float64)
  y_flat = np.ascontiguousarray(pts_2d[:, 1], dtype=np.float64)
  z_flat = np.ascontiguousarray(pts_2d[:, 2], dtype=np.float64)

  if ((backend in ('cupy', 'torch')) and (npts >= gpu_min_pts)):
    gpu = _GPUAdapter(backend)
    ca_g = gpu.asarray(cf_a_nz, 'float64') if (occ_a.size > 0) else None
    wa_g = gpu.asarray(occ_a, 'float64')[:, None] if (occ_a.size > 0) else None
    wa2_g = (2.0 * wa_g) if (wa_g is not None) else None
    cb_g = gpu.asarray(cf_b_nz, 'float64') if (is_polarized and (occ_b.size > 0)) else None
    wb_g = gpu.asarray(occ_b, 'float64')[:, None] if (is_polarized and (occ_b.size > 0)) else None
    wb2_g = (2.0 * wb_g) if (wb_g is not None) else None
    nmo_tot = int(cf_a_nz.shape[0] + cf_b_nz.shape[0])
    eff_rows = max(1, int(nnz)) if (backend == 'cupy') else max(1, nbas)
    chunk_pts = max(4096, min(npts, (160 * (2 ** 20)) // max(1, (4 * eff_rows + 4 * nmo_tot) * 8)))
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
      ao_act = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, active_bf, active_idx, 1)

      if (ca_g is not None):
        Ma_g = gpu.matmul(ca_g[None, :, :], ao_act)
        if (not cplx_a):
          m0, mx, my, mz = Ma_g[0], Ma_g[1], Ma_g[2], Ma_g[3]
          wm0 = wa2_g * m0
          ra_g = (wa_g * m0 * m0).sum(axis=0)
          gx_g = (wm0 * mx).sum(axis=0)
          gy_g = (wm0 * my).sum(axis=0)
          gz_g = (wm0 * mz).sum(axis=0)
          g2a_g = gx_g * gx_g + gy_g * gy_g + gz_g * gz_g
          ta_g = (0.5 * wa_g * (mx * mx + my * my + mz * mz)).sum(axis=0)
        else:
          ma_n = occ_a.size
          m0_r, m0_i = Ma_g[0, :ma_n, :], Ma_g[0, ma_n:, :]
          mx_r, mx_i = Ma_g[1, :ma_n, :], Ma_g[1, ma_n:, :]
          my_r, my_i = Ma_g[2, :ma_n, :], Ma_g[2, ma_n:, :]
          mz_r, mz_i = Ma_g[3, :ma_n, :], Ma_g[3, ma_n:, :]
          ra_g = (wa_g * (m0_r * m0_r + m0_i * m0_i)).sum(axis=0)
          gx_g = (wa2_g * (m0_r * mx_r + m0_i * mx_i)).sum(axis=0)
          gy_g = (wa2_g * (m0_r * my_r + m0_i * my_i)).sum(axis=0)
          gz_g = (wa2_g * (m0_r * mz_r + m0_i * mz_i)).sum(axis=0)
          jx_g = (wa_g * (m0_r * mx_i - m0_i * mx_r)).sum(axis=0)
          jy_g = (wa_g * (m0_r * my_i - m0_i * my_r)).sum(axis=0)
          jz_g = (wa_g * (m0_r * mz_i - m0_i * mz_r)).sum(axis=0)
          g2a_g = (gx_g * gx_g + gy_g * gy_g + gz_g * gz_g) + 4.0 * (jx_g * jx_g + jy_g * jy_g + jz_g * jz_g)
          ta_g = (0.5 * wa_g * (mx_r * mx_r + my_r * my_r + mz_r * mz_r + mx_i * mx_i + my_i * my_i + mz_i * mz_i)).sum(axis=0)
        pa = gpu.to_numpy(gpu.stack([ra_g, g2a_g, ta_g], axis=0))
        ra_np, g2a_np, ta_np = pa[0], pa[1], pa[2]
      else:
        ra_np = np.zeros(blen, dtype=np.float64)
        g2a_np = ra_np
        ta_np = ra_np

      if is_polarized:
        if (cb_g is not None):
          Mb_g = gpu.matmul(cb_g[None, :, :], ao_act)
          if (not cplx_b):
            m0, mx, my, mz = Mb_g[0], Mb_g[1], Mb_g[2], Mb_g[3]
            wm0 = wb2_g * m0
            rb_g = (wb_g * m0 * m0).sum(axis=0)
            gx_g = (wm0 * mx).sum(axis=0)
            gy_g = (wm0 * my).sum(axis=0)
            gz_g = (wm0 * mz).sum(axis=0)
            g2b_g = gx_g * gx_g + gy_g * gy_g + gz_g * gz_g
            tb_g = (0.5 * wb_g * (mx * mx + my * my + mz * mz)).sum(axis=0)
          else:
            mb_n = occ_b.size
            m0_r, m0_i = Mb_g[0, :mb_n, :], Mb_g[0, mb_n:, :]
            mx_r, mx_i = Mb_g[1, :mb_n, :], Mb_g[1, mb_n:, :]
            my_r, my_i = Mb_g[2, :mb_n, :], Mb_g[2, mb_n:, :]
            mz_r, mz_i = Mb_g[3, :mb_n, :], Mb_g[3, mb_n:, :]
            rb_g = (wb_g * (m0_r * m0_r + m0_i * m0_i)).sum(axis=0)
            gx_g = (wb2_g * (m0_r * mx_r + m0_i * mx_i)).sum(axis=0)
            gy_g = (wb2_g * (m0_r * my_r + m0_i * my_i)).sum(axis=0)
            gz_g = (wb2_g * (m0_r * mz_r + m0_i * mz_i)).sum(axis=0)
            jx_g = (wb_g * (m0_r * mx_i - m0_i * mx_r)).sum(axis=0)
            jy_g = (wb_g * (m0_r * my_i - m0_i * my_r)).sum(axis=0)
            jz_g = (wb_g * (m0_r * mz_i - m0_i * mz_r)).sum(axis=0)
            g2b_g = (gx_g * gx_g + gy_g * gy_g + gz_g * gz_g) + 4.0 * (jx_g * jx_g + jy_g * jy_g + jz_g * jz_g)
            tb_g = (0.5 * wb_g * (mx_r * mx_r + my_r * my_r + mz_r * mz_r + mx_i * mx_i + my_i * my_i + mz_i * mz_i)).sum(axis=0)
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
        ra_np, g2a_np, ta_np = _contract_spin_channel_slice(ao_act, cf_a_nz, occ_a, is_complex=cplx_a)
        if is_polarized:
          rb_np, g2b_np, tb_np = _contract_spin_channel_slice(ao_act, cf_b_nz, occ_b, is_complex=cplx_b)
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
        ra_np[s0:s1], g2a_np[s0:s1], ta_np[s0:s1] = _contract_spin_channel_slice(_ao[:, :, s0:s1], cf_a_nz, occ_a, is_complex=cplx_a)
        if is_polarized:
          rb_np[s0:s1], g2b_np[s0:s1], tb_np[s0:s1] = _contract_spin_channel_slice(_ao[:, :, s0:s1], cf_b_nz, occ_b, is_complex=cplx_b)
      _run_numpy_slices(slen, threads, _c_fn, interrupt=interrupt, blk=c_blk)

    elf_out[start:end], lol_out[start:end] = _elf_lol_from_channel_summaries(
      ra_np, g2a_np, ta_np, rb_np, g2b_np, tb_np, is_polarized, elf_reg
    )
  return (elf_out, lol_out)


_RDG_COEFF = 1.0 / (2.0 * ((3.0 * (math.pi ** 2)) ** (1.0 / 3.0)))
_NCI_SENTINEL = 100.0
_TWO_PI_OVER_3 = 2.0 * math.pi / 3.0


def nci_and_iri_from_rho_grad(rho, grad_norm, rho_cutoff=0.05, iri_a=1.1, return_raw_nci=False):
  rho_arr = np.asarray(rho, dtype=np.float64)
  orig_shape = rho_arr.shape
  r_flat = np.ascontiguousarray(rho_arr.ravel(), dtype=np.float64)
  g_flat = np.ascontiguousarray(np.asarray(grad_norm, dtype=np.float64).ravel(), dtype=np.float64)
  n = r_flat.shape[0]
  if (n == 0):
    s = np.full(orig_shape, _NCI_SENTINEL, dtype=np.float64)
    if return_raw_nci:
      return (s, s.copy(), s.copy())
    return (s, s.copy())

  has_cut = (rho_cutoff is not None) and (float(rho_cutoff) > 0.0)
  cut_val = float(rho_cutoff) if has_cut else 0.0
  a_val = float(iri_a)

  if (_config['backend'] != 'numpy') and _probe_numba()['available']:
    nb_fn = _get_numba_kernels()['nci_iri_slice']
    nci_flat = np.empty(n, dtype=np.float64)
    iri_flat = np.empty(n, dtype=np.float64)
    raw_flat = np.empty(n, dtype=np.float64) if return_raw_nci else np.empty(0, dtype=np.float64)
    threads = _config['threads']
    if (n <= 16384) or (threads <= 1):
      nb_fn(r_flat, g_flat, 0, n, _RDG_COEFF, _NCI_SENTINEL, has_cut, cut_val, a_val, True, True, bool(return_raw_nci), nci_flat, iri_flat, raw_flat)
    else:
      blk = max(8192, (n + max(1, threads) - 1) // max(1, threads))
      _run_numpy_slices(
        n, threads,
        lambda p0, p1: nb_fn(r_flat, g_flat, int(p0), int(p1), _RDG_COEFF, _NCI_SENTINEL, has_cut, cut_val, a_val, True, True, bool(return_raw_nci), nci_flat, iri_flat, raw_flat),
        blk=blk, use_blas=False
      )
    nci = nci_flat.reshape(orig_shape)
    iri = iri_flat.reshape(orig_shape)
    if return_raw_nci:
      return (nci, iri, raw_flat.reshape(orig_shape))
    return (nci, iri)

  nci_raw = nci_from_rho_grad(rho_arr, grad_norm, rho_cutoff=None)
  if has_cut:
    nci = np.where(rho_arr > cut_val, _NCI_SENTINEL, nci_raw)
  else:
    nci = nci_raw.copy() if return_raw_nci else nci_raw
  iri = iri_from_rho_grad(rho_arr, grad_norm, a=a_val)
  if return_raw_nci:
    return (nci, iri, nci_raw)
  return (nci, iri)


def nci_from_rho_grad(rho, grad_norm, rho_cutoff=0.05):
  rho_arr = np.asarray(rho, dtype=np.float64)
  gn_arr = np.asarray(grad_norm, dtype=np.float64)
  has_cut = (rho_cutoff is not None) and (float(rho_cutoff) > 0.0)
  cut_val = float(rho_cutoff) if has_cut else 0.0
  if (_config['backend'] != 'numpy') and _probe_numba()['available'] and (rho_arr.size >= 256):
    r_flat = np.ascontiguousarray(rho_arr.ravel(), dtype=np.float64)
    g_flat = np.ascontiguousarray(gn_arr.ravel(), dtype=np.float64)
    n = r_flat.shape[0]
    out_flat = np.empty(n, dtype=np.float64)
    dummy = np.empty(0, dtype=np.float64)
    nb_fn = _get_numba_kernels()['nci_iri_slice']
    threads = _config['threads']
    if (n <= 16384) or (threads <= 1):
      nb_fn(r_flat, g_flat, 0, n, _RDG_COEFF, _NCI_SENTINEL, has_cut, cut_val, 1.1, True, False, False, out_flat, dummy, dummy)
    else:
      blk = max(8192, (n + max(1, threads) - 1) // max(1, threads))
      _run_numpy_slices(
        n, threads,
        lambda p0, p1: nb_fn(r_flat, g_flat, int(p0), int(p1), _RDG_COEFF, _NCI_SENTINEL, has_cut, cut_val, 1.1, True, False, False, out_flat, dummy, dummy),
        blk=blk, use_blas=False
      )
    return out_flat.reshape(rho_arr.shape)
  out = np.full(rho_arr.shape, _NCI_SENTINEL, dtype=np.float64)
  mask = (rho_arr > 1e-12)
  if has_cut:
    mask = mask & (rho_arr <= cut_val)
  if np.any(mask):
    out[mask] = np.minimum(_NCI_SENTINEL, _RDG_COEFF * gn_arr[mask] / np.power(rho_arr[mask], 4.0 / 3.0))
  return out


def iri_from_rho_grad(rho, grad_norm, a=1.1):
  rho_arr = np.asarray(rho, dtype=np.float64)
  gn_arr = np.asarray(grad_norm, dtype=np.float64)
  a_val = float(a)
  if (_config['backend'] != 'numpy') and _probe_numba()['available'] and (rho_arr.size >= 256):
    r_flat = np.ascontiguousarray(rho_arr.ravel(), dtype=np.float64)
    g_flat = np.ascontiguousarray(gn_arr.ravel(), dtype=np.float64)
    n = r_flat.shape[0]
    out_flat = np.empty(n, dtype=np.float64)
    dummy = np.empty(0, dtype=np.float64)
    nb_fn = _get_numba_kernels()['nci_iri_slice']
    threads = _config['threads']
    if (n <= 16384) or (threads <= 1):
      nb_fn(r_flat, g_flat, 0, n, _RDG_COEFF, _NCI_SENTINEL, False, 0.0, a_val, False, True, False, dummy, out_flat, dummy)
    else:
      blk = max(8192, (n + max(1, threads) - 1) // max(1, threads))
      _run_numpy_slices(
        n, threads,
        lambda p0, p1: nb_fn(r_flat, g_flat, int(p0), int(p1), _RDG_COEFF, _NCI_SENTINEL, False, 0.0, a_val, False, True, False, dummy, out_flat, dummy),
        blk=blk, use_blas=False
      )
    return out_flat.reshape(rho_arr.shape)
  out = np.full(rho_arr.shape, _NCI_SENTINEL, dtype=np.float64)
  mask = (rho_arr > 1e-12)
  if np.any(mask):
    out[mask] = np.minimum(_NCI_SENTINEL, gn_arr[mask] / np.power(rho_arr[mask], a_val))
  return out


def hessian_middle_eigenvalue_packed(hxx, hxy, hxz, hyy, hyz, hzz):
  hxx = np.asarray(hxx, dtype=np.float64)
  hxy = np.asarray(hxy, dtype=np.float64)
  hxz = np.asarray(hxz, dtype=np.float64)
  hyy = np.asarray(hyy, dtype=np.float64)
  hyz = np.asarray(hyz, dtype=np.float64)
  hzz = np.asarray(hzz, dtype=np.float64)
  p1 = hxy * hxy + hxz * hxz + hyz * hyz
  q = (hxx + hyy + hzz) * (1.0 / 3.0)
  dxx = hxx - q
  dyy = hyy - q
  dzz = hzz - q
  p2 = dxx * dxx + dyy * dyy + dzz * dzz + 2.0 * p1
  p = np.sqrt(np.maximum(p2 * (1.0 / 6.0), 0.0))
  lam2 = np.array(q, dtype=np.float64, copy=True)
  nz = (p > 1e-30 * np.maximum(1.0, np.abs(q)))
  if np.any(nz):
    inv_p = 1.0 / p[nz]
    bxx = dxx[nz] * inv_p
    byy = dyy[nz] * inv_p
    bzz = dzz[nz] * inv_p
    bxy = hxy[nz] * inv_p
    bxz = hxz[nz] * inv_p
    byz = hyz[nz] * inv_p
    det_b = (
      bxx * (byy * bzz - byz * byz)
      - bxy * (bxy * bzz - byz * bxz)
      + bxz * (bxy * byz - byy * bxz)
    )
    r = np.clip(0.5 * det_b, -1.0, 1.0)
    phi = np.arccos(r) * (1.0 / 3.0)
    lam2[nz] = q[nz] + 2.0 * p[nz] * np.cos(phi - _TWO_PI_OVER_3)
  return lam2


def hessian_middle_eigenvalue(hess):
  h = np.asarray(hess, dtype=np.float64)
  return hessian_middle_eigenvalue_packed(
    h[..., 0, 0], h[..., 0, 1], h[..., 0, 2],
    h[..., 1, 1], h[..., 1, 2], h[..., 2, 2],
  )


def sign_lambda2_rho_from_packed(rho, hxx, hxy, hxz, hyy, hyz, hzz, _allow_threads=True):
  rho_arr = np.asarray(rho, dtype=np.float64)
  if (_config['backend'] != 'numpy') and _probe_numba()['available'] and (rho_arr.size >= 64):
    r_flat = np.ascontiguousarray(rho_arr.ravel(), dtype=np.float64)
    n = r_flat.shape[0]
    out_flat = np.empty(n, dtype=np.float64)
    nb_fn = _get_numba_kernels()['sign_lambda2_rho_slice']
    hxx_f = np.ascontiguousarray(np.asarray(hxx, dtype=np.float64).ravel())
    hxy_f = np.ascontiguousarray(np.asarray(hxy, dtype=np.float64).ravel())
    hxz_f = np.ascontiguousarray(np.asarray(hxz, dtype=np.float64).ravel())
    hyy_f = np.ascontiguousarray(np.asarray(hyy, dtype=np.float64).ravel())
    hyz_f = np.ascontiguousarray(np.asarray(hyz, dtype=np.float64).ravel())
    hzz_f = np.ascontiguousarray(np.asarray(hzz, dtype=np.float64).ravel())
    threads = _config['threads'] if _allow_threads else 1
    if (n <= 8192) or (threads <= 1):
      nb_fn(r_flat, hxx_f, hxy_f, hxz_f, hyy_f, hyz_f, hzz_f, 0, n, _TWO_PI_OVER_3, out_flat)
    else:
      blk = max(4096, (n + max(1, threads) - 1) // max(1, threads))
      _run_numpy_slices(
        n, threads,
        lambda p0, p1: nb_fn(r_flat, hxx_f, hxy_f, hxz_f, hyy_f, hyz_f, hzz_f, int(p0), int(p1), _TWO_PI_OVER_3, out_flat),
        blk=blk, use_blas=False
      )
    return out_flat.reshape(rho_arr.shape)
  rho_pos = np.maximum(rho_arr, 0.0)
  out = np.zeros_like(rho_pos)
  m = (rho_pos > 1e-12)
  if np.any(m):
    lam2 = hessian_middle_eigenvalue_packed(
      np.asarray(hxx)[m], np.asarray(hxy)[m], np.asarray(hxz)[m],
      np.asarray(hyy)[m], np.asarray(hyz)[m], np.asarray(hzz)[m],
    )
    out[m] = np.where(lam2 < 0.0, -rho_pos[m], np.where(lam2 > 0.0, rho_pos[m], 0.0))
  return out


def _gpu_sign_lambda2_rho_from_packed(gpu, r_g, hxx, hxy, hxz, hyy, hyz, hzz):
  rho_pos = gpu.maximum(r_g, 0.0)
  p1 = hxy * hxy + hxz * hxz + hyz * hyz
  q = (hxx + hyy + hzz) * (1.0 / 3.0)
  dxx = hxx - q
  dyy = hyy - q
  dzz = hzz - q
  p2 = dxx * dxx + dyy * dyy + dzz * dzz + 2.0 * p1
  p = gpu.sqrt(gpu.maximum(p2 * (1.0 / 6.0), 0.0))
  thr = 1.0e-30 * gpu.maximum(gpu.abs(q), 1.0)
  nz = (p > thr)
  safe_p = gpu.where(nz, p, 1.0)
  inv_p = 1.0 / safe_p
  bxx = dxx * inv_p
  byy = dyy * inv_p
  bzz = dzz * inv_p
  bxy = hxy * inv_p
  bxz = hxz * inv_p
  byz = hyz * inv_p
  det_b = (
    bxx * (byy * bzz - byz * byz)
    - bxy * (bxy * bzz - byz * bxz)
    + bxz * (bxy * byz - byy * bxz)
  )
  r = gpu.clip(0.5 * det_b, -1.0, 1.0)
  phi = gpu.arccos(r) * (1.0 / 3.0)
  lam2 = gpu.where(nz, q + 2.0 * p * gpu.cos(phi - _TWO_PI_OVER_3), q)
  signed_r = gpu.where(lam2 < 0.0, -rho_pos, gpu.where(lam2 > 0.0, rho_pos, 0.0))
  return gpu.where(rho_pos > 1.0e-12, signed_r, 0.0)


def sign_lambda2_rho_from_hess(rho, hess):
  h = np.asarray(hess, dtype=np.float64)
  return sign_lambda2_rho_from_packed(
    rho,
    h[..., 0, 0], h[..., 0, 1], h[..., 0, 2],
    h[..., 1, 1], h[..., 1, 2], h[..., 2, 2],
  )


def _contract_rho_grad_norm_slice(ao_act, coeffs_nz, occups):
  return _map_subblocks(_contract_rho_grad_norm_slice_core, ao_act, coeffs_nz, occups)


def _contract_rho_grad_norm_slice_core(ao_act, coeffs_nz, occups):
  slen = ao_act.shape[2]
  if (slen <= 0) or (occups.size == 0) or (coeffs_nz.size == 0):
    z = np.zeros(slen, dtype=np.float64)
    return (z, z.copy())
  m0 = np.dot(coeffs_nz, ao_act[0])
  mx = np.dot(coeffs_nz, ao_act[1])
  my = np.dot(coeffs_nz, ao_act[2])
  mz = np.dot(coeffs_nz, ao_act[3])
  w2 = 2.0 * occups
  rho_s = np.dot(occups, m0 * m0)
  gx_s = np.dot(w2, m0 * mx)
  gy_s = np.dot(w2, m0 * my)
  gz_s = np.dot(w2, m0 * mz)
  gn_s = np.sqrt(gx_s * gx_s + gy_s * gy_s + gz_s * gz_s)
  return (rho_s, gn_s)


def eval_qtaim_rho_and_grad_norm(orb, pts, occups, active_bf, active_idx, coeffs_nz,
                                 callback=None, interrupt=False):
  pts_2d = np.ascontiguousarray(np.asarray(pts, dtype=np.float64).reshape(-1, 3), dtype=np.float64)
  npts = pts_2d.shape[0]
  rho_out = np.zeros(npts, dtype=np.float64)
  gn_out = np.zeros(npts, dtype=np.float64)
  if (npts == 0):
    return (rho_out, gn_out)
  occups = np.asarray(occups, dtype=np.float64)
  if (occups.size == 0) or (active_idx.size == 0):
    return (rho_out, gn_out)

  cb = get_compiled_basis(orb)
  nbas = cb.nbas
  nmo = coeffs_nz.shape[0]
  nnz = int(active_idx.size)

  backend, _ = ensure_backend_ready(orb, callback=callback)
  threads = _config['threads']
  has_numba = _probe_numba()['available']
  gpu_min_pts = max(512, min(4096, (4096 * 96) // max(1, nnz))) if has_numba else max(512, min(2048, (2048 * 96) // max(1, nnz)))

  x_flat = np.ascontiguousarray(pts_2d[:, 0], dtype=np.float64)
  y_flat = np.ascontiguousarray(pts_2d[:, 1], dtype=np.float64)
  z_flat = np.ascontiguousarray(pts_2d[:, 2], dtype=np.float64)

  if ((backend in ('cupy', 'torch')) and (npts >= gpu_min_pts)):
    gpu = _GPUAdapter(backend)
    c_g = gpu.asarray(coeffs_nz, 'float64')
    w_g = gpu.asarray(occups, 'float64')[:, None]
    w2_g = 2.0 * w_g
    eff_rows = max(1, nnz) if (backend == 'cupy') else max(1, nbas)
    chunk_pts = max(4096, min(npts, (160 * (2 ** 20)) // max(1, (4 * eff_rows + 4 * nmo) * 8)))
    starts = list(range(0, npts, chunk_pts))
    for ci, p0 in enumerate(starts):
      if bool(interrupt):
        break
      p1 = min(p0 + chunk_pts, npts)
      if (callback is not None):
        callback('Computing NCI/IRI (GPU): {0}/{1} ...'.format(ci + 1, len(starts)))
      xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
      ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
      zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
      ao_act = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, active_bf, active_idx, 1)
      M_g = gpu.matmul(c_g[None, :, :], ao_act)
      m0, mx, my, mz = M_g[0], M_g[1], M_g[2], M_g[3]
      wm0 = w2_g * m0
      r_g = (w_g * m0 * m0).sum(axis=0)
      gx_g = (wm0 * mx).sum(axis=0)
      gy_g = (wm0 * my).sum(axis=0)
      gz_g = (wm0 * mz).sum(axis=0)
      gn_g = gpu.sqrt(gpu.maximum(gx_g * gx_g + gy_g * gy_g + gz_g * gz_g, 0.0))
      packed = gpu.to_numpy(gpu.stack([r_g, gn_g], axis=0))
      rho_out[p0:p1] = packed[0]
      gn_out[p0:p1] = packed[1]
    return (rho_out, gn_out)

  if (backend == 'numba') or ((backend in ('cupy', 'torch')) and has_numba):
    _get_numba_kernels()
    chunk = 32768
    nchunks = max(1, (npts + chunk - 1) // chunk)
    ao_buf = np.empty((4, nnz, min(chunk, npts)), dtype=np.float64)
    single_c_max = max(512, min(4096, (4096 * 128) // max(1, nnz)))
    for ci, start in enumerate(range(0, npts, chunk), 1):
      if bool(interrupt):
        break
      if (callback is not None):
        callback('Computing NCI/IRI: {0}/{1} ...'.format(ci, nchunks))
      end = min(npts, start + chunk)
      slen = end - start
      ao_sub = ao_buf[:, :, :slen]
      ok = _call_numba_eval_ao(cb, x_flat[start:end], y_flat[start:end], z_flat[start:end], 1, active_bf, ao_sub, threads, interrupt=interrupt, compact=True)
      if (not ok):
        break
      if ((slen <= single_c_max) or (threads <= 1)):
        with _limit_blas_threads(1):
          rho_out[start:end], gn_out[start:end] = _contract_rho_grad_norm_slice(ao_sub, coeffs_nz, occups)
      else:
        c_blk = max(512, (slen + max(1, threads) - 1) // max(1, threads))
        def _c_nb_fn(s0, s1, _st=start, _ao=ao_sub):
          rho_out[_st + s0:_st + s1], gn_out[_st + s0:_st + s1] = _contract_rho_grad_norm_slice(
            _ao[:, :, s0:s1], coeffs_nz, occups
          )
        _run_numpy_slices(slen, threads, _c_nb_fn, interrupt=interrupt, blk=c_blk)
    return (rho_out, gn_out)

  # Fused per-worker pure NumPy path (keeps per-worker AO buffer in L3 cache)
  if ((npts <= 2048) or (threads <= 1)):
    loc_ao = np.empty((4, nbas, npts), dtype=np.float64)
    with _limit_blas_threads(1):
      _numpy_eval_ao_slice(cb, x_flat, y_flat, z_flat, active_bf, 1, loc_ao, 0, npts)
      ao_act = loc_ao if (nnz == nbas) else loc_ao[:, active_idx, :]
      rho_out[:], gn_out[:] = _contract_rho_grad_norm_slice(ao_act, coeffs_nz, occups)
    return (rho_out, gn_out)

  w_blk = min(4096, max(512, (npts + max(1, threads) - 1) // max(1, threads)))
  step_pts = max(w_blk * max(1, threads), 32768)
  nchunks = max(1, (npts + step_pts - 1) // step_pts)
  for ci, p0 in enumerate(range(0, npts, step_pts), 1):
    if bool(interrupt):
      break
    if (callback is not None):
      callback('Computing NCI/IRI: {0}/{1} ...'.format(ci, nchunks))
    p1 = min(p0 + step_pts, npts)
    def _np_rg_worker(s0, s1, _p0=p0):
      g0 = _p0 + s0
      g1 = _p0 + s1
      slen = s1 - s0
      loc_ao = np.empty((4, nbas, slen), dtype=np.float64)
      _numpy_eval_ao_slice(cb, x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], active_bf, 1, loc_ao, 0, slen)
      ao_act = loc_ao if (nnz == nbas) else loc_ao[:, active_idx, :]
      rho_out[g0:g1], gn_out[g0:g1] = _contract_rho_grad_norm_slice(ao_act, coeffs_nz, occups)
    ok = _run_numpy_slices(p1 - p0, threads, _np_rg_worker, interrupt=interrupt, blk=w_blk)
    if (not ok):
      break
  return (rho_out, gn_out)


def _contract_sign_lambda2_rho_slice(ao_act, coeffs_nz, occups, _allow_threads=False):
  return _map_subblocks(_contract_sign_lambda2_rho_slice_core, ao_act, coeffs_nz, occups, _allow_threads=_allow_threads)


def _contract_sign_lambda2_rho_slice_core(ao_act, coeffs_nz, occups, _allow_threads=False):
  slen = ao_act.shape[2]
  if (slen <= 0) or (occups.size == 0) or (coeffs_nz.size == 0):
    return np.zeros(slen, dtype=np.float64)
  m0 = np.dot(coeffs_nz, ao_act[0])
  mx = np.dot(coeffs_nz, ao_act[1])
  my = np.dot(coeffs_nz, ao_act[2])
  mz = np.dot(coeffs_nz, ao_act[3])
  mxx = np.dot(coeffs_nz, ao_act[4])
  mxy = np.dot(coeffs_nz, ao_act[5])
  mxz = np.dot(coeffs_nz, ao_act[6])
  myy = np.dot(coeffs_nz, ao_act[7])
  myz = np.dot(coeffs_nz, ao_act[8])
  mzz = np.dot(coeffs_nz, ao_act[9])
  w2 = 2.0 * occups
  wm0 = w2[:, np.newaxis] * m0
  rho_s = np.dot(occups, m0 * m0)
  hxx = np.dot(w2, mx * mx) + np.sum(wm0 * mxx, axis=0)
  hxy = np.dot(w2, mx * my) + np.sum(wm0 * mxy, axis=0)
  hxz = np.dot(w2, mx * mz) + np.sum(wm0 * mxz, axis=0)
  hyy = np.dot(w2, my * my) + np.sum(wm0 * myy, axis=0)
  hyz = np.dot(w2, my * mz) + np.sum(wm0 * myz, axis=0)
  hzz = np.dot(w2, mz * mz) + np.sum(wm0 * mzz, axis=0)
  return sign_lambda2_rho_from_packed(rho_s, hxx, hxy, hxz, hyy, hyz, hzz, _allow_threads=_allow_threads)


def eval_qtaim_sign_lambda2_rho(orb, pts, occups, active_bf, active_idx, coeffs_nz,
                                callback=None, interrupt=False):
  pts_2d = np.ascontiguousarray(np.asarray(pts, dtype=np.float64).reshape(-1, 3), dtype=np.float64)
  npts = pts_2d.shape[0]
  out = np.zeros(npts, dtype=np.float64)
  if (npts == 0):
    return out
  occups = np.asarray(occups, dtype=np.float64)
  if (occups.size == 0) or (active_idx.size == 0):
    return out

  cb = get_compiled_basis(orb)
  nbas = cb.nbas
  nmo = coeffs_nz.shape[0]
  nnz = int(active_idx.size)

  backend, _ = ensure_backend_ready(orb, callback=callback)
  threads = _config['threads']
  has_numba = _probe_numba()['available']
  gpu_min_pts = max(256, min(2048, (2048 * 96) // max(1, nnz)))

  x_flat = np.ascontiguousarray(pts_2d[:, 0], dtype=np.float64)
  y_flat = np.ascontiguousarray(pts_2d[:, 1], dtype=np.float64)
  z_flat = np.ascontiguousarray(pts_2d[:, 2], dtype=np.float64)

  if ((backend in ('cupy', 'torch')) and (npts >= gpu_min_pts)):
    gpu = _GPUAdapter(backend)
    c_g = gpu.asarray(coeffs_nz, 'float64')
    w_g = gpu.asarray(occups, 'float64')[:, None]
    w2_g = 2.0 * w_g
    eff_rows = max(1, nnz) if (backend == 'cupy') else max(1, nbas)
    chunk_pts = max(4096, min(npts, (128 * (2 ** 20)) // max(1, (10 * eff_rows + 10 * nmo) * 8)))
    starts = list(range(0, npts, chunk_pts))
    for ci, p0 in enumerate(starts):
      if bool(interrupt):
        break
      p1 = min(p0 + chunk_pts, npts)
      if (callback is not None):
        callback('Computing sign(λ₂)ρ (GPU): {0}/{1} ...'.format(ci + 1, len(starts)))
      xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
      ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
      zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
      ao_act = _gpu_eval_ao_compact(cb, gpu, xs_g, ys_g, zs_g, active_bf, active_idx, 3)
      M_g = gpu.matmul(c_g[None, :, :], ao_act)
      m0, mx, my, mz = M_g[0], M_g[1], M_g[2], M_g[3]
      mxx, mxy, mxz = M_g[4], M_g[5], M_g[6]
      myy, myz, mzz = M_g[7], M_g[8], M_g[9]
      wm0 = w2_g * m0
      r_g = (w_g * m0 * m0).sum(axis=0)
      hxx_g = (w2_g * mx * mx + wm0 * mxx).sum(axis=0)
      hxy_g = (w2_g * mx * my + wm0 * mxy).sum(axis=0)
      hxz_g = (w2_g * mx * mz + wm0 * mxz).sum(axis=0)
      hyy_g = (w2_g * my * my + wm0 * myy).sum(axis=0)
      hyz_g = (w2_g * my * mz + wm0 * myz).sum(axis=0)
      hzz_g = (w2_g * mz * mz + wm0 * mzz).sum(axis=0)
      sl2r_g = _gpu_sign_lambda2_rho_from_packed(gpu, r_g, hxx_g, hxy_g, hxz_g, hyy_g, hyz_g, hzz_g)
      out[p0:p1] = gpu.to_numpy(sl2r_g)
    return out

  if (backend == 'numba') or ((backend in ('cupy', 'torch')) and has_numba):
    _get_numba_kernels()
    chunk = 16384
    nchunks = max(1, (npts + chunk - 1) // chunk)
    ao_buf = np.empty((10, nnz, min(chunk, npts)), dtype=np.float64)
    single_c_max = max(512, min(4096, (4096 * 128) // max(1, nnz)))
    for ci, start in enumerate(range(0, npts, chunk), 1):
      if bool(interrupt):
        break
      if (callback is not None):
        callback('Computing sign(λ₂)ρ: {0}/{1} ...'.format(ci, nchunks))
      end = min(npts, start + chunk)
      slen = end - start
      ao_sub = ao_buf[:, :, :slen]
      ok = _call_numba_eval_ao(cb, x_flat[start:end], y_flat[start:end], z_flat[start:end], 3, active_bf, ao_sub, threads, interrupt=interrupt, compact=True)
      if (not ok):
        break
      if ((slen <= single_c_max) or (threads <= 1)):
        with _limit_blas_threads(1):
          out[start:end] = _contract_sign_lambda2_rho_slice(ao_sub, coeffs_nz, occups, _allow_threads=False)
      else:
        c_blk = max(512, (slen + max(1, threads) - 1) // max(1, threads))
        def _c_nb_sl(s0, s1, _st=start, _ao=ao_sub):
          out[_st + s0:_st + s1] = _contract_sign_lambda2_rho_slice(_ao[:, :, s0:s1], coeffs_nz, occups, _allow_threads=False)
        _run_numpy_slices(slen, threads, _c_nb_sl, interrupt=interrupt, blk=c_blk)
    return out

  # Fused per-worker pure NumPy path (keeps 10-component AO buffer in L2/L3 cache)
  if ((npts <= 1024) or (threads <= 1)):
    loc_ao = np.empty((10, nbas, npts), dtype=np.float64)
    with _limit_blas_threads(1):
      _numpy_eval_ao_slice(cb, x_flat, y_flat, z_flat, active_bf, 3, loc_ao, 0, npts)
      ao_act = loc_ao if (nnz == nbas) else loc_ao[:, active_idx, :]
      out[:] = _contract_sign_lambda2_rho_slice(ao_act, coeffs_nz, occups, _allow_threads=False)
    return out

  w_blk = min(2048, max(256, (npts + max(1, threads) - 1) // max(1, threads)))
  step_pts = max(w_blk * max(1, threads), 16384)
  nchunks = max(1, (npts + step_pts - 1) // step_pts)
  for ci, p0 in enumerate(range(0, npts, step_pts), 1):
    if bool(interrupt):
      break
    if (callback is not None):
      callback('Computing sign(λ₂)ρ: {0}/{1} ...'.format(ci, nchunks))
    p1 = min(p0 + step_pts, npts)
    def _np_sl_worker(s0, s1, _p0=p0):
      g0 = _p0 + s0
      g1 = _p0 + s1
      slen = s1 - s0
      loc_ao = np.empty((10, nbas, slen), dtype=np.float64)
      _numpy_eval_ao_slice(cb, x_flat[g0:g1], y_flat[g0:g1], z_flat[g0:g1], active_bf, 3, loc_ao, 0, slen)
      ao_act = loc_ao if (nnz == nbas) else loc_ao[:, active_idx, :]
      out[g0:g1] = _contract_sign_lambda2_rho_slice(ao_act, coeffs_nz, occups, _allow_threads=False)
    ok = _run_numpy_slices(p1 - p0, threads, _np_sl_worker, interrupt=interrupt, blk=w_blk)
    if (not ok):
      break
  return out


# ==============================================================================
# 5. Electrostatic Potential (McMurchie–Davidson Analytical & 3D FFT Grid)
# ==============================================================================

_BOYS_TMAX = 40.0
_BOYS_DT = 0.05
_BOYS_INV_DT = 20.0
_BOYS_NSTEPS = 800
_BOYS_TAYLOR_ORDER = 6
_ESP_P_MULT = 6
_boys_table_cache = {}
_boys_lock = threading.Lock()
_hermite_triples_cache = {}
_deg_triples_cache = {}
_poly_boys_spec_cache = {}
_multipole_shift_cache = {}
_esp_numba_kernels = None
_esp_cuda_kernels = None


def _get_hermite_triples(L):
  res = _hermite_triples_cache.get(L)
  if (res is not None):
    return res
  triples = []
  for t in range(L + 1):
    for u in range(L + 1 - t):
      for v in range(L + 1 - t - u):
        triples.append((t, u, v))
  arr = np.array(triples, dtype=np.int32)
  res = (triples, arr)
  _hermite_triples_cache[L] = res
  return res


def _get_deg_ordered_triples(L):
  res = _deg_triples_cache.get(L)
  if (res is not None):
    return res
  triples = []
  deg_offsets = [0]
  for d in range(L + 1):
    for lx in range(d, -1, -1):
      for ly in range(d - lx, -1, -1):
        triples.append((lx, ly, d - lx - ly))
    deg_offsets.append(len(triples))
  arr = np.array(triples, dtype=np.int32)
  t2i = {tuv: idx for idx, tuv in enumerate(triples)}
  std_triples, _ = _get_hermite_triples(L)
  deg_to_std = np.array([t2i[tuv] for tuv in std_triples], dtype=np.intp)
  std_to_deg = np.empty(len(triples), dtype=np.intp)
  std_to_deg[deg_to_std] = np.arange(len(triples), dtype=np.intp)
  res = (triples, arr, deg_offsets, t2i, deg_to_std, std_to_deg)
  _deg_triples_cache[L] = res
  return res


def _get_poly_boys_spec(L):
  spec = _poly_boys_spec_cache.get(L)
  if (spec is not None):
    return spec
  monos, mono_lxyz, _, mono_t2i, _, _ = _get_deg_ordered_triples(L)
  std_triples, _ = _get_hermite_triples(L)
  nt = len(std_triples)

  valid_pairs = []
  pair_map = {}
  n_starts = np.zeros(L + 2, dtype=np.int32)
  for n_ord in range(L + 1):
    for m_idx, (lx, ly, lz) in enumerate(monos):
      d = lx + ly + lz
      if (d <= n_ord) and ((2 * n_ord - d) <= L):
        pkey = (n_ord, m_idx)
        pair_map[pkey] = len(valid_pairs)
        valid_pairs.append(pkey)
    n_starts[n_ord + 1] = len(valid_pairs)

  npairs = len(valid_pairs)
  p_n = np.array([vp[0] for vp in valid_pairs], dtype=np.int32)
  p_mono = np.array([vp[1] for vp in valid_pairs], dtype=np.int32)
  p_kpow = np.array([2 * vp[0] - sum(monos[vp[1]]) for vp in valid_pairs], dtype=np.int32)

  # Build sparse transformation matrix T_rules[n_ord] of shape (nt, npairs) so
  # C_poly[:, p] = sum_{src} D[:, src] * comb * (-2*zeta)^n_ord
  fact = [float(math.factorial(i)) for i in range(L + 1)]
  M_by_n = np.zeros((L + 1, nt, npairs), dtype=np.float64)
  for src_i, (t, u, v) in enumerate(std_triples):
    s_tuv = t + u + v
    for it in range(t // 2 + 1):
      ct = fact[t] / ((2.0 ** it) * fact[it] * fact[t - 2 * it])
      ax = t - 2 * it
      for iu in range(u // 2 + 1):
        ctu = ct * (fact[u] / ((2.0 ** iu) * fact[iu] * fact[u - 2 * iu]))
        ay = u - 2 * iu
        for iv in range(v // 2 + 1):
          ctuv = ctu * (fact[v] / ((2.0 ** iv) * fact[iv] * fact[v - 2 * iv]))
          az = v - 2 * iv
          n_ord = s_tuv - (it + iu + iv)
          p_idx = pair_map[(n_ord, mono_t2i[(ax, ay, az)])]
          M_by_n[n_ord, src_i, p_idx] += ctuv

  sqrt_pi = math.sqrt(math.pi)
  dfact = [1.0] * (L + 1)
  for n in range(1, L + 1):
    dfact[n] = dfact[n - 1] * float(2 * n - 1)
  far_n_const = np.array([(dfact[n] * sqrt_pi) / (2.0 ** (n + 1)) for n in range(L + 1)], dtype=np.float64)

  spec = {
    'L': int(L),
    'npairs': int(npairs),
    'nmono': int(len(monos)),
    'monos': monos,
    'mono_lxyz': mono_lxyz,
    'n_starts': n_starts,
    'p_n': p_n,
    'p_mono': p_mono,
    'p_kpow': p_kpow,
    'M_by_n': M_by_n,
    'far_n_const': far_n_const,
  }
  _poly_boys_spec_cache[L] = spec
  return spec


def _pretransform_poly_boys(L, zeta_arr, D_mat):
  spec = _get_poly_boys_spec(L)
  nc = zeta_arr.shape[0]
  npairs = spec['npairs']
  M_by_n = spec['M_by_n']
  C_poly = np.zeros((nc, npairs), dtype=np.float64)
  m2z = -2.0 * zeta_arr
  pw = np.ones(nc, dtype=np.float64)
  for n in range(L + 1):
    ns0 = int(spec['n_starts'][n])
    ns1 = int(spec['n_starts'][n + 1])
    if (ns1 > ns0):
      C_poly[:, ns0:ns1] = np.dot(D_mat, M_by_n[n, :, ns0:ns1]) * pw[:, np.newaxis]
    pw = pw * m2z

  # Far-field asymptotic coefficients A_far (valid for T = zeta * r^2 >= 40)
  A_far = np.empty((nc, npairs), dtype=np.float64)
  inv_sq_z = 1.0 / np.sqrt(zeta_arr)
  inv_z = 1.0 / zeta_arr
  z_pow = inv_sq_z.copy()
  far_c = spec['far_n_const']
  for n in range(L + 1):
    ns0 = int(spec['n_starts'][n])
    ns1 = int(spec['n_starts'][n + 1])
    if (ns1 > ns0):
      A_far[:, ns0:ns1] = C_poly[:, ns0:ns1] * (far_c[n] * z_pow)[:, np.newaxis]
    z_pow = z_pow * inv_z

  bound_by_pow = np.zeros((nc, L + 1), dtype=np.float64)
  abs_A = np.abs(A_far)
  p_kpow = spec['p_kpow']
  for kp in range(L + 1):
    cols = np.flatnonzero(p_kpow == kp)
    if (cols.size > 0):
      bound_by_pow[:, kp] = np.sum(abs_A[:, cols], axis=1)

  return C_poly, A_far, bound_by_pow, spec


def _get_multipole_shift_rules(P_mult):
  rules = _multipole_shift_cache.get(P_mult)
  if (rules is not None):
    return rules
  std_tr, _ = _get_hermite_triples(P_mult)
  t2i = {tuv: idx for idx, tuv in enumerate(std_tr)}
  x_rules = [[] for _ in range(P_mult + 1)]
  y_rules = [[] for _ in range(P_mult + 1)]
  z_rules = [[] for _ in range(P_mult + 1)]
  for src_i, (t, u, v) in enumerate(std_tr):
    rem = P_mult - (t + u + v)
    for a in range(rem + 1):
      x_rules[a].append((src_i, t2i[(t + a, u, v)]))
    for b_i in range(rem + 1):
      y_rules[b_i].append((src_i, t2i[(t, u + b_i, v)]))
    for c_i in range(rem + 1):
      z_rules[c_i].append((src_i, t2i[(t, u, v + c_i)]))
  rules = (
    std_tr, t2i,
    [(a, np.array([r[0] for r in rl], dtype=np.intp), np.array([r[1] for r in rl], dtype=np.intp)) for a, rl in enumerate(x_rules) if rl],
    [(b_i, np.array([r[0] for r in rl], dtype=np.intp), np.array([r[1] for r in rl], dtype=np.intp)) for b_i, rl in enumerate(y_rules) if rl],
    [(c_i, np.array([r[0] for r in rl], dtype=np.intp), np.array([r[1] for r in rl], dtype=np.intp)) for c_i, rl in enumerate(z_rules) if rl],
  )
  _multipole_shift_cache[P_mult] = rules
  return rules


def _build_esp_eval_plan(hdata, cell_h=0.22, t_asym=40.0, z_min_pt=0.8, z_min_vx=1.0, eps_tol=1e-12):
  plan = hdata.get('_eval_plan')
  if (plan is not None):
    return plan

  buckets = hdata['buckets']
  P_mult = _ESP_P_MULT
  std_tr_M, t2i_M, x_rules, y_rules, z_rules = _get_multipole_shift_rules(P_mult)
  nt_M = len(std_tr_M)
  fact_M = np.array([float(math.factorial(i)) for i in range(P_mult + 2)], dtype=np.float64)

  direct_raw = {}
  cand_P = []
  cand_z = []
  cand_L = []
  cand_idx = []

  for L, b in sorted(buckets.items()):
    Pb = b['P']
    zb = b['zeta']
    Db = b['D']
    if (L > P_mult):
      direct_raw[L] = (Pb, zb, Db)
      continue
    dir_m = (zb < z_min_pt)
    if np.any(dir_m):
      direct_raw[L] = (Pb[dir_m], zb[dir_m], Db[dir_m])
    cl_m = ~dir_m
    if np.any(cl_m):
      idx_cl = np.flatnonzero(cl_m)
      cand_P.append(Pb[idx_cl])
      cand_z.append(zb[idx_cl])
      cand_L.append(np.full(idx_cl.size, L, dtype=np.int32))
      cand_idx.append(idx_cl)

  def _append_back_to_direct(pos_arr, L_src, i_src):
    if (pos_arr.size == 0):
      return
    L_sub = L_src[pos_arr]
    for L_v in np.unique(L_sub):
      L_int = int(L_v)
      orig_rows = i_src[pos_arr[L_sub == L_v]]
      b_orig = buckets[L_int]
      if (L_int in direct_raw):
        p0, z0, d0 = direct_raw[L_int]
        direct_raw[L_int] = (
          np.vstack((p0, b_orig['P'][orig_rows])),
          np.concatenate((z0, b_orig['zeta'][orig_rows])),
          np.vstack((d0, b_orig['D'][orig_rows])),
        )
      else:
        direct_raw[L_int] = (b_orig['P'][orig_rows], b_orig['zeta'][orig_rows], b_orig['D'][orig_rows])

  clusters_data = None
  if cand_P:
    P_all = np.vstack(cand_P)
    z_all = np.concatenate(cand_z)
    L_all = np.concatenate(cand_L)
    i_all = np.concatenate(cand_idx)
    n_cand = z_all.size

    # Stage 1: Exact coincident-point clusters (e.g. atomic centers & symmetric midpoints: zero shift error for all L <= P_mult)
    q_pt = np.rint(P_all * 1e8).astype(np.int64)
    zt_pt = np.digitize(z_all, [2.0, 5.5, 16.0, 50.0, 160.0]).astype(np.int64)
    ord_pt = np.lexsort((L_all, zt_pt, q_pt[:, 2], q_pt[:, 1], q_pt[:, 0]))
    qp_s = q_pt[ord_pt]
    zt_s = zt_pt[ord_pt]
    diff_pt = (
      (qp_s[1:, 0] != qp_s[:-1, 0])
      | (qp_s[1:, 1] != qp_s[:-1, 1])
      | (qp_s[1:, 2] != qp_s[:-1, 2])
      | (zt_s[1:] != zt_s[:-1])
    )
    pt_starts = np.concatenate(([0], np.flatnonzero(diff_pt) + 1))
    pt_ends = np.concatenate((pt_starts[1:], [n_cand]))
    pt_lens = pt_ends - pt_starts
    is_pt_cl = (pt_lens >= 3)
    elem_is_pt = np.repeat(is_pt_cl, pt_lens)

    pt_mem_pos = ord_pt[elem_is_pt]
    pt_cl_counts = pt_lens[is_pt_cl]
    rem_pos = ord_pt[~elem_is_pt]

    # Stage 2: Spatial voxel clusters for remaining off-point centers with L <= 3 and zeta >= z_min_vx
    vx_mem_pos = np.empty(0, dtype=np.intp)
    vx_cl_counts = np.empty(0, dtype=np.intp)
    if (rem_pos.size > 0):
      ok_vx = (L_all[rem_pos] <= 3) & (z_all[rem_pos] >= z_min_vx)
      dir_rem = rem_pos[~ok_vx]
      if (dir_rem.size > 0):
        _append_back_to_direct(dir_rem, L_all, i_all)
      vx_cand = rem_pos[ok_vx]
      if (vx_cand.size > 0):
        P_vx = P_all[vx_cand]
        z_vx = z_all[vx_cand]
        L_vx = L_all[vx_cand]
        zt_vx = np.digitize(z_vx, [2.5, 8.0, 24.0, 80.0, 256.0]).astype(np.int64)
        vxyz = np.floor(P_vx / cell_h).astype(np.int64)
        ord_vx = np.lexsort((L_vx, zt_vx, vxyz[:, 2], vxyz[:, 1], vxyz[:, 0]))
        vx_s = vxyz[ord_vx]
        ztv_s = zt_vx[ord_vx]
        diff_vx = (
          (vx_s[1:, 0] != vx_s[:-1, 0])
          | (vx_s[1:, 1] != vx_s[:-1, 1])
          | (vx_s[1:, 2] != vx_s[:-1, 2])
          | (ztv_s[1:] != ztv_s[:-1])
        )
        vx_starts = np.concatenate(([0], np.flatnonzero(diff_vx) + 1))
        vx_ends = np.concatenate((vx_starts[1:], [vx_cand.size]))
        vx_lens = vx_ends - vx_starts
        is_vx_cl = (vx_lens >= 4)
        elem_is_vx = np.repeat(is_vx_cl, vx_lens)
        vx_sm = vx_cand[ord_vx[~elem_is_vx]]
        if (vx_sm.size > 0):
          _append_back_to_direct(vx_sm, L_all, i_all)
        vx_mem_pos = vx_cand[ord_vx[elem_is_vx]]
        vx_cl_counts = vx_lens[is_vx_cl]

    mem_pos = np.concatenate((pt_mem_pos, vx_mem_pos))
    cl_counts = np.concatenate((pt_cl_counts, vx_cl_counts))

    if (mem_pos.size > 0):
      n_cl = int(cl_counts.size)
      cl_starts = np.zeros(n_cl, dtype=np.intp)
      if (n_cl > 1):
        np.cumsum(cl_counts[:-1], out=cl_starts[1:])
      P_mem = P_all[mem_pos]
      z_mem = z_all[mem_pos]
      L_mem = L_all[mem_pos]
      i_mem = i_all[mem_pos]

      cl_P = np.add.reduceat(P_mem, cl_starts, axis=0) / cl_counts[:, np.newaxis]
      deltas = P_mem - np.repeat(cl_P, cl_counts, axis=0)
      d_norm = np.sqrt(np.sum(deltas * deltas, axis=1))
      # Zero out sub-1e-8 numerical jitter on exact coincident-point clusters
      zero_d = (d_norm < 1e-8)
      if np.any(zero_d):
        deltas[zero_d] = 0.0
        d_norm[zero_d] = 0.0
      cl_rc = np.maximum.reduceat(d_norm, cl_starts)
      cl_zmin = np.minimum.reduceat(z_mem, cl_starts)

      # Build unshifted moments B0 = D / sqrt(zeta)
      N_mem = P_mem.shape[0]
      B0 = np.zeros((N_mem, nt_M), dtype=np.float64)
      inv_sq_z = 1.0 / np.sqrt(z_mem)
      for L_v in np.unique(L_mem):
        L_int = int(L_v)
        m_idx = np.flatnonzero(L_mem == L_v)
        tr_L, _ = _get_hermite_triples(L_int)
        dst_cols = np.array([t2i_M[tuv] for tuv in tr_L], dtype=np.intp)
        D_sub = buckets[L_int]['D'][i_mem[m_idx]] * inv_sq_z[m_idx, np.newaxis]
        tmp_b = np.zeros((m_idx.size, nt_M), dtype=np.float64)
        tmp_b[:, dst_cols] = D_sub
        B0[m_idx] = tmp_b

      # Rigorous analytical Taylor remainder bound E_cl for target absolute error eps_tol
      max_mem_L = int(np.max(L_mem))
      E_mem = np.zeros(N_mem, dtype=np.float64)
      nz_d = np.flatnonzero(d_norm > 0.0)
      if (nz_d.size > 0):
        dn_nz = d_norm[nz_d]
        B0_abs = np.abs(B0[nz_d])
        deg_tr_M = np.array([t + u + v for (t, u, v) in std_tr_M], dtype=np.int32)
        e_nz = np.zeros(nz_d.size, dtype=np.float64)
        for s_deg in range(min(max_mem_L, P_mult) + 1):
          cols_s = np.flatnonzero(deg_tr_M == s_deg)
          if (cols_s.size == 0):
            continue
          rem_ord = P_mult - s_deg + 1
          pref_s = 2.0 * fact_M[P_mult + 1] / fact_M[rem_ord]
          M_s = np.sum(B0_abs[:, cols_s], axis=1)
          e_nz += (pref_s * M_s) * (dn_nz ** rem_ord)
        E_mem[nz_d] = e_nz
      E_cl = np.add.reduceat(E_mem, cl_starts)
      r_mult = np.where(
        E_cl > 1e-30,
        np.maximum(2.0 * cl_rc, (E_cl / float(eps_tol)) ** (1.0 / float(P_mult + 2))),
        0.0
      )
      cl_rcut = cl_rc + np.maximum(np.sqrt(t_asym / cl_zmin), r_mult)

      # Separable X -> Y -> Z Taylor shift into cluster centroids
      dxp = np.ones((N_mem, P_mult + 1), dtype=np.float64)
      dyp = np.ones((N_mem, P_mult + 1), dtype=np.float64)
      dzp = np.ones((N_mem, P_mult + 1), dtype=np.float64)
      for a in range(1, P_mult + 1):
        inv_fa = 1.0 / fact_M[a]
        dxp[:, a] = (deltas[:, 0] ** a) * inv_fa
        dyp[:, a] = (deltas[:, 1] ** a) * inv_fa
        dzp[:, a] = (deltas[:, 2] ** a) * inv_fa

      Bx = np.zeros_like(B0)
      for a, s_cols, d_cols in x_rules:
        if (a == 0):
          Bx[:, d_cols] += B0[:, s_cols]
        else:
          Bx[:, d_cols] += B0[:, s_cols] * dxp[:, a:a + 1]
      By = np.zeros_like(B0)
      for b_i, s_cols, d_cols in y_rules:
        if (b_i == 0):
          By[:, d_cols] += Bx[:, s_cols]
        else:
          By[:, d_cols] += Bx[:, s_cols] * dyp[:, b_i:b_i + 1]
      Bz = np.zeros_like(B0)
      for c_i, s_cols, d_cols in z_rules:
        if (c_i == 0):
          Bz[:, d_cols] += By[:, s_cols]
        else:
          Bz[:, d_cols] += By[:, s_cols] * dzp[:, c_i:c_i + 1]

      M_clusters = np.add.reduceat(Bz, cl_starts, axis=0)
      _, cl_Afar, cl_bound, cl_spec = _pretransform_poly_boys(P_mult, np.ones(n_cl, dtype=np.float64), M_clusters)
      cl_spec4 = _get_poly_boys_spec(4)
      pair_map_P = {(int(cl_spec['p_n'][pi]), int(cl_spec['p_mono'][pi])): pi for pi in range(cl_spec['npairs'])}
      idx4_in_P = np.array(
        [pair_map_P[(int(cl_spec4['p_n'][pi]), int(cl_spec4['p_mono'][pi]))] for pi in range(cl_spec4['npairs'])],
        dtype=np.intp
      )
      cl_Afar4 = np.ascontiguousarray(cl_Afar[:, idx4_in_P], dtype=np.float64)

      cl_mem_ranges = np.zeros((n_cl, max_mem_L + 1, 2), dtype=np.int32)
      mem_buckets = {}
      for L_int in range(max_mem_L + 1):
        m_mask = (L_mem == L_int)
        if (not np.any(m_mask)):
          continue
        ind = m_mask.astype(np.int32)
        cnt_cl = np.add.reduceat(ind, cl_starts)
        st_cl = np.zeros(n_cl, dtype=np.int32)
        if (n_cl > 1):
          np.cumsum(cnt_cl[:-1], out=st_cl[1:])
        cl_mem_ranges[:, L_int, 0] = st_cl
        cl_mem_ranges[:, L_int, 1] = st_cl + cnt_cl
        orig_rows = i_mem[m_mask]
        b_orig = buckets[L_int]
        Pm_L = np.ascontiguousarray(b_orig['P'][orig_rows], dtype=np.float64)
        zm_L = np.ascontiguousarray(b_orig['zeta'][orig_rows], dtype=np.float64)
        Dm_L = np.ascontiguousarray(b_orig['D'][orig_rows], dtype=np.float64)
        Cm_L, Am_L, bm_L, sp_L = _pretransform_poly_boys(L_int, zm_L, Dm_L)
        mem_buckets[L_int] = {
          'P': Pm_L, 'zeta': zm_L, 'C_poly': Cm_L, 'A_far': Am_L, 'bound': bm_L, 'spec': sp_L,
        }

      clusters_data = {
        'P_mult': P_mult,
        'n_clusters': n_cl,
        'cl_P': np.ascontiguousarray(cl_P, dtype=np.float64),
        'cl_rcut': np.ascontiguousarray(cl_rcut, dtype=np.float64),
        'cl_Afar': np.ascontiguousarray(cl_Afar, dtype=np.float64),
        'cl_Afar4': cl_Afar4,
        'cl_bound': np.ascontiguousarray(cl_bound, dtype=np.float64),
        'cl_spec': cl_spec,
        'cl_spec4': cl_spec4,
        'max_mem_L': max_mem_L,
        'cl_mem_ranges': cl_mem_ranges,
        'mem_buckets': mem_buckets,
      }

  direct_buckets = {}
  for L, (Pb, zb, Db) in sorted(direct_raw.items()):
    if (zb.size == 0):
      continue
    Pb_c = np.ascontiguousarray(Pb, dtype=np.float64)
    zb_c = np.ascontiguousarray(zb, dtype=np.float64)
    Db_c = np.ascontiguousarray(Db, dtype=np.float64)
    C_p, A_f, bnd, sp = _pretransform_poly_boys(int(L), zb_c, Db_c)
    direct_buckets[int(L)] = {
      'P': Pb_c, 'zeta': zb_c, 'C_poly': C_p, 'A_far': A_f, 'bound': bnd, 'spec': sp,
    }

  plan = {'direct': direct_buckets, 'clusters': clusters_data}
  hdata['_eval_plan'] = plan
  return plan


def _morton3d_encode_u32(ix, iy, iz):
  def _part1by2(v):
    v = (v | (v << np.uint64(16))) & np.uint64(0x030000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x0300F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x030C30C3)
    v = (v | (v << np.uint64(2))) & np.uint64(0x09249249)
    return v
  return _part1by2(ix) | (_part1by2(iy) << np.uint64(1)) | (_part1by2(iz) << np.uint64(2))


def _build_3d_voxel_bricks(x_flat, y_flat, z_flat, target_pts=64, max_pts=64):
  n = x_flat.size
  if (n == 0):
    return (None, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))
  if (n <= max_pts):
    return (None, np.array([0], dtype=np.int32), np.array([n], dtype=np.int32))
  x0, x1 = float(np.min(x_flat)), float(np.max(x_flat))
  y0, y1 = float(np.min(y_flat)), float(np.max(y_flat))
  z0, z1 = float(np.min(z_flat)), float(np.max(z_flat))
  vol = max((x1 - x0) * (y1 - y0) * (z1 - z0), 1e-6)
  h_est = (vol / float(n)) ** (1.0 / 3.0)
  cell_w = max(0.75, min(2.8, h_est * ((float(target_pts)) ** (1.0 / 3.0)) + 1e-6))
  inv_c = 1.0 / cell_w
  qx = np.clip(np.floor((x_flat - x0) * inv_c).astype(np.uint64), 0, 1023)
  qy = np.clip(np.floor((y_flat - y0) * inv_c).astype(np.uint64), 0, 1023)
  qz = np.clip(np.floor((z_flat - z0) * inv_c).astype(np.uint64), 0, 1023)
  keys = _morton3d_encode_u32(qx, qy, qz)
  perm = np.argsort(keys, kind='mergesort')
  k_s = keys[perm]
  c_starts = np.concatenate(([0], np.flatnonzero(k_s[1:] != k_s[:-1]) + 1))
  c_ends = np.concatenate((c_starts[1:], [n]))

  xs_p = x_flat[perm]
  ys_p = y_flat[perm]
  zs_p = z_flat[perm]
  c_xmin = np.minimum.reduceat(xs_p, c_starts)
  c_xmax = np.maximum.reduceat(xs_p, c_starts)
  c_ymin = np.minimum.reduceat(ys_p, c_starts)
  c_ymax = np.maximum.reduceat(ys_p, c_starts)
  c_zmin = np.minimum.reduceat(zs_p, c_starts)
  c_zmax = np.maximum.reduceat(zs_p, c_starts)

  # Only coalesce under-filled boundary slivers while keeping bounding box <= 1.35 * cell_w
  max_span = 1.35 * cell_w
  min_fill = max(8, target_pts // 2)
  b_st = []
  b_en = []
  nc = c_starts.size
  i = 0
  while (i < nc):
    s = int(c_starts[i])
    e = int(c_ends[i])
    if (e - s > max_pts):
      for sub_s in range(s, e, max_pts):
        b_st.append(sub_s)
        b_en.append(min(e, sub_s + max_pts))
      i += 1
      continue
    b_xmin = float(c_xmin[i]); b_xmax = float(c_xmax[i])
    b_ymin = float(c_ymin[i]); b_ymax = float(c_ymax[i])
    b_zmin = float(c_zmin[i]); b_zmax = float(c_zmax[i])
    j = i + 1
    while ((e - s) < min_fill) and (j < nc):
      e_nxt = int(c_ends[j])
      if (e_nxt - s > max_pts):
        break
      nx0 = min(b_xmin, float(c_xmin[j])); nx1 = max(b_xmax, float(c_xmax[j]))
      ny0 = min(b_ymin, float(c_ymin[j])); ny1 = max(b_ymax, float(c_ymax[j]))
      nz0 = min(b_zmin, float(c_zmin[j])); nz1 = max(b_zmax, float(c_zmax[j]))
      if ((nx1 - nx0) > max_span) or ((ny1 - ny0) > max_span) or ((nz1 - nz0) > max_span):
        break
      e = e_nxt
      b_xmin, b_xmax = nx0, nx1
      b_ymin, b_ymax = ny0, ny1
      b_zmin, b_zmax = nz0, nz1
      j += 1
    b_st.append(s)
    b_en.append(e)
    i = j
  return (perm, np.array(b_st, dtype=np.int32), np.array(b_en, dtype=np.int32))


def _get_boys_table(max_n):
  need_cols = int(max_n) + _BOYS_TAYLOR_ORDER + 2
  with _boys_lock:
    cur = _boys_table_cache.get('tab')
    if (cur is not None) and (cur.shape[1] >= need_cols):
      return cur
    ncols = max(need_cols, 24)
    tab = np.empty((_BOYS_NSTEPS + 1, ncols), dtype=np.float64)
    sqrt_pi_half = 0.5 * math.sqrt(math.pi)
    n_top = ncols + 24
    for j in range(_BOYS_NSTEPS + 1):
      T = j * _BOYS_DT
      if (T == 0.0):
        for n in range(ncols):
          tab[j, n] = 1.0 / float(2 * n + 1)
      elif (T >= 25.0):
        st = math.sqrt(T)
        e_neg = math.exp(-T)
        inv_2t = 0.5 / T
        f_cur = (sqrt_pi_half / st) * math.erf(st)
        tab[j, 0] = f_cur
        for n in range(ncols - 1):
          f_cur = ((2 * n + 1) * f_cur - e_neg) * inv_2t
          tab[j, n + 1] = f_cur
      else:
        e_neg = math.exp(-T)
        two_t = 2.0 * T
        term = 1.0 / float(2 * n_top + 1)
        acc = term
        for k in range(1, 140):
          term *= two_t / float(2 * n_top + 2 * k + 1)
          acc += term
          if (term <= 1e-17 * acc):
            break
        f_cur = e_neg * acc
        for n in range(n_top, 0, -1):
          if (n < ncols):
            tab[j, n] = f_cur
          f_cur = (two_t * f_cur + e_neg) / float(2 * n - 1)
        tab[j, 0] = f_cur
    _boys_table_cache['tab'] = tab
    return tab


def _expand_r2_poly_esp(p):
  if (p <= 0):
    return [(1.0, 0, 0, 0)]
  terms = []
  pf = math.factorial(p)
  for kx in range(p + 1):
    fx = math.factorial(kx)
    for ky in range(p - kx + 1):
      kz = p - kx - ky
      mult = float(pf // (fx * math.factorial(ky) * math.factorial(kz)))
      terms.append((mult, 2 * kx, 2 * ky, 2 * kz))
  return terms


def _hermite_e_1d_batch(degA, degB, PA_1d, PB_1d, inv_2z):
  P = inv_2z.size
  L = degA + degB
  E = np.zeros((P, degA + 1, degB + 1, L + 2), dtype=np.float64)
  E[:, 0, 0, 0] = 1.0
  t_idx = np.arange(1, L + 2, dtype=np.float64)[np.newaxis, :]
  for a in range(degA):
    prev = E[:, a, 0, :L + 1]
    nxt = PA_1d[:, np.newaxis] * prev + t_idx[:, :L + 1] * E[:, a, 0, 1:L + 2]
    nxt[:, 1:] += inv_2z[:, np.newaxis] * prev[:, :-1]
    E[:, a + 1, 0, :L + 1] = nxt
  for b in range(degB):
    for a in range(degA + 1):
      prev = E[:, a, b, :L + 1]
      nxt = PB_1d[:, np.newaxis] * prev + t_idx[:, :L + 1] * E[:, a, b, 1:L + 2]
      nxt[:, 1:] += inv_2z[:, np.newaxis] * prev[:, :-1]
      E[:, a, b + 1, :L + 1] = nxt
  return E[:, :, :, :L + 1]


def build_esp_hermite_data(orb, occups, coeffs_sorted):
  occ_arr = np.asarray(occups, dtype=np.float64)
  cf_raw = np.asarray(coeffs_sorted)
  if (occ_arr.size == 0) or (cf_raw.size == 0) or (not np.any(np.abs(occ_arr) > orb.eps)):
    return {'buckets': {}, 'max_L': 0, 'n_centers': 0}

  h = hashlib.blake2b(digest_size=16)
  h.update(b'\x02' if np.iscomplexobj(cf_raw) else b'\x01')
  h.update(np.ascontiguousarray(occ_arr).data)
  h.update(np.ascontiguousarray(cf_raw).data)
  sig = h.digest()

  cache_dict = getattr(orb, '_esp_hermite_cache', None)
  if (cache_dict is None):
    cache_dict = OrderedDict() if ('OrderedDict' in globals()) else {}
    orb._esp_hermite_cache = cache_dict
  if (sig in cache_dict):
    return cache_dict[sig]

  occ_arr, cf_arr = expand_real_density_components(occ_arr, cf_raw, orb.eps)
  if (occ_arr.size == 0) or (cf_arr.size == 0):
    res = {'buckets': {}, 'max_L': 0, 'n_centers': 0}
    cache_dict[sig] = res
    return res

  active_bf = np.any(np.abs(cf_arr) > orb.eps, axis=0)
  if (not np.any(active_bf)):
    res = {'buckets': {}, 'max_L': 0, 'n_centers': 0}
    cache_dict[sig] = res
    return res

  # Build active subshell groups in sorted f order
  groups = []
  f = 0
  for c in orb.centers:
    c_xyz = np.asarray(c['xyz'], dtype=np.float64)
    for l, ll in enumerate(c['basis']):
      nshells = len(ll)
      if (nshells == 0):
        continue
      bf_all = []
      poly_list = []
      poly_map = {}
      for m in range(-l, l * (l + 1) // 2 + 1):
        for s, sh in enumerate(ll):
          if ((l, s) in c['cart']):
            cart = True
          else:
            cart = False
            if (m > l):
              continue
          if active_bf[f]:
            p_pow = int(sh[0])
            pkey = (m, cart, p_pow)
            if (pkey not in poly_map):
              if cart:
                ly_t = int(np.floor((np.sqrt(8 * (m + l) + 1) - 1) / 2))
                lz = m + l - ly_t * (ly_t + 1) // 2
                lx = l - ly_t
                ly = ly_t - lz
                ang_terms = [(math.sqrt(float(2 ** l)), lx, ly, lz)]
              else:
                ang_terms = [(float(ca), int(ex[0]), int(ex[1]), int(ex[2])) for ca, ex in orb.sph_c[l][m]]
              r2_terms = _expand_r2_poly_esp(p_pow)
              comb = {}
              for ca, ax, ay, az in ang_terms:
                for cr, dx, dy, dz in r2_terms:
                  k_exp = (ax + dx, ay + dy, az + dz)
                  comb[k_exp] = comb.get(k_exp, 0.0) + ca * cr
              poly_map[pkey] = len(poly_list)
              poly_list.append([(val, kx, ky, kz) for (kx, ky, kz), val in comb.items() if (val != 0.0)])
            bf_all.append((f, s, poly_map[pkey]))
          f += 1
      if (not bf_all):
        continue

      exp_list = []
      exp_map = {}
      for sh in ll:
        for e, coeff in sh[1]:
          if (coeff != 0.0):
            ef = float(e)
            if (ef not in exp_map):
              exp_map[ef] = len(exp_list)
              exp_list.append(ef)
      if (not exp_list):
        continue
      e_arr = np.array(exp_list, dtype=np.float64)
      C_rad = np.zeros((nshells, len(exp_list)), dtype=np.float64)
      for s, sh in enumerate(ll):
        p_pow = int(sh[0])
        if (p_pow > 0):
          m_frac = Fraction(2 * l + 1, 2 * l + 4 * p_pow + 1)
          for ii_odd in range(2 * l + 1, 2 * l + 4 * p_pow, 2):
            m_frac /= ii_odd
          m_cont = math.sqrt(float(m_frac))
        else:
          m_cont = 1.0
        for e, coeff in sh[1]:
          if (coeff != 0.0):
            ef = float(e)
            norm = (((2.0 * ef) ** (3 + 2 * l)) / (np.pi ** 3)) ** 0.25
            if (p_pow > 0):
              norm *= m_cont * ((4.0 * ef) ** p_pow)
            C_rad[s, exp_map[ef]] += float(coeff) * norm

      mono_list = []
      mono_map = {}
      for terms in poly_list:
        for _, kx, ky, kz in terms:
          mk = (kx, ky, kz)
          if (mk not in mono_map):
            mono_map[mk] = len(mono_list)
            mono_list.append(mk)
      nmono = len(mono_list)
      nbf_g = len(bf_all)
      f_indices = np.array([item[0] for item in bf_all], dtype=np.int64)
      T_bm = np.zeros((nbf_g, nshells, nmono), dtype=np.float64)
      for b_loc, (_, s_idx, p_idx) in enumerate(bf_all):
        for val, kx, ky, kz in poly_list[p_idx]:
          T_bm[b_loc, s_idx, mono_map[(kx, ky, kz)]] += val
      T_bm_2d = np.ascontiguousarray(T_bm.reshape(nbf_g, nshells * nmono), dtype=np.float64)
      monos_arr = np.array(mono_list, dtype=np.int32).reshape(nmono, 3)
      max_deg = max(kx + ky + kz for kx, ky, kz in mono_list)
      groups.append({
        'xyz': c_xyz, 'e': e_arr, 'C': C_rad, 'ns': nshells, 'f_idx': f_indices,
        'T_bm_2d': T_bm_2d, 'monos': mono_list, 'monos_arr': monos_arr, 'nmono': nmono, 'deg': max_deg,
      })

  nk_esp = _get_esp_numba_kernels()
  nb_herm_fn = nk_esp['contract_hermite_pairs'] if (nk_esp is not None) else None

  w_cf = cf_arr * occ_arr[:, np.newaxis]
  raw_chunks = []
  max_L_raw = 0

  for ia, gA in enumerate(groups):
    cf_A = cf_arr[:, gA['f_idx']]
    w_cf_A = w_cf[:, gA['f_idx']]
    A = gA['xyz']
    eA = gA['e']
    CA = gA['C']
    nsA = gA['ns']
    degA = gA['deg']
    monosA = gA['monos']
    monosA_arr = gA['monos_arr']
    nmonoA = gA['nmono']
    T_A = gA['T_bm_2d']

    for ib in range(ia, len(groups)):
      gB = groups[ib]
      P_sub = np.dot(w_cf_A.T, cf_arr[:, gB['f_idx']])
      if (ia < ib):
        P_sub = P_sub + np.dot(cf_A.T, w_cf[:, gB['f_idx']])
      if (float(np.max(np.abs(P_sub))) <= 1e-15):
        continue

      B = gB['xyz']
      eB = gB['e']
      nB = eB.size
      AB = A - B
      AB2 = float(AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2])

      alpha_2d = eA[:, np.newaxis]
      beta_2d = eB[np.newaxis, :]
      zeta_all = (alpha_2d + beta_2d).ravel()
      mu_ab2 = ((alpha_2d * beta_2d).ravel() / zeta_all) * AB2
      keep = np.flatnonzero(mu_ab2 < 38.0)
      if (keep.size == 0):
        continue

      nsB = gB['ns']
      nmonoB = gB['nmono']
      Q_sm = np.dot(np.dot(T_A.T, P_sub), gB['T_bm_2d']).reshape(nsA, nmonoA, nsB, nmonoB)
      if (float(np.max(np.abs(Q_sm))) <= 1e-15):
        continue
      Q_2d = np.ascontiguousarray(np.swapaxes(Q_sm, 1, 2)).reshape(nsA * nsB, nmonoA * nmonoB)

      ka = keep // nB
      kb = keep - ka * nB
      W_ab = (CA[:, ka][:, np.newaxis, :] * gB['C'][:, kb][np.newaxis, :, :]).reshape(nsA * nsB, keep.size)
      M_pair = np.dot(W_ab.T, Q_2d).reshape(keep.size, nmonoA, nmonoB)

      pair_max = np.max(np.abs(M_pair), axis=(1, 2))
      zeta_k = zeta_all[keep]
      pref_k = np.exp(-mu_ab2[keep]) * (2.0 * np.pi / zeta_k)
      nz_p = np.flatnonzero(pair_max * pref_k > 1e-15)
      if (nz_p.size == 0):
        continue

      ka = ka[nz_p]
      kb = kb[nz_p]
      M_pair = np.ascontiguousarray(M_pair[nz_p] * pref_k[nz_p, np.newaxis, np.newaxis], dtype=np.float64)
      zeta_k = zeta_k[nz_p]
      inv_2z = 0.5 / zeta_k
      a_k = eA[ka]
      b_k = eB[kb]
      Px = (a_k * A[0] + b_k * B[0]) / zeta_k
      Py = (a_k * A[1] + b_k * B[1]) / zeta_k
      Pz = (a_k * A[2] + b_k * B[2]) / zeta_k

      degB = gB['deg']
      Ex = _hermite_e_1d_batch(degA, degB, Px - A[0], Px - B[0], inv_2z)
      Ey = _hermite_e_1d_batch(degA, degB, Py - A[1], Py - B[1], inv_2z)
      Ez = _hermite_e_1d_batch(degA, degB, Pz - A[2], Pz - B[2], inv_2z)

      L_ab = degA + degB
      _, tuv_deg_ab, _, _, _, _ = _get_deg_ordered_triples(L_ab)
      K_act = zeta_k.size
      if (nb_herm_fn is not None):
        D_pair = np.zeros((K_act, tuv_deg_ab.shape[0]), dtype=np.float64)
        nb_herm_fn(M_pair, monosA_arr, gB['monos_arr'], Ex, Ey, Ez, tuv_deg_ab, D_pair)
      else:
        D_cube = np.zeros((K_act, L_ab + 1, L_ab + 1, L_ab + 1), dtype=np.float64)
        monosB = gB['monos']
        for ma, (ax, ay, az) in enumerate(monosA):
          for mb, (bx, by, bz) in enumerate(monosB):
            w_m = M_pair[:, ma, mb]
            if (not np.any(np.abs(w_m) > 1e-16)):
              continue
            tx = ax + bx + 1
            ty = ay + by + 1
            tz = az + bz + 1
            wx = w_m[:, np.newaxis] * Ex[:, ax, bx, :tx]
            D_cube[:, :tx, :ty, :tz] += (
              wx[:, :, np.newaxis, np.newaxis]
              * Ey[:, ay, by, np.newaxis, :ty, np.newaxis]
              * Ez[:, az, bz, np.newaxis, np.newaxis, :tz]
            )
        D_pair = D_cube[:, tuv_deg_ab[:, 0], tuv_deg_ab[:, 1], tuv_deg_ab[:, 2]]

      nz_rows = np.flatnonzero(np.max(np.abs(D_pair), axis=1) > 1e-15)
      if (nz_rows.size > 0):
        if (L_ab > max_L_raw):
          max_L_raw = L_ab
        raw_chunks.append((L_ab, Px[nz_rows], Py[nz_rows], Pz[nz_rows], zeta_k[nz_rows], D_pair[nz_rows]))

  buckets = {}
  max_L = 0
  n_centers = 0

  if raw_chunks:
    _, _, deg_offsets, _, _, _ = _get_deg_ordered_triples(max_L_raw)
    nt_max = deg_offsets[-1]
    n_raw = sum(ch[1].size for ch in raw_chunks)
    Px_all = np.empty(n_raw, dtype=np.float64)
    Py_all = np.empty(n_raw, dtype=np.float64)
    Pz_all = np.empty(n_raw, dtype=np.float64)
    zt_all = np.empty(n_raw, dtype=np.float64)
    D_all = np.zeros((n_raw, nt_max), dtype=np.float64)

    pos = 0
    for L_ab, px_c, py_c, pz_c, zt_c, d_c in raw_chunks:
      m_c = px_c.size
      Px_all[pos:pos + m_c] = px_c
      Py_all[pos:pos + m_c] = py_c
      Pz_all[pos:pos + m_c] = pz_c
      zt_all[pos:pos + m_c] = zt_c
      D_all[pos:pos + m_c, :d_c.shape[1]] = d_c
      pos += m_c

    qx = np.rint(Px_all * 1e11).astype(np.int64)
    qy = np.rint(Py_all * 1e11).astype(np.int64)
    qz = np.rint(Pz_all * 1e11).astype(np.int64)
    qzt = np.rint(zt_all * 1e10).astype(np.int64)

    order = np.lexsort((qzt, qz, qy, qx))
    qx_s = qx[order]
    qy_s = qy[order]
    qz_s = qz[order]
    qzt_s = qzt[order]
    diff = (
      (qx_s[1:] != qx_s[:-1])
      | (qy_s[1:] != qy_s[:-1])
      | (qz_s[1:] != qz_s[:-1])
      | (qzt_s[1:] != qzt_s[:-1])
    )
    starts = np.concatenate(([0], np.flatnonzero(diff) + 1))
    first_idx = order[starts]
    P_merged = np.column_stack((Px_all[first_idx], Py_all[first_idx], Pz_all[first_idx]))
    z_merged = zt_all[first_idx]
    D_merged = np.add.reduceat(D_all[order], starts, axis=0)
    D_merged[np.abs(D_merged) <= 1e-16] = 0.0

    L_eff_arr = np.full(z_merged.size, -1, dtype=np.int32)
    for d in range(max_L_raw + 1):
      d0 = deg_offsets[d]
      d1 = deg_offsets[d + 1]
      has_d = np.any(np.abs(D_merged[:, d0:d1]) > 1e-15, axis=1)
      L_eff_arr[has_d] = d

    for L_eff in range(max_L_raw + 1):
      sel = np.flatnonzero(L_eff_arr == L_eff)
      if (sel.size == 0):
        continue
      if (L_eff > max_L):
        max_L = L_eff
      n_centers += int(sel.size)
      _, _, _, _, deg_to_std, _ = _get_deg_ordered_triples(L_eff)
      D_sub = np.ascontiguousarray(D_merged[sel][:, deg_to_std], dtype=np.float64)
      D_sub[np.abs(D_sub) <= 1e-15] = 0.0
      buckets[L_eff] = {
        'P': np.ascontiguousarray(P_merged[sel], dtype=np.float64),
        'zeta': np.ascontiguousarray(z_merged[sel], dtype=np.float64),
        'D': D_sub,
      }

  res = {'buckets': buckets, 'max_L': max_L, 'n_centers': n_centers}
  if buckets:
    _build_esp_eval_plan(res)
  if (len(cache_dict) >= 8):
    cache_dict.pop(next(iter(cache_dict)))
  cache_dict[sig] = res
  return res


def _eval_boys_batch_np(T, max_n, tab):
  # T: 2D float64 array (K, M), returns F: (max_n + 1, K, M)
  K, M = T.shape
  F = np.empty((max_n + 1, K, M), dtype=np.float64)
  far = (T >= _BOYS_TMAX)
  if np.all(far):
    f0 = (0.5 * math.sqrt(math.pi)) / np.sqrt(T)
    F[0] = f0
    if (max_n > 0):
      inv_2t = 0.5 / T
      fc = f0
      for n in range(max_n):
        fc = float(2 * n + 1) * inv_2t * fc
        F[n + 1] = fc
    return F

  near = ~far
  if np.any(far):
    Tf = T[far]
    f0 = (0.5 * math.sqrt(math.pi)) / np.sqrt(Tf)
    F[0, far] = f0
    if (max_n > 0):
      inv_2t = 0.5 / Tf
      fc = f0
      for n in range(max_n):
        fc = float(2 * n + 1) * inv_2t * fc
        F[n + 1, far] = fc

  if np.all(near):
    idx = np.minimum(_BOYS_NSTEPS, (T * _BOYS_INV_DT + 0.5).astype(np.int64))
    md = -(T - idx.astype(np.float64) * _BOYS_DT)
    c = tab[idx, max_n + 6] * (1.0 / 720.0)
    c = tab[idx, max_n + 5] * (1.0 / 120.0) + md * c
    c = tab[idx, max_n + 4] * (1.0 / 24.0) + md * c
    c = tab[idx, max_n + 3] * (1.0 / 6.0) + md * c
    c = tab[idx, max_n + 2] * 0.5 + md * c
    c = tab[idx, max_n + 1] + md * c
    f_cur = tab[idx, max_n] + md * c
    F[max_n] = f_cur
    if (max_n > 0):
      e_neg = np.exp(-T)
      two_t = 2.0 * T
      for n in range(max_n, 0, -1):
        f_cur = (two_t * f_cur + e_neg) * (1.0 / float(2 * n - 1))
        F[n - 1] = f_cur
  elif np.any(near):
    Tn = T[near]
    idx = np.minimum(_BOYS_NSTEPS, (Tn * _BOYS_INV_DT + 0.5).astype(np.int64))
    md = -(Tn - idx.astype(np.float64) * _BOYS_DT)
    c = tab[idx, max_n + 6] * (1.0 / 720.0)
    c = tab[idx, max_n + 5] * (1.0 / 120.0) + md * c
    c = tab[idx, max_n + 4] * (1.0 / 24.0) + md * c
    c = tab[idx, max_n + 3] * (1.0 / 6.0) + md * c
    c = tab[idx, max_n + 2] * 0.5 + md * c
    c = tab[idx, max_n + 1] + md * c
    f_cur = tab[idx, max_n] + md * c
    F[max_n, near] = f_cur
    if (max_n > 0):
      e_neg = np.exp(-Tn)
      two_t = 2.0 * Tn
      for n in range(max_n, 0, -1):
        f_cur = (two_t * f_cur + e_neg) * (1.0 / float(2 * n - 1))
        F[n - 1, near] = f_cur

  return F


def _eval_boys_batch_gpu(gpu, T_g, max_n, tab_g):
  # T_g: (K, M), returns list of max_n + 1 tensors of shape (K, M)
  far = (T_g >= _BOYS_TMAX)
  T_safe = gpu.maximum(T_g, 1e-30)
  f0_far = (0.5 * math.sqrt(math.pi)) / gpu.sqrt(T_safe)

  T_clamped = gpu.where(far, gpu.zeros((1, 1), dtype='float64'), T_g)
  if (gpu.kind == 'cupy'):
    idx = gpu.xp.minimum(_BOYS_NSTEPS, (T_clamped * _BOYS_INV_DT + 0.5).astype(gpu.xp.int64))
    idx_f = idx.astype(gpu.xp.float64)
  else:
    idx = gpu.torch.clamp((T_clamped * _BOYS_INV_DT + 0.5).to(gpu.torch.int64), min=0, max=_BOYS_NSTEPS)
    idx_f = idx.to(gpu.torch.float64)
  md = -(T_clamped - idx_f * _BOYS_DT)

  c = tab_g[idx, max_n + 6] * (1.0 / 720.0)
  c = tab_g[idx, max_n + 5] * (1.0 / 120.0) + md * c
  c = tab_g[idx, max_n + 4] * (1.0 / 24.0) + md * c
  c = tab_g[idx, max_n + 3] * (1.0 / 6.0) + md * c
  c = tab_g[idx, max_n + 2] * 0.5 + md * c
  c = tab_g[idx, max_n + 1] + md * c
  f_near_cur = tab_g[idx, max_n] + md * c

  near_list = [None] * (max_n + 1)
  near_list[max_n] = f_near_cur
  if (max_n > 0):
    e_neg = gpu.exp(-T_clamped)
    two_t = 2.0 * T_clamped
    for n in range(max_n, 0, -1):
      f_near_cur = (two_t * f_near_cur + e_neg) * (1.0 / float(2 * n - 1))
      near_list[n - 1] = f_near_cur

  out = [gpu.where(far, f0_far, near_list[0])]
  if (max_n > 0):
    inv_2t = 0.5 / T_safe
    fc = f0_far
    for n in range(max_n):
      fc = float(2 * n + 1) * inv_2t * fc
      out.append(gpu.where(far, fc, near_list[n + 1]))
  return out


_ESP_CUDA_SRC = r'''
__device__ __forceinline__
double eval_poly_boys_unrolled_dev(
    const int L,
    const double Rx,
    const double Ry,
    const double Rz,
    const double* __restrict__ Ck,
    const double* __restrict__ F_loc,
    const int* __restrict__ n_starts,
    const int* __restrict__ p_mono,
    const int* __restrict__ mono_lxyz
) {
    if (L == 0) {
        return Ck[0] * F_loc[0];
    }
    if (L == 1) {
        return Ck[0] * F_loc[0] + (Ck[1] * Rx + Ck[2] * Ry + Ck[3] * Rz) * F_loc[1];
    }
    const double m4 = Rx * Rx;
    const double m5 = Rx * Ry;
    const double m6 = Rx * Rz;
    const double m7 = Ry * Ry;
    const double m8 = Ry * Rz;
    const double m9 = Rz * Rz;
    if (L == 2) {
        return Ck[0] * F_loc[0]
             + (Ck[1] + Ck[2] * Rx + Ck[3] * Ry + Ck[4] * Rz) * F_loc[1]
             + (Ck[5] * m4 + Ck[6] * m5 + Ck[7] * m6 + Ck[8] * m7 + Ck[9] * m8 + Ck[10] * m9) * F_loc[2];
    }
    const double m10 = m4 * Rx;
    const double m11 = m4 * Ry;
    const double m12 = m4 * Rz;
    const double m13 = Rx * m7;
    const double m14 = m5 * Rz;
    const double m15 = Rx * m9;
    const double m16 = m7 * Ry;
    const double m17 = m7 * Rz;
    const double m18 = Ry * m9;
    const double m19 = m9 * Rz;
    if (L == 3) {
        return Ck[0] * F_loc[0]
             + (Ck[1] + Ck[2] * Rx + Ck[3] * Ry + Ck[4] * Rz) * F_loc[1]
             + (Ck[5] * Rx + Ck[6] * Ry + Ck[7] * Rz
                + Ck[8] * m4 + Ck[9] * m5 + Ck[10] * m6 + Ck[11] * m7 + Ck[12] * m8 + Ck[13] * m9) * F_loc[2]
             + (Ck[14] * m10 + Ck[15] * m11 + Ck[16] * m12 + Ck[17] * m13 + Ck[18] * m14
                + Ck[19] * m15 + Ck[20] * m16 + Ck[21] * m17 + Ck[22] * m18 + Ck[23] * m19) * F_loc[3];
    }
    if (L == 4) {
        const double m20 = m10 * Rx;
        const double m21 = m10 * Ry;
        const double m22 = m10 * Rz;
        const double m23 = m4 * m7;
        const double m24 = m4 * m8;
        const double m25 = m4 * m9;
        const double m26 = Rx * m16;
        const double m27 = Rx * m17;
        const double m28 = Rx * m18;
        const double m29 = Rx * m19;
        const double m30 = m7 * m7;
        const double m31 = m16 * Rz;
        const double m32 = m7 * m9;
        const double m33 = Ry * m19;
        const double m34 = m9 * m9;
        return Ck[0] * F_loc[0]
             + (Ck[1] + Ck[2] * Rx + Ck[3] * Ry + Ck[4] * Rz) * F_loc[1]
             + (Ck[5] + Ck[6] * Rx + Ck[7] * Ry + Ck[8] * Rz
                + Ck[9] * m4 + Ck[10] * m5 + Ck[11] * m6 + Ck[12] * m7 + Ck[13] * m8 + Ck[14] * m9) * F_loc[2]
             + (Ck[15] * m4 + Ck[16] * m5 + Ck[17] * m6 + Ck[18] * m7 + Ck[19] * m8 + Ck[20] * m9
                + Ck[21] * m10 + Ck[22] * m11 + Ck[23] * m12 + Ck[24] * m13 + Ck[25] * m14
                + Ck[26] * m15 + Ck[27] * m16 + Ck[28] * m17 + Ck[29] * m18 + Ck[30] * m19) * F_loc[3]
             + (Ck[31] * m20 + Ck[32] * m21 + Ck[33] * m22 + Ck[34] * m23 + Ck[35] * m24
                + Ck[36] * m25 + Ck[37] * m26 + Ck[38] * m27 + Ck[39] * m28 + Ck[40] * m29
                + Ck[41] * m30 + Ck[42] * m31 + Ck[43] * m32 + Ck[44] * m33 + Ck[45] * m34) * F_loc[4];
    }
    double rxp[13], ryp[13], rzp[13];
    rxp[0] = 1.0; ryp[0] = 1.0; rzp[0] = 1.0;
    for (int a = 1; a <= L; ++a) {
        rxp[a] = rxp[a - 1] * Rx;
        ryp[a] = ryp[a - 1] * Ry;
        rzp[a] = rzp[a - 1] * Rz;
    }
    double acc = 0.0;
    for (int n = 0; n <= L; ++n) {
        const int ps = n_starts[n];
        const int pe = n_starts[n + 1];
        double s_n = 0.0;
        for (int pi = ps; pi < pe; ++pi) {
            const int mi = p_mono[pi];
            const int lx = mono_lxyz[mi * 3 + 0];
            const int ly = mono_lxyz[mi * 3 + 1];
            const int lz = mono_lxyz[mi * 3 + 2];
            s_n += Ck[pi] * (rxp[lx] * ryp[ly] * rzp[lz]);
        }
        acc += s_n * F_loc[n];
    }
    return acc;
}

__device__ __forceinline__
void eval_boys_dev(
    const int L,
    const double T,
    const double* __restrict__ tab,
    const int tab_cols,
    double* __restrict__ F_loc
) {
    const double sqrt_pi_half = 0.88622692545275801365;
    if (T >= 40.0) {
        double f0 = sqrt_pi_half * rsqrt(T);
        F_loc[0] = f0;
        if (L > 0) {
            const double inv_2t = 0.5 / T;
            double fc = f0;
            for (int n = 0; n < L; ++n) {
                fc *= (double)(2 * n + 1) * inv_2t;
                F_loc[n + 1] = fc;
            }
        }
    } else {
        int idx = (int)(T * 20.0 + 0.5);
        if (idx > 800) idx = 800;
        const double md = -(T - (double)idx * 0.05);
        const double* row = tab + idx * tab_cols;
        double c = row[L + 6] * (1.0 / 720.0);
        c = row[L + 5] * (1.0 / 120.0) + md * c;
        c = row[L + 4] * (1.0 / 24.0) + md * c;
        c = row[L + 3] * (1.0 / 6.0) + md * c;
        c = row[L + 2] * 0.5 + md * c;
        c = row[L + 1] + md * c;
        double fc = row[L] + md * c;
        F_loc[L] = fc;
        if (L > 0) {
            const double e_neg = exp(-T);
            const double two_t = 2.0 * T;
            if (L == 1) {
                F_loc[0] = two_t * fc + e_neg;
            } else if (L == 2) {
                fc = (two_t * fc + e_neg) * (1.0 / 3.0);
                F_loc[1] = fc;
                F_loc[0] = two_t * fc + e_neg;
            } else if (L == 3) {
                fc = (two_t * fc + e_neg) * 0.2;
                F_loc[2] = fc;
                fc = (two_t * fc + e_neg) * (1.0 / 3.0);
                F_loc[1] = fc;
                F_loc[0] = two_t * fc + e_neg;
            } else if (L == 4) {
                fc = (two_t * fc + e_neg) * (1.0 / 7.0);
                F_loc[3] = fc;
                fc = (two_t * fc + e_neg) * 0.2;
                F_loc[2] = fc;
                fc = (two_t * fc + e_neg) * (1.0 / 3.0);
                F_loc[1] = fc;
                F_loc[0] = two_t * fc + e_neg;
            } else {
                for (int n = L; n > 0; --n) {
                    fc = (two_t * fc + e_neg) / (double)(2 * n - 1);
                    F_loc[n - 1] = fc;
                }
            }
        }
    }
}

extern "C" __global__
void eval_esp_poly_cuda(
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const double* __restrict__ zs,
    const int npts,
    const int L,
    const int nc,
    const int npairs,
    const int nmono,
    const double* __restrict__ P_xyz,
    const double* __restrict__ zeta_arr,
    const double* __restrict__ C_poly,
    const int* __restrict__ n_starts,
    const int* __restrict__ p_mono,
    const int* __restrict__ mono_lxyz,
    const double* __restrict__ tab,
    const int tab_cols,
    double* __restrict__ out_velec
) {
    const int p = blockDim.x * blockIdx.x + threadIdx.x;
    const bool active = (p < npts);
    const double xp = active ? xs[p] : 0.0;
    const double yp = active ? ys[p] : 0.0;
    const double zp = active ? zs[p] : 0.0;
    double acc_p = 0.0;

    __shared__ double sh_P[64 * 3];
    __shared__ double sh_z[64];
    __shared__ double sh_C[3200];
    __shared__ int sh_nstarts[16];
    __shared__ int sh_lxyz[260 * 3];
    __shared__ int sh_pmono[320];

    if (L >= 5) {
        if (threadIdx.x <= L + 1 && threadIdx.x < 16) sh_nstarts[threadIdx.x] = n_starts[threadIdx.x];
        for (int i = threadIdx.x; i < nmono * 3 && i < 780; i += blockDim.x) sh_lxyz[i] = mono_lxyz[i];
        for (int i = threadIdx.x; i < npairs && i < 320; i += blockDim.x) sh_pmono[i] = p_mono[i];
    }
    __syncthreads();

    int tile_k = (npairs > 0 && npairs <= 3200) ? (3200 / npairs) : 1;
    if (tile_k > 64) tile_k = 64;
    const bool use_sh_c = (npairs * tile_k <= 3200);
    double F_loc[13];

    const int* ns_ptr = (L >= 5 && L + 2 <= 16) ? sh_nstarts : n_starts;
    const int* pm_ptr = (L >= 5 && npairs <= 320) ? sh_pmono : p_mono;
    const int* ml_ptr = (L >= 5 && nmono <= 260) ? sh_lxyz : mono_lxyz;

    for (int k0 = 0; k0 < nc; k0 += tile_k) {
        const int kend = (k0 + tile_k < nc) ? (k0 + tile_k) : nc;
        const int klen = kend - k0;
        if (threadIdx.x < klen) {
            const int k = k0 + threadIdx.x;
            sh_P[threadIdx.x * 3 + 0] = P_xyz[k * 3 + 0];
            sh_P[threadIdx.x * 3 + 1] = P_xyz[k * 3 + 1];
            sh_P[threadIdx.x * 3 + 2] = P_xyz[k * 3 + 2];
            sh_z[threadIdx.x] = zeta_arr[k];
        }
        if (use_sh_c) {
            const double* c_base = C_poly + (long long)k0 * (long long)npairs;
            const int tot_c = klen * npairs;
            for (int i = threadIdx.x; i < tot_c; i += blockDim.x) {
                sh_C[i] = c_base[i];
            }
        }
        __syncthreads();

        if (active) {
            for (int j = 0; j < klen; ++j) {
                const double Rx = sh_P[j * 3 + 0] - xp;
                const double Ry = sh_P[j * 3 + 1] - yp;
                const double Rz = sh_P[j * 3 + 2] - zp;
                const double zt = sh_z[j];
                const double T = zt * (Rx * Rx + Ry * Ry + Rz * Rz);
                eval_boys_dev(L, T, tab, tab_cols, F_loc);
                const double* Ck = use_sh_c ? (sh_C + j * npairs) : (C_poly + (long long)(k0 + j) * (long long)npairs);
                acc_p += eval_poly_boys_unrolled_dev(L, Rx, Ry, Rz, Ck, F_loc, ns_ptr, pm_ptr, ml_ptr);
            }
        }
        __syncthreads();
    }
    if (active) {
        out_velec[p] -= acc_p;
    }
}

__device__ __forceinline__
double eval_far4_maxpow_dev(
    const int max_pow,
    const double Rx,
    const double Ry,
    const double Rz,
    const double* __restrict__ Ck4,
    const double inv_r
) {
    if (max_pow == 0) {
        return Ck4[0] * inv_r;
    }
    const double inv_r2 = inv_r * inv_r;
    const double f1 = inv_r * inv_r2;
    if (max_pow == 1) {
        return Ck4[0] * inv_r + (Ck4[2] * Rx + Ck4[3] * Ry + Ck4[4] * Rz) * f1;
    }
    const double f2 = f1 * inv_r2;
    const double m4 = Rx * Rx;
    const double m5 = Rx * Ry;
    const double m6 = Rx * Rz;
    const double m7 = Ry * Ry;
    const double m8 = Ry * Rz;
    const double m9 = Rz * Rz;
    if (max_pow == 2) {
        return Ck4[0] * inv_r
             + (Ck4[1] + Ck4[2] * Rx + Ck4[3] * Ry + Ck4[4] * Rz) * f1
             + (Ck4[9] * m4 + Ck4[10] * m5 + Ck4[11] * m6 + Ck4[12] * m7 + Ck4[13] * m8 + Ck4[14] * m9) * f2;
    }
    const double f3 = f2 * inv_r2;
    const double m10 = m4 * Rx;
    const double m11 = m4 * Ry;
    const double m12 = m4 * Rz;
    const double m13 = Rx * m7;
    const double m14 = m5 * Rz;
    const double m15 = Rx * m9;
    const double m16 = m7 * Ry;
    const double m17 = m7 * Rz;
    const double m18 = Ry * m9;
    const double m19 = m9 * Rz;
    if (max_pow == 3) {
        return Ck4[0] * inv_r
             + (Ck4[1] + Ck4[2] * Rx + Ck4[3] * Ry + Ck4[4] * Rz) * f1
             + (Ck4[6] * Rx + Ck4[7] * Ry + Ck4[8] * Rz
                + Ck4[9] * m4 + Ck4[10] * m5 + Ck4[11] * m6 + Ck4[12] * m7 + Ck4[13] * m8 + Ck4[14] * m9) * f2
             + (Ck4[21] * m10 + Ck4[22] * m11 + Ck4[23] * m12 + Ck4[24] * m13 + Ck4[25] * m14
                + Ck4[26] * m15 + Ck4[27] * m16 + Ck4[28] * m17 + Ck4[29] * m18 + Ck4[30] * m19) * f3;
    }
    const double f4 = f3 * inv_r2;
    return Ck4[0] * inv_r
         + (Ck4[1] + Ck4[2] * Rx + Ck4[3] * Ry + Ck4[4] * Rz) * f1
         + (Ck4[5] + Ck4[6] * Rx + Ck4[7] * Ry + Ck4[8] * Rz
            + Ck4[9] * m4 + Ck4[10] * m5 + Ck4[11] * m6 + Ck4[12] * m7 + Ck4[13] * m8 + Ck4[14] * m9) * f2
         + (Ck4[15] * m4 + Ck4[16] * m5 + Ck4[17] * m6 + Ck4[18] * m7 + Ck4[19] * m8 + Ck4[20] * m9
            + Ck4[21] * m10 + Ck4[22] * m11 + Ck4[23] * m12 + Ck4[24] * m13 + Ck4[25] * m14
            + Ck4[26] * m15 + Ck4[27] * m16 + Ck4[28] * m17 + Ck4[29] * m18 + Ck4[30] * m19) * f3
         + (Ck4[31] * m10 * Rx + Ck4[32] * m10 * Ry + Ck4[33] * m10 * Rz + Ck4[34] * m4 * m7 + Ck4[35] * m4 * m8
            + Ck4[36] * m4 * m9 + Ck4[37] * Rx * m16 + Ck4[38] * Rx * m17 + Ck4[39] * Rx * m18 + Ck4[40] * Rx * m19
            + Ck4[41] * m7 * m7 + Ck4[42] * m16 * Rz + Ck4[43] * m7 * m9 + Ck4[44] * Ry * m19 + Ck4[45] * m9 * m9) * f4;
}

extern "C" __global__
void eval_esp_clusters_cuda(
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const double* __restrict__ zs,
    const int* __restrict__ b_starts,
    const int* __restrict__ b_ends,
    const int P_mult,
    const int n_clusters,
    const int cl_npairs,
    const int cl_nmono,
    const double* __restrict__ cl_P,
    const double* __restrict__ cl_rcut,
    const double* __restrict__ cl_Afar,
    const double* __restrict__ cl_Afar4,
    const double* __restrict__ cl_bound,
    const int* __restrict__ cl_n_starts,
    const int* __restrict__ cl_p_mono,
    const int* __restrict__ cl_mono_lxyz,
    const int max_mem_L,
    const int* __restrict__ cl_mem_ranges,
    const double* const* __restrict__ mem_P_ptrs,
    const double* const* __restrict__ mem_z_ptrs,
    const double* const* __restrict__ mem_C_ptrs,
    const int* __restrict__ mem_npairs_arr,
    const int* const* __restrict__ mem_nstarts_ptrs,
    const int* const* __restrict__ mem_pmono_ptrs,
    const int* const* __restrict__ mem_lxyz_ptrs,
    const double* __restrict__ tab,
    const int tab_cols,
    double* __restrict__ out_velec
) {
    const int b0 = b_starts[blockIdx.x];
    const int b1 = b_ends[blockIdx.x];
    const int blen = b1 - b0;
    if (blen <= 0) return;
    const bool active = ((int)threadIdx.x < blen);
    const int p = b0 + threadIdx.x;

    const double xp = active ? xs[p] : 0.0;
    const double yp = active ? ys[p] : 0.0;
    const double zp = active ? zs[p] : 0.0;

    // Cooperative block bounding sphere in shared memory
    __shared__ double sh_red[128 * 3];
    __shared__ double sh_bbox[4]; // xc, yc, zc, r_blk
    __shared__ int sh_cl_nstarts[16];
    __shared__ int sh_cl_pmono[256];
    __shared__ int sh_cl_lxyz[130 * 3];
    __shared__ double sh_P[16 * 3];
    __shared__ double sh_rcut[16];
    __shared__ double sh_bnd[16 * 8];
    __shared__ double sh_C4[16 * 46];
    __shared__ double sh_C[2200];

    sh_red[threadIdx.x * 3 + 0] = active ? xp : 0.0;
    sh_red[threadIdx.x * 3 + 1] = active ? yp : 0.0;
    sh_red[threadIdx.x * 3 + 2] = active ? zp : 0.0;
    if (threadIdx.x <= P_mult + 1 && threadIdx.x < 16) sh_cl_nstarts[threadIdx.x] = cl_n_starts[threadIdx.x];
    for (int i = threadIdx.x; i < cl_npairs && i < 256; i += blockDim.x) sh_cl_pmono[i] = cl_p_mono[i];
    for (int i = threadIdx.x; i < cl_nmono * 3 && i < 390; i += blockDim.x) sh_cl_lxyz[i] = cl_mono_lxyz[i];
    __syncthreads();

    if (threadIdx.x == 0) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (int i = 0; i < blen; ++i) {
            sx += sh_red[i * 3 + 0];
            sy += sh_red[i * 3 + 1];
            sz += sh_red[i * 3 + 2];
        }
        const double inv_b = 1.0 / (double)blen;
        sx *= inv_b; sy *= inv_b; sz *= inv_b;
        sh_bbox[0] = sx; sh_bbox[1] = sy; sh_bbox[2] = sz;
    }
    __syncthreads();

    sh_red[threadIdx.x] = active ? (
        (xp - sh_bbox[0]) * (xp - sh_bbox[0])
      + (yp - sh_bbox[1]) * (yp - sh_bbox[1])
      + (zp - sh_bbox[2]) * (zp - sh_bbox[2])
    ) : 0.0;
    __syncthreads();

    if (threadIdx.x == 0) {
        double rmax2 = 0.0;
        for (int i = 0; i < blen; ++i) {
            if (sh_red[i] > rmax2) rmax2 = sh_red[i];
        }
        sh_bbox[3] = sqrt(rmax2);
    }
    __syncthreads();

    const double xc = sh_bbox[0];
    const double yc = sh_bbox[1];
    const double zc = sh_bbox[2];
    const double r_blk = sh_bbox[3];

    double acc_p = 0.0;
    double inv_r_odd[13];
    double F_loc[13];
    const int cl_tile = (cl_npairs <= 135) ? 16 : 8;
    const int bnd_cols = P_mult + 1;

    for (int c0 = 0; c0 < n_clusters; c0 += cl_tile) {
        const int cend = (c0 + cl_tile < n_clusters) ? (c0 + cl_tile) : n_clusters;
        const int clen = cend - c0;
        if (threadIdx.x < clen) {
            const int c = c0 + threadIdx.x;
            sh_P[threadIdx.x * 3 + 0] = cl_P[c * 3 + 0];
            sh_P[threadIdx.x * 3 + 1] = cl_P[c * 3 + 1];
            sh_P[threadIdx.x * 3 + 2] = cl_P[c * 3 + 2];
            sh_rcut[threadIdx.x] = cl_rcut[c];
        }
        const double* bnd_base = cl_bound + (long long)c0 * (long long)bnd_cols;
        const int tot_bnd = clen * bnd_cols;
        for (int i = threadIdx.x; i < tot_bnd; i += blockDim.x) {
            sh_bnd[i] = bnd_base[i];
        }
        const double* af4_base = cl_Afar4 + (long long)c0 * 46LL;
        const int tot_af4 = clen * 46;
        for (int i = threadIdx.x; i < tot_af4; i += blockDim.x) {
            sh_C4[i] = af4_base[i];
        }
        const double* af_base = cl_Afar + (long long)c0 * (long long)cl_npairs;
        const int tot_af = clen * cl_npairs;
        for (int i = threadIdx.x; i < tot_af; i += blockDim.x) {
            sh_C[i] = af_base[i];
        }
        __syncthreads();

        for (int j = 0; j < clen; ++j) {
            const double dcx = sh_P[j * 3 + 0] - xc;
            const double dcy = sh_P[j * 3 + 1] - yc;
            const double dcz = sh_P[j * 3 + 2] - zc;
            const double d_min = sqrt(dcx * dcx + dcy * dcy + dcz * dcz) - r_blk;
            if (d_min >= sh_rcut[j]) {
                const double inv_d = 1.0 / d_min;
                double inv_dp = inv_d;
                double tot_b = 0.0;
                int max_pow = -1;
                const double* bj = sh_bnd + j * bnd_cols;
                for (int kp = 0; kp <= P_mult; ++kp) {
                    const double tb = bj[kp] * inv_dp;
                    tot_b += tb;
                    if (tb > 1e-13) max_pow = kp;
                    inv_dp *= inv_d;
                }
                if (tot_b <= 1e-13 || max_pow < 0) continue;
                if (active) {
                    const double Rx = sh_P[j * 3 + 0] - xp;
                    const double Ry = sh_P[j * 3 + 1] - yp;
                    const double Rz = sh_P[j * 3 + 2] - zp;
                    const double r2 = Rx * Rx + Ry * Ry + Rz * Rz;
                    const double inv_r = rsqrt(r2);
                    if (max_pow <= 4) {
                        acc_p += eval_far4_maxpow_dev(max_pow, Rx, Ry, Rz, sh_C4 + j * 46, inv_r);
                    } else {
                        const double inv_r2 = inv_r * inv_r;
                        inv_r_odd[0] = inv_r;
                        for (int n = 1; n <= P_mult; ++n) inv_r_odd[n] = inv_r_odd[n - 1] * inv_r2;
                        acc_p += eval_poly_boys_unrolled_dev(
                            P_mult, Rx, Ry, Rz, sh_C + j * cl_npairs, inv_r_odd,
                            sh_cl_nstarts, sh_cl_pmono, sh_cl_lxyz
                        );
                    }
                }
            } else {
                const int c = c0 + j;
                const int r_base = c * (max_mem_L + 1) * 2;
                if (active) {
                    for (int Lm = 0; Lm <= max_mem_L; ++Lm) {
                        const int ms = cl_mem_ranges[r_base + Lm * 2 + 0];
                        const int me = cl_mem_ranges[r_base + Lm * 2 + 1];
                        if (me <= ms) continue;
                        const double* Pm = mem_P_ptrs[Lm];
                        const double* zm = mem_z_ptrs[Lm];
                        const double* Cm = mem_C_ptrs[Lm];
                        const int np_m = mem_npairs_arr[Lm];
                        const int* ns_m = mem_nstarts_ptrs[Lm];
                        const int* pm_m = mem_pmono_ptrs[Lm];
                        const int* ml_m = mem_lxyz_ptrs[Lm];
                        for (int mk = ms; mk < me; ++mk) {
                            const double Rx = Pm[mk * 3 + 0] - xp;
                            const double Ry = Pm[mk * 3 + 1] - yp;
                            const double Rz = Pm[mk * 3 + 2] - zp;
                            const double T = zm[mk] * (Rx * Rx + Ry * Ry + Rz * Rz);
                            eval_boys_dev(Lm, T, tab, tab_cols, F_loc);
                            acc_p += eval_poly_boys_unrolled_dev(
                                Lm, Rx, Ry, Rz, Cm + (long long)mk * (long long)np_m,
                                F_loc, ns_m, pm_m, ml_m
                            );
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        out_velec[p] -= acc_p;
    }
}
'''


def _get_esp_cuda_kernels(cp):
  global _esp_cuda_kernels
  if (_esp_cuda_kernels is not None):
    return _esp_cuda_kernels
  mod = cp.RawModule(code=_ESP_CUDA_SRC)
  k_poly = mod.get_function('eval_esp_poly_cuda')
  k_clus = mod.get_function('eval_esp_clusters_cuda')
  _esp_cuda_kernels = (k_poly, k_clus)
  return _esp_cuda_kernels


def _get_cupy_esp_plan(hdata, cp, tab):
  g_cache = hdata.setdefault('_gpu_cache', {})
  cached = g_cache.get('cupy_raw')
  if (cached is not None):
    return cached
  plan = _build_esp_eval_plan(hdata)
  tab_g = cp.asarray(tab, dtype=cp.float64)

  dir_gpu = []
  for L, b in sorted(plan['direct'].items()):
    sp = b['spec']
    dir_gpu.append((
      int(L), int(b['zeta'].size), int(sp['npairs']), int(sp['nmono']),
      cp.asarray(b['P'], dtype=cp.float64),
      cp.asarray(b['zeta'], dtype=cp.float64),
      cp.asarray(b['C_poly'], dtype=cp.float64),
      cp.asarray(sp['n_starts'], dtype=cp.int32),
      cp.asarray(sp['p_mono'], dtype=cp.int32),
      cp.asarray(sp['mono_lxyz'], dtype=cp.int32),
    ))

  cl_gpu = None
  cl = plan['clusters']
  if (cl is not None) and (cl['n_clusters'] > 0):
    cl_sp = cl['cl_spec']
    max_mL = int(cl['max_mem_L'])
    keep_refs = []
    P_ptrs = np.zeros(max_mL + 1, dtype=np.uint64)
    z_ptrs = np.zeros(max_mL + 1, dtype=np.uint64)
    C_ptrs = np.zeros(max_mL + 1, dtype=np.uint64)
    npairs_arr = np.zeros(max_mL + 1, dtype=np.int32)
    ns_ptrs = np.zeros(max_mL + 1, dtype=np.uint64)
    pm_ptrs = np.zeros(max_mL + 1, dtype=np.uint64)
    ml_ptrs = np.zeros(max_mL + 1, dtype=np.uint64)

    for Lm, mb in cl['mem_buckets'].items():
      msp = mb['spec']
      Pg = cp.asarray(mb['P'], dtype=cp.float64)
      zg = cp.asarray(mb['zeta'], dtype=cp.float64)
      Cg = cp.asarray(mb['C_poly'], dtype=cp.float64)
      nsg = cp.asarray(msp['n_starts'], dtype=cp.int32)
      pmg = cp.asarray(msp['p_mono'], dtype=cp.int32)
      mlg = cp.asarray(msp['mono_lxyz'], dtype=cp.int32)
      keep_refs.extend((Pg, zg, Cg, nsg, pmg, mlg))
      P_ptrs[Lm] = int(Pg.data.ptr)
      z_ptrs[Lm] = int(zg.data.ptr)
      C_ptrs[Lm] = int(Cg.data.ptr)
      npairs_arr[Lm] = int(msp['npairs'])
      ns_ptrs[Lm] = int(nsg.data.ptr)
      pm_ptrs[Lm] = int(pmg.data.ptr)
      ml_ptrs[Lm] = int(mlg.data.ptr)

    cl_gpu = {
      'P_mult': int(cl['P_mult']),
      'n_clusters': int(cl['n_clusters']),
      'cl_npairs': int(cl_sp['npairs']),
      'cl_nmono': int(cl_sp['nmono']),
      'cl_P': cp.asarray(cl['cl_P'], dtype=cp.float64),
      'cl_rcut': cp.asarray(cl['cl_rcut'], dtype=cp.float64),
      'cl_Afar': cp.asarray(cl['cl_Afar'], dtype=cp.float64),
      'cl_Afar4': cp.asarray(cl['cl_Afar4'], dtype=cp.float64),
      'cl_bound': cp.asarray(cl['cl_bound'], dtype=cp.float64),
      'cl_n_starts': cp.asarray(cl_sp['n_starts'], dtype=cp.int32),
      'cl_p_mono': cp.asarray(cl_sp['p_mono'], dtype=cp.int32),
      'cl_mono_lxyz': cp.asarray(cl_sp['mono_lxyz'], dtype=cp.int32),
      'max_mem_L': max_mL,
      'cl_mem_ranges': cp.asarray(np.ascontiguousarray(cl['cl_mem_ranges']), dtype=cp.int32),
      'mem_P_ptrs': cp.asarray(P_ptrs, dtype=cp.uint64),
      'mem_z_ptrs': cp.asarray(z_ptrs, dtype=cp.uint64),
      'mem_C_ptrs': cp.asarray(C_ptrs, dtype=cp.uint64),
      'mem_npairs_arr': cp.asarray(npairs_arr, dtype=cp.int32),
      'mem_nstarts_ptrs': cp.asarray(ns_ptrs, dtype=cp.uint64),
      'mem_pmono_ptrs': cp.asarray(pm_ptrs, dtype=cp.uint64),
      'mem_lxyz_ptrs': cp.asarray(ml_ptrs, dtype=cp.uint64),
      '_refs': keep_refs,
    }

  cached = (tab_g, dir_gpu, cl_gpu)
  g_cache['cupy_raw'] = cached
  return cached


def _esp_nb_contract_hermite_pairs(M_pair, monosA, monosB, Ex, Ey, Ez, tuv_ab, D_pair):
  K = M_pair.shape[0]
  nA = monosA.shape[0]
  nB = monosB.shape[0]
  nt = tuv_ab.shape[0]
  for ma in range(nA):
    ax = monosA[ma, 0]
    ay = monosA[ma, 1]
    az = monosA[ma, 2]
    for mb in range(nB):
      any_nz = False
      for k in range(K):
        if (abs(M_pair[k, ma, mb]) > 1e-16):
          any_nz = True
          break
      if (not any_nz):
        continue
      bx = monosB[mb, 0]
      by = monosB[mb, 1]
      bz = monosB[mb, 2]
      sx = ax + bx
      sy = ay + by
      sz = az + bz
      for tidx in range(nt):
        t = tuv_ab[tidx, 0]
        u = tuv_ab[tidx, 1]
        v = tuv_ab[tidx, 2]
        if ((t <= sx) and (u <= sy) and (v <= sz)):
          for k in range(K):
            D_pair[k, tidx] += M_pair[k, ma, mb] * Ex[k, ax, bx, t] * Ey[k, ay, by, u] * Ez[k, az, bz, v]


def _esp_nb_poly_dot_point(L, Rx, Ry, Rz, C_mat, k, F_loc, n_starts, p_mono, mono_lxyz, rxp, ryp, rzp):
  Ck = C_mat[k]
  for a in range(1, L + 1):
    rxp[a] = rxp[a - 1] * Rx
    ryp[a] = ryp[a - 1] * Ry
    rzp[a] = rzp[a - 1] * Rz
  acc = 0.0
  for n in range(L + 1):
    s_n = 0.0
    for pi in range(n_starts[n], n_starts[n + 1]):
      mi = p_mono[pi]
      s_n += Ck[pi] * (rxp[mono_lxyz[mi, 0]] * ryp[mono_lxyz[mi, 1]] * rzp[mono_lxyz[mi, 2]])
    acc += s_n * F_loc[n]
  return acc


def _esp_nb_eval_far_center_brick(
  xs, ys, zs, b0, blen, L, Px, Py, Pz, A_far, k, max_pow,
  n_starts, p_mono, p_kpow, mono_lxyz, rxp, ryp, rzp, inv_r_odd, acc_b
):
  Ak = A_far[k]
  if (max_pow == 0) or (L == 0):
    a0 = Ak[0]
    if (a0 != 0.0):
      for i in range(blen):
        rx = Px - xs[b0 + i]
        ry = Py - ys[b0 + i]
        rz = Pz - zs[b0 + i]
        acc_b[i] += a0 / math.sqrt(rx * rx + ry * ry + rz * rz)
    return
  if (max_pow == 1) or (L == 1):
    a0 = Ak[0]
    if (L == 1):
      ax, ay, az = Ak[1], Ak[2], Ak[3]
    else:
      ax, ay, az = Ak[2], Ak[3], Ak[4]
    for i in range(blen):
      rx = Px - xs[b0 + i]
      ry = Py - ys[b0 + i]
      rz = Pz - zs[b0 + i]
      inv_r = 1.0 / math.sqrt(rx * rx + ry * ry + rz * rz)
      acc_b[i] += a0 * inv_r + (ax * rx + ay * ry + az * rz) * (inv_r * inv_r * inv_r)
    return
  if (L == 2) or ((L >= 3) and (max_pow == 2)):
    if (L == 2):
      qoff = 5
    elif (L == 3):
      qoff = 8
    else:
      qoff = 9
    for i in range(blen):
      rx = Px - xs[b0 + i]
      ry = Py - ys[b0 + i]
      rz = Pz - zs[b0 + i]
      f0 = 1.0 / math.sqrt(rx * rx + ry * ry + rz * rz)
      inv_r2 = f0 * f0
      f1 = f0 * inv_r2
      f2 = f1 * inv_r2
      acc_b[i] += (
        Ak[0] * f0
        + (Ak[1] + Ak[2] * rx + Ak[3] * ry + Ak[4] * rz) * f1
        + (Ak[qoff] * rx * rx + Ak[qoff + 1] * rx * ry + Ak[qoff + 2] * rx * rz
           + Ak[qoff + 3] * ry * ry + Ak[qoff + 4] * ry * rz + Ak[qoff + 5] * rz * rz) * f2
      )
    return
  if (L == 3):
    for i in range(blen):
      rx = Px - xs[b0 + i]
      ry = Py - ys[b0 + i]
      rz = Pz - zs[b0 + i]
      f0 = 1.0 / math.sqrt(rx * rx + ry * ry + rz * rz)
      inv_r2 = f0 * f0
      f1 = f0 * inv_r2
      f2 = f1 * inv_r2
      f3 = f2 * inv_r2
      m4 = rx * rx; m5 = rx * ry; m6 = rx * rz
      m7 = ry * ry; m8 = ry * rz; m9 = rz * rz
      acc_b[i] += (
        Ak[0] * f0
        + (Ak[1] + Ak[2] * rx + Ak[3] * ry + Ak[4] * rz) * f1
        + (Ak[5] * rx + Ak[6] * ry + Ak[7] * rz
           + Ak[8] * m4 + Ak[9] * m5 + Ak[10] * m6 + Ak[11] * m7 + Ak[12] * m8 + Ak[13] * m9) * f2
        + (Ak[14] * m4 * rx + Ak[15] * m4 * ry + Ak[16] * m4 * rz + Ak[17] * rx * m7 + Ak[18] * m5 * rz
           + Ak[19] * rx * m9 + Ak[20] * m7 * ry + Ak[21] * m7 * rz + Ak[22] * ry * m9 + Ak[23] * m9 * rz) * f3
      )
    return
  if (L == 4) and (max_pow == 3):
    for i in range(blen):
      rx = Px - xs[b0 + i]
      ry = Py - ys[b0 + i]
      rz = Pz - zs[b0 + i]
      f0 = 1.0 / math.sqrt(rx * rx + ry * ry + rz * rz)
      inv_r2 = f0 * f0
      f1 = f0 * inv_r2
      f2 = f1 * inv_r2
      f3 = f2 * inv_r2
      m4 = rx * rx; m5 = rx * ry; m6 = rx * rz
      m7 = ry * ry; m8 = ry * rz; m9 = rz * rz
      acc_b[i] += (
        Ak[0] * f0
        + (Ak[1] + Ak[2] * rx + Ak[3] * ry + Ak[4] * rz) * f1
        + (Ak[6] * rx + Ak[7] * ry + Ak[8] * rz
           + Ak[9] * m4 + Ak[10] * m5 + Ak[11] * m6 + Ak[12] * m7 + Ak[13] * m8 + Ak[14] * m9) * f2
        + (Ak[21] * m4 * rx + Ak[22] * m4 * ry + Ak[23] * m4 * rz + Ak[24] * rx * m7 + Ak[25] * m5 * rz
           + Ak[26] * rx * m9 + Ak[27] * m7 * ry + Ak[28] * m7 * rz + Ak[29] * ry * m9 + Ak[30] * m9 * rz) * f3
      )
    return
  if (L == 4):
    for i in range(blen):
      rx = Px - xs[b0 + i]
      ry = Py - ys[b0 + i]
      rz = Pz - zs[b0 + i]
      f0 = 1.0 / math.sqrt(rx * rx + ry * ry + rz * rz)
      inv_r2 = f0 * f0
      f1 = f0 * inv_r2
      f2 = f1 * inv_r2
      f3 = f2 * inv_r2
      f4 = f3 * inv_r2
      m4 = rx * rx; m5 = rx * ry; m6 = rx * rz
      m7 = ry * ry; m8 = ry * rz; m9 = rz * rz
      m10 = m4 * rx; m11 = m4 * ry; m12 = m4 * rz
      m16 = m7 * ry; m17 = m7 * rz; m18 = ry * m9; m19 = m9 * rz
      acc_b[i] += (
        Ak[0] * f0
        + (Ak[1] + Ak[2] * rx + Ak[3] * ry + Ak[4] * rz) * f1
        + (Ak[5] + Ak[6] * rx + Ak[7] * ry + Ak[8] * rz
           + Ak[9] * m4 + Ak[10] * m5 + Ak[11] * m6 + Ak[12] * m7 + Ak[13] * m8 + Ak[14] * m9) * f2
        + (Ak[15] * m4 + Ak[16] * m5 + Ak[17] * m6 + Ak[18] * m7 + Ak[19] * m8 + Ak[20] * m9
           + Ak[21] * m10 + Ak[22] * m11 + Ak[23] * m12 + Ak[24] * rx * m7 + Ak[25] * m5 * rz
           + Ak[26] * rx * m9 + Ak[27] * m16 + Ak[28] * m17 + Ak[29] * m18 + Ak[30] * m19) * f3
        + (Ak[31] * m10 * rx + Ak[32] * m10 * ry + Ak[33] * m10 * rz + Ak[34] * m4 * m7 + Ak[35] * m4 * m8
           + Ak[36] * m4 * m9 + Ak[37] * rx * m16 + Ak[38] * rx * m17 + Ak[39] * rx * m18 + Ak[40] * rx * m19
           + Ak[41] * m7 * m7 + Ak[42] * m16 * rz + Ak[43] * m7 * m9 + Ak[44] * ry * m19 + Ak[45] * m9 * m9) * f4
      )
    return
  n_max = L if (L < max_pow) else max_pow
  for i in range(blen):
    rx = Px - xs[b0 + i]
    ry = Py - ys[b0 + i]
    rz = Pz - zs[b0 + i]
    inv_r = 1.0 / math.sqrt(rx * rx + ry * ry + rz * rz)
    inv_r2 = inv_r * inv_r
    inv_r_odd[0] = inv_r
    for n in range(1, n_max + 1):
      inv_r_odd[n] = inv_r_odd[n - 1] * inv_r2
    for a in range(1, n_max + 1):
      rxp[a] = rxp[a - 1] * rx
      ryp[a] = ryp[a - 1] * ry
      rzp[a] = rzp[a - 1] * rz
    val = 0.0
    for n in range(n_max + 1):
      s_n = 0.0
      for pi in range(n_starts[n], n_starts[n + 1]):
        if (p_kpow[pi] <= max_pow):
          mi = p_mono[pi]
          s_n += Ak[pi] * (rxp[mono_lxyz[mi, 0]] * ryp[mono_lxyz[mi, 1]] * rzp[mono_lxyz[mi, 2]])
      val += s_n * inv_r_odd[n]
    acc_b[i] += val


def _esp_nb_eval_range_on_brick(
  xs, ys, zs, b0, blen, xc, yc, zc, r_blk,
  L, P_xyz, zeta_arr, k0, k1, C_poly, A_far, bound_by_pow,
  n_starts, p_mono, p_kpow, mono_lxyz, tab,
  F_loc, rxp, ryp, rzp, inv_r_odd, acc_b
):
  sqrt_pi_half = 0.5 * math.sqrt(math.pi)
  for k in range(k0, k1):
    Px = P_xyz[k, 0]
    Py = P_xyz[k, 1]
    Pz = P_xyz[k, 2]
    zt = zeta_arr[k]
    dcx = Px - xc
    dcy = Py - yc
    dcz = Pz - zc
    d_min = math.sqrt(dcx * dcx + dcy * dcy + dcz * dcz) - r_blk
    if (d_min > 0.0) and (zt * d_min * d_min >= 40.0):
      inv_d = 1.0 / d_min
      inv_dp = inv_d
      tot_b = 0.0
      max_pow = -1
      for kp in range(L + 1):
        tb = bound_by_pow[k, kp] * inv_dp
        tot_b += tb
        if (tb > 1e-13):
          max_pow = kp
        inv_dp *= inv_d
      if (tot_b <= 1e-13) or (max_pow < 0):
        continue
      _esp_nb_eval_far_center_brick(
        xs, ys, zs, b0, blen, L, Px, Py, Pz, A_far, k, max_pow,
        n_starts, p_mono, p_kpow, mono_lxyz, rxp, ryp, rzp, inv_r_odd, acc_b
      )
    else:
      Ck = C_poly[k]
      if (L == 0):
        c0 = Ck[0]
        for i in range(blen):
          rx = Px - xs[b0 + i]
          ry = Py - ys[b0 + i]
          rz = Pz - zs[b0 + i]
          T = zt * (rx * rx + ry * ry + rz * rz)
          if (T >= 40.0):
            f0 = sqrt_pi_half / math.sqrt(T)
          else:
            idx = int(T * 20.0 + 0.5)
            if (idx > 800):
              idx = 800
            md = -(T - float(idx) * 0.05)
            c = tab[idx, 6] * (1.0 / 720.0)
            c = tab[idx, 5] * (1.0 / 120.0) + md * c
            c = tab[idx, 4] * (1.0 / 24.0) + md * c
            c = tab[idx, 3] * (1.0 / 6.0) + md * c
            c = tab[idx, 2] * 0.5 + md * c
            c = tab[idx, 1] + md * c
            f0 = tab[idx, 0] + md * c
          acc_b[i] += c0 * f0
      elif (L == 1):
        c0, c1, c2, c3 = Ck[0], Ck[1], Ck[2], Ck[3]
        for i in range(blen):
          rx = Px - xs[b0 + i]
          ry = Py - ys[b0 + i]
          rz = Pz - zs[b0 + i]
          T = zt * (rx * rx + ry * ry + rz * rz)
          if (T >= 40.0):
            f0 = sqrt_pi_half / math.sqrt(T)
            f1 = (0.5 / T) * f0
          else:
            idx = int(T * 20.0 + 0.5)
            if (idx > 800):
              idx = 800
            md = -(T - float(idx) * 0.05)
            c = tab[idx, 7] * (1.0 / 720.0)
            c = tab[idx, 6] * (1.0 / 120.0) + md * c
            c = tab[idx, 5] * (1.0 / 24.0) + md * c
            c = tab[idx, 4] * (1.0 / 6.0) + md * c
            c = tab[idx, 3] * 0.5 + md * c
            c = tab[idx, 2] + md * c
            f1 = tab[idx, 1] + md * c
            f0 = 2.0 * T * f1 + math.exp(-T)
          acc_b[i] += c0 * f0 + (c1 * rx + c2 * ry + c3 * rz) * f1
      elif (L == 2):
        for i in range(blen):
          rx = Px - xs[b0 + i]
          ry = Py - ys[b0 + i]
          rz = Pz - zs[b0 + i]
          T = zt * (rx * rx + ry * ry + rz * rz)
          if (T >= 40.0):
            f0 = sqrt_pi_half / math.sqrt(T)
            inv_2t = 0.5 / T
            f1 = inv_2t * f0
            f2 = 3.0 * inv_2t * f1
          else:
            idx = int(T * 20.0 + 0.5)
            if (idx > 800):
              idx = 800
            md = -(T - float(idx) * 0.05)
            c = tab[idx, 8] * (1.0 / 720.0)
            c = tab[idx, 7] * (1.0 / 120.0) + md * c
            c = tab[idx, 6] * (1.0 / 24.0) + md * c
            c = tab[idx, 5] * (1.0 / 6.0) + md * c
            c = tab[idx, 4] * 0.5 + md * c
            c = tab[idx, 3] + md * c
            f2 = tab[idx, 2] + md * c
            e_neg = math.exp(-T)
            two_t = 2.0 * T
            f1 = (two_t * f2 + e_neg) * (1.0 / 3.0)
            f0 = two_t * f1 + e_neg
          acc_b[i] += (
            Ck[0] * f0
            + (Ck[1] + Ck[2] * rx + Ck[3] * ry + Ck[4] * rz) * f1
            + (Ck[5] * rx * rx + Ck[6] * rx * ry + Ck[7] * rx * rz + Ck[8] * ry * ry + Ck[9] * ry * rz + Ck[10] * rz * rz) * f2
          )
      elif (L == 3):
        for i in range(blen):
          rx = Px - xs[b0 + i]
          ry = Py - ys[b0 + i]
          rz = Pz - zs[b0 + i]
          m4 = rx * rx; m5 = rx * ry; m6 = rx * rz
          m7 = ry * ry; m8 = ry * rz; m9 = rz * rz
          T = zt * (m4 + m7 + m9)
          if (T >= 40.0):
            f0 = sqrt_pi_half / math.sqrt(T)
            inv_2t = 0.5 / T
            f1 = inv_2t * f0
            f2 = 3.0 * inv_2t * f1
            f3 = 5.0 * inv_2t * f2
          else:
            idx = int(T * 20.0 + 0.5)
            if (idx > 800):
              idx = 800
            md = -(T - float(idx) * 0.05)
            c = tab[idx, 9] * (1.0 / 720.0)
            c = tab[idx, 8] * (1.0 / 120.0) + md * c
            c = tab[idx, 7] * (1.0 / 24.0) + md * c
            c = tab[idx, 6] * (1.0 / 6.0) + md * c
            c = tab[idx, 5] * 0.5 + md * c
            c = tab[idx, 4] + md * c
            f3 = tab[idx, 3] + md * c
            e_neg = math.exp(-T)
            two_t = 2.0 * T
            f2 = (two_t * f3 + e_neg) * 0.2
            f1 = (two_t * f2 + e_neg) * (1.0 / 3.0)
            f0 = two_t * f1 + e_neg
          acc_b[i] += (
            Ck[0] * f0
            + (Ck[1] + Ck[2] * rx + Ck[3] * ry + Ck[4] * rz) * f1
            + (Ck[5] * rx + Ck[6] * ry + Ck[7] * rz + Ck[8] * m4 + Ck[9] * m5 + Ck[10] * m6 + Ck[11] * m7 + Ck[12] * m8 + Ck[13] * m9) * f2
            + (Ck[14] * m4 * rx + Ck[15] * m4 * ry + Ck[16] * m4 * rz + Ck[17] * rx * m7 + Ck[18] * m5 * rz
               + Ck[19] * rx * m9 + Ck[20] * m7 * ry + Ck[21] * m7 * rz + Ck[22] * ry * m9 + Ck[23] * m9 * rz) * f3
          )
      elif (L == 4):
        for i in range(blen):
          rx = Px - xs[b0 + i]
          ry = Py - ys[b0 + i]
          rz = Pz - zs[b0 + i]
          m4 = rx * rx; m5 = rx * ry; m6 = rx * rz
          m7 = ry * ry; m8 = ry * rz; m9 = rz * rz
          T = zt * (m4 + m7 + m9)
          if (T >= 40.0):
            f0 = sqrt_pi_half / math.sqrt(T)
            inv_2t = 0.5 / T
            f1 = inv_2t * f0
            f2 = 3.0 * inv_2t * f1
            f3 = 5.0 * inv_2t * f2
            f4 = 7.0 * inv_2t * f3
          else:
            idx = int(T * 20.0 + 0.5)
            if (idx > 800):
              idx = 800
            md = -(T - float(idx) * 0.05)
            c = tab[idx, 10] * (1.0 / 720.0)
            c = tab[idx, 9] * (1.0 / 120.0) + md * c
            c = tab[idx, 8] * (1.0 / 24.0) + md * c
            c = tab[idx, 7] * (1.0 / 6.0) + md * c
            c = tab[idx, 6] * 0.5 + md * c
            c = tab[idx, 5] + md * c
            f4 = tab[idx, 4] + md * c
            e_neg = math.exp(-T)
            two_t = 2.0 * T
            f3 = (two_t * f4 + e_neg) * (1.0 / 7.0)
            f2 = (two_t * f3 + e_neg) * 0.2
            f1 = (two_t * f2 + e_neg) * (1.0 / 3.0)
            f0 = two_t * f1 + e_neg
          m10 = m4 * rx; m11 = m4 * ry; m12 = m4 * rz
          m16 = m7 * ry; m17 = m7 * rz; m18 = ry * m9; m19 = m9 * rz
          acc_b[i] += (
            Ck[0] * f0
            + (Ck[1] + Ck[2] * rx + Ck[3] * ry + Ck[4] * rz) * f1
            + (Ck[5] + Ck[6] * rx + Ck[7] * ry + Ck[8] * rz + Ck[9] * m4 + Ck[10] * m5 + Ck[11] * m6 + Ck[12] * m7 + Ck[13] * m8 + Ck[14] * m9) * f2
            + (Ck[15] * m4 + Ck[16] * m5 + Ck[17] * m6 + Ck[18] * m7 + Ck[19] * m8 + Ck[20] * m9
               + Ck[21] * m10 + Ck[22] * m11 + Ck[23] * m12 + Ck[24] * rx * m7 + Ck[25] * m5 * rz
               + Ck[26] * rx * m9 + Ck[27] * m16 + Ck[28] * m17 + Ck[29] * m18 + Ck[30] * m19) * f3
            + (Ck[31] * m10 * rx + Ck[32] * m10 * ry + Ck[33] * m10 * rz + Ck[34] * m4 * m7 + Ck[35] * m4 * m8
               + Ck[36] * m4 * m9 + Ck[37] * rx * m16 + Ck[38] * rx * m17 + Ck[39] * rx * m18 + Ck[40] * rx * m19
               + Ck[41] * m7 * m7 + Ck[42] * m16 * rz + Ck[43] * m7 * m9 + Ck[44] * ry * m19 + Ck[45] * m9 * m9) * f4
          )
      else:
        for i in range(blen):
          rx = Px - xs[b0 + i]
          ry = Py - ys[b0 + i]
          rz = Pz - zs[b0 + i]
          T = zt * (rx * rx + ry * ry + rz * rz)
          if (T >= 40.0):
            f0 = sqrt_pi_half / math.sqrt(T)
            F_loc[0] = f0
            inv_2t = 0.5 / T
            fc = f0
            for n in range(L):
              fc = float(2 * n + 1) * inv_2t * fc
              F_loc[n + 1] = fc
          else:
            idx = int(T * 20.0 + 0.5)
            if (idx > 800):
              idx = 800
            md = -(T - float(idx) * 0.05)
            c = tab[idx, L + 6] * (1.0 / 720.0)
            c = tab[idx, L + 5] * (1.0 / 120.0) + md * c
            c = tab[idx, L + 4] * (1.0 / 24.0) + md * c
            c = tab[idx, L + 3] * (1.0 / 6.0) + md * c
            c = tab[idx, L + 2] * 0.5 + md * c
            c = tab[idx, L + 1] + md * c
            fc = tab[idx, L] + md * c
            F_loc[L] = fc
            e_neg = math.exp(-T)
            two_t = 2.0 * T
            for n in range(L, 0, -1):
              fc = (two_t * fc + e_neg) / float(2 * n - 1)
              F_loc[n - 1] = fc
          acc_b[i] += _esp_nb_poly_dot_point(L, rx, ry, rz, C_poly, k, F_loc, n_starts, p_mono, mono_lxyz, rxp, ryp, rzp)


def _esp_nb_eval_poly_bucket_bricks(
  xs, ys, zs, b_starts, b_ends, br0, br1, L, P_xyz, zeta_arr,
  C_poly, A_far, bound_by_pow, n_starts, p_mono, p_kpow, mono_lxyz, tab, out_velec
):
  nc = zeta_arr.shape[0]
  acc_b = np.empty(64, dtype=np.float64)
  F_loc = np.empty(L + 1, dtype=np.float64)
  rxp = np.empty(L + 1, dtype=np.float64)
  ryp = np.empty(L + 1, dtype=np.float64)
  rzp = np.empty(L + 1, dtype=np.float64)
  rxp[0] = 1.0
  ryp[0] = 1.0
  rzp[0] = 1.0
  inv_r_odd = np.empty(L + 1, dtype=np.float64)

  for br in range(br0, br1):
    b0 = b_starts[br]
    b1 = b_ends[br]
    blen = b1 - b0
    if (blen <= 0):
      continue
    xc = 0.0
    yc = 0.0
    zc = 0.0
    for i in range(blen):
      xc += xs[b0 + i]
      yc += ys[b0 + i]
      zc += zs[b0 + i]
    inv_bl = 1.0 / float(blen)
    xc *= inv_bl
    yc *= inv_bl
    zc *= inv_bl
    rmax2 = 0.0
    for i in range(blen):
      dx = xs[b0 + i] - xc
      dy = ys[b0 + i] - yc
      dz = zs[b0 + i] - zc
      d2 = dx * dx + dy * dy + dz * dz
      if (d2 > rmax2):
        rmax2 = d2
    r_blk = math.sqrt(rmax2)
    for i in range(blen):
      acc_b[i] = 0.0
    _esp_nb_eval_range_on_brick(
      xs, ys, zs, b0, blen, xc, yc, zc, r_blk,
      L, P_xyz, zeta_arr, 0, nc, C_poly, A_far, bound_by_pow,
      n_starts, p_mono, p_kpow, mono_lxyz, tab,
      F_loc, rxp, ryp, rzp, inv_r_odd, acc_b
    )
    for i in range(blen):
      out_velec[b0 + i] -= acc_b[i]


def _esp_nb_eval_clusters_far_pass(
  xs, ys, zs, b_starts, b_ends, br0, br1,
  P_mult, cl_P, cl_rcut, cl_Afar, cl_Afar4, cl_bound,
  cl_n_starts, cl_p_mono, cl_p_kpow, cl_mono_lxyz,
  xc_arr, yc_arr, zc_arr, rblk_arr,
  near_flat, near_offsets, out_velec
):
  n_cl = cl_rcut.shape[0]
  acc_b = np.empty(64, dtype=np.float64)
  rxp = np.empty(P_mult + 1, dtype=np.float64)
  ryp = np.empty(P_mult + 1, dtype=np.float64)
  rzp = np.empty(P_mult + 1, dtype=np.float64)
  rxp[0] = 1.0
  ryp[0] = 1.0
  rzp[0] = 1.0
  inv_r_odd = np.empty(P_mult + 1, dtype=np.float64)

  n_near_tot = 0
  near_offsets[0] = 0
  for idx_loc in range(br1 - br0):
    br = br0 + idx_loc
    b0 = b_starts[br]
    b1 = b_ends[br]
    blen = b1 - b0
    if (blen <= 0):
      xc_arr[idx_loc] = 0.0
      yc_arr[idx_loc] = 0.0
      zc_arr[idx_loc] = 0.0
      rblk_arr[idx_loc] = 0.0
      near_offsets[idx_loc + 1] = n_near_tot
      continue
    xc = 0.0
    yc = 0.0
    zc = 0.0
    for i in range(blen):
      xc += xs[b0 + i]
      yc += ys[b0 + i]
      zc += zs[b0 + i]
    inv_bl = 1.0 / float(blen)
    xc *= inv_bl
    yc *= inv_bl
    zc *= inv_bl
    rmax2 = 0.0
    for i in range(blen):
      dx = xs[b0 + i] - xc
      dy = ys[b0 + i] - yc
      dz = zs[b0 + i] - zc
      d2 = dx * dx + dy * dy + dz * dz
      if (d2 > rmax2):
        rmax2 = d2
    r_blk = math.sqrt(rmax2)
    xc_arr[idx_loc] = xc
    yc_arr[idx_loc] = yc
    zc_arr[idx_loc] = zc
    rblk_arr[idx_loc] = r_blk

    for i in range(blen):
      acc_b[i] = 0.0

    for c in range(n_cl):
      Px = cl_P[c, 0]
      Py = cl_P[c, 1]
      Pz = cl_P[c, 2]
      dcx = Px - xc
      dcy = Py - yc
      dcz = Pz - zc
      d_min = math.sqrt(dcx * dcx + dcy * dcy + dcz * dcz) - r_blk
      if (d_min >= cl_rcut[c]):
        inv_d = 1.0 / d_min
        inv_dp = inv_d
        tot_b = 0.0
        max_pow = -1
        for kp in range(P_mult + 1):
          tb = cl_bound[c, kp] * inv_dp
          tot_b += tb
          if (tb > 1e-13):
            max_pow = kp
          inv_dp *= inv_d
        if (tot_b <= 1e-13) or (max_pow < 0):
          continue
        eff_L = 4 if (max_pow <= 4) else P_mult
        eff_A = cl_Afar4 if (max_pow <= 4) else cl_Afar
        _esp_nb_eval_far_center_brick(
          xs, ys, zs, b0, blen, eff_L, Px, Py, Pz, eff_A, c, max_pow,
          cl_n_starts, cl_p_mono, cl_p_kpow, cl_mono_lxyz, rxp, ryp, rzp, inv_r_odd, acc_b
        )
      else:
        near_flat[n_near_tot] = c
        n_near_tot += 1

    for i in range(blen):
      out_velec[b0 + i] -= acc_b[i]
    near_offsets[idx_loc + 1] = n_near_tot
  return n_near_tot


def _esp_nb_eval_near_bucket_pass(
  xs, ys, zs, b_starts, b_ends, br0, br1,
  xc_arr, yc_arr, zc_arr, rblk_arr,
  near_flat, near_offsets, L_int, cl_mem_ranges,
  P_m, z_m, C_m, A_m, bnd_m, n_starts, p_mono, p_kpow, mono_lxyz, tab, out_velec
):
  acc_b = np.empty(64, dtype=np.float64)
  F_loc = np.empty(L_int + 1, dtype=np.float64)
  rxp = np.empty(L_int + 1, dtype=np.float64)
  ryp = np.empty(L_int + 1, dtype=np.float64)
  rzp = np.empty(L_int + 1, dtype=np.float64)
  rxp[0] = 1.0
  ryp[0] = 1.0
  rzp[0] = 1.0
  inv_r_odd = np.empty(L_int + 1, dtype=np.float64)

  for idx_loc in range(br1 - br0):
    ns0 = near_offsets[idx_loc]
    ns1 = near_offsets[idx_loc + 1]
    if (ns1 <= ns0):
      continue
    br = br0 + idx_loc
    b0 = b_starts[br]
    b1 = b_ends[br]
    blen = b1 - b0
    if (blen <= 0):
      continue
    xc = xc_arr[idx_loc]
    yc = yc_arr[idx_loc]
    zc = zc_arr[idx_loc]
    r_blk = rblk_arr[idx_loc]
    any_eval = False
    for ii in range(ns0, ns1):
      c = near_flat[ii]
      ms = cl_mem_ranges[c, L_int, 0]
      me = cl_mem_ranges[c, L_int, 1]
      if (me > ms):
        if (not any_eval):
          for i in range(blen):
            acc_b[i] = 0.0
          any_eval = True
        _esp_nb_eval_range_on_brick(
          xs, ys, zs, b0, blen, xc, yc, zc, r_blk,
          L_int, P_m, z_m, ms, me, C_m, A_m, bnd_m,
          n_starts, p_mono, p_kpow, mono_lxyz, tab,
          F_loc, rxp, ryp, rzp, inv_r_odd, acc_b
        )
    if any_eval:
      for i in range(blen):
        out_velec[b0 + i] -= acc_b[i]


def _get_esp_numba_kernels():
  global _esp_numba_kernels
  global _esp_nb_contract_hermite_pairs, _esp_nb_poly_dot_point, _esp_nb_eval_far_center_brick
  global _esp_nb_eval_range_on_brick, _esp_nb_eval_poly_bucket_bricks
  global _esp_nb_eval_clusters_far_pass, _esp_nb_eval_near_bucket_pass
  if (_esp_numba_kernels is not None):
    return _esp_numba_kernels
  info = _probe_numba()
  if (not info['available']):
    return None
  numba = info['module']

  def _jit_fn(fn, inline_mode=None):
    kw = {'nogil': True, 'fastmath': False}
    if (inline_mode is not None):
      kw['inline'] = inline_mode
    try:
      return numba.njit(cache=True, **kw)(fn)
    except Exception:
      return numba.njit(cache=False, **kw)(fn)

  _esp_nb_contract_hermite_pairs = _jit_fn(_esp_nb_contract_hermite_pairs)
  _esp_nb_poly_dot_point = _jit_fn(_esp_nb_poly_dot_point)
  _esp_nb_eval_far_center_brick = _jit_fn(_esp_nb_eval_far_center_brick, inline_mode='never')
  _esp_nb_eval_range_on_brick = _jit_fn(_esp_nb_eval_range_on_brick, inline_mode='never')
  _esp_nb_eval_poly_bucket_bricks = _jit_fn(_esp_nb_eval_poly_bucket_bricks)
  _esp_nb_eval_clusters_far_pass = _jit_fn(_esp_nb_eval_clusters_far_pass)
  _esp_nb_eval_near_bucket_pass = _jit_fn(_esp_nb_eval_near_bucket_pass)

  _esp_numba_kernels = {
    'contract_hermite_pairs': _esp_nb_contract_hermite_pairs,
    'eval_poly_bucket_bricks': _esp_nb_eval_poly_bucket_bricks,
    'eval_clusters_far_pass': _esp_nb_eval_clusters_far_pass,
    'eval_near_bucket_pass': _esp_nb_eval_near_bucket_pass,
  }
  return _esp_numba_kernels


def _eval_esp_clusters_numba_bricks(xs, ys, zs, b_starts, b_ends, br0, br1, cl, tab, nk, out_velec):
  nbr_loc = int(br1 - br0)
  if (nbr_loc <= 0):
    return
  P_mult = int(cl['P_mult'])
  n_cl = int(cl['n_clusters'])
  cl_sp = cl['cl_spec']
  xc_arr = np.empty(nbr_loc, dtype=np.float64)
  yc_arr = np.empty(nbr_loc, dtype=np.float64)
  zc_arr = np.empty(nbr_loc, dtype=np.float64)
  rblk_arr = np.empty(nbr_loc, dtype=np.float64)
  near_flat = np.empty(nbr_loc * n_cl, dtype=np.int32)
  near_offsets = np.empty(nbr_loc + 1, dtype=np.int32)

  n_near_tot = int(nk['eval_clusters_far_pass'](
    xs, ys, zs, b_starts, b_ends, br0, br1,
    P_mult, cl['cl_P'], cl['cl_rcut'], cl['cl_Afar'], cl['cl_Afar4'], cl['cl_bound'],
    cl_sp['n_starts'], cl_sp['p_mono'], cl_sp['p_kpow'], cl_sp['mono_lxyz'],
    xc_arr, yc_arr, zc_arr, rblk_arr,
    near_flat, near_offsets, out_velec
  ))
  if (n_near_tot > 0):
    fn_near = nk['eval_near_bucket_pass']
    cl_mem_ranges = cl['cl_mem_ranges']
    for Lm, mb in sorted(cl['mem_buckets'].items()):
      msp = mb['spec']
      fn_near(
        xs, ys, zs, b_starts, b_ends, br0, br1,
        xc_arr, yc_arr, zc_arr, rblk_arr,
        near_flat, near_offsets, int(Lm), cl_mem_ranges,
        mb['P'], mb['zeta'], mb['C_poly'], mb['A_far'], mb['bound'],
        msp['n_starts'], msp['p_mono'], msp['p_kpow'], msp['mono_lxyz'],
        tab, out_velec
      )


def _eval_poly_boys_np_batch(xs, ys, zs, L, P_sub, z_sub, C_sub, A_sub, spec, tab, out_slice, all_far=False):
  M = xs.size
  nc = P_sub.shape[0]
  if (M == 0) or (nc == 0):
    return
  kb = min(nc, 256 if (L <= 2) else (128 if (L <= 4) else 64))
  mono_lxyz = spec['mono_lxyz']
  p_n = spec['p_n']
  p_mono = spec['p_mono']
  npairs = spec['npairs']
  B_buf = np.empty((npairs, kb, M), dtype=np.float64) if (L >= 1) else None
  mono_buf = np.empty((mono_lxyz.shape[0], kb, M), dtype=np.float64) if (L >= 3) else None

  for k0 in range(0, nc, kb):
    k1 = min(nc, k0 + kb)
    klen = k1 - k0
    Pk = P_sub[k0:k1]
    Rx = Pk[:, 0:1] - xs[np.newaxis, :]
    Ry = Pk[:, 1:2] - ys[np.newaxis, :]
    Rz = Pk[:, 2:3] - zs[np.newaxis, :]
    r2 = Rx * Rx + Ry * Ry + Rz * Rz

    if all_far:
      Ck = A_sub[k0:k1]
      inv_r = 1.0 / np.sqrt(r2)
      if (L == 0):
        out_slice -= np.dot(Ck[:, 0], inv_r)
        continue
      inv_r2 = inv_r * inv_r
      F = [inv_r]
      for _ in range(1, L + 1):
        F.append(F[-1] * inv_r2)
    else:
      Ck = C_sub[k0:k1]
      zk = z_sub[k0:k1, np.newaxis]
      F = _eval_boys_batch_np(zk * r2, L, tab)
      if (L == 0):
        out_slice -= np.dot(Ck[:, 0], F[0])
        continue

    Bv = B_buf[:, :klen, :]
    if (L == 1):
      Bv[0] = F[0]
      np.multiply(Rx, F[1], out=Bv[1])
      np.multiply(Ry, F[1], out=Bv[2])
      np.multiply(Rz, F[1], out=Bv[3])
    elif (L == 2):
      Bv[0] = F[0]
      Bv[1] = F[1]
      np.multiply(Rx, F[1], out=Bv[2])
      np.multiply(Ry, F[1], out=Bv[3])
      np.multiply(Rz, F[1], out=Bv[4])
      np.multiply(Rx, Rx, out=Bv[5]); Bv[5] *= F[2]
      np.multiply(Rx, Ry, out=Bv[6]); Bv[6] *= F[2]
      np.multiply(Rx, Rz, out=Bv[7]); Bv[7] *= F[2]
      np.multiply(Ry, Ry, out=Bv[8]); Bv[8] *= F[2]
      np.multiply(Ry, Rz, out=Bv[9]); Bv[9] *= F[2]
      np.multiply(Rz, Rz, out=Bv[10]); Bv[10] *= F[2]
    else:
      Mv = mono_buf[:, :klen, :]
      Mv[1] = Rx
      Mv[2] = Ry
      Mv[3] = Rz
      np.multiply(Rx, Rx, out=Mv[4])
      np.multiply(Rx, Ry, out=Mv[5])
      np.multiply(Rx, Rz, out=Mv[6])
      np.multiply(Ry, Ry, out=Mv[7])
      np.multiply(Ry, Rz, out=Mv[8])
      np.multiply(Rz, Rz, out=Mv[9])
      if (L >= 3):
        np.multiply(Mv[4], Rx, out=Mv[10])
        np.multiply(Mv[4], Ry, out=Mv[11])
        np.multiply(Mv[4], Rz, out=Mv[12])
        np.multiply(Rx, Mv[7], out=Mv[13])
        np.multiply(Mv[5], Rz, out=Mv[14])
        np.multiply(Rx, Mv[9], out=Mv[15])
        np.multiply(Mv[7], Ry, out=Mv[16])
        np.multiply(Mv[7], Rz, out=Mv[17])
        np.multiply(Ry, Mv[9], out=Mv[18])
        np.multiply(Mv[9], Rz, out=Mv[19])
      if (L >= 4):
        np.multiply(Mv[10], Rx, out=Mv[20])
        np.multiply(Mv[10], Ry, out=Mv[21])
        np.multiply(Mv[10], Rz, out=Mv[22])
        np.multiply(Mv[4], Mv[7], out=Mv[23])
        np.multiply(Mv[4], Mv[8], out=Mv[24])
        np.multiply(Mv[4], Mv[9], out=Mv[25])
        np.multiply(Rx, Mv[16], out=Mv[26])
        np.multiply(Rx, Mv[17], out=Mv[27])
        np.multiply(Rx, Mv[18], out=Mv[28])
        np.multiply(Rx, Mv[19], out=Mv[29])
        np.multiply(Mv[7], Mv[7], out=Mv[30])
        np.multiply(Mv[16], Rz, out=Mv[31])
        np.multiply(Mv[7], Mv[9], out=Mv[32])
        np.multiply(Ry, Mv[19], out=Mv[33])
        np.multiply(Mv[9], Mv[9], out=Mv[34])
      if (L >= 5):
        xp = [None, Rx]
        yp = [None, Ry]
        zp = [None, Rz]
        for _ in range(2, L + 1):
          xp.append(xp[-1] * Rx)
          yp.append(yp[-1] * Ry)
          zp.append(zp[-1] * Rz)
        for mi in range(35, mono_lxyz.shape[0]):
          lx, ly, lz = int(mono_lxyz[mi, 0]), int(mono_lxyz[mi, 1]), int(mono_lxyz[mi, 2])
          if (ly == 0) and (lz == 0):
            Mv[mi] = xp[lx]
          elif (lx == 0) and (lz == 0):
            Mv[mi] = yp[ly]
          elif (lx == 0) and (ly == 0):
            Mv[mi] = zp[lz]
          elif (lz == 0):
            np.multiply(xp[lx], yp[ly], out=Mv[mi])
          elif (ly == 0):
            np.multiply(xp[lx], zp[lz], out=Mv[mi])
          elif (lx == 0):
            np.multiply(yp[ly], zp[lz], out=Mv[mi])
          else:
            np.multiply(xp[lx], yp[ly], out=Mv[mi])
            Mv[mi] *= zp[lz]
      for pi in range(npairs):
        fn_arr = F[int(p_n[pi])]
        mi = int(p_mono[pi])
        if (mi == 0):
          Bv[pi] = fn_arr
        else:
          np.multiply(Mv[mi], fn_arr, out=Bv[pi])

    B_2d = Bv.reshape(npairs * klen, M) if (klen == kb) else np.ascontiguousarray(Bv).reshape(npairs * klen, M)
    Ck_flat = np.ascontiguousarray(Ck.T).ravel()
    out_slice -= np.dot(Ck_flat, B_2d)


def _eval_esp_plan_np_bricks(xs, ys, zs, b_starts, b_ends, br0, br1, plan, tab, out_velec):
  direct = plan['direct']
  cl = plan['clusters']

  for br in range(br0, br1):
    b0 = int(b_starts[br])
    b1 = int(b_ends[br])
    if (b1 <= b0):
      continue
    xb = xs[b0:b1]
    yb = ys[b0:b1]
    zb = zs[b0:b1]
    ob = out_velec[b0:b1]
    xc = float(np.mean(xb))
    yc = float(np.mean(yb))
    zc = float(np.mean(zb))
    r_blk = math.sqrt(float(np.max((xb - xc) ** 2 + (yb - yc) ** 2 + (zb - zc) ** 2)))
    c_blk = np.array([xc, yc, zc], dtype=np.float64)

    for L, db in direct.items():
      d_min = np.sqrt(np.sum((db['P'] - c_blk[np.newaxis, :]) ** 2, axis=1)) - r_blk
      far_m = (d_min > 0.0) & ((db['zeta'] * d_min * d_min) >= 40.0)
      if np.all(far_m):
        _eval_poly_boys_np_batch(xb, yb, zb, L, db['P'], None, None, db['A_far'], db['spec'], tab, ob, all_far=True)
      elif (not np.any(far_m)):
        _eval_poly_boys_np_batch(xb, yb, zb, L, db['P'], db['zeta'], db['C_poly'], None, db['spec'], tab, ob, all_far=False)
      else:
        near_m = ~far_m
        _eval_poly_boys_np_batch(xb, yb, zb, L, db['P'][far_m], None, None, db['A_far'][far_m], db['spec'], tab, ob, all_far=True)
        _eval_poly_boys_np_batch(xb, yb, zb, L, db['P'][near_m], db['zeta'][near_m], db['C_poly'][near_m], None, db['spec'], tab, ob, all_far=False)

    if (cl is not None) and (cl['n_clusters'] > 0):
      dc_cl = np.sqrt(np.sum((cl['cl_P'] - c_blk[np.newaxis, :]) ** 2, axis=1)) - r_blk
      far_cl = (dc_cl >= cl['cl_rcut'])
      if np.any(far_cl):
        far_idx = np.flatnonzero(far_cl)
        inv_d = 1.0 / dc_cl[far_idx]
        bnd_f = cl['cl_bound'][far_idx]
        P_m = int(cl['P_mult'])
        pows = np.arange(1, P_m + 2, dtype=np.float64)[np.newaxis, :]
        terms = bnd_f * (inv_d[:, np.newaxis] ** pows)
        keep_f = (np.sum(terms, axis=1) > 1e-13)
        if np.any(keep_f):
          far_act = far_idx[keep_f]
          terms_act = terms[keep_f]
          hi_ord = np.any(terms_act[:, 5:] > 1e-13, axis=1) if (P_m > 4) else np.zeros(far_act.size, dtype=bool)
          lo_idx = far_act[~hi_ord]
          hi_idx = far_act[hi_ord]
          if (lo_idx.size > 0):
            _eval_poly_boys_np_batch(
              xb, yb, zb, 4, cl['cl_P'][lo_idx], None, None,
              cl['cl_Afar4'][lo_idx], cl['cl_spec4'], tab, ob, all_far=True
            )
          if (hi_idx.size > 0):
            _eval_poly_boys_np_batch(
              xb, yb, zb, P_m, cl['cl_P'][hi_idx], None, None,
              cl['cl_Afar'][hi_idx], cl['cl_spec'], tab, ob, all_far=True
            )
      near_idx = np.flatnonzero(~far_cl)
      if (near_idx.size > 0):
        ranges = cl['cl_mem_ranges'][near_idx]
        for Lm, mb in cl['mem_buckets'].items():
          r_L = ranges[:, Lm, :]
          non_empty = r_L[r_L[:, 1] > r_L[:, 0]]
          if (non_empty.shape[0] == 0):
            continue
          sel = np.concatenate([np.arange(s, e, dtype=np.intp) for s, e in non_empty])
          Pm_s = mb['P'][sel]
          zm_s = mb['zeta'][sel]
          d_min = np.sqrt(np.sum((Pm_s - c_blk[np.newaxis, :]) ** 2, axis=1)) - r_blk
          far_m = (d_min > 0.0) & ((zm_s * d_min * d_min) >= 40.0)
          if np.all(far_m):
            _eval_poly_boys_np_batch(xb, yb, zb, Lm, Pm_s, None, None, mb['A_far'][sel], mb['spec'], tab, ob, all_far=True)
          elif (not np.any(far_m)):
            _eval_poly_boys_np_batch(xb, yb, zb, Lm, Pm_s, zm_s, mb['C_poly'][sel], None, mb['spec'], tab, ob, all_far=False)
          else:
            near_m = ~far_m
            f_sel = sel[far_m]
            n_sel = sel[near_m]
            _eval_poly_boys_np_batch(xb, yb, zb, Lm, mb['P'][f_sel], None, None, mb['A_far'][f_sel], mb['spec'], tab, ob, all_far=True)
            _eval_poly_boys_np_batch(xb, yb, zb, Lm, mb['P'][n_sel], mb['zeta'][n_sel], mb['C_poly'][n_sel], None, mb['spec'], tab, ob, all_far=False)


def _eval_esp_bucket_np_slice(xs, ys, zs, L, P_xyz, zeta_arr, D_mat, triples, tab, out_slice):
  C_poly, A_far, _, spec = _pretransform_poly_boys(int(L), zeta_arr, D_mat)
  _eval_poly_boys_np_batch(xs, ys, zs, int(L), P_xyz, zeta_arr, C_poly, A_far, spec, tab, out_slice, all_far=False)


def _eval_esp_bucket_gpu_chunk(gpu, xs_g, ys_g, zs_g, L, P_g, z_g, C_poly_g, spec, tab_g, out_g):
  M = int(xs_g.shape[0])
  if (M == 0):
    return
  nc = int(z_g.shape[0])
  target_elems = 4194304 if (L <= 2) else (2097152 if (L <= 4) else 1048576)
  kb = max(128, min(nc, target_elems // M))
  mono_lxyz = spec['mono_lxyz']
  p_n = spec['p_n']
  p_mono = spec['p_mono']
  npairs = spec['npairs']

  for k0 in range(0, nc, kb):
    k1 = min(nc, k0 + kb)
    klen = k1 - k0
    Pk = P_g[k0:k1]
    zk = z_g[k0:k1, None]
    Ck = C_poly_g[k0:k1]
    Rx = Pk[:, 0:1] - xs_g[None, :]
    Ry = Pk[:, 1:2] - ys_g[None, :]
    Rz = Pk[:, 2:3] - zs_g[None, :]
    T_g = zk * (Rx * Rx + Ry * Ry + Rz * Rz)
    F = _eval_boys_batch_gpu(gpu, T_g, L, tab_g)

    if (L == 0):
      out_g -= gpu.matmul(Ck[:, 0:1].T, F[0])[0]
      continue
    if (L == 1):
      B_cat = gpu.cat((F[0], Rx * F[1], Ry * F[1], Rz * F[1]), axis=0)
    elif (L == 2):
      B_cat = gpu.cat((
        F[0],
        F[1], Rx * F[1], Ry * F[1], Rz * F[1],
        (Rx * Rx) * F[2], (Rx * Ry) * F[2], (Rx * Rz) * F[2],
        (Ry * Ry) * F[2], (Ry * Rz) * F[2], (Rz * Rz) * F[2],
      ), axis=0)
    else:
      ones_g = gpu.ones((klen, M), dtype='float64')
      xp = [ones_g, Rx]
      yp = [ones_g, Ry]
      zp = [ones_g, Rz]
      for _ in range(2, L + 1):
        xp.append(xp[-1] * Rx)
        yp.append(yp[-1] * Ry)
        zp.append(zp[-1] * Rz)
      blocks = []
      for pi in range(npairs):
        mi = int(p_mono[pi])
        lx, ly, lz = int(mono_lxyz[mi, 0]), int(mono_lxyz[mi, 1]), int(mono_lxyz[mi, 2])
        fn_g = F[int(p_n[pi])]
        if (lx == 0) and (ly == 0) and (lz == 0):
          blocks.append(fn_g)
        else:
          blocks.append((xp[lx] * yp[ly] * zp[lz]) * fn_g)
      B_cat = gpu.cat(blocks, axis=0)
    Ck_row = gpu.contiguous(Ck.T).reshape((1, npairs * klen))
    out_g -= gpu.matmul(Ck_row, B_cat)[0]


def _eval_esp_nuclear(centers, x_flat, y_flat, z_flat):
  out = np.zeros(x_flat.size, dtype=np.float64)
  if (centers is None) or (x_flat.size == 0):
    return out
  q_list = []
  xyz_list = []
  for c in centers:
    q = float(c.get('charge', c.get('Z', 0.0)))
    if (abs(q) > 1e-12):
      q_list.append(q)
      xyz_list.append(c['xyz'])
  if (not q_list):
    return out
  q_arr = np.array(q_list, dtype=np.float64)
  c_xyz = np.array(xyz_list, dtype=np.float64)
  chunk = 32768
  for p0 in range(0, x_flat.size, chunk):
    p1 = min(x_flat.size, p0 + chunk)
    dx = x_flat[np.newaxis, p0:p1] - c_xyz[:, 0:1]
    dy = y_flat[np.newaxis, p0:p1] - c_xyz[:, 1:2]
    dz = z_flat[np.newaxis, p0:p1] - c_xyz[:, 2:3]
    r = np.sqrt(np.maximum(dx * dx + dy * dy + dz * dz, 1e-4))
    out[p0:p1] = np.dot(q_arr, 1.0 / r)
  return out


def eval_esp_nuclear(centers, x, y, z):
  out_shape = np.asarray(x).shape
  xf = np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())
  yf = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
  zf = np.ascontiguousarray(np.asarray(z, dtype=np.float64).ravel())
  return _eval_esp_nuclear(centers, xf, yf, zf).reshape(out_shape)


def eval_esp(orb, x, y, z, mask=None, include_nuc=True, precomp=None, callback=None, interrupt=False):
  from itertools import zip_longest
  out_shape = x.shape
  x_flat = np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())
  y_flat = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
  z_flat = np.ascontiguousarray(np.asarray(z, dtype=np.float64).ravel())
  npts = x_flat.size
  if (npts == 0):
    return np.zeros(out_shape, dtype=np.float64)

  if orb.MO_b:
    MO_list = [j for i in zip_longest(orb.MO_a, orb.MO_b) for j in i]
  else:
    MO_list = orb.MO

  denshash = None
  if (precomp is not None):
    denscache = precomp[1]
    if (denscache is not None) and (denscache.shape[1] == npts + 1):
      denshash = _compute_dens_hash(
        MO_list, mask, False, False, False,
        esp=True, include_nuc=bool(include_nuc), centers=orb.centers
      )
      denslist = precomp[0]
      try:
        idx = [i[0] for i in denslist].index(denshash)
      except ValueError:
        pass
      else:
        pos = denslist.pop(idx)
        orb.total_occup = float(denscache[pos[1], 0])
        cached_esp = np.array(denscache[pos[1], 1:], dtype=np.float64, copy=True)
        denslist.append(pos)
        return cached_esp.reshape(out_shape)

  occups, coeffs_sorted = orb.extract_density_mos(mask=mask)
  orb.total_occup = float(np.sum(occups)) if (occups.size > 0) else 0.0

  _notify_status(callback, 'Preparing ESP integrals...')
  hdata = build_esp_hermite_data(orb, occups, coeffs_sorted)
  if bool(interrupt):
    return np.zeros(out_shape, dtype=np.float64)

  out = _eval_esp_nuclear(orb.centers, x_flat, y_flat, z_flat) if include_nuc else np.zeros(npts, dtype=np.float64)
  buckets = hdata['buckets']
  if (not buckets):
    return out.reshape(out_shape)

  plan = _build_esp_eval_plan(hdata)
  tab = _get_boys_table(max(int(hdata['max_L']), _ESP_P_MULT))
  backend = resolve_backend()
  threads = _config['threads']

  if (backend == 'cupy') and (npts >= 64):
    cp = _probe_cupy()['module']
    k_poly, k_clus = _get_esp_cuda_kernels(cp)
    tab_g, dir_gpu, cl_gpu = _get_cupy_esp_plan(hdata, cp, tab)
    tab_cols = np.int32(tab_g.shape[1])
    chunk = 131072
    nchunks = max(1, (npts + chunk - 1) // chunk)
    blk = 128
    for ci, p0 in enumerate(range(0, npts, chunk), 1):
      if bool(interrupt):
        return np.zeros(out_shape, dtype=np.float64)
      _notify_status(callback, 'Computing ESP (GPU): {0}/{1} ...'.format(ci, nchunks))
      p1 = min(npts, p0 + chunk)
      clen = p1 - p0
      perm_c, b_st_c, b_en_c = _build_3d_voxel_bricks(x_flat[p0:p1], y_flat[p0:p1], z_flat[p0:p1], target_pts=96, max_pts=128)
      if (perm_c is not None):
        xs_c = np.ascontiguousarray(x_flat[p0:p1][perm_c], dtype=np.float64)
        ys_c = np.ascontiguousarray(y_flat[p0:p1][perm_c], dtype=np.float64)
        zs_c = np.ascontiguousarray(z_flat[p0:p1][perm_c], dtype=np.float64)
      else:
        xs_c = x_flat[p0:p1]
        ys_c = y_flat[p0:p1]
        zs_c = z_flat[p0:p1]
      grd_poly = (clen + blk - 1) // blk
      xs_g = cp.asarray(xs_c, dtype=cp.float64)
      ys_g = cp.asarray(ys_c, dtype=cp.float64)
      zs_g = cp.asarray(zs_c, dtype=cp.float64)
      ve_g = cp.zeros(clen, dtype=cp.float64)
      for L_i, nc_i, npairs_i, nmono_i, Pg, zg, Cg, nsg, pmg, mlg in dir_gpu:
        k_poly(
          (grd_poly,), (blk,),
          (
            xs_g, ys_g, zs_g, np.int32(clen), np.int32(L_i), np.int32(nc_i),
            np.int32(npairs_i), np.int32(nmono_i), Pg, zg, Cg, nsg, pmg, mlg,
            tab_g, tab_cols, ve_g
          )
        )
      if (cl_gpu is not None) and (b_st_c.size > 0):
        bst_g = cp.asarray(b_st_c, dtype=cp.int32)
        ben_g = cp.asarray(b_en_c, dtype=cp.int32)
        k_clus(
          (int(b_st_c.size),), (blk,),
          (
            xs_g, ys_g, zs_g, bst_g, ben_g,
            np.int32(cl_gpu['P_mult']), np.int32(cl_gpu['n_clusters']),
            np.int32(cl_gpu['cl_npairs']), np.int32(cl_gpu['cl_nmono']),
            cl_gpu['cl_P'], cl_gpu['cl_rcut'], cl_gpu['cl_Afar'],
            cl_gpu['cl_Afar4'], cl_gpu['cl_bound'],
            cl_gpu['cl_n_starts'], cl_gpu['cl_p_mono'], cl_gpu['cl_mono_lxyz'],
            np.int32(cl_gpu['max_mem_L']), cl_gpu['cl_mem_ranges'],
            cl_gpu['mem_P_ptrs'], cl_gpu['mem_z_ptrs'], cl_gpu['mem_C_ptrs'],
            cl_gpu['mem_npairs_arr'], cl_gpu['mem_nstarts_ptrs'],
            cl_gpu['mem_pmono_ptrs'], cl_gpu['mem_lxyz_ptrs'],
            tab_g, tab_cols, ve_g
          )
        )
      ve_h = ve_g.get()
      if (perm_c is not None):
        out[p0:p1][perm_c] += ve_h
      else:
        out[p0:p1] += ve_h
  elif (backend == 'torch') and (npts >= 64):
    gpu = _GPUAdapter('torch')
    g_cache = hdata.setdefault('_gpu_cache', {})
    cached_g = g_cache.get('torch_poly')
    if (cached_g is None):
      tab_g = gpu.asarray(tab, 'float64')
      gpu_buckets = []
      for L, b in sorted(buckets.items()):
        C_p, _, _, sp = _pretransform_poly_boys(int(L), b['zeta'], b['D'])
        gpu_buckets.append((int(L), gpu.asarray(b['P'], 'float64'), gpu.asarray(b['zeta'], 'float64'), gpu.asarray(C_p, 'float64'), sp))
      g_cache['torch_poly'] = (tab_g, gpu_buckets)
    else:
      tab_g, gpu_buckets = cached_g
    chunk = 16384
    nchunks = max(1, (npts + chunk - 1) // chunk)
    for ci, p0 in enumerate(range(0, npts, chunk), 1):
      if bool(interrupt):
        return np.zeros(out_shape, dtype=np.float64)
      _notify_status(callback, 'Computing ESP: {0}/{1} ...'.format(ci, nchunks))
      p1 = min(npts, p0 + chunk)
      xs_g = gpu.asarray(x_flat[p0:p1], 'float64')
      ys_g = gpu.asarray(y_flat[p0:p1], 'float64')
      zs_g = gpu.asarray(z_flat[p0:p1], 'float64')
      ve_g = gpu.zeros((p1 - p0,), 'float64')
      for L, P_g, z_g, C_g, sp in gpu_buckets:
        _eval_esp_bucket_gpu_chunk(gpu, xs_g, ys_g, zs_g, L, P_g, z_g, C_g, sp, tab_g, ve_g)
      out[p0:p1] += gpu.to_numpy(ve_g)
  elif (backend == 'numba'):
    nk = _get_esp_numba_kernels()
    fn_poly = nk['eval_poly_bucket_bricks']
    nb_direct = [
      (int(L), db['P'], db['zeta'], db['C_poly'], db['A_far'], db['bound'],
       db['spec']['n_starts'], db['spec']['p_mono'], db['spec']['p_kpow'], db['spec']['mono_lxyz'])
      for L, db in sorted(plan['direct'].items())
    ]
    cl_data = plan['clusters']
    chunk = 65536
    nchunks = max(1, (npts + chunk - 1) // chunk)
    for ci, start in enumerate(range(0, npts, chunk), 1):
      if bool(interrupt):
        return np.zeros(out_shape, dtype=np.float64)
      _notify_status(callback, 'Computing ESP: {0}/{1} ...'.format(ci, nchunks))
      end = min(npts, start + chunk)
      slen = end - start
      perm_c, b_st_c, b_en_c = _build_3d_voxel_bricks(x_flat[start:end], y_flat[start:end], z_flat[start:end], target_pts=48, max_pts=64)
      if (perm_c is not None):
        xs_c = np.ascontiguousarray(x_flat[start:end][perm_c], dtype=np.float64)
        ys_c = np.ascontiguousarray(y_flat[start:end][perm_c], dtype=np.float64)
        zs_c = np.ascontiguousarray(z_flat[start:end][perm_c], dtype=np.float64)
      else:
        xs_c = x_flat[start:end]
        ys_c = y_flat[start:end]
        zs_c = z_flat[start:end]
      ve_c = np.zeros(slen, dtype=np.float64)
      nbricks = int(b_st_c.size)
      if (threads <= 1) or (nbricks <= 4):
        for L_i, Pb, zb, Cb, Ab, bnd_b, nsb, pmb, pkb, mlb in nb_direct:
          fn_poly(xs_c, ys_c, zs_c, b_st_c, b_en_c, 0, nbricks, L_i, Pb, zb, Cb, Ab, bnd_b, nsb, pmb, pkb, mlb, tab, ve_c)
        if (cl_data is not None) and (cl_data['n_clusters'] > 0):
          _eval_esp_clusters_numba_bricks(xs_c, ys_c, zs_c, b_st_c, b_en_c, 0, nbricks, cl_data, tab, nk, ve_c)
      else:
        br_blk = max(4, (nbricks + 2 * threads - 1) // (2 * threads))
        def _nb_br_slice(br0, br1, _xs=xs_c, _ys=ys_c, _zs=zs_c, _bst=b_st_c, _ben=b_en_c, _ve=ve_c):
          for L_i, Pb, zb, Cb, Ab, bnd_b, nsb, pmb, pkb, mlb in nb_direct:
            fn_poly(_xs, _ys, _zs, _bst, _ben, br0, br1, L_i, Pb, zb, Cb, Ab, bnd_b, nsb, pmb, pkb, mlb, tab, _ve)
          if (cl_data is not None) and (cl_data['n_clusters'] > 0):
            _eval_esp_clusters_numba_bricks(_xs, _ys, _zs, _bst, _ben, br0, br1, cl_data, tab, nk, _ve)
        ok = _run_numpy_slices(nbricks, threads, _nb_br_slice, interrupt=interrupt, blk=br_blk, use_blas=False)
        if (not ok):
          return np.zeros(out_shape, dtype=np.float64)
      if (perm_c is not None):
        out[start:end][perm_c] += ve_c
      else:
        out[start:end] += ve_c
  else:
    chunk = 65536
    nchunks = max(1, (npts + chunk - 1) // chunk)
    for ci, start in enumerate(range(0, npts, chunk), 1):
      if bool(interrupt):
        return np.zeros(out_shape, dtype=np.float64)
      _notify_status(callback, 'Computing ESP: {0}/{1} ...'.format(ci, nchunks))
      end = min(npts, start + chunk)
      slen = end - start
      perm_c, b_st_c, b_en_c = _build_3d_voxel_bricks(x_flat[start:end], y_flat[start:end], z_flat[start:end], target_pts=125, max_pts=216)
      if (perm_c is not None):
        xs_c = np.ascontiguousarray(x_flat[start:end][perm_c], dtype=np.float64)
        ys_c = np.ascontiguousarray(y_flat[start:end][perm_c], dtype=np.float64)
        zs_c = np.ascontiguousarray(z_flat[start:end][perm_c], dtype=np.float64)
      else:
        xs_c = x_flat[start:end]
        ys_c = y_flat[start:end]
        zs_c = z_flat[start:end]
      ve_c = np.zeros(slen, dtype=np.float64)
      nbricks = int(b_st_c.size)
      if (threads <= 1) or (nbricks <= 2):
        with _limit_blas_threads(1):
          _eval_esp_plan_np_bricks(xs_c, ys_c, zs_c, b_st_c, b_en_c, 0, nbricks, plan, tab, ve_c)
      else:
        br_blk = max(2, (nbricks + 2 * threads - 1) // (2 * threads))
        def _np_br_slice(br0, br1, _xs=xs_c, _ys=ys_c, _zs=zs_c, _bst=b_st_c, _ben=b_en_c, _ve=ve_c):
          _eval_esp_plan_np_bricks(_xs, _ys, _zs, _bst, _ben, br0, br1, plan, tab, _ve)
        ok = _run_numpy_slices(nbricks, threads, _np_br_slice, interrupt=interrupt, blk=br_blk, use_blas=True)
        if (not ok):
          return np.zeros(out_shape, dtype=np.float64)
      if (perm_c is not None):
        out[start:end][perm_c] += ve_c
      else:
        out[start:end] += ve_c

  if (denshash is not None) and (not bool(interrupt)):
    denslist = precomp[0]
    denscache = precomp[1]
    pos = denslist.pop(0)[1]
    denscache[pos, 0] = orb.total_occup
    denscache[pos, 1:] = out
    denslist.append([denshash, pos])

  return out.reshape(out_shape)


def eval_grid_esp_fft(rho_3d, r0, step_matrix, centers=None, include_nuc=True):
  rho = np.asarray(rho_3d, dtype=np.float64)
  nx, ny, nz = rho.shape
  A = np.asarray(step_matrix, dtype=np.float64)
  r0_v = np.asarray(r0, dtype=np.float64)
  dv = abs(float(np.linalg.det(A)))
  if (dv <= 0.0) or (rho.size == 0):
    return np.zeros_like(rho)

  mx, my, mz = 2 * nx, 2 * ny, 2 * nz
  ix = np.fft.fftfreq(mx, d=1.0 / float(mx))
  iy = np.fft.fftfreq(my, d=1.0 / float(my))
  iz = np.arange(mz // 2 + 1, dtype=np.float64)

  # Build physical displacement vectors dr = A @ [di, dj, dk] on half-z grid (since |A @ [-n]| == |A @ [n]|, wait:
  # for non-orthogonal A, |-di*a1 + dj*a2 + dk*a3| != |di*a1 + dj*a2 + dk*a3| when dk > 0 and di != 0!
  # So build full (mx, my, mz) kernel for exactness on arbitrary skewed/sheared grids!)
  iz_full = np.fft.fftfreq(mz, d=1.0 / float(mz))
  dx = (
    A[0, 0] * ix[:, np.newaxis, np.newaxis]
    + A[0, 1] * iy[np.newaxis, :, np.newaxis]
    + A[0, 2] * iz_full[np.newaxis, np.newaxis, :]
  )
  dy = (
    A[1, 0] * ix[:, np.newaxis, np.newaxis]
    + A[1, 1] * iy[np.newaxis, :, np.newaxis]
    + A[1, 2] * iz_full[np.newaxis, np.newaxis, :]
  )
  dz = (
    A[2, 0] * ix[:, np.newaxis, np.newaxis]
    + A[2, 1] * iy[np.newaxis, :, np.newaxis]
    + A[2, 2] * iz_full[np.newaxis, np.newaxis, :]
  )
  dist = np.sqrt(dx * dx + dy * dy + dz * dz)
  dist[0, 0, 0] = 1.0
  K = dv / dist
  # Self-voxel potential: exact average of 1/r over equal-volume sphere (9*pi/2)^(1/3) * dv^(2/3)
  K[0, 0, 0] = ((4.5 * math.pi) ** (1.0 / 3.0)) * (dv ** (2.0 / 3.0))

  rho_pad = np.zeros((mx, my, mz), dtype=np.float64)
  rho_pad[:nx, :ny, :nz] = rho
  v_elec = -np.fft.irfftn(np.fft.rfftn(rho_pad) * np.fft.rfftn(K), s=(mx, my, mz))[:nx, :ny, :nz]

  if (not include_nuc) or (centers is None):
    return v_elec

  gx = np.arange(nx, dtype=np.float64)[:, np.newaxis, np.newaxis]
  gy = np.arange(ny, dtype=np.float64)[np.newaxis, :, np.newaxis]
  gz = np.arange(nz, dtype=np.float64)[np.newaxis, np.newaxis, :]
  wx = r0_v[0] + A[0, 0] * gx + A[0, 1] * gy + A[0, 2] * gz
  wy = r0_v[1] + A[1, 0] * gx + A[1, 1] * gy + A[1, 2] * gz
  wz = r0_v[2] + A[2, 0] * gx + A[2, 1] * gy + A[2, 2] * gz
  v_nuc = _eval_esp_nuclear(centers, wx.ravel(), wy.ravel(), wz.ravel()).reshape((nx, ny, nz))
  return v_elec + v_nuc


_ERFC_TAB_MAX = 7.5
_ERFC_TAB_N = 8192
_ERFC_TAB_H = _ERFC_TAB_MAX / float(_ERFC_TAB_N)
_ERFC_TAB_INV_H = float(_ERFC_TAB_N) / _ERFC_TAB_MAX
_erfc_hermite_tables = None
_ewald_sr_numba_fn = None


def _get_erfc_hermite_tables():
  global _erfc_hermite_tables
  if (_erfc_hermite_tables is None):
    u = np.linspace(0.0, _ERFC_TAB_MAX, _ERFC_TAB_N + 1, dtype=np.float64)
    f = np.array([math.erfc(float(x)) for x in u], dtype=np.float64)
    df = (-2.0 / math.sqrt(math.pi)) * np.exp(-u * u) * _ERFC_TAB_H
    _erfc_hermite_tables = (f, df)
  return _erfc_hermite_tables


def _erfc_np(x):
  x_arr = np.asarray(x, dtype=np.float64)
  out = np.zeros_like(x_arr, dtype=np.float64)
  mask = (x_arr < _ERFC_TAB_MAX)
  if (not np.any(mask)):
    return out
  xm = np.maximum(x_arr[mask], 0.0)
  f_tab, df_tab = _get_erfc_hermite_tables()
  s = xm * _ERFC_TAB_INV_H
  idx = np.minimum(np.floor(s).astype(np.int32), _ERFC_TAB_N - 1)
  t = s - idx
  t2 = t * t
  t3 = t2 * t
  h00 = 2.0 * t3 - 3.0 * t2 + 1.0
  h10 = t3 - 2.0 * t2 + t
  h01 = -2.0 * t3 + 3.0 * t2
  h11 = t3 - t2
  out[mask] = h00 * f_tab[idx] + h10 * df_tab[idx] + h01 * f_tab[idx + 1] + h11 * df_tab[idx + 1]
  return out


def _nb_ewald_sr_xslice(v_out, x0, x1, r0, A, img_xyz, img_q, img_bounds, sqrt_eta, rcut2):
  n_img = img_xyz.shape[0]
  a00, a10, a20 = A[0, 0], A[1, 0], A[2, 0]
  a01, a11, a21 = A[0, 1], A[1, 1], A[2, 1]
  a02, a12, a22 = A[0, 2], A[1, 2], A[2, 2]
  r0x, r0y, r0z = r0[0], r0[1], r0[2]
  for a in range(n_img):
    ix_lo = img_bounds[a, 0]
    ix_hi = img_bounds[a, 1]
    if (ix_hi <= x0) or (ix_lo >= x1):
      continue
    if (ix_lo < x0):
      ix_lo = x0
    if (ix_hi > x1):
      ix_hi = x1
    iy_lo = img_bounds[a, 2]
    iy_hi = img_bounds[a, 3]
    iz_lo = img_bounds[a, 4]
    iz_hi = img_bounds[a, 5]
    ax, ay, az = img_xyz[a, 0], img_xyz[a, 1], img_xyz[a, 2]
    qa = img_q[a]
    for i in range(ix_lo, ix_hi):
      fi = float(i)
      bx = (r0x - ax) + fi * a00
      by = (r0y - ay) + fi * a10
      bz = (r0z - az) + fi * a20
      for j in range(iy_lo, iy_hi):
        fj = float(j)
        cx = bx + fj * a01 + float(iz_lo) * a02
        cy = by + fj * a11 + float(iz_lo) * a12
        cz = bz + fj * a21 + float(iz_lo) * a22
        for k in range(iz_lo, iz_hi):
          r2 = cx * cx + cy * cy + cz * cz
          if (r2 <= rcut2):
            r = math.sqrt(r2) if (r2 > 1.0e-16) else 1.0e-8
            v_out[i, j, k] += qa * math.erfc(sqrt_eta * r) / r
          cx += a02
          cy += a12
          cz += a22


def _get_ewald_sr_numba_fn():
  global _ewald_sr_numba_fn
  if (_ewald_sr_numba_fn is not None):
    return _ewald_sr_numba_fn
  info = _probe_numba()
  if (not info['available']):
    return None
  numba = info['module']
  try:
    _ewald_sr_numba_fn = numba.njit(nogil=True, fastmath=False, cache=True)(_nb_ewald_sr_xslice)
  except Exception:
    _ewald_sr_numba_fn = numba.njit(nogil=True, fastmath=False, cache=False)(_nb_ewald_sr_xslice)
  return _ewald_sr_numba_fn


def eval_grid_esp_periodic(rho_3d, r0, step_matrix, pbc=(True, True, True), centers=None, include_nuc=True):
  """Compute electrostatic potential V(r) in Hartree/e on a unique periodic
  or partially periodic (3D crystal, 2D slab, or 1D polymer) grid via Ewald
  Gaussian screening + real-FFT Poisson summation.
  """
  pbc_flags = tuple(bool(b) for b in pbc)
  if (not any(pbc_flags)):
    return eval_grid_esp_fft(rho_3d, r0, step_matrix, centers=centers, include_nuc=include_nuc)

  rho = np.asarray(rho_3d, dtype=np.float64)
  nx, ny, nz = rho.shape
  A = np.asarray(step_matrix, dtype=np.float64).reshape(3, 3)
  r0_v = np.asarray(r0, dtype=np.float64).reshape(3)
  dv = abs(float(np.linalg.det(A)))
  if (dv <= 0.0) or (rho.size == 0):
    return np.zeros_like(rho)

  # Pad non-periodic axes with 3x box height (2x vacuum buffer) while keeping periodic axes cyclic
  pad_mult = [1 if pbc_flags[d] else 3 for d in range(3)]
  mx, my, mz = nx * pad_mult[0], ny * pad_mult[1], nz * pad_mult[2]
  if (mx == nx) and (my == ny) and (mz == nz):
    rho_box = rho
  else:
    rho_box = np.zeros((mx, my, mz), dtype=np.float64)
    rho_box[:nx, :ny, :nz] = rho

  L_box = A * np.array([float(mx), float(my), float(mz)], dtype=np.float64)[np.newaxis, :]
  vol_box = abs(float(np.linalg.det(L_box)))
  inv_L_box = np.linalg.inv(L_box)
  B = 2.0 * math.pi * inv_L_box.T

  # Adaptive Ewald screening parameter eta based on Nyquist wavevector
  b_norms = np.linalg.norm(B, axis=0) * np.array([float(mx), float(my), float(mz)], dtype=np.float64) * 0.5
  g_nyquist = float(np.min(b_norms)) if (b_norms.size > 0) else 6.0
  sqrt_eta = float(np.clip(g_nyquist / 5.5, 0.18, 1.20))
  eta = sqrt_eta * sqrt_eta

  # Half-complex frequency grid for rfftn/irfftn: G = m1*B[:,0] + m2*B[:,1] + m3*B[:,2]
  m1 = np.fft.fftfreq(mx, d=1.0 / float(mx))
  m2 = np.fft.fftfreq(my, d=1.0 / float(my))
  m3_r = np.fft.rfftfreq(mz, d=1.0 / float(mz))
  mz_r = m3_r.size

  b1 = m1[:, np.newaxis] * B[:, 0][np.newaxis, :]
  b2 = m2[:, np.newaxis] * B[:, 1][np.newaxis, :]
  b3 = m3_r[:, np.newaxis] * B[:, 2][np.newaxis, :]
  b12 = (b1[:, np.newaxis, :] + b2[np.newaxis, :, :]).reshape(mx * my, 3)
  b12_n2 = np.einsum('ij,ij->i', b12, b12)[:, np.newaxis]
  b3_n2 = np.einsum('ij,ij->i', b3, b3)[np.newaxis, :]
  G2 = np.maximum(0.0, b12_n2 + b3_n2 + 2.0 * np.dot(b12, b3.T)).reshape((mx, my, mz_r))

  # Relative to origin r0_v, exp(-i G.r0) and exp(+i G.r0) cancel identically
  rhoG_el = dv * np.fft.rfftn(rho_box)

  active_q = []
  active_r = []
  if include_nuc and (centers is not None):
    for c in centers:
      q = float(c.get('charge', c.get('Z', 0)))
      if (abs(q) > 1.0e-14):
        active_q.append(q)
        active_r.append(np.asarray(c['xyz'], dtype=np.float64).reshape(3))

  if active_q:
    q_arr = np.array(active_q, dtype=np.float64)
    r_arr = np.array(active_r, dtype=np.float64)
    # Separable 1D structure-factor phases: G.(r_a - r0) = 2*pi*(m1*f1 + m2*f2 + m3*f3)
    f_box = np.dot(r_arr - r0_v[np.newaxis, :], inv_L_box.T)
    twopi_i = -2j * math.pi
    E1 = q_arr[:, np.newaxis] * np.exp((twopi_i * f_box[:, 0:1]) * m1[np.newaxis, :])
    E2 = np.exp((twopi_i * f_box[:, 1:2]) * m2[np.newaxis, :])
    E3 = np.exp((twopi_i * f_box[:, 2:3]) * m3_r[np.newaxis, :])
    rhoG_nuc = np.einsum('ai,aj,ak->ijk', E1, E2, E3, optimize=True)
    rhoG_nuc *= np.exp(-G2 / (4.0 * eta))
  else:
    rhoG_nuc = 0.0

  coulG = np.where(G2 > 1.0e-12, 4.0 * math.pi / np.maximum(G2, 1.0e-30), 0.0)
  vG = (rhoG_nuc - rhoG_el) * (coulG / vol_box)
  v_full = np.fft.irfftn(vG, s=(mx, my, mz)) * float(mx * my * mz)
  v_out = np.ascontiguousarray(v_full[:nx, :ny, :nz], dtype=np.float64)

  if active_q:
    rcut = 6.0 / sqrt_eta
    rcut2 = rcut * rcut
    col_heights = np.array([
      vol_box / max(1.0e-12, float(np.linalg.norm(np.cross(L_box[:, (d + 1) % 3], L_box[:, (d + 2) % 3]))))
      for d in range(3)
    ], dtype=np.float64)
    nmax = [
      (int(math.ceil(rcut / col_heights[d])) + 1) if pbc_flags[d] else 0
      for d in range(3)
    ]
    L_prim = A * np.array([float(nx), float(ny), float(nz)], dtype=np.float64)[np.newaxis, :]
    inv_L_prim = np.linalg.inv(L_prim)
    inv_A = np.linalg.inv(A)
    hw = np.ceil(np.linalg.norm(inv_A, axis=1) * rcut).astype(np.int32) + 1
    n_grid_arr = np.array([nx, ny, nz], dtype=np.int32)

    # Generate lattice shifts once and keep only atom images whose rcut box intersects [0..nx, 0..ny, 0..nz)
    sh_i0, sh_i1, sh_i2 = np.meshgrid(
      np.arange(-nmax[0], nmax[0] + 1, dtype=np.float64),
      np.arange(-nmax[1], nmax[1] + 1, dtype=np.float64),
      np.arange(-nmax[2], nmax[2] + 1, dtype=np.float64),
      indexing='ij',
    )
    lv_all = np.dot(np.column_stack([sh_i0.ravel(), sh_i1.ravel(), sh_i2.ravel()]), L_prim.T)

    frac_prim = np.dot(r_arr - r0_v[np.newaxis, :], inv_L_prim.T)
    for d in range(3):
      if pbc_flags[d]:
        frac_prim[:, d] -= np.floor(frac_prim[:, d])
    r_bases = r0_v[np.newaxis, :] + np.dot(frac_prim, L_prim.T)

    all_imgs = (r_bases[:, np.newaxis, :] + lv_all[np.newaxis, :, :]).reshape(-1, 3)
    all_qs = np.repeat(q_arr, lv_all.shape[0])
    uc_all = np.dot(all_imgs - r0_v[np.newaxis, :], inv_A.T)
    lo_all = np.maximum(0, np.floor(uc_all).astype(np.int32) - hw[np.newaxis, :])
    hi_all = np.minimum(n_grid_arr[np.newaxis, :], np.ceil(uc_all).astype(np.int32) + (hw[np.newaxis, :] + 1))
    valid_img = np.all(lo_all < hi_all, axis=1)

    v_out -= (math.pi * float(np.sum(q_arr))) / (eta * vol_box)

    if np.any(valid_img):
      img_xyz = np.ascontiguousarray(all_imgs[valid_img], dtype=np.float64)
      img_q = np.ascontiguousarray(all_qs[valid_img], dtype=np.float64)
      lo_v = lo_all[valid_img]
      hi_v = hi_all[valid_img]
      img_bounds = np.ascontiguousarray(
        np.column_stack([lo_v[:, 0], hi_v[:, 0], lo_v[:, 1], hi_v[:, 1], lo_v[:, 2], hi_v[:, 2]]),
        dtype=np.int32,
      )
      r0_c = np.ascontiguousarray(r0_v, dtype=np.float64)
      A_c = np.ascontiguousarray(A, dtype=np.float64)

      nb_sr = _get_ewald_sr_numba_fn()
      threads = _config['threads']
      if (nb_sr is not None):
        if (nx <= 4) or (nx * ny * nz <= 4096) or (threads <= 1):
          nb_sr(v_out, 0, nx, r0_c, A_c, img_xyz, img_q, img_bounds, sqrt_eta, rcut2)
        else:
          eff_t = min(threads, nx)
          blk_x = max(1, (nx + eff_t - 1) // eff_t)
          _run_numpy_slices(
            nx, eff_t,
            lambda s0, s1: nb_sr(v_out, s0, s1, r0_c, A_c, img_xyz, img_q, img_bounds, sqrt_eta, rcut2),
            blk=blk_x, use_blas=False,
          )
      else:
        for idx_a in range(img_xyz.shape[0]):
          x0, x1, y0, y1, z0, z1 = img_bounds[idx_a]
          sx = np.arange(x0, x1, dtype=np.float64)
          sy = np.arange(y0, y1, dtype=np.float64)
          sz = np.arange(z0, z1, dtype=np.float64)
          dx_i = (r0_v[0] - img_xyz[idx_a, 0]) + sx[:, None, None] * A[0, 0] + sy[None, :, None] * A[0, 1] + sz[None, None, :] * A[0, 2]
          dy_i = (r0_v[1] - img_xyz[idx_a, 1]) + sx[:, None, None] * A[1, 0] + sy[None, :, None] * A[1, 1] + sz[None, None, :] * A[1, 2]
          dz_i = (r0_v[2] - img_xyz[idx_a, 2]) + sx[:, None, None] * A[2, 0] + sy[None, :, None] * A[2, 1] + sz[None, None, :] * A[2, 2]
          r2 = dx_i * dx_i + dy_i * dy_i + dz_i * dz_i
          hit = (r2 <= rcut2)
          if np.any(hit):
            r_hit = np.sqrt(np.maximum(r2[hit], 1.0e-16))
            sub_v = v_out[x0:x1, y0:y1, z0:z1]
            sub_v[hit] += img_q[idx_a] * _erfc_np(sqrt_eta * r_hit) / r_hit

  # Yeh-Berkowitz planar dipole correction for 2D slabs (single non-periodic axis, separable O(N) projection)
  if (sum(1 for b in pbc_flags if b) == 2):
    p1, p2 = [d for d in range(3) if pbc_flags[d]]
    n_perp = np.cross(A[:, p1], A[:, p2])
    n_norm = float(np.linalg.norm(n_perp))
    if (n_norm > 1.0e-12):
      n_perp = n_perp / n_norm
      n_slab = (nx, ny, nz)
      r_mid = r0_v + 0.5 * sum((float(max(0, n_slab[d] - 1)) * A[:, d]) for d in range(3))
      z0 = float(np.dot(r0_v - r_mid, n_perp)) + np.arange(nx, dtype=np.float64) * float(np.dot(A[:, 0], n_perp))
      z1 = np.arange(ny, dtype=np.float64) * float(np.dot(A[:, 1], n_perp))
      z2 = np.arange(nz, dtype=np.float64) * float(np.dot(A[:, 2], n_perp))
      m_perp = -dv * (
        float(np.dot(np.sum(rho, axis=(1, 2)), z0))
        + float(np.dot(np.sum(rho, axis=(0, 2)), z1))
        + float(np.dot(np.sum(rho, axis=(0, 1)), z2))
      )
      if active_q:
        m_perp += float(np.dot(q_arr, np.dot(r_arr - r_mid[np.newaxis, :], n_perp)))
      coeff = (4.0 * math.pi * m_perp) / vol_box
      v_out += coeff * (z0[:, np.newaxis, np.newaxis] + z1[np.newaxis, :, np.newaxis] + z2[np.newaxis, np.newaxis, :])

  return v_out
