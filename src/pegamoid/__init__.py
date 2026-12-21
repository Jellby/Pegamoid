################################################################################
# Pegamoid: Orbital viewer for OpenMolcas
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os as _os

_INITIAL_OMP_THREADS = _os.environ.get('OMP_NUM_THREADS')


def _init_thread_env():
  ncpu = _os.cpu_count() or 1
  t = None
  for var in ('PEGAMOID_THREADS', 'OMP_NUM_THREADS'):
    val = _os.environ.get(var)
    if (val is not None):
      try:
        n = int(str(val).strip())
        if (n >= 1):
          t = n if (var == 'PEGAMOID_THREADS') else min(ncpu, n)
          break
      except (ValueError, TypeError):
        pass
  if (t is None):
    t = min(4, ncpu)
  t_str = str(t)
  for var in (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'BLIS_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS',
  ):
    _os.environ.setdefault(var, t_str)


_init_thread_env()

_DEBUG_MODE = None


def _env_debug():
  val = _os.environ.get('PEGAMOID_DEBUG', '').strip().lower()
  return bool(val) and (val not in ('0', 'false', 'no', 'off'))


def is_debug():
  if (_DEBUG_MODE is not None):
    return bool(_DEBUG_MODE)
  return _env_debug()


def set_debug(enabled):
  global _DEBUG_MODE
  _DEBUG_MODE = None if (enabled is None) else bool(enabled)
  eff = is_debug()
  import sys as _sys
  vtk_mod = _sys.modules.get('pegamoid.vtk_tools')
  if (vtk_mod is not None) and hasattr(vtk_mod, 'configure_vtk_diagnostics'):
    vtk_mod.configure_vtk_diagnostics(debug=eff)
  qt_mod = _sys.modules.get('pegamoid.importqt')
  if (qt_mod is not None) and hasattr(qt_mod, 'configure_qt_diagnostics'):
    qt_mod.configure_qt_diagnostics(debug=eff)
  return eff


__appname__ = 'Pegamoid'
__author__ = 'Ignacio Fdez. Galván'
__copyright__ = 'Copyright © 2018–2020,2022–2026'
__license__ = 'GPL v3.0'
__version__ = '3.0.0'
