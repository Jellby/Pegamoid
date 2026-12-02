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

__appname__ = 'Pegamoid'
__author__ = 'Ignacio Fdez. Galván'
__copyright__ = 'Copyright © 2018–2020,2022–2026'
__license__ = 'GPL v3.0'
__version__ = '3.0.0'
