################################################################################
# Shared fixtures for the Pegamoid test suite
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import sys
import tempfile

import pytest

# Never read or write the user's Pegamoid settings during tests
_CFG_DIR = tempfile.mkdtemp(prefix='pegamoid-tests-')
os.environ['XDG_CONFIG_HOME'] = _CFG_DIR
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
if os.path.isdir(_SRC) and (_SRC not in sys.path):
  sys.path.insert(0, _SRC)

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'samples')


def sample(name):
  path = os.path.join(SAMPLES, name)
  if (not os.path.exists(path)):
    pytest.skip('sample {0} not available'.format(name))
  return path


@pytest.fixture(scope='session')
def can_render():
  try:
    from pegamoid.render import _offscreen_render_window
    rw = _offscreen_render_window()
    rw.SetOffScreenRendering(1)
    rw.SetSize(8, 8)
    rw.Render()
    rw.Finalize()
  except Exception:
    pytest.skip('offscreen rendering not available')
  return True
