################################################################################
# Find a Qt interface to import
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import enum
import locale
import os
import sys
import traceback
from pegamoid import __appname__, is_debug as _pegamoid_is_debug

# VTK & Qt not supported on Wayland yet (including WSLg, where XDG_SESSION_TYPE is unset)...
if (not os.environ.get('QT_QPA_PLATFORM')) and (
  (os.environ.get('XDG_SESSION_TYPE') == 'wayland') or bool(os.environ.get('WAYLAND_DISPLAY'))
):
  os.environ['QT_QPA_PLATFORM'] = 'xcb'

tb = ''
try:
  from qtpy.QtCore import Qt, QObject, QThread, QEvent, QSettings, QTimer, QRectF, QSize
  import qtpy.QtCore as QtCore
  from qtpy.QtWidgets import *
  from qtpy.QtGui import *
  from qtpy import uic
  import qtpy
  v = qtpy.PYQT_VERSION
  if v is None:
    v = qtpy.PYSIDE_VERSION
  QtAPI = qtpy.API_NAME
  if ('PyQt4' in QtAPI):
    QtAPI = 'PyQt4'
  QtVersion = '{0} {1} (Qt {2})'.format(QtAPI, v, qtpy.QT_VERSION)
except Exception:
  tb += traceback.format_exc()
  try:
    from PyQt6.QtCore import Qt, QObject, QThread, QEvent, QSettings, QTimer, QRectF, QSize, PYQT_VERSION_STR, QT_VERSION_STR
    import PyQt6.QtCore as QtCore
    import PyQt6.QtWidgets as _QtWidgets
    import PyQt6.QtGui as _QtGui
    for _mod in (QtCore, _QtGui, _QtWidgets):
      for _cls_name, _cls in _mod.__dict__.items():
        if _cls_name.startswith('Q') and isinstance(_cls, type):
          for _attr_name, _attr in list(_cls.__dict__.items()):
            if _attr_name and _attr_name[0].isupper() and isinstance(_attr, enum.EnumMeta):
              for _ename, _eval in _attr.__members__.items():
                setattr(_cls, _ename, _eval)
    _QtGui.QSinglePointEvent.pos = lambda self: self.position().toPoint()
    _QtGui.QSinglePointEvent.globalPos = lambda self: self.globalPosition().toPoint()
    from PyQt6.QtWidgets import *
    from PyQt6.QtGui import *
    from PyQt6 import uic
    QtAPI = 'PyQt6'
    QtVersion = 'PyQt6 {0} (Qt {1})'.format(PYQT_VERSION_STR, QT_VERSION_STR)
  except ImportError:
    tb += traceback.format_exc()
    try:
      from PyQt5.QtCore import Qt, QObject, QThread, QEvent, QSettings, QTimer, QRectF, QSize, PYQT_VERSION_STR, QT_VERSION_STR
      import PyQt5.QtCore as QtCore
      from PyQt5.QtWidgets import *
      from PyQt5.QtGui import *
      from PyQt5 import uic
      QtAPI = 'PyQt5'
      QtVersion = 'PyQt5 {0} (Qt {1})'.format(PYQT_VERSION_STR, QT_VERSION_STR)
    except ImportError:
      tb += traceback.format_exc()
      try:
        from PyQt4.QtCore import Qt, QObject, QThread, QEvent, QSettings, QTimer, QRectF, QSize, PYQT_VERSION_STR, QT_VERSION_STR
        import PyQt4.QtCore as QtCore
        from PyQt4.QtGui import *
        from PyQt4 import uic
        QtAPI = 'PyQt4'
        QtVersion = 'PyQt4 {0} (Qt {1})'.format(PYQT_VERSION_STR, QT_VERSION_STR)
      except ImportError:
        tb += traceback.format_exc()
        print(tb)
        print('{0} needs python Qt bindings.'.format(__appname__))
        print('Please install at least one of: qtpy, PyQt6, PyQt5, PyQt4, PySide6, PySide2')
        sys.exit(1)

from pegamoid.vtk_tools import vtk
try:
  import vtkmodules.qt as _vtk_qt
  _vtk_qt_alt = None
except ImportError:
  import vtk.qt as _vtk_qt
  _vtk_qt_alt = None

_vtk_qt.PyQtImpl = QtAPI
if ('vtk' in sys.modules) and hasattr(sys.modules['vtk'], 'qt'):
  sys.modules['vtk'].qt.PyQtImpl = QtAPI
_is_offscreen = (os.environ.get('QT_QPA_PLATFORM', '') == 'offscreen') and ('VTK_DEFAULT_OPENGL_WINDOW' not in os.environ)
_gl_base = 'QWidget' if _is_offscreen else ('QOpenGLWidget' if (QtAPI in ('PyQt6', 'PySide6')) else 'QGLWidget')

try:
  if os.environ.get('PEGAMOID_NO_QGL', None) or _is_offscreen:
    raise ImportError
  _vtk_qt.QVTKRWIBase = _gl_base
  try:
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
  except ImportError:
    from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
  QtVersion += ' with QtOpenGL'
except ImportError:
  _vtk_qt.QVTKRWIBase = 'QWidget'
  try:
    try:
      from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    except ImportError:
      from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
  except ImportError:
    print(traceback.format_exc())
    print('VTK {0} does not support {1}.'.format(vtk.vtkVersion.GetVTKVersion(), QtAPI))
    sys.exit(1)


def ensure_c_numeric_locale():
  try:
    locale.setlocale(locale.LC_NUMERIC, 'C')
  except Exception:
    pass
  try:
    QtCore.QLocale.setDefault(QtCore.QLocale.c())
  except Exception:
    pass


ensure_c_numeric_locale()

_qt_msg_handler = None


def _write_qt_message(text):
  try:
    if isinstance(text, bytes):
      text = text.decode('utf-8', 'replace')
    sys.stderr.write('{0}\n'.format(text))
    sys.stderr.flush()
  except Exception:
    pass


def configure_qt_diagnostics(debug=False):
  """Hide non-error Qt messages (Debug/Info/Warning) unless ``debug`` is True.

  Messages are always written to stderr by our own handler: Qt's default one
  may send them to the system log (e.g. journald) when stderr is not a console.
  """
  global _qt_msg_handler
  msg_enum = getattr(QtCore, 'QtMsgType', QtCore)
  err_types = tuple(
    t for t in (
      getattr(msg_enum, name, getattr(QtCore, name, None))
      for name in ('QtCriticalMsg', 'QtFatalMsg')
    )
    if (t is not None)
  )
  fmt = getattr(QtCore, 'qFormatLogMessage', None)
  if hasattr(QtCore, 'qInstallMessageHandler'):
    def _handler(msg_type, context, message):
      if debug or (msg_type in err_types):
        text = message
        if (fmt is not None):
          try:
            text = fmt(msg_type, context, message)
          except Exception:
            pass
        _write_qt_message(text)
    # Install before dropping the old reference, so Qt never holds a freed callback
    QtCore.qInstallMessageHandler(_handler)
    _qt_msg_handler = _handler
  elif hasattr(QtCore, 'qInstallMsgHandler'):
    def _handler(msg_type, message):
      if debug or (msg_type in err_types):
        _write_qt_message(message)
    # Install before dropping the old reference, so Qt never holds a freed callback
    QtCore.qInstallMsgHandler(_handler)
    _qt_msg_handler = _handler


configure_qt_diagnostics(debug=_pegamoid_is_debug())


def exec_qt(obj, *args):
  fn = getattr(obj, 'exec', None) or getattr(obj, 'exec_')
  return fn(*args)


def qt_to_qsize(value, min_w=200, min_h=200):
  if (value is None):
    return None
  sz = value
  if (not isinstance(sz, QSize)):
    if hasattr(sz, 'toSize'):
      sz = sz.toSize()
    else:
      return None
  if (not sz.isValid()) or (sz.width() < min_w) or (sz.height() < min_h):
    return None
  return QSize(sz.width(), sz.height())
