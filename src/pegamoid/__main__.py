################################################################################
# CLI entry point for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import sys


def main():
  # VTK & Qt not supported on Wayland yet...
  if os.environ.get('XDG_SESSION_TYPE') == 'wayland':
    os.environ['QT_QPA_PLATFORM'] = 'xcb'

  import h5py
  from pegamoid.importqt import QApplication, exec_qt
  from pegamoid.pegamoid import MainWindow

  app = QApplication(sys.argv)
  win = MainWindow()
  f1 = None
  f2 = None
  try:
    f1 = os.path.abspath(sys.argv[1])
    try:
      f2 = os.path.abspath(sys.argv[2])
    except IndexError:
      pass
  except IndexError:
    pass
  if f2:
    if h5py.is_hdf5(f2):
      win.filename = f2
      win.otherfile = f1
    else:
      win.filename = f1
      win.otherfile = f2
  else:
    win.filename = f1
  rc = exec_qt(app)
  # orderly cleanup
  del win
  del app
  sys.exit(rc)


if __name__ == '__main__':
  main()
