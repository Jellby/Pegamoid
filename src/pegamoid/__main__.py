################################################################################
# CLI entry point for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import sys


def main():
  # Headless operation (export or listing) without the GUI
  from pegamoid.cli import is_headless
  if is_headless(sys.argv[1:]):
    from pegamoid.cli import main as cli_main
    cli_main(sys.argv[1:])
    return

  # VTK & Qt not supported on Wayland yet (including WSLg, where XDG_SESSION_TYPE is unset)...
  if (not os.environ.get('QT_QPA_PLATFORM')) and (
    (os.environ.get('XDG_SESSION_TYPE') == 'wayland') or bool(os.environ.get('WAYLAND_DISPLAY'))
  ):
    os.environ['QT_QPA_PLATFORM'] = 'xcb'

  from pegamoid.fileio import order_cli_file_list
  from pegamoid.importqt import QApplication, exec_qt, ensure_c_numeric_locale
  from pegamoid.pegamoid import MainWindow

  app = QApplication(sys.argv)
  ensure_c_numeric_locale()
  win = MainWindow()
  cli_files = [os.path.abspath(p) for p in sys.argv[1:4] if p]
  if cli_files:
    ordered = order_cli_file_list(cli_files)
    win.load_files(ordered, explicit_multi=(len(ordered) > 1), from_dialog=False)
  rc = exec_qt(app)
  # orderly cleanup
  del win
  del app
  sys.exit(rc)


if __name__ == '__main__':
  main()
