################################################################################
# CLI entry point for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import sys
import warnings


def _parse_gui_argv(argv):
  debug = False
  qt_argv = [argv[0]] if argv else ['pegamoid']
  raw_files = []
  after_ddash = False
  for arg in (argv[1:] if argv else ()):
    if (not after_ddash) and (arg == '--'):
      after_ddash = True
      continue
    if (not after_ddash) and (arg == '--debug'):
      debug = True
      continue
    qt_argv.append(arg)
    raw_files.append(arg)
  return (debug, qt_argv, raw_files)


def main():
  # Headless operation (export or listing) without the GUI
  from pegamoid.cli import is_headless
  if is_headless(sys.argv[1:]):
    from pegamoid.cli import main as cli_main
    cli_main(sys.argv[1:])
    return

  from pegamoid import is_debug, set_debug
  cli_debug, qt_argv, raw_files = _parse_gui_argv(sys.argv)
  debug = cli_debug or is_debug()
  set_debug(debug)
  if (not debug):
    warnings.filterwarnings('ignore')

  # VTK & Qt not supported on Wayland yet (including WSLg, where XDG_SESSION_TYPE is unset)...
  if (not os.environ.get('QT_QPA_PLATFORM')) and (
    (os.environ.get('XDG_SESSION_TYPE') == 'wayland') or bool(os.environ.get('WAYLAND_DISPLAY'))
  ):
    os.environ['QT_QPA_PLATFORM'] = 'xcb'

  from pegamoid.fileio import order_cli_file_list
  from pegamoid.importqt import QApplication, exec_qt, ensure_c_numeric_locale, configure_qt_diagnostics
  from pegamoid.pegamoid import MainWindow

  configure_qt_diagnostics(debug=debug)
  app = QApplication(qt_argv)
  ensure_c_numeric_locale()
  win = MainWindow()
  cli_files = [os.path.abspath(p) for p in raw_files[:3] if p]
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
