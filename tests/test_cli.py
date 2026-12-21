################################################################################
# Tests for the command-line interface
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import subprocess
import sys

import numpy as np

from conftest import sample

from pegamoid.cli import run, is_headless
from pegamoid.fileio import read_file
from pegamoid.vtk_tools import check_vtk_opengl, format_opengl_error


def test_is_headless():
  assert is_headless(['--png', 'x.png', 'a.h5'])
  assert is_headless(['--cube=x.cube', 'a.h5'])
  assert not is_headless(['a.h5'])
  assert not is_headless([])


def test_list(capsys):
  assert run(['--list', '--defaults', '-q', sample('formaldehyde.rassi.h5')]) == 0
  out = capsys.readouterr().out
  assert 'Difference' in out and 'HOMO' in out


def test_batch_cube(tmp_path):
  pattern = str(tmp_path / 'mo_{orbital}_{sym}.cube')
  rc = run(['--orbital', '7-8', '--cube', pattern, '--points', '15', '--defaults', '-q',
            sample('formaldehyde.rassi.h5')])
  assert rc == 0
  files = sorted(os.listdir(str(tmp_path)))
  assert files == ['mo_7_a.cube', 'mo_8_b.cube']
  g = read_file(str(tmp_path / files[0]))
  assert max(g.raw_ngrid) == 15


def test_errors(tmp_path, capsys):
  assert run(['--orbital', '999', '--cube', str(tmp_path / 'x.cube'), '--defaults', '-q', sample('formaldehyde.rassi.h5')]) == 1
  assert 'not available' in capsys.readouterr().err
  assert run(['--set', 'Bogus', '--list', '--defaults', '-q', sample('formaldehyde.rassi.h5')]) == 1


def test_png(tmp_path, can_render):
  fn = str(tmp_path / 'esp.png')
  rc = run(['--orbital', 'density', '--color-by', 'esp', '--isovalue', '0.002', '--png', fn,
            '--size', '120x90', '--points', '15', '--defaults', '-q', sample('formaldehyde.rassi.h5')])
  assert rc == 0
  assert os.path.getsize(fn) > 0


def test_periodic_cell_shift_cli(tmp_path):
  fn0 = str(tmp_path / 'u0.cube')
  fn1 = str(tmp_path / 'u1.cube')
  assert run(['--cube', fn0, '--defaults', '-q', sample('CHGCAR.urea')]) == 0
  assert run(['--cell-shift', '-0.5,0,-0.2', '--cube', fn1, '--defaults', '-q', sample('CHGCAR.urea')]) == 0
  g0 = read_file(fn0)
  g1 = read_file(fn1)
  assert list(g0.raw_ngrid) == list(g1.raw_ngrid)
  assert not (g0.origin == g1.origin).all()


def test_conditional_densities_cli(tmp_path, capsys):
  h5 = sample('formaldehyde.rassi.h5')
  fn_tot = str(tmp_path / 'p_tot.cube')
  fn_a = str(tmp_path / 'p_a.cube')
  fn_b = str(tmp_path / 'p_b.cube')
  fn_h = str(tmp_path / 'h_a.cube')

  assert run(['--set', 'Transition', '--root', '1,2', '--orbital', 'particle',
              '--points', '15', '--cube', fn_tot, '--defaults', '-q', h5]) == 0
  assert run(['--set', 'Transition', '--root', '1,2', '--orbital', 'conditional-particle',
              '--atoms', '1,2', '--points', '15', '--cube', fn_a, '--defaults', '-q', h5]) == 0
  assert run(['--set', 'Transition', '--root', '1,2', '--orbital', 'conditional-particle',
              '--atoms', 'H', '--points', '15', '--cube', fn_b, '--defaults', '-q', h5]) == 0
  assert run(['--set', 'WFA', '--root', 'S0-S1_NTO', '--orbital', 'conditional-hole',
              '--atoms', 'C1,O2', '--points', '15', '--cube', fn_h, '--defaults', '-q', h5]) == 0

  v_tot = np.asarray(read_file(fn_tot).mo(0))
  v_a = np.asarray(read_file(fn_a).mo(0))
  v_b = np.asarray(read_file(fn_b).mo(0))
  v_h = np.asarray(read_file(fn_h).mo(0))
  assert np.max(np.abs((v_a + v_b) - v_tot)) < 1e-5
  assert np.max(v_h) <= 1e-6 and np.min(v_h) < -1e-3

  # Missing --atoms, invalid --atoms, and --atoms with non-conditional orbital fail cleanly
  assert run(['--set', 'Transition', '--root', '1,2', '--orbital', 'conditional-particle',
              '--cube', fn_a, '--defaults', '-q', h5]) == 1
  assert '--atoms' in capsys.readouterr().err
  assert run(['--set', 'Transition', '--root', '1,2', '--orbital', 'conditional-particle',
              '--atoms', '99', '--cube', fn_a, '--defaults', '-q', h5]) == 1
  assert 'out of range' in capsys.readouterr().err
  assert run(['--set', 'Transition', '--root', '1,2', '--orbital', 'particle',
              '--atoms', '1,2', '--cube', fn_a, '--defaults', '-q', h5]) == 1
  assert 'conditional' in capsys.readouterr().err


def test_unpaired_density_cli(tmp_path, capsys):
  assert run(['--list', '--defaults', '-q', sample('NO.rasscf.h5')]) == 0
  assert 'unpaired' in capsys.readouterr().out

  assert run(['--list', '--defaults', '-q', sample('NiCO4.scf.h5')]) == 0
  assert 'unpaired' not in capsys.readouterr().out

  fn_u = str(tmp_path / 'no_unpaired.cube')
  assert run(['--set', 'State', '--root', '1', '--orbital', 'unpaired',
              '--points', '15', '--cube', fn_u, '--defaults', '-q', sample('NO.rasscf.h5')]) == 0
  g_u = read_file(fn_u)
  vals = np.asarray(g_u.mo(0))
  assert float(np.min(vals)) >= -1e-6 and float(np.max(vals)) > 1e-2

  assert run(['--orbital', 'unpaired', '--cube', fn_u, '--defaults', '-q', sample('NiCO4.scf.h5')]) == 1
  assert 'not available' in capsys.readouterr().err


def test_camera_cli(tmp_path, capsys, can_render):
  h5 = sample('formaldehyde.rassi.h5')
  fn_def = str(tmp_path / 'def.png')
  fn_kv = str(tmp_path / 'kv.png')
  fn_neg = str(tmp_path / 'neg.png')

  assert run(['--png', fn_def, '--size', '120x90', '--points', '14', '--defaults', '-q', h5]) == 0
  assert run([
    '--camera', 'pos=12,-8,10:focal=0,0,0:up=0,0,1:scale=4.5:angle=30:proj=ortho',
    '--png', fn_kv, '--size', '120x90', '--points', '14', '--defaults', '-q', h5,
  ]) == 0
  # Leading negative number in --camera without '=' (tests _SIGNED_VALUE_OPTS)
  assert run([
    '--camera', '-12,8,10,0,0,0,0,0,1,4.5,30,1',
    '--png', fn_neg, '--size', '120x90', '--points', '14', '--defaults', '-q', h5,
  ]) == 0
  assert os.path.getsize(fn_kv) > 0 and os.path.getsize(fn_neg) > 0
  with open(fn_def, 'rb') as f1, open(fn_kv, 'rb') as f2:
    assert f1.read() != f2.read()

  assert run(['--camera', 'pos=0,0,0:focal=0,0,0', '--png', fn_kv, '--defaults', '-q', h5]) == 1
  assert 'coincide' in capsys.readouterr().err


def test_wayland_wslg_and_opengl_guard(tmp_path, monkeypatch):
  class _FakeRW:
    def __init__(self, cls_name, ctx=None, ok=0):
      self._cls = cls_name
      self._ctx = ctx
      self._ok = ok
    def GetClassName(self):
      return self._cls
    def Initialize(self):
      pass
    def GetGenericContext(self):
      return self._ctx
    def SupportsOpenGL(self):
      return self._ok

  assert check_vtk_opengl(None, require_window=True)[0] is False
  assert check_vtk_opengl(_FakeRW('vtkEGLRenderWindow', ok=1), require_window=True)[0] is False
  assert check_vtk_opengl(_FakeRW('vtkOSOpenGLRenderWindow', ctx=None), require_window=True)[0] is False
  assert check_vtk_opengl(_FakeRW('vtkOSOpenGLRenderWindow', ctx=None), require_window=False)[0] is False
  assert check_vtk_opengl(_FakeRW('vtkOSOpenGLRenderWindow', ctx='_ptr'), require_window=False)[0] is True

  monkeypatch.setenv('CONDA_PREFIX', '/fake/conda')
  monkeypatch.setenv('WSL_DISTRO_NAME', 'Ubuntu')
  msg = format_opengl_error('test reason', interactive=True)
  assert 'OpenGL 3.2+' in msg
  assert 'libstdcxx-ng' in msg
  assert 'WSL' in msg

  if sys.platform.startswith('linux'):
    src_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
    env = dict(os.environ)
    env['PYTHONPATH'] = src_dir + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env['XDG_CONFIG_HOME'] = str(tmp_path)
    env.pop('XDG_SESSION_TYPE', None)
    env.pop('QT_QPA_PLATFORM', None)
    env['WAYLAND_DISPLAY'] = 'wayland-0'
    probe = subprocess.run(
      [
        sys.executable, '-c',
        'import os, sys\n'
        'try:\n'
        '  import qtpy\n'
        'except Exception:\n'
        '  try:\n'
        '    import PyQt5\n'
        '  except Exception:\n'
        '    try:\n'
        '      import PyQt6\n'
        '    except Exception:\n'
        '      sys.exit(77)\n'
        'import pegamoid.importqt\n'
        'assert os.environ.get("QT_QPA_PLATFORM") == "xcb", os.environ.get("QT_QPA_PLATFORM")\n',
      ],
      env=env, capture_output=True, text=True,
    )
    if (probe.returncode != 77):
      assert probe.returncode == 0, probe.stderr

      env2 = dict(env)
      env2['QT_QPA_PLATFORM'] = 'minimal'
      env2.pop('DISPLAY', None)
      env2.pop('WAYLAND_DISPLAY', None)
      env2.pop('VTK_DEFAULT_OPENGL_WINDOW', None)
      env2['CONDA_PREFIX'] = '/fake/conda'
      env2['WSL_DISTRO_NAME'] = 'Ubuntu'
      res = subprocess.run(
        [
          sys.executable, '-c',
          'from pegamoid.importqt import QApplication\n'
          'from pegamoid.pegamoid import MainWindow\n'
          'app = QApplication([])\n'
          'MainWindow()\n',
        ],
        env=env2, capture_output=True, text=True,
      )
      assert res.returncode == 1, (res.returncode, res.stderr)
      assert 'OpenGL 3.2+' in res.stderr
      assert 'libstdcxx-ng' in res.stderr
      assert 'WSL' in res.stderr


def test_filter_and_composition_cli(tmp_path, capsys):
  import pytest
  import pegamoid.api as pg

  # Verify --help formats cleanly (including %% in --filter help text)
  with pytest.raises(SystemExit) as exc:
    run(['--help'])
  assert exc.value.code == 0
  assert '--filter' in capsys.readouterr().out

  h5 = sample('NiCO4.scf.h5')
  s_ref = pg.load(h5, use_settings=False)
  exp_d50 = [o.index for o in s_ref.filter_orbitals('Ni d >= 50%')]
  assert len(exp_d50) >= 2

  # --list shows Löwdin column and summaries; --list --filter restricts output
  assert run(['--list', '--defaults', '-q', h5]) == 0
  out_all = capsys.readouterr().out
  assert u'Löwdin' in out_all and 'NI d' in out_all

  assert run(['--list', '--filter', 'Ni d >= 50%', '--defaults', '-q', h5]) == 0
  out_flt = capsys.readouterr().out
  assert "Orbitals matching 'Ni d >= 50%' ({0} of {1}):".format(len(exp_d50), len(s_ref.orbitals)) in out_flt

  # Batch --filter without --orbital exports all matching orbitals
  out_dir1 = tmp_path / 'batch_all'
  out_dir1.mkdir()
  assert run([
    '--filter', 'Ni d >= 50%', '--points', '10',
    '--cube', str(out_dir1 / 'mo_{orbital}.cube'), '--defaults', '-q', h5,
  ]) == 0
  got_files1 = sorted(os.listdir(str(out_dir1)))
  assert got_files1 == sorted('mo_{0}.cube'.format(i) for i in exp_d50)

  # Combining --orbital range with --filter intersects both selections
  sub_hi = exp_d50[0]
  out_dir2 = tmp_path / 'batch_sub'
  out_dir2.mkdir()
  assert run([
    '--orbital', '1-{0}'.format(sub_hi), '--filter', 'Ni d >= 50%', '--points', '10',
    '--cube', str(out_dir2 / 'mo_{orbital}.cube'), '--defaults', '-q', h5,
  ]) == 0
  assert sorted(os.listdir(str(out_dir2))) == ['mo_{0}.cube'.format(sub_hi)]

  # Clean errors on 0 matches, density + --filter, and grid files + --filter
  fn_err = str(tmp_path / 'err.cube')
  assert run(['--filter', 'Ni f >= 99%', '--cube', fn_err, '--defaults', '-q', h5]) == 1
  assert 'No orbitals matched' in capsys.readouterr().err
  assert run(['--orbital', 'density', '--filter', 'Ni d', '--cube', fn_err, '--defaults', '-q', h5]) == 1
  assert 'not densities' in capsys.readouterr().err
  assert run(['--filter', 'O p', '--list', '--defaults', '-q', sample('CHGCAR.urea')]) == 1
  assert 'grid file' in capsys.readouterr().err


def test_dipole_cli(capsys):
  fa = sample('formaldehyde.rassi.h5')
  # File dipole is shown by default in --list when stored in the input file
  assert run(['--list', '--set', 'State', '--root', '1', '--defaults', '-q', fa]) == 0
  out_st = capsys.readouterr().out
  assert 'Dipole:' in out_st and 'a.u.)' in out_st and 'computed' not in out_st

  # --dipole=computed forces analytical calculation in --list
  assert run(['--list', '--set', 'State', '--root', '1', '--dipole=computed', '--defaults', '-q', fa]) == 0
  out_comp = capsys.readouterr().out
  assert 'Dipole:' in out_comp and 'computed)' in out_comp

  assert run(['--list', '--set', 'Difference', '--root', '1,2', '--defaults', '-q', fa]) == 0
  out_df = capsys.readouterr().out
  assert u'ΔDipole:' in out_df and 'computed' not in out_df

  assert run(['--list', '--set', 'Transition', '--root', '1,5', '--defaults', '-q', sample('naphthalene.rassi.h5')]) == 0
  out_tr = capsys.readouterr().out
  assert 'Trans. dipole:' in out_tr and 'computed' not in out_tr

  assert run(['--list', '--defaults', '-q', sample('CF3I.fchk')]) == 0
  assert 'Dipole:' in capsys.readouterr().out

  # Files / selections without stored file dipoles do NOT compute analytically by default in --list,
  # unless --dipole (or --dipole=computed) is explicitly requested
  bio = sample('BiO.rassi.h5')
  assert run(['--list', '--set', 'Transition (SO)', '--root', '1,6', '--defaults', '-q', bio]) == 0
  assert 'Trans. dipole:' not in capsys.readouterr().out

  assert run(['--list', '--set', 'Transition (SO)', '--root', '1,6', '--dipole', bio, '--defaults', '-q']) == 0
  out_so = capsys.readouterr().out
  assert 'Trans. dipole:' in out_so and 'circular, computed' in out_so and 'Re [' in out_so and 'Im [' in out_so

  assert run(['--list', '--defaults', '-q', sample('water.grid')]) == 0
  assert 'Dipole:' not in capsys.readouterr().out
  assert run(['--list', '--dipole', '--defaults', '-q', sample('water.grid')]) == 0
  out_wg = capsys.readouterr().out
  assert 'Dipole:' in out_wg and 'computed)' in out_wg

  # Requesting --dipole=file when no file dipole exists exits with error code 1
  assert run(['--list', '--set', 'Transition (SO)', '--root', '1,6', '--dipole', 'file', '--defaults', '-q', bio]) == 1
  assert 'No dipole moment stored in input file' in capsys.readouterr().err

  # Spin sets and periodic grids omit dipole line cleanly in default --list
  assert run(['--list', '--set', 'Spin', '--defaults', '-q', sample('4-cyano-tempo.fchk')]) == 0
  assert 'Dipole:' not in capsys.readouterr().out
  assert run(['--list', '--defaults', '-q', sample('CHGCAR.urea')]) == 0
  assert 'Dipole:' not in capsys.readouterr().out


def test_dipole_png_cli(tmp_path, capsys, can_render):
  fa = sample('formaldehyde.rassi.h5')
  fn_no = str(tmp_path / 'no_dip.png')
  fn_file = str(tmp_path / 'file_dip.png')
  fn_comp = str(tmp_path / 'comp_dip.png')
  assert run([
    '--set', 'State', '--root', '1', '--points', '15', '--size', '140x100',
    '--panel', '--png', fn_no, '--defaults', '-q', fa,
  ]) == 0
  assert run([
    '--set', 'State', '--root', '1', '--points', '15', '--size', '140x100',
    '--panel', '--png', fn_file, '--defaults', '-q', '--dipole', fa,
  ]) == 0
  assert run([
    '--set', 'State', '--root', '1', '--points', '15', '--size', '140x100',
    '--dipole', 'computed', '--panel', '--png', fn_comp, '--defaults', '-q', fa,
  ]) == 0
  with open(fn_no, 'rb') as f0, open(fn_file, 'rb') as f1, open(fn_comp, 'rb') as f2:
    b0, b1, b2 = f0.read(), f1.read(), f2.read()
    assert b0 != b1 and b0 != b2

  # Requesting --dipole when unavailable (or --dipole=file without stored dipole) exits with error code 1
  fn_bad = str(tmp_path / 'bad.png')
  assert run([
    '--set', 'Spin', '--orbital', 'spin', '--points', '12', '--size', '100x80',
    '--dipole', '--png', fn_bad, '--defaults', '-q', sample('4-cyano-tempo.fchk'),
  ]) == 1
  assert 'Dipole moment is not available' in capsys.readouterr().err
  assert run([
    '--points', '12', '--size', '100x80', '--dipole=file', '--png', fn_bad,
    '--defaults', '-q', sample('uracil.rasscf.h5'),
  ]) == 1
  assert 'No dipole moment stored in input file' in capsys.readouterr().err


def test_nci_and_iri_cli(tmp_path, can_render):
  ur = sample('uracil.rasscf.h5')
  urea = sample('CHGCAR.urea')
  fn_nci = str(tmp_path / 'nci.cube')
  fn_rdg_raw = str(tmp_path / 'rdg_raw.cube')
  fn_iri = str(tmp_path / 'iri.cube')
  fn_sl2 = str(tmp_path / 'sl2.cube')
  fn_urea_nci = str(tmp_path / 'urea_nci.cube')

  assert run(['--root', '1', '--orbital', 'nci', '--points', '18', '--cube', fn_nci, '--defaults', '-q', ur]) == 0
  assert run(['--root', '1', '--orbital', 'rdg', '--nci-cutoff', '0', '--points', '18',
              '--cube', fn_rdg_raw, '--defaults', '-q', ur]) == 0
  assert run(['--root', '1', '--orbital', 'iri', '--points', '18', '--cube', fn_iri, '--defaults', '-q', ur]) == 0
  assert run(['--root', '1', '--orbital', 'sign-lambda2-rho', '--points', '18',
              '--cube', fn_sl2, '--defaults', '-q', ur]) == 0
  assert run(['--orbital', 'nci', '--cube', fn_urea_nci, '--defaults', '-q', urea]) == 0

  v_nci = np.asarray(read_file(fn_nci).mo(0))
  v_raw = np.asarray(read_file(fn_rdg_raw).mo(0))
  v_iri = np.asarray(read_file(fn_iri).mo(0))
  v_sl2 = np.asarray(read_file(fn_sl2).mo(0))
  v_urea = np.asarray(read_file(fn_urea_nci).mo(0))
  assert np.count_nonzero(v_raw < 0.5) > np.count_nonzero(v_nci < 0.5)
  assert np.count_nonzero(v_iri < 1.0) > 0
  assert float(np.min(v_sl2)) < 0.0 and float(np.max(v_sl2)) > 0.0
  assert np.count_nonzero(v_urea < 0.5) > 500

  png_bgr = str(tmp_path / 'urea_nci_bgr.png')
  png_flat = str(tmp_path / 'urea_nci_flat.png')
  png_dens_sl2 = str(tmp_path / 'ur_dens_sl2.png')
  assert run(['--orbital', 'nci', '--size', '140x100', '--png', png_bgr, '--defaults', '-q', urea]) == 0
  assert run(['--orbital', 'nci', '--color-by', 'none', '--size', '140x100', '--png', png_flat,
              '--defaults', '-q', urea]) == 0
  assert run(['--root', '1', '--orbital', 'density', '--color-by', 'sign-lambda2-rho',
              '--color-range', '-0.05,0.05', '--palette', 'Blue-Green-Red',
              '--points', '16', '--size', '140x100', '--png', png_dens_sl2, '--defaults', '-q', ur]) == 0
  with open(png_bgr, 'rb') as f1, open(png_flat, 'rb') as f2, open(png_dens_sl2, 'rb') as f3:
    b1, b2, b3 = f1.read(), f2.read(), f3.read()
    assert b1.startswith(b'\x89PNG\r\n\x1a\n') and b2.startswith(b'\x89PNG\r\n\x1a\n') and b3.startswith(b'\x89PNG\r\n\x1a\n')
    assert b1 != b2


def test_mosaic_and_qtaim_cli(tmp_path, can_render, capsys):
  import struct
  from pegamoid.cli import is_headless

  assert is_headless(['--mosaic', 'out.png', 'a.h5'])
  assert is_headless(['--qtaim-csv', 'cps.csv', 'a.h5'])

  o2 = sample('O2.scf.h5')
  na = sample('naphthalene.rassi.h5')
  ur = sample('uracil.rasscf.h5')

  # 1) --qtaim --list and --qtaim-csv
  csv_out = str(tmp_path / 'o2.csv')
  assert run(['--qtaim', '--accuracy', 'Low', '--points', '20', '--list',
              '--qtaim-csv', csv_out, '--defaults', '-q', o2]) == 0
  out_txt = capsys.readouterr().out
  assert 'QTAIM (' in out_txt and 'NCP=2' in out_txt and 'BCP=1' in out_txt
  assert os.path.isfile(csv_out) and ('N_Omega_e' in open(csv_out).read())

  # 2) --mosaic OUT.png and --mosaic --png OUT.png (including paired Transition NTOs and --molecule qtaim)
  m_nto = str(tmp_path / 'nto_mosaic.png')
  m_via_png = str(tmp_path / 'o2_mosaic.png')
  assert run(['--set', 'Transition', '--root', '1,5', '--orbital', '133,170',
              '--points', '16', '--tile-size', '80', '--columns', '1', '--panel',
              '--mosaic', m_nto, '--defaults', '-q', na]) == 0
  assert run(['--orbital', '7-8', '--points', '16', '--tile-size', '72',
              '--molecule', 'qtaim', '--transparent', '--mosaic', '--png', m_via_png,
              '--defaults', '-q', o2]) == 0
  d_nto = open(m_nto, 'rb').read()
  d_o2 = open(m_via_png, 'rb').read()
  assert d_nto.startswith(b'\x89PNG\r\n\x1a\n') and d_o2.startswith(b'\x89PNG\r\n\x1a\n')
  w_nto, h_nto = struct.unpack('>II', d_nto[16:24])
  w_o2, h_o2 = struct.unpack('>II', d_o2[16:24])
  assert w_nto > 2 * 80 and h_nto == 2 * 80
  assert (w_o2, h_o2) == (2 * 72, 72)

  # 3) --qtaim --png and --orbital qtaim --png (with IAS basins, highlight, color-basins, labels, gradient)
  q_png1 = str(tmp_path / 'qtaim1.png')
  q_png2 = str(tmp_path / 'qtaim2.png')
  q_png3 = str(tmp_path / 'qtaim3_color.png')
  q_png4 = str(tmp_path / 'qtaim4_color_hl.png')
  assert run(['--qtaim', '--accuracy', 'Low', '--points', '20', '--qtaim-basins',
              '--qtaim-highlight', '1', '--qtaim-labels', '--gradient', 'down',
              '--size', '140x100', '--panel', '--png', q_png1, '--defaults', '-q', o2]) == 0
  assert run(['--root', '1', '--orbital', 'qtaim', '--accuracy', 'Low', '--points', '18',
              '--qtaim-cps', 'ncp,bcp', '--qtaim-paths', 'bond', '--no-surface',
              '--size', '140x100', '--png', q_png2, '--defaults', '-q', ur]) == 0
  assert run(['--qtaim-color-basins', '--accuracy', 'Low', '--points', '20',
              '--size', '140x100', '--png', q_png3, '--defaults', '-q', o2]) == 0
  assert run(['--qtaim-color-basins', '--qtaim-basins', '--qtaim-highlight', '1',
              '--accuracy', 'Low', '--points', '20', '--size', '140x100',
              '--png', q_png4, '--defaults', '-q', o2]) == 0
  b1 = open(q_png1, 'rb').read()
  b2 = open(q_png2, 'rb').read()
  b3 = open(q_png3, 'rb').read()
  b4 = open(q_png4, 'rb').read()
  assert all(b.startswith(b'\x89PNG\r\n\x1a\n') for b in (b1, b2, b3, b4))
  assert b3 != b4

  # 4) Validation error when combining --orbital qtaim with --cube
  assert run(['--orbital', 'qtaim', '--cube', str(tmp_path / 'bad.cube'), '--defaults', '-q', o2]) == 1
  assert 'cannot be saved with --cube' in capsys.readouterr().err

  # 5) ECP warning and --no-filter-ecp on CF3I.fchk
  cf3i = sample('CF3I.fchk')
  assert run(['--qtaim', '--accuracy', 'Low', '--points', '24', '--list', '--defaults', '-q', cf3i]) == 0
  cap1 = capsys.readouterr()
  assert 'NCP=5 NNA=0 BCP=4' in cap1.out and 'PH=1' in cap1.out
  assert 'Warning:' in cap1.out and 'I1' in cap1.out
  assert 'pegamoid: warning:' in cap1.err and 'I1' in cap1.err

  assert run(['--qtaim', '--no-filter-ecp', '--accuracy', 'Low', '--points', '24', '--list', '--defaults', '-q', cf3i]) == 0
  cap2 = capsys.readouterr()
  assert '[ECP]' in cap2.out
  assert 'raw ECP topology' in cap2.err


def test_omega_cli(tmp_path, can_render, capsys):
  import csv
  from pegamoid.cli import is_headless

  assert is_headless(['--omega', 'a.h5'])
  assert is_headless(['--omega-csv', 'om.csv', 'a.h5'])
  assert is_headless(['--omega-png', 'om.png', 'a.h5'])

  ne = sample('nitroethene.tddft.chk')

  # 1) --omega standalone summary & table, plus --omega-raw
  assert run(['--set', 'Transition', '--root', '1,2', '--fragments', 'heavy',
              '--omega', '--defaults', '-q', ne]) == 0
  out_pct = capsys.readouterr().out
  assert 'Charge-transfer analysis' in out_pct and 'C1H2' in out_pct and '% of Ω' in out_pct

  assert run(['--set', 'Transition', '--root', '1,2', '--fragments', 'Vinyl=C1,C2,H6-H8; NO2=N3,O4,O5',
              '--omega', '--omega-raw', '--defaults', '-q', ne]) == 0
  out_raw = capsys.readouterr().out
  assert 'Vinyl' in out_raw and 'NO2' in out_raw and 'raw Ω_AB' in out_raw

  # 2) --omega-csv and --omega-png with {set} / {root} placeholders
  csv_tmpl = str(tmp_path / 'om_{set}_{root}.csv')
  png_tmpl = str(tmp_path / 'om_{root}.png')
  assert run([
    '--set', 'Transition', '--root', '1,2', '--fragments', 'elements',
    '--omega-csv', csv_tmpl, '--omega-png', png_tmpl, '--omega-palette', 'Heat',
    '--size', '460x420', '--transparent', '--defaults', '-q', ne,
  ]) == 0
  exp_csv = tmp_path / 'om_Transition_1-2.csv'
  exp_png = tmp_path / 'om_1-2.png'
  assert exp_csv.is_file() and exp_png.is_file()
  rows = list(csv.reader(open(str(exp_csv), 'r', newline='')))
  assert rows[0] == ['Hole \\ Particle', 'Atoms', 'C', 'N', 'O', 'H', 'Hole_total']
  assert abs(float(rows[-1][-1]) - 1.0) < 1e-6
  assert exp_png.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')

  # 3) Error handling on non-transition selection and stray --fragments
  assert run(['--set', 'State', '--omega', '--defaults', '-q', ne]) == 1
  assert 'requires a Transition' in capsys.readouterr().err
  assert run(['--fragments', 'heavy', '--png', str(tmp_path / 'x.png'), '--defaults', '-q', ne]) == 1
  assert '--fragments requires' in capsys.readouterr().err


def test_file_info_cli(capsys):
  from pegamoid.cli import is_headless

  assert is_headless(['--info', 'a.h5'])

  assert run(['--info', '--defaults', '-q', sample('uracil.rasscf.h5')]) == 0
  out_orb = capsys.readouterr().out
  assert 'OpenMolcas HDF5' in out_orb
  assert 'C4H4N2O2' in out_orb
  assert 'Basis functions' in out_orb
  assert 'States' in out_orb

  assert run(['--info', '--defaults', '-q', sample('urea.xsf')]) == 0
  out_grid = capsys.readouterr().out
  assert 'XCrySDen XSF' in out_grid
  assert 'Unit cell lengths' in out_grid
  assert '3D periodic' in out_grid


def test_grid_cli(tmp_path, capsys):
  import pegamoid.api as pg

  cube_ref = pg.load(sample('NH3.cube'), use_settings=False).grid()
  spec = pg.format_grid(cube_ref)
  out_cube = str(tmp_path / 'o2_on_nh3_grid.cube')
  assert run(['--grid', spec, '--cube', out_cube, '--defaults', '-q', sample('O2.scf.h5')]) == 0

  loaded = read_file(out_cube)
  assert tuple(loaded.ngrid) == cube_ref.shape
  assert np.allclose(loaded.origin, cube_ref.origin, atol=1e-5)
  assert np.allclose(loaded.step_matrix, cube_ref.axes, atol=1e-5)

  # --grid is rejected for precomputed grid files and malformed specs
  assert run(['--grid', spec, '--cube', str(tmp_path / 'bad.cube'), '--defaults', '-q', sample('NH3.cube')]) == 1
  assert 'precomputed grid' in capsys.readouterr().err
  assert run(['--grid', 'origin=0,0,0:shape=10,10,10', '--cube', str(tmp_path / 'bad2.cube'),
              '--defaults', '-q', sample('O2.scf.h5')]) == 1
  assert capsys.readouterr().err.strip() != ''


def test_debug_flag_and_diagnostic_filtering(tmp_path, capsys):
  from pegamoid.__main__ import _parse_gui_argv

  # GUI argv parsing strips --debug before -- while preserving files (and -- --debug as filename)
  assert not is_headless(['--debug', 'a.h5'])
  assert is_headless(['--debug', '--list', 'a.h5'])
  assert _parse_gui_argv(['pegamoid', '--debug', 'a.h5', 'b.inporb']) == (True, ['pegamoid', 'a.h5', 'b.inporb'], ['a.h5', 'b.inporb'])
  assert _parse_gui_argv(['pegamoid', 'a.h5', '--debug']) == (True, ['pegamoid', 'a.h5'], ['a.h5'])
  assert _parse_gui_argv(['pegamoid', 'a.h5']) == (False, ['pegamoid', 'a.h5'], ['a.h5'])
  assert _parse_gui_argv(['pegamoid', '--', '--debug']) == (False, ['pegamoid', '--debug'], ['--debug'])

  # Headless CLI accepts --debug
  assert run(['--debug', '--info', '--defaults', '-q', sample('O2.scf.h5')]) == 0
  assert 'OpenMolcas HDF5' in capsys.readouterr().out

  src_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
  env = dict(os.environ)
  env['PYTHONPATH'] = src_dir + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
  env['XDG_CONFIG_HOME'] = str(tmp_path)
  env['QT_QPA_PLATFORM'] = 'offscreen'
  env.pop('PEGAMOID_DEBUG', None)

  # Subprocess check: VTK hides non-error warnings by default and shows them with debug=True, keeping errors always
  vtk_script = (
    'import sys, pegamoid\n'
    'pegamoid.set_debug(sys.argv[1] == "1")\n'
    'from pegamoid.vtk_tools import vtk\n'
    'ren = vtk.vtkRenderer()\n'
    'cam = ren.GetActiveCamera()\n'
    'cam.SetPosition(0, 1, 0)\n'
    'cam.SetFocalPoint(0, 0, 0)\n'
    'cam.SetViewUp(0, 1, 0)\n'
    'ren.ResetCamera(0, 1, 0, 1, 0, 1)\n'
    'ap = vtk.vtkAppendPolyData()\n'
    'ap.Update()\n'
  )
  r_quiet = subprocess.run([sys.executable, '-c', vtk_script, '0'], env=env, capture_output=True, text=True)
  assert r_quiet.returncode == 0, r_quiet.stderr
  assert 'Resetting view-up' not in r_quiet.stderr
  assert 'has 0 connections' in r_quiet.stderr

  r_dbg = subprocess.run([sys.executable, '-c', vtk_script, '1'], env=env, capture_output=True, text=True)
  assert r_dbg.returncode == 0, r_dbg.stderr
  assert 'Resetting view-up' in r_dbg.stderr
  assert 'has 0 connections' in r_dbg.stderr

  # Subprocess check: Qt hides QPainter::begin and non-error messages by default, keeps critical errors, shows all with debug=True
  qt_script = (
    'import sys, pegamoid\n'
    'try:\n'
    '  import qtpy\n'
    'except Exception:\n'
    '  try:\n'
    '    import PyQt5\n'
    '  except Exception:\n'
    '    try:\n'
    '      import PyQt6\n'
    '    except Exception:\n'
    '      sys.exit(77)\n'
    'pegamoid.set_debug(sys.argv[1] == "1")\n'
    'from pegamoid.importqt import QtCore, QApplication, QWidget, QPainter, Qt\n'
    'app = QApplication([])\n'
    'class NoEngine(QWidget):\n'
    '  def paintEngine(self):\n'
    '    return None\n'
    'w = NoEngine()\n'
    'w.setAttribute(Qt.WA_PaintOnScreen)\n'
    'p = QPainter(w)\n'
    'p.end()\n'
    'QtCore.qWarning("test-qt-warning")\n'
    'QtCore.qCritical("test-qt-critical")\n'
  )
  q_quiet = subprocess.run([sys.executable, '-c', qt_script, '0'], env=env, capture_output=True, text=True)
  if (q_quiet.returncode != 77):
    assert q_quiet.returncode == 0, q_quiet.stderr
    assert 'Paint device returned engine == 0' not in q_quiet.stderr
    assert 'test-qt-warning' not in q_quiet.stderr
    assert 'test-qt-critical' in q_quiet.stderr

    q_dbg = subprocess.run([sys.executable, '-c', qt_script, '1'], env=env, capture_output=True, text=True)
    assert q_dbg.returncode == 0, q_dbg.stderr
    assert 'Paint device returned engine == 0' in q_dbg.stderr
    assert 'test-qt-warning' in q_dbg.stderr
    assert 'test-qt-critical' in q_dbg.stderr
