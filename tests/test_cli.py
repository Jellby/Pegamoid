################################################################################
# Tests for the command-line interface
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os

from conftest import sample

from pegamoid.cli import run, is_headless
from pegamoid.fileio import read_file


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
