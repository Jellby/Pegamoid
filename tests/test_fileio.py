################################################################################
# Tests for non-interactive file loading
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import pytest

from conftest import sample

from pegamoid.fileio import load_files, FormatError
from pegamoid.orbitals import Orbitals, Grid


@pytest.mark.parametrize('name, cls', [
  ('uracil.rasscf.h5', Orbitals),
  ('cyclopentadienyl.scf.molden', Orbitals),
  ('4-cyano-tempo.fchk', Orbitals),
  ('4-cyano-tempo.wfx', Orbitals),
  ('biphenyl.scf.trexio', Orbitals),
  ('tetraamminediaquacopper.json', Orbitals),
  ('NH3.cube', Grid),
  ('NH3.bin.cube', Grid),
  ('water.grid', Grid),
  ('urea.xsf', Grid),
  ('CHGCAR.urea', Grid),
])
def test_single_files(name, cls):
  assert isinstance(load_files([sample(name)]), cls)


def test_overlay():
  data = load_files([sample('uracil.LocOrb'), sample('uracil.rasscf.h5')])
  assert isinstance(data, Orbitals)
  assert data.source.is_overlay


def test_overlay_without_basis():
  with pytest.raises(FormatError):
    load_files([sample('uracil.LocOrb')])


def test_too_many_files():
  with pytest.raises(ValueError):
    load_files([])
