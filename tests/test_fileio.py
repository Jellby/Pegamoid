################################################################################
# Tests for non-interactive file loading
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import pytest

from conftest import sample

from pegamoid.fileio import detect_format, load_files, FormatError
from pegamoid.orbitals import Orbitals, Grid


@pytest.mark.parametrize('name, cls', [
  ('uracil.rasscf.h5', Orbitals),
  ('cyclopentadienyl.scf.molden', Orbitals),
  ('4-cyano-tempo.fchk', Orbitals),
  ('4-cyano-tempo.wfx', Orbitals),
  ('biphenyl.scf.trexio', Orbitals),
  ('nitroethene.tddft.chk', Orbitals),
  ('nitroethene.tddft.json', Orbitals),
  ('nitroethene.s3.nto.json', Orbitals),
  ('nitroethene.s3.nto.molden', Orbitals),
  ('nitroethene.s3.qchem.molden', Orbitals),
  ('ch2o_cat.g16.fchk', Orbitals),
  ('ch2o_cat.qchem.fchk', Orbitals),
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


def test_pyscf_detection_and_guards(tmp_path):
  import json
  import h5py
  import numpy as np

  assert detect_format(sample('biphenyl.scf.trexio')) == 'trexio'
  assert detect_format(sample('nitroethene.tddft.chk')) == 'pyscf'
  assert detect_format(sample('uracil.rasscf.h5')) == 'hdf5'

  with h5py.File(sample('nitroethene.tddft.chk'), 'r') as src:
    mol_dict = json.loads(src['mol'][()].decode('utf-8') if isinstance(src['mol'][()], bytes) else src['mol'][()])
    nao = int(src['scf/mo_coeff'].shape[0])

  # Geometry-only .chk without scf or mcscf
  geom_only = tmp_path / 'geom_only.chk'
  with h5py.File(str(geom_only), 'w') as f:
    f['mol'] = json.dumps(mol_dict)
  assert detect_format(str(geom_only)) == 'pyscf'
  with pytest.raises(FormatError, match='no orbital data'):
    load_files([str(geom_only)])

  # Periodic Cell .chk guard
  pbc_chk = tmp_path / 'cell_pbc.chk'
  pbc_dict = dict(mol_dict, a=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
  with h5py.File(str(pbc_chk), 'w') as f:
    f['mol'] = json.dumps(pbc_dict)
    g = f.create_group('scf')
    g['mo_coeff'] = np.eye(nao)
    g['mo_occ'] = np.zeros(nao)
  with pytest.raises(FormatError, match='periodic Cell'):
    load_files([str(pbc_chk)])

  # 2-component spinor GHF .chk guard
  ghf_chk = tmp_path / 'spinor_ghf.chk'
  with h5py.File(str(ghf_chk), 'w') as f:
    f['mol'] = json.dumps(mol_dict)
    g = f.create_group('scf')
    g['mo_coeff'] = np.eye(2 * nao)
    g['mo_occ'] = np.zeros(2 * nao)
  with pytest.raises(FormatError, match='2-component spinor'):
    load_files([str(ghf_chk)])
