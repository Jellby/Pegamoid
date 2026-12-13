#!/usr/bin/env python3
"""Generate a PySCF checkpoint file (nitroethene.tddft.chk) containing Kohn-Sham
ground-state orbitals and four low-lying TDDFT singlet excitations (local nitro
n -> pi* and push-pull vinyl-to-nitro pi -> pi* charge transfer) for planar
nitroethene (CH2=CH-NO2) at the PBE0/def2-SVP level.

Geometry: microwave planar Cs structure of nitroethene
(Hess, Bauder & Gunthard, J. Mol. Spectrosc. 1967, 22, 208-222).

Usage:
  python3 nitroethene.py
"""

from pyscf import dft, gto, tdscf

# Planar Cs coordinates in Angstrom (xy molecular plane)
ATOM_COORDS = [
  ('C', (-1.8380,  0.3420, 0.0000)),
  ('C', (-0.5870, -0.1010, 0.0000)),
  ('N', ( 0.5560,  0.8120, 0.0000)),
  ('O', ( 0.3490,  2.0180, 0.0000)),
  ('O', ( 1.6770,  0.3140, 0.0000)),
  ('H', (-2.6690, -0.3510, 0.0000)),
  ('H', (-2.0440,  1.4040, 0.0000)),
  ('H', (-0.3140, -1.1470, 0.0000)),
]

CHKFILE = 'nitroethene.tddft.chk'
BASIS = 'def2-svp'
XC = 'pbe0'
NSTATES = 4


def main():
  mol = gto.Mole()
  mol.unit = 'Angstrom'
  mol.atom = ATOM_COORDS
  mol.basis = BASIS
  mol.symmetry = True
  mol.verbose = 4
  mol.build()

  mf = dft.RKS(mol)
  mf.xc = XC
  mf.grids.level = 4
  mf.chkfile = CHKFILE
  mf.conv_tol = 1.0e-10
  mf.kernel()

  td = tdscf.TDDFT(mf)
  td.nstates = NSTATES
  td.chkfile = CHKFILE
  td.conv_tol = 1.0e-6
  td.kernel()
  td.analyze()


if __name__ == '__main__':
  main()
