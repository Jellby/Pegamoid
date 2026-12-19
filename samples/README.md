Samples
-------

This directory contains some example files that can be directly opened with
Pegamoid (note that to open the `.*Orb` files, the corresponding `.h5` file
must have been loaded first). The inputs used to generate these files can be
found in the ``input`` directory. These calculations are meant to demonstrate
the features of Pegamoid, and not as a scientifically sound reference.

Some of the features to pay attention to:

* ``4-cyano-tempo.fchk``:
  Gaussian formatted checkpoint file with open-shell canonical orbitals, SCF
  and post-SCF CI densities, spin densities, and natural difference orbitals.

* ``4-cyano-tempo.wfn``:
  AIMPAC `.wfn` wavefunction file with fractional-occupation correlated natural
  orbitals.

* ``4-cyano-tempo.wfx``:
  AIMAll `.wfx` wavefunction file with open-shell alpha and beta correlated
  spin natural orbitals.

* ``acrolein.guessorb.h5``:
  Large basis set (828 functions, 1284 primitives), including h functions.

* ``acrolein.UhfOrb``:
  Alpha and beta orbitals.

* ``azulene.lus``:
  Luscus file with a subset of all orbitals.

* ``BiO.dys.molden.SO.1.Im``, ``BiO.dys.molden.SO.1.Re``:
  Paired imaginary and real Molden files for complex spin-orbit Dyson orbitals
  of BiO (opening either file offers to pair its companion as Re + i Im).

* ``BiO.rassi.h5``:
  Strong spin-orbit coupling in the BiO radical: complex-valued spin-orbit
  natural orbitals, difference orbitals, transition orbitals, and
  current-corrected 1-RDM ELF.

* ``biphenyl.scf.trexio``:
  TREXIO HDF5 wavefunction file (VeloxChem SCF, spherical basis functions).

* ``CF3I.fchk``:
  Effective core potential (ECP) on iodine (Z = 53, Zeff = 25) with reduced
  nuclear charge in the electrostatic potential (sigma-hole).

* ``ch2o_cat.g16.fchk``, ``ch2o_cat.qchem.fchk``:
  Gaussian 16 and Q-Chem 7 formatted checkpoint files for open-shell UPBE0/def2-SVP
  TD-DFT of formaldehyde cation, with spin-resolved excited-state densities,
  transition density matrices, and alpha/beta NTOs.

* ``CHGCAR.oxygen``:
  Spin-polarized (`ISPIN = 2`) VASP charge and magnetization grid file for
  antiferromagnetic monoclinic alpha-oxygen (total, spin, alpha, and beta
  densities).

* ``CHGCAR.urea``:
  VASP charge-density grid file for the urea crystal.

* ``cyclopentadienyl.scf.molden``:
  Alpha and beta orbitals.

* ``ELFCAR.graphite``:
  VASP spin-polarized ELF grid file with a non-orthogonal hexagonal unit cell.

* ``ferrocene.caspt2.h5``:
  Symmetry-related atoms, CASPT2 orbitals.

* ``formaldehyde.rassi.h5``:
  WFA orbitals.

* ``Li2.scf.h5``:
  Non-nuclear attractor (`NNA` electron density maximum at the bond midpoint)
  in QTAIM analysis.

* ``LOCPOT.urea``:
  VASP local electrostatic potential grid file for the urea crystal (can also
  be loaded as an external coloring grid on ``CHGCAR.urea`` or ``urea.xsf``).

* ``naphthalene.rassi.h5``:
  RASSI example with different spatial and spin symmetries.

* ``NH3.bin.cube``:
  Unformatted cube file with a non-orthogonal grid.

* ``NH3.cube``:
  Formatted cube file with a non-orthogonal grid.

* ``NiCO4.scf.h5``:
  Symmetry, ghost atoms, mixed Cartesian, spherical harmonics and contaminant functions.

* ``nitroethene.s3.nto.json``, ``nitroethene.s3.nto.molden``:
  ORCA (`orca_2json`, `orca_2mkl`) standalone Natural Transition Orbital files
  for excited state 3 of nitroethene (PBE0/def2-SVP TD-DFT), loaded as paired
  hole/particle NTOs (phase-uncorrelated).

* ``nitroethene.s3.qchem.molden``:
  Q-Chem 7 (`libwfa`) Molden NTO file for excited state 3 of nitroethene
  (PBE0/def2-SVP TD-DFT), loaded as phase-consistent hole/particle NTOs with
  Omega charge transfer analysis.

* ``nitroethene.tddft.chk``:
  PySCF HDF5 checkpoint file (PBE0/def2-SVP RKS + TDDFT) with canonical
  Kohn-Sham orbitals, excited-state difference densities, and transition densities.

* ``nitroethene.tddft.json``:
  ORCA (`orca_2json` with `CIS`/`CISNRoots`) JSON file (PBE0/def2-SVP TD-DFT)
  with Kohn-Sham orbitals and full RPA excitation amplitudes for 4 excited
  states (difference densities, phase-consistent transition NTOs, and Omega
  charge transfer analysis).

* ``NO.rasscf.h5``:
  SA-CASSCF spin densities, with symmetry.

* ``O2.scf.h5``:
  Natural UHF orbitals.

* ``QMMM.scf.h5``:
  MM atoms (without basis functions), box fitted to atoms with basis functions.

* ``tetraamminediaquacopper.json``:
  ORCA (`orca_2json`) JSON wavefunction file with open-shell orbitals, AO
  overlap matrix.

* ``tetraamminediaquacopper.molden``:
  ORCA (`orca_2mkl`) Molden file with open-shell orbitals and spherical basis
  functions up to h shells.

* ``uracil.LocOrb``:
  Localized orbitals, easy to choose an active space, old InpOrb version.

* ``uracil.rasscf.h5``:
  RAS1 and RAS3 orbitals, natural transition orbitals.

* ``urea.xsf``:
  XCrySDen file with multiple 3D datagrids (electron density and ELF) for the
  urea crystal.

* ``water.bin.grid``:
  Binary OpenMolcas `GRID_IT` file with all orbitals (minimal basis).

* ``water.grid``:
  ASCII OpenMolcas `GRID_IT` file with all orbitals (minimal basis).
