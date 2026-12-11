#!/usr/bin/env python3
"""Generate a spin-polarized VASP charge/magnetization grid (CHGCAR.oxygen,
ISPIN = 2: total and spin-difference blocks) for antiferromagnetic monoclinic
alpha-O2 using all-electron periodic UKS (PBE/6-31G*, 2x2x2 k-points) in PySCF.

Crystal structure: monoclinic alpha-O2, space group C2/m (No. 12), Z = 2
(Barrett, Meyer & Wasserman, J. Chem. Phys. 1967, 47, 592-600), with the origin
shifted by (1/4, 1/4, 1/2) so both O2 molecules lie intact inside the unit cell
with antiparallel triplet spins.

Usage:
  python3 oxygen.py
"""

import numpy as np
from pyscf.pbc import dft, gto
from pyscf.pbc.dft import numint as pbc_numint

# Monoclinic alpha-O2 lattice parameters (Angstrom, degrees)
A_LEN, B_LEN, C_LEN = 5.403, 3.429, 5.086
BETA_RAD = np.deg2rad(132.53)
LATTICE_ANG = np.array([
  [A_LEN, 0.0, 0.0],
  [0.0, B_LEN, 0.0],
  [C_LEN * np.cos(BETA_RAD), 0.0, C_LEN * np.sin(BETA_RAD)],
])

# Two O2 molecules (d_OO = 1.207 A along Cartesian z, perpendicular to ab)
OO_HALF_ANG = np.array([0.0, 0.0, 0.6035])
MOL1_CENTER = np.dot([0.25, 0.25, 0.50], LATTICE_ANG)
MOL2_CENTER = np.dot([0.75, 0.75, 0.50], LATTICE_ANG)
CART_COORDS = np.array([
  MOL1_CENTER - OO_HALF_ANG,
  MOL1_CENTER + OO_HALF_ANG,
  MOL2_CENTER - OO_HALF_ANG,
  MOL2_CENTER + OO_HALF_ANG,
])
FRAC_COORDS = CART_COORDS @ np.linalg.inv(LATTICE_ANG)

BASIS = '6-31g*'
XC = 'pbe'
KMESH = (2, 2, 2)
GRID_MESH = (36, 24, 36)


def write_vasp_spin_chgcar(filename, title, blocks):
  nx, ny, nz = blocks[0].shape
  with open(filename, 'w', encoding='ascii') as f:
    f.write(f'{title}\n')
    f.write('   1.00000000000000\n')
    for row in LATTICE_ANG:
      f.write(f'  {row[0]:14.8f}  {row[1]:14.8f}  {row[2]:14.8f}\n')
    f.write('     O\n')
    f.write(f' {len(FRAC_COORDS):5d}\n')
    f.write('Direct\n')
    for u, v, w in FRAC_COORDS:
      f.write(f'  {u:12.8f}  {v:12.8f}  {w:12.8f}\n')
    f.write('\n')
    for blk in blocks:
      f.write(f'  {nx:4d}  {ny:4d}  {nz:4d}\n')
      flat = blk.ravel(order='F')
      for i in range(0, flat.size, 5):
        chunk = flat[i:i + 5]
        f.write(' ' + ' '.join(f'{val:17.10E}' for val in chunk) + '\n')


def main():
  atoms = [('O', tuple(xyz)) for xyz in CART_COORDS]

  cell = gto.Cell()
  cell.unit = 'Angstrom'
  cell.a = LATTICE_ANG
  cell.atom = atoms
  cell.basis = BASIS
  cell.verbose = 4
  cell.build()

  kpts = cell.make_kpts(KMESH)
  kmf = dft.KUKS(cell, kpts).density_fit()
  kmf.xc = XC

  # Broken-symmetry antiferromagnetic initial guess: Mol 1 spin-up, Mol 2 spin-down
  dm0 = np.array(kmf.get_init_guess(key='minao'), copy=True)
  aoslice = cell.aoslice_by_atom()
  up_idx = np.r_[aoslice[0, 2]:aoslice[0, 3], aoslice[1, 2]:aoslice[1, 3]]
  dn_idx = np.r_[aoslice[2, 2]:aoslice[2, 3], aoslice[3, 2]:aoslice[3, 3]]
  for k in range(len(kpts)):
    dm0[0, k][np.ix_(up_idx, up_idx)] *= 1.35
    dm0[1, k][np.ix_(up_idx, up_idx)] *= 0.65
    dm0[0, k][np.ix_(dn_idx, dn_idx)] *= 0.65
    dm0[1, k][np.ix_(dn_idx, dn_idx)] *= 1.35

  kmf.kernel(dm0=dm0)
  if not kmf.converged:
    raise RuntimeError('Periodic KUKS calculation did not converge')

  nx, ny, nz = GRID_MESH
  fx = np.arange(nx, dtype=np.float64) / nx
  fy = np.arange(ny, dtype=np.float64) / ny
  fz = np.arange(nz, dtype=np.float64) / nz
  frac_grid = np.stack(np.meshgrid(fx, fy, fz, indexing='ij'), axis=-1).reshape(-1, 3)
  coords_bohr = frac_grid @ cell.lattice_vectors()

  kni = pbc_numint.KNumInt()
  dm_kpts = kmf.make_rdm1()
  ngrids = coords_bohr.shape[0]
  rho_a = np.empty(ngrids, dtype=np.float64)
  rho_b = np.empty(ngrids, dtype=np.float64)

  blksize = 8192
  for p0 in range(0, ngrids, blksize):
    p1 = min(p0 + blksize, ngrids)
    ao_kpts = kni.eval_ao(cell, coords_bohr[p0:p1], kpts=kpts, deriv=0)
    rho_a[p0:p1] = np.maximum(kni.eval_rho(cell, ao_kpts, dm_kpts[0], xctype='LDA', hermi=1).real, 0.0)
    rho_b[p0:p1] = np.maximum(kni.eval_rho(cell, ao_kpts, dm_kpts[1], xctype='LDA', hermi=1).real, 0.0)

  rho_a_3d = rho_a.reshape((nx, ny, nz))
  rho_b_3d = rho_b.reshape((nx, ny, nz))

  # VASP ISPIN=2 CHGCAR stores (rho_a + rho_b)*V_cell followed by (rho_a - rho_b)*V_cell
  total_chg = (rho_a_3d + rho_b_3d) * cell.vol
  spin_chg = (rho_a_3d - rho_b_3d) * cell.vol

  title = f'Antiferromagnetic alpha-O2 ({XC.upper()}/{BASIS}, {KMESH[0]}x{KMESH[1]}x{KMESH[2]} k-points)'
  write_vasp_spin_chgcar('CHGCAR.oxygen', title, (total_chg, spin_chg))


if __name__ == '__main__':
  main()
