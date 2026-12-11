#!/usr/bin/env python3
"""Generate spin-polarized periodic valence ELF (ELFCAR.graphite) for hexagonal
graphite on a non-orthogonal 18x18x70 unit-cell grid using periodic UKS
(PBE, gth-dzvp / gth-pbe pseudopotential, 4x4x2 k-points) in PySCF.

Usage:
  python3 graphite.py
"""

import numpy as np
from pyscf.pbc import dft, gto, scf as pbc_scf
from pyscf.pbc.dft import numint as pbc_numint

# Non-orthogonal hexagonal lattice vectors (Angstrom)
LATTICE_ANG = np.array([
  [-1.233862, -2.137111,  0.000000],
  [-1.233862,  2.137111,  0.000000],
  [ 0.000000,  0.000000, -8.685038],
])

# Fractional coordinates of the 4 carbon atoms (AB stacking)
FRAC_COORDS = [
  (0.000000, 0.000000, 0.250000),
  (0.000000, 0.000000, 0.750000),
  (0.666667, 0.333333, 0.250000),
  (0.333333, 0.666667, 0.750000),
]

BASIS = 'gth-dzvp'
PSEUDO = 'gth-pbe'
XC = 'pbe'
KMESH = (4, 4, 2)
SMEARING_SIGMA = 0.005
GRID_MESH = (18, 18, 70)
ELF_REG_SPIN = 0.5e-5


def compute_spin_elf(cell, kni, ao_kpts, dm_spin_kpts):
  mgga = kni.eval_rho(cell, ao_kpts, dm_spin_kpts, xctype='MGGA', hermi=1, with_lapl=False)
  rho_s = np.maximum(mgga[0].real, 0.0)
  grad2_s = mgga[1].real ** 2 + mgga[2].real ** 2 + mgga[3].real ** 2
  tau_s = np.maximum(mgga[4].real, 0.0)

  # Single-spin uniform electron gas kinetic energy density: (3/10)*(6*pi^2)^(2/3)*rho_s^(5/3)
  c_ueg_pol = 0.3 * (6.0 * np.pi ** 2) ** (2.0 / 3.0)
  rho_safe = np.maximum(rho_s, 1.0e-30)
  tau_w = np.where(rho_s > 1.0e-12, grad2_s / (8.0 * rho_safe), 0.0)
  d_pauli = np.maximum(0.0, tau_s - tau_w)
  d_ueg = c_ueg_pol * (rho_safe ** (5.0 / 3.0))
  chi = np.where(rho_s > 1.0e-12, (d_pauli + ELF_REG_SPIN) / np.maximum(d_ueg, 1.0e-30), 0.0)
  elf_s = np.where(rho_s > 1.0e-12, 1.0 / (1.0 + chi * chi), 0.0)
  return np.clip(elf_s, 0.0, 1.0)


def write_vasp_elfcar(filename, title, spin_blocks):
  nx, ny, nz = spin_blocks[0].shape
  with open(filename, 'w', encoding='ascii') as f:
    f.write(f'{title}\n')
    f.write('   1.00000000000000\n')
    for row in LATTICE_ANG:
      f.write(f'  {row[0]:11.6f}  {row[1]:11.6f}  {row[2]:11.6f}\n')
    f.write('   C\n')
    f.write(f'   {len(FRAC_COORDS):3d}\n')
    f.write('Direct\n')
    for u, v, w in FRAC_COORDS:
      f.write(f'  {u:8.6f}  {v:8.6f}  {w:8.6f}\n')
    f.write('\n')
    for blk in spin_blocks:
      f.write(f'  {nx:3d}  {ny:3d}  {nz:3d}\n')
      flat = blk.ravel(order='F')
      for i in range(0, flat.size, 10):
        chunk = flat[i:i + 10]
        f.write(' ' + ' '.join(f'{val:11.5E}' for val in chunk) + '\n')


def main():
  atoms = [('C', tuple(np.dot(frac, LATTICE_ANG))) for frac in FRAC_COORDS]

  cell = gto.Cell()
  cell.unit = 'Angstrom'
  cell.a = LATTICE_ANG
  cell.atom = atoms
  cell.basis = BASIS
  cell.pseudo = PSEUDO
  cell.verbose = 4
  cell.build()

  kpts = cell.make_kpts(KMESH)
  kmf = pbc_scf.addons.smearing_(
    dft.KUKS(cell, kpts).density_fit(),
    sigma=SMEARING_SIGMA,
    method='fermi',
  )
  kmf.xc = XC
  kmf.kernel()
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
  ao_kpts = kni.eval_ao(cell, coords_bohr, kpts=kpts, deriv=1)

  elf_alpha = compute_spin_elf(cell, kni, ao_kpts, dm_kpts[0]).reshape((nx, ny, nz))
  elf_beta = compute_spin_elf(cell, kni, ao_kpts, dm_kpts[1]).reshape((nx, ny, nz))

  title = f'Hexagonal graphite ({XC.upper()}/{BASIS}, {KMESH[0]}x{KMESH[1]}x{KMESH[2]} k-points)'
  write_vasp_elfcar('ELFCAR.graphite', title, (elf_alpha, elf_beta))


if __name__ == '__main__':
  main()
