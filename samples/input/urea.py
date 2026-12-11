#!/usr/bin/env python3
"""Generate periodic volumetric grids for the urea crystal using all-electron
periodic DFT (PBE/6-31G*, 2x2x2 k-points) in PySCF:
  - urea.xsf    : XCrySDen file with two 3D datagrids (electron density & ELF)
  - CHGCAR.urea : VASP charge-density grid (rho * V_cell)
  - LOCPOT.urea : VASP local electrostatic potential grid (-e * V_ESP in eV)

Crystal structure: tetragonal urea, space group P-42_1m (No. 113), Z = 2
(Swaminathan, Craven & McMullan, Acta Crystallogr. B 1984, 40, 300-306).

Usage:
  python3 urea.py
"""

import numpy as np
from scipy.special import erfc
from pyscf.pbc import dft, gto, tools
from pyscf.pbc.df import ft_ao
from pyscf.pbc.dft import numint as pbc_numint

EV_PER_HARTREE = 27.211386245988

# Lattice vectors (Angstrom)
LATTICE_ANG = np.diag([5.565, 5.565, 4.684])

# Fractional coordinates grouped by element (2 C, 2 O, 4 N, 8 H)
SPECIES = [
  ('C', 6, [
    (0.0000, 0.5000, 0.3260),
    (0.5000, 0.0000, 0.6740),
  ]),
  ('O', 8, [
    (0.0000, 0.5000, 0.5953),
    (0.5000, 0.0000, 0.4047),
  ]),
  ('N', 7, [
    (0.1459, 0.6459, 0.1766),
    (0.3541, 0.1459, 0.8234),
    (0.8541, 0.3541, 0.1766),
    (0.6459, 0.8541, 0.8234),
  ]),
  ('H', 1, [
    (0.2575, 0.7575, 0.2827),
    (0.2425, 0.2575, 0.7173),
    (0.7425, 0.2425, 0.2827),
    (0.7575, 0.7425, 0.7173),
    (0.1441, 0.6441, 0.9620),
    (0.3559, 0.1441, 0.0380),
    (0.8559, 0.3559, 0.9620),
    (0.6441, 0.8559, 0.0380),
  ]),
]

BASIS = '6-31g*'
XC = 'pbe'
KMESH = (2, 2, 2)
GRID_MESH = (48, 48, 40)
ELF_REG = 1.0e-5
EWALD_ETA = 1.2


def compute_periodic_esp_au(cell, dm_kpts, kpts, coords_bohr, grid_mesh):
  """Compute periodic electrostatic potential V_ESP(r) in Hartree/e via
  analytical AO Fourier transform + Ewald nuclear lattice summation.
  """
  Gv = cell.get_Gv(grid_mesh)
  G2 = np.einsum('gx,gx->g', Gv, Gv)
  coulG = np.where(G2 > 1.0e-12, 4.0 * np.pi / np.maximum(G2, 1.0e-30), 0.0)

  nkpts = len(kpts)
  ngrids = Gv.shape[0]
  rhoG_el = np.zeros(ngrids, dtype=np.complex128)
  blk = 4096
  for k in range(nkpts):
    dm_k = dm_kpts[k]
    for p0 in range(0, ngrids, blk):
      p1 = min(p0 + blk, ngrids)
      pqG = ft_ao.ft_aopair(cell, Gv[p0:p1], kpti_kptj=(kpts[k], kpts[k]))
      rhoG_el[p0:p1] += np.einsum('gpq,qp->g', pqG, dm_k)
  rhoG_el /= nkpts

  SI = cell.get_SI(Gv=Gv)
  charges = cell.atom_charges()
  rhoG_nuc_smooth = np.dot(charges, SI) * np.exp(-G2 / (4.0 * EWALD_ETA))
  vG_smooth = (rhoG_nuc_smooth - rhoG_el) * coulG / cell.vol
  v_smooth = (tools.ifft(vG_smooth, grid_mesh).real * ngrids).reshape(-1)

  Ls = cell.get_lattice_Ls(rcut=6.0 / np.sqrt(EWALD_ETA))
  atom_coords = cell.atom_coords()
  v_sr = np.full(
    coords_bohr.shape[0],
    -np.pi * float(np.sum(charges)) / (EWALD_ETA * cell.vol),
    dtype=np.float64,
  )
  sqrt_eta = np.sqrt(EWALD_ETA)
  for ia in range(cell.natm):
    za = float(charges[ia])
    for L in Ls:
      r = np.linalg.norm(coords_bohr - (atom_coords[ia] + L), axis=1)
      r_safe = np.maximum(r, 1.0e-8)
      v_sr += za * erfc(sqrt_eta * r_safe) / r_safe

  return (v_smooth + v_sr).reshape(grid_mesh)


def write_vasp_grid(filename, title, field_3d):
  nx, ny, nz = field_3d.shape
  flat = field_3d.ravel(order='F')
  with open(filename, 'w', encoding='ascii') as f:
    f.write(f'{title}\n')
    f.write('   1.00000000000000\n')
    for row in LATTICE_ANG:
      f.write(f'  {row[0]:14.8f}  {row[1]:14.8f}  {row[2]:14.8f}\n')
    f.write(' ' + ''.join(f'{sym:>5s}' for sym, _, _ in SPECIES) + '\n')
    f.write(' ' + ''.join(f'{len(coords):5d}' for _, _, coords in SPECIES) + '\n')
    f.write('Direct\n')
    for _, _, coords in SPECIES:
      for u, v, w in coords:
        f.write(f'  {u:12.8f}  {v:12.8f}  {w:12.8f}\n')
    f.write('\n')
    f.write(f'  {nx:4d}  {ny:4d}  {nz:4d}\n')
    for i in range(0, flat.size, 5):
      chunk = flat[i:i + 5]
      f.write(' ' + ' '.join(f'{val:17.10E}' for val in chunk) + '\n')


def write_xsf_multigrid(filename, named_fields):
  # Periodic XSF 3D datagrids include the upper periodic boundary (N+1 points)
  natoms = sum(len(coords) for _, _, coords in SPECIES)
  with open(filename, 'w', encoding='ascii') as f:
    f.write('# Urea crystal periodic PBE/6-31G* electron density and ELF\n')
    f.write('CRYSTAL\n')
    f.write('PRIMVEC\n')
    for row in LATTICE_ANG:
      f.write(f'  {row[0]:14.8f}  {row[1]:14.8f}  {row[2]:14.8f}\n')
    f.write('CONVVEC\n')
    for row in LATTICE_ANG:
      f.write(f'  {row[0]:14.8f}  {row[1]:14.8f}  {row[2]:14.8f}\n')
    f.write('PRIMCOORD\n')
    f.write(f'{natoms} 1\n')
    for _, z_num, coords in SPECIES:
      for frac in coords:
        cart = np.dot(frac, LATTICE_ANG)
        f.write(f'{z_num:3d}  {cart[0]:14.8f}  {cart[1]:14.8f}  {cart[2]:14.8f}\n')
    f.write('BEGIN_BLOCK_DATAGRID_3D\n')
    f.write('urea_pbe_6-31g*\n')
    for label, field_3d in named_fields:
      xsf_3d = np.pad(field_3d, ((0, 1), (0, 1), (0, 1)), mode='wrap')
      nxp, nyp, nzp = xsf_3d.shape
      flat = xsf_3d.ravel(order='F')
      f.write(f'BEGIN_DATAGRID_3D_{label}\n')
      f.write(f'  {nxp:4d}  {nyp:4d}  {nzp:4d}\n')
      f.write(f'  {0.0:14.8f}  {0.0:14.8f}  {0.0:14.8f}\n')
      for row in LATTICE_ANG:
        f.write(f'  {row[0]:14.8f}  {row[1]:14.8f}  {row[2]:14.8f}\n')
      for i in range(0, flat.size, 6):
        chunk = flat[i:i + 6]
        f.write(' ' + ' '.join(f'{val:13.6E}' for val in chunk) + '\n')
      f.write('END_DATAGRID_3D\n')
    f.write('END_BLOCK_DATAGRID_3D\n')


def main():
  atoms = [
    (sym, tuple(np.dot(frac, LATTICE_ANG)))
    for sym, _, coords in SPECIES
    for frac in coords
  ]

  cell = gto.Cell()
  cell.unit = 'Angstrom'
  cell.a = LATTICE_ANG
  cell.atom = atoms
  cell.basis = BASIS
  cell.verbose = 4
  cell.build()

  kpts = cell.make_kpts(KMESH)
  kmf = dft.KRKS(cell, kpts).density_fit()
  kmf.xc = XC
  kmf.kernel()
  if not kmf.converged:
    raise RuntimeError('Periodic KRKS calculation did not converge')

  nx, ny, nz = GRID_MESH
  fx = np.arange(nx, dtype=np.float64) / nx
  fy = np.arange(ny, dtype=np.float64) / ny
  fz = np.arange(nz, dtype=np.float64) / nz
  frac_grid = np.stack(np.meshgrid(fx, fy, fz, indexing='ij'), axis=-1).reshape(-1, 3)
  coords_bohr = frac_grid @ cell.lattice_vectors()

  kni = pbc_numint.KNumInt()
  dm_kpts = kmf.make_rdm1()
  ngrids = coords_bohr.shape[0]
  rho = np.empty(ngrids, dtype=np.float64)
  grad2 = np.empty(ngrids, dtype=np.float64)
  tau = np.empty(ngrids, dtype=np.float64)

  blksize = 8192
  for p0 in range(0, ngrids, blksize):
    p1 = min(p0 + blksize, ngrids)
    ao_kpts = kni.eval_ao(cell, coords_bohr[p0:p1], kpts=kpts, deriv=1)
    mgga = kni.eval_rho(cell, ao_kpts, dm_kpts, xctype='MGGA', hermi=1, with_lapl=False)
    rho[p0:p1] = np.maximum(mgga[0].real, 0.0)
    grad2[p0:p1] = mgga[1].real ** 2 + mgga[2].real ** 2 + mgga[3].real ** 2
    tau[p0:p1] = np.maximum(mgga[4].real, 0.0)

  # Closed-shell Becke-Edgecombe / Savin ELF
  c_ueg = 0.3 * (3.0 * np.pi ** 2) ** (2.0 / 3.0)
  rho_safe = np.maximum(rho, 1.0e-30)
  tau_w = np.where(rho > 1.0e-12, grad2 / (8.0 * rho_safe), 0.0)
  d_pauli = np.maximum(0.0, tau - tau_w)
  d_ueg = c_ueg * (rho_safe ** (5.0 / 3.0))
  chi = np.where(rho > 1.0e-12, (d_pauli + ELF_REG) / np.maximum(d_ueg, 1.0e-30), 0.0)
  elf = np.where(rho > 1.0e-12, 1.0 / (1.0 + chi * chi), 0.0)
  elf = np.clip(elf, 0.0, 1.0)

  rho_3d = rho.reshape((nx, ny, nz))
  elf_3d = elf.reshape((nx, ny, nz))
  esp_au_3d = compute_periodic_esp_au(cell, dm_kpts, kpts, coords_bohr, GRID_MESH)

  # VASP CHGCAR stores rho(r) * V_cell; VASP LOCPOT stores -e * V_ESP(r) in eV
  chgcar_3d = rho_3d * cell.vol
  locpot_ev_3d = -EV_PER_HARTREE * esp_au_3d

  title = f'Urea crystal ({XC.upper()}/{BASIS}, {KMESH[0]}x{KMESH[1]}x{KMESH[2]} k-points)'
  write_xsf_multigrid('urea.xsf', [('density', rho_3d), ('ELF', elf_3d)])
  write_vasp_grid('CHGCAR.urea', title, chgcar_3d)
  write_vasp_grid('LOCPOT.urea', title, locpot_ev_3d)


if __name__ == '__main__':
  main()
