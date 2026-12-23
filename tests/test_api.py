################################################################################
# Tests for the headless Python API
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import sys

import numpy as np
import pytest

from conftest import sample

import pegamoid.api as pg
from pegamoid.fileio import read_file


def test_no_qt_import():
  assert not any(m.split('.')[0] in ('PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'qtpy') for m in sys.modules)


def test_set_compute_persists_across_load():
  try:
    summary = pg.set_compute(backend='numpy', threads=2, use_settings=False)
    assert 'numpy' in summary.lower()
    pg.load(sample('formaldehyde.rassi.h5'), use_settings=False)
    from pegamoid.compute import compute_summary
    assert 'numpy' in compute_summary().lower()
  finally:
    pg.set_compute(backend='auto', use_settings=False)


@pytest.fixture(scope='module')
def uracil():
  return pg.load(sample('uracil.rasscf.h5'), use_settings=False)


def test_selection(uracil):
  assert uracil.sets[:4] == ['State', 'Spin', 'Difference', 'Transition']
  assert uracil.roots('State')[0] == (0, 'Average')
  uracil.select('State', 1)
  assert (uracil.set, uracil.root) == ('State', 1)
  assert uracil.homo() == 29
  assert uracil.lumo() == 30
  assert uracil.resolve_orbital('homo-1') == 28
  with pytest.raises(pg.PegamoidError):
    uracil.select('State', 99)
  with pytest.raises(pg.PegamoidError):
    uracil.select('Nonexistent')


def test_grid_default(uracil):
  g = uracil.grid(points=30)
  assert max(g.shape) == 30
  x, y, z = g.points()
  assert x.size == g.npoints
  # first index runs fastest
  assert np.allclose([x[1] - x[0], y[1] - y[0], z[1] - z[0]], g.axes[:, 0])


def test_density_normalization(uracil):
  uracil.select('State', 1)
  g = uracil.grid(points=50)
  d = uracil.density(g)
  dv = abs(np.linalg.det(g.axes))
  # 58 electrons; coarse grid integration is only approximate
  assert abs(np.sum(d.values) * dv - 58) < 2.0
  assert not d.signed


def test_orbital_and_cube_roundtrip(uracil, tmp_path):
  uracil.select('State', 0)
  g = uracil.grid(points=25)
  v = uracil.orbital('homo', g)
  fn = tmp_path / 'homo.cube'
  v.write_cube(str(fn))
  grid = read_file(str(fn))
  back = np.asarray(grid.mo(0))
  assert back.shape == v.values.shape
  assert np.max(np.abs(back - v.values)) < 1e-5 * np.max(np.abs(v.values))


def test_fields(uracil):
  uracil.select('State', 1)
  g = uracil.grid(points=20)
  elf = uracil.elf(g)
  assert np.nanmin(elf.values) >= -1e-12 and np.nanmax(elf.values) <= 1 + 1e-12
  lol = uracil.lol(g)
  assert np.nanmax(lol.values) <= 1 + 1e-12
  lap = uracil.laplacian(g)
  assert lap.values.shape == g.shape
  esp = uracil.esp(g)
  assert np.all(np.isfinite(esp.values))
  uracil.select('State', 0)
  with pytest.raises(pg.PegamoidError):
    uracil.elf(g)


def test_qtaim(uracil):
  uracil.select('State', 1)
  q = uracil.qtaim(uracil.grid(points=30), accuracy='Low', paths=False)
  assert q['counts']['NCP'] == 12
  assert q['poincare_hopf'] == 1
  n = sum(cp.get('electrons', 0.0) for cp in q['critical_points'])
  assert abs(n - 58.0) < 0.5


def test_difference_and_transition():
  s = pg.load(sample('formaldehyde.rassi.h5'), use_settings=False)
  s.select('Difference', (1, 3))
  assert s.density_kinds() == ['difference', 'attachment', 'detachment']
  g = s.grid(points=20)
  diff = s.density(g, kind='difference')
  att = s.density(g, kind='attachment')
  det = s.density(g, kind='detachment')
  assert np.allclose(att.values + det.values, diff.values, atol=1e-10)
  s.select('Transition', (1, 2))
  assert s.spin == 'hole'
  assert 'transition' in s.density_kinds()
  assert 'conditional_hole' in s.density_kinds()
  assert 'conditional_particle' in s.density_kinds()
  s.select(spin='particle')
  assert s.spin == 'particle'


def test_atom_selection_parser(uracil):
  from pegamoid.orbitals import parse_atom_selection, format_atom_selection

  assert format_atom_selection([0, 1, 2, 5, 7, 8]) == '1-3, 6, 8-9'
  assert format_atom_selection(()) == ''
  # Uracil centers: 1:C1, 2:C2, 3:N3, 4:C4, 5:N5, 6:C6, 7:O7, 8:O8, 9:H9..12:H12
  assert parse_atom_selection(uracil.centers, '1-3, 6') == (0, 1, 2, 5)
  assert parse_atom_selection(uracil.centers, [2, 'O7-O8']) == (1, 6, 7)
  assert parse_atom_selection(uracil.centers, 'C1-C6') == (0, 1, 3, 5)
  assert parse_atom_selection(uracil.centers, 'N, O') == (2, 4, 6, 7)

  f = pg.load(sample('formaldehyde.rassi.h5'), use_settings=False)
  assert parse_atom_selection(f.centers, 'C1, O2') == (0, 1)
  assert parse_atom_selection(f.centers, 'H3') == (2, 3)
  assert parse_atom_selection(f.centers, 'H3:xy') == (3,)

  az = pg.load(sample('azulene.lus'), use_settings=False)
  assert parse_atom_selection(az.centers, 'C(1)-C(3)') == (0, 1, 2)

  for bad in ('0', '99', '5-2', 'Xe', 'not_an_atom'):
    with pytest.raises(ValueError):
      parse_atom_selection(uracil.centers, bad)


def _theodore_reference_conditional_density(orb, x, y, z, kind, atom_indices):
  """Reference full N_bas x N_bas TheoDORE Löwdin projection (Om_formula == 2)."""
  from pegamoid.orbitals import _matrix_inv_sqrt

  _, S_desym = orb._get_overlap_matrices()
  S_half = orb._get_desym_sqrt_overlap()
  S_mhalf = _matrix_inv_sqrt(S_desym)
  tot_bas = int(sum(orb.N_bas))
  f_vec = orb.fact if (orb.fact is not None) else np.ones(tot_bas, dtype=np.float64)

  pairs = [ii for ii in range(min(len(orb.MO_a), len(orb.MO_b))) if (orb.MO_a[ii]['occup'] > orb.eps)]
  s_vals = np.sqrt([float(orb.MO_a[ii]['occup']) for ii in pairs])
  Ch = np.asarray([orb.MO_b[ii]['coeff'] for ii in pairs]) / f_vec[np.newaxis, :]
  Cp = np.asarray([orb.MO_a[ii]['coeff'] for ii in pairs]) / f_vec[np.newaxis, :]

  # D_AO_{mu,nu} = sum_k s_k Ch_{k,mu}^* Cp_{k,nu}; Lowdin D_tilde = S^{1/2} D_AO S^{1/2}
  D_ao = np.dot(Ch.conj().T * s_vals[np.newaxis, :], Cp)
  D_lowdin = np.dot(S_half, np.dot(D_ao, S_half))
  bf_mask = np.array([(m[0] - 1) in set(atom_indices) for m in orb.bf_meta], dtype=bool)

  if (kind == 'conditional_particle'):
    sign = 1.0
    D_proj = np.zeros_like(D_lowdin)
    D_proj[bf_mask, :] = D_lowdin[bf_mask, :]
    P_ao = np.dot(S_mhalf, np.dot(np.dot(D_proj.conj().T, D_proj), S_mhalf))
  else:
    sign = -1.0
    D_proj = np.zeros_like(D_lowdin)
    D_proj[:, bf_mask] = D_lowdin[:, bf_mask]
    P_ao = np.dot(S_mhalf, np.dot(np.dot(D_proj, D_proj.conj().T), S_mhalf))

  # Evaluate sum_{mu,nu} P_ao_{mu,nu} chi_mu^*(r) chi_nu(r) in Pegamoid's scaled internal basis
  P_scaled = (P_ao / f_vec[:, np.newaxis]) / f_vec[np.newaxis, :]
  lam, V = np.linalg.eigh(0.5 * (P_scaled + P_scaled.conj().T))
  keep = np.flatnonzero(lam > orb.eps)
  if (keep.size == 0):
    return np.zeros_like(x, dtype=np.float64)
  # Note chi_mu^* P_{mu,nu} chi_nu with real AOs chi equals sum_m lam_m |sum_mu V_{mu,m} chi_mu|^2
  c_sorted = V[:, keep].T[:, orb.bf_sort]
  mo_vals = orb.mo_coeffs(c_sorted, x, y, z)
  if (mo_vals.ndim == 1):
    mo_vals = mo_vals[np.newaxis, :]
  return sign * np.sum(lam[keep][:, np.newaxis] * (np.abs(mo_vals) ** 2), axis=0)


def test_conditional_densities():
  cases = [
    ('formaldehyde.rassi.h5', 'Transition', (1, 2), '1, 2', '3, 4'),
    ('uracil.rasscf.h5', 'Transition', (1, 2), '1-4, 7', '5-6, 8-12'),
    ('NO.rasscf.h5', 'Transition (alpha)', (1, 2), 'N1', 'O2'),
    ('naphthalene.rassi.h5', 'Transition', (1, 2), 'C1-C2', 'C3, H'),
    ('BiO.rassi.h5', 'Transition (SO)', (1, 2), 'Bi', 'O'),
  ]
  for fn, set_name, root, frag_a, frag_b in cases:
    s = pg.load(sample(fn), use_settings=False)
    s.select(set_name, root)
    _, S_desym = s.data._get_overlap_matrices()
    S_half = s.data._get_desym_sqrt_overlap()
    assert np.allclose(np.dot(S_half, S_half), S_desym, atol=1e-13)

    g = s.grid(points=16)
    p_tot = s.density(g, kind='particle')
    h_tot = s.density(g, kind='hole')

    cp_a = s.density(g, kind='conditional_particle', atoms=frag_a)
    occ_pa = float(s.data.total_occup)
    cp_b = s.density(g, kind='conditional_particle', atoms=frag_b)
    occ_pb = float(s.data.total_occup)

    ch_a = s.density(g, kind='conditional_hole', atoms=frag_a)
    occ_ha = float(s.data.total_occup)
    ch_b = s.density(g, kind='conditional_hole', atoms=frag_b)
    occ_hb = float(s.data.total_occup)

    # Signs, weights, and exact partition of unity across disjoint fragments
    assert np.min(cp_a.values) >= -1e-14 and occ_pa >= 0.0
    assert np.max(ch_a.values) <= 1e-14 and occ_ha <= 0.0
    assert np.allclose(cp_a.values + cp_b.values, p_tot.values, atol=1e-13)
    assert np.allclose(ch_a.values + ch_b.values, h_tot.values, atol=1e-13)

    omega = sum(float(o['occup']) for o in s.data.MO_a)
    assert abs((occ_pa + occ_pb) - omega) < 1e-12
    assert abs((occ_ha + occ_hb) + omega) < 1e-12

    # Full-molecule selection reproduces full particle and hole densities
    all_spec = '1-{0}'.format(len(s.centers))
    assert np.allclose(s.density(g, kind='conditional_particle', atoms=all_spec).values, p_tot.values, atol=1e-13)
    assert np.allclose(s.density(g, kind='conditional_hole', atoms=all_spec).values, h_tot.values, atol=1e-13)

    # Exact agreement with full N_bas x N_bas TheoDORE Löwdin matrix formula
    from pegamoid.orbitals import parse_atom_selection
    x, y, z = g.points()
    idx_a = parse_atom_selection(s.centers, frag_a)
    ref_p = _theodore_reference_conditional_density(s.data, x, y, z, 'conditional_particle', idx_a).reshape(g.shape, order='F')
    ref_h = _theodore_reference_conditional_density(s.data, x, y, z, 'conditional_hole', idx_a).reshape(g.shape, order='F')
    assert np.allclose(cp_a.values, ref_p, atol=1e-13)
    assert np.allclose(ch_a.values, ref_h, atol=1e-13)

  # Verify WFA NTO equivalence and API error checks on formaldehyde.rassi.h5
  f = pg.load(sample('formaldehyde.rassi.h5'), use_settings=False)
  g_f = f.grid(points=16)
  f.select('Transition', (1, 2))
  tr_cp = f.density(g_f, kind='conditional_particle', atoms='C1, O2')
  tr_ch = f.density(g_f, kind='conditional_hole', atoms='C1, O2')
  f.select('WFA', 'S0-S1_NTO')
  assert 'conditional_particle' in f.density_kinds()
  wfa_cp = f.density(g_f, kind='conditional-particle', atoms='C1, O2')
  wfa_ch = f.density(g_f, kind='conditional-hole', atoms='C1, O2')
  assert np.allclose(tr_cp.values, wfa_cp.values, atol=1e-13)
  assert np.allclose(tr_ch.values, wfa_ch.values, atol=1e-13)
  assert '[atoms: 1-2]' in wfa_cp.description

  with pytest.raises(pg.PegamoidError):
    f.density(g_f, kind='conditional_particle')
  with pytest.raises(pg.PegamoidError):
    f.density(g_f, kind='particle', atoms='1, 2')
  with pytest.raises(pg.PegamoidError):
    f.density(g_f, kind='conditional_particle', atoms='99')


def test_complex_spin_orbit():
  s = pg.load(sample('BiO.rassi.h5'), use_settings=False)
  s.select('State (SO)', 1)
  v = s.orbital(46, s.grid(points=20))
  assert v.is_complex
  assert v.common_phase is None
  assert v.component('abs').values.min() >= 0
  assert v.component_tag('auto') == ' [|phi|]'
  rot = pg.Volume(np.exp(0.7j) * np.real(v.values), v.grid, v.centers)
  assert abs(rot.common_phase - 0.7) < 1e-9
  assert np.allclose(rot.component('auto').values, np.real(v.values))


def test_grid_files(tmp_path):
  s = pg.load(sample('CHGCAR.urea'), use_settings=False)
  assert s.is_grid and s.is_periodic
  v = s.orbital(1)
  assert v.values.shape == tuple(s.data.ngrid)
  fn = tmp_path / 'urea.cube'
  v.write_cube(str(fn))
  back = read_file(str(fn))
  assert list(back.raw_ngrid) == list(s.data.raw_ngrid)
  esp = s.esp()
  assert np.all(np.isfinite(esp.values))
  with pytest.raises(pg.PegamoidError):
    s.elf()


def test_periodic_cell_shift(uracil):
  from pegamoid.compute import eval_grid_esp_periodic
  from pegamoid.render import build_molecule_actors, interpolate_volume

  with pytest.raises(pg.PegamoidError):
    uracil.shift_cell(0.25, 0.0, 0.0)

  s = pg.load(sample('CHGCAR.urea'), use_settings=False)
  locpot = pg.load(sample('LOCPOT.urea'), use_settings=False).orbital(1)
  orig0 = s.grid().origin.copy()
  xyz0 = np.array([c['xyz'] for c in s.centers])
  v0 = s.orbital(1)
  esp0 = s.esp()
  rho_at_atoms0 = interpolate_volume(v0.values, v0.grid, xyz0, pbc=s.data.pbc)
  esp_at_atoms0 = interpolate_volume(esp0.values, esp0.grid, xyz0, pbc=s.data.pbc)
  loc_at_atoms0 = interpolate_volume(locpot.values, locpot.grid, xyz0, pbc=locpot.pbc)

  # Unshifted urea has both molecules split across cell faces (< 14 covalent bonds in 1x1x1)
  mol0, _, _ = build_molecule_actors(s.centers, [True] * len(s.centers), pbc=s.data.pbc, lattice=s.data.lattice)
  nbonds0 = mol0.GetMapper().GetInput().GetNumberOfBonds()
  assert nbonds0 < 14

  # Shift (-0.5, 0.0, -0.2) centers the first urea molecule whole inside the 1x1x1 cell
  s.shift_cell(-0.5, 0.0, -0.2)
  assert np.allclose(s.cell_shift, (-0.5, 0.0, -0.2))
  xyz1 = np.array([c['xyz'] for c in s.centers])
  frac1 = np.linalg.solve(s.data.lattice, (xyz1 - s.grid().origin[None, :]).T).T
  assert np.all((frac1 >= -1e-12) & (frac1 < 1.0 - 1e-12))

  v1 = s.orbital(1)
  esp1 = s.esp()
  assert np.allclose(interpolate_volume(v1.values, v1.grid, xyz1, pbc=s.data.pbc), rho_at_atoms0, atol=1e-12)
  assert np.allclose(interpolate_volume(esp1.values, esp1.grid, xyz1, pbc=s.data.pbc), esp_at_atoms0, atol=1e-12)
  assert np.allclose(interpolate_volume(locpot.values, locpot.grid, xyz1, pbc=locpot.pbc), loc_at_atoms0, atol=1e-12)

  # Compare rolled cached ESP against direct Ewald+FFT recomputation on shifted grid
  esp_direct = eval_grid_esp_periodic(
    s.data.unique_volume(v1.values), s.grid().origin, s.data.step_matrix,
    pbc=s.data.pbc, centers=s.centers, include_nuc=True,
  )
  assert np.allclose(s.data.unique_volume(esp1.values), esp_direct, atol=1e-11)

  mol1, _, _ = build_molecule_actors(s.centers, [True] * len(s.centers), pbc=s.data.pbc, lattice=s.data.lattice)
  nbonds1 = mol1.GetMapper().GetInput().GetNumberOfBonds()
  assert nbonds1 > nbonds0

  # Resetting to (0, 0, 0) restores exact unshifted coordinates and volume
  s.shift_cell((0.0, 0.0, 0.0))
  assert s.cell_shift == (0.0, 0.0, 0.0)
  assert np.allclose(s.grid().origin, orig0)
  assert np.allclose([c['xyz'] for c in s.centers], xyz0)
  assert np.array_equal(s.orbital(1).values, v0.values)

  # Closed-endpoint periodic XSF (urea.xsf) and non-orthogonal hexagonal lattice (ELFCAR.graphite)
  xsf = pg.load(sample('urea.xsf'), use_settings=False)
  xv0 = xsf.orbital(1)
  x_at0 = interpolate_volume(xv0.values, xv0.grid, [c['xyz'] for c in xsf.centers], pbc=xsf.data.pbc)
  xsf.shift_cell(0.25, -0.25, 0.15)
  xv1 = xsf.orbital(1)
  assert np.allclose(xv1.values[0, :, :], xv1.values[-1, :, :])
  assert np.allclose(xv1.values[:, 0, :], xv1.values[:, -1, :])
  assert np.allclose(xv1.values[:, :, 0], xv1.values[:, :, -1])
  assert np.allclose(
    interpolate_volume(xv1.values, xv1.grid, [c['xyz'] for c in xsf.centers], pbc=xsf.data.pbc),
    x_at0, atol=1e-12,
  )

  gr = pg.load(sample('ELFCAR.graphite'), use_settings=False)
  gv0 = gr.orbital(1)
  g_at0 = interpolate_volume(gv0.values, gv0.grid, [c['xyz'] for c in gr.centers], pbc=gr.data.pbc)
  gr.shift_cell(1.0 / 3.0, -1.0 / 3.0, 0.25)
  gv1 = gr.orbital(1)
  assert np.allclose(
    interpolate_volume(gv1.values, gv1.grid, [c['xyz'] for c in gr.centers], pbc=gr.data.pbc),
    g_at0, atol=1e-12,
  )


def test_paired_molden():
  s = pg.load(sample('BiO.dys.molden.SO.1.Re'), use_settings=False)
  assert s.data.has_complex_mos()
  assert len(s.orbitals) == 8
  s2 = pg.load(sample('BiO.dys.molden.SO.1.Re'), pair='never', use_settings=False)
  assert not s2.data.has_complex_mos()


def test_render_png(uracil, tmp_path, can_render):
  import vtk
  uracil.select('State', 1)
  g = uracil.grid(points=20)
  v = uracil.orbital('homo', g)
  fn = tmp_path / 'homo.png'
  v.render_png(str(fn), size=(160, 120), use_settings=False)
  r = vtk.vtkPNGReader()
  r.SetFileName(str(fn))
  r.Update()
  assert r.GetOutput().GetDimensions()[0:2] == (160, 120)
  fn2 = tmp_path / 'dens.png'
  d = uracil.density(g)
  d.render_png(str(fn2), isovalue=0.01, size=(100, 100), transparent=True, color_by=uracil.esp(g), use_settings=False)
  r.SetFileName(str(fn2))
  r.Update()
  assert r.GetOutput().GetNumberOfScalarComponents() == 4


def test_pyscf_chk(tmp_path):
  import json
  import h5py

  s = pg.load(sample('nitroethene.tddft.chk'), use_settings=False)
  assert s.data.source.format_id == 'pyscf'
  assert len(s.centers) == 8
  assert set(s.sets) == {'AO', u'Löwdin AO', 'State', 'Difference', 'Transition'}
  assert len(s.roots('State')) == 6  # 0: SCF MOs, 1: SCF, 2..5: TD 1..4
  assert [r[0] for r in s.roots('Transition')] == [(1, 2), (1, 3), (1, 4), (1, 5)]

  # MO orthonormality under analytical AO overlap
  S_int = s.data._compute_analytical_overlap()
  C_mo = np.array([o['coeff'] for o in s.data.MO])
  assert np.allclose(C_mo @ S_int @ C_mo.T, np.eye(C_mo.shape[0]), atol=1e-12)

  g65 = s.grid(points=65)
  rho0 = s.density(g65)
  assert np.isclose(s.data.total_occup, 38.0)
  assert abs(float(np.sum(rho0.values)) * abs(np.linalg.det(g65.axes)) - 38.0) < 1.5

  g = s.grid(points=28)
  dv = abs(np.linalg.det(g.axes))

  # Difference density (SCF -> TD 4) & attachment/detachment decomposition
  s.select('Difference', (1, 5))
  diff = s.density(g, 'difference').values
  att = s.density(g, 'attachment').values
  det = s.density(g, 'detachment').values
  assert abs(float(np.sum(diff)) * dv) < 0.05
  assert np.allclose(att + det, diff, atol=1e-12)

  # Transition NTOs & conditional density partition between vinyl (C1,C2,H6-H8) and nitro (N3,O4,O5)
  s.select('Transition', (1, 5), spin='particle')
  nto_w_sum = sum(o.occupation for o in s.orbitals)
  assert abs(nto_w_sum - 1.0) < 0.05
  p_tot = s.density(g, 'particle').values
  cp_vinyl = s.density(g, 'conditional_particle', atoms='1-2, 6-8').values
  cp_nitro = s.density(g, 'conditional_particle', atoms='3-5').values
  assert np.allclose(cp_vinyl + cp_nitro, p_tot, atol=1e-13)

  # Synthetic UHF, CASSCF (ncore/ncas/casdm1), complex MOs, Cartesian shells & ECP/Ghost centers
  with h5py.File(sample('nitroethene.tddft.chk'), 'r') as src:
    mol_raw = src['mol'][()]
    mol_dict = json.loads(mol_raw.decode('utf-8') if isinstance(mol_raw, bytes) else mol_raw)
    c_scf = np.asarray(src['scf/mo_coeff'][()])
    e_scf = np.asarray(src['scf/mo_energy'][()])
    occ_scf = np.asarray(src['scf/mo_occ'][()])
    etot_scf = float(src['scf/e_tot'][()])

  # 1) CASSCF + SCF + complex rotation check
  cas_chk = tmp_path / 'cas_test.chk'
  ncore, ncas = 17, 4
  casdm1 = np.array([
    [1.92, 0.08, 0.00, 0.00],
    [0.08, 1.86, 0.00, 0.00],
    [0.00, 0.00, 0.14, -0.05],
    [0.00, 0.00, -0.05, 0.08],
  ])
  occ_cas = np.zeros_like(occ_scf)
  occ_cas[:ncore] = 2.0
  occ_cas[ncore:ncore + ncas] = np.diag(casdm1)
  with h5py.File(str(cas_chk), 'w') as f:
    f['mol'] = json.dumps(mol_dict)
    gs = f.create_group('scf')
    gs['e_tot'] = etot_scf
    gs['mo_coeff'] = c_scf
    gs['mo_energy'] = e_scf
    gs['mo_occ'] = occ_scf
    gm = f.create_group('mcscf')
    gm['e_tot'] = etot_scf - 0.085
    gm['mo_coeff'] = c_scf
    gm['mo_occ'] = occ_cas
    gm['ncore'] = ncore
    gm['ncas'] = ncas
    gm['casdm1'] = casdm1

  s_cas = pg.load(str(cas_chk), use_settings=False)
  types = [o.type for o in s_cas.orbitals]
  assert types[:ncore] == ['I'] * ncore
  assert types[ncore:ncore + ncas] == ['2'] * ncas
  assert types[ncore + ncas:] == ['S'] * (len(types) - ncore - ncas)
  assert 'Difference' in s_cas.sets

  # 2) UHF + ECP + Ghost + complex MO check
  uhf_chk = tmp_path / 'uhf_ecp_cplx.chk'
  ecp_dict = dict(mol_dict)
  atm_mod = [list(row) for row in mol_dict['_atm']]
  atom_mod = [[a[0], list(a[1])] for a in mol_dict['_atom']]
  atm_mod[0][0] = 4   # ECP effective nuclear charge on atom 1 (Z=6, charge=4)
  atm_mod[-1][0] = 0  # Ghost atom on last center (Z=0, charge=0)
  atom_mod[-1][0] = 'Ghost-H'
  ecp_dict['_atm'] = atm_mod
  ecp_dict['_atom'] = atom_mod
  u_rot = np.array([[np.cos(0.3), np.sin(0.3) * np.exp(0.6j)], [-np.sin(0.3) * np.exp(-0.6j), np.cos(0.3)]])
  ca_cx = c_scf.astype(np.complex128)
  ca_cx[:, [17, 18]] = ca_cx[:, [17, 18]] @ u_rot
  cb_cx = c_scf.astype(np.complex128)
  occ_a = np.where(occ_scf > 0.5, 1.0, 0.0)
  occ_b = occ_a.copy()
  occ_b[18] = 0.0  # Open-shell doublet
  with h5py.File(str(uhf_chk), 'w') as f:
    f['mol'] = json.dumps(ecp_dict)
    gu = f.create_group('scf')
    gu['e_tot'] = etot_scf
    gu['mo_coeff'] = np.stack([ca_cx, cb_cx], axis=0)
    gu['mo_energy'] = np.stack([e_scf, e_scf], axis=0)
    gu['mo_occ'] = np.stack([occ_a, occ_b], axis=0)

  s_uhf = pg.load(str(uhf_chk), use_settings=False)
  assert (s_uhf.centers[0]['Z'], s_uhf.centers[0]['charge']) == (6, 4.0)
  assert (s_uhf.centers[-1]['Z'], s_uhf.centers[-1]['charge']) == (0, 0.0)
  assert s_uhf.spins == ['alpha', 'beta']
  assert 'Spin' in s_uhf.sets
  assert s_uhf.orbital(19, g).is_complex


def _reference_unpaired_density_full_ao(orb, x, y, z):
  tot_bas = int(sum(orb.N_bas))
  f_vec = orb.fact if (orb.fact is not None) else np.ones(tot_bas, dtype=np.float64)
  _, S_desym = orb._get_overlap_matrices()
  w_s, v_s = np.linalg.eigh(0.5 * (S_desym + S_desym.T))
  thr = 1e-10 * float(np.max(w_s))
  S_half = np.dot(v_s * np.where(w_s > thr, np.sqrt(np.maximum(w_s, 0.0)), 0.0)[np.newaxis, :], v_s.T)
  S_mhalf = np.dot(v_s * np.where(w_s > thr, 1.0 / np.sqrt(np.maximum(w_s, thr)), 0.0)[np.newaxis, :], v_s.T)

  mos = orb.MO if orb.MO else (orb.MO_a + orb.MO_b)
  is_cplx = any(np.iscomplexobj(o['coeff']) for o in mos if (abs(float(o['occup'])) > orb.eps))
  dt = np.complex128 if is_cplx else np.float64
  G_low = np.zeros((tot_bas, tot_bas), dtype=dt)
  for o in mos:
    occ = float(o['occup'])
    if (abs(occ) > orb.eps):
      q = np.dot(S_half, np.asarray(o['coeff'], dtype=dt) / f_vec)
      G_low += occ * np.outer(q, q.conj())

  n_eigs, U = np.linalg.eigh(0.5 * (G_low + G_low.conj().T))
  u_w = (n_eigs ** 2) * ((2.0 - n_eigs) ** 2)
  keep = np.flatnonzero(u_w > 1e-12)
  if (keep.size == 0):
    return (0.0, np.zeros_like(x, dtype=np.float64))
  C_no = (np.dot(S_mhalf, U[:, keep]).T * f_vec[np.newaxis, :])[:, orb.bf_sort]
  phi = orb.mo_coeffs(C_no, x, y, z)
  if (phi.ndim == 1):
    phi = phi[np.newaxis, :]
  dens = np.sum(u_w[keep][:, np.newaxis] * (np.abs(phi) ** 2), axis=0)
  return (float(np.sum(u_w[keep])), dens)


def test_unpaired_density(tmp_path):
  import json
  import h5py

  # 1) Closed-shell single-determinant files do not expose 'unpaired'
  for fn, exp_el in (('NiCO4.scf.h5', 84.0), ('nitroethene.tddft.chk', 38.0), ('biphenyl.scf.trexio', 82.0)):
    s_cs = pg.load(sample(fn), use_settings=False)
    assert abs(sum(o.occupation for o in s_cs.orbitals) - exp_el) < 1e-6
    assert 'unpaired' not in s_cs.density_kinds()
    with pytest.raises(pg.PegamoidError):
      s_cs.density(s_cs.grid(points=10), kind='unpaired')

  # Closed-shell CASSCF ground state (uracil S0, N_{u,nl} ~ 1.2e-5) suppresses dynamic-correlation noise
  s_ura = pg.load(sample('uracil.rasscf.h5'), use_settings=False)
  s_ura.select('State', 1)
  assert 'unpaired' not in s_ura.density_kinds()

  # 2) Open-shell / biradicaloid CASSCF/RASSCF, complex spin-orbit RASSI, and UHF match full AO-RDM reference
  for fn, set_name, root in (
    ('uracil.rasscf.h5', 'State', 2),
    ('uracil.rasscf.h5', 'State', 4),
    ('NO.rasscf.h5', 'State', 1),
    ('BiO.rassi.h5', 'State (SO)', 1),
    ('O2.scf.h5', 'State', 0),
  ):
    s = pg.load(sample(fn), use_settings=False)
    s.select(set_name, root)
    assert 'unpaired' in s.density_kinds()
    g = s.grid(points=16)
    v = s.density(g, kind='unpaired')
    nu_got = float(s.data.total_occup)
    assert (not v.signed) and (not v.is_complex)
    assert float(np.min(v.values)) >= -1e-14
    assert 'Unpaired density' in v.description
    x, y, z = g.points()
    nu_ref, d_ref = _reference_unpaired_density_full_ao(s.data, x, y, z)
    assert abs(nu_got - nu_ref) < 1e-12
    assert np.allclose(v.values, d_ref.reshape(g.shape, order='F'), atol=1e-12)

  # WFA natural orbitals ('S1_NO') expose 'unpaired' and match full AO-RDM reference
  f_s = pg.load(sample('formaldehyde.rassi.h5'), use_settings=False)
  g_f = f_s.grid(points=16)
  f_s.select('WFA', 'S1_NO')
  assert 'unpaired' in f_s.density_kinds()
  v_wfa = f_s.density(g_f, kind='unpaired')
  xf, yf, zf = g_f.points()
  nu_wfa_ref, d_wfa_ref = _reference_unpaired_density_full_ao(f_s.data, xf, yf, zf)
  assert abs(float(f_s.data.total_occup) - nu_wfa_ref) < 1e-12
  assert np.allclose(v_wfa.values, d_wfa_ref.reshape(g_f.shape, order='F'), atol=1e-13)

  # 3) Non-orthogonal .wfn UHF matches spin-separated .fchk UHF, and .wfx post-HF matches full AO-RDM
  s_fchk = pg.load(sample('4-cyano-tempo.fchk'), use_settings=False)
  s_wfn = pg.load(sample('4-cyano-tempo.wfn'), use_settings=False)
  s_wfx = pg.load(sample('4-cyano-tempo.wfx'), use_settings=False)
  g_t = s_fchk.grid(points=14)
  xt, yt, zt = g_t.points()

  v_fc = s_fchk.density(g_t, kind='unpaired')
  nu_fc = float(s_fchk.data.total_occup)
  nu_fc_ref, d_fc_ref = _reference_unpaired_density_full_ao(s_fchk.data, xt, yt, zt)
  assert abs(nu_fc - 1.0001) < 1e-2
  assert abs(nu_fc - nu_fc_ref) < 1e-12
  assert np.allclose(v_fc.values, d_fc_ref.reshape(g_t.shape, order='F'), atol=1e-12)

  v_wfn = s_wfn.density(g_t, kind='unpaired')
  nu_wfn = float(s_wfn.data.total_occup)
  assert abs(nu_wfn - nu_fc) < 1e-5
  assert np.allclose(v_wfn.values, v_fc.values, atol=1e-6)

  v_wfx = s_wfx.density(g_t, kind='unpaired')
  nu_wfx_ref, d_wfx_ref = _reference_unpaired_density_full_ao(s_wfx.data, xt, yt, zt)
  assert abs(float(s_wfx.data.total_occup) - nu_wfx_ref) < 1e-12
  assert np.allclose(v_wfx.values, d_wfx_ref.reshape(g_t.shape, order='F'), atol=1e-12)

  # 4) Broken-symmetry singlet UHF (N_alpha == N_beta) analytical diradical check vs closed-shell UHF
  with h5py.File(sample('nitroethene.tddft.chk'), 'r') as src:
    mol_dict = json.loads(src['mol'][()].decode('utf-8') if isinstance(src['mol'][()], bytes) else src['mol'][()])
    c_rhf = np.asarray(src['scf/mo_coeff'][()])
    e_rhf = np.asarray(src['scf/mo_energy'][()])
    occ_rhf = np.asarray(src['scf/mo_occ'][()])

  occ_u = np.where(occ_rhf > 0.5, 1.0, 0.0)
  cs_uhf_chk = tmp_path / 'cs_uhf.chk'
  with h5py.File(str(cs_uhf_chk), 'w') as f:
    f['mol'] = json.dumps(mol_dict)
    gu = f.create_group('scf')
    gu['mo_coeff'] = np.stack([c_rhf, c_rhf], axis=0)
    gu['mo_energy'] = np.stack([e_rhf, e_rhf], axis=0)
    gu['mo_occ'] = np.stack([occ_u, occ_u], axis=0)
  assert 'unpaired' not in pg.load(str(cs_uhf_chk), use_settings=False).density_kinds()

  theta = 0.52  # Mix HOMO (#19, idx 18) and LUMO (#20, idx 19) oppositely in alpha and beta
  ca_bs = c_rhf.copy()
  cb_bs = c_rhf.copy()
  ca_bs[:, 18] = np.cos(theta) * c_rhf[:, 18] + np.sin(theta) * c_rhf[:, 19]
  cb_bs[:, 18] = np.cos(theta) * c_rhf[:, 18] - np.sin(theta) * c_rhf[:, 19]
  bs_uhf_chk = tmp_path / 'bs_singlet_uhf.chk'
  with h5py.File(str(bs_uhf_chk), 'w') as f:
    f['mol'] = json.dumps(mol_dict)
    gu = f.create_group('scf')
    gu['mo_coeff'] = np.stack([ca_bs, cb_bs], axis=0)
    gu['mo_energy'] = np.stack([e_rhf, e_rhf], axis=0)
    gu['mo_occ'] = np.stack([occ_u, occ_u], axis=0)

  s_rhf = pg.load(sample('nitroethene.tddft.chk'), use_settings=False)
  s_bs = pg.load(str(bs_uhf_chk), use_settings=False)
  assert 'unpaired' in s_bs.density_kinds()
  g_bs = s_bs.grid(points=16)
  v_bs = s_bs.density(g_bs, kind='unpaired')
  w_exact = np.sin(2.0 * theta) ** 4
  assert abs(float(s_bs.data.total_occup) - 2.0 * w_exact) < 1e-12
  phi_h = s_rhf.orbital(19, g_bs).values
  phi_l = s_rhf.orbital(20, g_bs).values
  assert np.allclose(v_bs.values, w_exact * (phi_h ** 2 + phi_l ** 2), atol=1e-12)


def test_camera_parse_format_and_render(tmp_path, can_render):
  from pegamoid.vtk_tools import vtk, numpy_support
  from pegamoid.render import apply_camera_to_vtk

  # 1) Parsing & formatting round-trip across supported formats
  vc = vtk.vtkCamera()
  vc.SetPosition(12.345, -6.789, 10.25)
  vc.SetFocalPoint(0.25, -0.5, 1.0)
  vc.SetViewUp(0.1, 0.95, 0.3)
  vc.OrthogonalizeViewUp()
  vc.SetParallelScale(4.875)
  vc.SetViewAngle(27.5)
  vc.ParallelProjectionOn()

  s_canon = pg.format_camera(vc)
  assert s_canon.startswith('pos=') and ':proj=ortho' in s_canon
  d_rt = pg.parse_camera(s_canon)
  assert d_rt['orthographic'] is True
  assert np.allclose(d_rt['position'], vc.GetPosition(), rtol=1e-6)
  assert np.allclose(d_rt['focal_point'], vc.GetFocalPoint(), rtol=1e-6)
  assert np.allclose(d_rt['view_up'], vc.GetViewUp(), rtol=1e-6)
  assert abs(d_rt['parallel_scale'] - 4.875) < 1e-6
  assert abs(d_rt['view_angle'] - 27.5) < 1e-6

  # Alternate input styles: --camera= prefix, semicolons, JSON, dict, positional 9 & 12 numbers
  assert pg.parse_camera('--camera="' + s_canon + '"')['orthographic'] is True
  assert pg.parse_camera('pos=0,0,15; focal=0,0,0; proj=persp')['orthographic'] is False
  assert pg.parse_camera('{"pos": [0, 12, 0], "focal": [0, 0, 0], "ortho": true}')['orthographic'] is True
  d_pos = pg.parse_camera('-10,0,5, 0,0,0, 0,1,0, 5.5, 32, 1')
  assert d_pos['position'] == (-10.0, 0.0, 5.0) and d_pos['orthographic'] is True

  vc2 = vtk.vtkCamera()
  apply_camera_to_vtk(vc2, s_canon)
  assert bool(vc2.GetParallelProjection()) is True
  assert np.allclose(vc2.GetPosition(), vc.GetPosition(), rtol=1e-6)

  # Validation errors
  for bad in (
    '',
    'pos=1,2',
    'pos=1,1,1:focal=1,1,1',
    'pos=0,0,10:up=0,0,5',
    'pos=0,0,10:scale=-2',
    'pos=0,0,10:angle=185',
    'pos=0,0,10:unknown=1',
    '1,2,3,4,5',
  ):
    with pytest.raises(ValueError):
      pg.parse_camera(bad)

  # 2) Offscreen rendering: camera string reproduces non-default view and orthographic projection
  s = pg.load(sample('formaldehyde.rassi.h5'), use_settings=False)
  v = s.orbital(s.homo(), s.grid(points=16))
  fn_z = tmp_path / 'z.png'
  fn_cam_p = tmp_path / 'cam_p.png'
  fn_cam_o = tmp_path / 'cam_o.png'

  v.render_png(str(fn_z), size=(120, 90), use_settings=False)
  v.render_png(
    str(fn_cam_p), size=(120, 90), use_settings=False,
    camera='pos=14.0,-9.5,11.0:focal=0,0,0:up=0.2,0.9,0.38729833:scale=4.8:angle=30:proj=persp',
  )
  v.render_png(
    str(fn_cam_o), size=(120, 90), use_settings=False,
    camera='pos=14.0,-9.5,11.0:focal=0,0,0:up=0.2,0.9,0.38729833:scale=4.8:angle=30:proj=ortho',
  )

  def _read_rgb(p):
    rd = vtk.vtkPNGReader()
    rd.SetFileName(str(p))
    rd.Update()
    return numpy_support.vtk_to_numpy(rd.GetOutput().GetPointData().GetScalars()).copy()

  img_z = _read_rgb(fn_z)
  img_p = _read_rgb(fn_cam_p)
  img_o = _read_rgb(fn_cam_o)
  assert not np.array_equal(img_z, img_p)
  assert not np.array_equal(img_p, img_o)

  # Round-tripping the same camera string yields an identical image
  fn_cam_o2 = tmp_path / 'cam_o2.png'
  v.render_png(
    str(fn_cam_o2), size=(120, 90), use_settings=False,
    camera=pg.format_camera('pos=14.0,-9.5,11.0:focal=0,0,0:up=0.2,0.9,0.38729833:scale=4.8:angle=30:proj=ortho'),
  )
  assert np.array_equal(img_o, _read_rgb(fn_cam_o2))

  with pytest.raises(pg.PegamoidError):
    v.render_png(str(fn_z), camera='pos=0,0,0:focal=0,0,0', use_settings=False)


def test_orbital_composition_and_filter():
  # 1) Partition of unity across real symmetry-adapted, C1, UHF, NTO, and complex SO orbitals
  cases = [
    ('NiCO4.scf.h5', 'State', 0, None),
    ('CF3I.fchk', 'State', 0, None),
    ('4-cyano-tempo.fchk', 'State', 0, 'alpha'),
    ('4-cyano-tempo.fchk', 'State', 0, 'beta'),
    ('formaldehyde.rassi.h5', 'Transition', (1, 2), 'hole'),
    ('formaldehyde.rassi.h5', 'Transition', (1, 2), 'particle'),
    ('BiO.rassi.h5', 'State (SO)', 1, None),
  ]
  for fn, set_name, root, spin in cases:
    s = pg.load(sample(fn), use_settings=False)
    s.select(set_name, root, spin=spin)
    comps = s.orbital_composition()
    assert len(comps) == len(s.orbitals) > 0
    for c in comps:
      assert c.atom_l.shape == (len(c.atom_labels), len(c.l_labels))
      assert np.all(c.atom_l >= -1e-15)
      assert abs(float(np.sum(c.atom_l)) - 1.0) < 1e-12
      assert abs(sum(c.by_atom.values()) - 1.0) < 1e-12
      assert abs(sum(c.by_l.values()) - 1.0) < 1e-12
      assert np.allclose(np.sum(c.atom_l, axis=1), [c.by_atom[a] for a in c.atom_labels], atol=1e-14)
      assert np.allclose(np.sum(c.atom_l, axis=0), [c.by_l[l] for l in c.l_labels], atol=1e-14)
      assert bool(c.summary)

  # Direct full-AO S_desym^(1/2) reference check on complex spin-orbit MO (#46 of BiO.rassi.h5)
  s_bio = pg.load(sample('BiO.rassi.h5'), use_settings=False)
  s_bio.select('State (SO)', 1)
  c46 = s_bio.orbital_composition(46)
  orb_bio = s_bio.data
  _, S_desym = orb_bio._get_overlap_matrices()
  w_s, v_s = np.linalg.eigh(0.5 * (S_desym + S_desym.T))
  thr = 1e-10 * float(np.max(w_s))
  S_half_ref = np.dot(v_s * np.where(w_s > thr, np.sqrt(np.maximum(w_s, 0.0)), 0.0)[np.newaxis, :], v_s.T)
  f_vec = orb_bio.fact if (orb_bio.fact is not None) else np.ones(len(orb_bio.bf_meta))
  q46 = np.dot(S_half_ref, np.asarray(orb_bio.MO[45]['coeff'], dtype=np.complex128) / f_vec)
  w_bf = (np.abs(q46) ** 2) / float(np.sum(np.abs(q46) ** 2))
  ref_al = np.zeros_like(c46.atom_l)
  for mu, (c_1, _, l_val, _, _, _) in enumerate(orb_bio.bf_meta):
    ref_al[c_1 - 1, l_val] += w_bf[mu]
  assert np.allclose(c46.atom_l, ref_al, atol=1e-12)

  # 2) Atom-centered Löwdin AOs each have 100% weight on a single (atom, l-shell) bucket
  s_ni = pg.load(sample('NiCO4.scf.h5'), use_settings=False)
  s_ni.select(u'Löwdin AO', 'atom')
  for c_ao in s_ni.orbital_composition():
    assert float(np.max(c_ao.atom_l)) > 1.0 - 1e-12
    assert abs(float(np.sum(c_ao.atom_l)) - 1.0) < 1e-12

  # 3) Filter syntax, additive '+' clauses, AND ';'/',', and element vs l-shell case disambiguation
  s_ni.select('State', 0)
  homo_c = s_ni.orbital_composition('homo')
  assert homo_c.index == s_ni.homo()
  v_homo = s_ni.orbital('homo', s_ni.grid(points=10))
  assert u'Löwdin:' not in v_homo.description

  all_ni = {c.index: c for c in s_ni.orbital_composition()}
  ni_idx = all_ni[1].atom_labels.index('NI')
  d_idx = all_ni[1].l_labels.index('d')
  p_idx = all_ni[1].l_labels.index('p')
  co_atoms = [i for i, a in enumerate(all_ni[1].atom_labels) if a.startswith(('C', 'O'))]
  o_atoms = [i for i, a in enumerate(all_ni[1].atom_labels) if a.startswith('O')]

  exp_d50 = [o.index for o in s_ni.orbitals if (all_ni[o.index].atom_l[ni_idx, d_idx] >= 0.50 - 1e-12)]
  assert len(exp_d50) > 0
  assert [o.index for o in s_ni.filter_orbitals('Ni d >= 50%')] == exp_d50
  assert [o.index for o in s_ni.filter_orbitals('Ni d', min_weight=0.50)] == exp_d50
  assert [o.index for o in s_ni.filter_orbitals('NI(d)', min_weight=50)] == exp_d50

  exp_co_p = [
    o.index for o in s_ni.orbitals
    if (sum(all_ni[o.index].atom_l[a_i, p_idx] for a_i in co_atoms) >= 0.65 - 1e-12)
  ]
  assert len(exp_co_p) > 0
  assert [o.index for o in s_ni.filter_orbitals('C p + O p >= 65%')] == exp_co_p

  exp_and = [
    o.index for o in s_ni.orbitals
    if (all_ni[o.index].atom_l[ni_idx, d_idx] >= 0.20 - 1e-12)
    and (sum(all_ni[o.index].atom_l[a_i, p_idx] for a_i in o_atoms) <= 0.25 + 1e-12)
  ]
  assert len(exp_and) > 0
  assert [o.index for o in s_ni.filter_orbitals('Ni d >= 20%; O p <= 25%')] == exp_and
  assert [o.index for o in s_ni.filter_orbitals('Ni d >= 20%, O p <= 25%')] == exp_and

  # Case-aware disambiguation: uppercase 'F' (Fluorine) vs lowercase 'f' (l=3 shell)
  s_cf3i = pg.load(sample('CF3I.fchk'), use_settings=False)
  f_elem = s_cf3i.filter_orbitals('F >= 50%')
  f_shell = s_cf3i.filter_orbitals('f >= 50%')
  fp_both = s_cf3i.filter_orbitals('F p >= 50%')
  assert len(f_elem) >= len(fp_both) > 0
  assert len(f_shell) == 0

  # Error handling on grid files and invalid filter expressions
  s_grid = pg.load(sample('CHGCAR.urea'), use_settings=False)
  with pytest.raises(pg.PegamoidError):
    s_grid.orbital_composition()
  with pytest.raises(pg.PegamoidError):
    s_grid.filter_orbitals('O p')
  for bad_spec in ('Ni zzz', 'Ni d >= 150%', '>= 20%', 'Ni d +', 'Xe d'):
    with pytest.raises(pg.PegamoidError):
      s_ni.filter_orbitals(bad_spec)


def test_dipoles_and_transition_dipoles(tmp_path):
  import shutil
  import h5py
  from pegamoid.orbitals import au_to_debye, nuclear_charge_center, decompose_complex_dipole
  from pegamoid.render import build_dipole_actor

  # 1) Stored file dipoles ('file', default) vs analytical dipoles ('computed') on OpenMolcas RASSI HDF5
  fa_path = sample('formaldehyde.rassi.h5')
  with h5py.File(fa_path, 'r') as f:
    fa_edip = f['SFS_EDIPMOM'][:]
    fa_orig = f['MLTPL_ORIG'][1].copy() if ('MLTPL_ORIG' in f) else None
  s_fa = pg.load(fa_path, use_settings=False)
  exp_origin = fa_orig if (fa_orig is not None) else nuclear_charge_center(s_fa.centers)[0]

  # First check 'file' mode across all states before any 'computed' call so _ao_dipole_cache stays None
  for r, _ in s_fa.roots('State'):
    if (r == 0):
      continue
    s_fa.select('State', r)
    assert s_fa.dipole_modes() == ('file', 'computed')
    dip_f = s_fa.dipole()
    assert dip_f.method == 'file'
    assert s_fa.data._ao_dipole_cache is None
    assert dip_f.nuclear_au is None and dip_f.electronic_au is None
    assert 'computed' not in dip_f.summary
    ref = fa_edip[:, r - 1, r - 1]
    assert dip_f.kind == 'permanent'
    assert not dip_f.is_complex
    assert not dip_f.is_elliptical
    assert np.allclose(dip_f.origin, exp_origin, atol=1e-12)
    assert np.allclose(dip_f.vector_au.real, ref, atol=1e-14)
    assert np.allclose(dip_f.vector_debye.real, ref * au_to_debye, atol=1e-14)
    assert dip_f.magnitude_au == pytest.approx(float(np.linalg.norm(ref)), abs=1e-14)
    assert dip_f.magnitude_debye == pytest.approx(dip_f.magnitude_au * au_to_debye, abs=1e-14)
    assert dip_f.summary.startswith('Dipole:')

  for r, _ in s_fa.roots('State'):
    if (r == 0):
      continue
    s_fa.select('State', r)
    ref = fa_edip[:, r - 1, r - 1]
    dip_c = s_fa.dipole(mode='computed')
    assert dip_c.method == 'computed'
    assert 'computed' in dip_c.summary
    assert dip_c.nuclear_au is not None
    assert np.allclose(dip_c.nuclear_au + dip_c.electronic_au, dip_c.vector_au, atol=1e-12)
    assert np.allclose(dip_c.vector_au.real, ref, atol=1e-12)

  assert s_fa.dipole(mode='none') is None

  for (r1, r2), _ in s_fa.roots('Difference'):
    s_fa.select('Difference', (r1, r2))
    assert s_fa.dipole_modes() == ('file', 'computed')
    dip_f = s_fa.dipole()
    dip_c = s_fa.dipole('computed')
    ref = fa_edip[:, r2 - 1, r2 - 1] - fa_edip[:, r1 - 1, r1 - 1]
    assert dip_f.kind == 'difference' and dip_f.method == 'file'
    assert dip_c.kind == 'difference' and dip_c.method == 'computed'
    assert np.allclose(dip_f.vector_au.real, ref, atol=1e-14)
    assert np.allclose(dip_c.vector_au.real, ref, atol=1e-12)
    assert dip_f.summary.startswith(u'ΔDipole:')

  wfa_map = {lbl: k for k, lbl in s_fa.roots('WFA')}
  if ('S1_NDO' in wfa_map):
    s_fa.select('WFA', wfa_map['S1_NDO'])
    assert s_fa.dipole_modes() == ('computed',)
    with pytest.raises(pg.PegamoidError):
      s_fa.dipole('file')
    dip_ndo = s_fa.dipole()
    assert dip_ndo.kind == 'difference' and dip_ndo.method == 'computed'
    assert np.allclose(dip_ndo.vector_au.real, fa_edip[:, 1, 1] - fa_edip[:, 0, 0], atol=1e-12)
  for bad_wfa in ('S0_NO', 'S0-S1_NTO'):
    if (bad_wfa in wfa_map):
      s_fa.select('WFA', wfa_map[bad_wfa])
      assert s_fa.dipole_modes() == ()
      with pytest.raises(pg.PegamoidError):
        s_fa.dipole()

  for (r1, r2), _ in s_fa.roots('Transition'):
    s_fa.select('Transition', (r1, r2), spin='hole')
    dip_fh = s_fa.dipole('file')
    dip_ch = s_fa.dipole('computed')
    s_fa.select('Transition', (r1, r2), spin='particle')
    dip_cp = s_fa.dipole('computed')
    ref = fa_edip[:, r1 - 1, r2 - 1]
    assert dip_fh.kind == 'transition' and dip_fh.method == 'file'
    assert np.allclose(dip_fh.vector_au.real, ref, atol=1e-14)
    assert np.allclose(dip_ch.vector_au, dip_cp.vector_au, atol=1e-14)
    assert (
      np.allclose(dip_ch.vector_au.real, ref, atol=1e-12)
      or np.allclose(dip_ch.vector_au.real, -ref, atol=1e-12)
    )
    assert dip_fh.summary.startswith('Trans. dipole:')

  # Centrosymmetric permanent dipole == 0 and exact multi-state transition dipoles on naphthalene
  naph_path = sample('naphthalene.rassi.h5')
  with h5py.File(naph_path, 'r') as f:
    naph_edip = f['SFS_EDIPMOM'][:]
  s_naph = pg.load(naph_path, use_settings=False)
  s_naph.select('State', 1)
  d_naph1 = s_naph.dipole()
  assert d_naph1.method == 'file' and d_naph1.magnitude_au < 1e-12
  assert build_dipole_actor(d_naph1._asdict()) is None
  for (r1, r2), _ in s_naph.roots('Transition'):
    s_naph.select('Transition', (r1, r2))
    dt_f = s_naph.dipole('file')
    dt_c = s_naph.dipole('computed')
    ref = naph_edip[:, r1 - 1, r2 - 1]
    assert np.allclose(dt_f.vector_au.real, ref, atol=1e-14)
    assert np.allclose(dt_c.vector_au.real, ref, atol=1e-12)

  # 2) Spin-orbit dipoles: all-zero SOS_EDIPMOM in BiO.rassi.h5 treated as absent ('computed' only),
  #    while populated SOS_EDIPMOM is read directly in 'file' mode
  bio_path = sample('BiO.rassi.h5')
  with h5py.File(bio_path, 'r') as f:
    bio_edip = f['SFS_EDIPMOM'][:]
  s_bio = pg.load(bio_path, use_settings=False)
  s_bio.select('State (SF)', 1)
  assert s_bio.dipole_modes() == ('file', 'computed')
  assert np.allclose(s_bio.dipole('file').vector_au.real, bio_edip[:, 0, 0], atol=1e-14)
  assert np.allclose(s_bio.dipole('computed').vector_au.real, bio_edip[:, 0, 0], atol=1e-12)
  s_bio.select('Transition (SF)', (1, 5))
  assert np.allclose(s_bio.dipole('file').vector_au.real, bio_edip[:, 0, 4], atol=1e-14)
  assert np.allclose(s_bio.dipole('computed').vector_au.real, bio_edip[:, 0, 4], atol=1e-7)

  s_bio.select('State (SO)', 1)
  assert s_bio.dipole_modes() == ('computed',)
  with pytest.raises(pg.PegamoidError):
    s_bio.dipole('file')
  d_so1 = s_bio.dipole()
  assert d_so1.kind == 'permanent' and d_so1.method == 'computed' and (not d_so1.is_complex)

  s_bio.select('Difference (SO)', (1, 6))
  d_so_diff = s_bio.dipole()
  assert d_so_diff.kind == 'difference' and d_so_diff.method == 'computed' and (not d_so_diff.is_complex)

  s_bio.select('Transition (SO)', (1, 6))
  assert s_bio.dipole_modes() == ('computed',)
  d_circ = s_bio.dipole()
  assert d_circ.kind == 'transition' and d_circ.method == 'computed'
  assert d_circ.is_complex
  assert d_circ.is_elliptical
  assert 'circular' in d_circ.summary and 'computed' in d_circ.summary
  assert abs(float(np.dot(d_circ.major_au, d_circ.minor_au))) < 1e-14
  assert np.isclose(np.linalg.norm(d_circ.major_au), np.linalg.norm(d_circ.minor_au), rtol=1e-2)
  assert np.isclose(
    np.linalg.norm(d_circ.major_au) ** 2 + np.linalg.norm(d_circ.minor_au) ** 2,
    d_circ.magnitude_au ** 2, atol=1e-14,
  )

  s_bio.select('Transition (SO)', (1, 7))
  d_lin = s_bio.dipole()
  assert d_lin.kind == 'transition' and (not d_lin.is_elliptical)
  assert np.linalg.norm(d_lin.minor_au) < 1e-3 * np.linalg.norm(d_lin.major_au)

  # Verify populated complex SOS_EDIPMOM_REAL/IMAG is read as 'file' mode
  bio_so_h5 = tmp_path / 'bio_with_sos_edip.rassi.h5'
  shutil.copyfile(bio_path, bio_so_h5)
  with h5py.File(bio_so_h5, 'r+') as f:
    f['SOS_EDIPMOM_REAL'][:, 0, 5] = d_circ.vector_au.real
    f['SOS_EDIPMOM_IMAG'][:, 0, 5] = d_circ.vector_au.imag
  s_bio_so = pg.load(bio_so_h5, use_settings=False).select('Transition (SO)', (1, 6))
  assert s_bio_so.dipole_modes() == ('file', 'computed')
  d_circ_f = s_bio_so.dipole('file')
  assert d_circ_f.method == 'file' and d_circ_f.is_complex and d_circ_f.is_elliptical
  assert 'circular' in d_circ_f.summary and 'computed' not in d_circ_f.summary
  assert np.allclose(d_circ_f.vector_au, d_circ.vector_au, atol=1e-14)

  # Global phase invariance of polarization ellipse decomposition
  dec0 = decompose_complex_dipole(d_circ.vector_au)
  dec1 = decompose_complex_dipole(np.exp(0.73j) * d_circ.vector_au)
  assert dec0['is_elliptical'] and dec1['is_elliptical']
  assert np.isclose(np.linalg.norm(dec0['major_au']), np.linalg.norm(dec1['major_au']), atol=1e-14)
  assert np.isclose(np.linalg.norm(dec0['minor_au']), np.linalg.norm(dec1['minor_au']), atol=1e-14)

  # VTK actor builder produces valid polydata for permanent, linear transition, and elliptical transition
  for d_obj in (s_fa.select('State', 1).dipole(), d_lin, d_circ):
    act = build_dipole_actor(d_obj._asdict())
    assert act is not None
    assert act.GetMapper().GetInput().GetNumberOfPoints() > 50

  # 3) Spin-channel transition dipole additivity: alpha + beta == total (computed only, no file TDM)
  s_no = pg.load(sample('NO.rasscf.h5'), use_settings=False)
  assert s_no.select('Transition', (1, 2)).dipole_modes() == ('computed',)
  d_tot = s_no.dipole()
  d_a = s_no.select('Transition (alpha)', (1, 2)).dipole()
  d_b = s_no.select('Transition (beta)', (1, 2)).dipole()
  assert np.allclose(d_a.vector_au + d_b.vector_au, d_tot.vector_au, atol=1e-12)

  # 4) FCHK file dipoles (single-level SCF vs multi-level CIS), .wfn, PySCF TDDFT, ECP, and QM/MM
  s_tempo = pg.load(sample('4-cyano-tempo.fchk'), use_settings=False)
  # Root 0 (Canonical MOs) and Root 1 (SCF) have no stored file dipole in a CIS Density=Current .fchk
  s_tempo.select('State', 0)
  assert s_tempo.dipole_modes() == ('computed',)
  with pytest.raises(pg.PegamoidError):
    s_tempo.dipole('file')
  d_fchk_scf = s_tempo.dipole('computed')
  d_wfn = pg.load(sample('4-cyano-tempo.wfn'), use_settings=False).dipole()
  assert np.allclose(d_fchk_scf.vector_au, d_wfn.vector_au, atol=2e-5)
  # Root 2 (2: CI) is the Current density matching FCHK 'Dipole Moment'
  ci_roots = [k for k, lbl in s_tempo.roots('State') if lbl.endswith(': CI')]
  assert len(ci_roots) == 1
  s_tempo.select('State', ci_roots[0])
  assert s_tempo.dipole_modes() == ('file', 'computed')
  d_ci_file = s_tempo.dipole('file')
  d_ci_comp = s_tempo.dipole('computed')
  assert d_ci_file.method == 'file' and d_ci_comp.method == 'computed'
  assert np.allclose(d_ci_file.vector_au, d_ci_comp.vector_au, atol=1e-6)

  s_td = pg.load(sample('nitroethene.tddft.chk'), use_settings=False)
  assert s_td.select('State', 1).dipole_modes() == ('computed',)
  d_s1 = s_td.dipole()
  d_s2 = s_td.select('State', 2).dipole()
  d_df = s_td.select('Difference', (1, 2)).dipole()
  d_tr = s_td.select('Transition', (1, 2)).dipole()
  assert np.allclose(d_df.vector_au, d_s2.vector_au - d_s1.vector_au, atol=1e-12)
  g_td = s_td.grid(points=45, clearance=5.5)
  v_tr = s_td.density(g_td, kind='transition')
  x_g, y_g, z_g = g_td.points()
  dv_td = abs(float(np.linalg.det(g_td.axes)))
  rho_flat = v_tr.values.ravel(order='F')
  num_tr = -dv_td * np.array([
    np.dot(x_g - d_tr.origin[0], rho_flat),
    np.dot(y_g - d_tr.origin[1], rho_flat),
    np.dot(z_g - d_tr.origin[2], rho_flat),
  ])
  assert np.allclose(d_tr.vector_au.real, num_tr, atol=0.04)

  s_ecp = pg.load(sample('CF3I.fchk'), use_settings=False)
  assert s_ecp.dipole_modes() == ('file', 'computed')
  d_ecp_f = s_ecp.dipole('file')
  d_ecp_c = s_ecp.dipole('computed')
  assert np.allclose(d_ecp_f.vector_au, d_ecp_c.vector_au, atol=1e-6)
  iodine = [c for c in s_ecp.centers if (c['Z'] == 53)][0]
  assert iodine['charge'] < iodine['Z']
  assert np.allclose(d_ecp_c.origin, nuclear_charge_center(s_ecp.centers)[0], atol=1e-12)

  s_qmmm = pg.load(sample('QMMM.scf.h5'), use_settings=False)
  d_qmmm = s_qmmm.dipole()
  qm_only = [c for c in s_qmmm.centers if (c.get('charge', c['Z']) > 0.0)]
  assert len(qm_only) < len(s_qmmm.centers)
  assert np.allclose(d_qmmm.origin, nuclear_charge_center(qm_only)[0], atol=1e-12)

  # 5) Non-periodic density grid files & cube round-trip ('computed' only)
  s_wg = pg.load(sample('water.grid'), use_settings=False)
  assert s_wg.dipole_modes() == ('computed',)
  with pytest.raises(pg.PegamoidError):
    s_wg.dipole('file')
  d_wg = s_wg.dipole()
  assert d_wg.kind == 'permanent' and d_wg.method == 'computed'
  assert d_wg.magnitude_debye > 1.5

  # 6) Charged systems: signed net center of charge, zero computed permanent dipole,
  #    and center-of-charge sphere actor in build_dipole_actor
  s_ion = pg.load(sample('formaldehyde.rassi.h5'), use_settings=False)
  s_ion.select('State', 1)
  # Remove 1 electron from the highest-occupied MO to form a +1 cation
  occ_mos = [o for o in s_ion.data.MO if float(o['occup']) > 0.5]
  occ_mos[-1]['occup'] = float(occ_mos[-1]['occup']) - 1.0
  s_ion.data._dipole_cache.clear()
  s_ion.data._charge_center_cache.clear()
  d_ion_c = s_ion.dipole(mode='computed')
  assert d_ion_c.magnitude_au == pytest.approx(0.0, abs=1e-12)
  assert d_ion_c.summary.startswith('Dipole: 0.000 D')
  assert d_ion_c._asdict()['is_charged'] is True
  assert abs(d_ion_c._asdict()['charge'] - 1.0) < 1e-6
  act_ion = build_dipole_actor(d_ion_c._asdict())
  assert act_ion is not None
  assert act_ion.GetMapper().GetInput().GetNumberOfPoints() > 50

  # File dipole on a charged system keeps MLTPL_ORIG when present
  d_ion_f = s_ion.dipole(mode='file')
  assert np.allclose(d_ion_f.origin, exp_origin, atol=1e-12)
  wg_dens_src = s_wg.esp_sources()[0][0]
  assert np.allclose(s_wg.dipole(source=wg_dens_src).vector_au, d_wg.vector_au, atol=1e-14)
  with pytest.raises(pg.PegamoidError):
    s_wg.dipole(source=0)
  with pytest.raises(pg.PegamoidError):
    s_wg.dipole(source=99)

  s_fa.select('State', 1)
  cube_rho = tmp_path / 'fa_rho.cube'
  v_rho = s_fa.density(s_fa.grid(points=30, clearance=5.0), kind='total')
  v_rho.write_cube(cube_rho)
  s_cube_rho = pg.load(cube_rho, use_settings=False)
  d_cube_rho = s_cube_rho.dipole()
  assert d_cube_rho.kind == 'permanent' and d_cube_rho.method == 'computed'
  r0_c, nuc_c, _ = nuclear_charge_center(s_cube_rho.centers)
  xg, yg, zg = s_cube_rho.grid().points()
  dv_c = abs(float(np.linalg.det(s_cube_rho.grid().axes)))
  rf = s_cube_rho.orbital(1).values.ravel(order='F')
  ref_grid_dip = nuc_c - dv_c * np.array([
    np.dot(xg - r0_c[0], rf), np.dot(yg - r0_c[1], rf), np.dot(zg - r0_c[2], rf),
  ])
  assert np.allclose(d_cube_rho.vector_au.real, ref_grid_dip, atol=1e-12)

  # Smooth valence difference density (core 1s cusps cancel) agrees closely between grid cube and analytical integral
  s_fa.select('Difference', (1, 2))
  d_fa_diff = s_fa.dipole()
  cube_drho = tmp_path / 'fa_drho.cube'
  s_fa.density(s_fa.grid(points=45, clearance=5.5), kind='difference').write_cube(cube_drho)
  d_cube_diff = pg.load(cube_drho, use_settings=False).dipole()
  assert d_cube_diff.kind == 'difference'
  assert np.allclose(d_cube_diff.vector_au.real, d_fa_diff.vector_au.real, atol=0.01)

  # 6) Unavailable selections & invalid modes raise PegamoidError cleanly
  for bad_set in ('Spin', 'AO', u'Löwdin AO'):
    s_tempo.select(bad_set)
    assert s_tempo.dipole_modes() == ()
    with pytest.raises(pg.PegamoidError):
      s_tempo.dipole()
  s_tempo.select('State')
  with pytest.raises(pg.PegamoidError):
    s_tempo.dipole(source=0)
  with pytest.raises(pg.PegamoidError):
    s_tempo.dipole(mode='bogus')
  for bad_grid in ('CHGCAR.urea', 'NH3.cube'):
    s_bg = pg.load(sample(bad_grid), use_settings=False)
    assert s_bg.dipole_modes() == ()
    with pytest.raises(pg.PegamoidError):
      s_bg.dipole()


def test_dipole_render_png(tmp_path, can_render):
  s = pg.load(sample('formaldehyde.rassi.h5'), use_settings=False)
  s.select('State', 1)
  g = s.grid(points=15)
  v_homo = s.orbital('homo', g)
  # Mutate active selection before rendering to verify Volume captures its creation-time state dipole
  s.select('Transition', (1, 2))
  p_no = tmp_path / 'no_dip.png'
  p_file = tmp_path / 'file_dip.png'
  p_comp = tmp_path / 'comp_dip.png'
  v_homo.render_png(p_no, size=(160, 120), dipole=False, panel=True, use_settings=False)
  v_homo.render_png(p_file, size=(160, 120), dipole='file', panel=True, use_settings=False)
  v_homo.render_png(p_comp, size=(160, 120), dipole='computed', panel=True, use_settings=False)
  b_no = p_no.read_bytes()
  b_file = p_file.read_bytes()
  b_comp = p_comp.read_bytes()
  assert b_no.startswith(b'\x89PNG\r\n\x1a\n') and b_file.startswith(b'\x89PNG\r\n\x1a\n')
  assert b_comp.startswith(b'\x89PNG\r\n\x1a\n')
  assert b_no != b_file and b_no != b_comp

  # Render circularly polarized SO transition dipole with 3D ellipse ('computed', while 'file' errors)
  s_bio = pg.load(sample('BiO.rassi.h5'), use_settings=False)
  s_bio.select('Transition (SO)', (1, 6))
  v_tr = s_bio.density(s_bio.grid(points=14), kind='transition')
  with pytest.raises(pg.PegamoidError):
    v_tr.render_png(tmp_path / 'no_file.png', size=(80, 60), dipole='file', use_settings=False)
  p_circ = tmp_path / 'bio_circ.png'
  v_tr.render_png(p_circ, isovalue=0.002, size=(160, 120), dipole='computed', panel=True, use_settings=False)
  assert p_circ.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')

  # Rendering with dipole=True on a Spin set raises PegamoidError
  s_sp = pg.load(sample('4-cyano-tempo.fchk'), use_settings=False)
  s_sp.select('Spin')
  v_sp = s_sp.density(s_sp.grid(points=12), kind='spin')
  with pytest.raises(pg.PegamoidError):
    v_sp.render_png(tmp_path / 'bad.png', size=(80, 60), dipole=True, use_settings=False)


def test_nci_iri_and_sign_lambda2_rho(tmp_path):
  import math
  c_rdg = 1.0 / (2.0 * ((3.0 * (math.pi ** 2)) ** (1.0 / 3.0)))

  # 1) Closed-form reference match across RASSCF, open-shell UHF, complex SO, non-periodic & periodic grids
  for fn, sel in [
    ('uracil.rasscf.h5', ('State', 1)),
    ('O2.scf.h5', None),
    ('BiO.rassi.h5', ('State (SO)', 1)),
    ('water.grid', None),
    ('CHGCAR.urea', None),
  ]:
    s = pg.load(sample(fn), use_settings=False)
    if (sel is not None):
      s.select(*sel)
    g = s.grid() if s.is_grid else s.grid(points=18)
    v_nci = s.nci(g, rho_cutoff=0.05)
    v_nci_raw = s.nci(g, rho_cutoff=None)
    v_iri = s.iri(g, a=1.1)
    v_sl2 = s.sign_lambda2_rho(g)

    assert (not v_nci.signed) and (v_nci.default_isovalue == 0.5) and v_nci.invert_normals
    assert (not v_iri.signed) and (v_iri.default_isovalue == 1.0) and v_iri.invert_normals
    assert v_sl2.signed

    pts = np.column_stack(g.points())
    rho, grad, hess, _ = s._field().evaluate(pts, need_hess=True)
    gn = np.linalg.norm(grad, axis=1)
    ref_raw = np.where(rho > 1e-12, np.minimum(100.0, c_rdg * gn / np.power(np.maximum(rho, 1e-30), 4.0 / 3.0)), 100.0)
    ref_cut = np.where(rho > 0.05, 100.0, ref_raw)
    ref_iri = np.where(rho > 1e-12, np.minimum(100.0, gn / np.power(np.maximum(rho, 1e-30), 1.1)), 100.0)
    ev = np.linalg.eigvalsh(hess)
    ref_sl2 = np.where(rho > 1e-12, np.sign(ev[:, 1]) * np.maximum(rho, 0.0), 0.0)

    assert np.allclose(v_nci.values.ravel(order='F'), ref_cut, atol=1e-12, rtol=1e-12)
    assert np.allclose(v_nci_raw.values.ravel(order='F'), ref_raw, atol=1e-12, rtol=1e-12)
    assert np.allclose(v_iri.values.ravel(order='F'), ref_iri, atol=1e-12, rtol=1e-12)
    assert np.allclose(v_sl2.values.ravel(order='F'), ref_sl2, atol=1e-12, rtol=1e-12)
    # Unmasked RDG includes covalent-bond troughs (s < 0.5 at rho > 0.05) masked out by rho_cutoff=0.05
    assert np.count_nonzero(v_nci_raw.values < 0.5) > np.count_nonzero(v_nci.values < 0.5)

  # 2) Periodic urea crystal exhibits attractive intermolecular H-bonds (sign(lambda2)*rho < -0.02 at s < 0.5)
  s_u = pg.load(sample('CHGCAR.urea'), use_settings=False)
  nci_u = s_u.nci().values
  sl2_u = s_u.sign_lambda2_rho().values
  nci_mask = (nci_u < 0.5)
  assert np.count_nonzero(nci_mask) > 500
  assert float(np.min(sl2_u[nci_mask])) < -0.02
  assert float(np.max(sl2_u[nci_mask])) > 0.005

  fn_cube = tmp_path / 'urea_nci.cube'
  s_u.nci().write_cube(fn_cube)
  back = read_file(str(fn_cube))
  assert list(back.raw_ngrid) == list(s_u.data.raw_ngrid)

  # 3) Cross-backend consistency (numpy vs numba, and GPU if available)
  s_bp = pg.load(sample('biphenyl.scf.trexio'), use_settings=False)
  g_bp = s_bp.grid(points=14)
  try:
    pg.set_compute(backend='numpy', use_settings=False)
    nci_np = s_bp.nci(g_bp).values
    iri_np = s_bp.iri(g_bp, a=1.15).values
    sl2_np = s_bp.sign_lambda2_rho(g_bp).values
    pg.set_compute(backend='numba', use_settings=False)
    assert np.allclose(s_bp.nci(g_bp).values, nci_np, atol=1e-12)
    assert np.allclose(s_bp.iri(g_bp, a=1.15).values, iri_np, atol=1e-12)
    assert np.allclose(s_bp.sign_lambda2_rho(g_bp).values, sl2_np, atol=1e-12)
  finally:
    pg.set_compute(backend='auto', use_settings=False)

  # 4) Validation errors on invalid state / exponent
  s_sa = pg.load(sample('uracil.rasscf.h5'), use_settings=False)
  s_sa.select('State', 0)
  with pytest.raises(pg.PegamoidError):
    s_sa.nci()
  s_sa.select('State', 1)
  with pytest.raises(pg.PegamoidError):
    s_sa.iri(a=0.0)
  with pytest.raises(pg.PegamoidError):
    s_sa.iri(a=-1.1)


def test_nci_iri_render_png(tmp_path, can_render):
  s = pg.load(sample('CHGCAR.urea'), use_settings=False)
  v_nci = s.nci()
  v_iri = s.iri()
  p_bgr = tmp_path / 'urea_nci_bgr.png'
  p_flat = tmp_path / 'urea_nci_flat.png'
  p_iri = tmp_path / 'urea_iri_bgr.png'
  v_nci.render_png(p_bgr, size=(160, 120), use_settings=False)
  v_nci.render_png(p_flat, size=(160, 120), color_by='none', use_settings=False)
  v_iri.render_png(p_iri, size=(160, 120), cells=(2, 1, 1), use_settings=False)
  b_bgr = p_bgr.read_bytes()
  b_flat = p_flat.read_bytes()
  b_iri = p_iri.read_bytes()
  assert b_bgr.startswith(b'\x89PNG\r\n\x1a\n')
  assert b_flat.startswith(b'\x89PNG\r\n\x1a\n')
  assert b_iri.startswith(b'\x89PNG\r\n\x1a\n')
  assert b_bgr != b_flat and b_bgr != b_iri


def test_scalar_bar_unicode_and_locale(can_render):
  import locale
  from pegamoid.vtk_tools import vtk, numpy_support
  from pegamoid.render import (
    UNICODE_MINUS, resolve_fonts, esp_palette_stops, fill_continuous_lut,
    format_scalar_bar_value, update_scalar_bar_labels, sanitize_vtk_text_for_prop,
    make_scalar_bar_actor, sync_scalar_bar_position, _vtk_prop_supports_glyph,
    _measure_vtk_text_width, _offscreen_render_window,
  )

  # 1) Formatting is always English ('.' decimal) and uses Unicode minus ('−', U+2212), even under comma locales
  prev_loc = locale.setlocale(locale.LC_NUMERIC)
  try:
    for cand in ('de_DE.UTF-8', 'es_ES.UTF-8', 'fr_FR.UTF-8', 'it_IT.UTF-8'):
      try:
        locale.setlocale(locale.LC_NUMERIC, cand)
        break
      except locale.Error:
        continue
    assert format_scalar_bar_value(-0.05, 0.1) == (UNICODE_MINUS + u'0.05')
    assert format_scalar_bar_value(0.05, 0.1) == u'+0.05'
    assert format_scalar_bar_value(0.0, 0.1) == u'0'
    assert format_scalar_bar_value(-1e-18, 0.1) == u'0'
    assert format_scalar_bar_value(-6.25e-5, 2.5e-4) == (UNICODE_MINUS + u'6.25e' + UNICODE_MINUS + u'05')
    assert format_scalar_bar_value(6.25e-5, 2.5e-4) == (u'+6.25e' + UNICODE_MINUS + u'05')

    lut = vtk.vtkLookupTable()
    stops, cols = esp_palette_stops('Blue-Green-Red')
    fill_continuous_lut(lut, stops, cols, -0.05, 0.05)
    pairs = update_scalar_bar_labels(lut, -0.05, 0.05, n_labels=5)
    strs = [lbl for _, lbl in pairs]
    assert strs == [
      UNICODE_MINUS + u'0.05',
      UNICODE_MINUS + u'0.025',
      u'0',
      u'+0.025',
      u'+0.05',
    ]
    assert all((u',' not in s) and (u'-' not in s) for s in strs)
    assert lut.GetNumberOfAnnotatedValues() == 5
  finally:
    locale.setlocale(locale.LC_NUMERIC, prev_loc)

  # 2) Resolved bold font supports 'λ', '₂', 'ρ', '−', '+' and gives '+' and '−' equal pixel width
  _, bold_font, _ = resolve_fonts()
  bar = make_scalar_bar_actor(lut, u'sign(λ₂)ρ (a.u.)', bold_font=bold_font)
  tprop = bar.GetTitleTextProperty()
  aprop = bar.GetAnnotationTextProperty()
  if (bold_font is not None) and ('Droid' not in bold_font):
    assert bar.GetTitle() == u'sign(λ₂)ρ (a.u.)'
    for ch in (u'λ', u'₂', u'ρ', UNICODE_MINUS, u'+'):
      assert _vtk_prop_supports_glyph(tprop, ch)
  w_plus = _measure_vtk_text_width(aprop, u'+0.025', 0.0)
  w_minus = _measure_vtk_text_width(aprop, UNICODE_MINUS + u'0.025', 0.0)
  assert w_plus > 10.0 and abs(w_plus - w_minus) <= 1.0

  # Built-in Latin-1 fallback degrades missing Greek/subscript glyphs cleanly instead of dropping them
  tp_builtin = vtk.vtkTextProperty()
  tp_builtin.SetFontFamilyToArial()
  degraded = sanitize_vtk_text_for_prop(tp_builtin, u'sign(λ₂)ρ (a.u.)')
  assert ('2' in degraded) and ('sign(' in degraded)

  # 3) Offscreen render keeps the full legend and 'sign(λ₂)ρ (a.u.)' title inside viewport margins
  rw_w, rw_h = (640, 480)
  ren = vtk.vtkRenderer()
  ren.SetBackground(0.0, 0.0, 0.0)
  ren.AddViewProp(bar)
  rw = _offscreen_render_window()
  rw.SetOffScreenRendering(1)
  rw.SetSize(rw_w, rw_h)
  rw.AddRenderer(ren)
  sync_scalar_bar_position(bar, rw)
  rw.Render()
  wti = vtk.vtkWindowToImageFilter()
  wti.SetInput(rw)
  wti.SetInputBufferTypeToRGB()
  wti.ReadFrontBufferOff()
  wti.Update()
  arr = numpy_support.vtk_to_numpy(wti.GetOutput().GetPointData().GetScalars()).reshape(rw_h, rw_w, 3)
  rw.Finalize()
  ys, xs = np.where(arr.max(axis=2) > 5)
  assert xs.size > 200
  assert int(xs.max()) <= (rw_w - 6)
  assert int(ys.min()) >= 5


def _read_png_dims_and_channels(path):
  import struct
  data = path.read_bytes()
  assert data.startswith(b'\x89PNG\r\n\x1a\n')
  w, h, bit_depth, color_type = struct.unpack('>IIBB', data[16:26])
  channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
  return (int(w), int(h), int(channels), int(bit_depth))


def test_mosaic_and_qtaim_render_api(tmp_path, can_render):
  import csv

  # 1) Mosaic orbital subset selection (matching MosaicWindow)
  s_ur = pg.load(sample('uracil.rasscf.h5'), use_settings=False)
  act = s_ur.mosaic_orbitals('active')
  assert act == list(range(23, 33))
  assert s_ur.mosaic_orbitals() == act
  assert len(s_ur.mosaic_orbitals('frontier', max_orbitals=6)) == 6
  assert s_ur.mosaic_orbitals('28-30') == [28, 29, 30]

  s_na = pg.load(sample('naphthalene.rassi.h5'), use_settings=False)
  s_na.select('Transition', (1, 5))
  nto_sorted = s_na.mosaic_orbitals(sorted=True)
  assert len(nto_sorted) >= 6
  assert nto_sorted[0] == 133

  # 2) Paired Transition NTO mosaic vs single-orbital mosaic dimensions and RGBA/RGB channels
  p_nto = tmp_path / 'nto_mosaic.png'
  p_nto_single = tmp_path / 'nto_single.png'
  g_na = s_na.grid(points=16)
  s_na.render_mosaic(p_nto, orbitals=nto_sorted[:4], grid=g_na, columns=2, tile_size=96,
                     panel=True, use_settings=False)
  s_na.render_mosaic(p_nto_single, orbitals=nto_sorted[:4], grid=g_na, columns=2, tile_size=96,
                     paired=False, transparent=True, use_settings=False)
  w_p, h_p, ch_p, _ = _read_png_dims_and_channels(p_nto)
  w_s, h_s, ch_s, _ = _read_png_dims_and_channels(p_nto_single)
  arrow_w = int(round(24.0 * (96.0 / 220.0)))
  assert (w_p, h_p, ch_p) == (2 * (2 * 96 + arrow_w), 2 * 96, 3)
  assert (w_s, h_s, ch_s) == (2 * 96, 2 * 96, 4)

  # Active-space mosaic with molecule='qtaim', complex SO mosaic, and custom Volume mosaic
  p_act_lbl = tmp_path / 'ur_act_lbl.png'
  p_act_nolbl = tmp_path / 'ur_act_nolbl.png'
  g_ur = s_ur.grid(points=16)
  s_ur.render_mosaic(p_act_lbl, orbitals=[28, 29, 30], grid=g_ur, columns=3, tile_size=88,
                     molecule='qtaim', panel=True, use_settings=False)
  s_ur.render_mosaic(p_act_nolbl, orbitals=[28, 29, 30], grid=g_ur, columns=3, tile_size=88,
                     molecule='qtaim', panel=False, use_settings=False)
  assert _read_png_dims_and_channels(p_act_lbl)[:3] == (3 * 88, 88, 3)
  assert p_act_lbl.read_bytes() != p_act_nolbl.read_bytes()

  s_bio = pg.load(sample('BiO.rassi.h5'), use_settings=False).select('State (SO)', 1)
  p_bio = tmp_path / 'bio_mosaic.png'
  s_bio.render_mosaic(p_bio, orbitals=[45, 46], grid=s_bio.grid(points=14), tile_size=80, use_settings=False)
  assert _read_png_dims_and_channels(p_bio)[:3] == (2 * 80, 80, 3)

  s_ur.select('State', 1)
  p_custom = tmp_path / 'custom_vols.png'
  pg.render_mosaic([s_ur.orbital('homo', g_ur), s_ur.density(g_ur)], p_custom,
                   tile_size=80, panel=True, use_settings=False)
  assert _read_png_dims_and_channels(p_custom)[:3] == (2 * 80, 80, 3)

  # 3) QTAIMResult: dict compatibility, CSV export, lazy stage escalation, basin highlight & molecule=q
  s_o2 = pg.load(sample('O2.scf.h5'), use_settings=False)
  q_o2 = s_o2.qtaim(s_o2.grid(points=22), accuracy='Low')
  assert isinstance(q_o2, dict) and isinstance(q_o2, pg.QTAIMResult)
  assert q_o2['counts']['NCP'] == 2 and q_o2['counts']['BCP'] == 1

  csv_path = tmp_path / 'o2_cps.csv'
  q_o2.write_csv(csv_path)
  with open(str(csv_path), 'r', newline='') as f:
    rows = list(csv.reader(f))
  assert rows[0][0] == 'Index' and ('N_Omega_e' in rows[0]) and (len(rows) == 4)

  p_q_base = tmp_path / 'o2_qtaim.png'
  p_q_hl = tmp_path / 'o2_qtaim_hl.png'
  q_o2.render_png(p_q_base, size=(160, 120), cp_labels=True, panel=True, use_settings=False)
  # Highlighting an attractor lazily computes IAS basin surfaces and splits the density surface
  assert q_o2['raw'].get('basin_surfaces') is None
  pg.render_qtaim(q_o2, p_q_hl, size=(160, 120), highlight_basin=1, gradient='both', use_settings=False)
  assert q_o2['raw'].get('basin_surfaces') is not None
  assert p_q_base.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
  assert p_q_hl.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
  assert p_q_base.read_bytes() != p_q_hl.read_bytes()

  # Transfer custom QTAIMResult (with IAS basins) as molecule=q into Volume.render_png
  p_mol_balls = tmp_path / 'o2_balls.png'
  p_mol_q = tmp_path / 'o2_mol_q.png'
  v_homo = s_o2.orbital('homo', s_o2.grid(points=16))
  v_homo.render_png(p_mol_balls, size=(140, 100), molecule='balls', use_settings=False)
  v_homo.render_png(p_mol_q, size=(140, 100), molecule=q_o2, use_settings=False)
  assert p_mol_balls.read_bytes() != p_mol_q.read_bytes()


def test_charge_transfer_matrix_and_rendering(tmp_path, can_render):
  import csv

  # 1) Exact agreement with conditional_transition_mos across real, WFA NTO, TDDFT, and complex SO sets
  cases = [
    ('formaldehyde.rassi.h5', 'Transition', (1, 2)),
    ('formaldehyde.rassi.h5', 'WFA', 'S0-S1_NTO'),
    ('naphthalene.rassi.h5', 'Transition', (1, 2)),
    ('nitroethene.tddft.chk', 'Transition', (1, 2)),
    ('BiO.rassi.h5', 'Transition (SO)', (1, 6)),
  ]
  fa_ct_ref = None
  for fn, dset, rt in cases:
    s = pg.load(sample(fn), use_settings=False).select(dset, rt)
    assert s.has_charge_transfer()
    om = s.charge_transfer('atoms')
    assert isinstance(om, dict) and isinstance(om, pg.OmegaResult)
    assert om.grouping == 'atoms'
    assert om.omega > 0.0
    assert abs(float(np.sum(om.matrix)) - om.omega) < 1e-13
    assert abs(float(np.sum(om.normalized)) - 1.0) < 1e-13
    assert np.allclose(om.hole_populations, np.sum(om.matrix, axis=1), atol=1e-14)
    assert np.allclose(om.particle_populations, np.sum(om.matrix, axis=0), atol=1e-14)
    assert 0.0 <= om.ct_net <= om.ct + 1e-12 <= 1.0 + 1e-12
    assert om.pr_nto >= 1.0 - 1e-12
    assert om.d_exc_bohr >= om.d_he_bohr - 1e-12 >= -1e-12
    assert bool(om.summary) and bool(om.title)

    # Every entry Omega_{AB} equals the Lowdin population on B of conditional_particle(hole=A)
    # and on A of conditional_hole(particle=B)
    orb = s.data
    S_half = orb._get_desym_sqrt_overlap()
    tot_bas = sum(orb.N_bas)
    f_vec = orb.fact if (orb.fact is not None) else np.ones(tot_bas)
    inv_sort = np.argsort(orb.bf_sort)
    for slot_a, a_idx in enumerate(om.qm_atoms):
      occ_cp, c_cp_s = orb.conditional_transition_mos('conditional_particle', [a_idx])
      assert abs(float(np.sum(occ_cp)) - float(om.hole_populations[slot_a])) < 1e-12
      if occ_cp.size:
        u_cp = S_half @ (c_cp_s[:, inv_sort] / f_vec[np.newaxis, :]).T
        pop_bf = np.sum((np.abs(u_cp) ** 2) * occ_cp[np.newaxis, :], axis=1)
        for slot_b, b_idx in enumerate(om.qm_atoms):
          assert abs(float(np.sum(pop_bf[orb.centers[b_idx]['bf_ids']])) - float(om.matrix[slot_a, slot_b])) < 1e-12
    for slot_b, b_idx in enumerate(om.qm_atoms):
      occ_ch, c_ch_s = orb.conditional_transition_mos('conditional_hole', [b_idx])
      assert abs(-float(np.sum(occ_ch)) - float(om.particle_populations[slot_b])) < 1e-12
      if occ_ch.size:
        u_ch = S_half @ (c_ch_s[:, inv_sort] / f_vec[np.newaxis, :]).T
        pop_bf = np.sum((np.abs(u_ch) ** 2) * (-occ_ch)[np.newaxis, :], axis=1)
        for slot_a, a_idx in enumerate(om.qm_atoms):
          assert abs(float(np.sum(pop_bf[orb.centers[a_idx]['bf_ids']])) - float(om.matrix[slot_a, slot_b])) < 1e-12

    # Direct full-AO |T_Lowdin|^2 check agrees with fast Gram-block GEMM to 1e-14
    pdata = orb._get_cond_proj_data()
    U_p = S_half @ (pdata['C_part'] / f_vec[np.newaxis, :]).T
    T_full = pdata['Q_hole'] @ U_p.conj().T
    T2 = np.abs(T_full) ** 2
    ref_mat = np.array([
      [float(np.sum(T2[np.ix_(orb.centers[a]['bf_ids'], orb.centers[b]['bf_ids'])])) for b in om.qm_atoms]
      for a in om.qm_atoms
    ])
    assert np.allclose(om.matrix, ref_mat, atol=1e-14)

    if (fn == 'formaldehyde.rassi.h5'):
      if (fa_ct_ref is None):
        fa_ct_ref = om
      else:
        assert np.allclose(om.matrix, fa_ct_ref.matrix, atol=1e-6)
        assert abs(om.ct - fa_ct_ref.ct) < 1e-6
    if (fn == 'naphthalene.rassi.h5'):
      assert om.d_he_angstrom < 1e-12 and om.d_exc_angstrom > 1.5

  # 2) Fragment groupings ('heavy', 'elements', custom string/dict/list, 'Rest' bucket, 1-fragment CT=0)
  s_na = pg.load(sample('naphthalene.rassi.h5'), use_settings=False).select('Transition', (1, 2))
  om_na_h = s_na.charge_transfer('heavy')
  assert om_na_h.labels[:4] == ('C1H:E', 'C1H:x', 'C1H:y', 'C1H:xy')
  assert om_na_h.labels[-2:] == ('C3:E', 'C3:y')
  assert abs(float(np.sum(om_na_h.matrix)) - om_na_h.omega) < 1e-13

  s_ne = pg.load(sample('nitroethene.tddft.chk'), use_settings=False).select('Transition', (1, 2))
  om_ne_h = s_ne.charge_transfer('heavy')
  assert om_ne_h.labels == ('C1H2', 'C2H', 'N3', 'O4', 'O5')
  om_ne_el = s_ne.charge_transfer('elements')
  assert om_ne_el.labels == ('C', 'N', 'O', 'H')
  om_ne_c1 = s_ne.charge_transfer('Vinyl = C1, C2, H6-H8; NO2 = N3, O4, O5')
  om_ne_c2 = s_ne.charge_transfer({'Vinyl': 'C1, C2, H6-H8', 'NO2': [3, 4, 5]})
  om_ne_c3 = s_ne.charge_transfer([('Vinyl', '1,2,6-8'), ('NO2', 'N3, O4, O5')])
  assert om_ne_c1.labels == ('Vinyl', 'NO2')
  assert np.allclose(om_ne_c1.matrix, om_ne_c2.matrix, atol=1e-15)
  assert np.allclose(om_ne_c1.matrix, om_ne_c3.matrix, atol=1e-15)

  # Partial fragment specification groups remaining QM atoms into 'Rest'; 1-fragment grouping has CT == 0
  om_rest = s_ne.charge_transfer('NO2 = N3, O4, O5')
  assert om_rest.labels == ('NO2', 'Rest')
  assert abs(float(np.sum(om_rest.matrix)) - om_ne_c1.omega) < 1e-13
  om_one = s_ne.charge_transfer(['1-8'])
  assert len(om_one.labels) == 1 and om_one.ct == pytest.approx(0.0, abs=1e-15)

  # Empty string falls back to 'atoms'; overlapping, non-existent, or malformed fragments raise PegamoidError
  assert s_ne.charge_transfer('').grouping == 'atoms'
  for bad_frag in ('A = C1, C2; B = C2, N3', 'Xe', '; ;', 'A = '):
    with pytest.raises(pg.PegamoidError):
      s_ne.charge_transfer(bad_frag)
  s_ne.select('State', 0)
  assert not s_ne.has_charge_transfer()
  with pytest.raises(pg.PegamoidError):
    s_ne.charge_transfer()
  s_uhf = pg.load(sample('4-cyano-tempo.fchk'), use_settings=False)
  assert not s_uhf.has_charge_transfer()
  with pytest.raises(pg.PegamoidError):
    s_uhf.charge_transfer()
  s_grid = pg.load(sample('CHGCAR.urea'), use_settings=False)
  assert not s_grid.has_charge_transfer()
  with pytest.raises(pg.PegamoidError):
    s_grid.charge_transfer()

  # 3) CSV export (raw vs normalized) and Qt-free 2D PNG rendering
  csv_raw = tmp_path / 'om_raw.csv'
  csv_norm = tmp_path / 'om_norm.csv'
  om_ne_c1.write_csv(csv_raw, normalized=False)
  om_ne_c1.write_csv(csv_norm, normalized=True)
  rows_raw = list(csv.reader(open(str(csv_raw), 'r', newline='')))
  rows_norm = list(csv.reader(open(str(csv_norm), 'r', newline='')))
  assert rows_raw[0] == ['Hole \\ Particle', 'Atoms', 'Vinyl', 'NO2', 'Hole_total']
  assert float(rows_raw[-1][-1]) == pytest.approx(om_ne_c1.omega, abs=1e-6)
  assert float(rows_norm[-1][-1]) == pytest.approx(1.0, abs=1e-6)

  png_blue = tmp_path / 'om_blue.png'
  png_vir = tmp_path / 'om_vir_rgba.png'
  om_ne_h.render_png(png_blue, size=(480, 440), palette='Blue')
  pg.render_omega(om_ne_h, png_vir, size=(480, 440), palette='Viridis', normalized=False,
                  show_values=False, transparent=True)
  assert _read_png_dims_and_channels(png_blue)[:3] == (480, 440, 3)
  assert _read_png_dims_and_channels(png_vir)[:3] == (480, 440, 4)
  assert png_blue.read_bytes() != png_vir.read_bytes()
  with pytest.raises(pg.PegamoidError):
    om_ne_h.render_png(png_blue, palette='NonExistentPalette')

  # 4) list_transition_choices and state-preserving compute_charge_transfer_for_selection
  from pegamoid.orbitals import list_transition_choices
  s_ur = pg.load(sample('uracil.rasscf.h5'), use_settings=False)
  assert s_ur.data.current_orbs[0] == 'State'
  tc_ur = list_transition_choices(s_ur.data)
  assert len(tc_ur) == 1 and tc_ur[0][0] == 'Transition'
  assert [rk for rk, _ in tc_ur[0][1]] == [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
  orig_orbs_ur = s_ur.data.current_orbs
  orig_mo_len_ur = len(s_ur.data.MO)
  ct_sel_13 = s_ur.data.compute_charge_transfer_for_selection('Transition', (1, 3), fragments='heavy')
  assert s_ur.data.current_orbs == orig_orbs_ur and len(s_ur.data.MO) == orig_mo_len_ur
  om_ref_13 = s_ur.select('Transition', (1, 3)).charge_transfer('heavy')
  assert np.allclose(ct_sel_13['matrix'], om_ref_13.matrix, atol=1e-15)
  # 4-cyano-tempo.fchk is a Gaussian CIS file with 3 G-to-E transition densities; CF3I.fchk has none
  tc_tempo = list_transition_choices(s_uhf.data)
  assert tc_tempo and (tc_tempo[0][0] == 'Transition') and ([rk for rk, _ in tc_tempo[0][1]] == [(1, 2), (1, 3), (1, 4)])
  s_no_tdm = pg.load(sample('CF3I.fchk'), use_settings=False)
  assert list_transition_choices(s_no_tdm.data) == []
  assert list_transition_choices(s_grid.data) == []


def test_file_info():
  # 1) OpenMolcas RASSCF (RAS1/RAS2/RAS3 active space), RASSI (NSYM=4, SF + SO states), QMMM (MM atoms), NiCO4 (ghost/contaminants)
  s_ur = pg.load(sample('uracil.rasscf.h5'), use_settings=False)
  fi_ur = s_ur.info()
  assert isinstance(fi_ur, pg.FileInfo)
  d_ur = fi_ur.to_dict()
  assert d_ur['sections']['File']['Format'] == 'OpenMolcas HDF5'
  assert d_ur['sections']['File']['Created by'].startswith('OpenMolcas ')
  assert d_ur['sections']['File']['Module'] == 'RASSCF'
  assert d_ur['sections']['System']['Formula'] == 'C4H4N2O2'
  assert d_ur['sections']['System']['Atoms'] == '12'
  assert d_ur['sections']['System']['Electrons'] == '58'
  assert d_ur['sections']['System']['Charge'] == '0'
  assert d_ur['sections']['Basis Set']['Basis functions'] == '132'
  assert 'RAS(14, 1, 1; 2, 5, 3)' == d_ur['sections']['Wavefunction & Densities']['Active space']
  assert '2 RAS1 (1)' in d_ur['sections']['Wavefunction & Densities']['Orbital types']
  assert d_ur['sections']['Wavefunction & Densities']['AO overlap matrix'] == 'Stored in file'
  assert len(d_ur['states']) == 1 and len(d_ur['states'][0]['rows']) == 4
  assert 'C<sub>4</sub>H<sub>4</sub>N<sub>2</sub>O<sub>2</sub>' in fi_ur.to_html()
  assert 'C4H4N2O2' in fi_ur.to_text()

  d_bio = pg.load(sample('BiO.rassi.h5'), use_settings=False).info().to_dict()
  assert d_bio['sections']['Symmetry']['Irreps (NSYM)'].startswith('4 (')
  assert '24 (276 transition pairs)' == d_bio['sections']['Wavefunction & Densities']['Spin-orbit states']
  assert len(d_bio['states']) == 2
  assert len(d_bio['states'][0]['rows']) == 9 and len(d_bio['states'][1]['rows']) == 24

  d_qmmm = pg.load(sample('QMMM.scf.h5'), use_settings=False).info().to_dict()
  assert '11 QM, 132 MM / no basis' in d_qmmm['sections']['System']['Atoms']

  d_ni = pg.load(sample('NiCO4.scf.h5'), use_settings=False).info().to_dict()
  assert '4 ghost' in d_ni['sections']['System']['Atoms']
  assert d_ni['sections']['Basis Set']['Radial contaminants'] == '5'
  assert d_ni['sections']['Symmetry']['Unique centers'] == '7 of 13'

  # 2) InpOrb overlay & paired Re/Im Molden
  d_ov = pg.load(sample('uracil.rasscf.h5'), sample('uracil.LocOrb'), use_settings=False).info().to_dict()
  assert 'OpenMolcas InpOrb' in d_ov['sections']['File']['Format']
  assert 'uracil.rasscf.h5' in d_ov['sections']['File']['Basis file']
  assert d_ov['sections']['File']['Basis created by'].startswith('OpenMolcas ')

  d_pair = pg.load(sample('BiO.dys.molden.SO.1.Re'), use_settings=False).info().to_dict()
  assert 'BiO.dys.molden.SO.1.Im' in d_pair['sections']['File']['Paired imaginary file']
  assert d_pair['sections']['Wavefunction & Densities']['Complex orbitals'] == 'Yes'

  # 3) ORCA JSON, Gaussian FCHK (including ECP), PySCF checkpoint, TREXIO, AIMAll WFX
  d_orca = pg.load(sample('tetraamminediaquacopper.json'), use_settings=False).info().to_dict()
  assert d_orca['sections']['File']['Created by'].startswith('ORCA ')
  assert d_orca['sections']['System']['Charge'] == '+2'
  assert d_orca['sections']['System']['Spin multiplicity'] == '2'

  d_f1 = pg.load(sample('4-cyano-tempo.fchk'), use_settings=False).info().to_dict()
  assert d_f1['sections']['Basis Set']['Basis set'] == '6-31G'
  assert 'SCF, CI' in d_f1['sections']['Wavefunction & Densities']['Density levels']

  d_f2 = pg.load(sample('CF3I.fchk'), use_settings=False).info().to_dict()
  assert '1 with ECP' in d_f2['sections']['System']['Atoms']
  assert d_f2['sections']['System']['Effective nuclear charge'] == '58'

  d_py = pg.load(sample('nitroethene.tddft.chk'), use_settings=False).info().to_dict()
  assert d_py['sections']['File']['Created by'] == 'PySCF'
  assert d_py['sections']['Basis Set']['Basis set'] == 'def2-svp'
  assert d_py['sections']['Symmetry']['Point group'] == 'Cs'
  assert len(d_py['states']) == 1 and len(d_py['states'][0]['rows']) == 5

  d_tx = pg.load(sample('biphenyl.scf.trexio'), use_settings=False).info().to_dict()
  assert d_tx['sections']['File']['Created by'] == 'VeloxChem'
  assert d_tx['sections']['File']['Backend'] == 'HDF5'
  assert d_tx['sections']['Wavefunction & Densities']['AO overlap matrix'] == 'Stored in file'

  d_wfx = pg.load(sample('4-cyano-tempo.wfx'), use_settings=False).info().to_dict()
  assert d_wfx['sections']['File']['Format'] == 'AIMAll WFX'
  assert d_wfx['sections']['System']['Spin multiplicity'] == '2'

  # 4) Volumetric & periodic grids: Cube, XSF, VASP
  d_cube = pg.load(sample('NH3.cube'), use_settings=False).info().to_dict()
  assert d_cube['sections']['System']['Formula'] == 'H3N'
  assert d_cube['sections']['Volumetric Grid']['Grid axes'] == 'Non-orthogonal'
  assert d_cube['sections']['Volumetric Grid']['Volumes'] == '15'

  d_xsf = pg.load(sample('urea.xsf'), use_settings=False).info().to_dict()
  assert d_xsf['sections']['File']['Structure type'] == 'CRYSTAL'
  assert 'Unit cell lengths' in d_xsf['sections']['System']
  assert '3D periodic' in d_xsf['sections']['Volumetric Grid']['Periodicity']

  d_vasp = pg.load(sample('CHGCAR.oxygen'), use_settings=False).info().to_dict()
  assert d_vasp['sections']['File']['Created by'] == 'VASP'
  assert 'ISPIN=2' in d_vasp['sections']['Volumetric Grid']['Spin']


def test_grid_parse_format_and_transfer():
  from pegamoid.gridspec import grid_to_box_transform

  # 1) Canonical string, JSON, dict, and 15-number round-trips
  s_ur = pg.load(sample('uracil.rasscf.h5'), use_settings=False)
  s_o2 = pg.load(sample('O2.scf.h5'), use_settings=False)
  g_ur = s_ur.grid(points=18, align=True)
  spec_str = pg.format_grid(g_ur)
  assert spec_str.startswith('origin=') and ':shape=' in spec_str

  g_rt = pg.parse_grid(spec_str)
  assert g_rt.shape == g_ur.shape
  assert np.allclose(g_rt.origin, g_ur.origin, atol=1e-9)
  assert np.allclose(g_rt.axes, g_ur.axes, atol=1e-9)

  assert pg.parse_grid('--grid="' + spec_str + '"').shape == g_ur.shape
  assert pg.parse_grid(spec_str.replace(':', '; ')).shape == g_ur.shape

  json_str = (
    '{"origin": [-1, -2, -3], "ax": [0.25, 0, 0], "ay": [0.05, 0.2, 0], '
    '"az": [0, 0.03, 0.3], "shape": [10, 12, 14]}'
  )
  g_json = pg.parse_grid(json_str)
  assert g_json.shape == (10, 12, 14)
  assert np.allclose(g_json.origin, [-1.0, -2.0, -3.0])
  assert np.allclose(g_json.axes[:, 1], [0.05, 0.2, 0.0])

  g_seq = pg.parse_grid('-1,-2,-3, 0.25,0,0, 0.05,0.2,0, 0,0.03,0.3, 10,12,14')
  assert g_seq.shape == g_json.shape and np.allclose(g_seq.axes, g_json.axes)

  # 2) Exact point-for-point transfer via GUI box+transform across different molecules and non-orthogonal / left-handed grids
  s_cube = pg.load(sample('NH3.cube'), use_settings=False)
  g_cube = s_cube.grid()
  g_lh = pg.GridSpec([-2.0, 1.5, -0.5], np.array([[-0.3, 0.05, 0.0], [0.0, 0.25, 0.04], [0.02, 0.0, 0.2]]), (11, 15, 9))
  for g_src in (g_ur, g_cube, g_lh):
    s_txt = pg.format_grid(g_src)
    g_p = pg.parse_grid(s_txt)
    bsize, pts, t16 = grid_to_box_transform(g_p, geomcenter=s_o2.data.geomcenter)
    g_rebuilt = pg.GridSpec.from_box(bsize, pts, transform=t16, center=s_o2.data.geomcenter)
    assert g_rebuilt.shape == g_src.shape
    assert np.allclose(g_rebuilt.origin, g_src.origin, atol=1e-8)
    assert np.allclose(g_rebuilt.axes, g_src.axes, atol=1e-8)
    for c_new, c_old in zip(g_rebuilt.points(), g_src.points()):
      assert np.allclose(c_new, c_old, atol=1e-7)

  # 3) Session.grid(spec=...) and direct string grid on Orbitals vs rejection on precomputed Grid
  g_applied = s_o2.grid(spec=spec_str)
  assert g_applied.shape == g_ur.shape and np.allclose(g_applied.origin, g_ur.origin, atol=1e-9)
  v_o2 = s_o2.orbital('homo', grid=spec_str)
  assert v_o2.values.shape == g_ur.shape and v_o2.grid.shape == g_ur.shape
  with pytest.raises(pg.PegamoidError):
    s_cube.grid(spec=spec_str)

  # 4) Validation errors
  for bad in (
    '',
    'origin=0,0,0:ax=1,0,0:ay=0,1,0:shape=10,10,10',
    'origin=0,0,0:ax=1,0,0:ay=2,0,0:az=0,0,1:shape=10,10,10',
    'origin=0,0,0:ax=1,0,0:ay=0,1,0:az=0,0,1:shape=1,10,10',
    'origin=0,0,0:ax=1,0,0:ay=0,1,0:az=0,0,1:shape=10.5,10,10',
    'origin=0,0,0:ax=1,0,0:ay=0,1,0:az=0,0,1:shape=10,10,10:bogus=1',
  ):
    with pytest.raises(ValueError):
      pg.parse_grid(bad)


def test_orca_tddft_json_and_cross_check_with_pyscf():
  s_orca = pg.load(sample('nitroethene.tddft.json'), use_settings=False)
  s_py = pg.load(sample('nitroethene.tddft.chk'), use_settings=False)

  assert s_orca.sets == ['State', 'Difference', 'Transition', 'AO', 'Löwdin AO']
  assert len(s_orca.roots(set='State')) == 6  # Average/SCF + 1:SCF + 4 TD roots
  assert len(s_orca.roots(set='Transition')) == 10  # 4 ground->exc + 6 exc->exc

  info = s_orca.info().to_dict()
  assert info['sections']['File']['Created by'] == 'ORCA 6.1.1'
  assert info['sections']['Wavefunction & Densities']['Wavefunction'] == 'TD-DFT'
  assert info['sections']['Wavefunction & Densities']['States'] == '5'
  assert info['sections']['Wavefunction & Densities']['Transition pairs'] == '10'
  assert len(info['states']) == 1 and len(info['states'][0]['rows']) == 5

  # Compare State 3 (root 1 -> 4) transition dipole, NTO weights, and Omega with PySCF
  s_orca.select(set='Transition', root=(1, 4))
  s_py.select(set='Transition', root=(1, 4))
  assert s_orca.has_charge_transfer()
  assert 'transition' in s_orca.density_kinds()
  assert 'conditional_hole' in s_orca.density_kinds()

  tdip = s_orca.dipole()
  assert tdip.kind == 'transition'
  assert abs(tdip.magnitude_au - 0.70343) < 1e-3

  frags = [[1, 2, 6, 7, 8], [3, 4, 5]]
  om_orca = s_orca.charge_transfer(fragments=frags)
  om_py = s_py.charge_transfer(fragments=frags)
  assert np.allclose(om_orca.matrix, om_py.matrix, atol=2e-3)
  assert abs(om_orca.ct - om_py.ct) < 2e-3

  # Leading NTO weights match PySCF closely
  w_orca = [o.occupation for o in s_orca.orbitals[:3]]
  w_py = [o.occupation for o in s_py.orbitals[:3]]
  assert np.allclose(w_orca, w_py, atol=2e-3)

  # Excited-to-excited transition (2 -> 4) works
  s_orca.select(set='Transition', root=(2, 4))
  assert s_orca.has_charge_transfer()
  assert s_orca.orbitals[0].occupation > 0.0


def test_orca_nto_json_and_molden(tmp_path):
  import json

  s_json = pg.load(sample('nitroethene.s3.nto.json'), use_settings=False)
  s_mld = pg.load(sample('nitroethene.s3.nto.molden'), use_settings=False)
  s_full = pg.load(sample('nitroethene.tddft.json'), use_settings=False)

  for s in (s_json, s_mld):
    assert s.data.nto_only is True
    assert s.data.has_transition_phase() is False
    assert s.sets == ['Transition', 'AO', 'Löwdin AO']
    assert s.roots() == [(0, 'State 3')]
    assert s.spins == ['hole', 'particle']
    assert s.density_kinds() == ['unrelaxed', 'hole', 'particle']
    assert s.has_charge_transfer() is False
    assert s.dipole_modes() == ()
    with pytest.raises(pg.PegamoidError):
      s.dipole()
    with pytest.raises(pg.PegamoidError):
      s.charge_transfer()
    from pegamoid.analysis import list_state_densities
    assert list_state_densities(s.data, is_grid=False) == []
    with pytest.raises(pg.PegamoidError):
      s.qtaim()
    with pytest.raises(pg.PegamoidError):
      s._field_for_molecule_graph()
    info = s.info().to_dict()
    assert 'Electrons' not in info['sections']['System']
    assert info['sections']['Wavefunction & Densities']['Wavefunction'] == 'NTO'
    assert 'phase-uncorrelated' in info['sections']['Wavefunction & Densities']['NTO orbitals']

    # Hole & particle leading NTO weights match ORCA output
    s.select(spin='hole')
    assert abs(s.orbitals[0].occupation - 0.967473) < 1e-4
    assert abs(s.orbitals[1].occupation - 0.043661) < 1e-4
    s.select(spin='particle')
    assert abs(s.orbitals[0].occupation - 0.967273) < 1e-4
    assert abs(s.orbitals[1].occupation - 0.043590) < 1e-4

  # Unrelaxed difference density from .nto JSON & Molden matches full TD-DFT Difference (1 -> 4)
  g = s_full.grid(points=14)
  s_full.select(set='Difference', root=(1, 4))
  v_diff = s_full.density(g, kind='difference').values
  v_json = s_json.density(g, kind='unrelaxed').values
  v_mld = s_mld.density(g, kind='unrelaxed').values
  assert np.max(np.abs(v_json - v_mld)) < 1e-5
  assert np.max(np.abs(v_json - v_diff)) < 1e-4

  # Synthetic ORCA 6.1.1 TDA off-by-one virtual occupation bug repair (JSON)
  raw = json.loads(open(sample('nitroethene.s3.nto.json'), 'r', encoding='utf-8').read())
  mos = raw['Molecule']['MolecularOrbitals']['MOs']
  # Build exact TDA-shifted palindromic occupations around HOMO=18 (hole 0=18, part 0=19 gets lambda_2)
  lam = [0.878471, 0.091836, 0.015308, 0.006286, 0.003050, 0.002775, 0.001050, 0.000519]
  for m in mos:
    m['Occupancy'] = 0.0
  for k, w in enumerate(lam):
    mos[18 - k]['Occupancy'] = w
    if (k >= 1):
      mos[18 + k]['Occupancy'] = w
  tda_nto_path = tmp_path / 'nitroethene_tda.s3.json'
  tda_nto_path.write_text(json.dumps(raw), encoding='utf-8')
  s_tda_nto = pg.load(str(tda_nto_path), use_settings=False)
  assert s_tda_nto.data.nto_only is True
  s_tda_nto.select(spin='hole')
  assert abs(s_tda_nto.orbitals[0].occupation - 0.878471) < 1e-6
  s_tda_nto.select(spin='particle')
  assert abs(s_tda_nto.orbitals[0].occupation - 0.878471) < 1e-6
  assert abs(s_tda_nto.orbitals[1].occupation - 0.091836) < 1e-6
  assert 'Repaired ORCA TDA' in s_tda_nto.info().to_text()

  # Synthetic unrestricted (UKS) ORCA .nto file -> Transition, Transition (alpha), Transition (beta)
  raw_u = json.loads(open(sample('nitroethene.s3.nto.json'), 'r', encoding='utf-8').read())
  raw_u['Molecule']['HFTyp'] = 'UHF'
  raw_u['Molecule']['Charge'] = 1
  raw_u['Molecule']['Multiplicity'] = 2
  mos_a = [dict(m, Occupancy=0.0) for m in raw_u['Molecule']['MolecularOrbitals']['MOs']]
  mos_b = [dict(m, Occupancy=0.0) for m in raw_u['Molecule']['MolecularOrbitals']['MOs']]
  # 37 electrons -> n_occ_a = 19 (HOMO=18), n_occ_b = 18 (HOMO=17)
  mos_a[18]['Occupancy'] = 0.15
  mos_a[19]['Occupancy'] = 0.15
  mos_b[17]['Occupancy'] = 0.85
  mos_b[18]['Occupancy'] = 0.85
  raw_u['Molecule']['MolecularOrbitals']['MOs'] = mos_a + mos_b
  uks_nto_path = tmp_path / 'nitroethene_uks.s1.json'
  uks_nto_path.write_text(json.dumps(raw_u), encoding='utf-8')
  s_uks = pg.load(str(uks_nto_path), use_settings=False)
  assert s_uks.sets == ['Transition', 'Transition (alpha)', 'Transition (beta)', 'AO', 'Löwdin AO']
  assert abs(s_uks.orbitals[0].occupation - 0.85) < 1e-6
  assert abs(s_uks.orbitals[1].occupation - 0.15) < 1e-6
  s_uks.select(set='Transition (alpha)', spin='hole')
  assert abs(s_uks.orbitals[0].occupation - 0.15) < 1e-6
  s_uks.select(set='Transition (beta)', spin='particle')
  assert abs(s_uks.orbitals[0].occupation - 0.85) < 1e-6

  # Synthetic TDA TD-DFT JSON ("TDA": "ON", "X": [0, ...])
  raw_td = json.loads(open(sample('nitroethene.tddft.json'), 'r', encoding='utf-8').read())
  r0 = raw_td['Molecule']['TD-DFT'][0]
  xpy = np.asarray(r0['X+Y'])
  xmy = np.asarray(r0['X-Y'])
  x_tda = 0.5 * (xpy + xmy)
  x_tda = x_tda / np.linalg.norm(x_tda)
  raw_td['Molecule']['TD-DFT'] = [{
    'Energy': r0['Energy'], 'IRoot': 1, 'Irrep': 'A', 'Multiplicity': 1,
    'OrbWin': r0['OrbWin'], 'TDA': 'ON', 'X': [0] + x_tda.tolist(),
  }]
  tda_json_path = tmp_path / 'nitroethene_tda.json'
  tda_json_path.write_text(json.dumps(raw_td), encoding='utf-8')
  s_tda = pg.load(str(tda_json_path), use_settings=False)
  assert s_tda.data.wf == 'TDA-DFT'
  s_tda.select(set='Transition', root=(1, 2))
  assert abs(sum(o['occup'] for o in s_tda.data.MO_a) - 1.0) < 1e-6
  assert abs(sum(o.occupation for o in s_tda.orbitals) - 1.0) < 1e-4

  # Guard: natural orbitals with all ene=0 and monotonically decreasing occ (2.0, 2.0, ...) must NOT be detected as .nto
  raw_no = json.loads(open(sample('nitroethene.s3.nto.json'), 'r', encoding='utf-8').read())
  raw_no['Molecule']['BaseName'] = 'nitroethene_nat'
  mos_no = raw_no['Molecule']['MolecularOrbitals']['MOs']
  for i, m in enumerate(mos_no):
    m['OrbitalEnergy'] = 0.0
    m['Occupancy'] = 2.0 if (i < 19) else 0.0
  no_path = tmp_path / 'nitroethene_nat.json'
  no_path.write_text(json.dumps(raw_no), encoding='utf-8')
  s_no = pg.load(str(no_path), use_settings=False)
  assert s_no.data.nto_only is False
  assert 'State' in s_no.sets


def test_qchem_and_theodore_signed_molden_ntos(tmp_path):
  # 1) Real Q-Chem 7 libwfa Molden NTO file (signed Ene=, Occup=1/0, phase-consistent)
  s_q = pg.load(sample('nitroethene.s3.qchem.molden'), use_settings=False)
  assert s_q.data.nto_only is True
  assert s_q.data.has_transition_phase() is True
  assert s_q.sets == ['Transition', 'AO', 'Löwdin AO']
  assert s_q.roots() == [(0, 'Singlet 3')]
  assert s_q.spins == ['hole', 'particle']
  assert s_q.has_charge_transfer() is True
  assert 'transition' in s_q.density_kinds()
  assert 'conditional_hole' in s_q.density_kinds()
  assert abs(s_q.orbitals[0].occupation - 0.957146) < 1e-5
  assert abs(s_q.orbitals[1].occupation - 0.040842) < 1e-5
  from pegamoid.analysis import list_state_densities
  assert list_state_densities(s_q.data, is_grid=False) == []
  with pytest.raises(pg.PegamoidError):
    s_q.qtaim()
  with pytest.raises(pg.PegamoidError):
    s_q._field_for_molecule_graph()

  dip = s_q.dipole()
  assert dip.kind == 'transition'
  assert dip.is_charged is False
  assert dip.magnitude_au > 0.5

  om = s_q.charge_transfer(fragments=[[1, 2, 6, 7, 8], [3, 4, 5]])
  assert abs(om.ct - 0.6538) < 1e-3

  # 2) Signed-Occup= Molden NTO (TheoDORE / OpenMolcas WFA / Multiwfn convention, both mirrored and interleaved)
  raw_mld = open(sample('nitroethene.s3.qchem.molden'), 'r', encoding='utf-8').read()
  # Rewrite [MO] headers: move signed Ene= into Occup= and set Ene= 0.0
  import re
  lines = raw_mld.splitlines(True)
  out_theo = []
  last_ene = None
  for ln in lines:
    s = ln.strip()
    if s.startswith('Ene='):
      last_ene = float(s.split('=', 1)[1])
      out_theo.append(' Ene= 0.000000\n')
    elif s.startswith('Occup=') and (last_ene is not None):
      out_theo.append(' Occup= {0:.6f}\n'.format(last_ene))
      last_ene = None
    else:
      out_theo.append(ln)
  theo_path = tmp_path / 'theodore_s3_nto.molden'
  theo_path.write_text(''.join(out_theo), encoding='utf-8')
  s_th = pg.load(str(theo_path), use_settings=False)
  assert s_th.data.nto_only is True
  assert s_th.data.has_transition_phase() is True
  assert s_th.has_charge_transfer() is True
  assert abs(s_th.orbitals[0].occupation - 0.957146) < 1e-5
  om_th = s_th.charge_transfer(fragments=[[1, 2, 6, 7, 8], [3, 4, 5]])
  assert np.allclose(om_th.matrix, om.matrix, atol=1e-6)

  # 3) Guard: _ndo filename must NOT be misclassified as phase-consistent NTO
  ndo_path = tmp_path / 'S_3_ndo.mo'
  ndo_path.write_text(raw_mld, encoding='utf-8')
  s_ndo = pg.load(str(ndo_path), use_settings=False)
  assert s_ndo.data.nto_only is False
  assert 'State' in s_ndo.sets


def test_gaussian_and_qchem_fchk_tddft_and_savento(tmp_path):
  import re

  # 1) Real Gaussian 16 and Q-Chem 7 UKS TD-DFT .fchk files agree on alpha/beta NTOs
  s_g16 = pg.load(sample('ch2o_cat.g16.fchk'), use_settings=False)
  s_qc = pg.load(sample('ch2o_cat.qchem.fchk'), use_settings=False)

  for s, prog in ((s_g16, 'Gaussian'), (s_qc, 'Q-Chem')):
    assert s.info().to_dict()['sections']['File']['Created by'] == prog
    assert 'Transition' in s.sets
    assert 'Transition (alpha)' in s.sets
    assert 'Transition (beta)' in s.sets
    assert s.roots(set='Transition') == [((1, 2), '1 → 2'), ((1, 3), '1 → 3')]

    s.select(set='Transition (alpha)', root=(1, 2))
    assert s.has_charge_transfer() is True
    assert abs(s.orbitals[0].occupation - 0.01775) < 5e-4

    s.select(set='Transition (beta)', root=(1, 2))
    assert abs(s.orbitals[0].occupation - 0.98732) < 5e-4

  # Verify Gaussian 16 State 2 transition dipole matches ETran state values (0.06106 a.u.)
  s_g16.select(set='Transition', root=(1, 3))
  assert abs(s_g16.dipole().magnitude_au - 0.06106) < 2e-4

  # 2) Standalone Gaussian Pop=(NTO,SaveNTO) .fchk (UKS 2x-scaled eigenvalues, without G to E trans densities)
  raw_lines = open(sample('ch2o_cat.g16.fchk'), 'r', encoding='utf-8').read().splitlines(True)
  hdr_re = re.compile(r'^\s+([IRCL])\s+(?:N=\s*(\d+)|(\S+))\s*$')
  out_lines = []
  skip = False
  replace_ene = None
  for ln in raw_lines:
    if (len(ln) >= 44) and hdr_re.match(ln[40:]):
      k = ln[:40].strip()
      skip = k in ('Excited state densities', 'G to E trans densities', 'Number of excited states')
      if (k == 'Alpha Orbital Energies'):
        replace_ene = 'a'
        out_lines.append(ln)
        ea = np.zeros(38)
        ea[7] = ea[8] = 0.035493  # Gaussian 2x-scaled alpha weight (true 0.017746)
        ea[6] = ea[9] = 0.000478
        for i in range(0, 38, 5):
          out_lines.append(''.join('{0:16.8E}'.format(v) for v in ea[i:i + 5]) + '\n')
        continue
      elif (k == 'Beta Orbital Energies'):
        replace_ene = 'b'
        out_lines.append(ln)
        eb = np.zeros(38)
        eb[6] = eb[7] = 1.974645  # Gaussian 2x-scaled beta weight (true 0.987322)
        eb[5] = eb[8] = 0.002248
        for i in range(0, 38, 5):
          out_lines.append(''.join('{0:16.8E}'.format(v) for v in eb[i:i + 5]) + '\n')
        continue
      else:
        replace_ene = None
    if skip or (replace_ene is not None):
      continue
    out_lines.append(ln)

  savento_path = tmp_path / 'ch2o_cat_savento.fchk'
  savento_path.write_text(''.join(out_lines), encoding='utf-8')
  s_sn = pg.load(str(savento_path), use_settings=False)
  assert s_sn.data.nto_only is True
  assert s_sn.data.has_transition_phase() is False
  assert s_sn.sets == ['Transition', 'Transition (alpha)', 'Transition (beta)', 'AO', 'Löwdin AO']
  assert s_sn.has_charge_transfer() is False
  assert s_sn.dipole_modes() == ()
  from pegamoid.analysis import list_state_densities
  assert list_state_densities(s_sn.data, is_grid=False) == []
  with pytest.raises(pg.PegamoidError):
    s_sn.qtaim()
  with pytest.raises(pg.PegamoidError):
    s_sn._field_for_molecule_graph()
  assert abs(s_sn.orbitals[0].occupation - 0.9873225) < 1e-5
  assert abs(s_sn.orbitals[1].occupation - 0.0177465) < 1e-5
  s_sn.select(set='Transition (alpha)', spin='hole')
  assert abs(s_sn.orbitals[0].occupation - 0.0177465) < 1e-5
  s_sn.select(set='Transition (beta)', spin='particle')
  assert abs(s_sn.orbitals[0].occupation - 0.9873225) < 1e-5


def test_qtaim_ecp_core_warning_and_filtering():
  # CF3I.fchk uses a 28-electron ECP on iodine (I1) creating hollow/shell CPs around I1
  s_cf3i = pg.load(sample('CF3I.fchk'), use_settings=False)
  g = s_cf3i.grid(points=28)

  # Default filter_ecp_cores=True collapses inner-core shell CPs and connects C-I cleanly
  q_filt = s_cf3i.qtaim(g, accuracy='Low', paths=True, filter_ecp_cores=True)
  assert len(q_filt['ecp_atoms']) == 1
  assert q_filt['ecp_atoms'][0]['label'] == 'I1'
  assert q_filt['ecp_atoms'][0]['reason'] == 'ecp'
  assert q_filt['ecp_atoms'][0]['has_core_shell'] is True
  assert abs(q_filt['ecp_atoms'][0]['missing_core_electrons'] - 28.0) < 1e-6
  assert q_filt['counts'] == {'NCP': 5, 'NNA': 0, 'BCP': 4, 'RCP': 0, 'CCP': 0}
  assert q_filt['poincare_hopf'] == 1
  assert q_filt['filtered_ecp_cps'] > 0
  assert any(('I1' in w and 'filtered' in w) for w in q_filt['warnings'])
  assert all((not cp['ecp_core']) for cp in q_filt['critical_points'])
  assert len(q_filt['bond_paths']) == 4
  assert all((-1 not in bp['att_indices']) for bp in q_filt['bond_paths'])
  # Unified iodine basin holds ~25 valence electrons and total sums to ~58
  by_lbl = {cp['label']: cp.get('electrons') for cp in q_filt['critical_points'] if cp['type'] == 'NCP'}
  assert 24.0 < by_lbl['I1'] < 25.5
  assert abs(sum(by_lbl.values()) - 58.0) < 0.5

  # filter_ecp_cores=False keeps raw ECP shell CPs tagged with ecp_core=True
  q_raw = s_cf3i.qtaim(g, accuracy='Low', paths=False, filter_ecp_cores=False)
  assert q_raw['filtered_ecp_cps'] == 0
  assert any(cp['ecp_core'] for cp in q_raw['critical_points'])
  assert len(q_raw['critical_points']) > len(q_filt['critical_points'])
  assert any(('raw ECP topology' in w) for w in q_raw['warnings'])

  # All-electron molecule produces no ECP warnings
  s_o2 = pg.load(sample('O2.scf.h5'), use_settings=False)
  q_o2 = s_o2.qtaim(s_o2.grid(points=24), accuracy='Low', paths=False)
  assert q_o2['ecp_atoms'] == []
  assert q_o2['filtered_ecp_cps'] == 0
  assert q_o2['warnings'] == []


def test_qtaim_color_by_basin(tmp_path, can_render):
  from pegamoid.vtk_tools import vtk, numpy_support, make_image_contour_filter
  from pegamoid.render import _image_from_grid, _set_scalars
  from pegamoid.qtaim_vtk import (
    _CP_COLORS, _DENSITY_SURF_COLOR, _basin_seam_color,
    attractor_basin_color, build_attractor_color_table,
    _assemble_multibasin_triangles, _partition_isosurface_by_basins,
    _build_basin_colored_surface_polydatas,
  )

  # 1) Element & NNA color lookup matches vtkPeriodicTable
  pt = vtk.vtkPeriodicTable()
  centers_demo = [{'Z': 1}, {'Z': 6}, {'Z': 7}, {'Z': 8}, {'Z': 0}]
  cps_demo = [
    {'type': 'NCP', 'atom_idx': 0},
    {'type': 'NCP', 'atom_idx': 1},
    {'type': 'NCP', 'atom_idx': 2},
    {'type': 'NCP', 'atom_idx': 3},
    {'type': 'NCP', 'atom_idx': 4},
    {'type': 'NNA', 'atom_idx': None},
    {'type': 'BCP', 'atom_idx': None},
  ]
  cmap_demo = build_attractor_color_table(cps_demo, centers_demo)
  assert set(cmap_demo.keys()) == {0, 1, 2, 3, 4, 5}
  for idx, z_val in ((0, 1), (1, 6), (2, 7), (3, 8)):
    rgb_ref = [0.0, 0.0, 0.0]
    pt.GetDefaultRGBTuple(z_val, rgb_ref)
    assert np.allclose(cmap_demo[idx], rgb_ref, atol=1e-6)
  assert cmap_demo[4] == _DENSITY_SURF_COLOR
  assert cmap_demo[5] == _CP_COLORS['NNA']
  assert attractor_basin_color(None, centers_demo) == _DENSITY_SURF_COLOR
  # Seam color derives from surface color: darkened for light/medium hues (C/O/H), lightened for dark hues (N)
  c_seam = _basin_seam_color(cmap_demo[1])
  o_seam = _basin_seam_color(cmap_demo[3])
  n_seam = _basin_seam_color(cmap_demo[2])
  assert 0.20 < c_seam[0] < cmap_demo[1][0] and abs(c_seam[0] - c_seam[2]) < 1e-6
  assert o_seam[0] > 5.0 * o_seam[1] and o_seam[0] < cmap_demo[3][0]
  assert n_seam[0] > cmap_demo[2][0] and n_seam[2] > n_seam[0]

  # 2) Triple-junction triangle splitting emits 6 positively oriented sub-triangles & 3 seam edges
  V_t = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
  N_t = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
  F_t = np.array([[0, 1, 2]], dtype=np.int32)
  att_t = np.array([0, 1, 2], dtype=np.int32)
  emap_t = {(0, 1): 3, (1, 2): 4, (0, 2): 5}
  cu_t = np.array([0, 1, 0], dtype=np.int32)
  cv_t = np.array([1, 2, 2], dtype=np.int32)
  ts_t = np.array([0.4, 0.5, 0.6], dtype=np.float64)
  V_all, N_all, F_all, F_att, s_edges, s_pairs = _assemble_multibasin_triangles(
    V_t, N_t, F_t, att_t, emap_t, cut_u=cu_t, cut_v=cv_t, t_star=ts_t,
  )
  assert V_all.shape == (7, 3) and N_all.shape == (7, 3)
  assert F_all.shape == (6, 3) and list(np.sort(F_att)) == [0, 0, 1, 1, 2, 2]
  assert s_edges.shape == (3, 2) and s_pairs.shape == (3, 2)
  cross_z = np.cross(V_all[F_all[:, 1]] - V_all[F_all[:, 0]], V_all[F_all[:, 2]] - V_all[F_all[:, 0]])[:, 2]
  assert np.all(cross_z > 0.0)
  assert abs(0.5 * float(np.sum(cross_z)) - 0.5) < 1e-12

  def _extract_surf_pd(q_res, iso_val=0.05):
    vol = np.asarray(q_res._rho_3d, dtype=np.float64)
    img, tr = _image_from_grid(vol, q_res._grid)
    _set_scalars(img, vol.ravel(order='F'))
    cf = make_image_contour_filter()
    cf.SetInputData(img)
    cf.SetValue(0, iso_val)
    tpf = vtk.vtkTransformPolyDataFilter()
    tpf.SetTransform(tr)
    tpf.SetInputConnection(cf.GetOutputPort())
    nf = vtk.vtkPolyDataNormals()
    nf.SetInputConnection(tpf.GetOutputPort())
    nf.SplittingOff()
    nf.ComputePointNormalsOn()
    nf.Update()
    return nf.GetOutput()

  # 3) Homonuclear O2: both rough & exact partition produce 2 same-color O basins + O-O seam
  s_o2 = pg.load(sample('O2.scf.h5'), use_settings=False)
  q_o2 = s_o2.qtaim(s_o2.grid(points=24), accuracy='Low', paths=False)
  surf_o2 = _extract_surf_pd(q_o2, iso_val=0.05)
  cps_o2 = q_o2['raw']['cps']
  cmap_o2 = build_attractor_color_table(cps_o2, q_o2._centers)
  att_o2 = [i for i, cp in enumerate(cps_o2) if cp['type'] in ('NCP', 'NNA')]
  assert len(att_o2) == 2

  for rough_flag in (True, False):
    mesh_o2, va_o2 = _partition_isosurface_by_basins(
      surf_o2, q_o2._field, cps_o2,
      grid_att=q_o2['raw'].get('grid_att'), box_spec=q_o2._box_spec,
      rho_3d=q_o2._rho_3d, accuracy='Low', rough=rough_flag,
    )
    assert mesh_o2 is not None
    assert (va_o2 is None) if rough_flag else (va_o2.shape[0] == surf_o2.GetNumberOfPoints())
    assert set(int(x) for x in np.unique(mesh_o2[3])) == set(att_o2)
    pd_m, pd_r, pd_sm, pd_sr = _build_basin_colored_surface_polydatas(mesh_o2, cmap_o2, highlight_cp_idx=None)
    assert pd_m is not None and pd_m.GetNumberOfPolys() == mesh_o2[2].shape[0]
    assert pd_r is None and pd_sr is None
    assert pd_sm is not None and pd_sm.GetNumberOfLines() > 10
    assert pd_m.GetPointData().GetScalars().GetNumberOfComponents() == 3
    sm_sc = pd_sm.GetPointData().GetScalars()
    assert sm_sc is not None and sm_sc.GetNumberOfComponents() == 3
    sm_rgb = numpy_support.vtk_to_numpy(sm_sc)[0] / 255.0
    assert np.allclose(sm_rgb, _basin_seam_color(cmap_o2[att_o2[0]]), atol=0.02)

    # Highlighting basin 0 splits surface into 2 parts and keeps the O-O seam on pd_seam_main
    pd_in, pd_out, pd_sh, pd_so = _build_basin_colored_surface_polydatas(mesh_o2, cmap_o2, highlight_cp_idx=att_o2[0])
    assert pd_in is not None and pd_out is not None
    assert pd_in.GetNumberOfPolys() + pd_out.GetNumberOfPolys() == mesh_o2[2].shape[0]
    assert pd_sh is not None and pd_sh.GetNumberOfLines() == pd_sm.GetNumberOfLines()
    assert pd_so is None

    # Giving distinct colors suppresses all seam lines
    diff_cmap = {att_o2[0]: (1.0, 0.0, 0.0), att_o2[1]: (0.0, 0.0, 1.0)}
    _, _, pd_sm_diff, _ = _build_basin_colored_surface_polydatas(mesh_o2, diff_cmap, highlight_cp_idx=None)
    assert pd_sm_diff is None

  # 4) Multi-element uracil: seams emitted ONLY between same-color pairs (e.g. C-C), never heteronuclear pairs
  s_ur = pg.load(sample('uracil.rasscf.h5'), use_settings=False)
  s_ur.select('State', 1)
  q_ur = s_ur.qtaim(s_ur.grid(points=24), accuracy='Low', paths=False)
  surf_ur = _extract_surf_pd(q_ur, iso_val=0.05)
  cps_ur = q_ur['raw']['cps']
  cmap_ur = build_attractor_color_table(cps_ur, q_ur._centers)
  mesh_ur, _ = _partition_isosurface_by_basins(
    surf_ur, q_ur._field, cps_ur,
    grid_att=q_ur['raw'].get('grid_att'), box_spec=q_ur._box_spec,
    rho_3d=q_ur._rho_3d, accuracy='Low', rough=False,
  )
  assert mesh_ur is not None
  seam_pairs_ur = mesh_ur[5]
  z_by_cp = {
    i: int(q_ur._centers[cp['atom_idx']]['Z'])
    for i, cp in enumerate(cps_ur)
    if (cp['type'] == 'NCP') and (cp.get('atom_idx') is not None)
  }
  pair_elems = {(min(z_by_cp[a], z_by_cp[b]), max(z_by_cp[a], z_by_cp[b])) for a, b in seam_pairs_ur if (a in z_by_cp) and (b in z_by_cp)}
  assert (6, 6) in pair_elems  # C-C boundary exists
  assert (6, 7) in pair_elems or (6, 8) in pair_elems  # heteronuclear boundaries exist too
  _, _, pd_sm_ur, _ = _build_basin_colored_surface_polydatas(mesh_ur, cmap_ur, highlight_cp_idx=None)
  same_z_cnt = sum(1 for a, b in seam_pairs_ur if (a != b) and (z_by_cp.get(int(a)) == z_by_cp.get(int(b))))
  assert pd_sm_ur is not None and pd_sm_ur.GetNumberOfLines() == same_z_cnt < seam_pairs_ur.shape[0]

  # 5) Headless PNG renders: color_by_basin standalone and combined with highlight_basin + IAS sheets
  fn_plain = tmp_path / 'o2_plain.png'
  fn_color = tmp_path / 'o2_color.png'
  fn_hl_gold = tmp_path / 'o2_hl_gold.png'
  fn_hl_color = tmp_path / 'o2_hl_color.png'
  q_o2.render_png(str(fn_plain), cps=False, paths=False, basins=False, color_by_basin=False, size=(140, 100), use_settings=False)
  q_o2.render_png(str(fn_color), cps=False, paths=False, basins=False, color_by_basin=True, size=(140, 100), use_settings=False)
  q_o2.render_png(str(fn_hl_gold), cps=False, paths=False, basins=True, highlight_basin=1, color_by_basin=False, size=(140, 100), use_settings=False)
  q_o2.render_png(str(fn_hl_color), cps=False, paths=False, basins=True, highlight_basin=1, color_by_basin=True, size=(140, 100), use_settings=False)
  for p in (fn_plain, fn_color, fn_hl_gold, fn_hl_color):
    assert p.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
  assert fn_plain.read_bytes() != fn_color.read_bytes()
  assert fn_hl_gold.read_bytes() != fn_hl_color.read_bytes()


def test_points_representation_and_aoi_shader_fallback(tmp_path, can_render):
  from pegamoid.vtk_tools import (
    vtk, numpy_support, AOIShader, aoi_shader_supported, get_aoi_shader, sync_aoi_shader,
  )
  from pegamoid.render import (
    Appearance, make_lights, set_renderer_lights, make_sign_lut,
    make_surface_actor, attach_aoi_shader_mapper,
  )

  # 1) Version & interpolation gating logic
  for rep in (1, 2):
    for interp in (0, 1, 2):
      assert aoi_shader_supported(rep, interp, vtk_major=8) is True
      assert aoi_shader_supported(rep, interp, vtk_major=9) is True
  for interp in (0, 1, 2):
    assert aoi_shader_supported(0, interp, vtk_major=8) is False
  assert aoi_shader_supported(0, 0, vtk_major=9) is False
  assert aoi_shader_supported(0, 1, vtk_major=9) is True
  assert aoi_shader_supported(0, 2, vtk_major=9) is True
  assert aoi_shader_supported(0, None, vtk_major=9) is False
  assert aoi_shader_supported(None, 0, vtk_major=8) is True

  # 2) Actor construction, shared ShaderProperty reuse, and dynamic toggling
  sphere = vtk.vtkSphereSource()
  sphere.SetThetaResolution(16)
  sphere.SetPhiResolution(16)
  sphere.Update()
  lut = make_sign_lut((0.8, 0.4, 0.2), (0.6, 0.7, 0.8), (0.8, 0.9, 0.2))

  vtk_major = vtk.vtkVersion().GetVTKMajorVersion()
  app_flat = Appearance(representation=0, interpolation=0, size=3, molecule=4)
  act_flat = make_surface_actor(sphere.GetOutputPort(), app_flat, lut)
  sh_flat = get_aoi_shader(act_flat)
  assert isinstance(sh_flat, AOIShader)
  assert sh_flat.enabled is False

  app_smooth = Appearance(representation=0, interpolation=1, size=3, molecule=4)
  act_smooth = make_surface_actor(sphere.GetOutputPort(), app_smooth, lut)
  sh_smooth = get_aoi_shader(act_smooth)
  assert isinstance(sh_smooth, AOIShader)
  assert sh_smooth.enabled is (vtk_major >= 9)

  if hasattr(act_smooth, 'GetShaderProperty'):
    clone = vtk.vtkActor()
    attach_aoi_shader_mapper(clone, sphere.GetOutputPort(), app_smooth, lut, shader_property=sh_smooth)
    assert get_aoi_shader(clone) is sh_smooth

  # 3) Live offscreen toggle sequence produces zero VTK errors and non-empty frames
  class _Capture(vtk.vtkOutputWindow):
    def __init__(self):
      super().__init__()
      self.msgs = []
    def DisplayErrorText(self, txt):
      self.msgs.append(txt)
    def DisplayWarningText(self, txt):
      self.msgs.append(txt)
    def DisplayGenericWarningText(self, txt):
      self.msgs.append(txt)

  orig_win = vtk.vtkOutputWindow.GetInstance()
  cap = _Capture()
  vtk.vtkOutputWindow.SetInstance(cap)
  try:
    ren = vtk.vtkRenderer()
    ren.SetBackground(0, 0, 0)
    set_renderer_lights(ren, make_lights(app_smooth.lights))
    ren.AddActor(act_smooth)
    ren.ResetCamera()
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(120, 120)
    rw.AddRenderer(ren)
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()

    prop = act_smooth.GetProperty()
    frames = {}
    for label, rep, interp in (
      ('surf_smooth', 2, 1),
      ('pts_smooth', 0, 1),
      ('pts_flat', 0, 0),
      ('wire_flat', 1, 0),
      ('pts_smooth_2', 0, 1),
    ):
      cap.msgs.clear()
      prop.SetRepresentation(rep)
      prop.SetInterpolation(interp)
      sync_aoi_shader(act_smooth)
      assert sh_smooth.enabled is aoi_shader_supported(rep, interp)
      rw.Render()
      w2i.Modified()
      w2i.Update()
      arr = numpy_support.vtk_to_numpy(w2i.GetOutput().GetPointData().GetScalars()).copy()
      assert cap.msgs == [], f'VTK messages in {label}: {cap.msgs}'
      assert int(np.count_nonzero(arr.sum(axis=1))) > 100
      frames[label] = arr
    assert np.array_equal(frames['pts_smooth'], frames['pts_smooth_2'])
    if (vtk_major >= 9):
      assert not np.array_equal(frames['pts_smooth'], frames['pts_flat'])
  finally:
    vtk.vtkOutputWindow.SetInstance(orig_win)

  # 4) End-to-end headless PNG renders for Points+Smooth, Points+Flat, and Surface+Smooth
  s = pg.load(sample('O2.scf.h5'), use_settings=False)
  vol = s.orbital(8)
  fn_surf = tmp_path / 'o2_surf.png'
  fn_ps = tmp_path / 'o2_pts_smooth.png'
  fn_pf = tmp_path / 'o2_pts_flat.png'
  vol.render_png(str(fn_surf), appearance=Appearance(representation=2, interpolation=1, size=1, molecule=4), size=(160, 120), panel=False)
  vol.render_png(str(fn_ps), appearance=app_smooth, size=(160, 120), panel=False)
  vol.render_png(str(fn_pf), appearance=app_flat, size=(160, 120), panel=False)
  for p in (fn_surf, fn_ps, fn_pf):
    assert p.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
  assert fn_surf.read_bytes() != fn_ps.read_bytes()
  assert fn_surf.read_bytes() != fn_pf.read_bytes()
  if (vtk_major >= 9):
    assert fn_ps.read_bytes() != fn_pf.read_bytes()


def test_volume_representation_and_sigmoid(tmp_path, uracil, can_render):
  from pegamoid.vtk_tools import (
    REP_SURFACE, REP_VOLUME, VOL_INTERP_LINEAR, VOL_INTERP_CUBIC, VOL_INTERP_NONE,
    aoi_shader_supported,
  )
  from pegamoid.render import Appearance, VOLUME_PRESETS, evaluate_sigmoid_opacity

  # 1) Sigmoid opacity curve properties
  assert aoi_shader_supported(REP_VOLUME, 0) is False
  assert aoi_shader_supported(REP_VOLUME, 1) is False
  for fuzz in (0.0, 0.3, 0.6, 1.0):
    mid = evaluate_sigmoid_opacity(np.array([0.05]), 0.05, fuzz, 0.8)[0]
    assert np.isclose(mid, 0.4, atol=1e-9)
    assert np.all(evaluate_sigmoid_opacity(np.array([0.0, 1e-12]), 0.05, fuzz, 0.8) == 0.0)
    curve = evaluate_sigmoid_opacity(np.geomspace(1e-4, 1.0, 200), 0.05, fuzz, 0.8)
    assert np.all(np.diff(curve) >= -1e-12)
  assert (
    evaluate_sigmoid_opacity(np.array([0.035]), 0.05, 0.8, 1.0)[0]
    > evaluate_sigmoid_opacity(np.array([0.035]), 0.05, 0.0, 1.0)[0]
  )

  # 2) Appearance volume helpers & presets
  app_v = Appearance(representation=REP_VOLUME)
  assert app_v.is_volume_mode
  assert app_v.surface_representation == REP_SURFACE
  for k, v in VOLUME_PRESETS['shaded'].items():
    assert getattr(app_v, k) == v
  app_c = app_v.copy()
  app_c.set_volume_preset('cloud')
  assert app_c.vol_diffuse == 0.0 and app_c.vol_specular == 0.0

  if not can_render:
    pytest.skip('No usable OpenGL context available for offscreen rendering')

  g = uracil.grid(points=20)
  mo = uracil.orbital(29, g)
  p_surf = tmp_path / 'ur_surf.png'
  p_vol = tmp_path / 'ur_vol.png'
  p_fuzzy = tmp_path / 'ur_vol_fuzzy.png'
  p_cloud = tmp_path / 'ur_vol_cloud.png'
  p_cubic = tmp_path / 'ur_vol_cubic.png'
  p_none = tmp_path / 'ur_vol_none.png'

  mo.render_png(str(p_surf), appearance=Appearance(representation=REP_SURFACE), transparent=True, size=(160, 120), use_settings=False)
  mo.render_png(str(p_vol), appearance=app_v, transparent=True, size=(160, 120), use_settings=False)
  mo.render_png(str(p_fuzzy), appearance=app_v.copy(vol_fuzziness=0.85, vol_transparency=0.65), transparent=True, size=(160, 120), use_settings=False)
  mo.render_png(str(p_cloud), appearance=app_c, transparent=True, size=(160, 120), use_settings=False)
  mo.render_png(str(p_cubic), appearance=app_v.copy(vol_interpolation=VOL_INTERP_CUBIC), transparent=True, size=(160, 120), use_settings=False)
  mo.render_png(str(p_none), appearance=app_v.copy(vol_interpolation=VOL_INTERP_NONE), transparent=True, size=(160, 120), use_settings=False)

  for p in (p_surf, p_vol, p_fuzzy, p_cloud, p_cubic, p_none):
    w, h, ch, _ = _read_png_dims_and_channels(p)
    assert (w, h, ch) == (160, 120, 4)
  assert p_vol.read_bytes() != p_surf.read_bytes()
  assert p_vol.read_bytes() != p_fuzzy.read_bytes()
  assert p_vol.read_bytes() != p_cloud.read_bytes()
  assert p_vol.read_bytes() != p_none.read_bytes()

  # 3) ESP-colored density volume & offscreen Mosaic volume
  p_dens = tmp_path / 'ur_vol_dens.png'
  p_esp = tmp_path / 'ur_vol_esp.png'
  dens = uracil.density(g)
  dens.render_png(str(p_dens), isovalue=0.005, appearance=app_v, transparent=True, size=(160, 120), use_settings=False)
  dens.render_png(str(p_esp), isovalue=0.005, color_by=uracil.esp(g), appearance=app_v, transparent=True, size=(160, 120), use_settings=False)
  assert p_dens.read_bytes() != p_esp.read_bytes()

  p_mos = tmp_path / 'ur_vol_mosaic.png'
  uracil.render_mosaic(str(p_mos), orbitals=[28, 29], grid=g, columns=2, tile_size=96,
                       appearance=app_v, transparent=True, panel=True, use_settings=False)
  assert _read_png_dims_and_channels(p_mos)[:3] == (2 * 96, 96, 4)

  # 4) Complex SO orbital phase volume
  s_bio = pg.load(sample('BiO.rassi.h5'), use_settings=False).select('State (SO)', 1)
  p_bio = tmp_path / 'bio_vol.png'
  s_bio.orbital(45, s_bio.grid(points=16)).render_png(str(p_bio), appearance=app_v, transparent=True, size=(140, 120), use_settings=False)
  assert _read_png_dims_and_channels(p_bio)[:3] == (140, 120, 4)

  # 5) Periodic supercell volume tiling (seamless single-volume supercell)
  from pegamoid.render import tile_periodic_dimensions, tile_periodic_array
  arr3 = np.arange(5 * 4 * 3, dtype=np.float64).reshape((5, 4, 3), order='F')
  arr3[4, :, :] = arr3[0, :, :]
  arr3[:, 3, :] = arr3[:, 0, :]
  arr3[:, :, 2] = arr3[:, :, 0]
  ti = tile_periodic_dimensions((5, 4, 3), (2, 2, 1), (True, True, True), (4, 3, 2))
  assert ti == ((9, 7, 3), (4, 3, 3), (2, 2, 1))
  tiled3 = tile_periodic_array(arr3.ravel(order='F'), (5, 4, 3), *ti).reshape(ti[0], order='F')
  assert np.array_equal(tiled3[0:4, 0:3, :], arr3[0:4, 0:3, :])
  assert np.array_equal(tiled3[4:8, 0:3, :], arr3[0:4, 0:3, :])
  assert np.array_equal(tiled3[8, 0:3, :], arr3[0, 0:3, :])
  assert np.array_equal(tiled3[0:4, 3:6, :], arr3[0:4, 0:3, :])
  assert tile_periodic_dimensions((5, 4, 3), (2, 1, 1), (True, True, True), (4, 3, 2), max_axis=8) is None

  s_urea = pg.load(sample('urea.xsf'), use_settings=False)
  p_urea = tmp_path / 'urea_211_vol.png'
  s_urea.orbital(1).render_png(str(p_urea), isovalue=0.05, cells=(2, 1, 1), appearance=app_v, transparent=True, size=(160, 120), use_settings=False)
  assert _read_png_dims_and_channels(p_urea)[:3] == (160, 120, 4)

  # 6) Volume lighting shader: one-sided + sign-oriented + transform-invariant + ambient
  import math
  from pegamoid.vtk_tools import vtk, numpy_support
  from pegamoid.render import VolumePipeline, make_lights, set_renderer_lights, DEFAULT_LIGHTS
  if hasattr(vtk.vtkVolume(), 'GetShaderProperty'):
    n_g = 28
    sp_g = 6.0 / (n_g - 1)
    c0 = (n_g - 1) * 0.5
    ii, jj, kk = np.meshgrid(np.arange(n_g), np.arange(n_g), np.arange(n_g), indexing='ij')
    app_m = pg.Appearance(
      representation=REP_VOLUME, vol_ambient=0.0, vol_diffuse=1.0, vol_specular=0.0,
      vol_grad_opacity=0.0, vol_fuzziness=0.05, vol_transparency=0.0, vol_unit_dist=0.15,
    )
    t45 = math.radians(45.0)
    r45 = np.array([[math.cos(t45), -math.sin(t45), 0.0], [math.sin(t45), math.cos(t45), 0.0], [0.0, 0.0, 1.0]])
    hex_m = np.array([[-0.5, -0.5, 0.0], [-math.sqrt(3.0) * 0.5, math.sqrt(3.0) * 0.5, 0.0], [0.0, 0.0, -1.0]])
    for sign_f, mat3 in ((+1.0, np.eye(3)), (-1.0, r45), (-1.0, hex_m)):
      A = mat3 * sp_g
      M = np.eye(4)
      M[:3, :3] = A
      M[:3, 3] = -A @ np.array([c0, c0, c0])
      pts = np.einsum('ab,bijk->aijk', A, np.array([ii - c0, jj - c0, kk - c0]))
      vals = sign_f * np.exp(-(pts[0] ** 2 + pts[1] ** 2 + pts[2] ** 2) / 0.8)
      im = vtk.vtkImageData()
      im.SetDimensions(n_g, n_g, n_g)
      im.SetOrigin(0.0, 0.0, 0.0)
      im.SetSpacing(1.0, 1.0, 1.0)
      im.GetPointData().SetScalars(
        numpy_support.numpy_to_vtk(np.ascontiguousarray(vals.ravel(order='F'), dtype=np.float32), deep=True)
      )
      tr = vtk.vtkTransform()
      tr.SetMatrix(M.flatten().tolist())
      ren = vtk.vtkRenderer()
      ren.SetBackground(0.0, 0.0, 0.0)
      set_renderer_lights(ren, make_lights([([-1.0, 0.0, 0.0], 1.0)]))
      vp = VolumePipeline(tr)
      vp.sync(im, tr, app_m, isovalue=0.2, opacity=1.0, signed=True)
      ren.AddViewProp(vp.actor)
      rw = vtk.vtkRenderWindow()
      rw.SetOffScreenRendering(1)
      rw.SetSize(96, 96)
      rw.AddRenderer(ren)
      ren.ResetCamera()
      rw.Render()
      w2i = vtk.vtkWindowToImageFilter()
      w2i.SetInput(rw)
      w2i.Update()
      arr = numpy_support.vtk_to_numpy(w2i.GetOutput().GetPointData().GetScalars()).reshape(96, 96, 3).astype(float)
      assert arr[:, :48].mean() > 0.5
      assert arr[:, 48:].mean() < 0.05
      rw.Finalize()

    # Multi-light ambient actually lights shadows
    vals_p = np.exp(-(((ii - c0) * sp_g) ** 2 + ((jj - c0) * sp_g) ** 2 + ((kk - c0) * sp_g) ** 2) / 0.8)
    im_a = vtk.vtkImageData()
    im_a.SetDimensions(n_g, n_g, n_g)
    im_a.SetOrigin(-3.0, -3.0, -3.0)
    im_a.SetSpacing(sp_g, sp_g, sp_g)
    im_a.GetPointData().SetScalars(
      numpy_support.numpy_to_vtk(np.ascontiguousarray(vals_p.ravel(order='F'), dtype=np.float32), deep=True)
    )
    ren_a = vtk.vtkRenderer()
    ren_a.SetBackground(0.0, 0.0, 0.0)
    set_renderer_lights(ren_a, make_lights(DEFAULT_LIGHTS))
    vp_a = VolumePipeline()
    vp_a.sync(im_a, None, app_m.copy(vol_ambient=0.5, vol_diffuse=0.001), isovalue=0.2, opacity=1.0, signed=True)
    ren_a.AddViewProp(vp_a.actor)
    rw_a = vtk.vtkRenderWindow()
    rw_a.SetOffScreenRendering(1)
    rw_a.SetSize(80, 80)
    rw_a.AddRenderer(ren_a)
    ren_a.ResetCamera()
    rw_a.Render()
    w2i_a = vtk.vtkWindowToImageFilter()
    w2i_a.SetInput(rw_a)
    w2i_a.Update()
    arr_a = numpy_support.vtk_to_numpy(w2i_a.GetOutput().GetPointData().GetScalars()).reshape(80, 80, 3).astype(float)
    assert arr_a.max() > 80.0
    rw_a.Finalize()

  # 7) Resolution-invariant volume optical density & gradient opacity across
  #    spacing-in-image vs spacing-in-UserTransform
  from pegamoid.render import volume_world_scales
  tr_half = vtk.vtkTransform()
  tr_half.Scale(0.25, 0.25, 0.25)
  k_s, h_s = volume_world_scales((1.0, 1.0, 1.0), tr_half)
  assert abs(k_s - 0.25) < 1e-9 and abs(h_s - 0.25) < 1e-9
  k_i, h_i = volume_world_scales((0.25, 0.25, 0.25), None)
  assert abs(k_i - 1.0) < 1e-9 and abs(h_i - 0.25) < 1e-9

  app_inv = pg.Appearance(
    representation=REP_VOLUME, vol_ambient=0.2, vol_diffuse=0.8, vol_specular=0.0,
    vol_transparency=0.2, vol_fuzziness=0.3, vol_grad_opacity=0.25, vol_unit_dist=1.0,
  )
  res_means = []
  for use_tr in (False, True):
    for n_res in (20, 40):
      h_res = 6.0 / (n_res - 1)
      xs_r = np.linspace(-3.0, 3.0, n_res)
      xr, yr, zr = np.meshgrid(xs_r, xs_r, xs_r, indexing='ij')
      vr = np.exp(-(xr ** 2 + yr ** 2 + zr ** 2) / 0.8)
      im_r = vtk.vtkImageData()
      im_r.SetDimensions(n_res, n_res, n_res)
      if use_tr:
        im_r.SetOrigin(0.0, 0.0, 0.0)
        im_r.SetSpacing(1.0, 1.0, 1.0)
        tr_r = vtk.vtkTransform()
        mat_r = np.eye(4)
        mat_r[0, 0] = mat_r[1, 1] = mat_r[2, 2] = h_res
        mat_r[0, 3] = mat_r[1, 3] = mat_r[2, 3] = -3.0
        tr_r.SetMatrix(mat_r.flatten().tolist())
      else:
        im_r.SetOrigin(-3.0, -3.0, -3.0)
        im_r.SetSpacing(h_res, h_res, h_res)
        tr_r = None
      im_r.GetPointData().SetScalars(
        numpy_support.numpy_to_vtk(np.ascontiguousarray(vr.ravel(order='F'), dtype=np.float32), deep=True)
      )
      ren_r = vtk.vtkRenderer()
      ren_r.SetBackground(0.0, 0.0, 0.0)
      set_renderer_lights(ren_r, make_lights(DEFAULT_LIGHTS))
      vp_r = VolumePipeline(tr_r)
      vp_r.sync(im_r, tr_r, app_inv, isovalue=0.2, opacity=1.0, signed=False)
      ren_r.AddViewProp(vp_r.actor)
      rw_r = vtk.vtkRenderWindow()
      rw_r.SetOffScreenRendering(1)
      rw_r.SetSize(96, 96)
      rw_r.AddRenderer(ren_r)
      ren_r.ResetCamera()
      rw_r.Render()
      w2i_r = vtk.vtkWindowToImageFilter()
      w2i_r.SetInput(rw_r)
      w2i_r.Update()
      arr_r = numpy_support.vtk_to_numpy(w2i_r.GetOutput().GetPointData().GetScalars()).reshape(96, 96, 3).astype(float)
      res_means.append(arr_r.mean())
      rw_r.Finalize()
  assert max(res_means) - min(res_means) < 0.25

  # 8) High-dynamic-range electron density down to tiny isovalues (no 1D LUT stall
  #    or VTK EstimateMinNumberOfSamples int32 overflow/shrinkage)
  from pegamoid.render import filter_safe_tf_nodes
  sx, sy = filter_safe_tf_nodes([1e-6, 1.1e-6, 1.2e-6, 0.5, 50.0], [0.0, 0.5, 1.0, 1.0, 1.0], 0.01)
  assert len(sx) >= 2 and all((sx[k + 1] - sx[k]) >= 0.01 - 1e-12 for k in range(len(sx) - 1))

  if hasattr(vtk.vtkVolume(), 'GetShaderProperty'):
    app_solid = pg.Appearance(representation=REP_VOLUME)
    app_solid.set_volume_preset('solid')
    prev_px = 0
    for iso_d in (0.01, 0.002, 5e-4, 5e-5, 1e-5):
      p_d = tmp_path / ('ur_dens_{0:.0e}.png'.format(iso_d))
      dens.render_png(str(p_d), isovalue=iso_d, appearance=app_solid, transparent=True, size=(140, 120), use_settings=False)
      rdr = vtk.vtkPNGReader()
      rdr.SetFileName(str(p_d))
      rdr.Update()
      arr_d = numpy_support.vtk_to_numpy(rdr.GetOutput().GetPointData().GetScalars()).reshape(120, 140, 4)
      cur_px = int((arr_d[:, :, 3] > 20).sum())
      assert cur_px > prev_px
      prev_px = cur_px


def test_refraction_and_blur(tmp_path, uracil, can_render):
  from pegamoid.vtk_tools import (
    vtk, numpy_support, REP_POINTS, REP_WIREFRAME, REP_SURFACE, REP_VOLUME,
    SceneBackgroundCapture,
  )
  from pegamoid.render import Appearance, VOLUME_PRESETS

  # 1) Appearance defaults and preset values
  app0 = Appearance()
  assert app0.refraction == 0.0 and app0.blur == 0.0
  assert VOLUME_PRESETS['shaded']['refraction'] == 0.0 and VOLUME_PRESETS['shaded']['blur'] == 0.0
  assert VOLUME_PRESETS['solid']['refraction'] == 0.0 and VOLUME_PRESETS['solid']['blur'] == 0.0
  assert VOLUME_PRESETS['soft']['refraction'] > 0.0 and VOLUME_PRESETS['soft']['blur'] > 0.0
  assert VOLUME_PRESETS['cloud']['blur'] > 0.0

  if (not can_render) or (not SceneBackgroundCapture.supported()):
    pytest.skip('No usable VTK 9 OpenGL context available for refraction/blur rendering')

  uracil.select('State', 0)
  g = uracil.grid(points=24)
  mo = uracil.orbital(29, g)

  def _load_rgba(path, w, h, ch):
    rdr = vtk.vtkPNGReader()
    rdr.SetFileName(str(path))
    rdr.Update()
    return numpy_support.vtk_to_numpy(rdr.GetOutput().GetPointData().GetScalars()).reshape(h, w, ch)

  # 2) Surface: translucent refraction & blur (opaque + transparent PNG), semi-opaque, opaque no-op, wireframe/points no-op
  app_s0 = Appearance(
    representation=REP_SURFACE, ambient=0.1, diffuse=0.9, specular=0.7, power=50.0,
    transparency=0.75, fresnel=1.5, refraction=0.0, blur=0.0,
  )
  p_s0 = tmp_path / 'surf_plain.png'
  p_sr = tmp_path / 'surf_refract.png'
  p_sb = tmp_path / 'surf_blur.png'
  p_st = tmp_path / 'surf_trans.png'
  mo.render_png(str(p_s0), appearance=app_s0, rotate=(20, 25), size=(160, 120), use_settings=False)
  mo.render_png(str(p_sr), appearance=app_s0.copy(refraction=0.8), rotate=(20, 25), size=(160, 120), use_settings=False)
  mo.render_png(str(p_sb), appearance=app_s0.copy(blur=0.8), rotate=(20, 25), size=(160, 120), use_settings=False)
  mo.render_png(str(p_st), appearance=app_s0.copy(refraction=0.7, blur=0.6), rotate=(20, 25), transparent=True, size=(160, 120), use_settings=False)

  a_s0 = _load_rgba(p_s0, 160, 120, 3)
  a_sr = _load_rgba(p_sr, 160, 120, 3)
  a_sb = _load_rgba(p_sb, 160, 120, 3)
  a_st = _load_rgba(p_st, 160, 120, 4)
  assert np.abs(a_sr.astype(int) - a_s0.astype(int)).mean() > 0.2
  assert np.abs(a_sb.astype(int) - a_s0.astype(int)).mean() > 0.2
  assert a_st[2, 2, 3] == 0 and a_st[:, :, 3].max() == 255
  assert int(((a_st[:, :, 3] > 20) & (a_st[:, :, 3] < 235)).sum()) > 100

  # Semi-opaque surface (transparency=0, opacity=0.5) refracts; fully opaque does not change
  p_mo0 = tmp_path / 'surf_op50_0.png'
  p_mor = tmp_path / 'surf_op50_r.png'
  mo.render_png(str(p_mo0), opacity=0.5, appearance=Appearance(representation=REP_SURFACE, transparency=0.0), rotate=(20, 25), size=(160, 120), use_settings=False)
  mo.render_png(str(p_mor), opacity=0.5, appearance=Appearance(representation=REP_SURFACE, transparency=0.0, refraction=0.8), rotate=(20, 25), size=(160, 120), use_settings=False)
  assert p_mo0.read_bytes() != p_mor.read_bytes()

  p_op0 = tmp_path / 'surf_op100_0.png'
  p_opr = tmp_path / 'surf_op100_r.png'
  mo.render_png(str(p_op0), opacity=1.0, appearance=Appearance(representation=REP_SURFACE, transparency=0.0), rotate=(20, 25), size=(160, 120), use_settings=False)
  mo.render_png(str(p_opr), opacity=1.0, appearance=Appearance(representation=REP_SURFACE, transparency=0.0, refraction=0.8, blur=0.8), rotate=(20, 25), size=(160, 120), use_settings=False)
  assert p_op0.read_bytes() == p_opr.read_bytes()

  for rep_skip in (REP_WIREFRAME, REP_POINTS):
    p_sk = tmp_path / ('rep_{0}.png'.format(rep_skip))
    mo.render_png(str(p_sk), appearance=Appearance(representation=rep_skip, refraction=0.8, blur=0.8), size=(120, 100), use_settings=False)
    assert _read_png_dims_and_channels(p_sk)[:3] == (120, 100, 3)

  # 3) Volume: shaded, unshaded cloud, ESP RGBA, and transparent PNG
  app_v0 = Appearance(representation=REP_VOLUME)
  app_v0.set_volume_preset('soft')
  app_v_off = app_v0.copy(refraction=0.0, blur=0.0)
  app_v_cloud = Appearance(representation=REP_VOLUME)
  app_v_cloud.set_volume_preset('cloud')

  p_v0 = tmp_path / 'vol_plain.png'
  p_vr = tmp_path / 'vol_refract.png'
  p_vb = tmp_path / 'vol_blur.png'
  p_vc = tmp_path / 'vol_cloud.png'
  p_vt = tmp_path / 'vol_trans.png'
  p_ve = tmp_path / 'vol_esp.png'
  mo.render_png(str(p_v0), appearance=app_v_off, rotate=(20, 25), size=(160, 120), use_settings=False)
  mo.render_png(str(p_vr), appearance=app_v_off.copy(refraction=0.8), rotate=(20, 25), size=(160, 120), use_settings=False)
  mo.render_png(str(p_vb), appearance=app_v_off.copy(blur=0.8), rotate=(20, 25), size=(160, 120), use_settings=False)
  mo.render_png(str(p_vc), appearance=app_v_cloud, rotate=(20, 25), size=(160, 120), use_settings=False)
  mo.render_png(str(p_vt), appearance=app_v_off.copy(refraction=0.7, blur=0.6), rotate=(20, 25), transparent=True, size=(160, 120), use_settings=False)
  uracil.density(g).render_png(
    str(p_ve), isovalue=0.005, color_by=uracil.esp(g),
    appearance=app_v_off.copy(vol_transparency=0.55, refraction=0.6, blur=0.5),
    rotate=(20, 25), transparent=True, size=(160, 120), use_settings=False,
  )

  a_v0 = _load_rgba(p_v0, 160, 120, 3)
  a_vr = _load_rgba(p_vr, 160, 120, 3)
  a_vb = _load_rgba(p_vb, 160, 120, 3)
  a_vt = _load_rgba(p_vt, 160, 120, 4)
  a_ve = _load_rgba(p_ve, 160, 120, 4)
  diff_vr = np.abs(a_vr.astype(int) - a_v0.astype(int))
  diff_vb = np.abs(a_vb.astype(int) - a_v0.astype(int))
  assert diff_vr.mean() > 0.05 and diff_vr.max() > 20
  assert diff_vb.mean() > 0.05 and diff_vb.max() > 20
  assert _read_png_dims_and_channels(p_vc)[:3] == (160, 120, 3)
  assert a_vt[2, 2, 3] == 0 and a_vt[:, :, 3].max() == 255
  assert int(((a_vt[:, :, 3] > 20) & (a_vt[:, :, 3] < 235)).sum()) > 100
  assert a_ve[2, 2, 3] == 0 and a_ve[:, :, 3].max() == 255

  # Edge-on view: touching/foreground red oxygen balls must not be ghosted into green background
  p_e0 = tmp_path / 'vol_edge_plain.png'
  p_eb = tmp_path / 'vol_edge_blur.png'
  mo.render_png(str(p_e0), appearance=app_v_off, rotate=(65, 75), size=(240, 180), use_settings=False)
  mo.render_png(str(p_eb), appearance=app_v_off.copy(refraction=0.8, blur=0.9), rotate=(65, 75), size=(240, 180), use_settings=False)
  a_e0 = _load_rgba(p_e0, 240, 180, 3).astype(int)
  a_eb = _load_rgba(p_eb, 240, 180, 3).astype(int)
  red_o = (a_e0[:, :, 0] > 170) & (a_e0[:, :, 1] < 90) & (a_e0[:, :, 2] < 60)
  assert red_o.sum() >= 15
  assert float(np.mean(a_eb[red_o, 0] - a_eb[red_o, 1])) > 100.0

  # Side-on active pi orbital with high refraction, no blur, and contrasting background:
  # Volume ray continuation and physical depth-scaled refraction prevent bright background bleeding onto atoms
  bg_mag = dict(background_by_type=False, background_colors={'?': (1.0, 0.0, 1.0)})
  p_mol = tmp_path / 'side_mol.png'
  p_vs0 = tmp_path / 'side_vsoft_r0.png'
  p_vs1 = tmp_path / 'side_vsoft_r1.png'
  p_sg0 = tmp_path / 'side_sghost_r0.png'
  p_sg1 = tmp_path / 'side_sghost_r1.png'
  app_sg = Appearance(
    representation=REP_SURFACE, ambient=1.0, diffuse=0.5, dpower=1.0, specular=0.1,
    power=1.0, transparency=1.0, fresnel=0.05, shift=0.0, refraction=0.0, blur=0.0, **bg_mag,
  )
  mo.render_png(str(p_mol), isovalue=100.0, appearance=app_sg, rotate=(90, 0), zoom=2.0, size=(240, 200), use_settings=False)
  mo.render_png(str(p_vs0), appearance=app_v_off.copy(**bg_mag), rotate=(90, 0), zoom=2.0, size=(240, 200), use_settings=False)
  mo.render_png(str(p_vs1), appearance=app_v_off.copy(refraction=1.0, blur=0.0, **bg_mag), rotate=(90, 0), zoom=2.0, size=(240, 200), use_settings=False)
  mo.render_png(str(p_sg0), appearance=app_sg, rotate=(90, 0), zoom=2.0, size=(240, 200), use_settings=False)
  mo.render_png(str(p_sg1), appearance=app_sg.copy(refraction=1.0, blur=0.0), rotate=(90, 0), zoom=2.0, size=(240, 200), use_settings=False)

  am = _load_rgba(p_mol, 240, 200, 3)
  atom_px = ~((am[:, :, 0] > 250) & (am[:, :, 1] < 5) & (am[:, :, 2] > 250))
  assert atom_px.sum() > 1000
  a_vs0 = _load_rgba(p_vs0, 240, 200, 3).astype(float)
  a_vs1 = _load_rgba(p_vs1, 240, 200, 3).astype(float)
  m_vs0 = 0.5 * (a_vs0[:, :, 0] + a_vs0[:, :, 2]) - a_vs0[:, :, 1]
  m_vs1 = 0.5 * (a_vs1[:, :, 0] + a_vs1[:, :, 2]) - a_vs1[:, :, 1]
  neon_vol = ((m_vs1 > 140.0) & (m_vs0 < 80.0))[atom_px].mean()
  assert neon_vol < 0.01

  a_sg0 = _load_rgba(p_sg0, 240, 200, 3).astype(float)
  a_sg1 = _load_rgba(p_sg1, 240, 200, 3).astype(float)
  m_sg0 = 0.5 * (a_sg0[:, :, 0] + a_sg0[:, :, 2]) - a_sg0[:, :, 1]
  m_sg1 = 0.5 * (a_sg1[:, :, 0] + a_sg1[:, :, 2]) - a_sg1[:, :, 1]
  # Majority of atoms remain intact rather than being erased into background
  assert ((m_sg1 - m_sg0)[atom_px] > 40.0).mean() < 0.25

  # Orthographic refraction in both Surface and Volume renders cleanly and differs from plain
  p_so0 = tmp_path / 'ortho_surf_r0.png'
  p_so1 = tmp_path / 'ortho_surf_r1.png'
  p_vo0 = tmp_path / 'ortho_vol_r0.png'
  p_vo1 = tmp_path / 'ortho_vol_r1.png'
  mo.render_png(str(p_so0), appearance=app_s0.copy(orthographic=True), rotate=(35, 35), size=(160, 120), use_settings=False)
  mo.render_png(str(p_so1), appearance=app_s0.copy(orthographic=True, refraction=0.8), rotate=(35, 35), size=(160, 120), use_settings=False)
  mo.render_png(str(p_vo0), appearance=app_v_off.copy(orthographic=True), rotate=(35, 35), size=(160, 120), use_settings=False)
  mo.render_png(str(p_vo1), appearance=app_v_off.copy(orthographic=True, refraction=0.8), rotate=(35, 35), size=(160, 120), use_settings=False)
  assert np.abs(_load_rgba(p_so1, 160, 120, 3).astype(int) - _load_rgba(p_so0, 160, 120, 3).astype(int)).mean() > 0.1
  d_vo = np.abs(_load_rgba(p_vo1, 160, 120, 3).astype(int) - _load_rgba(p_vo0, 160, 120, 3).astype(int))
  assert d_vo.mean() > 0.05 and d_vo.max() > 20



