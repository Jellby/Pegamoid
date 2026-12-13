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
