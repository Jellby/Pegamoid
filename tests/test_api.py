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
