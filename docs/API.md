# Pegamoid Python API

The `pegamoid.api` module gives access to Pegamoid's file readers, orbital and
density evaluation, analysis functions, file writers and image rendering from
Python scripts, without the graphical interface. It does not need Qt (Qt is
only used, if installed, to *read* the appearance and computation settings
saved by the GUI; they are never modified).

The same operations are available on the command line with `pegamoid --cube`,
`pegamoid --png`, `pegamoid --mosaic`, `pegamoid --qtaim-csv`,
`pegamoid --omega`, `pegamoid --omega-csv`, `pegamoid --omega-png`,
`pegamoid --list` and `pegamoid --info` (see `pegamoid --help`).

```python
import pegamoid.api as pg

s = pg.load('samples/uracil.rasscf.h5')    # Session
s.select(set='State', root=1)              # as the GUI selectors
grid = s.grid(points=60)                   # GridSpec (GUI default box)
v = s.orbital('homo', grid)                # Volume
v.write_cube('homo.cube')
v.render_png('homo.png', isovalue=0.05, size=(1200, 900))
```

All lengths are in bohr and all values in atomic units.

## Loading files

`pg.load(*paths, pair='auto', use_settings=True)` → `Session`

Accepts the same 1–3 file combinations as the GUI:

- a single file in any supported format (OpenMolcas HDF5, InpOrb overlays need
  a basis, Molden, PySCF `.chk`, Gaussian fchk, WFN/WFX, ORCA JSON, TREXIO,
  cube, grid, Luscus, XSF, VASP);
- a basis file plus an orbital overlay, e.g. `pg.load('x.rasscf.h5', 'x.RasOrb')`;
- a real/imaginary pair, e.g. `pg.load('x.Re.molden', 'x.Im.molden')`;
- a basis file plus a real/imaginary InpOrb pair.

With `pair='auto'` a companion file (`*.Re` ↔ `*.Im`, `*.R` ↔ `*.I`, …) is
used automatically when it exists; `pair='never'` loads only the given file.

`use_settings=False` ignores the GUI settings (default grid points, colors,
compute backend…).

## Sessions: selecting what to compute

A `Session` holds the loaded data (`s.data`, an `Orbitals` or `Grid` object)
and the current selection, with the same meaning as the GUI selectors.

| Attribute / method | Description |
| :--- | :--- |
| `s.source` | Source file name(s) |
| `s.info()` | Structured `FileInfo` summary (`title`, `sections`, `states`, `to_dict()`, `to_text()`, `to_html()`) of file provenance, system/formula, basis set, symmetry, wavefunction/states, or volumetric grid |
| `s.is_grid`, `s.is_periodic` | Whether the data are precomputed volumes (and periodic) |
| `s.centers` | Atoms: list of dicts with `name`, `Z`, `xyz` (bohr), … |
| `s.sets` | Available orbital sets (GUI "Set" selector): `'State'`, `'Spin'`, `'Difference'`, `'Transition'`, `'State (SO)'`, `'WFA'`, `'AO'`, … |
| `s.roots(set=None)` | `(key, label)` choices for an orbital set: integers for states, `(i, j)` pairs for differences/transitions |
| `s.select(set=None, root=None, spin=None)` | Change the selection (returns the session); unspecified values keep the current choice when valid |
| `s.set`, `s.root`, `s.spin` | Current selection |
| `s.spins` | Available spin choices: `'alpha'`, `'beta'` (or `'hole'`, `'particle'` for transitions) |
| `s.orbitals` | List of `OrbitalInfo(index, label, sym, sym_index, energy, occupation, type, is_complex)` for the visible orbitals |
| `s.homo(offset=0)`, `s.lumo(offset=0)` | Frontier orbital indices (for natural orbitals, by occupation) |
| `s.resolve_orbital(spec)` | Index from `23`, `'homo'`, `'homo-1'`, `'lumo+2'`, … |
| `s.mosaic_orbitals(subset=None, max_orbitals=24, sorted=False, paired=None)` | 1-based orbital indices for a mosaic (`subset`: `None`/`'auto'`, `'all'`, `'active'`, `'occupied'`, `'frontier'`, `'25-30'`, or a sequence of specs / `OrbitalInfo`) |
| `s.orbital_composition(index=None)` | `OrbitalComposition(index, summary, by_atom, by_l, atom_l, atom_labels, l_labels, norm)` for one orbital (`index` or `'homo'`, …) or all `s.orbitals` (`index=None`) |
| `s.filter_orbitals(spec, min_weight=0.20)` | Subset of `s.orbitals` matching a Löwdin atomic/*l*-shell query (e.g. `'Ni d >= 30%'`, `'C1-C4 p'`, `'O'`, `'Bi p + O p >= 60%'`, `'Ni d >= 20%; O p <= 25%'`) |
| `s.dipole_modes()` | Tuple of dipole modes available for the current selection (subset of `('file', 'computed')`) |
| `s.dipole(mode='auto', source=None)` | `DipoleInfo` (`kind`, `method`, `origin`, `vector_au`, `vector_debye`, `magnitude_au`, `magnitude_debye`, `is_complex`, `is_elliptical`, `phase`, `major_au`, `minor_au`, `nuclear_au`, `electronic_au`, `charge`, `is_charged`, `summary`) for the current state, difference, or transition selection (`mode`: `'auto'` uses `'file'` when stored in the input file and `'computed'` otherwise, `'file'`, `'computed'`, or `'none'`; physics / OpenMolcas `− → +` convention, origin at the center of nuclear charge, or center of total charge with zero dipole for computed permanent dipoles of charged systems; for non-periodic density grids `source` selects the 0-based volume index) |
| `s.density_kinds()` | Density kinds available for the current orbital set |
| `s.shift_cell(a, b, c)` / `s.cell_shift` | Shift a periodic grid cell along `(a, b, c)` in fractional units (snapped to grid planes) and read the applied shift |

Errors in selections raise `pg.PegamoidError` (a `ValueError`).

```python
s = pg.load('samples/formaldehyde.rassi.h5')
print(s.sets)
print(s.roots('Difference'))
s.select('Transition', (1, 2), spin='hole')
for o in s.orbitals:
  print(o.index, o.sym, o.occupation)
s.select('State', 1)
print(s.dipole().summary, s.dipole().vector_debye)

ni = pg.load('samples/NiCO4.scf.h5')
print(ni.orbital_composition('homo').summary)
for o in ni.filter_orbitals('Ni d >= 50%'):
  print(o.index, o.energy, ni.orbital_composition(o.index).by_l)
```

## Grids

`s.grid(points=None, box=None, clearance=4.0, transform=None, align=False, spec=None)` → `GridSpec`

- By default the GUI box is reproduced: centered on the atoms with basis
  functions, with `clearance` (bohr) around them, and at most `points` points
  (default 30, or the GUI setting) along each axis.
- `box=(x, y, z)` sets the box size explicitly; `transform` is a 4×4 (or flat
  16-element) matrix rotating/translating the box relative to the geometric
  center; `align=True` aligns it with the principal axes of the molecule.
- `spec` applies an explicit `GridSpec` or specification string/dict/15-number
  sequence (as copied by `View > Copy grid` or passed to `--grid`), overriding
  the other parameters and reproducing the exact same world-space grid across
  different files.
- For precomputed grid files, the native grid is returned (passing `spec`
  raises `PegamoidError`).

A `GridSpec(origin, axes, shape)` can also be created directly: point
`(i, j, k)` is at `origin + axes @ (i, j, k)`, where the columns of `axes` are
the step vectors. `grid.points()` returns flat `x, y, z` arrays (first index
running fastest), `grid.npoints` and `grid.box_size` are also available.

`pg.format_grid(grid)` serializes a `GridSpec` into the compact string form
`origin=ox,oy,oz:ax=v0x,v0y,v0z:ay=v1x,v1y,v1z:az=v2x,v2y,v2z:shape=n0,n1,n2`,
and `pg.parse_grid(spec)` parses it (or JSON / dict / 15 numbers) back into a
`GridSpec`.

```python
g_ref = pg.load('samples/NH3.cube').grid()
grid_str = pg.format_grid(g_ref)
s = pg.load('samples/O2.scf.h5')
v = s.orbital('homo', grid=s.grid(spec=grid_str))   # or grid=grid_str directly
```

## Volumes

All these methods return a `Volume`; `grid` defaults to `s.grid()` (for
basis-set files, a grid specification string or dict is also accepted and
parsed with `pg.parse_grid`).

| Method | Description |
| :--- | :--- |
| `s.orbital(index, grid=None)` | Orbital (or stored volume for grid files); complex for complex orbitals |
| `s.density(grid=None, kind='total', atoms=None)` | Density of the current selection; `kind` from `s.density_kinds()`: `'total'`, `'unpaired'` (non-linear Head-Gordon unpaired-electron density), `'spin'`, `'difference'`, `'attachment'`, `'detachment'`, `'transition'`, `'hole'`, `'particle'`, `'unrelaxed'`, `'conditional_hole'`, `'conditional_particle'` (`atoms` gives the reference fragment for conditional densities, e.g. `'1-4, 7'`, `'C1, O2'`, `'C'`, or `[1, 2]`) |
| `s.esp(grid=None, source=None)` | Electrostatic potential of the state density (nuclei included) or difference ESP; FFT/Ewald on grid files (`source` from `s.esp_sources()`) |
| `s.laplacian(grid=None)` | Laplacian of a state-specific density (numerical for grid files) |
| `s.elf(grid=None)`, `s.lol(grid=None)` | 1-RDM electron localization function and localized orbital locator (gauge-invariant current-corrected for complex wavefunctions) |
| `s.nci(grid=None, rho_cutoff=0.05)` | Reduced density gradient `s(r)` (NCI; points with `rho > rho_cutoff` or `rho <= 1e-12` set to `100.0`; pass `None` or `<= 0` to disable cutoff); available for both basis-set and grid files |
| `s.iri(grid=None, a=1.1)` | Interaction Region Indicator `IRI(r) = \|grad rho\| / rho**a` (default `a=1.1`); available for both basis-set and grid files |
| `s.sign_lambda2_rho(grid=None)` | `sign(lambda_2) * rho(r)` (a.u.) from the middle eigenvalue `lambda_2` of the electron-density Hessian `H(rho)(r)`; available for both basis-set and grid files |

Laplacian, ELF, LOL, NCI, IRI, `sign_lambda2_rho` and QTAIM require a
state-specific density: a single-state wavefunction, or a specific root
(`s.select('State', 1)`), `'State (SO)'` root, WFA natural orbitals, or a
density grid file (ELF and LOL require basis-set orbitals).

A `Volume` has:

| Attribute / method | Description |
| :--- | :--- |
| `v.values` | 3D array with shape `v.grid.shape` (real or complex) |
| `v.grid`, `v.centers`, `v.label`, `v.description` | Geometry and descriptive text |
| `v.is_complex`, `v.common_phase` | For complex volumes, θ if `v = exp(iθ)·g` with real `g` (else `None`) |
| `v.component(which='auto')` | Real volume: `'re'`, `'im'`, `'abs'`, or `'auto'` (`exp(-iθ)·v` if there is a common phase, else `'abs'`) |
| `v.write_cube(path, component='auto')` | Gaussian cube file (as saved by the GUI) |
| `v.render_png(path, **options)` | PNG image, see below |
| `v.to_payload(component='auto')` | Data for `pegamoid.fileio` writers |

```python
import numpy as np
s = pg.load('samples/uracil.rasscf.h5').select('State', 1)
g = s.grid(points=60)
rho = s.density(g)
print('electrons:', rho.values.sum() * abs(np.linalg.det(g.axes)))
s.elf(g).write_cube('elf.cube')

# Conditional electron-hole density: particle distribution when the hole is on C1, O2
f = pg.load('samples/formaldehyde.rassi.h5').select('Transition', (1, 2))
f.density(kind='conditional_particle', atoms='C1, O2').write_cube('cond_particle_CO.cube')
```

### Charge-transfer ($\Omega_{AB}$) analysis and heatmap rendering

For `Transition*` and `WFA *_NTO` selections on basis-set files,
`s.charge_transfer(fragments=None)` (`s.has_charge_transfer()`) computes the
Löwdin (`Om_formula == 2`) electron–hole correlation matrix $\Omega_{AB}$
(rows = **hole** $A$, columns = **particle** $B$) and returns an `OmegaResult`
(`dict` subclass with attribute access):

- `fragments`: `None`/`'atoms'` (each basis-bearing atom), `'heavy'` (each
  non-hydrogen atom grouped with covalently bonded H atoms), `'elements'`
  (grouped by element), or a custom definition (semicolon-separated string like
  `'Vinyl = C1,C2,H6-H8; NO2 = N3,O4,O5'`, dict, or sequence of
  `(label, atoms)` / `atoms` specs; unassigned basis-bearing atoms are grouped
  as `'Rest'`).
- Matrix & populations: `omega` ($\Omega = \sum_k w_k$), `n_pairs`,
  `nto_weights`, `grouping`, `labels`, `fragments`, `matrix` ($\Omega_{AB}$),
  `normalized` ($\Omega_{AB}/\Omega$), `hole_populations` ($q_A^h$),
  `particle_populations` ($q_B^p$), `hole_fractions`, `particle_fractions`.
- Exciton & CT descriptors: `ct` (off-diagonal charge-transfer fraction),
  `ct_net` (directional net charge transfer), `ct_atomic`, `pr_nto`, `pr_hole`,
  `pr_particle`, `pr`, `coh` (coherence length), `pos_hole`, `pos_particle`,
  `pos`, `hole_centroid_bohr`, `particle_centroid_bohr`, `d_he_bohr`,
  `d_he_angstrom` (centroid separation $d_{h \to e}$), `d_exc_bohr`,
  `d_exc_angstrom` (RMS electron–hole separation $d_{\text{exc}}$),
  `sigma_hole_angstrom`, `sigma_particle_angstrom`, and `summary`.
- Export: `om.write_csv(path, normalized=False)` writes the matrix and marginal
  totals to CSV; `om.render_png(path, normalized=True, palette='Blue', show_values=True, size=(920, 820), transparent=False)`
  (or `s.render_omega(path, ...)` / `pg.render_omega(om, path, ...)`) renders a
  Qt-free 2D heatmap with marginal `q_h`/`q_p` bars and colorbar (`palette` in
  `'Blue'`, `'Viridis'`, `'Heat'`, `'Gray'`).

```python
ne = pg.load('samples/nitroethene.tddft.chk').select('Transition', (1, 2))
om = ne.charge_transfer('Vinyl = C1, C2, H6-H8; NO2 = N3, O4, O5')
print(om.summary)
om.write_csv('nitroethene_omega.csv', normalized=True)
om.render_png('nitroethene_omega.png', palette='Blue')
```

## Rendering images

`v.render_png(path, ...)` or `pg.render_png(volume, path, ...)` renders an
isosurface and the molecule offscreen (no display server needed with VTK EGL
or OSMesa support), with the same look as the GUI.

| Option | Default | Description |
| :--- | :--- | :--- |
| `isovalue` | `0.05` (`0.5` for NCI, `1.0` for IRI) | Contour value |
| `sign` | `'both'` | `'both'`, `'+'` or `'-'` surfaces for signed volumes (total and unpaired densities, ELF, LOL, NCI and IRI show one surface) |
| `component` | `'auto'` | Complex volumes: `'auto'` (constant-\|ϕ\| surface colored by phase, or flat-colored ± surfaces with a common phase factor), `'abs'`, `'re'`, `'im'` |
| `size` | `(800, 600)` | Image size in pixels |
| `transparent` | `False` | Transparent background |
| `view` | `'z'` | Viewing direction: `'x'`, `'y'`, `'z'`, `'-x'`, `'-y'`, `'-z'` |
| `rotate` | `None` | `(azimuth, elevation)` rotation in degrees after `view` (or `camera`) |
| `zoom` | `1.0` | Zoom factor |
| `camera` | `None` | Full camera pose overriding `view` (string as copied by `View > Copy camera`, dict, or 9–12 numbers; parsed/formatted via `pg.parse_camera` and `pg.format_camera`) |
| `molecule` | settings | `'balls'`, `'sticks'`, `'qtaim'` (or a `QTAIMResult`), `'nuclei'` or `'none'` |
| `names`, `box`, `nodes`, `dipole` | settings | Atom names, grid outline, nodal surface, 3D dipole / transition dipole vector (`'file'`, `'computed'`, `'auto'`/`True`, `'none'`/`False`, or a `DipoleInfo`/dict) |
| `opacity` | settings | Surface opacity |
| `color_by` | `None` | Color the surface by another `Volume` (e.g. `s.esp(g)` or `s.sign_lambda2_rho(g)`), a callable `fn(pts)`, a grid file path, or `'none'`/`False` for flat uniform coloring (NCI and IRI volumes default to `sign(lambda_2)*rho` on `'Blue-Green-Red'` `(-0.05, 0.05)` a.u.) |
| `color_range`, `palette`, `invert_palette` | auto, `'Red-White-Blue'` (`'Blue-Green-Red'` for NCI/IRI), `False` | Coloring range (default symmetric), palette (`'Red-White-Blue'`, `'Blue-Green-Red'`, `'Rainbow'`, `'Texture'`) |
| `cells` | `(1, 1, 1)` | Cells shown along each lattice vector (periodic grids) |
| `panel` | `False` | Show the description panel (`True`) or a custom text |
| `appearance` | settings | An `Appearance` object (see below) |
| `use_settings` | `True` | Use the GUI settings for unspecified options |

```python
s = pg.load('samples/BiO.rassi.h5').select('State (SO)', 1)
s.orbital(46).render_png('bio_46.png')            # phase-colored complex orbital

u = pg.load('samples/CHGCAR.urea')
u.shift_cell(0.5, 0.0, 0.2)                        # center a molecule split across cell boundaries
u.orbital(1).render_png('urea.png', isovalue=0.1, cells=(2, 2, 1))

s = pg.load('samples/uracil.rasscf.h5').select('State', 1)
g = s.grid(points=60)
s.density(g).render_png('esp.png', isovalue=0.002, color_by=s.esp(g), transparent=True)
s.nci(g).render_png('nci.png')                     # s = 0.5 colored by sign(lambda_2)*rho (Blue-Green-Red)
s.iri(g).render_png('iri.png')                     # IRI = 1.0 colored by sign(lambda_2)*rho
s.orbital('homo', g).render_png('cam.png', camera='pos=12,-8,10:focal=0,0,0:up=0,0,1:scale=5:angle=30:proj=persp')
```

### Mosaic images

`s.render_mosaic(path, orbitals=None, ...)` or `pg.render_mosaic(target, path, ...)`
renders multiple orbitals (or a sequence of `Volume` / `(hole_vol, particle_vol)`
objects) on a shared camera into a single multi-tile PNG image without Qt. For
`Transition` orbital sets, `hole → particle` NTO pairs are shown side-by-side by
default (`paired=False` or an explicit `spin='hole'`/`'particle'` selection
draws single tiles).

Additional options beyond `render_png` (`isovalue`, `sign`, `component`,
`transparent`, `view`, `rotate`, `zoom`, `camera`, `molecule`, `names`, `box`,
`nodes`, `opacity`, `cells`, `panel` for per-tile labels, `appearance`,
`use_settings`):

| Option | Default | Description |
| :--- | :--- | :--- |
| `orbitals` | `None` (`'auto'`) | Any subset accepted by `s.mosaic_orbitals(...)` (`'active'`, `'occupied'`, `'frontier'`, `'all'`, `'25-30'`, list of specs / `OrbitalInfo`, or list of `Volume`s) |
| `columns` | `None` | Number of tile columns (default: balanced square grid) |
| `tile_size` | `220` (or settings) | Height of each tile in pixels |
| `paired` | `None` | Side-by-side `hole → particle` NTO tiles (auto-enabled on `Transition` sets) |
| `sorted` | settings (`False`) | Sort tiles by occupation and energy |

```python
na = pg.load('samples/naphthalene.rassi.h5').select('Transition', (1, 5))
na.render_mosaic('nto_mosaic.png', sorted=True, panel=True, tile_size=240)

ur = pg.load('samples/uracil.rasscf.h5')
ur.render_mosaic('active_mosaic.png', orbitals='active', columns=5, panel=True)
```

### Appearance

`pg.get_appearance(use_settings=True)` returns an `Appearance` with the GUI
settings (or the defaults). Its attributes can be changed before rendering:

- Colors (RGB tuples 0–1): `negcolor`, `zerocolor`, `poscolor`, `negicolor`,
  `posicolor`, `specularcolor`; `set_preset(name)` with `'GBS'`, `'B&W'`,
  `'RGB'`, `'CMY'`.
- Material: `ambient`, `diffuse`, `dpower`, `specular`, `power`, `shift`,
  `transparency`, `fresnel`, `interpolation` (0 flat, 1 smooth),
  `representation` (0 points, 1 wireframe, 2 surface), `size`.
- Scene: `background_colors` (by orbital type), `background_by_type`, `lights`
  (list of `(position, intensity)`), `molecule`, `names`, `opacity`, `nodes`,
  `box`, `lowdin`, `dipole`, `sorted`, `mosaic_tile_size`, `antialias`,
  `orthographic`.

```python
app = pg.get_appearance(use_settings=False)
app.set_preset('RGB')
app.background_by_type = False
app.background_colors['?'] = (1.0, 1.0, 1.0)
v.render_png('mo.png', appearance=app)
```

## QTAIM analysis and rendering

`s.qtaim(grid=None, accuracy='Medium', paths=True, ring_paths=False, cage_paths=False, basins=False, merge_basins=True, filter_ecp_cores=True)`
analyzes the selected state density and returns a `QTAIMResult` (a `dict`
subclass) with `critical_points` (each with `index`, `type`, `label`,
`position`, `rho`, `laplacian`, `ellipticity`, `ecp_core`, and `electrons` for attractor
basins), `bond_paths`, `ring_paths`, `cage_paths`, `counts`, `poincare_hopf`,
`total_electrons`, `ecp_atoms`, `filtered_ecp_cps`, `warnings` and `raw`.
When `filter_ecp_cores=True` (default), spurious inner-shell critical points
around ECP/pseudopotential cores are collapsed to the nuclear attractor and
valence bond paths connect cleanly to the nucleus; set `filter_ecp_cores=False`
to inspect the raw ECP critical points.

- `q.write_csv(path)` exports the 24-column critical-point and basin-population
  CSV table.
- `q.render_png(path, ...)` (or `s.render_qtaim(path, ...)` /
  `pg.render_qtaim(q, path, ...)`) renders the 3D QTAIM scene offscreen
  (lazily computing ring/cage paths or zero-flux IAS basin surfaces if
  requested): `cps` (`True`, `'all'`, `'none'`, or e.g. `'ncp,bcp'`), `paths`
  (`True`, `'all'`, `'none'`, or `'bond,ring'`), `basins` (`False`/`True`),
  `clip_basins` (`'isosurface'` or `'box'`), `basin_opacity` (`0.40`),
  `highlight_basin` (1-based CP `#` or attractor label such as `'O8'` or
  `'C3'`, highlighting both bounding IAS sheets and the outer density patch),
  `cp_labels` (`False`/`True`), `glyph_scale` (`1.0`), `surface` (`True`),
  `isovalue` (`0.05`), `opacity` (`0.40`), `gradient` (`False`, `'both'`,
  `'down'`, `'up'`), plus standard camera/image options (`size`, `transparent`,
  `view`, `rotate`, `zoom`, `camera`, `box`, `cells`, `panel`, `appearance`,
  `use_settings`).
- Passing `molecule='qtaim'` or `molecule=q` to `v.render_png(...)` or
  `s.render_mosaic(...)` draws the QTAIM topological representation in place of
  balls and sticks.

The lower-level analysis functions are in the Qt-free `pegamoid.analysis`
module.

```python
s = pg.load('samples/uracil.rasscf.h5').select('State', 1)
q = s.qtaim(s.grid(points=40), accuracy='Low')
for cp in q['critical_points']:
  if cp['type'] == 'NCP':
    print(cp['label'], cp['electrons'])
q.write_csv('uracil_cps.csv')
q.render_png('uracil_qtaim.png', paths='all', basins=True, highlight_basin='O8', cp_labels=True, panel=True)
```

## Writing orbitals

`s.write(path, fmt=None)` writes the current orbitals in OpenMolcas HDF5
(`fmt='hdf5'`, default for `.h5`) or InpOrb (`fmt='inporb'`) format, when the
data allow it (real orbitals from a compatible source).

## Computation settings

`pg.set_compute(backend=None, threads=None, use_settings=True)` selects the
backend (`'auto'`, `'numpy'`, `'numba'`, `'cupy'`, `'torch'`, `'cpu'`,
`'gpu'`) and number of threads. Defaults come from `PEGAMOID_BACKEND` /
`PEGAMOID_THREADS`, then the GUI settings, then built-in defaults. It is
called automatically by the first `pg.load()`.
