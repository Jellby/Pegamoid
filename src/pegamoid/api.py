################################################################################
# Qt-free Python API for using Pegamoid from scripts
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

"""Use Pegamoid without the graphical interface.

Typical usage::

  import pegamoid.api as pg

  s = pg.load('uracil.rasscf.h5')
  s.select(set='State', root=1)
  grid = s.grid(points=60)
  v = s.orbital(s.homo(), grid)
  v.write_cube('homo.cube')
  v.render_png('homo.png', isovalue=0.05)

See ``docs/API.md`` for a complete description.
"""

import math
import os
from collections import namedtuple
from itertools import zip_longest

import numpy as np

from pegamoid import __appname__
from pegamoid.functions import common_phase, classify_common_phase, isEmpty, snap
from pegamoid.orbitals import (
  Grid, available_densities, parse_density_label, normalize_density_label, is_complex_orbital,
  parse_atom_selection, format_atom_selection, format_dipole_summary, normalize_dipole_mode,
  write_omega_csv, format_ct_summary,
)
from pegamoid.fileio import load_files, write_file, get_writer, VolumePayload, WriterContext, format_paired_display_path
from pegamoid.fileinfo import FileInfo, collect_file_info
from pegamoid.gridspec import GridSpec, default_box, align_transform, parse_grid, format_grid
from pegamoid.compute import set_compute_options, normalize_backend_name, parse_threads, default_threads, compute_summary
from pegamoid.render import Appearance, render_scene, render_mosaic_scene, render_omega_scene, parse_camera, format_camera

__all__ = [
  'load', 'Session', 'Volume', 'FileInfo', 'QTAIMResult', 'OmegaResult', 'GridSpec',
  'OrbitalInfo', 'OrbitalComposition', 'DipoleInfo',
  'Appearance', 'set_compute', 'get_appearance',
  'render_png', 'render_mosaic', 'render_qtaim', 'render_omega',
  'parse_camera', 'format_camera', 'parse_grid', 'format_grid', 'PegamoidError',
]


class PegamoidError(ValueError):
  """Invalid request (e.g. unavailable orbital set, root or orbital)."""


OrbitalInfo = namedtuple('OrbitalInfo', [
  'index', 'label', 'sym', 'sym_index', 'energy', 'occupation', 'type', 'is_complex',
])
OrbitalInfo.__doc__ = """Description of an orbital (or grid volume) in the current selection.

``index`` is the 1-based number used by the GUI and accepted by :meth:`Session.orbital`.
"""

OrbitalComposition = namedtuple('OrbitalComposition', [
  'index', 'summary', 'by_atom', 'by_l', 'atom_l', 'atom_labels', 'l_labels', 'norm',
])
OrbitalComposition.__doc__ = """Per-orbital Löwdin atomic and *l*-shell composition.

``by_atom`` and ``by_l`` map atom labels and *l*-shell letters (``'s'``, ``'p'``,
``'d'``, ...) to fractional Löwdin weights summing to 1; ``atom_l`` is the 2D
``(n_atoms, n_l)`` weight array aligned with ``atom_labels`` and ``l_labels``.
"""

DipoleInfo = namedtuple('DipoleInfo', [
  'kind', 'method', 'origin', 'vector_au', 'vector_debye', 'magnitude_au', 'magnitude_debye',
  'is_complex', 'is_elliptical', 'phase', 'major_au', 'minor_au',
  'nuclear_au', 'electronic_au', 'charge', 'is_charged', 'summary',
])
DipoleInfo.__doc__ = """Electric permanent, difference, or transition dipole moment.

``method`` is ``'file'`` when read directly from the input file or ``'computed'``
when evaluated analytically from basis functions (or numerically from a density
grid). Vectors follow the physics / OpenMolcas convention (− → +, origin at the
center of nuclear charge ``origin`` in bohr), with values in both atomic units
(``vector_au``, ``magnitude_au``) and Debye (``vector_debye``, ``magnitude_debye``).
For complex spin-orbit transition dipoles, ``major_au`` and ``minor_au`` give the
orthogonal semi-axes of the 3D polarization ellipse (``is_elliptical=True`` when
non-collinear).
"""

_SETTINGS_APPEARANCE = None


def get_appearance(use_settings=True):
  """Return an :class:`Appearance` with the GUI saved settings (read-only) or the defaults."""
  global _SETTINGS_APPEARANCE
  if (not use_settings):
    return Appearance()
  if (_SETTINGS_APPEARANCE is None):
    _SETTINGS_APPEARANCE = Appearance.from_settings()
  return _SETTINGS_APPEARANCE.copy()


def set_compute(backend=None, threads=None, use_settings=True):
  """Configure the computation backend ('auto', 'numpy', 'numba', 'cupy', 'torch', 'cpu', 'gpu')
  and number of threads. Unspecified values are taken from the environment
  (``PEGAMOID_BACKEND``, ``PEGAMOID_THREADS``), then from the GUI settings
  (if ``use_settings``), then defaults. Returns a summary string."""
  global _COMPUTE_SET
  app = get_appearance(use_settings) if use_settings else Appearance()
  if (backend is None):
    backend = os.environ.get('PEGAMOID_BACKEND') or app.backend or 'auto'
  if (threads is None):
    threads = parse_threads(os.environ.get('PEGAMOID_THREADS')) or parse_threads(app.threads) or default_threads()
  set_compute_options(normalize_backend_name(backend), threads)
  _COMPUTE_SET = True
  return compute_summary()


def load(*paths, pair='auto', use_settings=True):
  """Load 1 to 3 files, as on the command line, and return a :class:`Session`.

  Accepted combinations: a single file; a basis file (e.g. HDF5) and an
  orbital overlay (InpOrb); two real/imaginary companion files; or a basis file
  with a real/imaginary pair of InpOrb files. With ``pair='auto'`` a companion
  file (``*.Re``/``*.Im``, ...) is used when it exists; ``pair='never'`` disables
  this. Computation options are initialized with :func:`set_compute` unless
  already configured.
  """
  if (len(paths) == 1) and isinstance(paths[0], (list, tuple)):
    paths = tuple(paths[0])
  global _COMPUTE_SET
  if (not _COMPUTE_SET):
    set_compute(use_settings=use_settings)
    _COMPUTE_SET = True
  data = load_files([str(p) for p in paths], pair=pair)
  return Session(data, use_settings=use_settings)


_COMPUTE_SET = False

# Orbital-list codes used by the GUI for density-like volumes
_DENSITY_KINDS = (
  'total', 'unpaired', 'spin', 'difference', 'attachment', 'detachment',
  'transition', 'hole', 'particle', 'unrelaxed',
  'conditional_hole', 'conditional_particle',
)


class Session(object):
  """Loaded data plus the current selection (orbital set, root, spin), as in the GUI.

  ``data`` is the underlying :class:`pegamoid.orbitals.Orbitals` or
  :class:`pegamoid.orbitals.Grid` object.
  """

  def __init__(self, data, use_settings=True):
    self.data = data
    self.is_grid = isinstance(data, Grid)
    self.use_settings = use_settings
    self._set = None
    self._root = None
    self._spin = None
    self._spin_explicit = False
    self._qtaim_mol_cache = {}
    if (not self.is_grid):
      self.select()

  def __repr__(self):
    return '<pegamoid Session {0!r}: set={1!r} root={2!r} spin={3!r}>'.format(
      self.source, self._set, self._root, self._spin)

  # ----------------------------------------------------------------------------
  # Information

  @property
  def source(self):
    src = getattr(self.data, 'source', None)
    if (src is None):
      return ''
    im_fp = src.extras.get('paired_im_filepath') if src.extras else None
    if im_fp and src.filepath:
      return format_paired_display_path(src.filepath, im_fp)
    return str(src.filepath or '')

  @property
  def centers(self):
    return self.data.centers

  @property
  def is_periodic(self):
    return self.is_grid and bool(getattr(self.data, 'is_periodic', False))

  def info(self):
    """Return a structured :class:`FileInfo` summary of the loaded input file."""
    return collect_file_info(self.data)

  @property
  def cell_shift(self):
    """Applied fractional shift ``(a, b, c)`` of a periodic grid cell."""
    return self.data.cell_shift if self.is_periodic else (0.0, 0.0, 0.0)

  def shift_cell(self, a=0.0, b=0.0, c=0.0):
    """Shift a periodic grid cell along lattice vectors ``(a, b, c)`` in fractional units.

    Accepts either three numbers ``shift_cell(da, db, dc)`` or a 3-sequence
    ``shift_cell((da, db, dc))``, snaps to the nearest grid plane, wraps atoms
    and volumes periodically, and returns the session.
    """
    if (not self.is_periodic):
      raise PegamoidError('Cell shift is only available for periodic grids')
    if isinstance(a, (tuple, list, np.ndarray)):
      if (len(a) != 3):
        raise PegamoidError('Cell shift must have 3 components (a, b, c)')
      sh = (float(a[0]), float(a[1]), float(a[2]))
    else:
      sh = (float(a), float(b), float(c))
    self.data.set_cell_shift(shift=sh)
    return self

  @property
  def sets(self):
    """Available orbital sets (labels of the GUI "Set" selector); empty for grid files."""
    if self.is_grid:
      return []
    return [d for d in available_densities(self.data) if (d not in ('AO', u'Löwdin AO'))] + ['AO', u'Löwdin AO']

  @property
  def set(self):
    """Currently selected orbital set."""
    return self._set

  @property
  def root(self):
    """Currently selected root (or root pair)."""
    return self._root

  @property
  def spin(self):
    """Currently selected spin ('alpha', 'beta', 'hole', 'particle' or None)."""
    return self._spin

  def roots(self, set=None):
    """List of ``(key, label)`` choices for an orbital set (the GUI root selector)."""
    if self.is_grid:
      return []
    density = set or self._set
    base, is_so = parse_density_label(density)
    data = self.data
    try:
      roots = data.so_roots if is_so else data.roots
    except AttributeError:
      roots = [(0, 'Average')]
    if (density in ('AO', u'Löwdin AO')):
      if (len(getattr(data, 'N_bas', [])) > 1):
        return [('sym', 'Symmetry-adapted'), ('atom', 'Atom-centered')]
      return [('atom', 'Atom-centered')]
    if (base in ('State', 'Spin')):
      return list(roots)
    if (base.split()[0] in ('Difference', 'Transition')):
      is_tr = (base.split()[0] == 'Transition')
      if is_tr and getattr(data, 'nto_only', False):
        return list(roots)
      have_tdm = getattr(data, 'have_so_tdm' if is_so else 'have_tdm', None)
      ids = [r[0] for r in roots if (r[1].find(':') > 0)]
      items = []
      for i, r1 in enumerate(ids):
        for r2 in ids[i+1:]:
          if is_tr and (have_tdm is not None) and (not have_tdm[r1-1, r2-1]):
            continue
          items.append(((r1, r2), u'{0} → {1}'.format(r1, r2)))
      return items
    if (base == 'WFA'):
      return list(enumerate(data.wfa_orbs))
    return list(roots)

  @property
  def spins(self):
    """Available spin selections for the current orbital set ('alpha', 'beta', 'hole', 'particle')."""
    if self.is_grid:
      return []
    data = self.data
    base = normalize_density_label(self._set)
    if base.startswith('Transition') or ((base == 'WFA') and (len(data.MO_a) > 0)):
      return ['hole', 'particle']
    out = []
    if (len(data.MO_a) > 0):
      out.append('alpha')
    if (len(data.MO_b) > 0):
      out.append('beta')
    return out

  def select(self, set=None, root=None, spin=None):
    """Select orbital set, root and spin, with the same meaning as the GUI selectors.

    Unspecified values keep the current selection when still valid, otherwise
    default to the first choice (``set`` defaults to ``'State'`` or
    ``'State (SF)'``). ``root`` is an integer for states, a pair ``(i, j)`` for
    differences and transitions, an index for WFA orbital sets, or ``'sym'``/``'atom'``
    for AO views. ``spin`` can be ``'alpha'``/``'beta'`` (or ``'hole'``/``'particle'``
    for transitions); ``None`` selects the total (spin-free) orbitals when available.
    """
    if self.is_grid:
      if (set is not None) or (root is not None):
        raise PegamoidError('Grid files have no orbital sets or roots')
      return self
    dens_list = available_densities(self.data)
    density = set
    if (density is None):
      if (self._set is not None):
        density = self._set
      else:
        for cand in ('State (SF)', 'State', 'Transition'):
          if (cand in dens_list):
            density = cand
            break
        else:
          density = dens_list[0] if dens_list else 'State'
    density = self._match_set(density, dens_list)
    choices = self.roots(density)
    keys = [k for k, _ in choices]
    if (root is None):
      root = self._root if ((self._set == density) and (self._root in keys)) else (keys[0] if keys else 0)
    else:
      if isinstance(root, str) and (root not in keys):
        by_lbl = [k for k, lbl in choices if (str(lbl).strip().lower() == root.strip().lower())]
        if (len(by_lbl) == 1):
          root = by_lbl[0]
      root = self._match_root(root, keys, density)
    try:
      self.data.get_orbitals(density, root)
    except KeyError:
      raise PegamoidError('Data for {0} {1} could not be found'.format(density, root))
    self._set = density
    self._root = root
    spins = self.spins
    if (spin is not None):
      spin = str(spin).lower()
      if (spin not in spins):
        raise PegamoidError('Spin {0!r} not available (choose from {1})'.format(spin, spins or 'none'))
      self._spin_explicit = True
    else:
      self._spin_explicit = False
      if normalize_density_label(density).startswith('Transition') or (not self.data.MO):
        spin = spins[0] if spins else None
    self._spin = spin
    return self

  @staticmethod
  def _match_set(density, dens_list):
    if (density in dens_list):
      return density
    low = str(density).strip().lower()
    for d in dens_list:
      if (d.lower() == low):
        return d
    # 'State' -> 'State (SF)' when spin-orbit data are present
    for d in dens_list:
      if (d.lower() == low + ' (sf)'):
        return d
    raise PegamoidError('Set {0!r} not available (choose from {1})'.format(density, ', '.join(dens_list)))

  @staticmethod
  def _match_root(root, keys, density):
    if isinstance(root, str) and (root not in keys):
      txt = root.strip()
      try:
        if (',' in txt):
          root = tuple(int(x) for x in txt.split(','))
        else:
          root = int(txt)
      except ValueError:
        pass
    if isinstance(root, list):
      root = tuple(root)
    if (root not in keys):
      raise PegamoidError('Root {0!r} not available for {1} (choose from {2})'.format(
        root, density, ', '.join(str(k) for k in keys)))
    return root

  @property
  def _mo(self):
    data = self.data
    if self.is_grid:
      return data.MO
    if (self._spin in ('alpha', 'particle')):
      return data.MO_a
    if (self._spin in ('beta', 'hole')):
      return data.MO_b
    return data.MO if data.MO else data.MO_a

  @property
  def _spin_code(self):
    if self.is_grid:
      return 'n'
    data = self.data
    mo = self._mo
    if (mo is data.MO_b) and data.MO_b:
      return 'b'
    if (mo is data.MO_a) and data.MO_a and (mo is not data.MO):
      return 'a'
    return 'n'

  @property
  def orbitals(self):
    """List of :class:`OrbitalInfo` for the current selection (hidden orbitals excluded)."""
    mo = self._mo
    irreps = set(o.get('sym', 'z') for o in mo)
    nosym = (len(irreps) <= 1)
    counts = {}
    out = []
    for i, o in enumerate(mo):
      s = o.get('sym', 'z')
      counts[s] = counts.get(s, 0) + 1
      if o.get('hide'):
        continue
      if ('label' in o):
        label = str(o['label'])
      else:
        sym_s = '' if nosym else ' [{0}, {1}]'.format(s, counts[s])
        label = u'{0}{1}: {2:.4f} ({3:.4f}) {4}'.format(i + 1, sym_s, o.get('ene', 0.0), o.get('occup', 0.0), o.get('type', '?'))
      out.append(OrbitalInfo(
        index=i + 1, label=label, sym=s, sym_index=counts[s],
        energy=float(o.get('ene', 0.0)), occupation=float(o.get('occup', 0.0)),
        type=o.get('newtype', o.get('type', '?')), is_complex=bool(is_complex_orbital(o)),
      ))
    return out

  def _frontier_order(self):
    infos = [o for o in self.orbitals]
    if (not infos):
      raise PegamoidError('No orbitals available')
    maxocc = 1.0 if (self._spin_code in ('a', 'b')) else 2.0
    energies = np.array([o.energy for o in infos])
    if np.all(energies == energies[0]):
      # Natural orbitals: order by decreasing occupation
      order = sorted(infos, key=lambda o: (-o.occupation, o.index))
    else:
      order = sorted(infos, key=lambda o: (o.energy, o.index))
    occ = [o for o in order if (o.occupation + 1e-6 >= maxocc / 2)]
    return (order, occ)

  def homo(self, offset=0):
    """Index of the highest occupied orbital (``offset=1`` for HOMO-1, ...).

    For orbitals without energies (natural orbitals) the ordering is by
    decreasing occupation and "occupied" means occupation >= half the maximum."""
    order, occ = self._frontier_order()
    if (not occ):
      raise PegamoidError('No occupied orbitals')
    pos = order.index(occ[-1]) if (order[0].energy != order[-1].energy) else len(occ) - 1
    pos -= int(offset)
    if (pos < 0) or (pos >= len(order)):
      raise PegamoidError('HOMO-{0} not available'.format(offset))
    return order[pos].index

  def lumo(self, offset=0):
    """Index of the lowest unoccupied orbital (``offset=1`` for LUMO+1, ...)."""
    order, occ = self._frontier_order()
    homo_pos = (order.index(occ[-1]) if (order[0].energy != order[-1].energy) else len(occ) - 1) if occ else -1
    pos = homo_pos + 1 + int(offset)
    if (pos < 0) or (pos >= len(order)):
      raise PegamoidError('LUMO+{0} not available'.format(offset))
    return order[pos].index

  def resolve_orbital(self, spec):
    """Convert an orbital specification (index, 'homo', 'lumo+1', 'homo-2', ...) to an index."""
    if isinstance(spec, (int, np.integer)):
      return int(spec)
    txt = str(spec).strip().lower()
    for name, fn in (('homo', self.homo), ('lumo', self.lumo)):
      if txt.startswith(name):
        rest = txt[len(name):]
        off = 0
        if rest:
          try:
            off = int(rest)
          except ValueError:
            raise PegamoidError('Invalid orbital specification {0!r}'.format(spec))
        return fn(-off if (name == 'homo') else off)
    try:
      return int(txt)
    except ValueError:
      raise PegamoidError('Invalid orbital specification {0!r}'.format(spec))

  def orbital_composition(self, index=None):
    """Return :class:`OrbitalComposition` for one orbital (or all :attr:`orbitals` if ``index=None``).

    ``index`` accepts a 1-based orbital index or ``'homo'``, ``'lumo+1'``, ``'homo-2'``, etc.
    Weights are symmetric global Löwdin projections onto atom and *l*-shell subspaces.
    """
    if self.is_grid:
      raise PegamoidError('Orbital composition requires basis-set orbitals, not a grid file')
    mo = self._mo
    comp = self.data.compute_mo_compositions(mo_list=mo)
    a_lbls = tuple(comp['atom_labels'])
    l_lbls = tuple(comp['l_labels'])

    def _one(n):
      if not (1 <= n <= len(mo)):
        raise PegamoidError('Orbital {0} not available (1-{1})'.format(n, len(mo)))
      k = n - 1
      return OrbitalComposition(
        index=n,
        summary=comp['summaries'][k],
        by_atom={a_lbls[i]: float(comp['atom'][k, i]) for i in range(len(a_lbls))},
        by_l={l_lbls[j]: float(comp['l'][k, j]) for j in range(len(l_lbls))},
        atom_l=comp['atom_l'][k].copy(),
        atom_labels=a_lbls,
        l_labels=l_lbls,
        norm=float(comp['norms'][k]),
      )

    if (index is not None):
      return _one(self.resolve_orbital(index))
    return [_one(o.index) for o in self.orbitals]

  def filter_orbitals(self, spec, min_weight=0.20):
    """Filter :attr:`orbitals` by Löwdin atomic / *l*-shell composition.

    ``spec`` uses the same query syntax as the GUI ``Filter:`` box and CLI
    ``--filter`` option, e.g. ``'Ni d'``, ``'Ni d >= 30%'``, ``'C1-C4 p'``,
    ``'1-3 d,f'``, ``'O'``, ``'d'``, ``'Bi p + O p >= 60%'``, or multi-clause
    AND queries ``'Ni d >= 25%; C p <= 15%'``. Clauses without an inline
    threshold use ``min_weight`` (fraction in ``0..1``, or percentage if ``> 1``,
    default ``0.20`` = 20%). Returns matching :class:`OrbitalInfo` entries.
    """
    if self.is_grid:
      raise PegamoidError('Orbital composition filtering requires basis-set orbitals, not a grid file')
    mo = self._mo
    try:
      matched, _ = self.data.evaluate_composition_filter(spec, min_weight=min_weight, mo_list=mo)
    except ValueError as e:
      raise PegamoidError(str(e))
    return [o for o in self.orbitals if bool(matched[o.index - 1])]

  def dipole_modes(self):
    """Tuple of dipole modes available for the current selection (subset of ``('file', 'computed')``)."""
    return self.data.available_dipole_modes()

  def dipole(self, mode='auto', source=None):
    """Return :class:`DipoleInfo` for the current state, difference, or transition selection.

    ``mode`` selects ``'auto'`` (uses the dipole stored in the input file when
    available, otherwise computes it), ``'file'`` (stored in the input file only),
    or ``'computed'`` (analytical basis-set integral, or numerical integral over
    a non-periodic density grid). Uses the physics / OpenMolcas convention
    (− → +, origin at the center of nuclear charge). For non-periodic grid files
    containing a density volume, ``source`` optionally selects the 0-based volume
    index.
    """
    try:
      m = normalize_dipole_mode(mode)
    except ValueError as e:
      raise PegamoidError(str(e))
    if (m == 'none'):
      return None
    if self.is_grid:
      if (m == 'file'):
        raise PegamoidError('Grid files do not store explicit dipole vectors; use mode="computed"')
      if self.is_periodic:
        raise PegamoidError('Dipole moment is not defined for periodic grids')
      srcs = self.data.list_dipole_sources()
      if (not srcs):
        raise PegamoidError('No electron or difference density volume found for computing the dipole')
      if (source is not None) and (not any((s[0] == int(source)) for s in srcs)):
        raise PegamoidError('Volume {0} is not a valid density source for computing the dipole'.format(source))
      d = self.data.compute_dipole(source=source, mode=m)
      if (d is None):
        raise PegamoidError('No electron or difference density volume found for computing the dipole')
    else:
      if (source is not None):
        raise PegamoidError("The 'source' argument is only valid for grid files")
      if (m == 'file') and (not self.data.has_file_dipole_available()):
        raise PegamoidError('No dipole moment stored in input file for {0} {1}'.format(self._set, self._root))
      d = self.data.compute_dipole(mode=m)
      if (d is None):
        raise PegamoidError('Dipole moment is not available for {0}'.format(self._set))
    return DipoleInfo(
      kind=d['kind'],
      method=d['method'],
      origin=d['origin'].copy(),
      vector_au=d['vector_au'].copy(),
      vector_debye=d['vector_debye'].copy(),
      magnitude_au=float(d['magnitude_au']),
      magnitude_debye=float(d['magnitude_debye']),
      is_complex=bool(d['is_complex']),
      is_elliptical=bool(d['is_elliptical']),
      phase=float(d['phase']),
      major_au=d['major_au'].copy(),
      minor_au=d['minor_au'].copy(),
      nuclear_au=(None if (d['nuclear_au'] is None) else d['nuclear_au'].copy()),
      electronic_au=(None if (d['electronic_au'] is None) else d['electronic_au'].copy()),
      charge=float(d.get('charge', 0.0)),
      is_charged=bool(d.get('is_charged', False)),
      summary=format_dipole_summary(d),
    )

  # ----------------------------------------------------------------------------
  # Grids

  def grid(self, points=None, box=None, clearance=4.0, transform=None, align=False, spec=None):
    """Grid for evaluating volumes.

    By default reproduces the GUI box: centered on the molecule, with 4 bohr
    ``clearance`` and at most ``points`` points (default 30, or the GUI setting)
    along each axis. ``box`` gives explicit sizes (bohr) along the box axes,
    ``transform`` a 4x4 (or flat 16) matrix for rotation/translation of the box
    relative to the geometric center, ``align=True`` aligns the box with the
    principal axes of the molecule, and ``spec`` applies an explicit
    :class:`GridSpec` or string as copied by "View > Copy grid" (see
    :func:`parse_grid`). For precomputed grid files the native grid is returned
    (and passing ``spec`` raises :class:`PegamoidError`).
    """
    if self.is_grid:
      if (spec is not None):
        raise PegamoidError('Cannot apply a custom grid specification to a precomputed grid file')
      return GridSpec(self.data.origin, self.data.step_matrix, self.data.ngrid)
    if (spec is not None):
      return parse_grid(spec)
    if (points is None):
      points = get_appearance(self.use_settings).grid_points
    points = int(points)
    if not (2 <= points <= 1000):
      raise PegamoidError('Number of grid points must be between 2 and 1000')
    if align:
      t = align_transform(self.data)
    elif (transform is not None):
      t = np.array(transform, dtype=np.float64).reshape(4, 4)
    else:
      t = np.eye(4)
    if (box is None):
      box, _ = default_box(self.data, t, clearance=clearance)
    return GridSpec.from_box(box, points, transform=t, center=self.data.geomcenter)

  def _check_grid(self, grid):
    if self.is_grid:
      return self.grid()
    if (grid is None):
      return self.grid()
    if isinstance(grid, (str, dict)):
      return parse_grid(grid)
    return grid

  # ----------------------------------------------------------------------------
  # Volumes

  def _volume(self, flat_or_3d, grid, label, kind, signed=True, orb_type='2', extra=''):
    vals = np.asarray(flat_or_3d)
    if (vals.ndim == 1):
      vals = np.reshape(vals, grid.shape, order='F')
    kw = {}
    if self.is_grid:
      kw = dict(pbc=self.data.pbc, lattice=self.data.lattice, unique_shape=self.data.unique_shape,
                native_shape=tuple(self.data.raw_ngrid))
    has_basis = [not isEmpty(c.get('basis', [0])) for c in self.data.centers]
    v = Volume(vals, grid, self.data.centers, label=label, kind=kind, signed=signed, orb_type=orb_type,
               source=self.source, description=self._describe() + extra, has_basis=has_basis, **kw)
    cur_orbs = getattr(self.data, 'current_orbs', None)
    cur_set = self._set

    def _resolve_dip(mode='auto', strict=True, _data=self.data, _is_grid=self.is_grid, _is_per=self.is_periodic,
                     _orbs=cur_orbs, _set=cur_set):
      m = normalize_dipole_mode(mode)
      if (m == 'none'):
        return None
      if _is_grid:
        if (m == 'file'):
          if strict:
            raise PegamoidError('Grid files do not store explicit dipole vectors; use dipole="computed"')
          return None
        if _is_per:
          if strict:
            raise PegamoidError('Dipole moment is not defined for periodic grids')
          return None
        src_idx = None
        if (v.index is not None) and any((s[0] == v.index - 1) for s in _data.list_dipole_sources()):
          src_idx = v.index - 1
        d = _data.compute_dipole(source=src_idx, mode=m)
        if (d is None) and strict:
          raise PegamoidError('No electron or difference density volume found for computing the dipole')
        return d
      prev_orbs = _data.current_orbs
      try:
        if (_orbs is not None) and (prev_orbs != _orbs):
          _data.get_orbitals(_orbs[0], _orbs[1])
        if (m == 'file') and (not _data.has_file_dipole_available()):
          if strict:
            raise PegamoidError('No dipole moment stored in input file for {0}'.format(_set))
          return None
        d = _data.compute_dipole(mode=m)
      finally:
        if (_orbs is not None) and (prev_orbs is not None) and (_data.current_orbs != prev_orbs):
          _data.get_orbitals(prev_orbs[0], prev_orbs[1])
      if (d is None) and strict:
        raise PegamoidError('Dipole moment is not available for {0}'.format(_set))
      return d

    v._dipole_resolver = _resolve_dip
    v._qtaim_mol_resolver = lambda accuracy='Medium', _s=self, _orbs=cur_orbs: _s._resolve_qtaim_mol_data(
      accuracy=accuracy, saved_orbs=_orbs,
    )
    return v

  def _describe(self):
    if self.is_grid or (self._set is None):
      return ''
    base, is_so = parse_density_label(self._set)
    so_tag = ' (SO)' if is_so else (' (SF)' if getattr(self.data, 'has_so', False) else '')
    state = 'State' if (is_so or (self.data.wf in ('PT2', 'SI'))) else 'Root'
    root_lbl = dict(self.roots()).get(self._root, str(self._root))
    if (self._set in ('AO', u'Löwdin AO')):
      return '{0}\n'.format(self._set)
    if (base in ('State', 'Spin')):
      if (self._root == 0):
        if (len(self.roots()) <= 1):
          return ''
        return ('Average{0}\n' if (is_so or (self.data.wf == 'SI')) else 'State average{0}\n').format(so_tag)
      return '{0}{1} {2}\n'.format(state, so_tag, str(root_lbl).split(':')[0])
    if (base == 'Difference'):
      return 'Difference{0} from {1} {2} to {3}\n'.format(so_tag, state.lower(), *self._root)
    if base.startswith('Transition'):
      if isinstance(self._root, (tuple, list)) and (len(self._root) == 2):
        return 'Transition{0} ({1}) from {2} {3} to {4}\n'.format(so_tag, self._spin, state.lower(), *self._root)
      return 'Transition{0} ({1}) ({2})\n'.format(so_tag, self._spin, root_lbl)
    if (base == 'WFA'):
      return 'WFA ({0})\n'.format(root_lbl)
    return ''

  def orbital(self, index, grid=None):
    """Volume of an orbital (``index`` as in :attr:`orbitals`, or 'homo', 'lumo-1', ...).

    For grid files, ``index`` selects one of the stored volumes."""
    n = self.resolve_orbital(index)
    mo = self._mo
    if not (1 <= n <= len(mo)):
      raise PegamoidError('Orbital {0} not available (1-{1})'.format(n, len(mo)))
    grid = self._check_grid(grid)
    o = mo[n - 1]
    if self.is_grid:
      vals = self.data.mo(n - 1)
      lbl = str(o.get('label', 'Volume {0}'.format(n)))
      signed = True
      info_lbl = lbl
      tp = '?'
    else:
      x, y, z = grid.points()
      vals = self.data.mo(n - 1, x, y, z, self._spin_code)
      info = [i for i in self.orbitals if (i.index == n)]
      info_lbl = info[0].label if info else str(n)
      if ('label' in o):
        lbl = str(o['label'])
      else:
        irreps = set(m.get('sym', 'z') for m in mo)
        sym = '' if (len(irreps) <= 1) else ' [{0}, {1}]'.format(o['sym'], sum(1 for m in mo[:n] if (m['sym'] == o['sym'])))
        lbl = '#{0}{1}   E: {2:.6f}   occ: {3:.4f}   {4}'.format(n, sym, o['ene'], o['occup'], o.get('newtype', o['type']))
      if get_appearance(self.use_settings).lowdin and (self._set not in ('AO', u'Löwdin AO')):
        comp_info = self.data.compute_mo_compositions(mo_list=mo)
        if (0 <= n - 1 < len(comp_info['summaries'])) and comp_info['summaries'][n - 1]:
          lbl = u'{0}\nLöwdin: {1}'.format(lbl, comp_info['summaries'][n - 1])
      signed = True
      tp = o.get('newtype', o.get('type', '?'))
    v = self._volume(vals, grid, info_lbl, 'orbital', signed=signed, orb_type=tp, extra=lbl)
    v.index = n
    v.sym = o.get('sym', 'z')
    return v

  def _density_mask(self, kind):
    data = self.data
    if (kind in ('attachment', 'detachment')):
      alpha = data.MO_a if data.MO_b else data.MO
      mask = []
      for o in [j for i in zip_longest(alpha, data.MO_b) for j in i]:
        if (o is None):
          continue
        if (kind == 'attachment'):
          mask.append(not (o['occup'] < 0))
        else:
          mask.append(not (o['occup'] > 0))
      return (mask, False, False)
    if (kind in ('transition', 'unrelaxed')):
      n = len(data.MO_a)
      return ([True] * (2 * n), True, (kind == 'transition'))
    if (kind == 'hole'):
      return ([k for _ in range(len(data.MO_a)) for k in (False, True)], True, False)
    if (kind == 'particle'):
      return ([k for _ in range(len(data.MO_a)) for k in (True, False)], True, False)
    if (kind == 'spin') and (normalize_density_label(self._set) != 'Spin'):
      return (None, True, False)
    return (None, False, False)

  def density(self, grid=None, kind='total', atoms=None):
    """Density volume for the current selection.

    ``kind``: 'total' (state density), 'unpaired' (non-linear Head-Gordon
    unpaired-electron density), 'spin' (spin density; for 'Spin' sets the
    selected spin density), 'difference', 'attachment', 'detachment'
    (difference sets), 'transition', 'hole', 'particle', 'unrelaxed',
    'conditional_hole', 'conditional_particle' (transition and WFA NTO sets).
    For conditional densities, ``atoms`` specifies the 1-based reference atom
    fragment (e.g. ``'1-4, 7'``, ``'C1, O2'``, ``'C'``, or ``[1, 2, 3, 4]``).
    """
    if self.is_grid:
      raise PegamoidError('Grid files contain precomputed volumes, use orbital(index)')
    kind = str(kind).strip().lower().replace('-', '_')
    if (kind not in _DENSITY_KINDS):
      raise PegamoidError('Unknown density kind {0!r} (choose from {1})'.format(kind, ', '.join(_DENSITY_KINDS)))
    allowed = self.density_kinds()
    if (kind not in allowed):
      raise PegamoidError('Density kind {0!r} not available for {1} (choose from {2})'.format(
        kind, self._set, ', '.join(allowed) or 'none'))
    is_cond = (kind in ('conditional_hole', 'conditional_particle'))
    if (atoms is not None) and (not is_cond):
      raise PegamoidError("The 'atoms' argument is only valid for 'conditional_hole' and 'conditional_particle' densities")
    atom_indices = None
    if is_cond:
      if (atoms is None):
        raise PegamoidError("Conditional density {0!r} requires an 'atoms' selection (e.g. atoms='1-4' or atoms=[1, 2])".format(kind))
      try:
        atom_indices = parse_atom_selection(self.data.centers, atoms)
      except ValueError as e:
        raise PegamoidError(str(e))
      if (not atom_indices):
        raise PegamoidError('No atoms matched selection {0!r}'.format(atoms))
    grid = self._check_grid(grid)
    x, y, z = grid.points()
    data = self.data
    if is_cond:
      vals = data.dens(x, y, z, cond_kind=kind, cond_atoms=atom_indices)
    elif (kind == 'unpaired'):
      vals = data.dens(x, y, z, unpaired=True)
    else:
      mask, spin, trans = self._density_mask(kind)
      vals = data.dens(x, y, z, mask=mask, spin=spin, trans=trans)
    labels = {
      'total': 'Density', 'unpaired': 'Unpaired density',
      'spin': 'Spin density', 'difference': 'Difference density',
      'attachment': 'Attachment density', 'detachment': 'Detachment density',
      'transition': 'Transition density', 'hole': 'Hole density', 'particle': 'Particle density',
      'unrelaxed': 'Unrelaxed diff. density',
      'conditional_hole': 'Conditional hole density',
      'conditional_particle': 'Conditional particle density',
    }
    lbl = labels[kind]
    signed = (kind not in ('total', 'unpaired'))
    if is_cond:
      extra = '{0} [atoms: {1}] ({2:.4f} electrons)'.format(
        lbl, format_atom_selection(atom_indices), float(getattr(data, 'total_occup', 0.0)),
      )
    else:
      extra = '{0} ({1:.4f} electrons)'.format(lbl, float(getattr(data, 'total_occup', 0.0)))
    return self._volume(vals, grid, lbl, kind, signed=signed, orb_type='2', extra=extra)

  def density_kinds(self):
    """Density kinds available for the current orbital set."""
    if self.is_grid:
      return []
    data = self.data
    base, is_so = parse_density_label(self._set)
    out = []
    mo = self._mo
    if not any((o['occup'] != 0.0) for o in mo):
      return out
    if (base == 'State'):
      is_spin = (not is_so) and (not bool(data.MO_b)) and any((o['occup'] < -1e-4) for o in mo)
      if (not is_spin):
        out.append('total')
        if data.has_unpaired_density():
          out.append('unpaired')
      if (not is_so) and (is_spin or data.MO_b):
        out.append('spin')
    elif (base == 'Spin'):
      out.append('spin')
    elif (base == 'Difference') or ((self._set == 'WFA') and ('_NDO' in str(dict(self.roots()).get(self._root, '')))):
      out += ['difference', 'attachment', 'detachment']
    elif ('hole' in self.spins):
      out += ['unrelaxed', 'hole', 'particle']
      if data.has_transition_phase():
        out += ['transition', 'conditional_hole', 'conditional_particle']
    elif (self._set == 'WFA') and ('_NO' in str(dict(self.roots()).get(self._root, ''))):
      out.append('total')
      if data.has_unpaired_density():
        out.append('unpaired')
    return out

  def esp(self, grid=None, source=None):
    """Electrostatic potential (a.u.) of the current state density (or difference ESP).

    Nuclei are included for state densities (as in the GUI), not for difference
    densities. For grid files, ``source`` selects the density volume (index,
    0-based, as listed by :meth:`esp_sources`); the potential is computed on the
    native grid with an FFT Poisson solver (Ewald for periodic grids)."""
    data = self.data
    if self.is_grid:
      srcs = data.list_esp_density_sources()
      if (not srcs):
        raise PegamoidError('No electron density volume found for computing the ESP')
      if (source is None):
        src = srcs[0]
      else:
        match = [s for s in srcs if (s[0] == int(source))]
        if (not match):
          raise PegamoidError('Volume {0} is not a valid density source'.format(source))
        src = match[0]
      vals = data.esp(src[0], include_nuc=src[3])
      lbl = 'Difference ESP' if src[2] else 'Electrostatic potential'
      return self._volume(vals, self.grid(), lbl, 'esp', signed=True, orb_type='2', extra=lbl)
    is_diff = (normalize_density_label(self._set) == 'Difference')
    base = normalize_density_label(self._set)
    if (base not in ('State', 'Difference')) and (self._set != 'WFA'):
      raise PegamoidError('The electrostatic potential is only available for state and difference densities')
    grid = self._check_grid(grid)
    x, y, z = grid.points()
    vals = data.esp(x, y, z, mask=None, include_nuc=(not is_diff))
    lbl = 'Difference ESP' if is_diff else 'Electrostatic potential'
    return self._volume(vals, grid, lbl, 'esp', signed=True, orb_type='2',
                        extra='{0} ({1:.4f} electrons)'.format(lbl, float(getattr(data, 'total_occup', 0.0))))

  def esp_sources(self):
    """Density volumes usable for :meth:`esp` in grid files: list of (index, label)."""
    if (not self.is_grid):
      return []
    return [(s[0], s[1]) for s in self.data.list_esp_density_sources()]

  def _field(self):
    from pegamoid.analysis import AnalyticalDensityField, SplineGridDensityField, list_state_densities
    if self.is_grid:
      choices = list_state_densities(self.data, is_grid=True)
      if (not choices):
        raise PegamoidError('No electron density volume found in this grid file')
      return SplineGridDensityField.from_grid_object(self.data, selected_idx=int(choices[0][1]))
    choices = list_state_densities(self.data, is_grid=False)
    if (not choices):
      raise PegamoidError('No state electron density available in this file')
    base, is_so = parse_density_label(self._set)
    mode = 'State (SO)' if (is_so and (base == 'State')) else base
    for m, key, lbl in choices:
      if (m == 'SCF') and (base == 'State') and (not is_so):
        return AnalyticalDensityField.from_state_choice(self.data, m, key, label=lbl)
      if (m == mode) and (key == self._root):
        return AnalyticalDensityField.from_state_choice(self.data, m, key, label=lbl)
    raise PegamoidError('A state-specific electron density must be selected (e.g. set="State", root=1)')

  def laplacian(self, grid=None):
    """Laplacian of the selected state density (analytical; numerical for grid files)."""
    if self.is_grid:
      from pegamoid.analysis import compute_numerical_laplacian_3d
      f = self._field()
      vol = compute_numerical_laplacian_3d(f.closed_volume(), f.A, pbc=f.pbc, unique_shape=f.ngrid)
      return self._volume(vol, self.grid(), 'Laplacian', 'laplacian', signed=True, extra='Laplacian')
    field = self._field()
    grid = self._check_grid(grid)
    pts = np.column_stack(grid.points())
    vals = field.evaluate_laplacian(pts)
    return self._volume(vals, grid, 'Laplacian', 'laplacian', signed=True, extra='Laplacian of {0}'.format(field.label))

  def _elf_lol(self, grid):
    if self.is_grid:
      raise PegamoidError('ELF and LOL need orbitals, not available for grid files')
    field = self._field()
    grid = self._check_grid(grid)
    pts = np.column_stack(grid.points())
    elf, lol = field.evaluate_elf_and_lol(pts)
    return (field, grid, elf, lol)

  def elf(self, grid=None):
    """1-RDM electron localization function of the selected state."""
    field, grid, elf, _ = self._elf_lol(grid)
    return self._volume(elf, grid, '1-RDM ELF', 'elf', signed=False, extra='1-RDM ELF of {0}'.format(field.label))

  def lol(self, grid=None):
    """1-RDM localized orbital locator of the selected state."""
    field, grid, _, lol = self._elf_lol(grid)
    return self._volume(lol, grid, '1-RDM LOL', 'lol', signed=False, extra='1-RDM LOL of {0}'.format(field.label))

  def nci(self, grid=None, rho_cutoff=0.05):
    """Reduced density gradient s(r) (NCI, Johnson et al. 2010) of the selected state density.

    Points with ``rho(r) > rho_cutoff`` (a.u., default ``0.05``; pass ``None`` or
    ``<= 0`` to disable) or ``rho(r) <= 1e-12`` are set to ``100.0``. Available
    for both basis-set wavefunctions and precomputed grid files. By default,
    :meth:`Volume.render_png` draws the ``isovalue=0.5`` contour colored by
    ``sign(lambda_2)*rho`` on a ``'Blue-Green-Red'`` ``(-0.05, 0.05)`` a.u. scale
    (pass ``color_by='none'`` for a flat uniform color).
    """
    field = self._field()
    grid = self._check_grid(grid)
    pts = np.column_stack(grid.points())
    cut = float(rho_cutoff) if ((rho_cutoff is not None) and (float(rho_cutoff) > 0.0)) else None
    vals = field.evaluate_nci(pts, rho_cutoff=cut)
    v = self._volume(vals, grid, 'NCI (RDG)', 'nci', signed=False, extra='NCI (RDG) of {0}'.format(field.label))
    v.default_isovalue = 0.5
    v.invert_normals = True
    v._default_color_fn = field.evaluate_sign_lambda2_rho
    v._default_color_range = (-0.05, 0.05)
    v._default_palette = 'Blue-Green-Red'
    return v

  def iri(self, grid=None, a=1.1):
    """Interaction Region Indicator ``IRI(r) = |grad rho(r)| / rho(r)**a`` (Lu & Chen 2021, default ``a=1.1``).

    Points with ``rho(r) <= 1e-12`` are set to ``100.0``. Available for both
    basis-set wavefunctions and precomputed grid files. By default,
    :meth:`Volume.render_png` draws the ``isovalue=1.0`` contour colored by
    ``sign(lambda_2)*rho`` on a ``'Blue-Green-Red'`` ``(-0.05, 0.05)`` a.u. scale
    (pass ``color_by='none'`` for a flat uniform color).
    """
    try:
      a_val = float(a)
    except (TypeError, ValueError):
      raise PegamoidError('Invalid IRI exponent a={0!r}'.format(a))
    if (not math.isfinite(a_val)) or (a_val <= 0.0):
      raise PegamoidError('IRI exponent a must be positive (got {0})'.format(a))
    field = self._field()
    grid = self._check_grid(grid)
    pts = np.column_stack(grid.points())
    vals = field.evaluate_iri(pts, a=a_val)
    v = self._volume(vals, grid, 'IRI', 'iri', signed=False, extra='IRI of {0}'.format(field.label))
    v.default_isovalue = 1.0
    v.invert_normals = True
    v._default_color_fn = field.evaluate_sign_lambda2_rho
    v._default_color_range = (-0.05, 0.05)
    v._default_palette = 'Blue-Green-Red'
    return v

  def sign_lambda2_rho(self, grid=None):
    """``sign(lambda_2) * rho(r)`` (a.u.) of the selected state density.

    ``lambda_1 <= lambda_2 <= lambda_3`` are the ordered eigenvalues of the
    electron-density Hessian ``H(rho)(r)``. Negative values indicate attractive
    interactions (hydrogen bonds, covalent bonds), near-zero values van der Waals
    dispersion, and positive values steric repulsion or ring/cage strain.
    """
    field = self._field()
    grid = self._check_grid(grid)
    pts = np.column_stack(grid.points())
    vals = field.evaluate_sign_lambda2_rho(pts)
    return self._volume(
      vals, grid, 'sign(lambda2)*rho', 'sign_lambda2_rho', signed=True,
      extra='sign(lambda2)*rho of {0}'.format(field.label),
    )

  def _field_for_molecule_graph(self):
    from pegamoid.analysis import AnalyticalDensityField, SplineGridDensityField, list_state_densities
    if self.is_grid:
      choices = list_state_densities(self.data, is_grid=True)
      if (not choices):
        raise PegamoidError('No electron density volume found in this grid file for QTAIM representation')
      return SplineGridDensityField.from_grid_object(self.data, selected_idx=int(choices[0][1]))
    try:
      return self._field()
    except PegamoidError:
      pass
    choices = list_state_densities(self.data, is_grid=False)
    if (not choices):
      raise PegamoidError('No state electron density available for QTAIM representation')
    base, is_so = parse_density_label(self._set or '')
    want_mode = 'State (SO)' if is_so else 'State'
    cand_root = self._root[0] if isinstance(self._root, tuple) and self._root else self._root
    for m, key, lbl in choices:
      if (m == want_mode) and (key == cand_root):
        return AnalyticalDensityField.from_state_choice(self.data, m, key, label=lbl)
    m0, k0, lbl0 = choices[0]
    return AnalyticalDensityField.from_state_choice(self.data, m0, k0, label=lbl0)

  def _resolve_qtaim_mol_data(self, accuracy='Medium', saved_orbs=None):
    from pegamoid.analysis import compute_molecular_graph
    from pegamoid.qtaim_vtk import build_qtaim_representation_data
    prev_orbs = getattr(self.data, 'current_orbs', None)
    try:
      if (not self.is_grid) and (saved_orbs is not None) and (prev_orbs != saved_orbs):
        self.data.get_orbitals(saved_orbs[0], saved_orbs[1])
      field = self._field_for_molecule_graph()
      sh_steps = tuple(int(k) for k in self.data.cell_shift_steps) if self.is_periodic else None
      cache_key = (field.label, str(accuracy), sh_steps)
      if (cache_key in self._qtaim_mol_cache):
        return self._qtaim_mol_cache[cache_key]
      if self.is_grid:
        rho_3d = field.closed_volume()
        grid_info = {'rho_3d': rho_3d, 'r0': field.r0, 'step_matrix': field.A}
      else:
        g_tmp = self.grid(points=30)
        pts = np.column_stack(g_tmp.points())
        rho_3d = np.reshape(field.evaluate_rho_only(pts), g_tmp.shape, order='F')
        grid_info = {'rho_3d': rho_3d, 'r0': g_tmp.origin, 'step_matrix': g_tmp.axes}
      mg = compute_molecular_graph(field, grid_info=grid_info, accuracy=accuracy)
      rep = build_qtaim_representation_data(
        mg['cps'],
        visible_cp_types=('NCP', 'NNA', 'BCP'),
        bond_paths=mg['bond_paths'],
      )
      self._qtaim_mol_cache[cache_key] = rep
      return rep
    finally:
      if (not self.is_grid) and (saved_orbs is not None) and (prev_orbs is not None) and (self.data.current_orbs != prev_orbs):
        self.data.get_orbitals(prev_orbs[0], prev_orbs[1])

  def qtaim(self, grid=None, accuracy='Medium', paths=True, ring_paths=False, cage_paths=False,
            basins=False, merge_basins=True, filter_ecp_cores=True):
    """QTAIM topological analysis of the selected state density.

    Returns a :class:`QTAIMResult` (a ``dict`` subclass with :meth:`QTAIMResult.render_png`
    and :meth:`QTAIMResult.write_csv`) containing ``critical_points`` (list of dicts:
    ``index``, ``type``, ``label``, ``position``, ``rho``, ``laplacian``,
    ``ellipticity``, ``ecp_core``, and ``electrons`` for attractor basins), ``bond_paths``,
    ``ring_paths``, ``cage_paths``, ``counts``, ``poincare_hopf``,
    ``total_electrons``, ``ecp_atoms``, ``filtered_ecp_cps``, ``warnings``, and ``raw``.

    - ``accuracy``: ``'Low'``, ``'Medium'``, ``'High'``, or ``'Ultra'``.
    - ``paths``: ``True`` (bond paths, default), ``'all'`` (bond + ring + cage
      paths), ``False``/``'none'``, or a subset like ``'bond,ring'``.
    - ``ring_paths``, ``cage_paths``, ``basins``: explicitly enable ring paths,
      cage paths, or zero-flux interatomic basin boundary surfaces (IAS).
    - ``filter_ecp_cores``: when ``True`` (default), collapses spurious inner-shell
      critical points around ECP/pseudopotential cores to the nuclear attractor;
      set to ``False`` to inspect raw ECP critical points.
    """
    from pegamoid.analysis import run_qtaim_stages, build_electron_quadrature
    from pegamoid.qtaim_vtk import normalize_qtaim_path_types
    field = self._field()
    if self.is_grid:
      grid_obj = self.grid()
      rho_3d = field.closed_volume()
      nx, ny, nz = rho_3d.shape
      box_spec = {'r0': field.r0, 'A': field.A, 'J': field.J, 'ngrid': (nx, ny, nz),
                  'unique_shape': field.ngrid, 'pbc': field.pbc, 'lattice': field.lattice}
      grid_for_render = GridSpec(field.r0, field.A, (nx, ny, nz))
      pbc = tuple(bool(p) for p in self.data.pbc)
      lattice = self.data.lattice
      unique_shape = self.data.unique_shape
    else:
      grid_obj = self._check_grid(grid)
      pts = np.column_stack(grid_obj.points())
      rho_3d = np.reshape(field.evaluate_rho_only(pts), grid_obj.shape, order='F')
      box_spec = {'r0': grid_obj.origin, 'A': grid_obj.axes, 'J': np.linalg.inv(grid_obj.axes), 'ngrid': grid_obj.shape}
      grid_for_render = grid_obj
      pbc = (False, False, False)
      lattice = None
      unique_shape = None
    if (paths is True):
      want_bp = True
      want_rp = bool(ring_paths)
      want_cp = bool(cage_paths)
    elif (paths is False) or (paths is None):
      want_bp = False
      want_rp = bool(ring_paths)
      want_cp = bool(cage_paths)
    else:
      try:
        ptypes = normalize_qtaim_path_types(paths)
      except ValueError as e:
        raise PegamoidError(str(e))
      want_bp = ('bond' in ptypes)
      want_rp = ('ring' in ptypes) or bool(ring_paths)
      want_cp = ('cage' in ptypes) or bool(cage_paths)
    grid_info = {'rho_3d': rho_3d, 'r0': box_spec['r0'], 'step_matrix': box_spec['A']}
    quad = build_electron_quadrature(field, rho_3d, box_spec)
    res = run_qtaim_stages(
      field, need_cps=True, need_bond_paths=want_bp, need_ring_paths=want_rp,
      need_cage_paths=want_cp, need_basins=bool(basins), merge_ias=bool(merge_basins),
      filter_ecp_cores=bool(filter_ecp_cores),
      grid_info=grid_info, box_spec=box_spec, quad_data=quad, accuracy=accuracy,
    )
    return QTAIMResult._from_stages(
      res, field=field, rho_3d=rho_3d, grid=grid_for_render, centers=self.data.centers,
      box_spec=box_spec, quad_data=quad, accuracy=accuracy, merge_basins=bool(merge_basins),
      computed_basins=bool(basins), filter_ecp_cores=bool(filter_ecp_cores),
      pbc=pbc, lattice=lattice, unique_shape=unique_shape,
    )

  def render_qtaim(self, filepath, grid=None, accuracy='Medium', cps=True, paths='all',
                   basins=False, merge_basins=True, filter_ecp_cores=True, **kwargs):
    """Compute QTAIM topology of the selected state density and render a 3D PNG image."""
    need_b = bool(basins) or (kwargs.get('highlight_basin') is not None)
    q = self.qtaim(
      grid=grid, accuracy=accuracy, paths=paths, basins=need_b,
      merge_basins=merge_basins, filter_ecp_cores=filter_ecp_cores,
    )
    return q.render_png(filepath, cps=cps, paths=paths, basins=need_b, merge_basins=merge_basins, **kwargs)

  # ----------------------------------------------------------------------------
  # Charge-transfer matrix (Omega_{AB})

  def has_charge_transfer(self):
    """Whether the current selection has paired hole/particle transition NTOs for ``Omega_{AB}``."""
    return bool(
      (not self.is_grid)
      and (self._set not in ('AO', u'Löwdin AO'))
      and self.data.has_charge_transfer_matrix()
    )

  def charge_transfer(self, fragments=None):
    """Compute the Löwdin ``Omega_{AB}`` electron-hole correlation matrix and CT descriptors.

    Requires a ``Transition*`` or ``WFA *_NTO`` orbital set on a basis-set file.
    ``fragments`` selects the row/column grouping: ``None``/``'atoms'`` (one entry per
    basis-bearing atom), ``'heavy'`` (each heavy atom grouped with covalently bonded H
    atoms), ``'elements'`` (grouped by chemical element), or a custom fragment definition
    (semicolon-separated string like ``'Vinyl = C1,C2,H6-H8; NO2 = N3,O4,O5'``, dict, or
    sequence of ``(label, atoms)`` / ``atoms`` specs; unassigned basis-bearing atoms are
    grouped into ``'Rest'``). Returns an :class:`OmegaResult`.
    """
    if self.is_grid or (not self.has_charge_transfer()):
      raise PegamoidError(
        'Charge-transfer matrix requires a Transition or WFA *_NTO orbital set on a basis-set file'
      )
    try:
      ct = self.data.compute_charge_transfer_matrix(fragments=fragments)
    except ValueError as e:
      raise PegamoidError(str(e))
    root_lbl = dict(self.roots()).get(self._root, str(self._root))
    src_base = os.path.basename(self.source) if self.source else ''
    tr_lbl = '{0} ({1})'.format(self._set, root_lbl) if root_lbl else str(self._set or '')
    title = u'{0} — {1}'.format(src_base, tr_lbl) if (src_base and tr_lbl) else (tr_lbl or src_base)
    return OmegaResult._from_raw(ct, title=title)

  def render_omega(self, filepath, fragments=None, **kwargs):
    """Compute the ``Omega_{AB}`` charge-transfer matrix and render a 2D heatmap PNG."""
    return self.charge_transfer(fragments=fragments).render_png(filepath, **kwargs)

  # ----------------------------------------------------------------------------
  # Mosaic

  def _is_transition_paired(self, paired=None):
    can_pair = (
      (not self.is_grid)
      and ('hole' in self.spins)
      and (len(self.data.MO_a) > 0)
      and (len(self.data.MO_b) == len(self.data.MO_a))
    )
    if (paired is True):
      if (not can_pair):
        raise PegamoidError('Paired hole -> particle mosaic tiles require a Transition orbital set')
      return True
    if (paired is False):
      return False
    return bool(can_pair and (not self._spin_explicit))

  def _eligible_mosaic_indices(self, is_paired=False):
    if self.is_grid:
      return [o.index for o in self.orbitals]
    if is_paired:
      mo_h, mo_p = self.data.MO_b, self.data.MO_a
      return [
        i + 1 for i in range(min(len(mo_h), len(mo_p)))
        if (not mo_h[i].get('hide')) and (not mo_p[i].get('hide'))
        and ((abs(mo_h[i].get('occup', 0.0)) >= 1e-6) or (abs(mo_p[i].get('occup', 0.0)) >= 1e-6))
      ]
    mo = self._mo
    base = normalize_density_label(self._set or '')
    root_lbl = str(dict(self.roots()).get(self._root, ''))
    is_dt = (base in ('Difference', 'Transition')) or ((self._set == 'WFA') and (('_NDO' in root_lbl) or ('_NTO' in root_lbl)))
    out = []
    for i, o in enumerate(mo):
      if o.get('hide'):
        continue
      if is_dt and (abs(o.get('occup', 0.0)) < 1e-6):
        continue
      out.append(i + 1)
    return out

  def mosaic_orbitals(self, subset=None, max_orbitals=24, sorted=False, paired=None):
    """Return 1-based orbital indices for a mosaic, matching ``MosaicWindow``'s subsets.

    ``subset`` may be ``None``/``'auto'`` (all eligible if ``<= max_orbitals``, else
    active orbitals if present, else occupied or ``max_orbitals`` frontier orbitals),
    ``'all'``, ``'active'``, ``'occupied'``, ``'frontier'``/``'around_zero'``, a
    range/comma string like ``'25-30'`` or ``'homo-2,homo-1,homo,lumo'``, or an
    iterable of orbital specs / :class:`OrbitalInfo`.
    """
    is_paired = self._is_transition_paired(paired=paired)
    mo_list = self.data.MO_b if is_paired else self._mo
    all_idx = self._eligible_mosaic_indices(is_paired=is_paired)
    if (not all_idx):
      return []

    def _sort_indices(idxs):
      if (not sorted) or self.is_grid:
        return list(idxs)
      keys = {
        idx: [
          -snap(mo_list[idx - 1].get('occup', 0.0)),
          -np.inf if np.isnan(mo_list[idx - 1].get('ene', np.nan)) else float(mo_list[idx - 1]['ene']),
          np.copysign(1.0, mo_list[idx - 1].get('occup', 0.0)),
        ]
        for idx in idxs
      }
      return [k for k in builtins_sorted(keys.keys(), key=lambda k: keys[k])]

    builtins_sorted = __builtins__['sorted'] if isinstance(__builtins__, dict) else __builtins__.sorted

    if isinstance(subset, (list, tuple, np.ndarray)):
      out = []
      for item in subset:
        if isinstance(item, OrbitalInfo):
          out.append(int(item.index))
        else:
          out.append(self.resolve_orbital(item))
      return _sort_indices(out)

    sub_str = 'auto' if (subset is None) else str(subset).strip().lower()
    if self.is_grid:
      if (sub_str in ('auto', 'all', 'active', 'occupied', 'frontier', 'around_zero')):
        return list(all_idx)

    # Compute standard MosaicWindow subsets
    n_lim = max(1, int(max_orbitals))
    active_idx = []
    for i in all_idx:
      o_i = mo_list[i - 1]
      tp_i = o_i.get('type', '?')
      ntp_i = o_i.get('newtype', tp_i)
      occ_i = float(o_i.get('occup', 0.0))
      if (tp_i in ('1', '2', '3')) or (ntp_i in ('1', '2', '3')) or (
        (tp_i == '?') and (ntp_i == '?') and (1e-6 < occ_i < (2.0 - 1e-6))
      ):
        active_idx.append(i)
    occup_idx = [i for i in all_idx if (abs(mo_list[i - 1].get('occup', 0.0)) > 1e-6)]
    valid_enes = [float(mo_list[i - 1]['ene']) for i in all_idx if np.isfinite(mo_list[i - 1].get('ene', np.nan))]
    all_zero_ene = (len(valid_enes) == 0) or all((abs(e) <= 1e-6) for e in valid_enes)
    sorted_by_ene = builtins_sorted(
      all_idx,
      key=lambda i: (-np.inf if (not np.isfinite(mo_list[i - 1].get('ene', np.nan))) else float(mo_list[i - 1]['ene']), i),
    )
    sorted_by_occ = builtins_sorted(all_idx, key=lambda i: (-float(mo_list[i - 1].get('occup', 0.0)), i))
    if all_zero_ene:
      lowest_n = sorted_by_occ[:min(n_lim, len(sorted_by_occ))]
      below = [i for i in sorted_by_occ if (mo_list[i - 1].get('occup', 0.0) >= 1.0)]
      above = [i for i in sorted_by_occ if (mo_list[i - 1].get('occup', 0.0) < 1.0)]
    else:
      lowest_n = sorted_by_ene[:min(n_lim, len(sorted_by_ene))]
      below = [i for i in sorted_by_ene if np.isfinite(mo_list[i - 1].get('ene', np.nan)) and (mo_list[i - 1]['ene'] <= 0.0)]
      above = [i for i in sorted_by_ene if np.isfinite(mo_list[i - 1].get('ene', np.nan)) and (mo_list[i - 1]['ene'] > 0.0)]
    if (len(below) + len(above) > 0):
      target = min(n_lim, len(below) + len(above))
      hb = target // 2
      ha = target - hb
      if (len(below) < hb):
        tb, ta = len(below), min(len(above), target - len(below))
      elif (len(above) < ha):
        ta, tb = len(above), min(len(below), target - len(above))
      else:
        tb, ta = hb, ha
      around_zero = (below[-tb:] if (tb > 0) else []) + (above[:ta] if (ta > 0) else [])
    else:
      around_zero = list(lowest_n)

    if (sub_str == 'all'):
      chosen = all_idx
    elif (sub_str == 'active'):
      if (not active_idx):
        raise PegamoidError('No active orbitals found in the current selection')
      chosen = active_idx
    elif (sub_str == 'occupied'):
      if (not occup_idx):
        raise PegamoidError('No occupied orbitals found in the current selection')
      chosen = occup_idx
    elif (sub_str in ('frontier', 'around_zero', 'around-zero')):
      chosen = around_zero
    elif (sub_str == 'auto'):
      if (len(all_idx) <= n_lim):
        chosen = all_idx
      elif active_idx:
        chosen = active_idx
      elif (0 < len(occup_idx) < n_lim):
        chosen = occup_idx
      elif all_zero_ene and (len(occup_idx) == 0):
        chosen = lowest_n
      else:
        chosen = around_zero
    else:
      out = []
      for part in str(subset).split(','):
        p = part.strip().lower()
        if (not p):
          continue
        if ('-' in p) and (not p.startswith(('homo', 'lumo', '-'))):
          a_s, b_s = p.split('-', 1)
          try:
            lo, hi = int(a_s), int(b_s)
          except ValueError:
            raise PegamoidError('Invalid orbital range {0!r}'.format(part))
          out.extend(range(lo, hi + 1))
        else:
          out.append(self.resolve_orbital(p))
      return _sort_indices(out)
    return _sort_indices(chosen)

  def _format_mosaic_tile_label(self, idx, is_paired=False):
    if self.is_grid:
      mo = self._mo
      if (1 <= idx <= len(mo)):
        return str(mo[idx - 1].get('label', 'Volume {0}'.format(idx)))
      return '#{0}'.format(idx)
    if is_paired:
      irreps = set(o.get('sym', 'z') for o in (self.data.MO_b + self.data.MO_a))
    else:
      irreps = set(o.get('sym', 'z') for o in self._mo)
    nosym = (len(irreps) <= 1)
    if is_paired:
      oh = self.data.MO_b[idx - 1]
      op = self.data.MO_a[idx - 1]
      if nosym:
        sym = ''
      else:
        mh = [o['sym'] for o in self.data.MO_b[:idx]].count(oh['sym'])
        mp = [o['sym'] for o in self.data.MO_a[:idx]].count(op['sym'])
        sym = u' [{0}, {1} → {2}, {3}]'.format(oh['sym'], mh, op['sym'], mp)
      tph = oh.get('newtype', oh['type'])
      tpp = op.get('newtype', op['type'])
      if (tph == '?') and (tpp == '?'):
        tp_str = ''
      elif (tph == tpp):
        tp_str = ' {0}'.format(tph)
      else:
        tp_str = u' {0}→{1}'.format(tph, tpp)
      return u'#{0}{1} ({2:.4f}){3}'.format(idx, sym, oh['occup'], tp_str)
    mo = self._mo
    orb = mo[idx - 1]
    if ('label' in orb):
      return str(orb['label'])
    tp = orb['type']
    if ('newtype' in orb) and (orb['newtype'] != tp):
      tp += u'→' + orb['newtype']
    if nosym:
      sym = ''
    else:
      m = orb.get('num') or [o['sym'] for o in mo[:idx]].count(orb['sym'])
      sym = ' [{0}, {1}]'.format(orb['sym'], m)
    return u'#{0}{1} ({2:.4f}) {3}'.format(idx, sym, orb['occup'], tp)

  def render_mosaic(self, filepath, orbitals=None, grid=None, columns=None, tile_size=None,
                    paired=None, sorted=None, isovalue=0.05, sign='both', component='auto',
                    transparent=False, view='z', rotate=None, zoom=1.0, camera=None,
                    molecule=None, names=None, box=None, nodes=None, opacity=None,
                    cells=(1, 1, 1), panel=False, appearance=None, use_settings=True):
    """Render a grid of orbital (or volume) tiles to a single mosaic PNG file (offscreen).

    For ``Transition`` orbital sets, each tile shows the ``hole → particle`` NTO
    pair side-by-side by default (pass ``paired=False`` or explicitly select
    ``spin='hole'``/``'particle'`` for single-orbital tiles). ``orbitals`` accepts
    anything accepted by :meth:`mosaic_orbitals`, or a sequence of :class:`Volume`
    objects / ``(hole_vol, particle_vol)`` pairs.
    """
    app = appearance if (appearance is not None) else get_appearance(use_settings)
    cam_parsed = None
    if (camera is not None):
      try:
        cam_parsed = parse_camera(camera)
      except ValueError as e:
        raise PegamoidError(str(e))
    eff_sorted = bool(app.sorted if (sorted is None) else sorted)

    # Check if caller passed precomputed Volume objects directly
    if isinstance(orbitals, (list, tuple)) and orbitals and (
      isinstance(orbitals[0], Volume)
      or (isinstance(orbitals[0], (list, tuple)) and (len(orbitals[0]) == 2) and isinstance(orbitals[0][0], Volume))
    ):
      return render_mosaic(
        orbitals, filepath, columns=columns, tile_size=tile_size, isovalue=isovalue, sign=sign,
        component=component, transparent=transparent, view=view, rotate=rotate, zoom=zoom,
        camera=cam_parsed, molecule=molecule, names=names, box=box, nodes=nodes, opacity=opacity,
        cells=cells, panel=panel, appearance=app, use_settings=use_settings,
      )

    is_paired = self._is_transition_paired(paired=paired)
    indices = self.mosaic_orbitals(orbitals, sorted=eff_sorted, paired=paired)
    if (not indices):
      raise PegamoidError('No orbitals available to display in the mosaic')
    mo_list = self.data.MO_b if is_paired else self._mo
    n_max = min(len(self.data.MO_b), len(self.data.MO_a)) if is_paired else len(mo_list)
    for idx in indices:
      if not (1 <= int(idx) <= n_max):
        raise PegamoidError('Orbital {0} not available (1-{1})'.format(idx, n_max))

    grid_obj = self._check_grid(grid)
    tiles = []
    if self.is_grid:
      vols = self.data.mos([int(idx) - 1 for idx in indices])
      for m_i, idx in enumerate(indices):
        tiles.append({
          'values': np.reshape(vols[m_i], grid_obj.shape, order='F'),
          'values2': None,
          'signed': True,
          'orb_type': '?',
          'label': self._format_mosaic_tile_label(int(idx), is_paired=False),
        })
    else:
      x, y, z = grid_obj.points()
      bf_sort = self.data.bf_sort
      if is_paired:
        c_h = np.array([self.data.MO_b[int(idx) - 1]['coeff'][bf_sort] for idx in indices])
        c_p = np.array([self.data.MO_a[int(idx) - 1]['coeff'][bf_sort] for idx in indices])
        all_vals = self.data.mo_coeffs(np.vstack([c_h, c_p]), x, y, z)
        if (all_vals.ndim == 1):
          all_vals = all_vals[np.newaxis, :]
        k_cnt = len(indices)
        for m_i, idx in enumerate(indices):
          oh = self.data.MO_b[int(idx) - 1]
          tiles.append({
            'values': np.reshape(all_vals[m_i], grid_obj.shape, order='F'),
            'values2': np.reshape(all_vals[k_cnt + m_i], grid_obj.shape, order='F'),
            'signed': True,
            'orb_type': oh.get('newtype', oh.get('type', '?')),
            'label': self._format_mosaic_tile_label(int(idx), is_paired=True),
          })
      else:
        c_mat = np.array([mo_list[int(idx) - 1]['coeff'][bf_sort] for idx in indices])
        all_vals = self.data.mo_coeffs(c_mat, x, y, z)
        if (all_vals.ndim == 1):
          all_vals = all_vals[np.newaxis, :]
        for m_i, idx in enumerate(indices):
          orb = mo_list[int(idx) - 1]
          tiles.append({
            'values': np.reshape(all_vals[m_i], grid_obj.shape, order='F'),
            'values2': None,
            'signed': True,
            'orb_type': orb.get('newtype', orb.get('type', '?')),
            'label': self._format_mosaic_tile_label(int(idx), is_paired=False),
          })

    eff_mol, qtaim_mol_data = _resolve_molecule_arg(
      molecule, app, resolver=lambda: self._resolve_qtaim_mol_data(saved_orbs=getattr(self.data, 'current_orbs', None)),
      isovalue=isovalue,
    )
    has_basis = [not isEmpty(c.get('basis', [0])) for c in self.data.centers]
    pbc = tuple(bool(p) for p in self.data.pbc) if self.is_grid else (False, False, False)
    lattice = self.data.lattice if self.is_grid else None
    unique_shape = self.data.unique_shape if self.is_grid else None
    try:
      return render_mosaic_scene(
        tiles, grid_obj, self.data.centers, str(filepath), columns=columns, tile_size=tile_size,
        paired=is_paired, isovalue=float(0.05 if (isovalue is None) else isovalue), sign=sign,
        component=component, appearance=app, transparent=transparent, view=view, rotate=rotate,
        zoom=zoom, camera=cam_parsed, molecule=eff_mol, qtaim_mol_data=qtaim_mol_data,
        names=names, box=box, nodes=nodes, opacity=opacity, cells=cells, pbc=pbc,
        lattice=lattice, unique_shape=unique_shape, panel=panel, has_basis=has_basis,
      )
    except ValueError as e:
      raise PegamoidError(str(e))

  # ----------------------------------------------------------------------------
  # Writing

  def write(self, filepath, fmt=None):
    """Write the current orbitals in HDF5 (``fmt='hdf5'``) or InpOrb (``fmt='inporb'``) format.

    The format is guessed from the extension if not given (``.h5`` -> HDF5,
    otherwise InpOrb)."""
    if (fmt is None):
      fmt = 'hdf5' if str(filepath).lower().endswith('.h5') else 'inporb'
    writer = get_writer(fmt)
    if (writer is None) or (writer.target_kind != 'orbitals'):
      raise PegamoidError('Unknown orbital format {0!r}'.format(fmt))
    if not writer.can_write(self.data, WriterContext(in_ao_view=(self._set in ('AO', u'Löwdin AO')))):
      raise PegamoidError('The current data cannot be written in {0} format'.format(fmt))
    writer.write(str(filepath), self.data, notes=None, active_mo=self._mo, source_label=self.source)
    return filepath


class Volume(object):
  """Values on a regular grid, with the molecular geometry.

  ``values`` is a 3D array (real or complex) with shape ``grid.shape``.
  """

  def __init__(self, values, grid, centers, label='', kind='volume', signed=True, orb_type='?', source='',
               description='', pbc=(False, False, False), lattice=None, unique_shape=None, native_shape=None,
               has_basis=None):
    self.values = np.asarray(values)
    self.grid = grid
    self.centers = centers
    self.label = label
    self.kind = kind
    self.signed = bool(signed)
    self.orb_type = orb_type
    self.source = source
    self.description = description
    self.pbc = tuple(bool(p) for p in pbc)
    self.lattice = lattice
    self.unique_shape = unique_shape
    self.native_shape = native_shape
    self.has_basis = has_basis
    self.index = None
    self.sym = None
    self.default_isovalue = 0.05
    self.invert_normals = False
    self._default_color_fn = None
    self._default_color_range = None
    self._default_palette = None
    self._dipole_resolver = None
    self._qtaim_mol_resolver = None

  def __repr__(self):
    return '<pegamoid Volume {0!r} {1} {2}>'.format(self.label, self.grid.shape, 'complex' if self.is_complex else 'real')

  @property
  def is_complex(self):
    v = self.values
    return bool(np.iscomplexobj(v) and np.any(np.abs(v.imag) > np.finfo(float).eps))

  @property
  def common_phase(self):
    """Phase θ if the values are exp(iθ)·g with real g (None if not; 0 for real volumes)."""
    if (not self.is_complex):
      return 0.0
    return common_phase(self.values.ravel())

  def component(self, which='auto'):
    """Real volume: ``'re'``, ``'im'``, ``'abs'``, or ``'auto'`` (the real field
    exp(-iθ)·values if there is a common phase factor, otherwise ``'abs'``)."""
    comp, theta = self._resolve_component(which)
    v = self.values
    if (comp == 'abs'):
      out = np.abs(v)
    elif (comp == 'im'):
      out = np.imag(v)
    elif (comp == 'rot'):
      out = np.real(v) * np.cos(theta) + np.imag(v) * np.sin(theta)
    else:
      out = np.real(v)
    new = Volume(np.ascontiguousarray(out, dtype=np.float64), self.grid, self.centers, label=self.label, kind=self.kind,
                 signed=(self.signed and (comp != 'abs')), orb_type=self.orb_type, source=self.source,
                 description=self.description, pbc=self.pbc, lattice=self.lattice, unique_shape=self.unique_shape,
                 native_shape=self.native_shape, has_basis=self.has_basis)
    new.index = self.index
    new.sym = self.sym
    new.default_isovalue = self.default_isovalue
    new.invert_normals = self.invert_normals
    new._default_color_fn = self._default_color_fn
    new._default_color_range = self._default_color_range
    new._default_palette = self._default_palette
    new._dipole_resolver = self._dipole_resolver
    new._qtaim_mol_resolver = self._qtaim_mol_resolver
    return new

  def _resolve_component(self, which):
    which = str(which or 'auto').lower()
    if (not self.is_complex):
      return ('re', 0.0)
    if (which == 'auto'):
      theta = self.common_phase
      cls = classify_common_phase(theta)
      if (cls is None):
        return ('abs', None)
      return (cls, theta)
    if (which in ('abs', 'phase', 'abs_phase')):
      return ('abs', None)
    if (which in ('re', 'im')):
      return (which, None)
    raise PegamoidError('Unknown component {0!r} (use auto, abs, re or im)'.format(which))

  def component_tag(self, which='auto'):
    if (not self.is_complex):
      return ''
    comp, theta = self._resolve_component(which)
    if (comp == 'rot'):
      return ' [Re(exp(-i*{0:.6f})*phi)]'.format(theta)
    return {'abs': ' [|phi|]', 're': ' [Re]', 'im': ' [Im]'}[comp]

  def to_payload(self, component='auto'):
    """:class:`pegamoid.fileio.VolumePayload` for writers (as saved by the GUI)."""
    vol = self.component(component).values
    if (self.native_shape is not None):
      rx, ry, rz = self.native_shape
      vol = vol[:rx, :ry, :rz]
    lines = [l for l in self.description.splitlines() if l.strip() and (not l.startswith(u'Löwdin:'))]
    comment2 = '{0}{1}'.format(lines[-1] if lines else self.label, self.component_tag(component))
    return VolumePayload(
      centers=self.centers,
      origin=self.grid.origin,
      step_matrix=self.grid.axes,
      volume=vol,
      comment1='File generated by {0} from {1}'.format(__appname__, self.source),
      comment2=comment2,
    )

  def write_cube(self, filepath, component='auto'):
    """Write the volume as a Gaussian cube file (complex volumes: see :meth:`component`)."""
    write_file('cube', str(filepath), self.to_payload(component))
    return filepath

  def render_png(self, filepath, **kwargs):
    """Render an isosurface to a PNG file, see :func:`render_png`."""
    return render_png(self, filepath, **kwargs)


def render_png(volume, filepath, isovalue=None, sign='both', component='auto', size=(800, 600),
               transparent=False, view='z', rotate=None, zoom=1.0, camera=None, molecule=None, names=None,
               box=None, nodes=None, dipole=None, opacity=None, color_by=None, color_range=None,
               palette=None, invert_palette=False, cells=(1, 1, 1), panel=False,
               appearance=None, use_settings=True):
  """Render an isosurface of a :class:`Volume` with the molecule to a PNG file (offscreen).

  - ``isovalue``: absolute contour value (default ``0.5`` for NCI, ``1.0`` for
    IRI, ``0.05`` otherwise); ``sign``: 'both', '+' or '-' (signed volumes; total
    and unpaired densities, ELF, LOL, NCI and IRI show a single surface).
  - ``component``: for complex volumes, 'auto' (constant-|ϕ| surface colored by
    phase, or flat-colored ± surfaces when a common phase factor exists),
    'abs', 're' or 'im'.
  - ``size``: image size (width, height) in pixels; ``transparent``: transparent background.
  - ``view``: viewing direction 'z', '-z', 'x', '-x', 'y', '-y';
    ``rotate``: (azimuth, elevation) in degrees applied afterwards; ``zoom``: zoom factor.
  - ``camera``: full camera specification overriding ``view`` (string as copied by
    "View > Copy camera", dict, or 9-12 numbers; see :func:`parse_camera`).
  - ``molecule``: 'balls', 'sticks', 'nuclei' or 'none'; ``names``: show atom
    names; ``box``: show grid outline; ``nodes``: show nodal surface; ``dipole``:
    show 3D dipole / transition dipole vector (``'file'``, ``'computed'``,
    ``'auto'``/``True``, ``'none'``/``False``, or a :class:`DipoleInfo`/dict);
    ``opacity``: 0-1.
  - ``color_by``: color the surface by another :class:`Volume` (e.g. the ESP or
    :meth:`Session.sign_lambda2_rho`), a callable ``fn(pts)``, a grid file path
    (first volume), or ``'none'``/``False`` for a flat uniform color (NCI and IRI
    volumes default to ``sign(lambda_2)*rho`` on ``'Blue-Green-Red'``
    ``(-0.05, 0.05)`` a.u.); ``color_range`` (min, max), default symmetric
    automatic; ``palette``: 'Red-White-Blue', 'Blue-Green-Red', 'Rainbow' or
    'Texture'; ``invert_palette``.
  - ``cells``: number of cells to show along each lattice vector (periodic grids).
  - ``panel``: show the description text panel (True) or a custom text (str).
  - ``appearance``: an :class:`Appearance` (colors, material, lights...);
    by default the GUI saved settings (``use_settings``) or the defaults.
  """
  eff_iso = float(getattr(volume, 'default_isovalue', 0.05) if (isovalue is None) else isovalue)
  cam_parsed = None
  if (camera is not None):
    try:
      cam_parsed = parse_camera(camera)
    except ValueError as e:
      raise PegamoidError(str(e))
  app = appearance if (appearance is not None) else get_appearance(use_settings)
  dip_dict = None
  if isinstance(dipole, DipoleInfo):
    dip_dict = dipole._asdict()
  elif isinstance(dipole, dict):
    dip_dict = dipole
  elif (dipole is not None):
    try:
      d_mode = normalize_dipole_mode(dipole)
    except ValueError as e:
      raise PegamoidError(str(e))
    if (d_mode != 'none'):
      resolver = getattr(volume, '_dipole_resolver', None)
      if (resolver is None):
        raise PegamoidError('No dipole moment available for this volume; pass dipole=session.dipole()')
      dip_dict = resolver(mode=d_mode, strict=True)
  else:
    try:
      app_d_mode = normalize_dipole_mode(getattr(app, 'dipole', 'none'))
    except ValueError:
      app_d_mode = 'none'
    if (app_d_mode != 'none'):
      resolver = getattr(volume, '_dipole_resolver', None)
      if (resolver is not None):
        dip_dict = resolver(mode=app_d_mode, strict=False)
  cb = None
  if (color_by is False) or (isinstance(color_by, str) and (color_by.strip().lower() == 'none')):
    cb = None
  elif (color_by is not None):
    if callable(color_by):
      cb = color_by
    elif isinstance(color_by, (str, bytes, os.PathLike)):
      cs = load(str(color_by), use_settings=use_settings)
      if (not cs.is_grid):
        raise PegamoidError('Coloring requires a grid file')
      cv = cs.orbital(1)
      cvals = cv.component('re').values if cv.is_complex else np.real(cv.values)
      cb = (cvals, cv.grid, cv.pbc)
    else:
      cv = color_by
      cvals = cv.component('re').values if cv.is_complex else np.real(cv.values)
      cb = (cvals, cv.grid, cv.pbc)
  else:
    def_cfn = getattr(volume, '_default_color_fn', None)
    if (def_cfn is not None):
      cb = def_cfn
      if (color_range is None):
        color_range = getattr(volume, '_default_color_range', (-0.05, 0.05))
      if (palette is None):
        palette = getattr(volume, '_default_palette', 'Blue-Green-Red')
  eff_palette = 'Red-White-Blue' if (palette is None) else palette
  if (panel is True):
    panel_txt = volume.description.rstrip('\n')
    if (dip_dict is not None):
      dsum = format_dipole_summary(dip_dict)
      if dsum and (dsum not in panel_txt):
        panel_txt = (panel_txt + '\n' + dsum) if panel_txt else dsum
  elif panel:
    panel_txt = str(panel)
  else:
    panel_txt = None
  eff_mol, qtaim_mol_data = _resolve_molecule_arg(
    molecule, app, resolver=getattr(volume, '_qtaim_mol_resolver', None), isovalue=eff_iso,
  )
  return render_scene(
    volume.values, volume.grid, volume.centers, str(filepath), isovalue=eff_iso, sign=sign,
    signed=volume.signed, component=component, appearance=app, size=size, transparent=transparent,
    view=view, rotate=rotate, zoom=zoom, camera=cam_parsed, molecule=eff_mol, names=names,
    box=box, nodes=nodes, opacity=opacity, color_by=cb, color_range=color_range, palette=eff_palette,
    invert_palette=invert_palette, cells=cells, pbc=volume.pbc, lattice=volume.lattice,
    unique_shape=volume.unique_shape, orb_type=volume.orb_type, panel=panel_txt,
    has_basis=volume.has_basis, dipole=dip_dict,
    invert_normals=bool(getattr(volume, 'invert_normals', False)),
    qtaim_mol_data=qtaim_mol_data,
  )


class QTAIMResult(dict):
  """Result of :meth:`Session.qtaim` (``dict`` subclass with 3D PNG and CSV export).

  Keys: ``label``, ``critical_points``, ``bond_paths``, ``ring_paths``,
  ``cage_paths``, ``counts``, ``poincare_hopf``, ``total_electrons``,
  ``ecp_atoms``, ``filtered_ecp_cps``, ``warnings``, and ``raw``.
  """

  @classmethod
  def _from_stages(cls, res, field, rho_3d, grid, centers, box_spec, quad_data,
                   accuracy='Medium', merge_basins=True, computed_basins=False,
                   filter_ecp_cores=True,
                   pbc=(False, False, False), lattice=None, unique_shape=None):
    cps = []
    b_elec = res.get('basin_electrons') or {}
    for i, cp in enumerate(res.get('cps') or []):
      item = {
        'index': int(cp.get('index', i + 1)),
        'type': cp.get('type'),
        'label': cp.get('label'),
        'position': np.asarray(cp.get('xyz'), dtype=np.float64),
        'rho': float(cp['rho']) if (cp.get('rho') is not None) else None,
        'laplacian': float(cp['laplacian']) if (cp.get('laplacian') is not None) else None,
        'ellipticity': float(cp['ellipticity']) if (cp.get('ellipticity') is not None) else None,
        'ecp_core': bool(cp.get('ecp_core', False)),
      }
      if isinstance(b_elec, dict) and (i in b_elec):
        item['electrons'] = float(b_elec[i])
      elif isinstance(b_elec, (list, np.ndarray)) and (i < len(b_elec)) and (b_elec[i] is not None):
        try:
          item['electrons'] = float(b_elec[i])
        except (TypeError, ValueError):
          pass
      cps.append(item)
    obj = cls({
      'label': res.get('field_label'),
      'critical_points': cps,
      'bond_paths': res.get('bond_paths'),
      'ring_paths': res.get('ring_paths'),
      'cage_paths': res.get('cage_paths'),
      'counts': res.get('counts'),
      'poincare_hopf': res.get('poincare_hopf'),
      'total_electrons': res.get('total_electrons'),
      'ecp_atoms': list(res.get('ecp_atoms') or []),
      'filtered_ecp_cps': int(res.get('filtered_ecp_cps', 0)),
      'warnings': list(res.get('warnings') or []),
      'raw': res,
    })
    obj._field = field
    obj._rho_3d = rho_3d
    obj._grid = grid
    obj._centers = centers
    obj._box_spec = box_spec
    obj._quad_data = quad_data
    obj._accuracy = accuracy
    obj._merge_basins = bool(merge_basins)
    obj._computed_basins = bool(computed_basins)
    obj._filter_ecp_cores = bool(filter_ecp_cores)
    obj._pbc = tuple(bool(p) for p in pbc)
    obj._lattice = lattice
    obj._unique_shape = unique_shape
    return obj

  def _ensure_stages(self, need_bond_paths=False, need_ring_paths=False, need_cage_paths=False,
                     need_basins=False, merge_basins=None):
    from pegamoid.analysis import run_qtaim_stages
    raw = self.get('raw') or {}
    eff_merge = self._merge_basins if (merge_basins is None) else bool(merge_basins)
    missing_bp = bool(need_bond_paths) and (raw.get('bond_paths') is None)
    missing_rp = bool(need_ring_paths) and (raw.get('ring_paths') is None)
    missing_cp = bool(need_cage_paths) and (raw.get('cage_paths') is None)
    missing_bs = bool(need_basins) and (
      (raw.get('basin_surfaces') is None)
      or (eff_merge and (raw.get('basin_surfaces_merged') is None))
      or ((not eff_merge) and (raw.get('basin_surfaces_raw') is None))
    )
    if (not (missing_bp or missing_rp or missing_cp or missing_bs)) or (getattr(self, '_field', None) is None):
      return
    grid_info = {'rho_3d': self._rho_3d, 'r0': self._box_spec['r0'], 'step_matrix': self._box_spec['A']}
    updated = run_qtaim_stages(
      self._field, state=raw, need_cps=True,
      need_bond_paths=(bool(need_bond_paths) or (raw.get('bond_paths') is not None)),
      need_ring_paths=(bool(need_ring_paths) or (raw.get('ring_paths') is not None)),
      need_cage_paths=(bool(need_cage_paths) or (raw.get('cage_paths') is not None)),
      need_basins=(bool(need_basins) or (raw.get('basin_surfaces') is not None)),
      merge_ias=eff_merge, filter_ecp_cores=bool(getattr(self, '_filter_ecp_cores', True)),
      grid_info=grid_info, box_spec=self._box_spec,
      quad_data=self._quad_data, accuracy=self._accuracy,
    )
    self['raw'] = updated
    self['bond_paths'] = updated.get('bond_paths')
    self['ring_paths'] = updated.get('ring_paths')
    self['cage_paths'] = updated.get('cage_paths')
    if need_basins:
      self._computed_basins = True
    self._merge_basins = eff_merge

  def _to_representation_data(self, cps=True, paths=True, basins=None, clip_basins=True,
                              isovalue=0.05, basin_opacity=0.40, glyph_scale=1.0):
    from pegamoid.qtaim_vtk import (
      build_qtaim_representation_data, normalize_qtaim_cp_types, normalize_qtaim_path_types,
    )
    vis_cps = normalize_qtaim_cp_types(cps)
    vis_paths = normalize_qtaim_path_types(paths)
    show_basins = bool(self._computed_basins if (basins is None) else basins)
    self._ensure_stages(
      need_bond_paths=('bond' in vis_paths),
      need_ring_paths=('ring' in vis_paths),
      need_cage_paths=('cage' in vis_paths),
      need_basins=show_basins,
    )
    raw = self['raw']
    return build_qtaim_representation_data(
      raw.get('cps'),
      visible_cp_types=vis_cps,
      bond_paths=(raw.get('bond_paths') if ('bond' in vis_paths) else None),
      ring_paths=(raw.get('ring_paths') if ('ring' in vis_paths) else None),
      cage_paths=(raw.get('cage_paths') if ('cage' in vis_paths) else None),
      basin_surfaces=(raw.get('basin_surfaces') if show_basins else None),
      glyph_scale=float(glyph_scale),
      clip_ias_to_iso=bool(clip_basins),
      ias_isovalue=float(isovalue),
      basin_opacity=float(basin_opacity),
      grid_rho_3d=getattr(self, '_rho_3d', None),
      box_spec=getattr(self, '_box_spec', None),
    )

  def write_csv(self, filepath):
    """Export critical points and attractor basin populations to a CSV file."""
    from pegamoid.qtaim_vtk import write_qtaim_csv
    raw = self.get('raw') or {}
    return write_qtaim_csv(filepath, raw.get('cps') or (), raw.get('basin_electrons'))

  def render_png(self, filepath, cps=True, paths=True, basins=None, clip_basins=True,
                 basin_opacity=0.40, merge_basins=None, highlight_basin=None,
                 color_by_basin=False, cp_labels=False, glyph_scale=1.0, surface=True,
                 isovalue=0.05, opacity=0.40, gradient=False, size=(800, 600),
                 transparent=False, view='z', rotate=None, zoom=1.0, camera=None,
                 box=None, cells=(1, 1, 1), panel=False, appearance=None, use_settings=True):
    """Render the 3D QTAIM topology and density/basin surfaces to a PNG file (offscreen)."""
    from pegamoid.qtaim_vtk import render_qtaim_scene, normalize_qtaim_cp_types, normalize_qtaim_path_types
    try:
      vis_cps = normalize_qtaim_cp_types(cps)
      vis_paths = normalize_qtaim_path_types(paths)
      cam_parsed = parse_camera(camera) if (camera is not None) else None
    except ValueError as e:
      raise PegamoidError(str(e))
    show_basins = bool((self._computed_basins if (basins is None) else basins) or (highlight_basin is not None))
    self._ensure_stages(
      need_bond_paths=('bond' in vis_paths),
      need_ring_paths=('ring' in vis_paths),
      need_cage_paths=('cage' in vis_paths),
      need_basins=show_basins,
      merge_basins=merge_basins,
    )
    app = appearance if (appearance is not None) else get_appearance(use_settings)
    try:
      return render_qtaim_scene(
        self['raw'], self._rho_3d, self._grid, self._centers, str(filepath),
        field=self._field, box_spec=self._box_spec, quad_data=self._quad_data,
        accuracy=self._accuracy, cps=vis_cps, paths=vis_paths, basins=show_basins,
        clip_basins=clip_basins, basin_opacity=basin_opacity,
        highlight_basin=highlight_basin, color_by_basin=bool(color_by_basin),
        cp_labels=cp_labels, glyph_scale=glyph_scale,
        surface=surface, isovalue=isovalue, opacity=opacity, gradient=gradient,
        appearance=app, size=size, transparent=transparent, view=view, rotate=rotate,
        zoom=zoom, camera=cam_parsed, box=box, cells=cells, pbc=self._pbc,
        lattice=self._lattice, unique_shape=self._unique_shape, panel=panel,
      )
    except ValueError as e:
      raise PegamoidError(str(e))


def _resolve_molecule_arg(molecule, app, resolver=None, isovalue=0.05):
  if isinstance(molecule, QTAIMResult):
    return ('qtaim', molecule._to_representation_data(isovalue=isovalue))
  if isinstance(molecule, dict) and ('cps_pd' in molecule):
    return ('qtaim', molecule)
  eff = app.molecule if (molecule is None) else molecule
  if (eff == 2) or (isinstance(eff, str) and (eff.strip().lower() == 'qtaim')):
    if (resolver is None):
      raise PegamoidError('molecule="qtaim" requires a volume from a Session with a state electron density, or pass molecule=session.qtaim()')
    return ('qtaim', resolver())
  if isinstance(eff, str) and (eff.strip().lower() not in ('balls', 'sticks', 'qtaim', 'nuclei', 'none')):
    raise PegamoidError('Unknown molecule representation {0!r} (choose from balls, sticks, qtaim, nuclei, none)'.format(molecule))
  return (molecule, None)


def render_qtaim(target, filepath, **kwargs):
  """Render a :class:`QTAIMResult` or :class:`Session` QTAIM scene to a PNG file (offscreen)."""
  if isinstance(target, QTAIMResult):
    return target.render_png(filepath, **kwargs)
  if isinstance(target, Session):
    return target.render_qtaim(filepath, **kwargs)
  raise PegamoidError('render_qtaim expects a QTAIMResult or Session')


class OmegaResult(dict):
  """Result of :meth:`Session.charge_transfer` (``dict`` subclass with attribute access, CSV and PNG export).

  Rows correspond to **hole** atoms/fragments (*A*) and columns to **particle**
  atoms/fragments (*B*). Keys / attributes include ``omega``, ``n_pairs``,
  ``nto_weights``, ``grouping``, ``labels``, ``fragments``, ``matrix``,
  ``normalized``, ``hole_populations``, ``particle_populations``,
  ``hole_fractions``, ``particle_fractions``, ``ct``, ``ct_atomic``, ``ct_net``,
  ``pr_nto``, ``pr_hole``, ``pr_particle``, ``pr``, ``coh``, ``pos_hole``,
  ``pos_particle``, ``pos``, ``hole_centroid_bohr``, ``particle_centroid_bohr``,
  ``d_he_bohr``, ``d_he_angstrom``, ``d_exc_bohr``, ``d_exc_angstrom``,
  ``sigma_hole_bohr``, ``sigma_hole_angstrom``, ``sigma_particle_bohr``,
  ``sigma_particle_angstrom``, ``title``, and ``summary``.
  """

  @classmethod
  def _from_raw(cls, ct, title=''):
    payload = dict(ct)
    payload['title'] = str(title or '')
    payload['summary'] = format_ct_summary(ct)
    return cls(payload)

  def __getattr__(self, name):
    try:
      return self[name]
    except KeyError:
      raise AttributeError("'OmegaResult' object has no attribute {0!r}".format(name))

  def write_csv(self, filepath, normalized=False):
    """Write the ``Omega_{AB}`` matrix and marginal hole/particle populations to CSV."""
    return write_omega_csv(filepath, self, normalized=bool(normalized))

  def render_png(self, filepath, normalized=True, palette='Blue', show_values=True,
                 title=None, subtitle=True, size=(920, 820), transparent=False):
    """Render the 2D ``Omega_{AB}`` heatmap, marginal bars, and descriptors to a PNG file (Qt-free)."""
    eff_title = self.get('title', '') if (title is None) else title
    try:
      return render_omega_scene(
        self, str(filepath), normalized=bool(normalized), palette=palette,
        show_values=bool(show_values), title=eff_title, subtitle=subtitle,
        size=size, transparent=bool(transparent),
      )
    except ValueError as e:
      raise PegamoidError(str(e))


def render_omega(target, filepath, fragments=None, **kwargs):
  """Render an :class:`OmegaResult` or :class:`Session` ``Omega_{AB}`` heatmap to a PNG file."""
  if isinstance(target, OmegaResult):
    return target.render_png(filepath, **kwargs)
  if isinstance(target, Session):
    return target.render_omega(filepath, fragments=fragments, **kwargs)
  raise PegamoidError('render_omega expects an OmegaResult or Session')


def render_mosaic(target, filepath, orbitals=None, grid=None, columns=None, tile_size=None,
                  paired=None, sorted=None, isovalue=0.05, sign='both', component='auto',
                  transparent=False, view='z', rotate=None, zoom=1.0, camera=None,
                  molecule=None, names=None, box=None, nodes=None, opacity=None,
                  cells=(1, 1, 1), panel=False, appearance=None, use_settings=True):
  """Render a mosaic PNG image from a :class:`Session` or a sequence of :class:`Volume` tiles."""
  if isinstance(target, Session):
    return target.render_mosaic(
      filepath, orbitals=orbitals, grid=grid, columns=columns, tile_size=tile_size,
      paired=paired, sorted=sorted, isovalue=isovalue, sign=sign, component=component,
      transparent=transparent, view=view, rotate=rotate, zoom=zoom, camera=camera,
      molecule=molecule, names=names, box=box, nodes=nodes, opacity=opacity,
      cells=cells, panel=panel, appearance=appearance, use_settings=use_settings,
    )

  seq = list(target or ())
  if (not seq):
    raise PegamoidError('No volumes provided for mosaic rendering')
  app = appearance if (appearance is not None) else get_appearance(use_settings)
  cam_parsed = None
  if (camera is not None) and (not isinstance(camera, dict)):
    try:
      cam_parsed = parse_camera(camera)
    except ValueError as e:
      raise PegamoidError(str(e))
  else:
    cam_parsed = camera

  first_v = seq[0][0] if isinstance(seq[0], (list, tuple)) else seq[0]
  if (not isinstance(first_v, Volume)):
    raise PegamoidError('render_mosaic expects a Session or a sequence of Volume / (Volume, Volume) items')
  ref_grid = first_v.grid
  tiles = []
  is_paired = False
  for item in seq:
    if isinstance(item, (list, tuple)):
      if (len(item) != 2) or (not isinstance(item[0], Volume)) or (not isinstance(item[1], Volume)):
        raise PegamoidError('Paired mosaic items must be (hole_volume, particle_volume) 2-tuples')
      v1, v2 = item
      if (v1.grid.shape != ref_grid.shape) or (v2.grid.shape != ref_grid.shape):
        raise PegamoidError('All mosaic volumes must share the same grid shape')
      is_paired = True
      tiles.append({
        'values': v1.values,
        'values2': v2.values,
        'signed': bool(v1.signed),
        'orb_type': v1.orb_type,
        'label': '{0} -> {1}'.format(v1.label, v2.label) if (v1.label != v2.label) else v1.label,
        'isovalue': (v1.default_isovalue if (isovalue is None) else isovalue),
      })
    elif isinstance(item, Volume):
      if (item.grid.shape != ref_grid.shape):
        raise PegamoidError('All mosaic volumes must share the same grid shape')
      tiles.append({
        'values': item.values,
        'values2': None,
        'signed': bool(item.signed),
        'orb_type': item.orb_type,
        'label': item.label,
        'isovalue': (item.default_isovalue if (isovalue is None) else isovalue),
      })
    else:
      raise PegamoidError('Mosaic items must be Volume instances or (Volume, Volume) pairs')

  eff_mol, qtaim_mol_data = _resolve_molecule_arg(
    molecule, app, resolver=getattr(first_v, '_qtaim_mol_resolver', None),
    isovalue=float(0.05 if (isovalue is None) else isovalue),
  )
  try:
    return render_mosaic_scene(
      tiles, ref_grid, first_v.centers, str(filepath), columns=columns, tile_size=tile_size,
      paired=(bool(paired) or is_paired), isovalue=float(0.05 if (isovalue is None) else isovalue),
      sign=sign, component=component, appearance=app, transparent=transparent, view=view,
      rotate=rotate, zoom=zoom, camera=cam_parsed, molecule=eff_mol, qtaim_mol_data=qtaim_mol_data,
      names=names, box=box, nodes=nodes, opacity=opacity, cells=cells, pbc=first_v.pbc,
      lattice=first_v.lattice, unique_shape=first_v.unique_shape, panel=panel,
      has_basis=first_v.has_basis,
    )
  except ValueError as e:
    raise PegamoidError(str(e))
