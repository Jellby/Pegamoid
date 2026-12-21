################################################################################
# Command-line (headless) interface for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import argparse
import os
import sys
import warnings

import pegamoid as _pegamoid
from pegamoid import __appname__, __version__

_EXPORT_OPTIONS = ('--cube', '--png', '--mosaic', '--qtaim-csv', '--omega', '--omega-csv', '--omega-png', '--list', '--info')

_DENSITY_SPECS = {
  'density': 'total', 'unpaired': 'unpaired', 'spin': 'spin', 'difference': 'difference',
  'attachment': 'attachment', 'detachment': 'detachment', 'transition': 'transition',
  'hole': 'hole', 'particle': 'particle', 'unrelaxed': 'unrelaxed',
  'conditional_hole': 'conditional_hole', 'conditional-hole': 'conditional_hole',
  'conditional_particle': 'conditional_particle', 'conditional-particle': 'conditional_particle',
}
_FIELD_SPECS = {
  'esp': 'esp',
  'laplacian': 'laplacian',
  'elf': 'elf',
  'lol': 'lol',
  'nci': 'nci',
  'rdg': 'nci',
  'iri': 'iri',
  'sign_lambda2_rho': 'sign_lambda2_rho',
  'sign-lambda2-rho': 'sign_lambda2_rho',
}


# Whether the command line asks for headless operation
def is_headless(argv):
  for a in argv:
    if (a in ('-h', '--help', '--version')) or any((a == o) or a.startswith(o + '=') for o in _EXPORT_OPTIONS):
      return True
  return False


def _floats(txt, n, name):
  try:
    vals = [float(x) for x in str(txt).replace('x', ',').split(',')]
  except ValueError:
    raise argparse.ArgumentTypeError('invalid {0}: {1}'.format(name, txt))
  if (len(vals) != n):
    raise argparse.ArgumentTypeError('{0} needs {1} values: {2}'.format(name, n, txt))
  return vals


def build_parser():
  p = argparse.ArgumentParser(
    prog='pegamoid',
    description='{0} {1}: orbital viewer. Without --info, --list, --cube, --png, --mosaic, --qtaim-csv, --omega, '
                '--omega-csv or --omega-png, the graphical interface is opened with the given files. With any of these '
                'options, data and images are computed and saved without the GUI.'.format(__appname__, __version__),
    epilog='Output file names can contain the placeholders {orbital}, {set}, {root}, {spin} and {sym}, '
           'e.g. --orbital 20-25 --png "mo_{orbital}.png".',
  )
  p.add_argument('files', nargs='+', metavar='FILE', help='input files (1 to 3, as for the GUI)')
  p.add_argument('--version', action='version', version='{0} {1}'.format(__appname__, __version__))

  out = p.add_argument_group('output')
  out.add_argument('--info', action='store_true', help='show input file properties and metadata and exit')
  out.add_argument('--list', action='store_true', help='list available orbital sets, roots and orbitals and exit')
  out.add_argument('--cube', metavar='OUT', help='write a cube file')
  out.add_argument('--png', metavar='OUT', help='render an isosurface (or QTAIM scene) to a PNG file')
  out.add_argument('--mosaic', metavar='OUT', help='render a multi-orbital mosaic to a PNG file (or combine --mosaic with --png OUT)')
  out.add_argument('--qtaim-csv', metavar='OUT', help='write QTAIM critical points and basin populations to a CSV file')
  out.add_argument('--omega-csv', metavar='OUT', help='write Löwdin Ω_AB charge-transfer matrix and marginal populations to a CSV file')
  out.add_argument('--omega-png', metavar='OUT', help='render 2D Löwdin Ω_AB charge-transfer heatmap and descriptors to a PNG file')

  sel = p.add_argument_group('selection')
  sel.add_argument('--set', metavar='SET', help='orbital set as in the GUI "Set" selector, e.g. "State", "Difference (SO)" (default: State)')
  sel.add_argument('--root', metavar='N', help='root/state number, or "N,M" for differences and transitions')
  sel.add_argument('--spin', choices=('alpha', 'beta', 'hole', 'particle'), help='spin (or transition) orbital set')
  sel.add_argument('--orbital', metavar='SPEC', default=None,
                   help='what to compute: orbital index, range "10-15", list "3,7", homo, lumo, homo-1, lumo+2, '
                        'all, active, occupied, frontier, '
                        'or one of: density, unpaired, spin, difference, attachment, detachment, transition, hole, '
                        'particle, unrelaxed, conditional-hole, conditional-particle, esp, laplacian, elf, lol, '
                        'nci (or rdg), iri, sign-lambda2-rho, qtaim '
                        '(default: HOMO, the first volume of grid files, or automatic subset for --mosaic)')
  sel.add_argument('--nci-cutoff', type=float, default=0.05, metavar='RHO',
                   help='high-density cutoff in a.u. for nci/rdg (default: 0.05; <= 0 disables cutoff)')
  sel.add_argument('--atoms', metavar='ATOMS', default=None,
                   help='reference atoms for conditional-hole / conditional-particle densities, '
                        'e.g. "1-4,7", "C1,O2" or "C"')
  sel.add_argument('--filter', metavar='SPEC', default=None,
                   help='filter orbitals by Löwdin atomic/l-shell composition, '
                        'e.g. "Ni d >= 30%%", "C1-C4 p", "O", "Bi p + O p >= 60%%" '
                        '(default threshold when omitted: 20%%)')
  sel.add_argument('--sorted', action='store_true', default=None,
                   help='sort orbitals by occupation and energy (as in the GUI Sort checkbox)')
  sel.add_argument('--component', choices=('auto', 'abs', 're', 'im'), default='auto',
                   help='part of complex volumes to write/draw (default: auto)')
  sel.add_argument('--pair', choices=('auto', 'never'), default='auto',
                   help='pair real/imaginary companion files automatically (default: auto)')

  grd = p.add_argument_group('grid')
  grd.add_argument('--grid', metavar='SPEC',
                   help='explicit grid specification overriding --box/--points/--align, e.g. as copied by '
                        '"View > Copy grid" (origin=X,Y,Z:ax=X,Y,Z:ay=X,Y,Z:az=X,Y,Z:shape=NX,NY,NZ)')
  grd.add_argument('--points', type=int, metavar='N', help='maximum grid points per axis (default: GUI setting, 30)')
  grd.add_argument('--box', metavar='X,Y,Z', type=lambda t: _floats(t, 3, 'box'), help='box size in bohr')
  grd.add_argument('--clearance', type=float, default=4.0, metavar='BOHR', help='box clearance around the molecule (default: 4)')
  grd.add_argument('--align', action='store_true', help='align the box with the principal axes of the molecule')
  grd.add_argument('--cell-shift', metavar='A,B,C', type=lambda t: _floats(t, 3, 'cell shift'),
                   help='fractional shift of the periodic unit cell along a,b,c')

  ren = p.add_argument_group('rendering')
  ren.add_argument('--isovalue', type=float, default=None, metavar='V',
                   help='isosurface value (default: 0.5 for nci, 1.0 for iri, 0.05 otherwise)')
  ren.add_argument('--sign', choices=('both', '+', '-'), default='both', help='surfaces to draw for signed volumes')
  ren.add_argument('--opacity', type=float, metavar='O', help='surface opacity (0-1)')
  ren.add_argument('--size', metavar='WxH', type=lambda t: [int(v) for v in _floats(t, 2, 'size')], default=None,
                   help='image size in pixels (default: 800x600)')
  ren.add_argument('--tile-size', type=int, default=None, metavar='PX',
                   help='tile height in pixels for --mosaic (default: GUI setting, 220)')
  ren.add_argument('--columns', type=int, default=None, metavar='N',
                   help='number of tile columns for --mosaic (default: automatic)')
  ren.add_argument('--transparent', action='store_true', help='transparent background')
  ren.add_argument('--view', choices=('x', 'y', 'z', '-x', '-y', '-z'), default='z', help='viewing direction (default: z)')
  ren.add_argument('--rotate', metavar='AZ,EL', type=lambda t: _floats(t, 2, 'rotate'), help='rotate the view (degrees)')
  ren.add_argument('--zoom', type=float, default=1.0, metavar='F', help='zoom factor')
  ren.add_argument('--camera', metavar='SPEC',
                   help='camera pose overriding --view, e.g. as copied by "View > Copy camera" '
                        '(pos=X,Y,Z:focal=X,Y,Z:up=X,Y,Z:scale=S:angle=A:proj=persp|ortho)')
  ren.add_argument('--molecule', choices=('balls', 'sticks', 'qtaim', 'nuclei', 'none'),
                   help='molecule representation (qtaim draws critical points and bond paths)')
  ren.add_argument('--names', action='store_true', default=None, help='show atom names')
  ren.add_argument('--dipole', nargs='?', const='auto', default=None,
                   choices=('auto', 'file', 'computed', 'none'), metavar='MODE',
                   help='show the dipole or transition dipole vector: file (stored in input file), '
                        'computed (analytical or grid integral), auto (file if stored, else computed; '
                        'default when --dipole is given without argument), or none')
  ren.add_argument('--box-outline', action='store_true', default=None, help='show the grid box')
  ren.add_argument('--nodes', action='store_true', default=None, help='show the nodal surface')
  ren.add_argument('--panel', action='store_true', help='show the description panel (or orbital labels on --mosaic tiles)')
  ren.add_argument('--color-by', metavar='esp|sign-lambda2-rho|none|FILE',
                   help='color the surface by esp, sign-lambda2-rho, none (flat color), or a grid file '
                        '(nci and iri are colored by sign-lambda2-rho by default)')
  ren.add_argument('--color-range', metavar='MIN,MAX', type=lambda t: _floats(t, 2, 'color range'), help='range for --color-by')
  ren.add_argument('--palette', choices=('Red-White-Blue', 'Blue-Green-Red', 'Rainbow', 'Texture'), default=None,
                   help='palette for surface coloring (default: Blue-Green-Red for nci/iri/sign-lambda2-rho, Red-White-Blue otherwise)')
  ren.add_argument('--cells', metavar='A,B,C', type=lambda t: [int(v) for v in _floats(t, 3, 'cells')], default=[1, 1, 1],
                   help='number of periodic cells to draw')

  qtm = p.add_argument_group('QTAIM')
  qtm.add_argument('--qtaim', action='store_true',
                   help='compute QTAIM electron-density topology (render with --png, list with --list, or export with --qtaim-csv)')
  qtm.add_argument('--accuracy', choices=('Low', 'Medium', 'High', 'Ultra'), default='Medium',
                   help='QTAIM accuracy preset (default: Medium)')
  qtm.add_argument('--qtaim-cps', metavar='TYPES', default='all',
                   help='critical point types to draw: comma-separated ncp,bcp,rcp,ccp, all, or none (default: all)')
  qtm.add_argument('--qtaim-paths', metavar='PATHS', default='all',
                   help='critical paths to draw: comma-separated bond,ring,cage, all, or none (default: all)')
  qtm.add_argument('--qtaim-basins', action='store_true',
                   help='compute and draw zero-flux interatomic basin boundary surfaces (IAS)')
  qtm.add_argument('--qtaim-clip', choices=('isosurface', 'box'), default='isosurface',
                   help='clip IAS basin surfaces to the density isosurface or grid box (default: isosurface)')
  qtm.add_argument('--basin-opacity', type=float, default=0.40, metavar='O',
                   help='opacity of IAS basin boundary surfaces (default: 0.4)')
  qtm.add_argument('--qtaim-highlight', metavar='TARGET', default=None,
                   help='highlight attractor basin by 1-based CP index or label, e.g. "C3", "10" or "NNA1"')
  qtm.add_argument('--qtaim-color-basins', action='store_true',
                   help='color the density isosurface by atomic/NNA basin using default element colors, '
                        'with thin lines separating adjacent same-color basins')
  qtm.add_argument('--qtaim-labels', action='store_true', help='show critical point labels in QTAIM rendering')
  qtm.add_argument('--qtaim-scale', type=float, default=1.0, metavar='S',
                   help='critical point and path size scale factor (default: 1.0)')
  qtm.add_argument('--no-surface', action='store_true', help='hide the outer electron-density isosurface in QTAIM rendering')
  qtm.add_argument('--no-filter-ecp', action='store_true',
                   help='do not filter spurious inner-core critical points around ECP/pseudopotential atoms in QTAIM analysis')
  qtm.add_argument('--gradient', nargs='?', const='both', default=None,
                   choices=('down', 'both', 'up', 'none'), metavar='DIR',
                   help='draw electron-density gradient stream lines in QTAIM rendering (down, both, up)')

  ctm = p.add_argument_group('charge transfer')
  ctm.add_argument('--omega', action='store_true',
                   help='compute and print the Löwdin Ω_AB electron-hole correlation matrix and exciton descriptors')
  ctm.add_argument('--fragments', metavar='SPEC', default=None,
                   help='atom grouping for Ω_AB analysis: atoms (default), heavy (non-H + bonded H), elements, '
                        'or semicolon-separated fragment specs such as "Vinyl = C1,C2,H6-H8; NO2 = N3,O4,O5"')
  ctm.add_argument('--omega-raw', action='store_true',
                   help='use unnormalized Ω_AB weights instead of percentages of Ω in --omega, --omega-csv, and --omega-png')
  ctm.add_argument('--omega-palette', choices=('Blue', 'Viridis', 'Heat', 'Gray'), default='Blue',
                   help='color palette for --omega-png (default: Blue)')
  ctm.add_argument('--no-omega-values', action='store_true',
                   help='hide numerical values inside matrix cells in --omega-png')

  misc = p.add_argument_group('miscellaneous')
  misc.add_argument('--backend', choices=('auto', 'numpy', 'numba', 'cupy', 'torch', 'cpu', 'gpu'), help='computation backend')
  misc.add_argument('--threads', type=int, metavar='N', help='number of threads')
  misc.add_argument('--defaults', action='store_true', help='ignore the settings saved by the GUI')
  misc.add_argument('-q', '--quiet', action='store_true', help='do not print progress information')
  misc.add_argument('--debug', action='store_true',
                    help='show non-error diagnostic messages from Qt, VTK and Python (also works in GUI mode)')
  return p


_SUBSET_SPECS = frozenset(('all', 'active', 'occupied', 'frontier', 'around_zero', 'around-zero'))


# Expand an orbital specification into a list of items:
# ('orbital', index) or ('density', kind) or ('field', name) or ('qtaim', 'qtaim')
def expand_spec(session, spec, default_mosaic=False, sorted_orbs=False):
  items = []
  if (spec is None):
    if default_mosaic:
      return [('orbital', idx) for idx in session.mosaic_orbitals(None, sorted=sorted_orbs)]
    if session.is_grid:
      return [('orbital', 1)]
    try:
      return [('orbital', session.homo())]
    except Exception:
      return [('orbital', 1)]
  for part in str(spec).split(','):
    part = part.strip().lower()
    if (not part):
      continue
    if (part == 'qtaim'):
      items.append(('qtaim', 'qtaim'))
    elif (part in _SUBSET_SPECS):
      items.extend(('orbital', idx) for idx in session.mosaic_orbitals(part, sorted=sorted_orbs))
    elif (part in _DENSITY_SPECS):
      items.append(('density', _DENSITY_SPECS[part]))
    elif (part in _FIELD_SPECS):
      items.append(('field', _FIELD_SPECS[part]))
    elif ('-' in part) and (not part.startswith(('homo', 'lumo', '-'))):
      a, b = part.split('-', 1)
      lo, hi = int(a), int(b)
      items.extend(('orbital', i) for i in range(lo, hi + 1))
    else:
      items.append(('orbital', session.resolve_orbital(part)))
  return items


def _compute(session, item, grid, atoms=None, nci_cutoff=0.05):
  kind, what = item
  if (kind == 'orbital'):
    return session.orbital(what, grid)
  if (kind == 'density'):
    if (what in ('conditional_hole', 'conditional_particle')):
      if (atoms is None) or (not str(atoms).strip()):
        import pegamoid.api as pg
        raise pg.PegamoidError('--atoms is required for {0}'.format(what.replace('_', '-')))
      return session.density(grid, kind=what, atoms=atoms)
    return session.density(grid, kind=what)
  if (what == 'nci'):
    cut = float(nci_cutoff) if ((nci_cutoff is not None) and (float(nci_cutoff) > 0.0)) else None
    return session.nci(grid, rho_cutoff=cut)
  return getattr(session, what)(grid)


def _fmt_name(template, session, item, vol, multi):
  fields = {
    'orbital': (str(vol.index) if (vol.index is not None) else str(item[1])),
    'set': str(session.set or '').replace(' ', '_').replace('(', '').replace(')', '').replace(',', ''),
    'root': '-'.join(str(r) for r in session.root) if isinstance(session.root, tuple) else str(session.root),
    'spin': str(session.spin or ''),
    'sym': str(vol.sym or ''),
  }
  name = template
  for k, v in fields.items():
    name = name.replace('{' + k + '}', v)
  if multi and (name == template):
    base, ext = os.path.splitext(template)
    name = '{0}_{1}{2}'.format(base, fields['orbital'], ext)
  return name


def _format_cli_dipole(dip):
  vd = dip.vector_debye
  if dip.is_complex:
    vec_s = 'Re [{0:+.3f}, {1:+.3f}, {2:+.3f}] Im [{3:+.3f}, {4:+.3f}, {5:+.3f}] D'.format(
      float(vd.real[0]), float(vd.real[1]), float(vd.real[2]),
      float(vd.imag[0]), float(vd.imag[1]), float(vd.imag[2]),
    )
  else:
    vr = vd.real
    vec_s = '[{0:+.3f}, {1:+.3f}, {2:+.3f}] D'.format(float(vr[0]), float(vr[1]), float(vr[2]))
  return '{0}  {1}'.format(dip.summary, vec_s)


def print_listing(session, out=None, filter_spec=None, dipole_mode=None):
  out = sys.stdout if (out is None) else out
  has_filter = (filter_spec is not None) and bool(str(filter_spec).strip())
  if session.is_grid and has_filter:
    session.filter_orbitals(filter_spec)
  if (dipole_mode is None):
    list_dip = session.dipole(mode='file') if session.data.has_file_dipole_available() else None
  elif (dipole_mode == 'none'):
    list_dip = None
  else:
    list_dip = session.dipole(mode=dipole_mode)
  print('Source: {0}'.format(session.source), file=out)
  if session.is_grid:
    print('Grid: {0} points{1}'.format('x'.join(str(n) for n in session.data.ngrid),
                                      ' (periodic)' if session.is_periodic else ''), file=out)
    if (list_dip is not None):
      print(_format_cli_dipole(list_dip), file=out)
    print('Volumes:', file=out)
    for o in session.orbitals:
      print('  {0:4d}  {1}'.format(o.index, o.label), file=out)
    return
  shown_orbs = session.filter_orbitals(filter_spec) if has_filter else session.orbitals
  comp = session.data.compute_mo_compositions(mo_list=session._mo)
  summaries = comp['summaries']
  print('Sets:', file=out)
  for d in session.sets:
    print('  {0}'.format(d), file=out)
    if (d in ('AO', u'Löwdin AO')):
      continue
    for k, lbl in session.roots(d):
      print('      root {0!s:8}  {1}'.format(','.join(map(str, k)) if isinstance(k, tuple) else k, lbl), file=out)
  print('Current selection: set={0!r} root={1!r} spin={2!r}'.format(session.set, session.root, session.spin), file=out)
  if session.spins:
    print('Spins: {0}'.format(', '.join(session.spins)), file=out)
  kinds = session.density_kinds()
  if kinds:
    print('Density kinds: {0}'.format(', '.join(kinds)), file=out)
  if (list_dip is not None):
    print(_format_cli_dipole(list_dip), file=out)
  if has_filter:
    print('Orbitals matching {0!r} ({1} of {2}):'.format(
      str(filter_spec).strip(), len(shown_orbs), len(session.orbitals)), file=out)
  else:
    print('Orbitals ({0}):'.format(len(shown_orbs)), file=out)
  print(u'  {0:>4}  {1:>5}  {2:>14}  {3:>10}  {4:4}  {5}'.format('#', 'sym', 'energy', 'occup', 'type', u'Löwdin'), file=out)
  try:
    homo = session.homo()
  except Exception:
    homo = None
  for o in shown_orbs:
    mark = ' <- HOMO' if (o.index == homo) else ''
    cplx = ' (complex)' if o.is_complex else ''
    low_str = summaries[o.index - 1] if (0 <= o.index - 1 < len(summaries)) else ''
    low_s = ('  ' + low_str) if low_str else ''
    print('  {0:4d}  {1:>5}  {2:14.6f}  {3:10.6f}  {4:4}{5}{6}{7}'.format(
      o.index, o.sym, o.energy, o.occupation, o.type, low_s, cplx, mark), file=out)


_SIGNED_VALUE_OPTS = frozenset(('--camera', '--cell-shift', '--color-range', '--grid', '--nci-cutoff', '--rotate', '--view'))
_DIPOLE_CLI_MODES = frozenset(('auto', 'file', 'computed', 'none'))
_GRADIENT_CLI_DIRS = frozenset(('down', 'both', 'up', 'none'))
_MOSAIC_USE_PNG = '__PNG__'


def print_qtaim_listing(qtaim_res, out=None):
  out = sys.stdout if (out is None) else out
  counts = qtaim_res.get('counts') or {}
  print(
    'QTAIM ({0}): NCP={1} NNA={2} BCP={3} RCP={4} CCP={5}  PH={6}  electrons={7:.4f}'.format(
      qtaim_res.get('label', ''),
      counts.get('NCP', 0), counts.get('NNA', 0), counts.get('BCP', 0),
      counts.get('RCP', 0), counts.get('CCP', 0),
      qtaim_res.get('poincare_hopf', 0),
      float(qtaim_res.get('total_electrons') or 0.0),
    ),
    file=out,
  )
  cps = qtaim_res.get('critical_points') or ()
  if cps:
    print(u'  {0:>4}  {1:4}  {2:<16}  {3:>12}  {4:>14}  {5:>10}  {6:>10}'.format(
      '#', 'type', 'label', 'rho', 'laplacian', 'ellipt.', 'N(Omega)'), file=out)
    for cp in cps:
      el_s = '{0:10.4f}'.format(cp['ellipticity']) if (cp.get('ellipticity') is not None) else '         -'
      ne_s = '{0:10.4f}'.format(cp['electrons']) if (cp.get('electrons') is not None) else '         -'
      lbl_s = str(cp.get('label', '')) + (' [ECP]' if cp.get('ecp_core') else '')
      print('  {0:4d}  {1:4}  {2:<16}  {3:12.5e}  {4:14.5e}  {5}  {6}'.format(
        int(cp.get('index', 0)), cp['type'], lbl_s[:16],
        float(cp['rho']), float(cp['laplacian']), el_s, ne_s), file=out)
  for w_msg in (qtaim_res.get('warnings') or ()):
    print('  Warning: {0}'.format(w_msg), file=out)


def print_omega_listing(om_res, raw=False, out=None):
  out = sys.stdout if (out is None) else out
  print(u'Charge-transfer analysis ({0}, grouping={1}):'.format(
    om_res.get('title') or 'Transition', om_res['grouping']), file=out)
  print('  ' + om_res['summary'], file=out)
  labels = list(om_res['labels'])
  frags = list(om_res['fragments'])
  n = len(labels)
  if (n == 0):
    return
  mat = (om_res['matrix'] if raw else (100.0 * om_res['normalized']))
  row_tot = (om_res['hole_populations'] if raw else (100.0 * om_res['hole_fractions']))
  col_tot = (om_res['particle_populations'] if raw else (100.0 * om_res['particle_fractions']))
  grand_tot = (om_res['omega'] if raw else (100.0 if (om_res['omega'] > 0.0) else 0.0))
  unit_note = u'raw Ω_AB' if raw else u'% of Ω'
  col_w = max(7, min(14, max(len(lbl) for lbl in labels) + 1))
  row_w = max(10, min(18, max(len(lbl) for lbl in labels)))
  print(u'  Ω_AB matrix ({0}; rows = Hole A, cols = Particle B):'.format(unit_note), file=out)
  hdr = '  {0:<{rw}}  {1}  {2:>{cw}}'.format(
    'Hole \\ Part',
    ' '.join('{0:>{cw}}'.format(lbl[:col_w], cw=col_w) for lbl in labels),
    'q_h', rw=row_w, cw=col_w,
  )
  print(hdr, file=out)
  v_fmt = '{0:{cw}.4f}' if raw else '{0:{cw}.1f}'
  for r in range(n):
    vals_s = ' '.join(v_fmt.format(float(mat[r, c]), cw=col_w) for c in range(n))
    print('  {0:<{rw}}  {1}  {2}'.format(
      labels[r][:row_w], vals_s, v_fmt.format(float(row_tot[r]), cw=col_w), rw=row_w), file=out)
  tot_s = ' '.join(v_fmt.format(float(col_tot[c]), cw=col_w) for c in range(n))
  print('  {0:<{rw}}  {1}  {2}'.format(
    'q_p', tot_s, v_fmt.format(float(grand_tot), cw=col_w), rw=row_w), file=out)
  if (om_res['grouping'] != 'atoms'):
    print('  Fragments: ' + '; '.join('{0} = [{1}]'.format(fd['label'], fd['spec']) for fd in frags), file=out)


def _normalize_signed_argv(argv):
  args = list(sys.argv[1:] if (argv is None) else argv)
  has_png_opt = any((x == '--png') or x.startswith('--png=') for x in args)
  out = []
  i = 0
  while (i < len(args)):
    a = args[i]
    if (a == '--'):
      out.extend(args[i:])
      break
    if (a == '--dipole'):
      if (
        (i + 1 < len(args))
        and (not args[i + 1].startswith('-'))
        and (args[i + 1].strip().lower() in _DIPOLE_CLI_MODES)
        and (not os.path.exists(args[i + 1]))
      ):
        out.append('--dipole={0}'.format(args[i + 1].strip().lower()))
        i += 2
      else:
        out.append('--dipole=auto')
        i += 1
      continue
    if (a == '--gradient'):
      if (
        (i + 1 < len(args))
        and (not args[i + 1].startswith('-'))
        and (args[i + 1].strip().lower() in _GRADIENT_CLI_DIRS)
        and (not os.path.exists(args[i + 1]))
      ):
        out.append('--gradient={0}'.format(args[i + 1].strip().lower()))
        i += 2
      else:
        out.append('--gradient=both')
        i += 1
      continue
    if (a == '--mosaic'):
      nxt = args[i + 1] if (i + 1 < len(args)) else None
      if (nxt is None) or nxt.startswith('-'):
        out.append('--mosaic={0}'.format(_MOSAIC_USE_PNG))
        i += 1
      elif has_png_opt and os.path.exists(nxt) and (not nxt.lower().endswith('.png')):
        out.append('--mosaic={0}'.format(_MOSAIC_USE_PNG))
        i += 1
      else:
        out.append('--mosaic={0}'.format(nxt))
        i += 2
      continue
    if (a in _SIGNED_VALUE_OPTS) and (i + 1 < len(args)) and (not args[i + 1].startswith('--')):
      out.append('{0}={1}'.format(a, args[i + 1]))
      i += 2
    else:
      out.append(a)
      i += 1
  return out


def run(argv=None):
  import pegamoid.api as pg
  parser = build_parser()
  args = parser.parse_args(_normalize_signed_argv(argv))
  if not (args.info or args.list or args.cube or args.png or args.mosaic or args.qtaim_csv or args.omega or args.omega_csv or args.omega_png):
    parser.error(
      'one of --info, --list, --cube, --png, --mosaic, --qtaim-csv, --omega, --omega-csv or --omega-png '
      'is required for headless operation'
    )
  mosaic_via_png = (args.mosaic == _MOSAIC_USE_PNG)
  if mosaic_via_png and (not args.png):
    parser.error('--mosaic without an output filename requires --png OUT')
  mosaic_out = args.png if mosaic_via_png else args.mosaic
  indiv_png = None if mosaic_via_png else args.png
  eff_size = args.size if (args.size is not None) else [800, 600]
  eff_tile_size = args.tile_size if (args.tile_size is not None) else (args.size[1] if (args.size is not None) else None)

  use_settings = not args.defaults
  log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr))
  prev_debug = _pegamoid._DEBUG_MODE
  eff_debug = bool(args.debug) or _pegamoid.is_debug()
  _pegamoid.set_debug(eff_debug)
  warn_ctx = warnings.catch_warnings()
  warn_ctx.__enter__()
  if (not eff_debug):
    warnings.filterwarnings('ignore')
  try:
    cam_parsed = pg.parse_camera(args.camera) if (args.camera is not None) else None
    grid_parsed = pg.parse_grid(args.grid) if (args.grid is not None) else None
    summary = pg.set_compute(backend=args.backend, threads=args.threads, use_settings=use_settings)
    pg._COMPUTE_SET = True
    log('Compute: {0}'.format(summary))
    session = pg.load(*args.files, pair=args.pair, use_settings=use_settings)
    if (grid_parsed is not None) and session.is_grid:
      raise pg.PegamoidError('--grid cannot be used with a precomputed grid file')
    if (args.set is not None) or (args.root is not None) or (args.spin is not None):
      session.select(set=args.set, root=args.root, spin=args.spin)
    if (args.cell_shift is not None):
      session.shift_cell(args.cell_shift)

    want_qtaim_flag = bool(
      args.qtaim or args.qtaim_csv or args.qtaim_basins or args.qtaim_color_basins or (args.qtaim_highlight is not None)
    )
    want_omega_flag = bool(
      args.omega or args.omega_csv or args.omega_png or (args.list and (args.fragments is not None))
    )
    if (args.fragments is not None) and (not want_omega_flag):
      raise pg.PegamoidError('--fragments requires --omega, --omega-csv, --omega-png or --list')
    need_3d_grid = bool(args.cube or indiv_png or mosaic_out or want_qtaim_flag or (str(args.orbital or '').strip().lower() == 'qtaim'))
    if session.is_grid or (not need_3d_grid):
      grid = None
    elif (grid_parsed is not None):
      grid = grid_parsed
    else:
      grid = session.grid(points=args.points, box=args.box, clearance=args.clearance, align=args.align)

    omega_res = None
    def _get_omega():
      nonlocal omega_res
      if (omega_res is None):
        omega_res = session.charge_transfer(fragments=args.fragments)
      return omega_res

    def _fmt_session_name(template):
      fields = {
        'set': str(session.set or '').replace(' ', '_').replace('(', '').replace(')', '').replace(',', ''),
        'root': '-'.join(str(r) for r in session.root) if isinstance(session.root, tuple) else str(session.root),
        'spin': str(session.spin or ''),
      }
      out_s = template
      for k, v in fields.items():
        out_s = out_s.replace('{' + k + '}', v)
      return out_s

    qtaim_res = None
    def _get_qtaim(for_render=False):
      nonlocal qtaim_res
      need_b = bool(args.qtaim_basins or (args.qtaim_highlight is not None))
      p_spec = args.qtaim_paths if (for_render or (args.qtaim_paths != 'all')) else True
      if (qtaim_res is None):
        if (grid is not None):
          log('Grid: {0} points'.format('x'.join(str(n) for n in grid.shape)))
        log('Computing QTAIM topology (accuracy={0})...'.format(args.accuracy))
        qtaim_res = session.qtaim(
          grid=grid, accuracy=args.accuracy, paths=p_spec, basins=need_b,
          filter_ecp_cores=(not args.no_filter_ecp),
        )
        for w_msg in (qtaim_res.get('warnings') or ()):
          print('pegamoid: warning: {0}'.format(w_msg), file=sys.stderr)
      return qtaim_res

    if args.info:
      print(session.info().to_text())
      if not (args.list or args.cube or indiv_png or mosaic_out or args.qtaim_csv or args.omega or args.omega_csv or args.omega_png):
        return 0
      if args.list or args.omega:
        print()

    if args.list:
      print_listing(session, filter_spec=args.filter, dipole_mode=args.dipole)
      if want_qtaim_flag or (str(args.orbital or '').strip().lower() == 'qtaim'):
        print_qtaim_listing(_get_qtaim(for_render=False))
      if args.omega or (args.fragments is not None):
        print_omega_listing(_get_omega(), raw=args.omega_raw)
      if not (args.cube or indiv_png or mosaic_out or args.qtaim_csv or args.omega_csv or args.omega_png):
        return 0
    elif args.omega:
      print_omega_listing(_get_omega(), raw=args.omega_raw)
      if not (args.cube or indiv_png or mosaic_out or args.qtaim_csv or args.omega_csv or args.omega_png):
        return 0

    if args.omega_csv:
      fn_csv = _fmt_session_name(args.omega_csv)
      _get_omega().write_csv(fn_csv, normalized=(not args.omega_raw))
      log('Wrote {0}'.format(fn_csv))
    if args.omega_png:
      fn_png = _fmt_session_name(args.omega_png)
      om_sz = tuple(args.size) if (args.size is not None) else (920, 820)
      _get_omega().render_png(
        fn_png, normalized=(not args.omega_raw), palette=args.omega_palette,
        show_values=(not args.no_omega_values), size=om_sz, transparent=args.transparent,
      )
      log('Wrote {0}'.format(fn_png))
    if (args.omega_csv or args.omega_png) and not (args.cube or indiv_png or mosaic_out or args.qtaim_csv):
      return 0

    if args.qtaim_csv:
      q = _get_qtaim(for_render=False)
      q.write_csv(args.qtaim_csv)
      log('Wrote {0}'.format(args.qtaim_csv))
      if not (args.cube or indiv_png or mosaic_out):
        return 0

    # Pure `--qtaim --png OUT` without `--orbital` renders the QTAIM scene directly
    if want_qtaim_flag and (args.orbital is None) and indiv_png and (not args.cube) and (not mosaic_out):
      items = [('qtaim', 'qtaim')]
    else:
      eff_sorted = bool(args.sorted) if (args.sorted is not None) else bool(pg.get_appearance(use_settings).sorted)
      has_filter = (args.filter is not None) and bool(str(args.filter).strip())
      if has_filter:
        matched_infos = session.filter_orbitals(args.filter)
        if (args.orbital is None):
          items = [('orbital', o.index) for o in matched_infos]
        else:
          raw_items = expand_spec(session, args.orbital, default_mosaic=bool(mosaic_out), sorted_orbs=eff_sorted)
          if any((k != 'orbital') for k, _ in raw_items):
            raise pg.PegamoidError('--filter can only be used with orbital selections, not densities or fields')
          matched_set = {o.index for o in matched_infos}
          items = [it for it in raw_items if (it[1] in matched_set)]
        if (not items):
          raise pg.PegamoidError('No orbitals matched filter {0!r}'.format(args.filter))
      else:
        items = expand_spec(
          session, args.orbital,
          default_mosaic=bool(mosaic_out and (not args.cube) and (not indiv_png)),
          sorted_orbs=eff_sorted,
        )

    if (args.atoms is not None) and (not any((k == 'density') and (w in ('conditional_hole', 'conditional_particle')) for k, w in items)):
      raise pg.PegamoidError('--atoms can only be used with --orbital conditional-hole or conditional-particle')
    if (grid is not None) and (qtaim_res is None):
      log('Grid: {0} points'.format('x'.join(str(n) for n in grid.shape)))

    # Handle mosaic rendering when requested
    if mosaic_out:
      if any((k == 'qtaim') for k, _ in items):
        raise pg.PegamoidError('--mosaic cannot be combined with --orbital qtaim (use --molecule qtaim to draw QTAIM bonds inside mosaic tiles)')
      eff_sorted = bool(args.sorted) if (args.sorted is not None) else None
      all_orbs = all((k == 'orbital') for k, _ in items)
      if all_orbs:
        orb_indices = [w for _, w in items] if ((args.orbital is not None) or bool(args.filter)) else None
        log('Rendering mosaic to {0}...'.format(mosaic_out))
        session.render_mosaic(
          mosaic_out, orbitals=orb_indices, grid=grid, columns=args.columns, tile_size=eff_tile_size,
          sorted=eff_sorted, isovalue=(0.05 if (args.isovalue is None) else args.isovalue),
          sign=args.sign, component=args.component, transparent=args.transparent, view=args.view,
          rotate=args.rotate, zoom=args.zoom, camera=cam_parsed, molecule=args.molecule,
          names=args.names, box=args.box_outline, nodes=args.nodes, opacity=args.opacity,
          cells=args.cells, panel=args.panel, use_settings=use_settings,
        )
      else:
        m_vols = [_compute(session, it, grid, atoms=args.atoms, nci_cutoff=args.nci_cutoff) for it in items]
        log('Rendering mosaic ({0} tiles) to {1}...'.format(len(m_vols), mosaic_out))
        pg.render_mosaic(
          m_vols, mosaic_out, columns=args.columns, tile_size=eff_tile_size,
          isovalue=args.isovalue, sign=args.sign, component=args.component,
          transparent=args.transparent, view=args.view, rotate=args.rotate, zoom=args.zoom,
          camera=cam_parsed, molecule=args.molecule, names=args.names, box=args.box_outline,
          nodes=args.nodes, opacity=args.opacity, cells=args.cells, panel=args.panel,
          use_settings=use_settings,
        )
      log('Wrote {0}'.format(mosaic_out))
      if not (args.cube or indiv_png):
        return 0

    multi = (len(items) > 1)
    color = None
    eff_palette = args.palette
    if args.color_by:
      cb_low = args.color_by.strip().lower()
      if (cb_low == 'esp'):
        log('Computing ESP for surface coloring...')
        color = session.esp(grid)
      elif (cb_low in ('sign-lambda2-rho', 'sign_lambda2_rho')):
        color = session._field().evaluate_sign_lambda2_rho
        if (eff_palette is None):
          eff_palette = 'Blue-Green-Red'
      elif (cb_low == 'none'):
        color = 'none'
      else:
        color = args.color_by
    for item in items:
      if (item[0] == 'qtaim'):
        if args.cube:
          raise pg.PegamoidError('QTAIM topology is not a volumetric scalar field and cannot be saved with --cube (use --png or --qtaim-csv)')
        if indiv_png:
          q = _get_qtaim(for_render=True)
          fn = _fmt_name(indiv_png, session, item, type('_Dummy', (), {'index': 'qtaim', 'sym': ''})(), multi)
          q.render_png(
            fn, cps=args.qtaim_cps, paths=args.qtaim_paths,
            basins=bool(args.qtaim_basins or (args.qtaim_highlight is not None)),
            clip_basins=args.qtaim_clip, basin_opacity=args.basin_opacity,
            highlight_basin=args.qtaim_highlight,
            color_by_basin=bool(args.qtaim_color_basins),
            cp_labels=args.qtaim_labels,
            glyph_scale=args.qtaim_scale, surface=(not args.no_surface),
            isovalue=(0.05 if (args.isovalue is None) else args.isovalue),
            opacity=(0.40 if (args.opacity is None) else args.opacity),
            gradient=(False if (args.gradient in (None, 'none')) else args.gradient),
            size=eff_size, transparent=args.transparent, view=args.view,
            rotate=args.rotate, zoom=args.zoom, camera=cam_parsed,
            box=args.box_outline, cells=args.cells, panel=args.panel,
            use_settings=use_settings,
          )
          log('Wrote {0}'.format(fn))
        continue
      log('Computing {0} {1}...'.format(*item))
      vol = _compute(session, item, grid, atoms=args.atoms, nci_cutoff=args.nci_cutoff)
      if args.cube:
        fn = _fmt_name(args.cube, session, item, vol, multi)
        vol.write_cube(fn, component=args.component)
        log('Wrote {0}'.format(fn))
      if indiv_png:
        fn = _fmt_name(indiv_png, session, item, vol, multi)
        vol.render_png(
          fn, isovalue=args.isovalue, sign=args.sign, component=args.component, size=eff_size,
          transparent=args.transparent, view=args.view, rotate=args.rotate, zoom=args.zoom,
          camera=cam_parsed, molecule=args.molecule, names=args.names, box=args.box_outline,
          nodes=args.nodes, dipole=args.dipole, opacity=args.opacity, color_by=color,
          color_range=args.color_range, palette=eff_palette, cells=args.cells, panel=args.panel,
          use_settings=use_settings,
        )
        log('Wrote {0}'.format(fn))
  except (pg.PegamoidError, ValueError, FileNotFoundError, KeyError, IndexError) as e:
    print('pegamoid: error: {0}'.format(e), file=sys.stderr)
    return 1
  finally:
    warn_ctx.__exit__(None, None, None)
    _pegamoid.set_debug(prev_debug)
  return 0


def main(argv=None):
  sys.exit(run(argv))
