################################################################################
# Command-line (headless) interface for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import argparse
import os
import sys

from pegamoid import __appname__, __version__

_EXPORT_OPTIONS = ('--cube', '--png', '--list')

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
    description='{0} {1}: orbital viewer. Without --cube, --png or --list, the graphical interface is opened '
                'with the given files. With any of these options, volumes are computed and saved without the GUI.'.format(__appname__, __version__),
    epilog='Output file names can contain the placeholders {orbital}, {set}, {root}, {spin} and {sym}, '
           'e.g. --orbital 20-25 --png "mo_{orbital}.png".',
  )
  p.add_argument('files', nargs='+', metavar='FILE', help='input files (1 to 3, as for the GUI)')
  p.add_argument('--version', action='version', version='{0} {1}'.format(__appname__, __version__))

  out = p.add_argument_group('output')
  out.add_argument('--list', action='store_true', help='list available orbital sets, roots and orbitals and exit')
  out.add_argument('--cube', metavar='OUT', help='write a cube file')
  out.add_argument('--png', metavar='OUT', help='render an isosurface to a PNG file')

  sel = p.add_argument_group('selection')
  sel.add_argument('--set', metavar='SET', help='orbital set as in the GUI "Set" selector, e.g. "State", "Difference (SO)" (default: State)')
  sel.add_argument('--root', metavar='N', help='root/state number, or "N,M" for differences and transitions')
  sel.add_argument('--spin', choices=('alpha', 'beta', 'hole', 'particle'), help='spin (or transition) orbital set')
  sel.add_argument('--orbital', metavar='SPEC', default=None,
                   help='what to compute: orbital index, range "10-15", list "3,7", homo, lumo, homo-1, lumo+2, '
                        'or one of: density, unpaired, spin, difference, attachment, detachment, transition, hole, '
                        'particle, unrelaxed, conditional-hole, conditional-particle, esp, laplacian, elf, lol, '
                        'nci (or rdg), iri, sign-lambda2-rho '
                        '(default: HOMO, or the first volume of grid files)')
  sel.add_argument('--nci-cutoff', type=float, default=0.05, metavar='RHO',
                   help='high-density cutoff in a.u. for nci/rdg (default: 0.05; <= 0 disables cutoff)')
  sel.add_argument('--atoms', metavar='ATOMS', default=None,
                   help='reference atoms for conditional-hole / conditional-particle densities, '
                        'e.g. "1-4,7", "C1,O2" or "C"')
  sel.add_argument('--filter', metavar='SPEC', default=None,
                   help='filter orbitals by Löwdin atomic/l-shell composition, '
                        'e.g. "Ni d >= 30%%", "C1-C4 p", "O", "Bi p + O p >= 60%%" '
                        '(default threshold when omitted: 20%%)')
  sel.add_argument('--component', choices=('auto', 'abs', 're', 'im'), default='auto',
                   help='part of complex volumes to write/draw (default: auto)')
  sel.add_argument('--pair', choices=('auto', 'never'), default='auto',
                   help='pair real/imaginary companion files automatically (default: auto)')

  grd = p.add_argument_group('grid')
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
  ren.add_argument('--size', metavar='WxH', type=lambda t: [int(v) for v in _floats(t, 2, 'size')], default=[800, 600],
                   help='image size in pixels (default: 800x600)')
  ren.add_argument('--transparent', action='store_true', help='transparent background')
  ren.add_argument('--view', choices=('x', 'y', 'z', '-x', '-y', '-z'), default='z', help='viewing direction (default: z)')
  ren.add_argument('--rotate', metavar='AZ,EL', type=lambda t: _floats(t, 2, 'rotate'), help='rotate the view (degrees)')
  ren.add_argument('--zoom', type=float, default=1.0, metavar='F', help='zoom factor')
  ren.add_argument('--camera', metavar='SPEC',
                   help='camera pose overriding --view, e.g. as copied by "View > Copy camera" '
                        '(pos=X,Y,Z:focal=X,Y,Z:up=X,Y,Z:scale=S:angle=A:proj=persp|ortho)')
  ren.add_argument('--molecule', choices=('balls', 'sticks', 'nuclei', 'none'), help='molecule representation')
  ren.add_argument('--names', action='store_true', default=None, help='show atom names')
  ren.add_argument('--dipole', nargs='?', const='auto', default=None,
                   choices=('auto', 'file', 'computed', 'none'), metavar='MODE',
                   help='show the dipole or transition dipole vector: file (stored in input file), '
                        'computed (analytical or grid integral), auto (file if stored, else computed; '
                        'default when --dipole is given without argument), or none')
  ren.add_argument('--box-outline', action='store_true', default=None, help='show the grid box')
  ren.add_argument('--nodes', action='store_true', default=None, help='show the nodal surface')
  ren.add_argument('--panel', action='store_true', help='show the description panel')
  ren.add_argument('--color-by', metavar='esp|sign-lambda2-rho|none|FILE',
                   help='color the surface by esp, sign-lambda2-rho, none (flat color), or a grid file '
                        '(nci and iri are colored by sign-lambda2-rho by default)')
  ren.add_argument('--color-range', metavar='MIN,MAX', type=lambda t: _floats(t, 2, 'color range'), help='range for --color-by')
  ren.add_argument('--palette', choices=('Red-White-Blue', 'Blue-Green-Red', 'Rainbow', 'Texture'), default=None,
                   help='palette for surface coloring (default: Blue-Green-Red for nci/iri/sign-lambda2-rho, Red-White-Blue otherwise)')
  ren.add_argument('--cells', metavar='A,B,C', type=lambda t: [int(v) for v in _floats(t, 3, 'cells')], default=[1, 1, 1],
                   help='number of periodic cells to draw')

  misc = p.add_argument_group('miscellaneous')
  misc.add_argument('--backend', choices=('auto', 'numpy', 'numba', 'cupy', 'torch', 'cpu', 'gpu'), help='computation backend')
  misc.add_argument('--threads', type=int, metavar='N', help='number of threads')
  misc.add_argument('--defaults', action='store_true', help='ignore the settings saved by the GUI')
  misc.add_argument('-q', '--quiet', action='store_true', help='do not print progress information')
  return p


# Expand an orbital specification into a list of items: ('orbital', index) or ('density', kind) or ('field', name)
def expand_spec(session, spec):
  items = []
  if (spec is None):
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
    if (part in _DENSITY_SPECS):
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


_SIGNED_VALUE_OPTS = frozenset(('--camera', '--cell-shift', '--color-range', '--nci-cutoff', '--rotate', '--view'))
_DIPOLE_CLI_MODES = frozenset(('auto', 'file', 'computed', 'none'))


def _normalize_signed_argv(argv):
  args = list(sys.argv[1:] if (argv is None) else argv)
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
  if not (args.list or args.cube or args.png):
    parser.error('one of --list, --cube or --png is required for headless operation')
  use_settings = not args.defaults
  log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr))
  try:
    cam_parsed = pg.parse_camera(args.camera) if (args.camera is not None) else None
    summary = pg.set_compute(backend=args.backend, threads=args.threads, use_settings=use_settings)
    pg._COMPUTE_SET = True
    log('Compute: {0}'.format(summary))
    session = pg.load(*args.files, pair=args.pair, use_settings=use_settings)
    if (args.set is not None) or (args.root is not None) or (args.spin is not None):
      session.select(set=args.set, root=args.root, spin=args.spin)
    if (args.cell_shift is not None):
      session.shift_cell(args.cell_shift)
    if args.list:
      print_listing(session, filter_spec=args.filter, dipole_mode=args.dipole)
      if not (args.cube or args.png):
        return 0
    has_filter = (args.filter is not None) and bool(str(args.filter).strip())
    if has_filter:
      matched_infos = session.filter_orbitals(args.filter)
      if (args.orbital is None):
        items = [('orbital', o.index) for o in matched_infos]
      else:
        raw_items = expand_spec(session, args.orbital)
        if any((k != 'orbital') for k, _ in raw_items):
          raise pg.PegamoidError('--filter can only be used with orbital selections, not densities or fields')
        matched_set = {o.index for o in matched_infos}
        items = [it for it in raw_items if (it[1] in matched_set)]
      if (not items):
        raise pg.PegamoidError('No orbitals matched filter {0!r}'.format(args.filter))
    else:
      items = expand_spec(session, args.orbital)
    if (args.atoms is not None) and (not any((k == 'density') and (w in ('conditional_hole', 'conditional_particle')) for k, w in items)):
      raise pg.PegamoidError('--atoms can only be used with --orbital conditional-hole or conditional-particle')
    grid = None if session.is_grid else session.grid(points=args.points, box=args.box, clearance=args.clearance, align=args.align)
    if (grid is not None):
      log('Grid: {0} points'.format('x'.join(str(n) for n in grid.shape)))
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
      log('Computing {0} {1}...'.format(*item))
      vol = _compute(session, item, grid, atoms=args.atoms, nci_cutoff=args.nci_cutoff)
      if args.cube:
        fn = _fmt_name(args.cube, session, item, vol, multi)
        vol.write_cube(fn, component=args.component)
        log('Wrote {0}'.format(fn))
      if args.png:
        fn = _fmt_name(args.png, session, item, vol, multi)
        vol.render_png(
          fn, isovalue=args.isovalue, sign=args.sign, component=args.component, size=args.size,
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
  return 0


def main(argv=None):
  sys.exit(run(argv))
