################################################################################
# OpenMolcas HDF5 reader, lazy state provider, and writer for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import re
import contextlib
import h5py
import numpy as np

from pegamoid import __appname__, __version__
from pegamoid.orbitals import Orbitals, SourceInfo, maxZ, symmult, clean_center_label
from pegamoid.fileio.base import BaseStateProvider, ReaderSpec, WriterSpec

_HDF5_MAGIC = b'\x89HDF\r\n\x1a\n'


# Get a reasonable step size for chunked HDF5 datasets
def _get_step(data, name):
  if (data.chunks is not None):
    if np.any(data.chunks[:-1] != data.shape[:-1]):
      raise RuntimeError('Unsupported chunking for {0}'.format(name))
    return 10 * data.chunks[-1]
  return 1000


def detect_hdf5(filepath, head_bytes):
  if head_bytes.startswith(_HDF5_MAGIC):
    return True
  if (len(head_bytes) >= 512):
    try:
      return bool(h5py.is_hdf5(filepath))
    except Exception:
      return False
  return False


class Hdf5StateProvider(BaseStateProvider):

  def __init__(self, filepath, N_bas):
    self.filepath = filepath
    self.N_bas = [int(n) for n in N_bas]
    self._ao_overlap_blocks = None

  def _open(self, _ctx=None):
    if (_ctx is not None):
      return contextlib.nullcontext(_ctx)
    return h5py.File(self.filepath, 'r')

  def get_ao_overlap_blocks(self, _ctx=None):
    if (self._ao_overlap_blocks is not None):
      return self._ao_overlap_blocks
    try:
      with self._open(_ctx) as f:
        if ('AO_OVERLAP_MATRIX' in f):
          ovl = np.asarray(f['AO_OVERLAP_MATRIX'][:], dtype=np.float64)
          blocks = []
          pos = 0
          for nb_i in self.N_bas:
            blk = np.reshape(ovl[pos:pos + nb_i * nb_i], (nb_i, nb_i))
            blocks.append(0.5 * (blk + blk.T))
            pos += nb_i * nb_i
          self._ao_overlap_blocks = blocks
          return blocks
    except Exception:
      pass
    return None

  def get_wfa_orbitals(self, root, wfa_orbs, _ctx=None):
    label = wfa_orbs[root]
    with self._open(_ctx) as f:
      occ = f['WFA/DESYM_{0}_OCCUPATIONS'.format(label)][:]
      norb = len(occ)
      vec = np.reshape(f['WFA/DESYM_{0}_VECTORS'.format(label)], (norb, -1))
    return (label, occ, vec)

  def get_state_matrices(self, density, root, wf='SCF', roots=(),
                         base_MO=None, tp_act=(), sdm_available=False, _ctx=None):
    sym = 0
    transpose = False
    sdm = False
    dm = None
    ao_basis = (wf == 'SI')

    if (density == 'State'):
      if (root == 0):
        if (wf == 'SI'):
          algo = 'eigsort'
          n = len(roots) - 1
          with self._open(_ctx) as f:
            tdm = f['SFS_TRANSITION_DENSITIES']
            step = _get_step(tdm, 'TDMs')
            dm = np.zeros(tdm.shape[2])
            diag_idx = np.arange(n)
            for k_start in range(0, tdm.shape[2], step):
              k_end = min(k_start + step, tdm.shape[2])
              sub_block = tdm[:, :, k_start:k_end]
              dm[k_start:k_end] += np.sum(sub_block[diag_idx, diag_idx, :], axis=0)
            if sdm_available:
              tsdm = f['SFS_TRANSITION_SPIN_DENSITIES']
              step = _get_step(tsdm, 'TSDMs')
              sdm = np.zeros(tsdm.shape[2])
              for k_start in range(0, tsdm.shape[2], step):
                k_end = min(k_start + step, tdm.shape[2])
                sub_block = tsdm[:, :, k_start:k_end]
                sdm[k_start:k_end] += np.sum(sub_block[diag_idx, diag_idx, :], axis=0)
          dm /= n
          if sdm_available:
            sdm /= n
        else:
          if sdm_available:
            algo = 'eig'
            dm = np.diag([o['occup'] for o in base_MO[0] if (o['type'] in tp_act)])
            with self._open(_ctx) as f:
              sdm = np.mean(f['SPINDENSITY_MATRIX'], axis=0)
          else:
            return {'algo': 'non'}
      else:
        algo = 'eig'
        with self._open(_ctx) as f:
          if (wf == 'SI'):
            algo += 'sort'
            dm = f['SFS_TRANSITION_DENSITIES'][root - 1, root - 1, :]
            if sdm_available:
              sdm = f['SFS_TRANSITION_SPIN_DENSITIES'][root - 1, root - 1, :]
          else:
            dm = f['DENSITY_MATRIX'][root - 1, :]
            if sdm_available:
              sdm = f['SPINDENSITY_MATRIX'][root - 1, :]
    elif (density == 'Spin'):
      algo = 'eig'
      if (root == 0):
        if (wf == 'SI'):
          algo += 'sort'
          n = len(roots) - 1
          with self._open(_ctx) as f:
            dm = f['SFS_TRANSITION_SPIN_DENSITIES'][0, 0, :]
            for i in range(1, n):
              dm += f['SFS_TRANSITION_SPIN_DENSITIES'][i, i, :]
          dm /= n
        else:
          with self._open(_ctx) as f:
            dm = np.mean(f['SPINDENSITY_MATRIX'], axis=0)
      else:
        with self._open(_ctx) as f:
          if (wf == 'SI'):
            algo += 'sort'
            dm = f['SFS_TRANSITION_SPIN_DENSITIES'][root - 1, root - 1, :]
          else:
            dm = f['SPINDENSITY_MATRIX'][root - 1, :]
    elif (density.split()[0] in ['Difference', 'Transition']):
      r1 = root[0] - 1
      r2 = root[1] - 1
      if (density == 'Difference'):
        algo = 'eig'
        with self._open(_ctx) as f:
          if (wf == 'SI'):
            algo += 'sort'
            dm = f['SFS_TRANSITION_DENSITIES'][r2, r2, :] - f['SFS_TRANSITION_DENSITIES'][r1, r1, :]
            if sdm_available:
              sdm = f['SFS_TRANSITION_SPIN_DENSITIES'][r2, r2, :] - f['SFS_TRANSITION_SPIN_DENSITIES'][r1, r1, :]
          else:
            dm = f['DENSITY_MATRIX'][r2, :] - f['DENSITY_MATRIX'][r1, :]
            if sdm_available:
              sdm = f['SPINDENSITY_MATRIX'][r2, :] - f['SPINDENSITY_MATRIX'][r1, :]
      elif density.startswith('Transition'):
        if (r1 > r2):
          r1, r2 = (r2, r1)
          transpose = True
        algo = 'svd'
        fact = 0
        if ('(alpha)' in density):
          fact = 1
        elif ('(beta)' in density):
          fact = -1
        with self._open(_ctx) as f:
          if (wf == 'SI'):
            st_sym = f.attrs['STATE_IRREPS']
            sym = int(symmult[st_sym[r1] - 1, st_sym[r2] - 1])
            dm = f['SFS_TRANSITION_DENSITIES'][r1, r2, :]
            if (fact != 0):
              dm = (dm + fact * f['SFS_TRANSITION_SPIN_DENSITIES'][r1, r2, :]) / np.sqrt(2)
          else:
            n = r2 * (r2 - 1) // 2 + r1
            dm = f['TRANSITION_DENSITY_MATRIX'][n, :]
            if (fact != 0):
              dm = (dm + fact * f['TRANSITION_SPIN_DENSITY_MATRIX'][n, :]) / np.sqrt(2)
    else:
      return {'algo': 'non'}

    return {
      'algo': algo,
      'dm': dm,
      'sdm': sdm,
      'sym': sym,
      'transpose': transpose,
      'ao_basis': ao_basis,
    }


def _parse_h5_basis(f):
  otype = f.attrs.get('ORBITAL_TYPE', b'').decode('ascii')
  mod = f.attrs.get('MOLCAS_MODULE', b'').decode('ascii')
  title = ': '.join([i for i in [mod, otype] if i])
  sym = f.attrs['NSYM']
  N_bas = [int(n) for n in f.attrs['NBAS']]
  irrep = [i.decode('ascii').strip() for i in f.attrs['IRREP_LABELS']]

  unique_labels = f['CENTER_LABELS'][:]
  unique_center_names = [clean_center_label(l.decode('ascii')) for l in unique_labels]
  if (sym > 1):
    labels = f['DESYM_CENTER_LABELS'][:]
    try:
      charges = f['DESYM_CENTER_ATNUMS'][:]
    except KeyError:
      charges = f['DESYM_CENTER_CHARGES'][:]
    eff_charges = f['DESYM_CENTER_CHARGES'][:] if ('DESYM_CENTER_CHARGES' in f) else charges
    coords = f['DESYM_CENTER_COORDINATES'][:]
    mat = np.reshape(f['DESYM_MATRIX'][:], (sum(N_bas), sum(N_bas))).T
  else:
    labels = unique_labels
    try:
      charges = f['CENTER_ATNUMS'][:]
    except KeyError:
      charges = f['CENTER_CHARGES'][:]
    eff_charges = f['CENTER_CHARGES'][:] if ('CENTER_CHARGES' in f) else charges
    coords = f['CENTER_COORDINATES'][:]
    mat = None

  charges = charges.astype(int).clip(0, maxZ)
  eff_charges = np.asarray(eff_charges, dtype=np.float64)
  centers = [
    {'name': str(l.decode('ascii')).strip(), 'Z': int(q), 'charge': float(qc), 'xyz': x}
    for l, q, qc, x in zip(labels, charges, eff_charges, coords)
  ]

  prims = f['PRIMITIVES'][:]    # (exponent, coefficient)
  prids = f['PRIMITIVE_IDS'][:] # (center, l, shell)
  basis_function_ids = 'DESYM_BASIS_FUNCTION_IDS' if (sym > 1) else 'BASIS_FUNCTION_IDS'
  bf_id = np.rec.fromrecords(np.insert(f[basis_function_ids][:], 4, -1, axis=1), names='c, s, l, m, tl')
  bf_cart = set([(b['c'], b['l'], b['s']) for b in bf_id if (b['l'] < 0)])

  # Identify radial contaminants (lower-l functions following higher-l shells)
  ii = [sum(N_bas[:i]) for i in range(len(N_bas))]
  if (sym > 1):
    sbf_id = np.rec.fromrecords(np.insert(f['BASIS_FUNCTION_IDS'][:], 4, -1, axis=1), names='c, s, l, m, tl')
  else:
    sbf_id = bf_id
  for i, nb in zip(ii, N_bas):
    prev = {'c': -1, 'l': -1, 's': -1, 'tl': 0, 'm': None}
    for b in sbf_id[i:i + nb]:
      if ((b['c'] == prev['c']) and (abs(b['l']) < abs(prev['tl']))):
        b['tl'] = prev['tl']
      else:
        b['tl'] = b['l']
      prev = {n: b[n] for n in b.dtype.names}
  if (sym > 1):
    for i, b in enumerate(mat.T):
      bb = np.array(sbf_id[i])
      nz = np.nonzero(b)[0]
      assert np.all(bf_id[nz][['l', 's', 'm']] == bb[['l', 's', 'm']])
      for j in nz:
        bf_id[j]['tl'] = bb['tl']

  # Workaround for bug in old HDF5 files where p-type contaminants all had m=0
  p_shells, p0_counts = np.unique(
    [np.array(b)[['c', 's', 'tl']].copy() for b in bf_id if ((b['l'] == 1) and (b['m'] == 0))],
    return_counts=True
  )
  if np.any(p0_counts > 1):
    if (sym > 1):
      raise RuntimeError('Bad m for p contaminants. The file could have been created by a buggy or unsupported OpenMolcas version')
    m = -1
    for i in np.where(bf_id['l'] == 1)[0]:
      bi = list(p_shells).index(bf_id[i][['c', 's', 'tl']])
      if (p0_counts[bi] > 1):
        bf_id[i]['m'] = m
        m += 1
        if (m > 1):
          m = -1

  # Validate shell component counts
  counts = {}
  for b in bf_id:
    key = (b['c'], b['l'], b['s'], b['tl'])
    counts[key] = counts.get(key, 0) + 1
  for ff, n in counts.items():
    l = ff[1]
    if (((l >= 0) and (n != 2 * l + 1)) or ((l < 0) and (n != (-l + 1) * (-l + 2) / 2))):
      raise RuntimeError('Inconsistent basis function IDs. The file could have been created by a buggy or unsupported OpenMolcas version')

  prids_list = prids.tolist()
  prims_list = prims.tolist()
  maxl = max((p[1] for p in prids_list), default=0)
  prim_map = {}
  maxshell_map = {}
  for (pc, pl, ps), pp in zip(prids_list, prims_list):
    prim_map.setdefault((pc, pl, ps), []).append(pp)
    if (ps > maxshell_map.get((pc, pl), 0)):
      maxshell_map[(pc, pl)] = ps
  cont_by_cl = {}
  for idx_b in bf_id:
    bc, bl, bs, btl = int(idx_b['c']), int(idx_b['l']), int(idx_b['s']), int(idx_b['tl'])
    if (bl >= 0) and (bl != btl):
      cont_by_cl.setdefault((bc, bl), set()).add((bl, btl, bs))

  for i, c in enumerate(centers):
    cid = i + 1
    c['basis'] = []
    c['cart'] = set()
    for l in range(maxl + 1):
      ll = []
      maxshell = maxshell_map.get((cid, l), 0)
      for s in range(maxshell):
        if ((cid, -l, s + 1) in bf_cart):
          c['cart'].add((l, s))
        ll.append([0, [list(pp) for pp in prim_map.get((cid, l, s + 1), ())]])
      c['basis'].append(ll)
    for l in range(maxl - 1):
      cont_set = cont_by_cl.get((cid, l))
      if cont_set:
        for j in sorted(cont_set):
          src_sh = c['basis'][j[1]][j[2] - 1]
          c['basis'][l].append([(j[1] - j[0]) // 2, [list(pp) for pp in src_sh[1]]])

  bf_meta = [
    (int(b['c']), int(b['s']), abs(int(b['l'])), int(b['m']), abs(int(b['tl'])), bool(b['l'] < 0))
    for b in bf_id
  ]
  sbf_meta = []
  for s_idx, (i0, nb) in enumerate(zip(ii, N_bas)):
    for loc_idx, b in enumerate(sbf_id[i0:i0 + nb], start=1):
      sbf_meta.append((
        s_idx, loc_idx, int(b['c']), int(b['s']),
        abs(int(b['l'])), int(b['m']), abs(int(b['tl'])), bool(b['l'] < 0)
      ))

  return {
    'title': title,
    'centers': centers,
    'bf_meta': bf_meta,
    'N_bas': N_bas,
    'irrep': irrep,
    'mat': mat,
    'sbf_meta': sbf_meta,
    'unique_center_names': unique_center_names,
  }


def _parse_h5_wavefunction(f, N_bas, irrep, mat):
  def _read_spin_channel(prefix):
    en_key = '{0}_ENERGIES'.format(prefix)
    if (en_key not in f):
      return ([], [], [], [])
    en = f[en_key][:]
    oc = f['{0}_OCCUPATIONS'.format(prefix)][:]
    cf = f['{0}_VECTORS'.format(prefix)][:]
    ti_key = '{0}_TYPEINDICES'.format(prefix)
    ti = f[ti_key][:] if (ti_key in f) else [b'?' for _ in oc]
    return (en, oc, cf, [str(i.decode('ascii')) for i in ti])

  mo_en, mo_oc, mo_cf, mo_ti = _read_spin_channel('MO')
  mo_en_a, mo_oc_a, mo_cf_a, mo_ti_a = _read_spin_channel('MO_ALPHA')
  mo_en_b, mo_oc_b, mo_cf_b, mo_ti_b = _read_spin_channel('MO_BETA')

  base_MO = {
    0: [{'ene': e, 'occup': o, 'type': t} for e, o, t in zip(mo_en, mo_oc, mo_ti)],
    'a': [{'ene': e, 'occup': o, 'type': t} for e, o, t in zip(mo_en_a, mo_oc_a, mo_ti_a)],
    'b': [{'ene': e, 'occup': o, 'type': t} for e, o, t in zip(mo_en_b, mo_oc_b, mo_ti_b)],
  }

  tot_bas = int(sum(N_bas))
  has_sym = (len(N_bas) > 1) and (mat is not None)
  ii = [sum(N_bas[:i]) for i in range(len(N_bas))]
  j = 0
  for i, b, s in zip(ii, N_bas, irrep):
    b = int(b)
    blk_len = b * b
    if (b > 0):
      mat_T_blk = np.ascontiguousarray(mat[:, i:i + b].T) if has_sym else None
      for key_mo, cf_arr in ((0, mo_cf), ('a', mo_cf_a), ('b', mo_cf_b)):
        orbs_sub = base_MO[key_mo][i:i + b]
        if orbs_sub:
          raw_2d = np.asarray(cf_arr[j:j + blk_len], dtype=np.float64).reshape(b, b)
          if has_sym:
            full_2d = np.dot(raw_2d, mat_T_blk)
          else:
            full_2d = np.zeros((b, tot_bas), dtype=np.float64)
            full_2d[:, i:i + b] = raw_2d
          for loc_k, orb in enumerate(orbs_sub):
            orb['sym'] = s
            orb['coeff'] = full_2d[loc_k].copy()
    j += blk_len

  wf = 'SCF'
  roots = [(0, 'Average')]
  msroots = None
  sdm = None
  tdm = None
  tsdm = None
  have_tdm = None
  energy = None
  if ('ENERGY' in f):
    try:
      energy = float(np.squeeze(f['ENERGY'][()]))
    except Exception:
      energy = None

  mod = f.attrs['MOLCAS_MODULE'].decode('ascii') if ('MOLCAS_MODULE' in f.attrs) else None
  if (mod == 'CASPT2'):
    wf = 'PT2'
    roots[0] = (0, 'Reference')
    if ('DENSITY_MATRIX' in f):
      try:
        rootids = f.attrs['STATE_ROOTID'][:]
      except KeyError:
        rootids = [i + 1 for i in range(f.attrs['NSTATES'])]
      if ('H_EFF' in f):
        H_eff = f['H_EFF']
        roots.extend([(i + 1, '{0}: {1:.6f}'.format(r, e)) for i, (r, e) in enumerate(zip(rootids, np.diag(H_eff)))])
        msroots = [(0, 'Reference')]
        msroots.extend([(i + 1, '{0}: {1:.6f}'.format(i + 1, e)) for i, e in enumerate(f['STATE_PT2_ENERGIES'])])
      else:
        roots.extend([(i + 1, '{0}: {1:.6f}'.format(r, e)) for i, (r, e) in enumerate(zip(rootids, f['STATE_PT2_ENERGIES']))])
  elif ('SFS_TRANSITION_DENSITIES' in f):
    wf = 'SI'
    roots = [(0, 'Average')]
    mult = f.attrs['STATE_SPINMULT']
    st_sym = f.attrs['STATE_IRREPS']
    ene = f['SFS_ENERGIES'][:]
    sup = [u'⁰', u'¹', u'²', u'³', u'⁴', u'⁵', u'⁶', u'⁷', u'⁸', u'⁹']
    rootlist = []
    for i, (e, m, s) in enumerate(zip(ene, mult, st_sym)):
      try:
        l = list(irrep[s - 1])
      except IndexError:
        l = ['?']
      l[0] = l[0].upper()
      l = ''.join([sup[int(d)] for d in str(m)] + l)
      rootlist.append((i + 1, u'{0}: ({1}) {2:.6f}'.format(i + 1, l, e)))
    for i in np.argsort(ene):
      roots.append(rootlist[i])
    tdm = True
    if ('SFS_TRANSITION_SPIN_DENSITIES' in f):
      sdm = True
      if any(mult != 1):
        tsdm = True
    have_tdm = np.zeros((len(ene), len(ene)), dtype=bool)
    for ds_name in ('SFS_TRANSITION_DENSITIES', 'SFS_TRANSITION_SPIN_DENSITIES'):
      if (ds_name in f):
        ds = f[ds_name]
        step = _get_step(ds, 'TDMs' if (ds_name == 'SFS_TRANSITION_DENSITIES') else 'TSDMs')
        for k_start in range(0, ds.shape[2], step):
          if np.all(have_tdm | np.eye(len(ene), dtype=bool)):
            break
          k_end = min(k_start + step, ds.shape[2])
          nz = np.any(np.abs(ds[:, :, k_start:k_end]) > 1e-8, axis=2)
          have_tdm |= (nz | nz.T)
    np.fill_diagonal(have_tdm, False)
    if (not np.any(have_tdm)):
      tdm = False
  else:
    if ('DENSITY_MATRIX' in f):
      rootids = [i + 1 for i in range(f.attrs['NROOTS'])]
      roots.extend([(i + 1, '{0}: {1:.6f}'.format(r, e)) for i, (r, e) in enumerate(zip(rootids, f['ROOT_ENERGIES']))])
    if ('SPINDENSITY_MATRIX' in f):
      if (not np.allclose(f['SPINDENSITY_MATRIX'], 0)):
        sdm = True
    if ('TRANSITION_DENSITY_MATRIX' in f):
      tdm_ds = f['TRANSITION_DENSITY_MATRIX']
      if (not np.allclose(tdm_ds, 0)):
        tdm = True
      if ('TRANSITION_SPIN_DENSITY_MATRIX' in f):
        tsdm_ds = f['TRANSITION_SPIN_DENSITY_MATRIX']
        if (not np.allclose(tsdm_ds, 0)):
          tsdm = True
          tdm = True
      else:
        tsdm_ds = None
      n = int(np.sqrt(1 + 8 * tdm_ds.shape[0]) + 1) // 2
      have_tdm = np.zeros((n, n), dtype=bool)
      if (tsdm_ds is None):
        tsdm_ds = np.zeros(n * (n - 1) // 2)
      for i in range(n):
        for j_idx in range(i):
          m = i * (i - 1) // 2 + j_idx
          if ((not np.allclose(tdm_ds[m], 0)) or (not np.allclose(tsdm_ds[m], 0))):
            have_tdm[i, j_idx] = True
            have_tdm[j_idx, i] = True
      if (not np.any(have_tdm)):
        tdm = False

  wfa_orbs = []
  if ('WFA' in f):
    for key in f['WFA'].keys():
      match = re.match('DESYM_(.*)_VECTORS', key)
      if match:
        wfa_orbs.append(match.group(1))

  notes = None
  if ('Pegamoid_notes' in f):
    notes = [str(i.decode('ascii')) for i in f['Pegamoid_notes'][:]]

  return {
    'wf': wf,
    'energy': energy,
    'base_MO': base_MO,
    'roots': roots,
    'msroots': msroots,
    'sdm': sdm,
    'tdm': tdm,
    'tsdm': tsdm,
    'have_tdm': have_tdm,
    'wfa_orbs': wfa_orbs,
    'notes': notes,
  }


def read_hdf5(filepath, target=None):
  with h5py.File(filepath, 'r') as h5f:
    binfo = _parse_h5_basis(h5f)
    winfo = _parse_h5_wavefunction(h5f, binfo['N_bas'], binfo['irrep'], binfo['mat'])
    provider = Hdf5StateProvider(filepath, binfo['N_bas'])
    src = SourceInfo(
      filepath=filepath,
      format_id='hdf5',
      basis_filepath=filepath,
      basis_format_id='hdf5',
      is_overlay=False,
      extras={
        'hdf5_basis_file': filepath,
        'molcas_basis': True,
        'ao_overlap_provider': provider.get_ao_overlap_blocks,
      },
    )
    orb = Orbitals(
      centers=binfo['centers'],
      bf_meta=binfo['bf_meta'],
      source=src,
      N_bas=binfo['N_bas'],
      irrep=binfo['irrep'],
      mat=binfo['mat'],
      sbf_meta=binfo['sbf_meta'],
      unique_center_names=binfo['unique_center_names'],
    )
    orb.set_wavefunction(
      base_MO=winfo['base_MO'],
      wf=winfo['wf'],
      title=binfo['title'],
      energy=winfo['energy'],
      roots=winfo['roots'],
      msroots=winfo['msroots'],
      sdm=winfo['sdm'],
      tdm=winfo['tdm'],
      tsdm=winfo['tsdm'],
      have_tdm=winfo['have_tdm'],
      wfa_orbs=winfo['wfa_orbs'],
      notes=winfo['notes'],
      state_provider=provider,
      select_initial=True,
      _ctx=h5f,
    )
  return orb


def can_write_hdf5(data, context):
  return (
    isinstance(data, Orbitals)
    and (not context.in_ao_view)
    and bool(data.source.extras.get('hdf5_basis_file'))
  )


def write_hdf5(filepath, orbitals, notes=None, **kwargs):
  h5_basis_file = orbitals.source.extras.get('hdf5_basis_file')
  if (not h5_basis_file):
    raise ValueError('No source HDF5 basis file available for writing HDF5')

  if (notes is not None):
    orbitals.notes = list(notes) if any(notes) else None

  attrs = {}
  dsets = {}
  with h5py.File(h5_basis_file, 'r') as fi:
    for a in ['NSYM', 'NBAS', 'NPRIM', 'IRREP_LABELS', 'NATOMS_ALL', 'NATOMS_UNIQUE']:
      if (a in fi.attrs):
        attrs[a] = fi.attrs[a]
    for d in [
      'CENTER_LABELS', 'CENTER_ATNUMS', 'CENTER_CHARGES', 'CENTER_COORDINATES', 'BASIS_FUNCTION_IDS',
      'DESYM_CENTER_LABELS', 'DESYM_CENTER_ATNUMS', 'DESYM_CENTER_CHARGES', 'DESYM_CENTER_COORDINATES',
      'DESYM_BASIS_FUNCTION_IDS', 'DESYM_MATRIX', 'PRIMITIVES', 'PRIMITIVE_IDS', 'AO_OVERLAP_MATRIX',
    ]:
      if (d in fi):
        dsets[d] = [fi[d][:], list(dict(fi[d].attrs).items())]

  with h5py.File(filepath, 'w') as fo:
    fo.attrs['Pegamoid_version'] = '{0} {1}'.format(__appname__, __version__)
    for a, val in attrs.items():
      fo.attrs[a] = val
    for d, (arr_d, d_attrs) in dsets.items():
      fo.create_dataset(d, data=arr_d)
      for k_a, v_a in d_attrs:
        fo[d].attrs[k_a] = v_a

    has_sym = (len(orbitals.N_bas) > 1) and (orbitals.mat is not None)
    sym = np.linalg.inv(orbitals.mat) if has_sym else None
    uhf = len(orbitals.MO_b) > 0
    nMO = [(sum(orbitals.N_bas[:i]), sum(orbitals.N_bas[:i + 1])) for i in range(len(orbitals.N_bas))]

    def _symmetrize_flat(mo_list):
      blocks = []
      for i, j in nMO:
        if (j > i):
          c_blk = np.array([mo_list[k]['coeff'] for k in range(i, j)], dtype=np.float64)
          if has_sym:
            s_blk = np.dot(c_blk, np.ascontiguousarray(sym[i:j, :].T))
          else:
            s_blk = c_blk[:, i:j]
          blocks.append(s_blk.ravel())
      return np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float64)

    if uhf:
      fo.create_dataset('MO_ALPHA_VECTORS', data=_symmetrize_flat(orbitals.MO_a))
      fo.create_dataset('MO_BETA_VECTORS', data=_symmetrize_flat(orbitals.MO_b))
      fo.create_dataset('MO_ALPHA_OCCUPATIONS', data=[o['occup'] for o in orbitals.MO_a])
      fo.create_dataset('MO_BETA_OCCUPATIONS', data=[o['occup'] for o in orbitals.MO_b])
      fo.create_dataset('MO_ALPHA_ENERGIES', data=[o['ene'] for o in orbitals.MO_a])
      fo.create_dataset('MO_BETA_ENERGIES', data=[o['ene'] for o in orbitals.MO_b])
      tp = [o.get('newtype', o['type']) for o in orbitals.MO_a]
      for i, o in enumerate(orbitals.MO_a):
        if (tp[i] == '?'):
          tp[i] = 'I' if (o['occup'] > 0.5) else 'S'
      fo.create_dataset('MO_ALPHA_TYPEINDICES', data=np.array(tp, dtype=np.bytes_))
      tp = [o.get('newtype', o['type']) for o in orbitals.MO_b]
      for i, o in enumerate(orbitals.MO_b):
        if (tp[i] == '?'):
          tp[i] = 'I' if (o['occup'] > 0.5) else 'S'
      fo.create_dataset('MO_BETA_TYPEINDICES', data=np.array(tp, dtype=np.bytes_))
    if (len(orbitals.MO) > 0):
      fo.create_dataset('MO_VECTORS', data=_symmetrize_flat(orbitals.MO))
      fo.create_dataset('MO_OCCUPATIONS', data=[o['occup'] for o in orbitals.MO])
      fo.create_dataset('MO_ENERGIES', data=[o['ene'] for o in orbitals.MO])
      tp = [o.get('newtype', o['type']) for o in orbitals.MO]
      for i, o in enumerate(orbitals.MO):
        if (tp[i] == '?'):
          tp[i] = 'I' if (o['occup'] > 1.0) else 'S'
      fo.create_dataset('MO_TYPEINDICES', data=np.array(tp, dtype=np.bytes_))
    if (getattr(orbitals, 'notes', None) is not None):
      fo.create_dataset('Pegamoid_notes', data=np.array(orbitals.notes, dtype=np.bytes_))


HDF5_READER = ReaderSpec(
  format_id='hdf5',
  display_name='OpenMolcas HDF5',
  kind='orbitals',
  detect=detect_hdf5,
  read=read_hdf5,
  extensions=('*.h5', '*.hdf5'),
  priority=10,
)

HDF5_WRITER = WriterSpec(
  format_id='hdf5',
  display_name='HDF5',
  menu_text='Save &HDF5...',
  tooltip='Save current orbitals in HDF5 format',
  dialog_title='Save HDF5',
  target_kind='orbitals',
  can_write=can_write_hdf5,
  write=write_hdf5,
  extensions=('*.h5', '*.hdf5'),
  shortcut='Ctrl+H',
  supports_overwrite=True,
  legacy_action_attr='saveHDF5Action',
)
