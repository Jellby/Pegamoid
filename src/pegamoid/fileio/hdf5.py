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
from pegamoid.orbitals import (
  Orbitals, SourceInfo, maxZ, symmult, clean_center_label,
  parse_density_label, is_so_density_label,
)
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

  # Maximum size of SFS_TRANSITION_DENSITIES kept in memory for spin-orbit densities
  so_tdm_cache_bytes = 512 * 1024 ** 2
  # Maximum size of individual state/transition density datasets cached in memory
  dataset_cache_bytes = 128 * 1024 ** 2

  def __init__(self, filepath, N_bas, so_info=None, preloaded_ds=None, state_irreps=None,
               sfs_edipmom=None, sos_edipmom=None, mltpl_orig=None):
    self.filepath = filepath
    self.N_bas = [int(n) for n in N_bas]
    self._tot_bas = int(sum(self.N_bas))
    self._nbas_offsets = [int(sum(self.N_bas[:s])) for s in range(len(self.N_bas))]
    self._sym_unpack_plans = {}
    self._ao_overlap_blocks = None
    self._wfa_cache = {}
    self._so_info = so_info
    self._ds_cache = dict(preloaded_ds) if preloaded_ds else {}
    self._so_tdm_cache = self._ds_cache.get('SFS_TRANSITION_DENSITIES')
    self._state_irreps = None if (state_irreps is None) else np.asarray(state_irreps, dtype=np.int64)
    self._sfs_edipmom = sfs_edipmom
    self._sos_edipmom = sos_edipmom
    self._mltpl_orig = None if (mltpl_orig is None) else np.asarray(mltpl_orig, dtype=np.float64)

  def _open(self, _ctx=None):
    if (_ctx is not None):
      return contextlib.nullcontext(_ctx)
    return h5py.File(self.filepath, 'r')

  def _unpack_sfs_tdm(self, raw_1d, sym):
    plan = self._sym_unpack_plans.get(sym)
    if (plan is None):
      plan = []
      k = 0
      for s1, n1 in enumerate(self.N_bas):
        j1 = self._nbas_offsets[s1]
        s2 = int(np.flatnonzero(symmult[s1, :] == sym)[0])
        n2 = self.N_bas[s2]
        j2 = self._nbas_offsets[s2]
        sz = n1 * n2
        if (sz > 0):
          plan.append((j2, j2 + n2, j1, j1 + n1, k, k + sz, n2, n1))
        k += sz
      self._sym_unpack_plans[sym] = plan
    out = np.zeros((self._tot_bas, self._tot_bas), dtype=np.result_type(raw_1d.dtype, np.float64))
    for j2a, j2b, j1a, j1b, ka, kb, n2, n1 in plan:
      out[j2a:j2b, j1a:j1b] = np.reshape(raw_1d[ka:kb], (n2, n1))
    return out

  def _get_so_info(self, f):
    if (self._so_info is not None):
      return self._so_info
    mult = np.asarray(f.attrs['STATE_SPINMULT'], dtype=np.int64)
    st_sym = np.asarray(f.attrs['STATE_IRREPS'], dtype=np.int64)
    u_so = (
      np.asarray(f['SOS_COEFFICIENTS_REAL'][:], dtype=np.float64)
      + 1j * np.asarray(f['SOS_COEFFICIENTS_IMAG'][:], dtype=np.float64)
    )
    u_slices = []
    pos = 0
    for m_val in mult:
      m_i = int(m_val)
      u_slices.append(u_so[:, pos:pos + m_i])
      pos += m_i
    self._so_info = {
      'mult': mult,
      'st_sym': st_sym,
      'u_slices': u_slices,
      'nss': int(u_so.shape[0]),
      'nz_sfs_tdm': None,
    }
    return self._so_info

  # Weights W[k, l] such that gamma = sum_k W_kk T_kk + sum_{k<l} (W_kl T_kl + W_lk T_kl^T),
  # with T_kl the stored (k <= l) spin-free transition densities
  def _so_sfs_weights(self, info, base_density, root):
    mult = info['mult']
    nss = info['nss']
    n_sfs = len(mult)
    mgroups = info.get('_mult_groups')
    if (mgroups is None):
      u_slices = info['u_slices']
      mgroups = []
      for m_val in np.unique(mult):
        idx = np.flatnonzero(mult == m_val)
        mgroups.append((np.ix_(idx, idx), np.stack([u_slices[k] for k in idx])))
      info['_mult_groups'] = mgroups
    W = np.zeros((n_sfs, n_sfs), dtype=np.complex128)
    for ix_pair, U in mgroups:
      if (base_density == 'State'):
        if (int(root) == 0):
          Wm = np.einsum('kim,lim->kl', np.conj(U), U) / float(max(1, nss))
        else:
          a = U[:, int(root) - 1, :]
          Wm = np.dot(np.conj(a), a.T)
      elif (base_density == 'Difference'):
        a1 = U[:, int(root[0]) - 1, :]
        a2 = U[:, int(root[1]) - 1, :]
        Wm = np.dot(np.conj(a2), a2.T) - np.dot(np.conj(a1), a1.T)
      else:
        a1 = U[:, int(root[0]) - 1, :]
        a2 = U[:, int(root[1]) - 1, :]
        Wm = np.dot(np.conj(a1), a2.T)
      W[ix_pair] = Wm
    return W

  def _get_so_tdm_rows(self, tdm_ds, ks, ls):
    if (self._so_tdm_cache is None):
      cached_sfs = self._ds_cache.get('SFS_TRANSITION_DENSITIES')
      if (cached_sfs is not None):
        self._so_tdm_cache = cached_sfs
      elif (tdm_ds.size * tdm_ds.dtype.itemsize <= self.so_tdm_cache_bytes):
        self._so_tdm_cache = np.asarray(tdm_ds[()], dtype=np.float64)
    if (self._so_tdm_cache is not None):
      return self._so_tdm_cache[ks, ls, :]
    return np.array([tdm_ds[k, l, :] for k, l in zip(ks, ls)], dtype=np.float64)

  def _load_ds_if_small(self, name, f):
    arr = self._ds_cache.get(name)
    if (arr is not None):
      return arr
    ds = f[name]
    if (ds.size * ds.dtype.itemsize <= self.dataset_cache_bytes):
      arr = np.asarray(ds[()], dtype=np.float64)
      self._ds_cache[name] = arr
      if (name == 'SFS_TRANSITION_DENSITIES') and (self._so_tdm_cache is None):
        self._so_tdm_cache = arr
      return arr
    return None

  def _get_ds_slice(self, name, key, _ctx=None):
    arr = self._ds_cache.get(name)
    if (arr is not None):
      return np.asarray(arr[key], dtype=np.float64).copy()
    with self._open(_ctx) as f:
      arr = self._load_ds_if_small(name, f)
      if (arr is not None):
        return np.asarray(arr[key], dtype=np.float64).copy()
      return np.asarray(f[name][key], dtype=np.float64)

  def _get_state_irreps(self, _ctx=None):
    if (self._state_irreps is not None):
      return self._state_irreps
    with self._open(_ctx) as f:
      self._state_irreps = np.asarray(f.attrs['STATE_IRREPS'], dtype=np.int64)
    return self._state_irreps

  def _get_so_state_matrices(self, base_density, root, _ctx=None):
    if (base_density not in ('State', 'Difference', 'Transition')):
      return {'algo': 'non'}
    tot = int(sum(self.N_bas))
    gamma = np.zeros((tot, tot), dtype=np.complex128)
    if (self._so_tdm_cache is None):
      self._so_tdm_cache = self._ds_cache.get('SFS_TRANSITION_DENSITIES')
    if (self._so_info is not None) and (self._so_tdm_cache is not None):
      info = self._so_info
      st_sym = info['st_sym']
      nz_sfs = info.get('nz_sfs_tdm')
      n_sfs = len(info['mult'])
      W = self._so_sfs_weights(info, base_density, root)
      ks, ls = np.triu_indices(n_sfs)
      w_a = W[ks, ls]
      w_b = np.where(ks == ls, 0.0, W[ls, ks])
      keep = (np.maximum(np.abs(w_a), np.abs(w_b)) > 1e-14)
      if (nz_sfs is not None):
        keep &= nz_sfs[ks, ls]
      ks, ls, w_a, w_b = ks[keep], ls[keep], w_a[keep], w_b[keep]
      if (len(ks) > 0):
        rows = self._so_tdm_cache[ks, ls, :]
        syms = np.where(ks == ls, 0, symmult[st_sym[ks] - 1, st_sym[ls] - 1])
        for sym in np.unique(syms):
          sel = (syms == sym)
          gamma += self._unpack_sfs_tdm(np.dot(w_a[sel], rows[sel]), int(sym))
          if np.any(w_b[sel] != 0.0):
            gamma += self._unpack_sfs_tdm(np.dot(w_b[sel], rows[sel]), int(sym)).T
    else:
      with self._open(_ctx) as f:
        info = self._get_so_info(f)
        st_sym = info['st_sym']
        nz_sfs = info.get('nz_sfs_tdm')
        n_sfs = len(info['mult'])
        W = self._so_sfs_weights(info, base_density, root)
        ks, ls = np.triu_indices(n_sfs)
        w_a = W[ks, ls]
        w_b = np.where(ks == ls, 0.0, W[ls, ks])
        keep = (np.maximum(np.abs(w_a), np.abs(w_b)) > 1e-14)
        if (nz_sfs is not None):
          keep &= nz_sfs[ks, ls]
        ks, ls, w_a, w_b = ks[keep], ls[keep], w_a[keep], w_b[keep]
        if (len(ks) > 0):
          rows = self._get_so_tdm_rows(f['SFS_TRANSITION_DENSITIES'], ks, ls)
          syms = np.where(ks == ls, 0, symmult[st_sym[ks] - 1, st_sym[ls] - 1])
          for sym in np.unique(syms):
            sel = (syms == sym)
            gamma += self._unpack_sfs_tdm(np.dot(w_a[sel], rows[sel]), int(sym))
            if np.any(w_b[sel] != 0.0):
              gamma += self._unpack_sfs_tdm(np.dot(w_b[sel], rows[sel]), int(sym)).T
    if (base_density == 'Transition'):
      algo = 'svd'
    else:
      algo = 'eigsort'
      gamma = 0.5 * (gamma + gamma.conj().T)

    return {
      'algo': algo,
      'dm': gamma,
      'sdm': False,
      'sym': 0,
      'transpose': False,
      'ao_basis': True,
      'desym': True,
    }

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
    cached = self._wfa_cache.get(label)
    if (cached is not None):
      return (label, cached[0].copy(), cached[1].copy())
    with self._open(_ctx) as f:
      occ = np.asarray(f['WFA/DESYM_{0}_OCCUPATIONS'.format(label)][:])
      norb = len(occ)
      vec = np.asarray(np.reshape(f['WFA/DESYM_{0}_VECTORS'.format(label)], (norb, -1)))
    if (len(self._wfa_cache) < 16):
      self._wfa_cache[label] = (occ, vec)
    return (label, occ.copy(), vec.copy())

  def _dipole_result(self, kind, vec):
    if (self._mltpl_orig is not None):
      return (kind, vec, self._mltpl_orig.copy())
    return (kind, vec)

  def get_file_dipole(self, density, root, roots=(), _ctx=None):
    base, is_so = parse_density_label(density)
    edip = self._sos_edipmom if is_so else self._sfs_edipmom
    if (edip is None):
      return None
    nst = int(edip.shape[1])
    if (base == 'State'):
      r = int(root)
      if (r == 0):
        ids = [
          int(k) - 1 for k, _ in (roots or ())
          if isinstance(k, (int, np.integer)) and (1 <= int(k) <= nst)
        ]
        if (not ids):
          ids = list(range(nst))
        vec = np.mean(np.real(edip[:, ids, ids]), axis=1)
        return self._dipole_result('permanent', np.ascontiguousarray(vec, dtype=np.float64))
      if (1 <= r <= nst):
        vec = np.real(edip[:, r - 1, r - 1])
        return self._dipole_result('permanent', np.ascontiguousarray(vec, dtype=np.float64))
      return None
    if (base == 'Difference') and isinstance(root, (tuple, list)) and (len(root) == 2):
      r1, r2 = (int(root[0]), int(root[1]))
      if (1 <= r1 <= nst) and (1 <= r2 <= nst):
        vec = np.real(edip[:, r2 - 1, r2 - 1] - edip[:, r1 - 1, r1 - 1])
        return self._dipole_result('difference', np.ascontiguousarray(vec, dtype=np.float64))
      return None
    if (base == 'Transition') and isinstance(root, (tuple, list)) and (len(root) == 2):
      r1, r2 = (int(root[0]), int(root[1]))
      if (1 <= r1 <= nst) and (1 <= r2 <= nst):
        return self._dipole_result('transition', np.array(edip[:, r1 - 1, r2 - 1], copy=True))
      return None
    return None

  def get_state_matrices(self, density, root, wf='SCF', roots=(),
                         base_MO=None, tp_act=(), sdm_available=False, _ctx=None):
    base_density, is_so = parse_density_label(density)
    if is_so:
      return self._get_so_state_matrices(base_density, root, _ctx=_ctx)
    density = base_density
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
          diag_idx = np.arange(n)
          tdm_c = self._ds_cache.get('SFS_TRANSITION_DENSITIES')
          tsdm_c = self._ds_cache.get('SFS_TRANSITION_SPIN_DENSITIES') if sdm_available else None
          if (tdm_c is not None) and ((not sdm_available) or (tsdm_c is not None)):
            dm = np.mean(tdm_c[diag_idx, diag_idx, :], axis=0)
            if sdm_available:
              sdm = np.mean(tsdm_c[diag_idx, diag_idx, :], axis=0)
          else:
            with self._open(_ctx) as f:
              tdm_c = self._load_ds_if_small('SFS_TRANSITION_DENSITIES', f)
              if (tdm_c is not None):
                dm = np.mean(tdm_c[diag_idx, diag_idx, :], axis=0)
              else:
                tdm = f['SFS_TRANSITION_DENSITIES']
                step = _get_step(tdm, 'TDMs')
                dm = np.zeros(tdm.shape[2])
                for k_start in range(0, tdm.shape[2], step):
                  k_end = min(k_start + step, tdm.shape[2])
                  sub_block = tdm[:, :, k_start:k_end]
                  dm[k_start:k_end] += np.sum(sub_block[diag_idx, diag_idx, :], axis=0)
                dm /= n
              if sdm_available:
                tsdm_c = self._load_ds_if_small('SFS_TRANSITION_SPIN_DENSITIES', f)
                if (tsdm_c is not None):
                  sdm = np.mean(tsdm_c[diag_idx, diag_idx, :], axis=0)
                else:
                  tsdm = f['SFS_TRANSITION_SPIN_DENSITIES']
                  step = _get_step(tsdm, 'TSDMs')
                  sdm = np.zeros(tsdm.shape[2])
                  for k_start in range(0, tsdm.shape[2], step):
                    k_end = min(k_start + step, tsdm.shape[2])
                    sub_block = tsdm[:, :, k_start:k_end]
                    sdm[k_start:k_end] += np.sum(sub_block[diag_idx, diag_idx, :], axis=0)
                  sdm /= n
        else:
          if sdm_available:
            algo = 'eig'
            dm = np.diag([o['occup'] for o in base_MO[0] if (o['type'] in tp_act)])
            sdm_c = self._ds_cache.get('SPINDENSITY_MATRIX')
            if (sdm_c is not None):
              sdm = np.mean(sdm_c, axis=0)
            else:
              with self._open(_ctx) as f:
                sdm_c = self._load_ds_if_small('SPINDENSITY_MATRIX', f)
                sdm = np.mean(sdm_c if (sdm_c is not None) else f['SPINDENSITY_MATRIX'], axis=0)
          else:
            return {'algo': 'non'}
      else:
        algo = 'eig'
        if (wf == 'SI'):
          algo += 'sort'
          dm = self._get_ds_slice('SFS_TRANSITION_DENSITIES', (root - 1, root - 1, slice(None)), _ctx=_ctx)
          if sdm_available:
            sdm = self._get_ds_slice('SFS_TRANSITION_SPIN_DENSITIES', (root - 1, root - 1, slice(None)), _ctx=_ctx)
        else:
          dm = self._get_ds_slice('DENSITY_MATRIX', (root - 1, slice(None)), _ctx=_ctx)
          if sdm_available:
            sdm = self._get_ds_slice('SPINDENSITY_MATRIX', (root - 1, slice(None)), _ctx=_ctx)
    elif (density == 'Spin'):
      algo = 'eig'
      if (root == 0):
        if (wf == 'SI'):
          algo += 'sort'
          n = len(roots) - 1
          diag_idx = np.arange(n)
          tsdm_c = self._ds_cache.get('SFS_TRANSITION_SPIN_DENSITIES')
          if (tsdm_c is not None):
            dm = np.mean(tsdm_c[diag_idx, diag_idx, :], axis=0)
          else:
            with self._open(_ctx) as f:
              tsdm_c = self._load_ds_if_small('SFS_TRANSITION_SPIN_DENSITIES', f)
              if (tsdm_c is not None):
                dm = np.mean(tsdm_c[diag_idx, diag_idx, :], axis=0)
              else:
                dm = np.asarray(f['SFS_TRANSITION_SPIN_DENSITIES'][0, 0, :], dtype=np.float64).copy()
                for i in range(1, n):
                  dm += f['SFS_TRANSITION_SPIN_DENSITIES'][i, i, :]
                dm /= n
        else:
          sdm_c = self._ds_cache.get('SPINDENSITY_MATRIX')
          if (sdm_c is not None):
            dm = np.mean(sdm_c, axis=0)
          else:
            with self._open(_ctx) as f:
              sdm_c = self._load_ds_if_small('SPINDENSITY_MATRIX', f)
              dm = np.mean(sdm_c if (sdm_c is not None) else f['SPINDENSITY_MATRIX'], axis=0)
      else:
        if (wf == 'SI'):
          algo += 'sort'
          dm = self._get_ds_slice('SFS_TRANSITION_SPIN_DENSITIES', (root - 1, root - 1, slice(None)), _ctx=_ctx)
        else:
          dm = self._get_ds_slice('SPINDENSITY_MATRIX', (root - 1, slice(None)), _ctx=_ctx)
    elif (density.split()[0] in ['Difference', 'Transition']):
      r1 = root[0] - 1
      r2 = root[1] - 1
      if (density == 'Difference'):
        algo = 'eig'
        if (wf == 'SI'):
          algo += 'sort'
          dm = (
            self._get_ds_slice('SFS_TRANSITION_DENSITIES', (r2, r2, slice(None)), _ctx=_ctx)
            - self._get_ds_slice('SFS_TRANSITION_DENSITIES', (r1, r1, slice(None)), _ctx=_ctx)
          )
          if sdm_available:
            sdm = (
              self._get_ds_slice('SFS_TRANSITION_SPIN_DENSITIES', (r2, r2, slice(None)), _ctx=_ctx)
              - self._get_ds_slice('SFS_TRANSITION_SPIN_DENSITIES', (r1, r1, slice(None)), _ctx=_ctx)
            )
        else:
          dm = (
            self._get_ds_slice('DENSITY_MATRIX', (r2, slice(None)), _ctx=_ctx)
            - self._get_ds_slice('DENSITY_MATRIX', (r1, slice(None)), _ctx=_ctx)
          )
          if sdm_available:
            sdm = (
              self._get_ds_slice('SPINDENSITY_MATRIX', (r2, slice(None)), _ctx=_ctx)
              - self._get_ds_slice('SPINDENSITY_MATRIX', (r1, slice(None)), _ctx=_ctx)
            )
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
        if (wf == 'SI'):
          st_sym = self._get_state_irreps(_ctx=_ctx)
          sym = int(symmult[st_sym[r1] - 1, st_sym[r2] - 1])
          dm = self._get_ds_slice('SFS_TRANSITION_DENSITIES', (r1, r2, slice(None)), _ctx=_ctx)
          if (fact != 0):
            dm = (dm + fact * self._get_ds_slice('SFS_TRANSITION_SPIN_DENSITIES', (r1, r2, slice(None)), _ctx=_ctx)) / np.sqrt(2)
        else:
          n = r2 * (r2 - 1) // 2 + r1
          dm = self._get_ds_slice('TRANSITION_DENSITY_MATRIX', (n, slice(None)), _ctx=_ctx)
          if (fact != 0):
            dm = (dm + fact * self._get_ds_slice('TRANSITION_SPIN_DENSITY_MATRIX', (n, slice(None)), _ctx=_ctx)) / np.sqrt(2)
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
  has_so = False
  so_roots = None
  so_tdm = False
  have_so_tdm = None
  so_info = None
  preloaded_ds = {}
  state_irreps = None
  max_cache_b = Hdf5StateProvider.dataset_cache_bytes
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
    st_sym = np.asarray(f.attrs['STATE_IRREPS'], dtype=np.int64)
    state_irreps = st_sym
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
    nz_sfs_tdm = np.zeros((len(ene), len(ene)), dtype=bool)
    if ('SFS_TRANSITION_DENSITIES' in f):
      ds = f['SFS_TRANSITION_DENSITIES']
      if (ds.size * ds.dtype.itemsize <= max_cache_b):
        arr = np.asarray(ds[()], dtype=np.float64)
        preloaded_ds['SFS_TRANSITION_DENSITIES'] = arr
        nz = np.any(np.abs(arr) > 1e-8, axis=2)
        nz_sfs_tdm |= (nz | nz.T)
      else:
        step = _get_step(ds, 'TDMs')
        for k_start in range(0, ds.shape[2], step):
          if np.all(nz_sfs_tdm):
            break
          k_end = min(k_start + step, ds.shape[2])
          nz = np.any(np.abs(ds[:, :, k_start:k_end]) > 1e-8, axis=2)
          nz_sfs_tdm |= (nz | nz.T)
    have_tdm |= nz_sfs_tdm
    if ('SFS_TRANSITION_SPIN_DENSITIES' in f):
      ds = f['SFS_TRANSITION_SPIN_DENSITIES']
      if (ds.size * ds.dtype.itemsize <= max_cache_b):
        arr = np.asarray(ds[()], dtype=np.float64)
        preloaded_ds['SFS_TRANSITION_SPIN_DENSITIES'] = arr
        nz = np.any(np.abs(arr) > 1e-8, axis=2)
        have_tdm |= (nz | nz.T)
      else:
        step = _get_step(ds, 'TSDMs')
        for k_start in range(0, ds.shape[2], step):
          if np.all(have_tdm | np.eye(len(ene), dtype=bool)):
            break
          k_end = min(k_start + step, ds.shape[2])
          nz = np.any(np.abs(ds[:, :, k_start:k_end]) > 1e-8, axis=2)
          have_tdm |= (nz | nz.T)
    np.fill_diagonal(have_tdm, False)
    if (not np.any(have_tdm)):
      tdm = False

    if ('SOS_ENERGIES' in f) and ('SOS_COEFFICIENTS_REAL' in f) and ('SOS_COEFFICIENTS_IMAG' in f):
      so_ene = np.asarray(f['SOS_ENERGIES'][:], dtype=np.float64).reshape(-1)
      nss = int(so_ene.size)
      mult_arr = np.asarray(mult, dtype=np.int64).reshape(-1)
      st_sym_arr = np.asarray(st_sym, dtype=np.int64).reshape(-1)
      if (nss > 0) and (int(np.sum(mult_arr)) == nss):
        u_re = np.asarray(f['SOS_COEFFICIENTS_REAL'][:], dtype=np.float64)
        u_im = np.asarray(f['SOS_COEFFICIENTS_IMAG'][:], dtype=np.float64)
        if (u_re.shape == (nss, nss)) and (u_im.shape == (nss, nss)):
          u_so = u_re + 1j * u_im
          u_slices = []
          pos = 0
          for m_val in mult_arr:
            m_i = int(m_val)
            u_slices.append(u_so[:, pos:pos + m_i])
            pos += m_i
          has_so = True
          so_roots = [(0, 'Average')]
          so_rootlist = [(i + 1, '{0}: {1:.6f}'.format(i + 1, float(e))) for i, e in enumerate(so_ene)]
          for i in np.argsort(so_ene):
            so_roots.append(so_rootlist[int(i)])
          have_so_tdm = np.zeros((nss, nss), dtype=bool)
          n_sfs = len(mult_arr)
          for k_sf in range(n_sfs):
            uk = u_slices[k_sf]
            mk = int(mult_arr[k_sf])
            if nz_sfs_tdm[k_sf, k_sf]:
              w_kk_ab = np.dot(np.conj(uk), uk.T)
              have_so_tdm |= (np.abs(w_kk_ab) > 1e-8)
            for l_sf in range(k_sf + 1, n_sfs):
              if (int(mult_arr[l_sf]) != mk) or (not nz_sfs_tdm[k_sf, l_sf]):
                continue
              ul = u_slices[l_sf]
              w_kl_ab = np.dot(np.conj(uk), ul.T)
              have_so_tdm |= (np.abs(w_kl_ab) > 1e-8) | (np.abs(w_kl_ab.T) > 1e-8)
          np.fill_diagonal(have_so_tdm, False)
          so_tdm = bool(np.any(have_so_tdm))
          so_info = {
            'mult': mult_arr,
            'st_sym': st_sym_arr,
            'u_slices': u_slices,
            'nss': nss,
            'nz_sfs_tdm': nz_sfs_tdm,
          }
  else:
    if ('DENSITY_MATRIX' in f):
      rootids = [i + 1 for i in range(f.attrs['NROOTS'])]
      roots.extend([(i + 1, '{0}: {1:.6f}'.format(r, e)) for i, (r, e) in enumerate(zip(rootids, f['ROOT_ENERGIES']))])
      dm_ds = f['DENSITY_MATRIX']
      if (dm_ds.size * dm_ds.dtype.itemsize <= max_cache_b):
        preloaded_ds['DENSITY_MATRIX'] = np.asarray(dm_ds[()], dtype=np.float64)
    if ('SPINDENSITY_MATRIX' in f):
      sdm_ds = f['SPINDENSITY_MATRIX']
      if (sdm_ds.size * sdm_ds.dtype.itemsize <= max_cache_b):
        sdm_arr = np.asarray(sdm_ds[()], dtype=np.float64)
        preloaded_ds['SPINDENSITY_MATRIX'] = sdm_arr
        if np.any(np.abs(sdm_arr) > 1e-8):
          sdm = True
      elif (not np.allclose(sdm_ds, 0)):
        sdm = True
    if ('TRANSITION_DENSITY_MATRIX' in f):
      tdm_ds = f['TRANSITION_DENSITY_MATRIX']
      if (tdm_ds.size * tdm_ds.dtype.itemsize <= max_cache_b):
        tdm_src = np.asarray(tdm_ds[()], dtype=np.float64)
        preloaded_ds['TRANSITION_DENSITY_MATRIX'] = tdm_src
      else:
        tdm_src = tdm_ds
      if (not np.allclose(tdm_src, 0)):
        tdm = True
      if ('TRANSITION_SPIN_DENSITY_MATRIX' in f):
        tsdm_ds = f['TRANSITION_SPIN_DENSITY_MATRIX']
        if (tsdm_ds.size * tsdm_ds.dtype.itemsize <= max_cache_b):
          tsdm_src = np.asarray(tsdm_ds[()], dtype=np.float64)
          preloaded_ds['TRANSITION_SPIN_DENSITY_MATRIX'] = tsdm_src
        else:
          tsdm_src = tsdm_ds
        if (not np.allclose(tsdm_src, 0)):
          tsdm = True
          tdm = True
      else:
        tsdm_src = None
      n = int(np.sqrt(1 + 8 * tdm_ds.shape[0]) + 1) // 2
      have_tdm = np.zeros((n, n), dtype=bool)
      if isinstance(tdm_src, np.ndarray) and ((tsdm_src is None) or isinstance(tsdm_src, np.ndarray)):
        nz_m = np.any(np.abs(tdm_src) > 1e-8, axis=tuple(range(1, tdm_src.ndim)))
        if (tsdm_src is not None):
          nz_m |= np.any(np.abs(tsdm_src) > 1e-8, axis=tuple(range(1, tsdm_src.ndim)))
        for i in range(n):
          base_m = i * (i - 1) // 2
          for j_idx in range(i):
            if nz_m[base_m + j_idx]:
              have_tdm[i, j_idx] = True
              have_tdm[j_idx, i] = True
      else:
        if (tsdm_src is None):
          tsdm_src = np.zeros(n * (n - 1) // 2)
        for i in range(n):
          for j_idx in range(i):
            m = i * (i - 1) // 2 + j_idx
            if ((not np.allclose(tdm_src[m], 0)) or (not np.allclose(tsdm_src[m], 0))):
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

  sfs_edipmom = None
  if ('SFS_EDIPMOM' in f):
    sfs_arr = np.asarray(f['SFS_EDIPMOM'][:], dtype=np.float64)
    if (sfs_arr.ndim == 3) and (sfs_arr.shape[0] == 3) and (sfs_arr.shape[1] == sfs_arr.shape[2]) and np.any(sfs_arr != 0.0):
      sfs_edipmom = sfs_arr

  sos_edipmom = None
  if ('SOS_EDIPMOM_REAL' in f):
    sos_re = np.asarray(f['SOS_EDIPMOM_REAL'][:], dtype=np.float64)
    sos_im = np.asarray(f['SOS_EDIPMOM_IMAG'][:], dtype=np.float64) if ('SOS_EDIPMOM_IMAG' in f) else np.zeros_like(sos_re)
    if (
      (sos_re.ndim == 3)
      and (sos_re.shape[0] == 3)
      and (sos_re.shape[1] == sos_re.shape[2])
      and (sos_im.shape == sos_re.shape)
      and (np.any(sos_re != 0.0) or np.any(sos_im != 0.0))
    ):
      sos_edipmom = sos_re + 1j * sos_im

  mltpl_orig = None
  if ('MLTPL_ORIG' in f):
    mo_arr = np.asarray(f['MLTPL_ORIG'][:], dtype=np.float64)
    if (mo_arr.ndim == 2) and (mo_arr.shape[0] >= 2) and (mo_arr.shape[1] == 3):
      mltpl_orig = np.ascontiguousarray(mo_arr[1], dtype=np.float64)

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
    'has_so': has_so,
    'so_roots': so_roots,
    'so_tdm': so_tdm,
    'have_so_tdm': have_so_tdm,
    'so_info': so_info,
    'preloaded_ds': preloaded_ds,
    'state_irreps': state_irreps,
    'sfs_edipmom': sfs_edipmom,
    'sos_edipmom': sos_edipmom,
    'mltpl_orig': mltpl_orig,
    'wfa_orbs': wfa_orbs,
    'notes': notes,
  }


def _h5_attr_str(f, key):
  if (key not in f.attrs):
    return None
  val = f.attrs[key]
  if isinstance(val, np.ndarray):
    if (val.size == 0):
      return None
    val = val.reshape(-1)[0]
  if isinstance(val, (bytes, np.bytes_)):
    val = val.decode('utf-8', errors='replace')
  s = str(val).strip()
  return s if s else None


def _h5_attr_int(f, key):
  if (key not in f.attrs):
    return None
  try:
    arr = np.asarray(f.attrs[key]).reshape(-1)
    if (arr.size > 0):
      return int(arr[0])
  except Exception:
    pass
  return None


def _h5_attr_float(f, key):
  if (key not in f.attrs):
    return None
  try:
    arr = np.asarray(f.attrs[key], dtype=np.float64).reshape(-1)
    if (arr.size > 0) and np.isfinite(arr[0]):
      return float(arr[0])
  except Exception:
    pass
  return None


def _extract_h5_file_info(h5f, N_bas, winfo):
  info = {}
  details = []

  molcas_ver = _h5_attr_str(h5f, 'MOLCAS_VERSION')
  peg_ver = _h5_attr_str(h5f, 'Pegamoid_version')
  if molcas_ver:
    info['program'] = 'OpenMolcas {0}'.format(molcas_ver)
  elif peg_ver:
    info['program'] = peg_ver if peg_ver.lower().startswith('pegamoid') else 'Pegamoid {0}'.format(peg_ver)

  mod = _h5_attr_str(h5f, 'MOLCAS_MODULE')
  if mod:
    info['module'] = mod

  orb_type = _h5_attr_str(h5f, 'ORBITAL_TYPE')
  if orb_type:
    info['method'] = orb_type

  spinmult = _h5_attr_int(h5f, 'SPINMULT')
  if (spinmult is not None) and (spinmult > 0):
    info['multiplicity'] = spinmult

  nactel = _h5_attr_int(h5f, 'NACTEL')
  nhole1 = _h5_attr_int(h5f, 'NHOLE1')
  nelec3 = _h5_attr_int(h5f, 'NELEC3')
  if (nactel is not None):
    mo_list = winfo['base_MO'][0] or winfo['base_MO']['a']
    n1 = sum(1 for o in mo_list if (o.get('type') == '1'))
    n2 = sum(1 for o in mo_list if (o.get('type') == '2'))
    n3 = sum(1 for o in mo_list if (o.get('type') == '3'))
    if (n1 > 0) or (n3 > 0):
      h1 = nhole1 if (nhole1 is not None) else 0
      e3 = nelec3 if (nelec3 is not None) else 0
      info['active_space'] = 'RAS({0}, {1}, {2}; {3}, {4}, {5})'.format(nactel, h1, e3, n1, n2, n3)
    elif (n2 > 0):
      info['active_space'] = 'CAS({0}, {1})'.format(nactel, n2)

  potnuc = _h5_attr_float(h5f, 'POTNUC')
  if (potnuc is not None):
    details.append(('Nuclear repulsion', '{0:.6f} Eh'.format(potnuc)))

  dip_sources = []
  if (winfo.get('sfs_edipmom') is not None):
    dip_sources.append('spin-free')
  if (winfo.get('sos_edipmom') is not None):
    dip_sources.append('spin-orbit')
  if dip_sources:
    details.append(('Stored dipoles', ', '.join(dip_sources)))

  if details:
    info['details'] = details
  return info


def read_hdf5(filepath, target=None):
  with h5py.File(filepath, 'r') as h5f:
    binfo = _parse_h5_basis(h5f)
    winfo = _parse_h5_wavefunction(h5f, binfo['N_bas'], binfo['irrep'], binfo['mat'])
    file_info = _extract_h5_file_info(h5f, binfo['N_bas'], winfo)
    provider = Hdf5StateProvider(
      filepath, binfo['N_bas'], so_info=winfo['so_info'],
      preloaded_ds=winfo['preloaded_ds'], state_irreps=winfo['state_irreps'],
      sfs_edipmom=winfo['sfs_edipmom'], sos_edipmom=winfo['sos_edipmom'],
      mltpl_orig=winfo['mltpl_orig'],
    )
    if ('AO_OVERLAP_MATRIX' in h5f):
      provider.get_ao_overlap_blocks(_ctx=h5f)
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
        'file_info': file_info,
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
      has_so=winfo['has_so'],
      so_roots=winfo['so_roots'],
      so_tdm=winfo['so_tdm'],
      have_so_tdm=winfo['have_so_tdm'],
      wfa_orbs=winfo['wfa_orbs'],
      notes=winfo['notes'],
      state_provider=provider,
      select_initial=True,
      _ctx=h5f,
    )
  return orb


def can_write_hdf5(data, context):
  if (not isinstance(data, Orbitals)) or context.in_ao_view:
    return False
  if data.has_complex_mos():
    return False
  if (data.current_orbs is not None) and is_so_density_label(data.current_orbs[0]):
    return False
  return bool(data.source.extras.get('hdf5_basis_file'))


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
