################################################################################
# Orbital and volumetric grid data classes for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import os
import os.path
import re
import math
import struct
import hashlib
from copy import deepcopy
from socket import gethostname
from datetime import datetime
from collections import OrderedDict
from fractions import Fraction
import contextlib
from itertools import zip_longest, islice
import h5py
import numpy as np

from pegamoid import __appname__, __version__
from pegamoid.functions import wrap_list, isEmpty, list_pad, fortran_float
from pegamoid.compute import (
  eval_ao, eval_mo_coeffs, eval_dens,
  eval_esp, build_esp_hermite_data, eval_grid_esp_fft,
)

_D_TO_E_BYTES = bytes.maketrans(b'dD', b'EE')
_D_TO_E_STR = str.maketrans('dD', 'EE')
_SPH_C_CACHE = {}
_FORTRAN_NUMS_RE = re.compile(r'-?\d*\.\d*(?:[EeDd][+-]?\d+|[+-]\d+)(?!\.)')


def _find_inporb_offset(f, start_pos):
  f.seek(start_pos)
  head = f.read(8)
  if head.startswith(b'#INPORB'):
    return start_pos
  f.seek(max(0, start_pos - 1))
  chunk_sz = 262144
  needle = b'\n#INPORB'
  overlap = b''
  base_pos = f.tell()
  while True:
    buf = f.read(chunk_sz)
    if (not buf):
      return None
    hay = overlap + buf
    idx = hay.find(needle)
    if (idx >= 0):
      return base_pos - len(overlap) + idx + 1
    base_pos += len(buf)
    overlap = hay[-8:]


def _parse_float_text_fast(txt, expected_n=None):
  arr = np.fromstring(txt.translate(_D_TO_E_STR), dtype=np.float64, sep=' ')
  if (expected_n is None) or (arr.size == expected_n):
    return arr
  if ('.' in txt):
    toks = []
    for line in txt.splitlines():
      if re.search(r'\.[^ ]*\.', line):
        toks.extend(_FORTRAN_NUMS_RE.findall(line))
      else:
        toks.extend(line.split())
    if (expected_n is None) or (len(toks) == expected_n):
      return np.array([fortran_float(t) for t in toks], dtype=np.float64)
  return np.array([fortran_float(t) for t in txt.split()], dtype=np.float64)

angstrom = 1.88972612590 # = 1 / 0.529177210544

# Atomic radii are only available up to Z=109 in VTK, apparently
maxZ = 109

# Symmetry multiplication table
symmult = np.array([
  [0, 1, 2, 3, 4, 5, 6, 7],
  [1, 0, 3, 2, 5, 4, 7, 6],
  [2, 3, 0, 1, 6, 7, 4, 5],
  [3, 2, 1, 0, 7, 6, 5, 4],
  [4, 5, 6, 7, 0, 1, 2, 3],
  [5, 4, 7, 6, 1, 0, 3, 2],
  [6, 7, 4, 5, 2, 3, 0, 1],
  [7, 6, 5, 4, 3, 2, 1, 0],
])

#===============================================================================

# Get a reasonable step size for chunked data
def get_step(data, name):
  if data.chunks is not None:
    if (np.any(data.chunks[:-1] != data.shape[:-1])):
      error = f'Unsupported chunking for {name}'
      raise Exception(error)
    step = 10*data.chunks[-1]
  else:
    step = 1000
  return step

_ANG_LETTERS = 'spdfghiklmnoqrtuvwxyz'


def _ang_letter(l):
  if (0 <= l < len(_ANG_LETTERS)):
    return _ANG_LETTERS[l]
  return '({0})'.format(l)


def _format_basis_shell_comp(s_1, l, m, tl, is_cart):
  if (l == 0):
    comp = ''
  elif is_cart:
    ly_t = int(np.floor((np.sqrt(8 * (m + l) + 1) - 1) / 2))
    lz = m + l - ly_t * (ly_t + 1) // 2
    lx = l - ly_t
    ly = ly_t - lz
    comp = ('x' * lx) + ('y' * ly) + ('z' * lz)
  elif (l == 1):
    comp = {-1: 'y', 0: 'z', 1: 'x'}.get(m, str(m))
  else:
    sgn = '+' if (m > 0) else ('-' if (m < 0) else '')
    comp = '{0}{1}'.format(abs(m), sgn)
  l_let = _ang_letter(l)
  if (tl != l):
    return '{0}{1}{2} ({0}{3})'.format(s_1 + tl, l_let, comp, _ang_letter(tl))
  return '{0}{1}{2}'.format(s_1 + l, l_let, comp)


def _clean_center_label(name):
  return re.sub(r'\s*:\s*', ':', ' '.join(str(name).split()))


def _matrix_inv_sqrt(S, rcond=1e-10):
  S_sym = 0.5 * (S + S.T)
  if (S_sym.shape[0] == 0):
    return np.zeros((0, 0), dtype=np.float64)
  w, v = np.linalg.eigh(S_sym)
  max_w = float(np.max(w))
  if (max_w <= 0.0):
    return np.zeros_like(S_sym)
  thr = rcond * max_w
  inv_sqrt_w = np.where(w > thr, 1.0 / np.sqrt(np.maximum(w, thr)), 0.0)
  X = np.dot(v * inv_sqrt_w[np.newaxis, :], v.T)
  return 0.5 * (X + X.T)


def _expand_r2_power(p):
  if (p <= 0):
    return [(1.0, 0, 0, 0)]
  terms = []
  p_fact = math.factorial(p)
  for kx in range(p + 1):
    fx = math.factorial(kx)
    for ky in range(p - kx + 1):
      kz = p - kx - ky
      mult = float(p_fact // (fx * math.factorial(ky) * math.factorial(kz)))
      terms.append((mult, 2 * kx, 2 * ky, 2 * kz))
  return terms


#===============================================================================
# Class for orbitals defined in term of basis functions, which can be computed
# at arbitrary points in space.
# The basis functions and orbitals can be read from HDF5 and Molden formats.
# Orbital coefficients can be read from InpOrb format if an HDF5 file has been
# read before.

class Orbitals(object):

  def __init__(self, orbfile, ftype):
    self.inporb = None
    self.file = orbfile
    self.h5file = None
    self.type = ftype
    self.eps = np.finfo(float).eps
    self.wf = 'SCF'
    self.title = ''
    self.current_orbs = None
    self.fact = None
    self.bf_meta = []
    self.sbf_meta = None
    self.unique_center_names = []
    self._overlap_cache = None
    self._ao_sets_cache = {}
    self._saved_non_ao = None
    self._esp_hermite_cache = OrderedDict()
    if (self.type == 'hdf5'):
      self.inporb = 'gen'
      self.h5file = self.file
      with h5py.File(self.file, 'r') as h5f:
        self.read_h5_basis(_h5f=h5f)
        self.read_h5_MO(_h5f=h5f)
        self.get_orbitals('State', 0, _h5f=h5f)
    elif (self.type == 'molden'):
      self.read_molden_basis()
      self.read_molden_MO()
    self.normalize_rad()

  # Read basis set from an HDF5 file
  def read_h5_basis(self, _h5f=None):
    ctx = contextlib.nullcontext(_h5f) if (_h5f is not None) else h5py.File(self.file, 'r')
    with ctx as f:
      otype = f.attrs.get('ORBITAL_TYPE', b'').decode('ascii')
      mod = f.attrs.get('MOLCAS_MODULE', b'').decode('ascii')
      self.title = ': '.join([i for i in [mod, otype] if i])
      sym = f.attrs['NSYM']
      self.N_bas = f.attrs['NBAS']
      self.irrep = [i.decode('ascii').strip() for i in f.attrs['IRREP_LABELS']]
      # First read the centers and their properties
      unique_labels = f['CENTER_LABELS'][:]
      self.unique_center_names = [_clean_center_label(l.decode('ascii')) for l in unique_labels]
      if (sym > 1):
        labels = f['DESYM_CENTER_LABELS'][:]
        try:
          charges = f['DESYM_CENTER_ATNUMS'][:]
        except KeyError:
          charges = f['DESYM_CENTER_CHARGES'][:]
        eff_charges = f['DESYM_CENTER_CHARGES'][:] if ('DESYM_CENTER_CHARGES' in f) else charges
        coords = f['DESYM_CENTER_COORDINATES'][:]
        self.mat = np.reshape(f['DESYM_MATRIX'][:], (sum(self.N_bas), sum(self.N_bas))).T
      else:
        labels = unique_labels
        try:
          charges = f['CENTER_ATNUMS'][:]
        except KeyError:
          charges = f['CENTER_CHARGES'][:]
        eff_charges = f['CENTER_CHARGES'][:] if ('CENTER_CHARGES' in f) else charges
        coords = f['CENTER_COORDINATES'][:]
      charges = charges.astype(int).clip(0, maxZ)
      eff_charges = np.asarray(eff_charges, dtype=np.float64)
      self.centers = [
        {'name':str(l.decode('ascii')).strip(), 'Z':q, 'charge':float(qc), 'xyz':x}
        for l, q, qc, x in zip(labels, charges, eff_charges, coords)
      ]
      self.geomcenter = (np.amin(coords, axis=0) + np.amax(coords, axis=0))/2
      # Then read the primitives and assign them to the centers
      prims = f['PRIMITIVES'][:]    # (exponent, coefficient)
      prids = f['PRIMITIVE_IDS'][:] # (center, l, shell)
      # The basis_id contains negative l if the shell is Cartesian
      if (sym > 1):
        basis_function_ids = 'DESYM_BASIS_FUNCTION_IDS'
      else:
        basis_function_ids = 'BASIS_FUNCTION_IDS'
      bf_id = np.rec.fromrecords(np.insert(f[basis_function_ids][:], 4, -1, axis=1), names='c, s, l, m, tl') # (center, shell, l, m, true-l)
      bf_cart = set([(b['c'], b['l'], b['s']) for b in bf_id if (b['l'] < 0)])
      bf_by_center = [[] for _ in range(len(self.centers))]
      for idx_b, c_id in enumerate(bf_id['c'].tolist()):
        if (1 <= c_id <= len(self.centers)):
          bf_by_center[c_id - 1].append(idx_b)
      for i, c in enumerate(self.centers):
        c['bf_ids'] = bf_by_center[i]
      # Add contaminants, which are found as lower l basis functions after higher l ones
      # The "tl" field means the "l" from which exponents and coefficients are to be taken, or "true l"
      ii = [sum(self.N_bas[:i]) for i in range(len(self.N_bas))]
      if (sym > 1):
        sbf_id = np.rec.fromrecords(np.insert(f['BASIS_FUNCTION_IDS'][:], 4, -1, axis=1), names='c, s, l, m, tl')
      else:
        sbf_id = bf_id
      for i,nb in zip(ii, self.N_bas):
        prev = {'c': -1, 'l': -1, 's': -1, 'tl': 0, 'm': None}
        for b in sbf_id[i:i+nb]:
          if (b['c']==prev['c'] and abs(b['l']) < abs(prev['tl'])):
            b['tl'] = prev['tl']
          else:
            b['tl'] = b['l']
          prev = {n: b[n] for n in b.dtype.names}
      if (sym > 1):
        for i,b in enumerate(self.mat.T):
          bb = np.array(sbf_id[i])
          nz = np.nonzero(b)[0]
          assert (np.all(bf_id[nz][['l','s','m']] == bb[['l','s','m']]))
          for j in nz:
            bf_id[j]['tl'] = bb['tl']
      # Workaround for bug in HDF5 files where p-type contaminants did all have m=0
      p_shells, p0_counts = np.unique([np.array(b)[['c','s','tl']].copy() for b in bf_id if ((b['l']==1) and (b['m']==0))], return_counts=True)
      if (np.any(p0_counts > 1)):
        if (sym > 1):
          # can't fix it with symmetry
          error = 'Bad m for p contaminants. The file could have been created by a buggy or unsupported OpenMolcas version'
          raise Exception(error)
        else:
          m = -1
          for i in np.where(bf_id['l']==1)[0]:
            bi = list(p_shells).index(bf_id[i][['c','s','tl']])
            if (p0_counts[bi] > 1):
              bf_id[i]['m'] = m
              m += 1
              if (m > 1):
                m = -1
      # Count the number of m per basis to make sure it matches with the expected type
      counts = {}
      for b in bf_id:
        key = (b['c'], b['l'], b['s'], b['tl'])
        counts[key] = counts.get(key, 0)+1
      for ff,n in counts.items():
        l = ff[1]
        if (((l >= 0) and (n != 2*l+1)) or ((l < 0) and (n != (-l+1)*(-l+2)/2))):
          error = 'Inconsistent basis function IDs. The file could have been created by a buggy or unsupported OpenMolcas version'
          raise Exception(error)
      # Maximum angular momentum in the whole basis set,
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
      for i,c in enumerate(self.centers):
        cid = i + 1
        c['basis'] = []
        c['cart'] = {}
        for l in range(maxl+1):
          ll = []
          # number of shells for this l and center
          maxshell = maxshell_map.get((cid, l), 0)
          for s in range(maxshell):
            if ((cid, -l, s+1) in bf_cart):
              c['cart'][(l, s)] = True
            ll.append([0, [list(pp) for pp in prim_map.get((cid, l, s+1), ())]])
          c['basis'].append(ll)
        # Add contaminant shells, that is, additional shells for lower l, with exponents and coefficients
        # from a higher l, and with some power of r**2
        for l in range(maxl-1):
          cont_set = cont_by_cl.get((cid, l))
          if cont_set:
            for j in sorted(cont_set):
              src_sh = c['basis'][j[1]][j[2]-1]
              c['basis'][l].append([(j[1]-j[0])//2, [list(pp) for pp in src_sh[1]]])
      # At this point each center[i]['basis'] is a list of maxl items, one for each value of l,
      # each item is a list of shells,
      # each item is [power of r**2, primitives],
      # each "primitives" is a list of [exponent, coefficient]
      # Record basis metadata for AO / Löwdin AO labels before inverting negative (Cartesian) l
      self.bf_meta = [
        (int(b['c']), int(b['s']), abs(int(b['l'])), int(b['m']), abs(int(b['tl'])), bool(b['l'] < 0))
        for b in bf_id
      ]
      sbf_meta = []
      for s_idx, (i0, nb) in enumerate(zip(ii, self.N_bas)):
        for loc_idx, b in enumerate(sbf_id[i0:i0 + nb], start=1):
          sbf_meta.append((
            s_idx, loc_idx, int(b['c']), int(b['s']),
            abs(int(b['l'])), int(b['m']), abs(int(b['tl'])), bool(b['l'] < 0)
          ))
      self.sbf_meta = sbf_meta
      self.fact = np.ones(len(bf_id), dtype=np.float64)
      self._overlap_cache = None
      self._ao_sets_cache = {}
      # Now get the indices for sorting all the basis functions (2l+1 or (l+1)(l+2)/2 for each shell)
      # by center, l, m, "true l", shell
      # To get the correct sorting for Cartesian shells, invert l
      for b in bf_id:
        if (b['l'] < 0):
          b['l'] *= -1
      self.bf_sort = np.argsort(bf_id, order=('c', 'l', 'm', 'tl', 's'))
      # And sph_c can be computed
      self.set_sph_c(maxl)
    # center of atoms with basis
    nb = [isEmpty(c['basis']) for c in self.centers]
    if (any(nb) and not all(nb)):
      xyz = [c['xyz'] for i,c in enumerate(self.centers) if not nb[i]]
      self.geomcenter = (np.amin(xyz, axis=0) + np.amax(xyz, axis=0))/2
    # Reading the basis set invalidates the orbitals, if any
    self.base_MO = None
    self.MO = None
    self.MO_a = None
    self.MO_b = None
    self.current_orbs = None
    self._saved_non_ao = None
    self._esp_hermite_cache = OrderedDict()

  # Read molecular orbitals from an HDF5 file
  def read_h5_MO(self, _h5f=None):
    ctx = contextlib.nullcontext(_h5f) if (_h5f is not None) else h5py.File(self.file, 'r')
    with ctx as f:
      # Read the orbital properties
      if ('MO_ENERGIES' in f):
        mo_en = f['MO_ENERGIES'][:]
        mo_oc = f['MO_OCCUPATIONS'][:]
        mo_cf = f['MO_VECTORS'][:]
        if ('MO_TYPEINDICES' in f):
          mo_ti = f['MO_TYPEINDICES'][:]
        else:
          mo_ti = [b'?' for i in mo_oc]
      else:
        mo_en = []
        mo_oc = []
        mo_cf = []
        mo_ti = []
      if ('MO_ALPHA_ENERGIES' in f):
        mo_en_a = f['MO_ALPHA_ENERGIES'][:]
        mo_oc_a = f['MO_ALPHA_OCCUPATIONS'][:]
        mo_cf_a = f['MO_ALPHA_VECTORS'][:]
        if ('MO_ALPHA_TYPEINDICES' in f):
          mo_ti_a = f['MO_ALPHA_TYPEINDICES'][:]
        else:
          mo_ti_a = [b'?' for i in mo_oc_a]
      else:
        mo_en_a = []
        mo_oc_a = []
        mo_cf_a = []
        mo_ti_a = []
      if ('MO_BETA_ENERGIES' in f):
        mo_en_b = f['MO_BETA_ENERGIES'][:]
        mo_oc_b = f['MO_BETA_OCCUPATIONS'][:]
        mo_cf_b = f['MO_BETA_VECTORS'][:]
        if ('MO_BETA_TYPEINDICES' in f):
          mo_ti_b = f['MO_BETA_TYPEINDICES'][:]
        else:
          mo_ti_b = [b'?' for i in mo_oc_b]
      else:
        mo_en_b = []
        mo_oc_b = []
        mo_cf_b = []
        mo_ti_b = []
      mo_ti = [str(i.decode('ascii')) for i in mo_ti]
      mo_ti_a = [str(i.decode('ascii')) for i in mo_ti_a]
      mo_ti_b = [str(i.decode('ascii')) for i in mo_ti_b]
      self.base_MO = {}
      self.base_MO[0] = [{'ene':e, 'occup':o, 'type':t} for e,o,t in zip(mo_en, mo_oc, mo_ti)]
      self.base_MO['a'] = [{'ene':e, 'occup':o, 'type':t} for e,o,t in zip(mo_en_a, mo_oc_a, mo_ti_a)]
      self.base_MO['b'] = [{'ene':e, 'occup':o, 'type':t} for e,o,t in zip(mo_en_b, mo_oc_b, mo_ti_b)]
      # Read and desymmetrize the coefficients per irrep block
      tot_bas = int(sum(self.N_bas))
      has_sym = (len(self.N_bas) > 1)
      ii = [sum(self.N_bas[:i]) for i in range(len(self.N_bas))]
      j = 0
      for i, b, s in zip(ii, self.N_bas, self.irrep):
        b = int(b)
        blk_len = b * b
        if (b > 0):
          mat_T_blk = np.ascontiguousarray(self.mat[:, i:i+b].T) if has_sym else None
          for key_mo, cf_arr in ((0, mo_cf), ('a', mo_cf_a), ('b', mo_cf_b)):
            orbs_sub = self.base_MO[key_mo][i:i+b]
            if orbs_sub:
              raw_2d = np.asarray(cf_arr[j:j+blk_len], dtype=np.float64).reshape(b, b)
              if has_sym:
                full_2d = np.dot(raw_2d, mat_T_blk)
              else:
                full_2d = np.zeros((b, tot_bas), dtype=np.float64)
                full_2d[:, i:i+b] = raw_2d
              for loc_k, orb in enumerate(orbs_sub):
                orb['sym'] = s
                orb['coeff'] = full_2d[loc_k].copy()
        j += blk_len
      self.roots = [(0, 'Average')]
      self.sdm = None
      self.tdm = None
      self.tsdm = None
      mod = None
      if ('MOLCAS_MODULE' in f.attrs):
        mod = f.attrs['MOLCAS_MODULE'].decode('ascii')
      if (mod == 'CASPT2'):
        self.wf = 'PT2'
        self.roots[0] = (0, 'Reference')
        if ('DENSITY_MATRIX' in f):
          try:
            rootids = f.attrs['STATE_ROOTID'][:]
          except KeyError:
            rootids = [i+1 for i in range(f.attrs['NSTATES'])]
          # For MS-CASPT2, the densities are SS, but the energies are MS,
          # so take the energies from the effective Hamiltonian matrix instead
          if ('H_EFF' in f):
            H_eff = f['H_EFF']
            self.roots.extend([(i+1, '{0}: {1:.6f}'.format(r, e)) for i,(r,e) in enumerate(zip(rootids, np.diag(H_eff)))])
            self.msroots = [(0, 'Reference')]
            self.msroots.extend([(i+1, '{0}: {1:.6f}'.format(i+1, e)) for i,e in enumerate(f['STATE_PT2_ENERGIES'])])
          else:
            self.roots.extend([(i+1, '{0}: {1:.6f}'.format(r, e)) for i,(r,e) in enumerate(zip(rootids, f['STATE_PT2_ENERGIES']))])
      elif ('SFS_TRANSITION_DENSITIES' in f):
        # This is a RASSI-like calculation, with TDMs
        self.wf = 'SI'
        self.roots = [(0, 'Average')]
        mult = f.attrs['STATE_SPINMULT']
        sym = f.attrs['STATE_IRREPS']
        ene = f['SFS_ENERGIES'][:]
        sup = [u'⁰', u'¹', u'²', u'³', u'⁴', u'⁵', u'⁶', u'⁷', u'⁸', u'⁹']
        rootlist = []
        for i,(e,m,s) in enumerate(zip(ene, mult, sym)):
          try:
            l = list(self.irrep[s-1])
          except IndexError:
            l = ['?']
          l[0] = l[0].upper()
          l = ''.join([sup[int(d)] for d in str(m)] + l)
          rootlist.append((i+1, u'{0}: ({1}) {2:.6f}'.format(i+1, l, e)))
        self.ene_idx = np.argsort(ene)
        for i in self.ene_idx:
          self.roots.append(rootlist[i])
        self.tdm = True
        if ('SFS_TRANSITION_SPIN_DENSITIES' in f):
          self.sdm = True
          if (any(mult != 1)):
            self.tsdm = True
        # find out which transitions are actually nonzero (stored)
        self.have_tdm = np.zeros((len(ene), len(ene)), dtype=bool)
        for ds_name in ('SFS_TRANSITION_DENSITIES', 'SFS_TRANSITION_SPIN_DENSITIES'):
          if (ds_name in f):
            ds = f[ds_name]
            step = get_step(ds, 'TDMs' if (ds_name == 'SFS_TRANSITION_DENSITIES') else 'TSDMs')
            for k_start in range(0, ds.shape[2], step):
              if np.all(self.have_tdm | np.eye(len(ene), dtype=bool)):
                break
              k_end = min(k_start + step, ds.shape[2])
              nz = np.any(np.abs(ds[:, :, k_start:k_end]) > 1e-8, axis=2)
              self.have_tdm |= (nz | nz.T)
        np.fill_diagonal(self.have_tdm, False)
        if (not np.any(self.have_tdm)):
          self.tdm = False
      else:
        if ('DENSITY_MATRIX' in f):
          rootids = [i+1 for i in range(f.attrs['NROOTS'])]
          self.roots.extend([(i+1, '{0}: {1:.6f}'.format(r, e)) for i,(r,e) in enumerate(zip(rootids, f['ROOT_ENERGIES']))])
        if ('SPINDENSITY_MATRIX' in f):
          sdm = f['SPINDENSITY_MATRIX']
          if (not np.allclose(sdm, 0)):
            self.sdm = True
        if ('TRANSITION_DENSITY_MATRIX' in f):
          tdm = f['TRANSITION_DENSITY_MATRIX']
          if (not np.allclose(tdm, 0)):
            self.tdm = True
          if ('TRANSITION_SPIN_DENSITY_MATRIX' in f):
            tsdm = f['TRANSITION_SPIN_DENSITY_MATRIX']
            if (not np.allclose(tsdm, 0)):
              self.tsdm = True
              self.tdm = True
          # find out which transitions are actually nonzero (stored)
          n = int(np.sqrt(1+8*tdm.shape[0])+1)//2
          self.have_tdm = np.zeros((n, n), dtype=bool)
          if ('TRANSITION_SPIN_DENSITY_MATRIX' not in f):
            tsdm = np.zeros(n*(n-1)//2)
          for i in range(n):
            for j in range(i):
              m = i*(i-1)//2+j
              if ((not np.allclose(tdm[m], 0)) or (not np.allclose(tsdm[m], 0))):
                self.have_tdm[i,j] = True
                self.have_tdm[j,i] = True
          if (not np.any(self.have_tdm)):
            self.tdm = False
      if ('WFA' in f):
        self.wfa_orbs = []
        for i in f['WFA'].keys():
          match = re.match('DESYM_(.*)_VECTORS', i)
          if (match):
            self.wfa_orbs.append(match.group(1))
      # Read the optional notes
      if ('Pegamoid_notes' in f):
        self.notes = [str(i.decode('ascii')) for i in f['Pegamoid_notes'][:]]
    self._saved_non_ao = None

  def _disambiguated_center_labels(self, names):
    cleaned = [_clean_center_label(nm) for nm in names]
    counts = {}
    for nm in cleaned:
      counts[nm] = counts.get(nm, 0) + 1
    out = []
    for idx, nm in enumerate(cleaned):
      if (counts[nm] > 1):
        out.append('{0}({1})'.format(nm, idx + 1))
      else:
        out.append(nm)
    return out

  # Compute exact closed-form 3D Gaussian overlap matrix in internal AO basis order
  def _compute_analytical_overlap(self):
    nbas = int(sum(self.N_bas))
    if (nbas == 0):
      return np.zeros((0, 0), dtype=np.float64)
    S_sorted = np.zeros((nbas, nbas), dtype=np.float64)
    groups = []
    f = 0
    for c in self.centers:
      c_xyz = np.asarray(c['xyz'], dtype=np.float64)
      for l, ll in enumerate(c['basis']):
        nshells = len(ll)
        if (nshells == 0):
          continue
        f0 = f
        bf_entries = []
        poly_list = []
        poly_map = {}
        mono_list = []
        mono_map = {}
        for m in range(-l, l * (l + 1) // 2 + 1):
          for s, sh in enumerate(ll):
            if ((l, s) in c['cart']):
              cart = True
            else:
              cart = False
              if (m > l):
                continue
            p_pow = int(sh[0])
            pkey = (m, cart, p_pow)
            if (pkey not in poly_map):
              if cart:
                ly_t = int(np.floor((np.sqrt(8 * (m + l) + 1) - 1) / 2))
                lz = m + l - ly_t * (ly_t + 1) // 2
                lx = l - ly_t
                ly = ly_t - lz
                ang_terms = [(math.sqrt(float(2 ** l)), lx, ly, lz)]
              else:
                ang_terms = [(float(ca), int(ex[0]), int(ex[1]), int(ex[2])) for ca, ex in self.sph_c[l][m]]
              r2_terms = _expand_r2_power(p_pow)
              comb = {}
              for ca, ax, ay, az in ang_terms:
                for cr, dx, dy, dz in r2_terms:
                  k_exp = (ax + dx, ay + dy, az + dz)
                  comb[k_exp] = comb.get(k_exp, 0.0) + ca * cr
              terms_nz = []
              for (kx, ky, kz), val in comb.items():
                if (val != 0.0):
                  mk = (kx, ky, kz)
                  if (mk not in mono_map):
                    mono_map[mk] = len(mono_list)
                    mono_list.append(mk)
                  terms_nz.append((val, mono_map[mk]))
              poly_map[pkey] = len(poly_list)
              poly_list.append(terms_nz)
            bf_entries.append((s, poly_map[pkey]))
            f += 1
        f1 = f
        if (not bf_entries):
          continue
        exp_list = []
        exp_map = {}
        for sh in ll:
          for e, coeff in sh[1]:
            if (coeff != 0.0):
              ef = float(e)
              if (ef not in exp_map):
                exp_map[ef] = len(exp_list)
                exp_list.append(ef)
        if (not exp_list):
          continue
        e_arr = np.array(exp_list, dtype=np.float64)
        C_rad = np.zeros((nshells, len(exp_list)), dtype=np.float64)
        for s, sh in enumerate(ll):
          p_pow = int(sh[0])
          if (p_pow > 0):
            m_frac = Fraction(2 * l + 1, 2 * l + 4 * p_pow + 1)
            for ii_odd in range(2 * l + 1, 2 * l + 4 * p_pow, 2):
              m_frac /= ii_odd
            m_cont = math.sqrt(float(m_frac))
          else:
            m_cont = 1.0
          for e, coeff in sh[1]:
            if (coeff != 0.0):
              ef = float(e)
              norm = (((2.0 * ef) ** (3 + 2 * l)) / (np.pi ** 3)) ** 0.25
              if (p_pow > 0):
                norm *= m_cont * ((4.0 * ef) ** p_pow)
              C_rad[s, exp_map[ef]] += float(coeff) * norm
        nmono = len(mono_list)
        nbf_g = f1 - f0
        T_bf = np.zeros((nbf_g, nshells * nmono), dtype=np.float64)
        for b_loc, (s_idx, p_idx) in enumerate(bf_entries):
          base = s_idx * nmono
          for val, m_idx in poly_list[p_idx]:
            T_bf[b_loc, base + m_idx] += val
        mono_arr = np.array(mono_list, dtype=np.intp).reshape(nmono, 3)
        max_deg = max(l + 2 * int(sh[0]) for sh in ll)
        groups.append({
          'xyz': c_xyz, 'e': e_arr, 'C': C_rad,
          'f0': f0, 'f1': f1, 'ns': nshells, 'nmono': nmono,
          'mx': mono_arr[:, 0], 'my': mono_arr[:, 1], 'mz': mono_arr[:, 2],
          'T_bf': T_bf, 'deg': max_deg,
        })

    for ia, gA in enumerate(groups):
      eA = gA['e']
      A = gA['xyz']
      degA = gA['deg']
      nsA = gA['ns']
      nmonoA = gA['nmono']
      f0A, f1A = gA['f0'], gA['f1']
      T_bf_A = gA['T_bf']
      ax_c = gA['mx'][:, np.newaxis]
      ay_c = gA['my'][:, np.newaxis]
      az_c = gA['mz'][:, np.newaxis]
      CA = gA['C']
      for ib in range(ia, len(groups)):
        gB = groups[ib]
        eB = gB['e']
        B = gB['xyz']
        AB = A - B
        AB2 = float(AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2])
        alpha_2d = eA[:, np.newaxis]
        beta_2d = eB[np.newaxis, :]
        zeta_all = (alpha_2d + beta_2d).ravel()
        if (AB2 > 0.0):
          mu_ab2 = ((alpha_2d * beta_2d).ravel() / zeta_all) * AB2
          keep = np.flatnonzero(mu_ab2 < 56.0)
          if (keep.size == 0):
            continue
          nB = eB.size
          ka = keep // nB
          kb = keep - ka * nB
          zeta = zeta_all[keep]
          pref_exp = np.exp(-mu_ab2[keep])
          a_k = eA[ka]
          b_k = eB[kb]
          Px = (a_k * A[0] + b_k * B[0]) / zeta
          Py = (a_k * A[1] + b_k * B[1]) / zeta
          Pz = (a_k * A[2] + b_k * B[2]) / zeta
          PA = np.stack([Px - A[0], Py - A[1], Pz - A[2]], axis=0)
          PB = np.stack([Px - B[0], Py - B[1], Pz - B[2]], axis=0)
          W_sh = (CA[:, ka][:, np.newaxis, :] * gB['C'][:, kb][np.newaxis, :, :]) * pref_exp[np.newaxis, np.newaxis, :]
        else:
          zeta = zeta_all
          W_sh = (CA[:, np.newaxis, :, np.newaxis] * gB['C'][np.newaxis, :, np.newaxis, :]).reshape(nsA, gB['ns'], zeta.size)

        P = zeta.size
        degB = gB['deg']
        nsB = gB['ns']
        nmonoB = gB['nmono']
        inv_2z = 0.5 / zeta

        if (AB2 == 0.0):
          # Same center: PA == PB == 0, so all 3 Cartesian 1D overlap tables are identical
          I1 = np.zeros((P, degA + 1, degB + 1), dtype=np.float64)
          I1[:, 0, 0] = np.sqrt(np.pi / zeta)
          for a in range(2, degA + 1, 2):
            I1[:, a, 0] = (float(a - 1) * inv_2z) * I1[:, a - 2, 0]
          for b in range(1, degB + 1):
            for a in range(degA + 1):
              if (((a + b) & 1) == 0):
                val = 0.0
                if (a > 0):
                  val = (float(a) * inv_2z) * I1[:, a - 1, b - 1]
                if (b > 1):
                  val = val + (float(b - 1) * inv_2z) * I1[:, a, b - 2]
                I1[:, a, b] = val
          I_mono = I1[:, ax_c, gB['mx'][np.newaxis, :]] * I1[:, ay_c, gB['my'][np.newaxis, :]] * I1[:, az_c, gB['mz'][np.newaxis, :]]
        else:
          I1d = np.zeros((3, P, degA + 1, degB + 1), dtype=np.float64)
          I1d[:, :, 0, 0] = np.sqrt(np.pi / zeta)[np.newaxis, :]
          for a in range(1, degA + 1):
            val = PA * I1d[:, :, a - 1, 0]
            if (a > 1):
              val = val + (float(a - 1) * inv_2z[np.newaxis, :]) * I1d[:, :, a - 2, 0]
            I1d[:, :, a, 0] = val
          for b in range(1, degB + 1):
            for a in range(degA + 1):
              val = PB * I1d[:, :, a, b - 1]
              if (a > 0):
                val = val + (float(a) * inv_2z[np.newaxis, :]) * I1d[:, :, a - 1, b - 1]
              if (b > 1):
                val = val + (float(b - 1) * inv_2z[np.newaxis, :]) * I1d[:, :, a, b - 2]
              I1d[:, :, a, b] = val
          I_mono = (
            I1d[0][:, ax_c, gB['mx'][np.newaxis, :]]
            * I1d[1][:, ay_c, gB['my'][np.newaxis, :]]
            * I1d[2][:, az_c, gB['mz'][np.newaxis, :]]
          )

        G_sm = np.dot(W_sh.reshape(nsA * nsB, P), I_mono.reshape(P, nmonoA * nmonoB)).reshape(nsA, nsB, nmonoA, nmonoB)
        G_2d = np.ascontiguousarray(np.swapaxes(G_sm, 1, 2)).reshape(nsA * nmonoA, nsB * nmonoB)
        S_blk = np.dot(np.dot(T_bf_A, G_2d), gB['T_bf'].T)
        f0B, f1B = gB['f0'], gB['f1']
        S_sorted[f0A:f1A, f0B:f1B] = S_blk
        if (ia < ib):
          S_sorted[f0B:f1B, f0A:f1A] = S_blk.T

    S_int = np.empty((nbas, nbas), dtype=np.float64)
    S_int[np.ix_(self.bf_sort, self.bf_sort)] = S_sorted
    return 0.5 * (S_int + S_int.T)

  # Check whether self.mat has mutually orthogonal columns (M^T M = diag(d))
  def _get_desym_col_norm2(self):
    if hasattr(self, '_desym_col_norm2_cache'):
      return self._desym_col_norm2_cache
    if (len(self.N_bas) <= 1) or (getattr(self, 'mat', None) is None):
      self._desym_col_norm2_cache = None
      return None
    M = np.asarray(self.mat, dtype=np.float64)
    d = np.sum(M * M, axis=0)
    if np.all(d > 1e-12):
      gram = np.dot(M.T, M)
      if np.allclose(gram, np.diag(d), rtol=0.0, atol=1e-12):
        self._desym_col_norm2_cache = d
        return d
    self._desym_col_norm2_cache = None
    return None

  # Obtain symmetry-block and desymmetrized AO overlap matrices
  def _get_overlap_matrices(self, _h5f=None):
    if (self._overlap_cache is not None):
      return self._overlap_cache
    tot = int(sum(self.N_bas))
    has_sym = (len(self.N_bas) > 1)
    S_sym_blocks = None
    S_desym = None
    if ((self.type == 'hdf5') and (self.h5file is not None)):
      _open_h5 = (lambda path: contextlib.nullcontext(_h5f)) if (_h5f is not None) else (lambda path: h5py.File(path, 'r'))
      try:
        with _open_h5(self.h5file) as f:
          if ('AO_OVERLAP_MATRIX' in f):
            ovl = np.asarray(f['AO_OVERLAP_MATRIX'][:], dtype=np.float64)
            S_sym_blocks = []
            pos = 0
            for nb in self.N_bas:
              nb_i = int(nb)
              blk = np.reshape(ovl[pos:pos + nb_i * nb_i], (nb_i, nb_i))
              S_sym_blocks.append(0.5 * (blk + blk.T))
              pos += nb_i * nb_i
      except Exception:
        S_sym_blocks = None
      if (S_sym_blocks is not None):
        if has_sym:
          col_d = self._get_desym_col_norm2()
          if (col_d is not None):
            # M^{-1} = diag(1/col_d) @ M^T; exploit block-diagonality of S_sym
            inv_d = 1.0 / col_d
            S_desym = np.zeros((tot, tot), dtype=np.float64)
            p0 = 0
            for blk in S_sym_blocks:
              nb_i = blk.shape[0]
              if (nb_i > 0):
                U_blk = self.mat[:, p0:p0 + nb_i] * inv_d[np.newaxis, p0:p0 + nb_i]
                S_desym += np.dot(U_blk, np.dot(blk, U_blk.T))
              p0 += nb_i
          else:
            S_sym_full = np.zeros((tot, tot), dtype=np.float64)
            p0 = 0
            for blk in S_sym_blocks:
              nb_i = blk.shape[0]
              S_sym_full[p0:p0 + nb_i, p0:p0 + nb_i] = blk
              p0 += nb_i
            inv_mat = np.linalg.inv(self.mat)
            S_desym = np.dot(inv_mat.T, np.dot(S_sym_full, inv_mat))
          S_desym = 0.5 * (S_desym + S_desym.T)
        else:
          S_desym = S_sym_blocks[0].copy()
      else:
        S_desym = self._compute_analytical_overlap()
        if has_sym:
          S_sym_blocks = []
          p0 = 0
          for nb in self.N_bas:
            nb_i = int(nb)
            M_blk = self.mat[:, p0:p0 + nb_i]
            blk = np.dot(M_blk.T, np.dot(S_desym, M_blk)) if (nb_i > 0) else np.zeros((0, 0), dtype=np.float64)
            S_sym_blocks.append(0.5 * (blk + blk.T))
            p0 += nb_i
        else:
          S_sym_blocks = [S_desym.copy()]
    else:
      S_int = self._compute_analytical_overlap()
      f_vec = self.fact if (self.fact is not None) else np.ones(tot, dtype=np.float64)
      S_molden = (f_vec[:, np.newaxis] * S_int) * f_vec[np.newaxis, :]
      S_molden = 0.5 * (S_molden + S_molden.T)
      S_sym_blocks = [S_molden]
      S_desym = S_molden
    self._overlap_cache = (S_sym_blocks, S_desym)
    return self._overlap_cache

  # Construct raw AO or Löwdin-orthonormalized AO orbital entries
  def _build_ao_orbitals(self, lowdin=False, sym_adapted=True, _h5f=None):
    has_sym = (len(self.N_bas) > 1)
    use_sym = bool(sym_adapted) and has_sym and (self.sbf_meta is not None)
    key = (bool(lowdin), use_sym)
    if (key in self._ao_sets_cache):
      return [dict(o, coeff=o['coeff']) for o in self._ao_sets_cache[key]]

    tot = int(sum(self.N_bas))
    f_vec = self.fact if (self.fact is not None) else np.ones(tot, dtype=np.float64)
    orbs = []

    if use_sym:
      uniq_names = self._disambiguated_center_labels(self.unique_center_names)
      if lowdin:
        S_sym_blocks, _ = self._get_overlap_matrices(_h5f=_h5f)
        C_eval = np.zeros((tot, tot), dtype=np.float64)
        p0 = 0
        for blk in S_sym_blocks:
          nb_i = blk.shape[0]
          if (nb_i > 0):
            X_blk = _matrix_inv_sqrt(blk)
            C_eval[p0:p0 + nb_i, :] = np.dot(X_blk.T, self.mat[:, p0:p0 + nb_i].T)
          p0 += nb_i
      else:
        C_eval = np.ascontiguousarray(self.mat.T, dtype=np.float64)
      for idx_0, meta in enumerate(self.sbf_meta):
        s_idx, loc_idx, c_1, s_1, l, m, tl, is_cart = meta
        irrep_lbl = self.irrep[s_idx]
        cname = uniq_names[c_1 - 1] if (1 <= c_1 <= len(uniq_names)) else str(c_1)
        sh_str = _format_basis_shell_comp(s_1, l, m, tl, is_cart)
        lbl = '{0} [{1}, {2}]: {3} {4}'.format(idx_0 + 1, irrep_lbl, loc_idx, cname, sh_str)
        orbs.append({
          'ene': 0.0, 'occup': 0.0, 'sym': irrep_lbl, 'type': '?',
          'label': lbl, 'coeff': C_eval[idx_0].copy(),
        })
    else:
      atom_names = self._disambiguated_center_labels([c['name'] for c in self.centers])
      order = np.argsort([m[0] for m in self.bf_meta], kind='mergesort')
      if lowdin:
        S_sym_blocks, S_desym = self._get_overlap_matrices(_h5f=_h5f)
        col_d = self._get_desym_col_norm2() if has_sym else None
        if (col_d is not None) and (S_sym_blocks is not None):
          # Orthonormal symmetry basis U = M @ diag(col_d^{-1/2}) block-diagonalizes S_desym
          inv_sd = 1.0 / np.sqrt(col_d)
          eigs_blocks = []
          max_w = 0.0
          p0 = 0
          for blk in S_sym_blocks:
            nb_i = blk.shape[0]
            if (nb_i > 0):
              sc = inv_sd[p0:p0 + nb_i]
              s_tilde = (sc[:, np.newaxis] * blk) * sc[np.newaxis, :]
              w_b, v_b = np.linalg.eigh(0.5 * (s_tilde + s_tilde.T))
              mw = float(np.max(w_b))
              if (mw > max_w):
                max_w = mw
              eigs_blocks.append((p0, nb_i, w_b, v_b))
            p0 += nb_i
          X_desym = np.zeros((tot, tot), dtype=np.float64)
          if (max_w > 0.0):
            thr = 1e-10 * max_w
            for p0, nb_i, w_b, v_b in eigs_blocks:
              inv_sw = np.where(w_b > thr, 1.0 / np.sqrt(np.maximum(w_b, thr)), 0.0)
              U_blk = self.mat[:, p0:p0 + nb_i] * inv_sd[np.newaxis, p0:p0 + nb_i]
              UV = np.dot(U_blk, v_b)
              X_desym += np.dot(UV * inv_sw[np.newaxis, :], UV.T)
          X_desym = 0.5 * (X_desym + X_desym.T)
        else:
          X_desym = _matrix_inv_sqrt(S_desym)
        C_rows = np.ascontiguousarray((X_desym[:, order] * f_vec[:, np.newaxis]).T, dtype=np.float64)
      else:
        C_rows = None
      sym_tag = 'z' if has_sym else (self.irrep[0] if (len(self.irrep) == 1) else 'z')
      for disp_i, raw_i in enumerate(order):
        r_idx = int(raw_i)
        c_1, s_1, l, m, tl, is_cart = self.bf_meta[r_idx]
        cname = atom_names[c_1 - 1] if (1 <= c_1 <= len(atom_names)) else str(c_1)
        sh_str = _format_basis_shell_comp(s_1, l, m, tl, is_cart)
        lbl = '{0}: {1} {2}'.format(disp_i + 1, cname, sh_str)
        if lowdin:
          cf = C_rows[disp_i].copy()
        else:
          cf = np.zeros(tot, dtype=np.float64)
          cf[r_idx] = f_vec[r_idx]
        orbs.append({
          'ene': 0.0, 'occup': 0.0, 'sym': sym_tag, 'type': '?',
          'label': lbl, 'coeff': cf,
        })

    self._ao_sets_cache[key] = orbs
    return [dict(o, coeff=o['coeff']) for o in orbs]

  # Obtain a different type of MO or AO/Löwdin AO orbitals
  def get_orbitals(self, density, root, _h5f=None):
    if ((density, root) == self.current_orbs):
      return
    if (density in ('AO', 'Löwdin AO')):
      if ((self.current_orbs is not None) and (self.current_orbs[0] not in ('AO', 'Löwdin AO'))):
        self._saved_non_ao = (self.current_orbs, self.MO, self.MO_a, self.MO_b)
      lowdin = (density == 'Löwdin AO')
      sym_adapted = (root != 'atom') and (len(self.N_bas) > 1)
      self.MO = self._build_ao_orbitals(lowdin=lowdin, sym_adapted=sym_adapted, _h5f=_h5f)
      self.MO_a = []
      self.MO_b = []
      self.current_orbs = (density, root)
      return
    if ((self._saved_non_ao is not None) and (self._saved_non_ao[0] == (density, root))):
      _, self.MO, self.MO_a, self.MO_b = self._saved_non_ao
      self.current_orbs = (density, root)
      return
    if ((self.type != 'hdf5') or (self.file != self.h5file)):
      if ((density == 'State') and (self.base_MO is not None)):
        self.MO = self.base_MO[0]
        self.MO_a = self.base_MO['a']
        self.MO_b = self.base_MO['b']
        self.current_orbs = (density, root)
      return
    _open_h5 = (lambda path: contextlib.nullcontext(_h5f)) if (_h5f is not None) else (lambda path: h5py.File(path, 'r'))
    # in a PT2 calculation, density matrices include all orbitals (not only active)
    fix_frozen = False
    if (self.wf == 'PT2'):
      if (density == 'State'):
        fix_frozen = True
      tp_act = set([o['type'] for o in self.base_MO[0]])
      tp_act -= set(['F', 'D'])
    elif (self.wf == 'SI'):
      tp_act = ['?']
    else:
      tp_act = ['1', '2', '3']
    sym = 0
    transpose = False
    sdm = False
    # Depending on the type of density selected, read the matrix
    # and choose the appropriate method to get the orbitals
    if (density == 'State'):
      if (root == 0):
        if (self.wf == 'SI'):
          algo = 'eigsort'
          n = len(self.roots)-1
          with _open_h5(self.file) as f:
            tdm = f['SFS_TRANSITION_DENSITIES']
            step = get_step(tdm, 'TDMs')
            dm = np.zeros(tdm.shape[2])
            diag_idx = np.arange(n)
            for k_start in range(0,tdm.shape[2],step):
              k_end = min(k_start+step,tdm.shape[2])
              sub_block = tdm[:,:,k_start:k_end]
              dm[k_start:k_end] += np.sum(sub_block[diag_idx, diag_idx, :], axis=0)
            if (self.sdm):
              tsdm = f['SFS_TRANSITION_SPIN_DENSITIES']
              step = get_step(tsdm, 'TSDMs')
              sdm = np.zeros(tsdm.shape[2])
              for k_start in range(0,tsdm.shape[2],step):
                k_end = min(k_start+step,tdm.shape[2])
                sub_block = tsdm[:,:,k_start:k_end]
                sdm[k_start:k_end] += np.sum(sub_block[diag_idx, diag_idx, :], axis=0)
          dm /= n
          if (self.sdm):
            sdm /= n
        else:
          if (self.sdm):
            algo = 'eig'
            dm = np.diag([o['occup'] for o in self.base_MO[0] if (o['type'] in tp_act)])
            with _open_h5(self.file) as f:
              sdm = np.mean(f['SPINDENSITY_MATRIX'], axis=0)
          else:
            algo = 'non'
            self.MO = self.base_MO[0]
            self.MO_a = self.base_MO['a']
            self.MO_b = self.base_MO['b']
      else:
        algo = 'eig'
        with h5py.File(self.file, 'r') as f:
          if (self.wf == 'SI'):
            algo += 'sort'
            dm = f['SFS_TRANSITION_DENSITIES'][root-1,root-1,:]
            if (self.sdm):
              sdm = f['SFS_TRANSITION_SPIN_DENSITIES'][root-1,root-1,:]
          else:
            dm = f['DENSITY_MATRIX'][root-1,:]
            if (self.sdm):
              sdm = f['SPINDENSITY_MATRIX'][root-1,:]
    elif (density == 'Spin'):
      algo = 'eig'
      if (root == 0):
        if (self.wf == 'SI'):
          algo += 'sort'
          n = len(self.roots)-1
          with h5py.File(self.file, 'r') as f:
            dm = f['SFS_TRANSITION_SPIN_DENSITIES'][0,0,:]
            for i in range(1, n):
              dm += f['SFS_TRANSITION_SPIN_DENSITIES'][i,i,:]
          dm /= n
        else:
          with h5py.File(self.file, 'r') as f:
            dm = np.mean(f['SPINDENSITY_MATRIX'], axis=0)
      else:
        with h5py.File(self.file, 'r') as f:
          if (self.wf == 'SI'):
            algo += 'sort'
            dm = f['SFS_TRANSITION_SPIN_DENSITIES'][root-1,root-1,:]
          else:
            dm = f['SPINDENSITY_MATRIX'][root-1,:]
    elif (density.split()[0] in ['Difference', 'Transition']):
      r1 = root[0] - 1
      r2 = root[1] - 1
      if (density == 'Difference'):
        algo = 'eig'
        with h5py.File(self.file, 'r') as f:
          if (self.wf == 'SI'):
            algo += 'sort'
            dm = f['SFS_TRANSITION_DENSITIES'][r2,r2,:] - f['SFS_TRANSITION_DENSITIES'][r1,r1,:]
            if (self.sdm):
              sdm = f['SFS_TRANSITION_SPIN_DENSITIES'][r2,r2,:] - f['SFS_TRANSITION_SPIN_DENSITIES'][r1,r1,:]
          else:
            dm = f['DENSITY_MATRIX'][r2,:] - f['DENSITY_MATRIX'][r1,:]
            if (self.sdm):
              sdm = f['SPINDENSITY_MATRIX'][r2,:] - f['SPINDENSITY_MATRIX'][r1,:]
      elif (density.startswith('Transition')):
        if (r1 > r2):
          r1, r2 = (r2, r1)
          transpose = True
        algo = 'svd'
        fact = 0
        if ('(alpha)' in density):
          fact = 1
        elif ('(beta)' in density):
          fact = -1
        with h5py.File(self.file, 'r') as f:
          if (self.wf == 'SI'):
            # find the symmetry of the transition
            sym = f.attrs['STATE_IRREPS']
            sym = symmult[sym[r1]-1, sym[r2]-1]
            dm = f['SFS_TRANSITION_DENSITIES'][r1,r2,:]
            if (fact != 0):
              dm = (dm + fact * f['SFS_TRANSITION_SPIN_DENSITIES'][r1,r2,:]) / np.sqrt(2)
          else:
            n = r2*(r2-1)//2+r1
            dm = f['TRANSITION_DENSITY_MATRIX'][n,:]
            if (fact != 0):
              dm = (dm + fact * f['TRANSITION_SPIN_DENSITY_MATRIX'][n,:]) / np.sqrt(2)
    elif (density == 'WFA'):
      algo = 'non'
      label = self.wfa_orbs[root]
      new_MO = []
      with h5py.File(self.h5file, 'r') as f:
        occ = f['WFA/DESYM_{0}_OCCUPATIONS'.format(label)][:]
        norb = len(occ)
        vec = np.reshape(f['WFA/DESYM_{0}_VECTORS'.format(label)], (norb, -1))
      hide_zero = ('_NDO' in label) or ('_NTO' in label)
      for i,o in enumerate(occ):
        new_MO.append({'coeff': vec[i,:], 'occup': o, 'type': '?', 'ene': 0.0, 'sym': 'z', 'hide': (hide_zero and (np.abs(o) < 1e-6))})
      # if these are NTOs, split in hole and particle
      ntos = ('_NTO' in label) and (norb%2 == 0)
      if (ntos):
        for i in range(norb//2):
          if (not np.isclose(occ[i], -occ[-i-1], atol=self.eps)):
            ntos = False
            break
      if (ntos):
        self.MO = []
        self.MO_a = sorted(new_MO[int(norb/2):], key=lambda i: i['occup'], reverse=True)
        self.MO_b = sorted(new_MO[:int(norb/2)], key=lambda i: i['occup'])
        for o in self.MO_b:
          o['occup'] *= -1
      else:
        self.MO = new_MO
        self.MO_a = []
        self.MO_b = []
    if (sdm is not False):
      if (np.allclose(sdm, 0)):
        sdm = False
    # In RASSI, DMs are stored in (symmetrized) AO basis
    if ((self.wf == 'SI') and ('non' not in algo)):
      with h5py.File(self.file, 'r') as f:
        S = f['AO_OVERLAP_MATRIX'][:]
      tot = sum(self.N_bas)
      full_S = np.zeros((tot, tot))
      full_D = np.zeros((tot, tot))
      if (sdm is not False):
        full_sD = np.zeros((tot, tot))
      i = 0
      k = 0
      for s1,n1 in enumerate(self.N_bas):
        j1 = np.sum(self.N_bas[:s1])
        full_S[j1:j1+n1,j1:j1+n1] = np.reshape(S[i:i+n1*n1], (n1, n1))
        i += n1*n1
        s2 = np.flatnonzero(symmult[s1,:] == sym)[0]
        n2 = self.N_bas[s2]
        j2 = np.sum(self.N_bas[:s2])
        full_D[j2:j2+n2,j1:j1+n1] = np.reshape(dm[k:k+n1*n2], (n2, n1))
        if (sdm is not False):
          full_sD[j2:j2+n2,j1:j1+n1] = np.reshape(sdm[k:k+n1*n2], (n2, n1))
        k += n1*n2
      S = full_S
      dm = full_D
      if (sdm is not False):
        sdm = full_sD
      s, V = np.linalg.eigh(S)
      sqrtS = np.dot(V * np.sqrt(s), V.T)
      # convert to Löwdin-orthogonalized symmetrized AOs
      dm = np.dot(sqrtS, np.dot(dm, sqrtS))
      if (sdm is not False):
        sdm = np.dot(sqrtS, np.dot(sdm, sqrtS))
      X = np.dot(V / np.sqrt(s), V.T)
      AO = True
    else:
      AO = False
    # Now obtain the MOs from the density matrix
    mix_threshold = 1.0-1e-4
    # as eigenvectors
    if ('eig' in algo):
      dmlist = [dm, None, None]
      MOlist = ['MO', 'MO_a', 'MO_b']
      if (sdm is not False):
        dmlist[1] = 0.5 * (dm + sdm) # alpha density
        dmlist[2] = 0.5 * (dm - sdm) # beta density
      for dm_,MO_ in zip(dmlist, MOlist):
        if (dm_ is None):
          setattr(self, MO_, [])
          continue
        # In AO (RASSI), there is no "base" set of MOs, use Löwdin symmetrized AOs
        if (AO):
          new_MO = []
          for s,nbas in enumerate(self.N_bas):
            new_MO.extend([{'sym': self.irrep[s], 'type': '?', 'ene': 0.0} for i in range(nbas)])
          for i,o in enumerate(new_MO):
            o['coeff'] = X[:,i]
          act = new_MO
        else:
          new_MO = [dict(o, coeff=o['coeff'].copy()) for o in self.base_MO[0]]
          act = [o for o in new_MO if (o['type'] in tp_act)]
          if ((density == 'State') and (MO_ in ['MO_a', 'MO_b'])):
            for o in new_MO:
              if (o['type'] not in tp_act):
                o['occup'] *= 0.5
        if (density in ['Difference', 'Spin']):
          for o in new_MO:
            o['hide'] = True
            o['occup'] = 0.0
            o['ene'] = 0.0
        # If density matrix is one-dimensional (e.g. from CASPT2), it is stored by symmetry blocks,
        # reconstruct the full matrix
        if (len(dm_.shape) == 1):
          full_dm = np.zeros((len(act), len(act)))
          nMO = [(sum(self.N_bas[:i]), sum(self.N_bas[:i+1])) for i in range(len(self.N_bas))]
          j = 0
          k = 0
          for i,nbas in zip(nMO, self.N_bas):
            n = len([o for o in new_MO[i[0]:i[1]] if (o['type'] in tp_act)])
            j1 = int(n*(n+1)/2)
            sym_dm = np.zeros((n, n))
            sym_dm[np.tril_indices(n, 0)] = dm_[j:j+j1]
            sym_dm = sym_dm + np.tril(sym_dm, -1).T
            full_dm[k:k+n,k:k+n] = sym_dm
            j += j1
            k += n
          dm_ = full_dm
        for s in set([o['sym'] for o in act]):
          symidx = [i for i,o in enumerate(act) if (o['sym'] == s)]
          symdm = dm_[np.ix_(symidx,symidx)]
          symact = [act[i] for i in symidx]
          occ, vec = np.linalg.eigh(symdm)
          # Match similar orbitals
          if ('sort' in algo):
            idx = occ.argsort()[::-1]
          else:
            freevec = [1 for i in symidx]
            idx = [-1 for i in symidx]
            for i in range(len(symidx)):
              idx[i] = np.argmax(abs(vec[i,:]*freevec))
              if (vec[i,idx[i]] < 0.0):
                vec[:,idx[i]] *= -1
              freevec[idx[i]] = 0
          occ = occ[idx]
          vec = vec[:,idx]
          # Check contributions for each orbital, if there are significant
          # contributions from several types, mark this type as '?'
          mix = []
          for i in range(vec.shape[1]):
            types = []
            for a in tp_act:
              if (sum([j**2 for n,j in enumerate(vec[:,i]) if (symact[n]['type']==a)]) > mix_threshold):
                types.append(a)
            mix.append(types[0] if (len(types) == 1) else '?')
          new_coeff = np.dot(vec.T, [o['coeff'] for o in symact])
          # If in AO, desymmetrize the resulting MOs
          if (AO):
            if (len(self.N_bas) > 1):
              new_coeff = np.dot(new_coeff, self.mat.T)
            occ[np.abs(occ) < 10*self.eps] = 0.0
          for o,n,c,t in zip(symact, occ, new_coeff, mix):
            o['hide'] = False
            o['occup'] = n
            o['coeff'] = c
            o['type'] = t
            o['ene'] = 0.0
          if (density in ['Difference', 'Spin']):
            for o in symact:
              #if (np.abs(o['occup']) < self.eps):
              if (np.abs(o['occup']) < 1e-6):
                o['hide'] = True
        if (fix_frozen):
          f_occ = 1.0 if (MO_ in ['MO_a', 'MO_b']) else 2.0
          for o in new_MO:
            if (o['type'] == 'F'):
              o['occup'] = f_occ
        setattr(self, MO_, new_MO)
    # as singular vectors
    elif ('svd' in algo):
      if (AO):
        new_MO_l = []
        new_MO_r = []
        for s,nbas in enumerate(self.N_bas):
          new_MO_l.extend([{'sym': self.irrep[s], 'type': '?', 'ene': 0.0} for i in range(nbas)])
          new_MO_r.extend([{'sym': self.irrep[s], 'type': '?', 'ene': 0.0} for i in range(nbas)])
        for i,(o_l,o_r) in enumerate(zip(new_MO_l, new_MO_r)):
          o_l['coeff'] = X[:,i]
          o_r['coeff'] = X[:,i]
        act_l = new_MO_l
        act_r = new_MO_r
      else:
        new_MO_l = [dict(o, coeff=o['coeff'].copy()) for o in self.base_MO[0]]
        new_MO_r = [dict(o, coeff=o['coeff'].copy()) for o in self.base_MO[0]]
        act_l = [o for o in new_MO_l if (o['type'] in tp_act)]
        act_r = [o for o in new_MO_r if (o['type'] in tp_act)]
      for o in new_MO_l + new_MO_r:
        o['hide'] = True
        o['occup'] = 0.0
        o['ene'] = 0.0
      rl_sort = np.array([-1 for i in act_l])
      for s in set([o['sym'] for o in act_l]):
        s1 = self.irrep.index(s)
        s2 = np.flatnonzero(symmult[s1,:] == sym)[0]
        symidx1 = [i for i,o in enumerate(act_l) if (o['sym'] == s)]
        symidx2 = [i for i,o in enumerate(act_r) if (o['sym'] == self.irrep[s2])]
        symdm = dm[np.ix_(symidx1,symidx2)]
        symact_l = [act_l[i] for i in symidx1]
        symact_r = [act_r[i] for i in symidx2]
        if (not np.allclose(symdm, 0)):
          vec_l, occ, vec_r = np.linalg.svd(symdm)
          vec_r = vec_r.T
          mix_l = []
          mix_r = []
          for i in range(vec_l.shape[1]):
            types = []
            for a in tp_act:
              if (sum([j**2 for n,j in enumerate(vec_l[:,i]) if (symact_l[n]['type']==a)]) > mix_threshold):
                types.append(a)
            mix_l.append(types[0] if (len(types) == 1) else '?')
          for i in range(vec_r.shape[1]):
            types = []
            for a in tp_act:
              if (sum([j**2 for n,j in enumerate(vec_r[:,i]) if (symact_r[n]['type']==a)]) > mix_threshold):
                types.append(a)
            mix_r.append(types[0] if (len(types) == 1) else '?')
          new_coeff_l = np.dot(vec_l.T, [o['coeff'] for o in symact_l])
          new_coeff_r = np.dot(vec_r.T, [o['coeff'] for o in symact_r])
          for i,j in zip(symidx1, symidx2):
            rl_sort[j] = i
        else:
          continue
        if (AO):
          if (len(self.N_bas) > 1):
            new_coeff_l = np.dot(new_coeff_l, self.mat.T)
            new_coeff_r = np.dot(new_coeff_r, self.mat.T)
          occ[np.abs(occ) < 10*self.eps] = 0.0
        for o_l,o_r,n,cl,cr,tl,tr in zip(symact_l, symact_r, occ, new_coeff_l, new_coeff_r, mix_l, mix_r):
          o_l['hide'] = False
          o_l['occup'] = n**2/2
          o_l['coeff'] = cl
          o_l['type'] = tl
          o_r['hide'] = False
          o_r['occup'] = n**2/2
          o_r['coeff'] = cr
          o_r['type'] = tr
        for o in symact_l+symact_r:
          #if (np.abs(o['occup']) < self.eps):
          if (np.abs(o['occup']) < 1e-6):
            o['hide'] = True
      # reorder the right NTOs to match them with the left, since they may come from different symmetries
      resort = list(new_MO_r)
      for i in np.flatnonzero(rl_sort >=0):
        resort[i] = new_MO_r[rl_sort[i]]
      new_MO_r = resort
      self.MO = []
      if (transpose):
        self.MO_a = new_MO_l
        self.MO_b = new_MO_r
      else:
        self.MO_a = new_MO_r
        self.MO_b = new_MO_l
    self.current_orbs = (density, root)

  # Read basis set from a Molden file
  def read_molden_basis(self):
    with open(self.file, 'r') as f:
      # Molden supports up to g functions, and by default all are Cartesian
      ang_labels = 'spdfg'
      cart = [False, True, True, True, True]
      # Specify the order of the Cartesian components according to the convention (see ang)
      order = []
      order.append([0])
      order.append([-1, 0, 1])
      order.append([-2, 1, 3, -1, 0, 2])
      order.append([-3, 3, 6, 0, -2, -1, 2, 5, 4, 1])
      order.append([-4, 6, 10, -3, -2, 2, 7, 5, 9, -1, 1, 8, 0, 3, 4])
      maxl = 0
      done = True
      if (re.search(r'\[MOLDEN FORMAT\]', f.readline(), re.IGNORECASE)):
        done = False
        num = None
      line = ' '
      while ((not done) and (line != '')):
        line = f.readline()
        # Read the geometry
        if re.search(r'\[N_ATOMS\]', line, re.IGNORECASE):
          num = int(f.readline())
        elif re.search(r'\[ATOMS\]', line, re.IGNORECASE):
          unit = 1
          if (re.search(r'Angs', line, re.IGNORECASE)):
            unit = angstrom
          self.centers = []
          if (num is None):
            num = 0
            while True:
              save = f.tell()
              try:
                l, _, q_str, x, y, z = f.readline().split()
                q_val = fortran_float(q_str)
                q = min(maxZ, max(0, int(round(q_val))))
                self.centers.append({'name':l, 'Z':q, 'charge':float(q_val), 'xyz':np.array([fortran_float(x), fortran_float(y), fortran_float(z)])*unit})
                num += 1
              except:
                f.seek(save)
                break
          else:
            for i in range(num):
              l, _, q_str, x, y, z = f.readline().split()
              q_val = fortran_float(q_str)
              q = min(maxZ, max(0, int(round(q_val))))
              self.centers.append({'name':l, 'Z':q, 'charge':float(q_val), 'xyz':np.array([fortran_float(x), fortran_float(y), fortran_float(z)])*unit})
          self.geomcenter = (np.amin([c['xyz'] for c in self.centers], axis=0) + np.amax([c['xyz'] for c in self.centers], axis=0))/2
        # Read tags for spherical shells
        elif re.search(r'\[5D\]', line, re.IGNORECASE):
          cart[2] = False
          cart[3] = False
        elif re.search(r'\[5D7F\]', line, re.IGNORECASE):
          cart[2] = False
          cart[3] = False
        elif re.search(r'\[5D10F\]', line, re.IGNORECASE):
          cart[2] = False
          cart[3] = True
        elif re.search(r'\[7F\]', line, re.IGNORECASE):
          cart[3] = False
        elif re.search(r'\[9G\]', line, re.IGNORECASE):
          cart[4] = False
        # Make sure we read the basis after the Cartesian types are known
        # (we still assume [MO] will be after all this)
        elif re.search(r'\[GTO\]', line, re.IGNORECASE):
          save_GTO = f.tell()
        # Read basis functions: a series of blank-separated blocks
        # starting with center number and followed by all the shells,
        # each is the angular momentum letter and number of primitives,
        # plus this number of exponents and coefficients.
        elif re.search(r'\[MO\]', line, re.IGNORECASE):
          save_MO = f.tell()
          f.seek(save_GTO)
          bf_id = []
          while (True):
            save = f.tell()
            # First find out if this is another center, or the basis set
            # specification has finished
            try:
              n = int(f.readline().split()[0])
            except:
              f.seek(save)
              break
            try:
              self.centers[n-1]['cart'] = []
            except IndexError:
              error = 'Basis functions found for unspecified centers. Broken molden file?'
              raise Exception(error)
            basis = {}
            # Read the shells for this center
            while (True):
              try:
                l, nprim = f.readline().split()[0:2]
                nprim = int(nprim)
                # The special label "sp" has the same exponent
                # but different coefficients for s and p functions
                if (l.lower() == 'sp'):
                  if (0 not in basis):
                    basis[0] = []
                  basis[0].append([0, []])
                  if (1 not in basis):
                    basis[1] = []
                  basis[1].append([0, []])
                  for i in range(nprim):
                    e, c1, c2 = (fortran_float(i) for i in f.readline().split()[0:3])
                    basis[0][-1][1].append([e, c1])
                    basis[1][-1][1].append([e, c2])
                  bf_id.append([n, len(basis[0]), 0, 0])
                  if (cart[0]):
                    self.centers[n-1]['cart'].append((0, len(basis[0])-1))
                  if (cart[1]):
                    self.centers[n-1]['cart'].append((1, len(basis[1])-1))
                  for i in order[1]:
                    bf_id.append([n, len(basis[1]), -1, i])
                else:
                  l = ang_labels.index(l.lower())
                  if (l not in basis):
                    basis[l] = []
                  basis[l].append([0, []])
                  # Read exponents and coefficients
                  for i in range(nprim):
                    e, c = (fortran_float(i) for i in f.readline().split()[0:2])
                    basis[l][-1][1].append([e, c])
                  # Set up the basis_id
                  if (cart[l]):
                    self.centers[n-1]['cart'].append((l, len(basis[l])-1))
                    for i in order[l]:
                      bf_id.append([n, len(basis[l]), -l, i])
                  else:
                    for i in range(l+1):
                      bf_id.append([n, len(basis[l]), l, i])
                      if (i > 0):
                        bf_id.append([n, len(basis[l]), l, -i])
              except:
                break
            try:
              nl = max(basis.keys())
            except ValueError:
              nl = -1
            maxl = max(maxl, nl)
            self.centers[n-1]['basis'] = [[] for i in range(nl+1)]
            for i in basis.keys():
              self.centers[n-1]['basis'][i] = basis[i][:]
          # At this point each center[i]['basis'] is a list of maxl items, one for each value of l,
          # each item is a list of shells,
          # each item is [power of r**2, primitives],
          # each "primitives" is a list of [exponent, coefficient]
          f.seek(save_MO)
          done = True
      # Now get the normalization factors and invert l for Cartesian shells
      # The factor is 1/sqrt(N(lx)*N(ly)*N(lz)), where N(x) is the double factorial of 2*x-1
      # N(0)=1, N(1)=1, N(2)=1*3, N(3)=1*3*5, ...
      self.fact = np.full(len(bf_id), 1.0)
      bf_id = np.rec.fromrecords(bf_id, names='c, s, l, m')
      self.unique_center_names = [_clean_center_label(c['name']) for c in self.centers]
      self.bf_meta = [
        (int(b['c']), int(b['s']), abs(int(b['l'])), int(b['m']), abs(int(b['l'])), bool(b['l'] < 0))
        for b in bf_id
      ]
      self.sbf_meta = None
      self._overlap_cache = None
      self._ao_sets_cache = {}
      self._saved_non_ao = None
      self._esp_hermite_cache = OrderedDict()
      for i,c in enumerate(self.centers):
        c['bf_ids'] = np.where(bf_id['c'] == i+1)[0].tolist()
      for i,b in enumerate(bf_id):
        if (b['l'] < 0):
          b['l'] *= -1
          ly = int(np.floor((np.sqrt(8*(b['m']+b['l'])+1)-1)/2))
          lz = b['m']+b['l']-ly*(ly+1)//2
          lx = b['l']-ly
          ly -= lz
          lx = self._binom(2*lx, lx)*math.factorial(lx)//2**lx
          ly = self._binom(2*ly, ly)*math.factorial(ly)//2**ly
          lz = self._binom(2*lz, lz)*math.factorial(lz)//2**lz
          self.fact[i] = 1.0/np.sqrt(float(lx*ly*lz))
      # And get the indices for sorting the basis functions by center, l, m, shell
      self.bf_sort = np.argsort(bf_id, order=('c', 'l', 'm', 's'))
      self.head = f.tell()
      self.N_bas = [len(bf_id)]
      self.set_sph_c(maxl)
    # center of atoms with basis
    nb = [isEmpty(c['basis']) for c in self.centers]
    if (any(nb) and not all(nb)):
      xyz = [c['xyz'] for i,c in enumerate(self.centers) if not nb[i]]
      self.geomcenter = (np.amin(xyz, axis=0) + np.amax(xyz, axis=0))/2
    # Reading the basis set invalidates the orbitals, if any
    self.MO = None
    self.MO_a = None
    self.MO_b = None

  # Scale the primitive coefficients to normalize the radial part
  # Note that the coefficients refer to normalized primitives
  def normalize_rad(self):
    for c in self.centers:
      for l,ll in enumerate(c['basis']):
        for s in ll:
          prims = s[1]
          if (len(prims) == 1):
            prims[0][1] = 1.0
          else:
            ec = np.array(prims)
            nprim = ec.shape[0]
            # normalized primitives, so just sum the square coefficients
            integral = np.sum(ec[:,1]**2)
            # overlap between each pair of normalized primitives
            for i in range(nprim):
              for j in range(i+1, nprim):
                cc = ec[i,1]*ec[j,1]
                if (cc != 0.0):
                  true_l = l+2*s[0]
                  ep = np.sqrt(ec[i,0]*ec[j,0])
                  es = (ec[i,0]+ec[j,0])/2
                  integral += 2*cc*np.power(ep/es, 1.5+true_l)
            # normalize the coefficients
            fact = 1/np.sqrt(integral)
            for p in prims:
              p[1] *= fact

  # Read molecular orbitals from a Molden file
  def read_molden_MO(self):
    self.MO = []
    self.MO_a = []
    self.MO_b = []
    # Each orbital is a header with properties and a list of coefficients
    with open(self.file, 'r') as f:
      f.seek(self.head)
      next_line = None
      while (True):
        sym = '?'
        ene = 0.0
        spn = 'a'
        occ = 0.0
        try:
          while(True):
            if next_line:
              line = next_line
              next_line = None
            else:
              line = f.readline().split()
            if '=' in line[0]:
              line = [x.strip() for x in (''.join(line)).split('=')]
            tag = line[0].lower()
            if (tag == 'sym'):
              sym = re.sub(r'^\d*', '', line[1])
            elif (tag == 'ene'):
              try:
                ene = fortran_float(line[1])
              except ValueError:
                ene = np.nan
            elif (tag == 'spin'):
              spn = 'b' if (line[1] == 'Beta') else 'a'
            elif (tag == 'occup'):
              occ = fortran_float(line[1])
            else:
              next_line = line
              break
          cff = np.zeros(sum(self.N_bas))
          for i in range(sum(self.N_bas)):
            try:
              if next_line:
                line = next_line
                next_line = None
              else:
                line = f.readline().split()
              n, c = line
              cff[int(n)-1] = fortran_float(c)
            except ValueError:
              next_line = line
              break
          # Save the orbital as alpha or beta
          if (spn == 'b'):
            self.MO_b.append({'ene':ene, 'occup':occ, 'sym':sym, 'type':'?', 'coeff':self.fact*cff})
          else:
            self.MO_a.append({'ene':ene, 'occup':occ, 'sym':sym, 'type':'?', 'coeff':self.fact*cff})
        except:
          break
    # Build the list of irreps from the orbitals
    self.irrep = []
    for o in self.MO_a + self.MO_b:
      if (o['sym'] not in self.irrep):
        self.irrep.append(o['sym'])
    if (not self.MO_b):
      self.MO = self.MO_a
      self.MO_a = []
    self.base_MO = {0: self.MO, 'a': self.MO_a, 'b': self.MO_b}
    self.current_orbs = ('State', 0)
    self._saved_non_ao = None

  # Read molecular orbitals from an InpOrb file
  def read_inporb_MO(self, infile):
    if (self.type != 'hdf5'):
      return 'Current file is not HDF5'
    self.file = infile
    self.inporb = 0
    sections = {}
    with open(infile, 'r') as f:
      line = f.readline()
      # First read the header section (which must be the first) and
      # make sure the number of basis functions matches the current values
      while ((not line.startswith('#INFO')) and (line != '')):
        line = f.readline()
      sections['INFO'] = True
      line = str(f.readline()).strip()
      self.title = line.lstrip('*')
      uhf, nsym, _ = (int(i) for i in f.readline().split())
      N_bas = np.array([int(i) for i in f.readline().split()])
      nMO = np.array([int(i) for i in f.readline().split()])
      irrep = self.irrep
      if (not np.array_equal(N_bas, self.N_bas)):
        # Allow files with desymmetrized orbitals (e.g. NTOrb.SO)
        if ((len(N_bas) == 1) and (N_bas[0] == sum(self.N_bas))):
          irrep = ['?']
        else:
          return 'Incompatible InpOrb data'
      tot_mo = int(sum(nMO))
      tot_bas = int(sum(N_bas))
      has_sym = (len(N_bas) > 1)
      # Clear orbitals and decide whether or not beta orbitals will be read
      self.MO = [{} for _ in range(tot_mo)]
      if (uhf):
        self.MO_b = [{} for _ in range(tot_mo)]
      else:
        self.MO_a = []
        self.MO_b = []
      ii = [int(sum(N_bas[:i])) for i in range(len(N_bas))]
      jj = [int(sum(nMO[:i])) for i in range(len(nMO))]
      occ_vals = None
      uocc_vals = None
      ene_vals = None
      uene_vals = None

      def _read_section_data_lines():
        data_lines = []
        append = data_lines.append
        nxt = f.readline()
        while (nxt != '') and (not nxt.startswith('#')):
          if not nxt.lstrip().startswith('*'):
            append(nxt)
          nxt = f.readline()
        return (''.join(data_lines), nxt)

      def _assign_orb_blocks(target_mos, raw_txt, count_list):
        expected = sum(int(b) * int(cnt) for b, cnt in zip(N_bas, count_list))
        vals = _parse_float_text_fast(raw_txt, expected_n=expected)
        pos = 0
        for i_b, j_m, b_sz, cnt, sym_lbl in zip(ii, jj, N_bas, count_list, irrep):
          b_sz = int(b_sz)
          cnt = int(cnt)
          blk_n = cnt * b_sz
          if (cnt > 0):
            if (b_sz > 0):
              sub_2d = vals[pos:pos + blk_n].reshape(cnt, b_sz)
              if has_sym:
                full_2d = np.dot(sub_2d, np.ascontiguousarray(self.mat[:, i_b:i_b + b_sz].T))
              else:
                full_2d = np.zeros((cnt, tot_bas), dtype=np.float64)
                full_2d[:, i_b:i_b + b_sz] = sub_2d
              for loc_k, orb in enumerate(target_mos[j_m:j_m + cnt]):
                orb['sym'] = sym_lbl
                orb['coeff'] = full_2d[loc_k].copy()
            else:
              for orb in target_mos[j_m:j_m + cnt]:
                orb['sym'] = sym_lbl
                orb['coeff'] = np.zeros(tot_bas, dtype=np.float64)
          pos += blk_n

      line = f.readline()
      # Read until EOF
      while (line != ''):
        while ((not line.startswith('#')) and (line != '')):
          line = f.readline()
        if (line == ''):
          break
        if (line.startswith('#ORB')):
          sections['ORB'] = True
          raw_txt, line = _read_section_data_lines()
          _assign_orb_blocks(self.MO, raw_txt, nMO)
        elif (line.startswith('#UORB')):
          sections['UORB'] = True
          raw_txt, line = _read_section_data_lines()
          if (uhf):
            _assign_orb_blocks(self.MO_b, raw_txt, nMO)
        elif (line.startswith('#OCC')):
          sections['OCC'] = True
          raw_txt, line = _read_section_data_lines()
          occ_vals = _parse_float_text_fast(raw_txt, expected_n=tot_mo)
        elif (line.startswith('#UOCC')):
          sections['UOCC'] = True
          raw_txt, line = _read_section_data_lines()
          if (uhf):
            uocc_vals = _parse_float_text_fast(raw_txt, expected_n=tot_mo)
        elif (line.startswith('#ONE')):
          sections['ONE'] = True
          raw_txt, line = _read_section_data_lines()
          ene_vals = _parse_float_text_fast(raw_txt, expected_n=tot_mo)
        elif (line.startswith('#UONE')):
          sections['UONE'] = True
          raw_txt, line = _read_section_data_lines()
          if (uhf):
            uene_vals = _parse_float_text_fast(raw_txt, expected_n=tot_mo)
        elif (line.startswith('#INDEX')):
          sections['INDEX'] = True
          idx = ''
          for i, b, n in zip(jj, N_bas, nMO):
            f.readline()
            while (len(idx) < i + n):
              idx += f.readline().split()[1]
          for i, o in enumerate(self.MO):
            o['type'] = idx[i].upper()
            o.pop('newtype', None)
          for i, o in enumerate(self.MO_b):
            o['type'] = idx[i].upper()
            o.pop('newtype', None)
          line = f.readline()
        else:
          line = f.readline()
      if (sections.get('ORB')):
        if (uhf and (not sections.get('UORB'))):
          return 'No UORB section'
      else:
        return 'No ORB section'
      # Assign occupations
      if (sections.get('OCC')):
        if (uhf and (not sections.get('UOCC'))):
          return 'No UOCC section'
        for o, v in zip(self.MO, occ_vals.tolist()):
          o['occup'] = v
        if (uhf):
          for o, v in zip(self.MO_b, uocc_vals.tolist()):
            o['occup'] = v
      else:
        for o in self.MO + self.MO_b:
          o['occup'] = 0.0
      # Assign energies
      if (sections.get('ONE')):
        if (uhf and (not sections.get('UONE'))):
          return 'No UONE section'
        for o, v in zip(self.MO, ene_vals.tolist()):
          o['ene'] = v
        if (uhf):
          for o, v in zip(self.MO_b, uene_vals.tolist()):
            o['ene'] = v
      else:
        for o in self.MO + self.MO_b:
          o['ene'] = 0.0
    # Clear types
    if (not sections.get('INDEX')):
      for o in self.MO + self.MO_b:
        o['type'] = '?'
        o.pop('newtype', None)

    if (self.MO_b):
      self.MO_a = self.MO
      self.MO = []
    self.roots = [(0, 'InpOrb')]
    self.sdm = None
    self.tdm = None
    self.wfa_orbs = []
    self.base_MO = {0: self.MO, 'a': self.MO_a, 'b': self.MO_b}
    self.current_orbs = ('State', 0)
    self._saved_non_ao = None

    return True

  # Set the Cartesian coefficients for spherical harmonics
  def set_sph_c(self, maxl):
    self.sph_c = []
    for l in range(maxl+1):
      s = _SPH_C_CACHE.get(l)
      if (s is None):
        s = {}
        for m in range(-l, l+1):
          s[m] = []
          for lx in range(l+1):
            for ly in range(l-lx+1):
              lz = l - lx - ly
              c = float(self._c_sph(l, m, lx, ly, lz))
              c = np.sign(c)*np.sqrt(abs(c))
              if (c != 0):
                s[m].append([c, [lx, ly, lz]])
        _SPH_C_CACHE[l] = s
      self.sph_c.append(s)
    # Now sph_c is a list of items for each l,
    # each item is a dict for each m,
    # each item is a list for each non-zero contribution,
    # each item is a list of coefficient and [lx, ly, lz] (x**lx * y**ly * z**lz)

  # Compute the angular component with quantum numbers l,m in an x,y,z grid
  # If cart=True, this is for a Cartesian shell
  def ang(self, x, y, z, l, m, cart=False, der=0):
    if (cart):
      # For Cartesian shells, m does not actually contain m, but:
      # m = T(ly+lz)-(lx+ly), where T(n) = n*(n+1)/2 is the nth triangular number
      ly = int(np.floor((np.sqrt(8*(m+l)+1)-1)/2))
      lz = m+l-ly*(ly+1)//2
      lx = l-ly
      ly -= lz
      assert (lx >= 0) and (ly >= 0) and (lz >= 0)
      terms = [[np.sqrt(2**l), [lx, ly, lz]]]
    else:
      terms = self.sph_c[l][m]
    xp = [1, x]
    yp = [1, y]
    zp = [1, z]
    for k in range(2, l+1):
      xp.append(xp[-1]*x)
      yp.append(yp[-1]*y)
      zp.append(zp[-1]*z)
    ang = 0
    if (der > 0):
      ang_dx = 0
      ang_dy = 0
      ang_dz = 0
      if (der > 1):
        ang_lap = 0
    for c, (lx, ly, lz) in terms:
      yz = yp[ly] * zp[lz]
      ang += (c * xp[lx]) * yz
      if (der > 0):
        if (lx > 0):
          ang_dx += (c * lx * xp[lx-1]) * yz
        if (ly > 0):
          ang_dy += (c * ly * xp[lx]) * (yp[ly-1] * zp[lz])
        if (lz > 0):
          ang_dz += (c * lz * xp[lx]) * (yp[ly] * zp[lz-1])
        # Real solid harmonics have zero Laplacian; only Cartesian shells can have non-zero ang_lap
        if ((der > 1) and cart):
          if (lx > 1):
            ang_lap += (c * lx * (lx-1) * xp[lx-2]) * yz
          if (ly > 1):
            ang_lap += (c * ly * (ly-1) * xp[lx]) * (yp[ly-2] * zp[lz])
          if (lz > 1):
            ang_lap += (c * lz * (lz-1) * xp[lx]) * (yp[ly] * zp[lz-2])
    if (der == 0):
      return ang
    elif (der == 1):
      return (ang, ang_dx, ang_dy, ang_dz)
    else:
      return (ang, ang_dx, ang_dy, ang_dz, ang_lap)

  # Compute the radial component, with quantum number l, given the values of r**2 (as r2),
  # for a list of primitive Gaussians (exponents and coefficients, as ec)
  # and an optional power of r**2 (for contaminants)
  def rad(self, r2, l, ec, p=0, cache=None, der=0):
    rad = 0
    if (der > 0):
      rad_d1 = 0
      if (der > 1):
        rad_d2 = 0
    # For contaminants, the radial part is multiplied by r**(2*p)
    # and the normalization must be corrected, noting that the
    # angular part already includes a factor r**l
    if (p > 0):
      m = Fraction(2*l+1, 2*l+4*p+1)
      for i in range(2*l+1, 2*l+4*p, 2):
        m /= i
      m = np.sqrt(float(m))
    for e,c in ec:
      if (c != 0.0):
        if ((cache is None) or ((e,p) not in cache)):
          N = np.power((2*e)**(3+2*l)/np.pi**3, 0.25)
          if (p > 0):
            N *= m*np.power(4*e, p)
          cch = N * np.exp(-e*r2)
          if (cache is not None):
            cache[(e,p)] = cch
        else:
          cch = cache[(e,p)]
        rad += c*cch
        if (der > 0):
          rad_d1 -= c*e*cch
          if (der > 1):
            rad_d2 += c*e**2*cch
    if (p > 0):
      prad = np.power(r2, p)
      if (der > 0):
        prad1 = p*np.power(r2, p-1)
        if (der > 1):
          prad2 = p*(p-1)*np.power(r2, p-2) if (p > 1) else 0
          rad_d2 = prad2*rad + 2*prad1*rad_d1 + prad*rad_d2
        rad_d1 = prad1*rad + prad*rad_d1
      rad = prad*rad
    if (der == 0):
      return rad
    elif (der == 1):
      return (rad, 2*rad_d1)
    else:
      return (rad, 2*rad_d1, 2*(2*l+3)*rad_d1 + 4*r2*rad_d2)

  # Compute an atomic orbital as product of angular and radial components
  def ao(self, x, y, z, ec, l, m, p=0, cart=False, der=0):
    ang = self.ang(x, y, z, l, m, cart=cart, der=der)
    r2 = x**2+y**2+z**2
    rad = self.rad(r2, l, ec, p, der=der)
    if (der == 0):
      return ang*rad
    ncomp = 4 if (der == 1) else 5
    ao = np.empty((ncomp,) + x.shape)
    r0 = rad[0]
    ar1 = ang[0]*rad[1]
    ao[0] = ang[0]*r0
    ao[1] = x*ar1 if (type(ang[1]) is int) else (ang[1]*r0 + x*ar1)
    ao[2] = y*ar1 if (type(ang[2]) is int) else (ang[2]*r0 + y*ar1)
    ao[3] = z*ar1 if (type(ang[3]) is int) else (ang[3]*r0 + z*ar1)
    if (der > 1):
      ao[4] = ang[0]*rad[2] if (type(ang[4]) is int) else (ang[4]*r0 + ang[0]*rad[2])
    return ao

  # Evaluate needed atomic orbitals (and optional derivatives) on a grid
  def _eval_ao(self, x, y, z, active_bf, cache=None, offset=0, fill_c0=None, callback=None, interrupt=False, der=0, chunk_info=None):
    return eval_ao(self, x, y, z, active_bf, cache=cache, offset=offset, fill_c0=fill_c0,
                   callback=callback, interrupt=interrupt, der=der, chunk_info=chunk_info)

  # Evaluate one or more pre-sorted MO coefficient vectors on a grid
  def mo_coeffs(self, coeffs, x, y, z, cache=None, precomp=None, callback=None, interrupt=False, der=0):
    return eval_mo_coeffs(self, coeffs, x, y, z, cache=cache, precomp=precomp, callback=callback, interrupt=interrupt, der=der)

  # Compute a molecular orbital, as linear combination of atomic orbitals
  # at different centers. It can use a cache of atomic orbitals to avoid
  # recomputing them. "spin" specifies if the coefficients will be taken
  # from self.MO_a (alpha) or self.MO_b (beta)
  def mo(self, n, x, y, z, spin='n', cache=None, precomp=None, callback=None, interrupt=False, der=0):
    if (spin == 'b'):
      MO = self.MO_b[n]
    elif (spin == 'a'):
      MO = self.MO_a[n]
    else:
      MO = self.MO[n]
    coeffs = MO['coeff'][self.bf_sort]
    return eval_mo_coeffs(self, coeffs, x, y, z, cache=cache, precomp=precomp, callback=callback, interrupt=interrupt, der=der)

  # Compute electron density as sum of square of (natural) orbitals times occupation.
  # It can use a cache for MO evaluation and a mask to select only some orbitals.
  def dens(self, x, y, z, cache=None, precomp=None, mask=None, spin=False, trans=False, lapl=False, callback=None, interrupt=False):
    return eval_dens(self, x, y, z, cache=cache, precomp=precomp, mask=mask,
                     spin=spin, trans=trans, lapl=lapl, callback=callback, interrupt=interrupt)

  # Extract (occups, coeffs_sorted) for the active electron density
  def extract_density_mos(self, mask=None):
    if self.MO_b:
      MO_list = [j for i in zip_longest(self.MO_a, self.MO_b) for j in i]
    else:
      MO_list = self.MO
    occups = []
    coeffs = []
    j = 0
    for mo_item in MO_list:
      if (mo_item is None):
        continue
      if ((mask is None) or (len(mask) < j + 1) or mask[j]):
        occup = float(mo_item['occup'])
        if (abs(occup) > self.eps):
          c = mo_item['coeff'][self.bf_sort].copy()
          c[np.abs(c) <= self.eps] = 0.0
          occups.append(occup)
          coeffs.append(c)
      j += 1
    if (len(occups) == 0):
      return (np.zeros(0, dtype=np.float64), np.zeros((0, int(sum(self.N_bas))), dtype=np.float64))
    return (np.asarray(occups, dtype=np.float64), np.asarray(coeffs, dtype=np.float64))

  # Return True if any orbital with non-zero occupation is disabled in mask
  def has_masked_occupied_mos(self, mask):
    if (mask is None):
      return False
    if self.MO_b:
      MO_list = [j for i in zip_longest(self.MO_a, self.MO_b) for j in i]
    else:
      MO_list = self.MO
    j = 0
    for mo_item in MO_list:
      if (mo_item is None):
        continue
      if (j < len(mask)) and (not bool(mask[j])):
        if (abs(float(mo_item['occup'])) > self.eps):
          return True
      j += 1
    return False

  # Pre-contract active 1-RDM into Hermite Gaussian centers for ESP evaluation
  def prepare_esp(self, mask=None, callback=None):
    occups, coeffs_sorted = self.extract_density_mos(mask=mask)
    if (callback is not None):
      callback('Preparing ESP integrals...')
    return build_esp_hermite_data(self, occups, coeffs_sorted)

  # Fast 16-byte content digest of active density MOs & occupations for surface caching
  def esp_density_digest(self, mask=None):
    occups, coeffs_sorted = self.extract_density_mos(mask=mask)
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(occups).data)
    h.update(np.ascontiguousarray(coeffs_sorted).data)
    return h.digest()

  # Evaluate analytical electrostatic potential (a.u.) at arbitrary coordinates
  def esp(self, x, y, z, mask=None, include_nuc=True, precomp=None, callback=None, interrupt=False):
    return eval_esp(self, x, y, z, mask=mask, include_nuc=include_nuc,
                    precomp=precomp, callback=callback, interrupt=interrupt)

  # Extract spin-resolved ((occ_a, coeffs_a), (occ_b, coeffs_b), is_spin_polarized) MOs for 1-RDM ELF & LOL
  def extract_spin_density_mos(self, mask=None):
    nbas = int(sum(self.N_bas))
    if (not self.MO_b):
      occ, cf = self.extract_density_mos(mask=mask)
      return ((occ, cf), None, False)
    occ_a, cf_a = [], []
    occ_b, cf_b = [], []
    j = 0
    for oa, ob in zip_longest(self.MO_a, self.MO_b):
      for mo_item, occ_dst, cf_dst in ((oa, occ_a, cf_a), (ob, occ_b, cf_b)):
        if (mo_item is None):
          continue
        if ((mask is None) or (len(mask) < j + 1) or mask[j]):
          occup = float(mo_item['occup'])
          if (abs(occup) > self.eps):
            c = mo_item['coeff'][self.bf_sort].copy()
            c[np.abs(c) <= self.eps] = 0.0
            occ_dst.append(occup)
            cf_dst.append(c)
        j += 1
    arr_a = (
      np.asarray(occ_a, dtype=np.float64),
      np.asarray(cf_a, dtype=np.float64) if occ_a else np.zeros((0, nbas), dtype=np.float64),
    )
    arr_b = (
      np.asarray(occ_b, dtype=np.float64),
      np.asarray(cf_b, dtype=np.float64) if occ_b else np.zeros((0, nbas), dtype=np.float64),
    )
    return (arr_a, arr_b, True)

  # Compute the Laplacian of a field by central finite differences
  def laplacian(self, box, field):
    n = field.shape
    box[:,0] /= n[0]-1
    box[:,1] /= n[1]-1
    box[:,2] /= n[2]-1
    g = np.linalg.inv(np.dot(box.T, box))
    data = -2*field*(sum(np.diag(g)))
    for i in range(n[0]):
      if ((i == 0) or (i == n[0]-1)):
        data[i,:,:] = None
      else:
        data[i,:,:] += (field[i-1,:,:]+field[i+1,:,:])*g[0,0]
        if (abs(g[0,1]) > 0):
          for j in range(1, n[1]-1):
            data[i,j,:] += (field[i-1,j-1,:]+field[i+1,j+1,:]-field[i-1,j+1,:]-field[i+1,j-1,:])*g[0,1]/2
        if (abs(g[0,2]) > 0):
          for k in range(1, n[2]-1):
            data[i,:,k] += (field[i-1,:,k-1]+field[i+1,:,k+1]-field[i-1,:,k+1]-field[i+1,:,k-1])*g[0,2]/2
    for j in range(n[1]):
      if ((j == 0) or (j == n[1]-1)):
        data[:,j,:] = None
      else:
        data[:,j,:] += (field[:,j-1,:]+field[:,j+1,:])*g[1,1]
        if (abs(g[1,2]) > 0):
          for k in range(1, n[2]-1):
            data[:,j,k] += (field[:,j-1,k-1]+field[:,j+1,k+1]-field[:,j-1,k+1]-field[:,j+1,k-1])*g[1,2]/2
    for k in range(n[2]):
      if ((k == 0) or (k == n[2]-1)):
        data[:,:,k] = None
      else:
        data[:,:,k] += (field[:,:,k-1]+field[:,:,k+1])*g[2,2]
    return data.flatten()

  # Returns binomial coefficient as a fraction
  # Easy overflow for large arguments, but we are interested in relatively small arguments
  def _binom(self, n, k):
    mk = max(k,n-k)
    try:
      binom = Fraction(math.factorial(n), math.factorial(mk))
      binom *= Fraction(1, math.factorial(n-mk))
      assert (binom.denominator == 1)
    except ValueError:
      binom = Fraction(0, 1)
    return binom

  # Computes the coefficient for x^lx * y^ly * z^lz in the expansion of
  # the real solid harmonic S(l,±m) = C * r^l*(Y(l,m)±Y(l,-m))
  # Since the coefficients are square roots of rational numbers, this
  # returns the square of the coefficient as a fraction, with its sign
  #
  # See:
  # Transformation between Cartesian and pure spherical harmonic Gaussians
  # doi: 10.1002/qua.560540202
  # (note that there appears to be an error in v(4,0), the coefficient 1/4
  #  should probably be 3/4*sqrt(3/35) )
  def _c_sph(self, l, m, lx, ly, lz):
    assert (lx + ly + lz == l) and (lx >= 0) and (ly >= 0) and (lz >= 0)
    am = abs(m)
    assert (am <= l)
    j = lx + ly - am
    if (j % 2 == 0):
      j = j//2
    else:
      return Fraction(0, 1)
    c = 0
    for i in range((l-am)//2+1):
      c += self._binom(l, i) * self._binom(i, j) * Fraction(math.factorial(2*l-2*i), math.factorial(l-am-2*i)) * (-1)**i
    if (c == 0):
      return Fraction(0, 1)
    c_sph = c
    c = 0
    for k in range(j+1):
      c += self._binom(j, k) * self._binom(am, lx-2*k) * 1j**(am-lx+2*k)
    if (m >= 0):
      c = int(np.real(c))
    else:
      c = int(np.imag(c))
    if (c == 0):
      return Fraction(0, 1)
    c_sph *= c
    if (c_sph < 0):
      c_sph *= -c_sph
    else:
      c_sph *= c_sph
    if (m == 0):
      lm = 1
    else:
      lm = 2
    c = Fraction(math.factorial(l-am), math.factorial(l+am))
    c *= Fraction(lm, math.factorial(l))
    c *= Fraction(1, math.factorial(2*l))
    c_sph *= c
    return c_sph

  # Writes a new HDF5 file
  def write_hdf5(self, filename):
    attrs = {}
    dsets = {}
    # First read stuff to be copied
    with h5py.File(self.h5file, 'r') as fi:
      for a in ['NSYM', 'NBAS', 'NPRIM', 'IRREP_LABELS', 'NATOMS_ALL', 'NATOMS_UNIQUE']:
        if (a in fi.attrs):
          attrs[a] = fi.attrs[a]
      for d in ['CENTER_LABELS', 'CENTER_ATNUMS', 'CENTER_CHARGES', 'CENTER_COORDINATES', 'BASIS_FUNCTION_IDS',
                'DESYM_CENTER_LABELS', 'DESYM_CENTER_ATNUMS', 'DESYM_CENTER_CHARGES', 'DESYM_CENTER_COORDINATES', 'DESYM_BASIS_FUNCTION_IDS', 'DESYM_MATRIX',
                'PRIMITIVES', 'PRIMITIVE_IDS', 'AO_OVERLAP_MATRIX']:
        if (d in fi):
          dsets[d] = [fi[d][:], dict(fi[d].attrs).items()]
    # Then write in a new file, this allows overwriting the input file
    with h5py.File(filename, 'w') as fo:
      fo.attrs['Pegamoid_version'] = '{0} {1}'.format(__appname__, __version__)
      for a in attrs.keys():
        fo.attrs[a] = attrs[a]
      for d in dsets.keys():
        fo.create_dataset(d, data=dsets[d][0])
        for i in dsets[d][1]:
          fo[d].attrs[i[0]] = i[1]
      has_sym = (len(self.N_bas) > 1)
      sym = np.linalg.inv(self.mat) if has_sym else None
      # Write orbital data from current orbitals
      # (could be loaded from InpOrb, selected from a root and/or have modified types)
      uhf = len(self.MO_b) > 0
      nMO = [(sum(self.N_bas[:i]), sum(self.N_bas[:i+1])) for i in range(len(self.N_bas))]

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

      if (uhf):
        fo.create_dataset('MO_ALPHA_VECTORS', data=_symmetrize_flat(self.MO_a))
        fo.create_dataset('MO_BETA_VECTORS', data=_symmetrize_flat(self.MO_b))
        fo.create_dataset('MO_ALPHA_OCCUPATIONS', data=[o['occup'] for o in self.MO_a])
        fo.create_dataset('MO_BETA_OCCUPATIONS', data=[o['occup'] for o in self.MO_b])
        fo.create_dataset('MO_ALPHA_ENERGIES', data=[o['ene'] for o in self.MO_a])
        fo.create_dataset('MO_BETA_ENERGIES', data=[o['ene'] for o in self.MO_b])
        tp = [o.get('newtype', o['type']) for o in self.MO_a]
        for i,o in enumerate(self.MO_a):
          if (tp[i] == '?'):
            tp[i] = 'I' if (o['occup'] > 0.5) else 'S'
        fo.create_dataset('MO_ALPHA_TYPEINDICES', data=np.array(tp, dtype=np.bytes_))
        tp = [o.get('newtype', o['type'])for o in self.MO_b]
        for i,o in enumerate(self.MO_b):
          if (tp[i] == '?'):
            tp[i] = 'I' if (o['occup'] > 0.5) else 'S'
        fo.create_dataset('MO_BETA_TYPEINDICES', data=np.array(tp, dtype=np.bytes_))
      if (len(self.MO) > 0):
        fo.create_dataset('MO_VECTORS', data=_symmetrize_flat(self.MO))
        fo.create_dataset('MO_OCCUPATIONS', data=[o['occup'] for o in self.MO])
        fo.create_dataset('MO_ENERGIES', data=[o['ene'] for o in self.MO])
        tp = [o.get('newtype', o['type']) for o in self.MO]
        for i,o in enumerate(self.MO):
          if (tp[i] == '?'):
            tp[i] = 'I' if (o['occup'] > 1.0) else 'S'
        fo.create_dataset('MO_TYPEINDICES', data=np.array(tp, dtype=np.bytes_))
      if (getattr(self, 'notes', None) is not None):
        fo.create_dataset('Pegamoid_notes', data=np.array(self.notes, dtype=np.bytes_))

  # Creates an InpOrb file from scratch
  def create_inporb(self, filename, MO=None):
    nMO = OrderedDict()
    for i,n in zip(self.irrep, self.N_bas):
      nMO[i] = n
    uhf = (len(self.MO_b) > 0) and (MO is not self.MO)
    if (uhf):
      alphaMO = self.MO_a
      index, error = create_index(alphaMO, self.MO_b, nMO)
    else:
      alphaMO = self.MO
      index, error = create_index(alphaMO, [], nMO)
    if (index is None):
      if (error is not None):
        raise Exception(error)
      return
    has_sym = (len(self.N_bas) > 1)
    sym = np.linalg.inv(self.mat) if has_sym else None
    nMO = [(sum(self.N_bas[:i]), sum(self.N_bas[:i+1])) for i in range(len(self.N_bas))]
    fmt5_full = (' ' + ' '.join(['{:21.14E}'] * 5) + '\n').format
    hdr_orb_fmt = '* ORBITAL{0:5d}{1:5d}\n'.format

    def _write_orb_section(fh, section_tag, mo_list):
      fh.write(section_tag)
      chunks = []
      append = chunks.append
      for s, (i, j) in enumerate(nMO):
        b = j - i
        if (b <= 0):
          continue
        c_blk = np.array([mo_list[k]['coeff'] for k in range(i, j)], dtype=np.float64)
        s_blk = np.dot(c_blk, np.ascontiguousarray(sym[i:j, :].T)) if has_sym else c_blk[:, i:j]
        full_end = (b // 5) * 5
        rem_fmt = (' ' + ' '.join(['{:21.14E}'] * (b - full_end)) + '\n').format if (full_end < b) else None
        s1 = s + 1
        for loc_k, row in enumerate(s_blk.tolist(), 1):
          append(hdr_orb_fmt(s1, loc_k))
          for p in range(0, full_end, 5):
            append(fmt5_full(*row[p:p + 5]))
          if (rem_fmt is not None):
            append(rem_fmt(*row[full_end:b]))
          if (len(chunks) >= 4096):
            fh.write(''.join(chunks))
            chunks.clear()
      if chunks:
        fh.write(''.join(chunks))

    with open(filename, 'w') as f:
      f.write('#INPORB 2.2\n')
      f.write('#INFO\n')
      f.write('* File generated by {0} from {1}\n'.format(__appname__, self.file))
      f.write(wrap_list([int(uhf), len(self.N_bas), 0], 3, '{:8d}')[0])
      f.write('\n')
      f.write(wrap_list(self.N_bas, 8, '{:8d}')[0])
      f.write('\n')
      f.write(wrap_list(self.N_bas, 8, '{:8d}')[0])
      f.write('\n')
      f.write('*BC:HOST {0} PID {1} DATE {2}\n'.format(gethostname(), os.getpid(), datetime.now().ctime()))
      _write_orb_section(f, '#ORB\n', alphaMO)
      if (uhf):
        _write_orb_section(f, '#UORB\n', self.MO_b)
      f.write('#OCC\n')
      f.write('* OCCUPATION NUMBERS\n')
      for i,j in nMO:
        occ = wrap_list([o['occup'] for o in alphaMO[i:j]], 5, '{:21.14E}', sep=' ')
        f.write(' ' + '\n '.join(occ) + '\n')
      if (uhf):
        f.write('#UOCC\n')
        f.write('* Beta OCCUPATION NUMBERS\n')
        for i,j in nMO:
          occ = wrap_list([o['occup'] for o in self.MO_b[i:j]], 5, '{:21.14E}', sep=' ')
          f.write(' ' + '\n '.join(occ) + '\n')
      f.write('#ONE\n')
      f.write('* ONE ELECTRON ENERGIES\n')
      for i,j in nMO:
        ene = wrap_list([o['ene'] for o in alphaMO[i:j]], 10, '{:11.4E}', sep=' ')
        f.write(' ' + '\n '.join(ene) + '\n')
      if (uhf):
        f.write('#UONE\n')
        f.write('* Beta ONE ELECTRON ENERGIES\n')
        for i,j in nMO:
          ene = wrap_list([o['ene'] for o in self.MO_b[i:j]], 10, '{:11.4E}', sep=' ')
          f.write(' ' + '\n '.join(ene) + '\n')
      f.write('#INDEX\n')
      f.write('\n'.join(index))
      f.write('\n')

#===============================================================================
# Class for orbitals (or any other function) defined as values in a predefined
# grid.
# The orbitals and grid definition can be read from Cube, Grid and Luscus format
# (currently only ASCII/formatted for the former two).
# The orbital data is read on demand.

class Grid(object):

  def __init__(self, gridfile, ftype):
    self.inporb = None
    self.transform = np.eye(4)
    self.file = gridfile
    self.type = ftype
    self.wf = None
    self.title = ''
    self.total_occup = 0.0
    self._esp_grid_cache = {}
    self._esp_sources_cache = None
    if (ftype == 'cube'):
      self.read_cube_header()
    elif (ftype == 'luscus'):
      self.read_luscus_header()
    elif (ftype == 'grid'):
      self.read_grid_header()

  # Read grid header from a Cube format
  def read_cube_header(self):
    self.irrep = ['z']
    with open(self.file, 'rb') as f:
      self.title = str(f.readline().decode('ascii')).strip()
      # Read title and grid origin
      title = str(f.readline().decode('ascii')).strip()
      nums = f.readline().split()
      n, x, y, z = nums[0:4]
      num = int(n)
      translate = np.array([fortran_float(x), fortran_float(y), fortran_float(z)])
      # number of components (e.g. 4 for density+gradient)
      if len(nums) > 4:
        ncomp = int(nums[4])
      else:
        ncomp = 1
      # Read grid sizes and transformation matrix
      n, x, y, z = f.readline().split()
      ngridx = int(n)
      self.transform[0,0] = fortran_float(x)
      self.transform[1,0] = fortran_float(y)
      self.transform[2,0] = fortran_float(z)
      self.transform[0,3] = translate[0]
      n, x, y, z = f.readline().split()
      ngridy = int(n)
      self.transform[0,1] = fortran_float(x)
      self.transform[1,1] = fortran_float(y)
      self.transform[2,1] = fortran_float(z)
      self.transform[1,3] = translate[1]
      n, x, y, z = f.readline().split()
      ngridz= int(n)
      self.transform[0,2] = fortran_float(x)
      self.transform[1,2] = fortran_float(y)
      self.transform[2,2] = fortran_float(z)
      self.transform[2,3] = translate[2]
      # Read geometry
      raw_atoms = []
      for i in range(abs(num)):
        q_s, qc_s, x, y, z = str(f.readline().decode('ascii')).split()
        q = min(maxZ, max(0, int(round(fortran_float(q_s)))))
        qc_raw = fortran_float(qc_s)
        raw_atoms.append((i, q, qc_raw, np.array([fortran_float(x), fortran_float(y), fortran_float(z)])))
      has_col2_chg = any(abs(item[2]) > 1e-12 for item in raw_atoms)
      self.centers = [
        {'name':'{0}'.format(idx_a), 'Z':q, 'charge':(float(qc_raw) if has_col2_chg else float(q)), 'xyz':xyz_a}
        for idx_a, q, qc_raw, xyz_a in raw_atoms
      ]
      self.geomcenter = (np.amin([c['xyz'] for c in self.centers], axis=0) + np.amax([c['xyz'] for c in self.centers], axis=0))/2
      # Compute full volume size
      self.ngrid = [ngridx, ngridy, ngridz]
      self.orig = np.array([0.0, 0.0, 0.0])
      self.end = np.array([float(ngridx-1), float(ngridy-1), float(ngridz-1)])
      # If the number of atoms is negative, there are several orbitals in the file, read their numbers
      if (num < 0):
        data = str(f.readline().decode('ascii')).split()
        self.nMO = int(data[0])
        data = data[1:]
        self.MO = []
        while (len(data) < self.nMO):
          data.extend(str(f.readline().decode('ascii')).split())
        self.MO = [{'label':'{0}: {1}'.format(i, title), 'ene':0.0, 'occup':0.0, 'type':'?', 'sym':'z'} for i in data]
      else:
        self.nMO = ncomp
        if ncomp == 1:
          self.MO = [{'label':title, 'ene':0.0, 'occup':0.0, 'type':'?', 'sym':'z'}]
        else:
          self.MO = [{'label':f'{title} (comp. {i+1})', 'ene':0.0, 'occup':0.0, 'type':'?', 'sym':'z'} for i in range(ncomp)]
      self.MO_a = []
      self.MO_b = []
      # Number of values in the innermost loop (ngridz * nMO)
      self.lrec = self.nMO*self.ngrid[2]
      # Save the position after the header
      self.head = f.tell()

  # Read grid header from a Grid format
  def read_grid_header(self):
    with open(self.file, 'rb') as f:
      f.readline()
      self.title = str(f.readline().decode('ascii')).strip()
      # Read the geometry
      num = int(f.readline().split()[1])
      self.centers = []
      for i in range(num):
        l, x, y, z = str(f.readline().decode('ascii')).split()
        z_val = name_to_Z(l)
        self.centers.append({'name':l, 'Z':z_val, 'charge':float(z_val), 'xyz':np.array([fortran_float(x), fortran_float(y), fortran_float(z)])})
      self.geomcenter = (np.amin([c['xyz'] for c in self.centers], axis=0) + np.amax([c['xyz'] for c in self.centers], axis=0))/2
      # Read number of orbitals and block size
      f.readline()
      f.readline()
      self.nMO = int(f.readline().split()[1])
      f.readline()
      self.bsize = int(f.readline().split()[1])
      f.readline()
      f.readline()
      f.readline()
      f.readline()
      f.readline()
      # Read grid definition and transform matrix
      self.ngrid = [int(i)+1 for i in f.readline().split()[1:]]
      translate = np.array([fortran_float(i) for i in f.readline().split()[1:]])
      x, y, z = (fortran_float(i) for i in f.readline().split()[1:])
      self.transform[0,0] = x
      self.transform[1,0] = y
      self.transform[2,0] = z
      self.transform[0,3] = translate[0]
      x, y, z = (fortran_float(i) for i in f.readline().split()[1:])
      self.transform[0,1] = x
      self.transform[1,1] = y
      self.transform[2,1] = z
      self.transform[1,3] = translate[1]
      x, y, z = (fortran_float(i) for i in f.readline().split()[1:])
      self.transform[0,2] = x
      self.transform[1,2] = y
      self.transform[2,2] = z
      self.transform[2,3] = translate[2]
      self.orig = np.array([0.0, 0.0, 0.0])
      self.end = np.array([1.0, 1.0, 1.0])
      # Read and parse orbital names
      self.MO = []
      self.MO_a = []
      self.MO_b = []
      self.irrep = []
      for i in range(self.nMO):
        name = str(f.readline().decode('ascii'))
        match = re.match(r'\s*GridName=\s+(\d+)\s+(\d+)\s+(.+)\s+\((.+)\)\s+(\w)s*', name)
        if (match):
          self.MO.append({'ene':fortran_float(match.group(3)), 'occup':fortran_float(match.group(4)), 'type':match.group(5).upper(), 'sym':match.group(1), 'num':int(match.group(2)), 'idx':i})
          if (self.MO[-1]['sym'] not in self.irrep):
            self.irrep.append(self.MO[-1]['sym'])
        else:
          name = ' '.join(name.split()[1:])
          self.MO.append({'label':name, 'ene':-np.inf, 'occup':0.0, 'type':'?', 'sym':'z', 'num':0, 'idx':i})
          if ('z' not in self.irrep):
            self.irrep.append('z')
      # Sort the orbitals by symmetry and number
      self.MO.sort(key=lambda x: (x['sym'], x['num']))
      # Save the position after the header
      self.head = f.tell()
      # Find inporb location via fast binary chunk scan
      self.inporb = _find_inporb_offset(f, self.head)

  # Read grid header from a Luscus format
  def read_luscus_header(self):
    self.irrep = ['z']
    with open(self.file, 'rb') as f:
      # Read the geometry
      num = int(f.readline())
      f.readline()
      atom = []
      self.centers = []
      for i in range(num):
        l, x, y, z = str(f.readline().decode('ascii')).split()
        z_val = name_to_Z(l)
        self.centers.append({'name':l, 'Z':z_val, 'charge':float(z_val), 'xyz':np.array([fortran_float(x), fortran_float(y), fortran_float(z)])*angstrom})
      self.geomcenter = (np.amin([c['xyz'] for c in self.centers], axis=0) + np.amax([c['xyz'] for c in self.centers], axis=0))/2
      # Read number of orbitals and block size
      f.readline()
      data = f.readline().split()
      self.nMO = int(data[3])
      self.bsize = int(data[7])
      f.readline()
      # Read grid definition and transform matrix
      self.ngrid = [int(i) for i in f.readline().split()[1:]]
      translate = np.array([fortran_float(i) for i in f.readline().split()[1:]])
      x, y, z = (fortran_float(i) for i in f.readline().split()[1:])
      self.transform[0,0] = x
      self.transform[1,0] = y
      self.transform[2,0] = z
      self.transform[0,3] = translate[0]
      x, y, z = (fortran_float(i) for i in f.readline().split()[1:])
      self.transform[0,1] = x
      self.transform[1,1] = y
      self.transform[2,1] = z
      self.transform[1,3] = translate[1]
      x, y, z = (fortran_float(i) for i in f.readline().split()[1:])
      self.transform[0,2] = x
      self.transform[1,2] = y
      self.transform[2,2] = z
      self.transform[2,3] = translate[2]
      self.orig = np.array([0.0, 0.0, 0.0])
      self.end = np.array([1.0, 1.0, 1.0])
      self.orboff = int(f.readline().split()[2])
      # Read and parse orbital names
      self.MO = []
      self.MO_a = []
      self.MO_b = []
      self.irrep = []
      for i in range(self.nMO):
        name = str(f.readline().decode('ascii'))
        match = re.match(r'\s*GridName=\s*(.+)\s*sym=\s*(\d+)\s*index=\s*(\d+)\s*Energ=\s*(.+)\s*occ=\s*(.+)\s*type=\s*(\w)\s*', name)
        if (match):
          self.MO.append({'ene':fortran_float(match.group(4)), 'occup':fortran_float(match.group(5)), 'type':match.group(6).upper(), 'sym':match.group(2), 'num':int(match.group(3)), 'idx':i})
          if (self.MO[-1]['sym'] not in self.irrep):
            self.irrep.append(self.MO[-1]['sym'])
        else:
          name = ' '.join(name.split()[1:])
          self.MO.append({'label':name, 'ene':-np.inf, 'occup':0.0, 'type':'?', 'sym':'z', 'num':0, 'idx':i})
          if ('z' not in self.irrep):
            self.irrep.append('z')
      # Sort the orbitals by symmetry and number
      self.MO.sort(key=lambda x: (x['sym'], x['num']))
      f.readline()
      # Save the position after the header
      self.head = f.tell()
      # Skip binary grid payload directly and find optional #INPORB trailer
      f.seek(0, os.SEEK_END)
      fsize = f.tell()
      skip_to = self.head + int(np.prod(self.ngrid)) * int(self.nMO) * struct.calcsize('d')
      self.inporb = _find_inporb_offset(f, skip_to if (skip_to <= fsize) else self.head)

  def _read_cube_all_values(self, interrupt=False):
    total_vals = int(self.ngrid[0]) * int(self.ngrid[1]) * int(self.lrec)
    chunks = []
    chunk_bytes = 4 * 1024 * 1024
    with open(self.file, 'rb') as f:
      f.seek(self.head)
      while True:
        if interrupt:
          return None
        buf = f.read(chunk_bytes)
        if (not buf):
          break
        chunks.append(buf)
    raw = b''.join(chunks)
    arr = np.fromstring(raw.translate(_D_TO_E_BYTES).decode('ascii', errors='ignore'), dtype=np.float64, sep=' ')
    if (arr.size >= total_vals):
      return arr[:total_vals].reshape((self.ngrid[0], self.ngrid[1], self.ngrid[2], self.nMO))
    toks = raw.split()
    vals = np.array([fortran_float(k) for k in toks[:total_vals]], dtype=np.float64)
    if (vals.size < total_vals):
      vals = np.resize(vals, total_vals)
    return vals.reshape((self.ngrid[0], self.ngrid[1], self.ngrid[2], self.nMO))

  # Read and return precomputed MO values
  def mo(self, n, x, y, z, spin=None, cache=None, precomp=None, callback=None, interrupt=False):
    if (self.type == 'cube'):
      arr4 = self._read_cube_all_values(interrupt=interrupt)
      if (arr4 is None):
        return np.empty(tuple(self.ngrid), dtype=np.float64)
      vol = np.ascontiguousarray(arr4[:, :, :, n], dtype=np.float64)
    elif (self.type == 'grid'):
      # In Grid format, the nesting is MO:x:y:z, but divided in blocks of length bsize
      norb = self.MO[n]['idx']
      num = int(np.prod(self.ngrid))
      flat = np.empty(num, dtype=np.float64)
      pos = 0
      with open(self.file, 'rb') as f:
        f.seek(self.head)
        while (pos < num):
          if interrupt:
            return np.reshape(flat, tuple(self.ngrid))
          lb = min(self.bsize, num - pos)
          for o in range(self.nMO):
            f.readline()
            if (o == norb):
              lines = list(islice(f, lb))
              if interrupt:
                return np.reshape(flat, tuple(self.ngrid))
              raw_blk = b''.join(lines)
              vals = np.fromstring(raw_blk.translate(_D_TO_E_BYTES).decode('ascii'), dtype=np.float64, sep=' ')
              if (vals.size != lb):
                vals = np.array([fortran_float(ln) for ln in lines], dtype=np.float64)
              flat[pos:pos + lb] = vals
            else:
              # Consume lb lines in C via collections.deque(..., maxlen=0) or list(islice)
              for _ in islice(f, lb):
                pass
              if interrupt:
                return np.reshape(flat, tuple(self.ngrid))
          pos += lb
      vol = np.reshape(flat, tuple(self.ngrid))
    elif (self.type == 'luscus'):
      # In Luscus format, the nesting is MO:x:y:z, divided in binary float64 blocks of length bsize
      norb = self.MO[n]['idx']
      num = int(np.prod(self.ngrid))
      flat = np.empty(num, dtype=np.float64)
      item_sz = struct.calcsize('d')
      pos = 0
      with open(self.file, 'rb') as f:
        f.seek(self.head)
        while (pos < num):
          if interrupt:
            return np.reshape(flat, tuple(self.ngrid))
          lb = min(self.bsize, num - pos)
          lbb = lb * item_sz
          if (norb > 0):
            f.seek(norb * lbb, 1)
          buf = f.read(lbb)
          flat[pos:pos + lb] = np.frombuffer(buf, dtype='d', count=lb)
          rem_orbs = self.nMO - norb - 1
          if (rem_orbs > 0):
            f.seek(rem_orbs * lbb, 1)
          pos += lb
      vol = np.reshape(flat, tuple(self.ngrid))
    return vol

  # Read and return multiple precomputed MO grids in a single pass
  def mos(self, indices, interrupt=False):
    indices = list(indices)
    if (len(indices) == 0):
      return []
    if (self.type == 'luscus'):
      vols = []
      for n in indices:
        vols.append(self.mo(n, None, None, None, interrupt=interrupt))
        if (interrupt):
          break
      return vols
    elif (self.type == 'cube'):
      arr4 = self._read_cube_all_values(interrupt=interrupt)
      if (arr4 is None):
        return [np.empty(tuple(self.ngrid), dtype=np.float64) for _ in indices]
      return [np.ascontiguousarray(arr4[:, :, :, n], dtype=np.float64) for n in indices]
    elif (self.type == 'grid'):
      norb_to_slots = {}
      for m, n in enumerate(indices):
        norb_to_slots.setdefault(self.MO[n]['idx'], []).append(m)
      num = int(np.prod(self.ngrid))
      flats = [np.empty(num, dtype=np.float64) for _ in indices]
      read_pts = 0
      with open(self.file, 'rb') as f:
        f.seek(self.head)
        while (read_pts < num):
          lb = min(self.bsize, num - read_pts)
          for o in range(self.nMO):
            if interrupt:
              return [np.reshape(fl, tuple(self.ngrid)) for fl in flats]
            f.readline()
            slots = norb_to_slots.get(o)
            if (slots is not None):
              lines = list(islice(f, lb))
              raw_blk = b''.join(lines)
              vals = np.fromstring(raw_blk.translate(_D_TO_E_BYTES).decode('ascii'), dtype=np.float64, sep=' ')
              if (vals.size != lb):
                vals = np.array([fortran_float(ln) for ln in lines], dtype=np.float64)
              for m in slots:
                flats[m][read_pts:read_pts + lb] = vals
            else:
              for _ in islice(f, lb):
                pass
          read_pts += lb
      return [np.reshape(fl, tuple(self.ngrid)) for fl in flats]
    return [self.mo(n, None, None, None, interrupt=interrupt) for n in indices]

  # Return (r0, step_matrix) in bohr for regular grid coordinates
  def get_grid_geometry(self):
    ngrid = tuple(int(n) for n in self.ngrid)
    T = np.asarray(self.transform, dtype=np.float64)
    orig = np.asarray(self.orig, dtype=np.float64)
    end = np.asarray(self.end, dtype=np.float64)
    r0 = T[0:3, 3] + np.dot(T[0:3, 0:3], orig)
    if (self.type == 'cube'):
      step_matrix = T[0:3, 0:3].copy()
    else:
      scales = np.array([
        (end[d] - orig[d]) / max(1, ngrid[d] - 1) for d in range(3)
      ], dtype=np.float64)
      step_matrix = T[0:3, 0:3] * scales[np.newaxis, :]
    return (r0, step_matrix)

  # Identify eligible electron / difference density grids for ESP:
  # returns [(mo_idx, label, is_diff, include_nuc), ...]
  def list_esp_density_sources(self):
    if (self._esp_sources_cache is not None):
      return list(self._esp_sources_cache)
    excl = ('spin', 'trans', 'hole', 'partic', 'attach', 'detach', 'lapl', 'elf', 'lol', 'esp', 'potential')
    partial_tags = ('partial', 'masked', 'sub', 'active', 'valence')
    items = []
    mos = getattr(self, 'MO', None) or []
    for i, m in enumerate(mos):
      if (not isinstance(m, dict)) or ('label' not in m):
        continue
      lbl_str = str(m.get('label') or '').strip()
      low = lbl_str.lower()
      if (('dens' in low) or ('rho' in low)) and (not any(bad in low for bad in excl)):
        is_diff = ('diff' in low) or ('ndo' in low)
        inc_nuc = (not is_diff) and (not any(pt in low for pt in partial_tags))
        items.append((i, lbl_str or 'Density', is_diff, inc_nuc))
    if (not items) and (len(mos) == 1):
      lbl_str = str(mos[0].get('label') or '').strip() if isinstance(mos[0], dict) else ''
      low = lbl_str.lower()
      looks_like_orb = ('orbital' in low) or bool(re.match(r'^\d+(\s*\[.*\])?:', lbl_str))
      if (not looks_like_orb) and (not any(bad in low for bad in excl)):
        try:
          vals = self.mo(0, 0, 0, 0)
          if (float(np.nanmin(vals)) >= -1e-4) and (float(np.nanmax(vals)) > 1e-4):
            inc_nuc = not any(pt in low for pt in partial_tags)
            items.append((0, lbl_str if lbl_str else 'Grid density', False, inc_nuc))
        except Exception:
          pass
    self._esp_sources_cache = items
    return list(items)

  # Compute 3D ESP grid (nx, ny, nz) via isolated-boundary FFT Poisson solver
  def esp(self, src_idx, include_nuc=True, interrupt=False):
    key = (int(src_idx), bool(include_nuc))
    cached = self._esp_grid_cache.get(key)
    if (cached is not None):
      vol, nelec = cached
      self.total_occup = nelec
      return vol
    rho_3d = np.asarray(self.mo(int(src_idx), None, None, None, interrupt=interrupt), dtype=np.float64)
    if bool(interrupt):
      return np.zeros_like(rho_3d)
    r0, step_matrix = self.get_grid_geometry()
    dv = abs(float(np.linalg.det(step_matrix)))
    nelec = float(np.sum(rho_3d)) * dv
    self.total_occup = nelec
    vol = eval_grid_esp_fft(rho_3d, r0, step_matrix, centers=self.centers, include_nuc=bool(include_nuc))
    self._esp_grid_cache[key] = (vol, nelec)
    return vol

#===============================================================================

# Create an index section from alpha and beta orbitals
def create_index(MO, MO_b, nMO, old=None):
  index = []
  error = None
  orbs = list(zip_longest(MO, MO_b))
  for si,s in enumerate(nMO):
    index.append('* 1234567890')
    if (old is not None):
      types = list(old[si])
    else:
      types = nMO[s]*[' ']
    # Try to merge different alpha and beta types
    i = -1
    for oa,ob in orbs:
      if (oa['sym'] != s):
        continue
      i += 1
      tpa = oa.get('newtype', oa['type']).lower()
      if (ob is None):
        tp = tpa
      else:
        tpb = ob.get('newtype', ob['type']).lower()
        if (tpb == tpa):
          tp = tpa
        elif (tpa+tpb in ['is', 'si']):
          tp = '2'
        else:
          error = 'Alpha and beta types differ'
          return (None, error)
      if (tp == '?'):
        o = oa['occup']
        try:
          o += ob['occup']
        except TypeError:
          pass
        tp = 'i' if (o > 1.0) else 's'
      if ('num' in oa):
        types[oa['num']-1] = tp
      else:
        types[i] = tp
    types = ''.join(types)
    for j,l in enumerate(wrap_list(types, 10, '{}')):
      index.append('{0} {1}'.format(str(j)[-1], l))
  return (index, error)

#===============================================================================

_SYMBOL_TO_Z = {
  sym: idx for idx, sym in enumerate([
    'X',
    'H',  'HE', 'LI', 'BE', 'B',  'C',  'N',  'O',  'F',  'NE',
    'NA', 'MG', 'AL', 'SI', 'P',  'S',  'CL', 'AR', 'K',  'CA',
    'SC', 'TI', 'V',  'CR', 'MN', 'FE', 'CO', 'NI', 'CU', 'ZN',
    'GA', 'GE', 'AS', 'SE', 'BR', 'KR', 'RB', 'SR', 'Y',  'ZR',
    'NB', 'MO', 'TC', 'RU', 'RH', 'PD', 'AG', 'CD', 'IN', 'SN',
    'SB', 'TE', 'I',  'XE', 'CS', 'BA', 'LA', 'CE', 'PR', 'ND',
    'PM', 'SM', 'EU', 'GD', 'TB', 'DY', 'HO', 'ER', 'TM', 'YB',
    'LU', 'HF', 'TA', 'W',  'RE', 'OS', 'IR', 'PT', 'AU', 'HG',
    'TL', 'PB', 'BI', 'PO', 'AT', 'RN', 'FR', 'RA', 'AC', 'TH',
    'PA', 'U',  'NP', 'PU', 'AM', 'CM', 'BK', 'CF', 'ES', 'FM',
    'MD', 'NO', 'LR', 'RF', 'DB', 'SG', 'BH', 'HS', 'MT', 'DS',
    'RG', 'CN', 'NH', 'FL', 'MC', 'LV', 'TS', 'OG'
  ])
}

# Return atomic number from atomic name
def name_to_Z(name):
  s = '{0:2.2}'.format(name.upper())
  if not ('A' <= s[1] <= 'Z'):
    s = s[0]
  return _SYMBOL_TO_Z.get(s, 0)

