################################################################################
# Molden format reader for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import re
import numpy as np

from pegamoid.functions import fortran_float
from pegamoid.orbitals import (
  Orbitals, SourceInfo, angstrom, maxZ,
  cartesian_m, cartesian_norm_factor,
)
from pegamoid.fileio.base import ReaderSpec

# Molden Cartesian component exponent tuples (lx, ly, lz) for l = 0..4 (s, p, d, f, g)
_MOLDEN_CART_EXPONENTS = [
  [(0, 0, 0)],
  [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
  [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
  [
    (3, 0, 0), (0, 3, 0), (0, 0, 3), (1, 2, 0), (2, 1, 0),
    (2, 0, 1), (1, 0, 2), (0, 1, 2), (0, 2, 1), (1, 1, 1),
  ],
  [
    (4, 0, 0), (0, 4, 0), (0, 0, 4), (3, 1, 0), (3, 0, 1),
    (1, 3, 0), (0, 3, 1), (1, 0, 3), (0, 1, 3), (2, 2, 0),
    (2, 0, 2), (0, 2, 2), (2, 1, 1), (1, 2, 1), (1, 1, 2),
  ],
]

_MOLDEN_CART_M = [
  [cartesian_m(lx, ly, lz) for lx, ly, lz in comps]
  for comps in _MOLDEN_CART_EXPONENTS
]

_MOLDEN_CART_NORM = [
  [cartesian_norm_factor(lx, ly, lz) for lx, ly, lz in comps]
  for comps in _MOLDEN_CART_EXPONENTS
]


def detect_molden(filepath, head_bytes):
  first_line = head_bytes.splitlines()[0].decode('ascii', errors='replace') if head_bytes else ''
  return bool(re.search(r'\[MOLDEN FORMAT\]', first_line, re.IGNORECASE))


def read_molden(filepath, target=None):
  ang_labels = 'spdfg'
  cart = [False, True, True, True, True]
  centers = []
  bf_meta = []
  bf_scale_list = []
  mo_head = None

  with open(filepath, 'r') as f:
    done = True
    num = None
    save_GTO = None
    if re.search(r'\[MOLDEN FORMAT\]', f.readline(), re.IGNORECASE):
      done = False
    line = ' '
    while ((not done) and (line != '')):
      line = f.readline()
      if re.search(r'\[N_ATOMS\]', line, re.IGNORECASE):
        num = int(f.readline())
      elif re.search(r'\[ATOMS\]', line, re.IGNORECASE):
        unit = angstrom if re.search(r'Angs', line, re.IGNORECASE) else 1.0
        centers = []
        if (num is None):
          num = 0
          while True:
            save = f.tell()
            try:
              lbl, _, q_str, x, y, z = f.readline().split()
              q_val = fortran_float(q_str)
              q = min(maxZ, max(0, int(round(q_val))))
              centers.append({
                'name': lbl, 'Z': q, 'charge': float(q_val),
                'xyz': np.array([fortran_float(x), fortran_float(y), fortran_float(z)]) * unit,
              })
              num += 1
            except Exception:
              f.seek(save)
              break
        else:
          for _ in range(num):
            lbl, _, q_str, x, y, z = f.readline().split()
            q_val = fortran_float(q_str)
            q = min(maxZ, max(0, int(round(q_val))))
            centers.append({
              'name': lbl, 'Z': q, 'charge': float(q_val),
              'xyz': np.array([fortran_float(x), fortran_float(y), fortran_float(z)]) * unit,
            })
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
      elif re.search(r'\[GTO\]', line, re.IGNORECASE):
        save_GTO = f.tell()
      elif re.search(r'\[MO\]', line, re.IGNORECASE):
        save_MO = f.tell()
        if (save_GTO is None):
          raise RuntimeError('No [GTO] section found before [MO] in Molden file')
        f.seek(save_GTO)
        bf_meta = []
        bf_scale_list = []
        while True:
          save = f.tell()
          try:
            n = int(f.readline().split()[0])
          except Exception:
            f.seek(save)
            break
          try:
            centers[n - 1]['cart'] = set()
          except IndexError:
            raise RuntimeError('Basis functions found for unspecified centers. Broken molden file?')
          basis = {}
          while True:
            try:
              l_tok, nprim = f.readline().split()[0:2]
              nprim = int(nprim)
              if (l_tok.lower() == 'sp'):
                basis.setdefault(0, []).append([0, []])
                basis.setdefault(1, []).append([0, []])
                for _ in range(nprim):
                  e, c1, c2 = (fortran_float(tok) for tok in f.readline().split()[0:3])
                  basis[0][-1][1].append([e, c1])
                  basis[1][-1][1].append([e, c2])
                s0 = len(basis[0])
                s1 = len(basis[1])
                bf_meta.append((n, s0, 0, 0, 0, bool(cart[0])))
                bf_scale_list.append(1.0)
                if cart[0]:
                  centers[n - 1]['cart'].add((0, s0 - 1))
                if cart[1]:
                  centers[n - 1]['cart'].add((1, s1 - 1))
                for m_val, nrm in zip(_MOLDEN_CART_M[1], _MOLDEN_CART_NORM[1]):
                  bf_meta.append((n, s1, 1, m_val, 1, True))
                  bf_scale_list.append(nrm)
              else:
                l = ang_labels.index(l_tok.lower())
                basis.setdefault(l, []).append([0, []])
                for _ in range(nprim):
                  e, c = (fortran_float(tok) for tok in f.readline().split()[0:2])
                  basis[l][-1][1].append([e, c])
                s_num = len(basis[l])
                if cart[l]:
                  centers[n - 1]['cart'].add((l, s_num - 1))
                  for m_val, nrm in zip(_MOLDEN_CART_M[l], _MOLDEN_CART_NORM[l]):
                    bf_meta.append((n, s_num, l, m_val, l, True))
                    bf_scale_list.append(nrm)
                else:
                  for m_abs in range(l + 1):
                    bf_meta.append((n, s_num, l, m_abs, l, False))
                    bf_scale_list.append(1.0)
                    if (m_abs > 0):
                      bf_meta.append((n, s_num, l, -m_abs, l, False))
                      bf_scale_list.append(1.0)
            except Exception:
              break
          nl = max(basis.keys()) if basis else -1
          centers[n - 1]['basis'] = [basis.get(i, [])[:] for i in range(nl + 1)]
        f.seek(save_MO)
        mo_head = f.tell()
        done = True

    tot_bas = len(bf_meta)
    bf_scale = np.asarray(bf_scale_list, dtype=np.float64)
    MO_a = []
    MO_b = []
    if (mo_head is not None):
      f.seek(mo_head)
      next_line = None
      while True:
        sym = '?'
        ene = 0.0
        spn = 'a'
        occ = 0.0
        try:
          while True:
            if next_line:
              line_toks = next_line
              next_line = None
            else:
              line_toks = f.readline().split()
            if ('=' in line_toks[0]):
              line_toks = [x.strip() for x in (''.join(line_toks)).split('=')]
            tag = line_toks[0].lower()
            if (tag == 'sym'):
              sym = re.sub(r'^\d*', '', line_toks[1])
            elif (tag == 'ene'):
              try:
                ene = fortran_float(line_toks[1])
              except ValueError:
                ene = np.nan
            elif (tag == 'spin'):
              spn = 'b' if (line_toks[1] == 'Beta') else 'a'
            elif (tag == 'occup'):
              occ = fortran_float(line_toks[1])
            else:
              next_line = line_toks
              break
          cff = np.zeros(tot_bas, dtype=np.float64)
          for _ in range(tot_bas):
            try:
              if next_line:
                line_toks = next_line
                next_line = None
              else:
                line_toks = f.readline().split()
              idx_s, c_s = line_toks
              cff[int(idx_s) - 1] = fortran_float(c_s)
            except ValueError:
              next_line = line_toks
              break
          entry = {'ene': ene, 'occup': occ, 'sym': sym, 'type': '?', 'coeff': bf_scale * cff}
          if (spn == 'b'):
            MO_b.append(entry)
          else:
            MO_a.append(entry)
        except Exception:
          break

  irrep = []
  for o in (MO_a + MO_b):
    if (o['sym'] not in irrep):
      irrep.append(o['sym'])
  if MO_b:
    MO_0 = []
  else:
    MO_0 = MO_a
    MO_a = []

  src = SourceInfo(filepath=filepath, format_id='molden')
  orb = Orbitals(
    centers=centers,
    bf_meta=bf_meta,
    source=src,
    N_bas=[tot_bas],
    irrep=irrep,
    bf_scale=bf_scale,
  )
  orb.set_wavefunction(
    base_MO={0: MO_0, 'a': MO_a, 'b': MO_b},
    wf='SCF',
    title='',
    select_initial=True,
  )
  return orb


MOLDEN_READER = ReaderSpec(
  format_id='molden',
  display_name='Molden',
  kind='orbitals',
  detect=detect_molden,
  read=read_molden,
  extensions=('*.molden', '*.molden.input', '*.mld'),
  priority=20,
)
