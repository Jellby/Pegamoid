################################################################################
# Shared utility functions and state for Pegamoid
################################################################################
# License: GPL v3.0
# © 2018–2020,2022–2026, Ignacio Fdez. Galván
################################################################################

import math
import re
import numpy as np

# Base negative orbital-dropdown ID reserved for Electrostatic Potential items
# (multi-source grid files assign _ESP_ORB_BASE, _ESP_ORB_BASE - 1, ...)
_ESP_ORB_BASE = -20

# For CIELab <-> RGB conversion: http://colorizer.org/
def_background_color = {
  'F': (0.449, 0.448, 0.646), # CIELab(50,12,-27)
  'I': (0.711, 0.704, 0.918), # CIELab(75,12,-27)   Hue ~ 240
  '1': (0.605, 0.759, 0.682), # CIELab(75,-17,5.5)  Hue ~ 150
  '2': (0.569, 0.775, 0.569), # CIELab(75,-27.5,21) Hue ~ 120
  '3': (0.654, 0.757, 0.548), # CIELab(75,-18.5,24) Hue ~  90
  'S': (0.883, 0.673, 0.670), # CIELab(75,19.5,8)   Hue ~   0
  'D': (0.609, 0.417, 0.416), # CIELab(50,19.5,8)
  '?': (0.466, 0.466, 0.466)  # CIELab(50,0,0)
}
background_color = def_background_color.copy()


# Return the common phase theta in (-pi/2, pi/2] if a complex array can be
# written as exp(i*theta)*g with g real (within rtol of its largest magnitude),
# otherwise None. Since g and -g are equivalent, theta is defined modulo pi.
def common_phase(arr, rtol=1e-5):
  if (arr is None) or (not np.iscomplexobj(arr)) or (arr.size == 0):
    return 0.0
  re = arr.real
  im = arr.imag
  s_rr = float(np.dot(re, re))
  s_ii = float(np.dot(im, im))
  s_ri = float(np.dot(re, im))
  if (s_rr + s_ii == 0.0):
    return 0.0
  # sum(f^2) = exp(2i*theta) * sum(g^2) for f = exp(i*theta)*g
  theta = 0.5 * math.atan2(2.0 * s_ri, s_rr - s_ii)
  if (theta <= -0.5 * math.pi):
    theta += math.pi
  c = math.cos(theta)
  s = math.sin(theta)
  resid = im * c - re * s
  max_res = max(float(np.max(resid)), -float(np.min(resid)))
  max_abs = math.sqrt(float(np.max(re * re + im * im)))
  if (max_res <= rtol * max_abs):
    return theta
  return None


# Classify a common phase: 're' (theta ~ 0), 'im' (theta ~ +-pi/2) or 'rot'
def classify_common_phase(theta, tol=1e-6):
  if (theta is None):
    return None
  if (abs(theta) <= tol):
    return 're'
  if (abs(abs(theta) - 0.5 * math.pi) <= tol):
    return 'im'
  return 'rot'


# Convert a (Qt) type into type tp
def qt_to_py(string, tp):
  try:
    return tp(string.toPyObject())
  except AttributeError:
    return tp(string)


# Convert a (Qt) string into a bool, according to its value
def qt_to_bool(string):
  return qt_to_py(string, str).lower() in ['true', '1', 'yes', 'on']


# Return a list, each element containing at most n items each with format f
def wrap_list(data, n, f, sep=''):
  vals = data.tolist() if hasattr(data, 'tolist') else (data if isinstance(data, (list, tuple)) else list(data))
  total = len(vals)
  if (total == 0):
    return []
  full_fmt = sep.join([f] * n).format
  full_end = (total // n) * n
  text = [full_fmt(*vals[ini:ini + n]) for ini in range(0, full_end, n)]
  if (full_end < total):
    rem_fmt = sep.join([f] * (total - full_end)).format
    text.append(rem_fmt(*vals[full_end:total]))
  return text


# Convert a "human-readable" file size into a number of bytes
def parse_size(size):
  units = { 'KB': 10**3,  'MB': 10**6,  'GB': 10**9,  'TB': 10**12,
           'KIB': 2**10, 'MIB': 2**20, 'GIB': 2**30, 'TIB': 2**40}
  factor = 1
  try:
    size_ = str(size).upper()
    for i in units:
      if (i in size_):
        factor *= units[i]
        size_ = size_.replace(i, '')
    size_.replace('B', '')
    num = float(size_)
    if (num >= 0):
      return int(factor*num)
    else:
      raise
  except:
    return None


# Find out if a list is empty or contains only empty lists
def isEmpty(a):
  return all([isEmpty(b) for b in a]) if isinstance(a, list) else False


# Pad a list with additional item up to a minimum length
def list_pad(a, n, item=None):
  if (len(a) < n):
    a.extend([item] * (n-len(a)))


# Snap occupation numbers close to an integer (for sorting purposes)
def snap(x):
  if isinstance(x, (int, float, np.floating)):
    xv = float(x)
    if (not math.isfinite(xv)):
      return xv
    f, i = math.modf(xv)
    if (abs(f) <= 1e-6):
      return i
    if (1.0 - abs(f) <= 1e-6):
      return float(round(xv))
    return xv
  f, _ = np.modf(x)
  return x if np.abs(f) > 1e-6 else np.rint(x)


# Convert a Fortran-formatted number to float
# replace d/D with e, add e if missing
fortfixexp = re.compile(r'([\d.])[dD]?(((?<=[dD])[+-]?|[+-])\d)')
def fortran_float(num):
  try:
    return float(num)
  except ValueError:
    if isinstance(num, (bytes, bytearray)):
      num = num.decode('ascii')
    return float(fortfixexp.sub(r'\1e\2', num))


def fix_box(box, text):
  box.blockSignals(True)
  box.setText(text)
  box.blockSignals(False)


# A fake mutable boolean type, to pass as reference
class MutableBool(object):
  def __init__(self):
    self.value = False
  def put(self, value):
    self.value = value
  def __bool__(self):
    return self.value
