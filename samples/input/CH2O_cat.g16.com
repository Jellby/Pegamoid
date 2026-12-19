# Gaussian 16 input for CH2O+ UPBE0/def2-SVP TD-DFT (run: g16 < CH2O_cat.g16.com && formchk CH2O_cat.g16.chk CH2O_cat.g16.fchk)
%chk=CH2O_cat.g16.chk
%nprocshared=2
%mem=2GB
#P UPBE1PBE/Def2SVP TD=(NStates=2)

CH2O+ UPBE0/def2-SVP TD-DFT

1 2
C   0.0000   0.0000  -0.5260
O   0.0000   0.0000   0.6770
H   0.0000   0.9350  -1.1060
H   0.0000  -0.9350  -1.1060

