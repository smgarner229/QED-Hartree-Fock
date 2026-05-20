import psi4
import numpy as np
import sys

# Memory specification
psi4.set_memory(int(5e8))
numpy_memory = 2

# Set output file
psi4.core.set_output_file('output.dat', False)

mol = psi4.geometry("""
O      0            0  -0.07579184359 
H      0  0.866811829    0.6014357793 
H      0 -0.866811829    0.6014357793 
symmetry c1
noreorient
""")

mol = psi4.geometry("""
O
H 1 1.1
H 1 1.1 2 104
symmetry c1
""")

# Run a conventional SCF calculation
psi4.set_options({'basis': 'cc-pvdz',
                  'scf_type': 'pk',
                  'e_convergence': 1e-9})
scf_e, wfn = psi4.energy('scf',return_wfn=True)
print("SCFE: ", scf_e)
Enuc = mol.nuclear_repulsion_energy()



# Define light-matter coupling vector
lambda_vector = np.array([0.0,0.0,0.05])
# Cavity frequency
# Note that for the coherent state basis, the cavity frequency does not
# contribute to the QED-SCF energy, but for the photon number calculation 
omega = 0.05
# Number of fock states
NBF = 200


# Integral setup
mints = psi4.core.MintsHelper(wfn.basisset())

# Overlap and orthogonalization matrix (S & A)
S = mints.ao_overlap()
A = mints.ao_overlap()
A.power(-0.5,1.0e-16)
A = np.asarray(A)

# NB & nocc
nb = S.shape[0]
nocc = wfn.nalpha()

# TEI tensor
I = np.asarray(mints.ao_eri())

# OEIs
T = np.asarray(mints.ao_kinetic())
V = np.asarray(mints.ao_potential())
# Base Core Hamiltonian
H_0 = T + V

# Dipole components
mu_nuc = np.asarray([mol.nuclear_dipole()[0],mol.nuclear_dipole()[1],mol.nuclear_dipole()[2]])
mu_ao = np.asarray(mints.ao_dipole())
# Quadrupole components
Q = np.asarray(mints.ao_quadrupole())


# Guess Density from HF calculation
C = np.asarray(wfn.Ca())
D = np.einsum("pi,qi->pq",C[:,:nocc],C[:,:nocc])

# Calculate the rhf dipole moment
rhf_e_exp = np.asarray([2*np.einsum("pq,pq->",D,mu_ao[i]) for i in range(3)])
rhf_d_exp = np.asarray([i+j for i,j in zip(mu_nuc,rhf_e_exp)])
d_exp = rhf_d_exp
ldot_n_exp = np.sum(np.dot(mu_nuc,lambda_vector))
ldot_n_exp_sq = 0.5 * ldot_n_exp*ldot_n_exp
ldot_e_exp = np.sum(np.dot(rhf_e_exp,lambda_vector))
ldot_e_exp_sq = 0.5 * ldot_e_exp*ldot_e_exp

# Prepare dipole and quadrupole integrals
# \lambda \cdot \mu_e
d_ao = np.dot(mu_ao.T,lambda_vector)
q_ao = 0.5*lambda_vector[0]*lambda_vector[0]*Q[0]
q_ao+= 0.5*lambda_vector[1]*lambda_vector[1]*Q[3]
q_ao+= 0.5*lambda_vector[2]*lambda_vector[2]*Q[5]
q_ao+= lambda_vector[0]*lambda_vector[1]*Q[1]
q_ao+= lambda_vector[0]*lambda_vector[2]*Q[2]
q_ao+= lambda_vector[1]*lambda_vector[2]*Q[4]


def diagonalize_photon_fock(scaleddipole):
  Fph = np.zeros((NBF,NBF))
  # Diagonal
  for n in range(NBF):
    Fph[n,n] = omega*n
  # Upper band of tri-diagonal
  for n in range(NBF-1):
    Fph[n,n+1] = -np.sqrt(omega/2) * scaleddipole * np.sqrt(n+1)
  # Lower band of tri-diagonal
  for n in range(1,NBF):
    Fph[n,n-1] = -np.sqrt(omega/2) * scaleddipole * np.sqrt(n)

  e,c = np.linalg.eigh(Fph)
  
  # <b>
  b = 0
  for i in range(1,NBF):
    b += c[i,0]*c[i-1,0]*np.sqrt(i)
  # <b^dagger>
  bd = 0
  for i in range(NBF-1):
    bd += c[i,0]*c[i+1,0]*np.sqrt(i+1)
  
  return b + bd, e[0]

#diagonalize_photon_fock(100.0)
#sys.exit()

# Begin the SCF Cycles

for SCF_ITER in range(50):

  # J,K
  J = np.einsum("pqrs,rs->pq",I,D)
  K = np.einsum("prqs,rs->pq",I,D)

  # J_DSE, K_DSE
  Jdse = np.einsum("pq,rs,rs->pq",d_ao,d_ao,D)
  Kdse = np.einsum("pr,qs,rs->pq",d_ao,d_ao,D)

  if SCF_ITER == 0:
    # Modified Core Hamiltonian
    #F = H_0 + 2*J - K + 2*Jdse - Kdse - q_ao - ldot_e_exp * d_ao
    bplusbdagger = 0
    phe = 0
    F = H_0 + 2*J - K + 2*Jdse - Kdse - q_ao + ldot_n_exp * d_ao
    nuc_bilinear = 0
  else:

    # Diagonalize the photon fock matrix and get <b> / <b^dagger>
    bplusbdagger,phe = diagonalize_photon_fock(ldot_total_dipole)


    F = H_0 + 2*J - K + 2*Jdse - Kdse - q_ao + ldot_n_exp * d_ao - np.sqrt(omega/2) * bplusbdagger * d_ao

    nuc_bilinear = -np.sqrt(omega/2) * bplusbdagger * ldot_n_exp


  # Check density matrix conversion
  diis_e = np.einsum("ij,jk,kl->il",F,D,S)-np.einsum("ij,jk,kl->il",S,D,F)
  diis_e = A.dot(diis_e).dot(A)
  dRMS = np.mean(diis_e**2)**0.5

  e_exp = np.asarray([2*np.einsum("pq,pq->",D,mu_ao[i]) for i in range(3)])
  total_dipole = e_exp + mu_nuc
  ldot_total_dipole = np.sum(np.dot(lambda_vector,total_dipole))
  ldot_e_exp = np.sum(np.dot(e_exp,lambda_vector))
  ldot_e_exp_sq = 0.5 * ldot_e_exp * ldot_e_exp

  # We need this to subtract back out to avoid double counting
  ebilinear = -np.sqrt(omega/2)*ldot_total_dipole*bplusbdagger

  # SCF Energy is:
  # Tr( Fock + one body terms, D)
  # + Nuclear Repulsion
  # + Nuclear-Dipole Bilinear Coupling
  # + Photon Energy
  # - bilinear coupling (since this is double counted in the photon energy
  # and electronic energy, remove one copy of it from the final SCF energy)
  SCF_E = np.einsum("pq,pq->",\
      F + H_0 - q_ao + ldot_n_exp * d_ao \
      - np.sqrt(omega/2) * bplusbdagger * d_ao , D) \
      + Enuc \
      + ldot_n_exp_sq \
      + nuc_bilinear \
      + phe \
      - ebilinear
  print(2*phe,ebilinear)
  Fp = A.dot(F).dot(A)
  e,C2 = np.linalg.eigh(Fp)
  C = A.dot(C2)
  Cocc = C[:,:nocc]
  D = np.einsum("pi,qi->pq",Cocc,Cocc)


  print(SCF_E)

