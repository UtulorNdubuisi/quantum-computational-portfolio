import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
import os

# =========================
# CREATE OUTPUT FOLDER
# =========================
os.makedirs("figures", exist_ok=True)

# =========================
# PARAMETERS
# =========================
N = 1500
x_min, x_max = -5, 5
hbar = 1.0
m = 1.0

x = np.linspace(x_min, x_max, N)
dx = x[1] - x[0]

# =========================
# POTENTIAL (Harmonic Oscillator)
# V(x) = 0.5 x^2
# =========================
V = 0.5 * x**2

# =========================
# HAMILTONIAN (FINITE DIFFERENCE)
# =========================
diag = -2.0 * np.ones(N)
off_diag = np.ones(N - 1)

laplacian = (np.diag(diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)) / dx**2

kinetic = -(hbar**2 / (2 * m)) * laplacian
potential = np.diag(V)

H = kinetic + potential

# =========================
# SOLVE EIGENVALUE PROBLEM
# =========================
print("Solving Schrödinger equation...")

energies, states = eigh(H)

# sort
idx = np.argsort(energies)
energies = energies[idx]
states = states[:, idx]

# =========================
# PRINT ENERGY LEVELS
# =========================
print("\nLowest Energy Levels:")
for i in range(10):
    print(f"E[{i}] = {energies[i]:.6f}")

# =========================
# WAVEFUNCTION PLOT
# =========================
plt.figure(figsize=(10, 6))

for n in range(3):
    plt.plot(x, states[:, n] + energies[n], label=f"n={n}")

plt.title("Quantum States (Shifted by Energy)")
plt.xlabel("x")
plt.ylabel("ψ_n(x) + E_n")
plt.legend()
plt.grid()

plt.savefig("figures/wavefunctions.png")
plt.show()

# =========================
# PROBABILITY DENSITY
# =========================
plt.figure(figsize=(10, 6))

for n in range(3):
    plt.plot(x, np.abs(states[:, n])**2, label=f"n={n}")

plt.title("Probability Density |ψ(x)|²")
plt.xlabel("x")
plt.ylabel("|ψ(x)|²")
plt.legend()
plt.grid()

plt.savefig("figures/probability_density.png")
plt.show()
