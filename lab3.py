import numpy as np
import matplotlib.pyplot as plt

# --- Initial Data (Variant 12) ---
i = 6
gamma = (i + 2) / i
nu = 0.8
R = 8.314

P1 = 175e3
V1 = 0.018
k1 = 2.6
k2 = 1.7

# --- Stage 1: Nodal Points ---
T1 = (P1 * V1) / (nu * R)
T2, V2, P2 = T1, k1 * V1, P1 / k1
V3 = k2 * V2
P3 = P2 * (V2 / V3) ** gamma
T3 = (P3 * V3) / (nu * R)
T4 = T3
V4 = V1 * (T1 / T4) ** (1 / (gamma - 1))
P4 = (nu * R * T4) / V4

S1 = 0.0
S2 = S1 + nu * R * np.log(V2 / V1)
S3, S4 = S2, S1
points = [(1, P1, V1, T1, S1), (2, P2, V2, T2, S2), (3, P3, V3, T3, S3), (4, P4, V4, T4, S4)]

# --- Stage 2: Trajectories (100 points per process) ---
N = 100
V_12 = np.linspace(V1, V2, N); P_12 = (nu * R * T1) / V_12; T_12 = np.full(N, T1)
S_12 = S1 + nu * R * np.log(V_12 / V1)

V_23 = np.linspace(V2, V3, N); P_23 = P2 * (V2 / V_23) ** gamma; T_23 = (P_23 * V_23) / (nu * R)
S_23 = S2 + (i/2)*nu*R*np.log(T_23/T2) + nu*R*np.log(V_23/V2)

V_34 = np.linspace(V3, V4, N); P_34 = (nu * R * T3) / V_34; T_34 = np.full(N, T3)
S_34 = S3 + nu * R * np.log(V_34 / V3)

V_41 = np.linspace(V4, V1, N); P_41 = P4 * (V4 / V_41) ** gamma; T_41 = (P_41 * V_41) / (nu * R)
S_41 = S4 + (i/2)*nu*R*np.log(T_41/T4) + nu*R*np.log(V_41/V4)

# --- Figure 1: P(V) Diagram ---
plt.figure(figsize=(7, 5))
plt.plot(V_12, P_12/1e3, 'r', lw=2, label='1→2 (Isothermal T₁)')
plt.plot(V_23, P_23/1e3, 'g', lw=2, label='2→3 (Adiabatic)')
plt.plot(V_34, P_34/1e3, 'b', lw=2, label='3→4 (Isothermal T₃)')
plt.plot(V_41, P_41/1e3, 'm', lw=2, label='4→1 (Adiabatic)')
for idx, P, V, T, S in points:
    plt.scatter(V, P/1e3, color='black', zorder=5)
    plt.annotate(f' {idx}', (V, P/1e3), fontsize=11, fontweight='bold')
plt.title('Carnot Cycle: P(V) Diagram (Variant 12)')
plt.xlabel('Volume V, m³')
plt.ylabel('Pressure P, kPa')
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig('Figure1_PV.png', dpi=300)

# --- Figure 2: T(S) Diagram ---
plt.figure(figsize=(7, 5))
plt.plot(S_12, T_12, 'r', lw=2, label='1→2 (Isothermal)')
plt.plot(S_23, T_23, 'g', lw=2, label='2→3 (Adiabatic)')
plt.plot(S_34, T_34, 'b', lw=2, label='3→4 (Isothermal)')
plt.plot(S_41, T_41, 'm', lw=2, label='4→1 (Adiabatic)')
for idx, P, V, T, S in points:
    plt.scatter(S, T, color='black', zorder=5)
    plt.annotate(f' {idx}', (S, T), fontsize=11, fontweight='bold')
plt.title('Carnot Cycle: T(S) Diagram (Variant 12)')
plt.xlabel('Entropy S, J/K')
plt.ylabel('Temperature T, K')
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig('Figure2_TS.png', dpi=300)

# --- Figure 3: Efficiency vs k2 ---
k2_vals = np.arange(1.5, 4.1, 0.5)
eta_vals = (1 - k2_vals ** (1 - gamma)) * 100
plt.figure(figsize=(7, 5))
plt.plot(k2_vals, eta_vals, 'o-b', lw=2)
plt.title('Thermal Efficiency η vs. Adiabatic Expansion Ratio k₂')
plt.xlabel('Adiabatic Expansion Ratio k₂ = V₃/V₂')
plt.ylabel('Thermal Efficiency η, %')
plt.grid(True); plt.tight_layout()
plt.savefig('Figure3_Efficiency.png', dpi=300)

plt.show()
