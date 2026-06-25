import numpy as np
import matplotlib.pyplot as plt

def full_pedestal_profile(psi_n, ped_top_val, edge_val, sym_point, width, core_slope):
    """
    Generates an H-mode profile featuring a sharp edge pedestal and a linear core.
    Commonly used for both Te and ne in synthetic diagnostic modeling.
    
    Parameters:
    -----------
    psi_n : array-like
        Normalized poloidal flux grid (0 at axis, 1 at separatrix).
    ped_top_val : float
        Value at the top of the pedestal barrier.
    edge_val : float
        Value at the plasma boundary (separatrix).
    sym_point : float
        Radial location of the pedestal symmetry point (center of the cliff).
    width : float
        Characteristic width of the pedestal barrier.
    core_slope : float
        The linear gradient rising from the pedestal top to the magnetic axis.
    """
    # Convert input to numpy array to ensure vector math works
    psi_n = np.asarray(psi_n)
    
    # 1. Calculate the standard tanh pedestal "cliff"
    z = (sym_point - psi_n) / (2.0 * width)
    # Hyperbolic tangent captures the transition from pedestal top to edge
    tanh_term = (np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z))
    pedestal_part = 0.5 * (ped_top_val + edge_val) + 0.5 * (ped_top_val - edge_val) * tanh_term
    
    # 2. Calculate the core linear extension (only applies inward of the pedestal top)
    # The pedestal top is roughly located at (sym_point - width)
    ped_top_loc = sym_point - width
    core_mask = psi_n < ped_top_loc
    
    core_part = np.zeros_like(psi_n)
    core_part[core_mask] = core_slope * (ped_top_loc - psi_n[core_mask])
    
    # 3. Combine both parts
    profile = pedestal_part + core_part
    
    # Force a physical floor constraint so values don't accidentally drop below edge values
    return np.clip(profile, edge_val, None)

# ==========================================
# 1. SETUP GRID AND PHYSICAL SCENARIO VALUES
# ==========================================
# Create a fine 1D radial grid from magnetic axis (0) to edge (1)
psi_n = np.linspace(0, 1.0, 500)

# Typical Pedestal Geometry Constraints (Shared for both species)
barrier_position = 0.96  # Position of the pedestal center
barrier_width    = 0.03  # Pedestal width (barrier spans ~0.93 to 0.99)

# --- Electron Temperature (Te) Parameters ---
Te_ped_top = 1200.0  # eV at pedestal top
Te_edge    = 50.0    # eV at separatrix
Te_slope   = 1500.0  # Moderate slope rising toward the core

# --- Electron Density (ne) Parameters ---
ne_ped_top = 4.0e19  # m^-3 at pedestal top
ne_edge    = 0.5e19  # m^-3 at separatrix
ne_slope   = 3.5e19  # Stronger core peaking slope (common due to particle sourcing)

# ==========================================
# 2. GENERATE THE SYNTHETIC PROFILES
# ==========================================
Te_profile = full_pedestal_profile(
    psi_n, 
    ped_top_val=Te_ped_top, 
    edge_val=Te_edge, 
    sym_point=barrier_position, 
    width=barrier_width, 
    core_slope=Te_slope
)

ne_profile = full_pedestal_profile(
    psi_n, 
    ped_top_val=ne_ped_top, 
    edge_val=ne_edge, 
    sym_point=barrier_position, 
    width=barrier_width, 
    core_slope=ne_slope
)

# Print a few key values to terminal for validation
print(f"--- Synthetic H-mode Profile Summary ---")
print(f"Core Electron Temp (psi=0):  {Te_profile[0]:.1f} eV")
print(f"Ped Top Electron Temp:       {Te_ped_top:.1f} eV")
print(f"Edge Electron Temp (psi=1):  {Te_profile[-1]:.1f} eV\n")
print(f"Core Electron Density (psi=0): {ne_profile[0]:.2e} m^-3")
print(f"Ped Top Electron Density:      {ne_ped_top:.2e} m^-3")
print(f"Edge Electron Density (psi=1): {ne_profile[-1]:.2e} m^-3")

# ==========================================
# 3. PLOT THE RESULTS FOR VERIFICATION
# ==========================================
fig, ax1 = plt.subplots(figsize=(8, 5))

# Plot Temperature on Left Axis
color = 'tab:red'
ax1.set_xlabel(r'Normalized Poloidal Flux ($\psi_n$)', fontsize=12)
ax1.set_ylabel(r'Electron Temperature $T_e$ (eV)', color=color, fontsize=12)
ax1.plot(psi_n, Te_profile, color=color, linewidth=2.5, label=r'$T_e$ Profile')
ax1.tick_params(axis='y', labelcolor=color)
ax1.grid(True, linestyle=':', alpha=0.6)

# Plot Density on Right Axis
ax2 = ax1.twinx()  
color = 'tab:blue'
ax2.set_ylabel(r'Electron Density $n_e$ ($\times 10^{19}$ $m^{-3}$)', color=color, fontsize=12)
# Scale density values by 1e19 for clean axis labeling
ax2.plot(psi_n, ne_profile / 1e19, color=color, linewidth=2.5, linestyle='--', label=r'$n_e$ Profile')
ax2.tick_params(axis='y', labelcolor=color)

# Highlight the pedestal region visually
ax1.axvspan(barrier_position - barrier_width, barrier_position + barrier_width, 
            color='gray', alpha=0.15, label='Pedestal Barrier (ETB)')

plt.title('Synthetic H-mode Core + Pedestal Profiles for Cherab', fontsize=14, pad=15)
fig.tight_layout()
plt.show()
