"""Solve the double transport equations with double regeneration terms.

Compute the fluxes of UHE neutrinos and anti-neutrinos arriving at Earth
with and without resonant neutrino self-interactions (nuSI).

Equation numbers refer to Ge et al., arXiv:2611.34213. All internal energies,
masses, temperatures and rates use natural units (hbar = c = k_B = 1).
"""
# SPDX-License-Identifier: GPL-2.0-only


# %% Imports and cosmological parameters
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre

# A quadrature rule depends only on its order. Each channel rescales the same
# nodes and weights from [-1, 1] to its own relic momentum interval.
_legendre_rule = lru_cache(maxsize=8)(roots_legendre)

H0_eV = 1.5e-33
Omega_m = 0.308
Omega_Lambda = 0.692
T_nu_0 = 1.95 * 8.617e-5  # Present CνB temperature, 1.95 K converted to eV.


# %% Model parameters and output settings
# Mass-squared differences use dm3l = dm31 for NO and dm32 for IO.
NUFIT_RELEASE = 'NuFIT 6.1 (2025)'
NUFIT_BRANCH = 'with SK atmospheric + IceCube-2024'
NUFIT61 = {
    'NO': {
        'theta12_deg': 33.76, 'theta13_deg': 8.62,
        'theta23_deg': 43.29, 'delta_cp_deg': 212.0,
        'dm21_eV2': 7.537e-5, 'dm3l_eV2': +2.511e-3,
    },
    'IO': {
        'theta12_deg': 33.76, 'theta13_deg': 8.65,
        'theta23_deg': 47.90, 'delta_cp_deg': 274.0,
        'dm21_eV2': 7.537e-5, 'dm3l_eV2': -2.483e-3,
    },
}

# Use eV for both mass inputs. g_tautau and the source index are dimensionless.
M_PHI_EV = 5.0e6                      # Mediator mass [eV].
G_TAUTAU = 1.0e-2                     # Coupling g_tau,tau.
SOURCE_INDEX = 2.87                   # Power index gamma in Eq. (7).
FLUX_NORM = 6.36                      # Flux normalization Phi_0 in Eq. (7).
N_BINS = 500                          # Number of logarithmic energy bins.
LOG10_E_MIN_EV = 11.0                 # Lower energy edge: log10(E / eV).
LOG10_E_MAX_EV = 19.5                 # Upper energy edge: log10(E / eV).
Z_MAX = 2.0                           # Redshift-grid parameter.
N_P_ABS = 400                         # Integration points in |k| for absorption.
N_P4_RE = 400                         # Integration points in |k'| for regeneration.
M_LIGHTEST = 1.0e-4                   # Lightest neutrino mass [eV].
ORDERING = 'NO'                       # Mass ordering: NO or IO.

# Eq. (7). For pp sources, (f_nu, f_antinu) = (1/2, 1/2).
# Each row gives the source flavor composition (f_e, f_mu, f_tau).
SOURCE_FLAVOR_NU = np.array([1.0 / 3.0, 2.0 / 3.0, 0.0])
SOURCE_FLAVOR_ANTINU = np.array([1.0 / 3.0, 2.0 / 3.0, 0.0])
SOURCE_NORM_NU = FLUX_NORM
SOURCE_NORM_ANTINU = FLUX_NORM

DATA_DIR = Path('flux_nu_antinu')
COUPLED_SCHEME = 'neutrino_transport_v2'
OVERWRITE_EXISTING_DATA = True        # Recalculate and replace matching output.

OUTPUT_FILE = DATA_DIR / 'Nu_Spec_pp.npz'


# %% Hubble expansion, CνB and astrophysical sources
def Hubble(z):
    """Return the Hubble expansion rate H(z) in eV."""
    return H0_eV * np.sqrt(Omega_Lambda + Omega_m * (1.0 + z)**3)

# Fermi-Dirac distribution

def fermi_dirac(k=None, T=None, *, p=None):
    """Return the CνB Fermi-Dirac distribution at positive momentum |k|."""
    if p is not None:
        if k is not None:
            raise TypeError("Specify the momentum only once.")
        k = p
    if k is None or T is None:
        raise TypeError("Provide the CνB momentum magnitude and temperature.")
    if k <= 0:
        return 0.0
    # The Fermi-Dirac distribution depends on |k|. The CνB neutrino
    # energy E_k = sqrt(|k|^2 + m_bg^2) enters the scattering kinematics.
    x = k / T
    if x > 500:
        return 0.0
    return 1.0 / (np.exp(x) + 1.0)


def number_density_FD(T):
    """Return the relativistic Fermi-Dirac number density."""
    zeta3 = 1.202056903
    return 3.0 * zeta3 / (4.0 * np.pi**2) * T**3

# Mass spectra, mixing, and source evolution


def normal_ordering_masses(m_lightest):
    """Return normal-ordering masses from the configured NuFIT parameters."""
    return nufit61_masses(m_lightest, "NO")


def inverted_ordering_masses(m_lightest):
    """Return inverted-ordering masses from the configured NuFIT parameters."""
    return nufit61_masses(m_lightest, "IO")


def PMNS_abs2(U):
    """Return the squared mixing matrix elements |U[alpha, i]|^2 in Eq. (7)."""
    return np.abs(np.asarray(U, dtype=complex))**2

def F_SFR(z):
    """Redshift distribution following the star formation rate in Eq. (8), normalized to F_SFR(0) = 1."""

    a = 3.4
    b = -0.3
    c = -3.5
    eta = -10.0

    B = 2.0**(1.0 - a / b)
    C = 2.0**((b - a) / c) * 5.0**(1.0 - b / c)

    F = (
        (1.0 + z)**(a * eta)
        + ((1.0 + z) / B)**(b * eta)
        + ((1.0 + z) / C)**(c * eta)
    )**(1.0 / eta)

    F0 = (
        1.0**(a * eta)
        + (1.0 / B)**(b * eta)
        + (1.0 / C)**(c * eta)
    )**(1.0 / eta)

    return F / F0


# %% Resonant s-channel scattering

def coupling_strength_total(g_matrix):
    """Return G2 = sum_ab |g_ab|^2, used in the total mediator width."""

    g_matrix = np.asarray(g_matrix)

    return np.sum(np.abs(g_matrix)**2)


def mediator_width_total(m_phi, g_matrix):
    """Return Gamma_phi = m_phi * sum_ab |g_ab|^2 / (16 * pi)."""

    G2 = coupling_strength_total(g_matrix)

    return m_phi * G2 / (16.0 * np.pi)

# Breit-Wigner channel integral

def BW_integral_general(s_min, s_max, m_phi, Gamma_phi_total, coupling_prefactor):
    """Integrate the Breit-Wigner channel cross section over s.

    Eq. (6) gives sigma_ij->kl(s) = |g_ij|^2 |g_kl|^2 s /
    (16 pi [(s - m_phi^2)^2 + m_phi^2 Gamma_phi^2]).
    coupling_prefactor includes the sum over final mass eigenstates
    for absorption, or over the other final mass eigenstate for regeneration.
    """

    if s_max <= s_min:
        return 0.0

    M2 = m_phi**2
    MG = m_phi * Gamma_phi_total

    if MG <= 0:
        return 0.0

    # Eq. (S8). The integral over s is proportional to F(s_+) - F(s_-).
    def F(s):
        x = s - M2
        return (
            0.5 * np.log(x**2 + MG**2)
            + (M2 / MG) * np.arctan(x / MG)
        )

    return (
        coupling_prefactor
        / (16.0 * np.pi)
        * (F(s_max) - F(s_min))
    )


# %% Absorption term

def absorption_rate_channel(
    E_nu,
    m_bg,
    m_phi,
    Gamma_phi_total,
    coupling_prefactor,
    T_nu,
    n_p=200
):
    """Absorption rate for scattering with one CνB mass eigenstate.

    In Eq. (S6), E_nu is the incident UHE neutrino energy and m_bg is
    the relic neutrino mass. The sum over final states gives |g_ib|^2 G2
    for incident mass eigenstate i and CνB mass eigenstate b.
    """

    if coupling_prefactor <= 0:
        return 0.0

    # Eqs. (S6)-(S8). Integrate over |k| after the angular integration.
    # At |k| = 25 T_nu the Fermi-Dirac distribution is about exp(-25).
    k_max = 25.0 * T_nu

    nodes_k, weights_k = _legendre_rule(n_p)
    k_vals = 0.5 * k_max * (nodes_k + 1.0)
    w_k = 0.5 * k_max * weights_k

    M2 = m_phi**2

    integral = 0.0

    for i, k in enumerate(k_vals):

        if k < 1e-30:
            continue

        E_k = np.sqrt(k**2 + m_bg**2)
        f_k = fermi_dirac(k, T_nu)

        if f_k < 1e-100:
            continue

        v_k = k / E_k

        # Eq. (1) gives s ≃ 2 E_nu (E_k - |k| cos(theta)).
        # The numerical limits retain m_bg^2 at cos(theta) = +1 and -1.
        s_min = m_bg**2 + 2.0 * E_nu * (E_k - k)
        s_max = m_bg**2 + 2.0 * E_nu * (E_k + k)

        sigma_integrated = BW_integral_general(
            s_min=s_min,
            s_max=s_max,
            m_phi=m_phi,
            Gamma_phi_total=Gamma_phi_total,
            coupling_prefactor=coupling_prefactor
        )

        if sigma_integrated <= 0:
            continue

        # Change variables using ds = -2 E_nu |k| d cos(theta).
        sigma_over_costheta = sigma_integrated / (2.0 * E_nu * k)

        # Evaluate the Møller velocity v_rel = 1 - |k| cos(theta)/E_k
        # at s = m_phi^2 within the resonance window. Else use its angular mean.
        if s_min <= M2 <= s_max:
            cos_res = (E_k - (M2 - m_bg**2) / (2.0 * E_nu)) / k
            cos_res = np.clip(cos_res, -1.0, 1.0)
            v_rel_avg = 1.0 - v_k * cos_res
        else:
            v_rel_avg = 1.0

        if v_rel_avg <= 0:
            continue

        phase = k**2 / (4.0 * np.pi**2)

        integral += (
            w_k[i]
            * phase
            * f_k
            * sigma_over_costheta
            * v_rel_avg
        )

    return integral


# %% Regeneration term

def regeneration_kernel_channel(
    E3,
    E1,
    m_bg,
    m_phi,
    Gamma_phi_total,
    coupling_prefactor,
    T_nu,
    n_p4=200
):
    """Regeneration term for an outgoing UHE neutrino or anti-neutrino.

    In Eqs. (S14)-(S16), E3 is the incoming UHE energy E_{p'} and E1
    is the outgoing energy E. The relic neutrino has momentum |k'| and
    mass m_bg. The other final-state mass is neglected in the kinematics.
    The channel coupling is |g_jb|^2 |g_ia|^2 in the code's index order.
    """

    if E3 <= E1:
        return 0.0

    if coupling_prefactor <= 0:
        return 0.0

    M2 = m_phi**2

    k_prime_max = 25.0 * T_nu

    nodes_k_prime, weights_k_prime = _legendre_rule(n_p4)
    k_prime_vals = 0.5 * k_prime_max * (nodes_k_prime + 1.0)
    w_k_prime = 0.5 * k_prime_max * weights_k_prime

    integral = 0.0

    for i, k_prime in enumerate(k_prime_vals):

        if k_prime < 1e-30:
            continue

        E_k_prime = np.sqrt(k_prime**2 + m_bg**2)
        f_k_prime = fermi_dirac(k_prime, T_nu)

        if f_k_prime < 1e-100:
            continue

        v_k_prime = k_prime / E_k_prime

        # The angular limits are s'_{±} ≃ 2 E_{p'} (E_{k'} ± |k'|).
        # Retain m_bg^2 as in the absorption term.
        s_min = m_bg**2 + 2.0 * E3 * (E_k_prime - k_prime)
        s_max = m_bg**2 + 2.0 * E3 * (E_k_prime + k_prime)

        if s_max <= s_min:
            continue

        sigma_integrated = BW_integral_general(
            s_min=s_min,
            s_max=s_max,
            m_phi=m_phi,
            Gamma_phi_total=Gamma_phi_total,
            coupling_prefactor=coupling_prefactor
        )

        if sigma_integrated <= 0.0:
            continue

        # Convert the s integral to an angular integral.
        sigma_over_costheta = sigma_integrated / (2.0 * E3 * k_prime)

        # Use the resonant angle within the window and cos(theta') = 0 outside.
        if s_min <= M2 <= s_max:
            cos_res = (E_k_prime - (M2 - m_bg**2) / (2.0 * E3)) / k_prime
            cos_res = np.clip(cos_res, -1.0, 1.0)
        else:
            cos_res = 0.0

        v_rel_avg = 1.0 - v_k_prime * cos_res

        if v_rel_avg <= 0.0:
            continue

        # Eq. (S15) uses the total momentum P = p' + k' in the cosmic frame.
        Ptot2 = E3**2 + k_prime**2 + 2.0 * E3 * k_prime * cos_res

        if Ptot2 <= 0.0:
            continue

        Ptot = np.sqrt(Ptot2)

        # The final state is isotropic in the center-of-mass frame.
        # In the cosmic frame, d sigma / d|p| = sigma(s) / |P|, Eq. (S15).
        dsigma_dE1_over_costheta = sigma_over_costheta / Ptot

        # The E1^-2 factor cancels the E1^2 in the outgoing energy bin's
        # phase-space weight n_eq in evolve_coupled().
        pref_k_prime = k_prime**2 / (2.0 * E1**2)

        contribution = (
            pref_k_prime
            * f_k_prime
            * dsigma_dE1_over_costheta
            * v_rel_avg
        )

        integral += w_k_prime[i] * contribution

    return integral

# Full mass-basis regeneration matrix

def build_kernel_matrix_full(
    E_mid,
    m_phi,
    g_matrix,
    masses,
    Gamma_phi_total,
    T_nu,
    n_p4=200,
    verbose=True
):
    """Build K[out_mass, in_mass, in_energy, out_energy].

    Sum over the CνB mass eigenstate and the other final mass eigenstate
    for a given regenerated mass eigenstate i. Only E_in > E_out contributes.
    """

    g_matrix = np.asarray(g_matrix)

    N_mass = 3
    N_E = len(E_mid)

    K_matrix = np.zeros((N_mass, N_mass, N_E, N_E))

    # For a fixed outgoing i, sum over the other final mass eigenstate a.
    row_strength = np.sum(np.abs(g_matrix)**2, axis=1)

    if verbose:
        print("Computing full regeneration kernel K_ij...")
        print("row_strength R_i = sum_a |g_ia|^2 =", row_strength)

    for i_out in range(N_mass):

        for j_in in range(N_mass):

            if verbose:
                print(f"  Building K[{i_out+1},{j_in+1}]")

            for b_bg in range(N_mass):

                g_jb_abs2 = np.abs(g_matrix[j_in, b_bg])**2

                if g_jb_abs2 <= 0:
                    continue

                coupling_prefactor = g_jb_abs2 * row_strength[i_out]

                if coupling_prefactor <= 0:
                    continue

                m_bg = masses[b_bg]

                if verbose:
                    print(
                        f"    CνB mass eigenstate b={b_bg+1}: "
                        f"|g_jb|^2={g_jb_abs2:.3e}, "
                        f"R_i={row_strength[i_out]:.3e}, "
                        f"prefactor={coupling_prefactor:.3e}, "
                        f"m_b={m_bg:.3e} eV"
                    )

                for j3 in range(1, N_E):

                    if verbose and j3 % 30 == 0:
                        print(f"      row {j3}/{N_E}")

                    # For E3 > E1, the implemented kernel depends on E1 only
                    # through E1^-2. Evaluate its coefficient at 1 eV and
                    # fill all lower bins without repeating the quadrature.
                    kernel_at_unit_E1 = regeneration_kernel_channel(
                        E3=E_mid[j3],
                        E1=1.0,
                        m_bg=m_bg,
                        m_phi=m_phi,
                        Gamma_phi_total=Gamma_phi_total,
                        coupling_prefactor=coupling_prefactor,
                        T_nu=T_nu,
                        n_p4=n_p4
                    )
                    K_matrix[i_out, j_in, j3, :j3] += (
                        kernel_at_unit_E1 / E_mid[:j3]**2
                    )

    return K_matrix


# %% Energy and redshift grids
# This base class supplies the grid, source, and absorption helpers.

class NeutrinoTransportMassBasisFull:
    def __init__(
        self,
        m_phi,
        g_matrix,
        masses,
        U,
        gamma=2.5,
        norm=6.0,
        f_source=np.array([1/3, 2/3, 0.0]),
        N_bins=180,
        lEmin=13.0,
        lEmax=18.5,
        z_max=2.0
    ):
        """Set up the energy and redshift grids, source term and absorption rate."""

        self.m_phi = m_phi
        self.g_matrix = np.asarray(g_matrix, dtype=complex)
        self.masses = np.asarray(masses, dtype=float)

        self.N_mass = 3

        self.gamma = gamma
        self.norm = norm
        self.f_source = np.asarray(f_source, dtype=float)
        self.z_max = z_max

        self.E0 = 1e14  # Power-law pivot energy, 100 TeV in eV.

        # Coupling strength and total mediator width
        self.G2 = coupling_strength_total(self.g_matrix)
        self.Gamma_phi_total = mediator_width_total(self.m_phi, self.g_matrix)

        # Use the same PMNS matrix for flavor projection and the coupling.
        self.U = np.asarray(U, dtype=complex)
        self.U2 = PMNS_abs2(self.U)

        # Source mass weights: w_i = sum_beta |U[beta, i]|^2 f_source[beta].
        self.source_weight_mass = self.U2.T @ self.f_source

        # Energy grid
        self.N_bins = N_bins

        edges = np.logspace(lEmin, lEmax, N_bins + 1)

        self.E_min = edges[:-1]
        self.E_max = edges[1:]
        self.E_mid = np.sqrt(self.E_min * self.E_max)
        self.dE = self.E_max - self.E_min

        # Match successive ratios in 1+z and E. The top grid point is
        # the first step above z_max, where the incident flux is zero.
        self.E_ratio = self.E_max[0] / self.E_min[0]
        self.N_z = int(np.log(1.0 + z_max) / np.log(self.E_ratio)) + 2
        self.z_grid = np.array([self.E_ratio**i - 1.0 for i in range(self.N_z)])
        self.dlogz = np.log(self.E_ratio)

        self._print_info()

    def _print_info(self):
        """Print the model parameters and source configuration."""

        print("=" * 76)
        print("Resonant transport via neutrino self-interactions")
        print("=" * 76)
        print(f"m_phi = {self.m_phi:.3e} eV = {self.m_phi*1e-6:.3g} MeV")
        print("masses [eV] =", self.masses)
        print("g_matrix =")
        print(self.g_matrix)


        print(f"z_max = {self.z_max}")
        print("=" * 76)

    def source_bin_integral(self, E_min, E_max):
        """Integrate (E / E0)^(-gamma) over an emitted-frame energy bin."""
        g = self.gamma
        if abs(g - 1.0) < 1e-10:
            return np.log(E_max / E_min) * self.E0
        return (
            (E_max**(1.0 - g) - E_min**(1.0 - g)) / (1.0 - g) * self.E0**g
        )

    def source_spectrum_mass(self, i_mass, E_min_emit, E_max_emit, z):
        """Return the source increment for one mass eigenstate and energy bin at redshift z.

        The normalization includes norm / 6, the SFR evolution, and the
        source flavor fractions projected into the mass basis.
        """

        return (
            self.norm / 6
            * F_SFR(z)
            * self.source_weight_mass[i_mass]
            * self.source_bin_integral(E_min_emit, E_max_emit)
        )

    def build_absorption_vector(self, n_p=150, verbose=True):
        """Build the absorption array Gamma_abs[mass, energy] at z = 0.

        Sum over CνB mass eigenstates b with channel factor |g_ib|^2 * G2.
        """

        Gamma_abs_vec = np.zeros((self.N_mass, self.N_bins))

        if verbose:
            print("Computing full absorption vector Gamma_abs_i...")


        for i_high in range(self.N_mass):

            for b_bg in range(self.N_mass):

                g_ib_abs2 = np.abs(self.g_matrix[i_high, b_bg])**2

                if g_ib_abs2 <= 0:
                    continue

                coupling_prefactor = g_ib_abs2 * self.G2

                if coupling_prefactor <= 0:
                    continue

                m_bg = self.masses[b_bg]

                if verbose:
                    print(
                        f"  Absorption: incident UHE mass eigenstate i={i_high+1}, "
                        f"CνB mass eigenstate b={b_bg+1}, "
                        f"|g_ib|^2={g_ib_abs2:.3e}, "
                        f"prefactor=|g_ib|^2 G2={coupling_prefactor:.3e}, "
                        f"m_b={m_bg:.3e} eV"
                    )

                for jE, E in enumerate(self.E_mid):

                    Gamma_abs_vec[i_high, jE] += absorption_rate_channel(
                        E_nu=E,
                        m_bg=m_bg,
                        m_phi=self.m_phi,
                        Gamma_phi_total=self.Gamma_phi_total,
                        coupling_prefactor=coupling_prefactor,
                        T_nu=T_nu_0,
                        n_p=n_p
                    )

            if verbose:
                print(f"  done Gamma_abs for UHE nu_{i_high+1}")

        return Gamma_abs_vec


# %% Double transport equations with double regeneration terms
# The resonant s-channel scattering of a UHE neutrino or anti-neutrino
# with the CνB regenerates one neutrino and one anti-neutrino.
# For a charge-symmetric relic background the four regeneration terms
# coincide when the incident neutrino and anti-neutrino spectra are equal.
class CoupledTransport(NeutrinoTransportMassBasisFull):
    def __init__(self, *, f_source_nu, f_source_antinu,
                 norm_nu, norm_antinu, **kwargs):
        super().__init__(f_source=np.array([1/3, 2/3, 0.0]), norm=1.0, **kwargs)
        self.set_species_sources(f_source_nu, f_source_antinu, norm_nu, norm_antinu)
        self._abs_cache = None
        self._kernel_cache = None

    def set_species_sources(self, f_source_nu, f_source_antinu,
                            norm_nu, norm_antinu):
        """Update sources while retaining the grid and interaction caches."""
        flavors = np.asarray([f_source_nu, f_source_antinu], dtype=float)
        norms = np.asarray([norm_nu, norm_antinu], dtype=float)
        if flavors.shape != (2, 3) or not np.allclose(flavors.sum(axis=1), 1.0, rtol=0, atol=1e-12):
            raise ValueError('Expect two normalized (e,mu,tau) source vectors.')
        if norms.shape != (2,) or not np.all(np.isfinite(norms)) or np.any(norms < 0):
            raise ValueError('Provide two finite, nonnegative source normalizations.')
        if np.any(flavors < 0) or not np.all(np.isfinite(flavors)):
            raise ValueError('Flavor fractions must be finite and nonnegative.')
        # Eq. (7). After loss of coherence, the mixing matrix enters as
        # |U[alpha,i]|^2 for both neutrinos and anti-neutrinos.
        self.source_flavor_species = flavors
        self.source_norm_species = norms
        self.source_weight_species = np.einsum('mi,sm->si', self.U2, flavors)

    def evolve_coupled(self, *, include_absorption=True, include_regeneration=True,
                       n_p_abs=150, n_p4_re=200, verbose=True):
        """Solve Eqs. (9a) and (9b) for the comoving diffused fluxes.

        Return the fluxes at z = 0 with axes (species, mass eigenstate,
        energy). Species are ordered as [nu, antinu] and i = 1, 2, 3.
        In Gamma_i^{ab}, a is the incident species, b the regenerated
        species and i the regenerated mass eigenstate, as in Fig. 4.
        """
        N = self.N_bins
        if include_absorption:
            if self._abs_cache is None:
                self._abs_cache = self.build_absorption_vector(
                    n_p=n_p_abs, verbose=verbose)
            absorption = self._abs_cache
        else:
            absorption = np.zeros((3, N))

        if include_regeneration:
            if self._kernel_cache is None:
                self._kernel_cache = build_kernel_matrix_full(
                    E_mid=self.E_mid, m_phi=self.m_phi, g_matrix=self.g_matrix,
                    masses=self.masses, Gamma_phi_total=self.Gamma_phi_total,
                    T_nu=T_nu_0, n_p4=n_p4_re, verbose=verbose)
            kernel = self._kernel_cache
        else:
            kernel = None

        # Internal bin-integrated array: (species=2, mass=3, energy=N).
        flux = np.zeros((2, 3, N), dtype=float)
        # Advance from the highest redshift to z = 0.
        for iz in range(self.N_z - 1, 0, -1):
            z = self.z_grid[iz - 1]
            zp1 = 1.0 + z
            H_z = Hubble(z)
            # Step weight used for the interaction terms. The rates are
            # tabulated at T_nu_0 and scaled by powers of 1+z below.
            step = self.dlogz * zp1 / H_z

            # At redshift z the UHE neutrino energy is E = E_0 (1+z).
            E_low_emit = self.E_min * zp1
            E_high_emit = self.E_max * zp1
            source_bins = np.array([
                self.source_bin_integral(lo, hi)
                for lo, hi in zip(E_low_emit, E_high_emit)
            ])
            # Integrate the power law in the emission frame. For each
            # species the code uses source_norm_species / 6.
            # Broadcast (species, mass) weights over the emitted-energy bins.
            source = (
                (self.source_norm_species[:, None] / 6.0)
                * self.source_weight_species
            )[:, :, None] * (F_SFR(z) * source_bins)[None, None, :]

            new_flux = flux.copy()
            # In Eq. (11b), a higher incoming energy E_{p'} contributes
            # to regeneration at E. Solve the higher energy bins first.
            for energy_bin in range(N - 1, -1, -1):
                if kernel is not None and energy_bin + 1 < N:
                    # The regeneration terms in the numerators of Eq. (9) are
                    # (9a)  -Gamma_i^{nu nu} - Gamma_i^{antinu nu}
                    # (9b)  -Gamma_i^{antinu antinu} - Gamma_i^{nu antinu}.
                    # They increase the flux as z decreases towards zero.
                    # Sum the two incident fluxes once for each outgoing species.
                    higher_energy_total = new_flux[:, :, energy_bin + 1:].sum(axis=0)
                    # Kernel axes: (out_mass, in_mass, in_energy, out_energy).
                    regen_rate_i = np.einsum(
                        'ijh,jh->i', kernel[:, :, energy_bin + 1:, energy_bin],
                        higher_energy_total, optimize=True)
                    regen_rate_i *= zp1**6  # Regeneration redshift scaling.
                else:
                    regen_rate_i = np.zeros(3)

                gamma_abs_i = absorption[:, energy_bin] * zp1**3
                n_eq = self.E_mid[energy_bin]**2 / (2.0 * np.pi**2) / zp1**3 * self.dE[energy_bin]

                # Both outgoing species use the sum over incident fluxes.
                # Apply the implicit update separately to each outgoing flux.
                denominator = 1.0 + step * (gamma_abs_i + regen_rate_i)
                numerator = (
                    flux[:, :, energy_bin] + source[:, :, energy_bin]
                    + step * regen_rate_i[None, :] * n_eq
                )
                new_flux[:, :, energy_bin] = numerator / denominator[None, :]
            flux = new_flux

        # Divide by the bin width to obtain the flux per eV at z = 0.
        return flux / self.dE[None, None, :]


# %% Masses, mixing and output arrays
def nufit61_masses(m_lightest, ordering):
    """Return (m1, m2, m3) in eV, keeping the mass labels fixed for IO."""
    if ordering.upper() not in NUFIT61:
        raise ValueError('ordering must be NO or IO')
    p = NUFIT61[ordering.upper()]
    if ordering.upper() == 'NO':
        return np.array([
            m_lightest,
            np.sqrt(m_lightest**2 + p['dm21_eV2']),
            np.sqrt(m_lightest**2 + p['dm3l_eV2']),
        ])
    m3 = m_lightest
    m2 = np.sqrt(m3**2 + abs(p['dm3l_eV2']))
    m1 = np.sqrt(m2**2 - p['dm21_eV2'])
    return np.array([m1, m2, m3])


def build_pmns(ordering):
    p = NUFIT61[ordering.upper()]
    a, b, c, d = np.deg2rad([
        p['theta12_deg'], p['theta13_deg'], p['theta23_deg'],
        p['delta_cp_deg'],
    ])
    c12, s12 = np.cos(a), np.sin(a)
    c13, s13 = np.cos(b), np.sin(b)
    c23, s23 = np.cos(c), np.sin(c)
    ep, em = np.exp(1j * d), np.exp(-1j * d)
    return np.array([
        [c12*c13, s12*c13, s13*em],
        [-s12*c23 - c12*s23*s13*ep,
          c12*c23 - s12*s23*s13*ep, s23*c13],
        [s12*s23 - c12*c23*s13*ep,
         -c12*s23 - s12*c23*s13*ep, c23*c13],
    ], dtype=complex)


def safe_ratio(num, den):
    a, b = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)


def _save_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.writing.npz')
    try:
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _saved_physics_status(path, flavor_nu, flavor_antinu, norm_nu, norm_antinu):
    """Check model inputs, numerical grid and available spectrum fields."""
    if OVERWRITE_EXISTING_DATA or not Path(path).exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as x:
            scheme = str(x['transport_scheme'])
            if scheme != COUPLED_SCHEME:
                return None
            edges = np.logspace(LOG10_E_MIN_EV, LOG10_E_MAX_EV, N_BINS + 1)
            ok = (
                str(x['ordering']) == ORDERING
                and float(x['m_lightest_eV']) == M_LIGHTEST
                and np.array_equal(float(x['m_phi_eV']), M_PHI_EV)
                and np.array_equal(float(x['g_tautau']), G_TAUTAU)
                and np.array_equal(float(x['source_index']), SOURCE_INDEX)
                and np.array_equal(x['source_flavor_nu'], flavor_nu)
                and np.array_equal(x['source_flavor_antinu'], flavor_antinu)
                and np.array_equal(float(x['flux_norm_nu']), norm_nu)
                and np.array_equal(float(x['flux_norm_antinu']), norm_antinu)
                and np.array_equal(x['E_eV'], np.sqrt(edges[:-1] * edges[1:]))
                and np.array_equal(x['masses_eV'], nufit61_masses(M_LIGHTEST, ORDERING))
                and np.array_equal(x['PMNS_matrix'], build_pmns(ORDERING))
                and float(x['T_nu_0_eV']) == T_nu_0
                and np.array_equal(float(x['z_max']), Z_MAX)
                and int(x['n_p_abs']) == N_P_ABS
                and int(x['n_p4_re']) == N_P4_RE
                and all(x[f'flux_mass_nu_antinu_{tag}'].shape == (2, 3, N_BINS)
                        for tag in ('nuSI', 'no_nuSI'))
            )
            if not ok:
                return None
            # Repackage matching results when required output fields are
            # missing.
            required = ('flux_mass_nu_nuSI', 'flux_mass_antinu_nuSI',
                        'flux_nu1_nuSI', 'flux_antinu1_nuSI',
                        'flux_mass_nu_no_nuSI', 'flux_mass_antinu_no_nuSI',
                        'flux_nue_nuSI', 'ratio_nu1')
            return 'current' if all(k in x.files for k in required) else 'rebuild_fields'
    except (KeyError, ValueError, OSError):
        return None


def build_flux_result(transport, flux_mass_nuSI, flux_mass_no_nuSI):
    """Package species-resolved spectra, combined spectra, ratios, and metadata."""
    U2 = np.abs(transport.U)**2
    masses = transport.masses
    out = dict(
        E_eV=transport.E_mid.copy(),
        E_GeV=transport.E_mid.copy()*1.e-9,
        masses_eV=masses.copy(), PMNS_matrix=transport.U.copy(),
        coupling_mass_basis=transport.g_matrix.copy(),
        m_phi_eV=float(transport.m_phi), m_phi_MeV=float(transport.m_phi)*1e-6,
        g_tautau=float(G_TAUTAU), m_lightest_eV=float(M_LIGHTEST),
        ordering=np.array(ORDERING), source_index=float(SOURCE_INDEX),
        T_nu_0_eV=float(T_nu_0),
        mass_state_labels=np.array(['nu_1','nu_2','nu_3']),
        flavor_labels=np.array(['nu_e','nu_mu','nu_tau']),
        z_max=float(Z_MAX), n_p_abs=int(N_P_ABS), n_p4_re=int(N_P4_RE),
        source_flavor_nu=transport.source_flavor_species[0].copy(),
        source_flavor_antinu=transport.source_flavor_species[1].copy(),
        flux_norm_nu=float(transport.source_norm_species[0]),
        flux_norm_antinu=float(transport.source_norm_species[1]),
        nufit_release=np.array(NUFIT_RELEASE),
        nufit_branch=np.array(NUFIT_BRANCH),
        transport_scheme=np.array(COUPLED_SCHEME),
        species_labels=np.array(['nu', 'antinu']),
    )
    for tag, arr in [('nuSI', flux_mass_nuSI),
                     ('no_nuSI', flux_mass_no_nuSI)]:
        # Input array axes: (species=2, mass=3, energy=N_E).
        out['flux_mass_nu_antinu_' + tag] = arr.copy()
        # Project back to flavors at Earth before summing the two species.
        fl = np.einsum('ai,sik->sak', U2, arr)
        sums = arr.sum(axis=1)
        for sp, label in enumerate(('nu', 'antinu')):
            out[f'flux_mass_{label}_{tag}'] = arr[sp].copy()
            out[f'flux_flavor_{label}_{tag}'] = fl[sp].copy()
            out[f'flux_total_{label}_{tag}'] = sums[sp].copy()
        out[f'flux_mass_{tag}'] = arr.sum(axis=0)
        out[f'flux_flavor_{tag}'] = fl.sum(axis=0)
        out[f'flux_total_{tag}'] = sums.sum(axis=0)
        out[f'ratio_total_nu_antinu_{tag}'] = safe_ratio(sums[0], sums[1])
        out[f'ratio_mass_nu_antinu_{tag}'] = safe_ratio(arr[0], arr[1])
    for key in ('mass', 'flavor', 'total'):
        out['ratio_' + key] = safe_ratio(
            out[f'flux_{key}_nuSI'], out[f'flux_{key}_no_nuSI'])
    for sp in ('nu', 'antinu'):
        for key in ('mass', 'flavor', 'total'):
            out[f'ratio_{key}_{sp}'] = safe_ratio(
                out[f'flux_{key}_{sp}_nuSI'], out[f'flux_{key}_{sp}_no_nuSI'])
    # Combined fields sum neutrino and anti-neutrino spectra. Species-resolved
    # fields retain all three mass eigenstates independently. For example,
    # flux_nu1_nuSI gives the nu_1 flux. The array flux_mass_nuSI[0]
    # gives the sum of the nu_1 and anti-nu_1 fluxes.
    for tag in ('nuSI', 'no_nuSI'):
        for i in range(3):
            out[f'flux_nu{i+1}_{tag}'] = out[f'flux_mass_nu_{tag}'][i].copy()
            out[f'flux_antinu{i+1}_{tag}'] = out[f'flux_mass_antinu_{tag}'][i].copy()
            out[f'flux_mass{i+1}_{tag}'] = out[f'flux_mass_{tag}'][i].copy()
        for alpha, name in enumerate(('nue', 'numu', 'nutau')):
            out[f'flux_{name}_{tag}'] = out[f'flux_flavor_{tag}'][alpha].copy()
    for i in range(3):
        # ratio_nuN refers to the species sum. Use ratio_massN_nu for
        # a neutrino-only ratio and ratio_massN_antinu for anti-neutrinos.
        out[f'ratio_nu{i+1}'] = out['ratio_mass'][i].copy()
        out[f'ratio_antinu{i+1}'] = out['ratio_mass_antinu'][i].copy()
        out[f'ratio_mass{i+1}_nu'] = out['ratio_mass_nu'][i].copy()
        out[f'ratio_mass{i+1}_antinu'] = out['ratio_mass_antinu'][i].copy()
    for alpha, name in enumerate(('nue', 'numu', 'nutau')):
        out[f'ratio_{name}'] = out['ratio_flavor'][alpha].copy()
    out['npz_schema_description'] = np.array(
        'mass arrays: (3,N_E) for nu and antinu; '
        'combined flux_mass = nu + antinu; '
        'flux_nu1 and flux_antinu1 are species-resolved')
    out['npz_schema_version'] = np.array('nu_antinu_mass_resolved_v2')

    # Validate stored mass components against their direct species sums.
    for tag in ('nuSI', 'no_nuSI'):
        np.testing.assert_allclose(
            out[f'flux_mass_{tag}'],
            out[f'flux_mass_nu_{tag}'] + out[f'flux_mass_antinu_{tag}'],
            rtol=1e-13, atol=0)
        np.testing.assert_allclose(
            out[f'flux_total_{tag}'],
            np.sum(out[f'flux_mass_{tag}'], axis=0), rtol=1e-13, atol=0)
    return out


# %% Configure the solver
def create_transport():
    masses = nufit61_masses(M_LIGHTEST, ORDERING)
    U = build_pmns(ORDERING)
    g_flavor = np.diag([0.0, 0.0, G_TAUTAU]).astype(complex)
    # With g_{alpha beta} = g_{tau tau} delta_{alpha tau} delta_{beta tau},
    # the rates depend on |g_ij|^2 =
    # |g_tautau|^2 |U_tau,i|^2 |U_tau,j|^2 for each mass pair.
    g_matrix = U.conj().T @ g_flavor @ U
    return CoupledTransport(
        m_phi=M_PHI_EV, g_matrix=g_matrix, masses=masses, U=U,
        gamma=SOURCE_INDEX,
        f_source_nu=SOURCE_FLAVOR_NU, f_source_antinu=SOURCE_FLAVOR_ANTINU,
        norm_nu=SOURCE_NORM_NU, norm_antinu=SOURCE_NORM_ANTINU,
        N_bins=N_BINS, lEmin=LOG10_E_MIN_EV,
        lEmax=LOG10_E_MAX_EV, z_max=Z_MAX,
    )


def run_coupled_sources(transport, outfile, f_nu, f_antinu, norm_nu, norm_antinu):
    transport.set_species_sources(f_nu, f_antinu, norm_nu, norm_antinu)
    status = _saved_physics_status(outfile, f_nu, f_antinu, norm_nu, norm_antinu)
    if status == 'current':
        print('Reusing completed NPZ with required mass-resolved fields:', outfile)
        with np.load(outfile, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}
    if status == 'rebuild_fields':
        print('Deriving output fields from saved six-component spectra:', outfile)
        with np.load(outfile, allow_pickle=False) as data:
            flux_with = data['flux_mass_nu_antinu_nuSI'].copy()
            flux_free = data['flux_mass_nu_antinu_no_nuSI'].copy()
    else:
        print('Computing neutrino and anti-neutrino fluxes:', outfile)
        flux_with = transport.evolve_coupled(
            include_absorption=True, include_regeneration=True,
            n_p_abs=N_P_ABS, n_p4_re=N_P4_RE, verbose=True)
        flux_free = transport.evolve_coupled(
            include_absorption=False, include_regeneration=False,
            verbose=False)
    result = build_flux_result(transport, flux_with, flux_free)
    _save_atomic(outfile, result)
    print('Saved mass-resolved nu+antinu NPZ:', outfile)
    return result


# %% Generate the NPZ
def main():
    """Compute both spectra and check the saved mass components."""
    output_file = OUTPUT_FILE
    transport = create_transport()
    result = run_coupled_sources(
        transport, output_file, SOURCE_FLAVOR_NU, SOURCE_FLAVOR_ANTINU,
        SOURCE_NORM_NU, SOURCE_NORM_ANTINU)

    # Validate shapes and species sums; axis order is [nu, antinu], [1, 2, 3].
    for tag in ('nuSI', 'no_nuSI'):
        assert result[f'flux_mass_nu_{tag}'].shape == (3, N_BINS)
        assert result[f'flux_mass_antinu_{tag}'].shape == (3, N_BINS)
        assert result[f'flux_mass_nu_antinu_{tag}'].shape == (2, 3, N_BINS)
        np.testing.assert_allclose(
            result[f'flux_mass_{tag}'],
            result[f'flux_mass_nu_{tag}'] + result[f'flux_mass_antinu_{tag}'],
            rtol=1e-13, atol=0)
        np.testing.assert_allclose(
            result[f'flux_total_{tag}'],
            result[f'flux_total_nu_{tag}'] + result[f'flux_total_antinu_{tag}'],
            rtol=1e-13, atol=0)

    # Without νSI the total flux ratio equals the ratio of source normalizations.
    free_ratio = safe_ratio(result['flux_total_nu_no_nuSI'],
                            result['flux_total_antinu_no_nuSI'])
    valid = np.isfinite(free_ratio)
    np.testing.assert_allclose(
        result['flux_total_nu_no_nuSI'] * SOURCE_NORM_ANTINU,
        result['flux_total_antinu_no_nuSI'] * SOURCE_NORM_NU,
        rtol=1e-9, atol=0)
    if valid.any():
        print('Total nu/antinu flux ratio without nuSI:', float(np.median(free_ratio[valid])))
    ratios = result['ratio_total_nu_antinu_nuSI']
    if np.isfinite(ratios).any():
        print('Total nu/antinu flux ratio with nuSI:', np.nanmin(ratios), np.nanmax(ratios))
    print('Output file:', output_file)

    # Check that each stored component agrees with the corresponding mass row.
    with np.load(output_file, allow_pickle=False) as f:
        print('file:', output_file)
        print('transport scheme:', str(f['transport_scheme']))
        print('E_GeV:', f['E_GeV'].shape)
        for tag in ('nuSI', 'no_nuSI'):
            for species in ('nu', 'antinu'):
                key = f'flux_mass_{species}_{tag}'
                print(f'{key}: {f[key].shape}')
                assert f[key].shape == (3, N_BINS)
                for i in (1, 2, 3):
                    np.testing.assert_array_equal(f[key][i-1], f[f'flux_{species}{i}_{tag}'])
            np.testing.assert_allclose(f[f'flux_mass_{tag}'],
                                       f[f'flux_mass_nu_{tag}'] + f[f'flux_mass_antinu_{tag}'],
                                       rtol=1e-13, atol=0)
        print('PASS: verified all nu_i and antinu_i fluxes, with and without nuSI.')
    return result


# %% Run the calculation
if __name__ == '__main__':
    result = main()
