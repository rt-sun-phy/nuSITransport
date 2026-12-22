# Numerical notes

Equation numbers refer to [Ge et al., arXiv:2611.34213](https://arxiv.org/pdf/2611.34213). The functions below are defined in [calculate_transport.py](../calculate_transport.py) and in the corresponding [notebook](../calculate_transport.ipynb).

## Kinematics of resonant scattering

For the scattering of a UHE neutrino of energy $E_\nu$ with a CνB neutrino $\nu_i$ of momentum $\mathbf{k}$ and energy $E_i\equiv\sqrt{\mathbf{k}^2+m_i^2}$, the squared center-of-mass energy in Eq. (1) is

```math
s\simeq 2E_\nu\left(E_i-|\mathbf{k}|\cos\theta\right).
```

The cross section is resonantly enhanced at $s=m_\phi^2$. For a given CνB momentum, the resonance can occur in the energy range $E_\nu^-\leq E_\nu\leq E_\nu^+$ of Eq. (2),

```math
E_\nu^\pm\equiv\frac{m_\phi^2}{2(E_i\mp|\mathbf{k}|)}
=\frac{m_\phi^2}{2m_i^2}\left(E_i\pm|\mathbf{k}|\right).
```

For a non-relativistic relic neutrino, $|\mathbf{k}|\ll E_i\simeq m_i$. The two limits approach $m_\phi^2/(2m_i)$. For the relativistic lightest neutrino the two limits can be widely separated. The ratio $E_\nu^+/E_\nu^-$ in Eq. (4) relates the width of the dip to the neutrino mass.

## Resonant transport via νSI

| Term | Implementation | Paper |
| --- | --- | --- |
| Source term | `set_species_sources` uses the source flavor composition and the squared mixing matrix elements. `F_SFR` gives the redshift distribution. | (7), (8) |
| Cross section | `BW_integral_general` integrates the Breit–Wigner distribution over $s$. | (6), (S8) |
| Absorption rate | `absorption_rate_channel` performs the angular and CνB momentum integrals. `build_absorption_vector` sums over the CνB mass eigenstates. | (11a), (S6)–(S8) |
| Regeneration terms | `regeneration_kernel_channel` evaluates the contribution to a given outgoing mass eigenstate. `build_kernel_matrix_full` sums over the mass eigenstates of the incident CνB neutrino and the other outgoing neutrino or anti-neutrino. | (11b), (S12)–(S16) |
| Double transport equations | `CoupledTransport.evolve_coupled` evolves the neutrino and anti-neutrino fluxes from the upper redshift limit to $z=0$. | (9a), (9b), (S3a), (S3b) |

### Source term

The astrophysical source term in Eq. (7) is

```math
\mathcal S_i^{\nu/\bar\nu}(E,z)\equiv
F(z)\,f_{\nu/\bar\nu}\sum_\alpha |U_{\alpha i}|^2 f_\alpha\,
\Phi_0\left(\frac{E}{E_{\rm ref}}\right)^{-\gamma}.
```

The redshift distribution $F(z)$ follows the star formation rate in Eq. (8). The reference energy is $E_{\rm ref}=100$ TeV. The code integrates the power law over each energy bin at redshift $z$, where $E=E_0(1+z)$ and $E_0$ is the energy at Earth. It uses `SOURCE_NORM_NU / 6` and `SOURCE_NORM_ANTINU / 6` as the respective numerical normalizations. Their ratio fixes $f_\nu/f_{\bar\nu}$.

### Absorption term

The cosmic relic neutrino momentum follows the Fermi–Dirac distribution $1/(e^{|\mathbf{k}|/T_\nu}+1)$. The angular integration in Eqs. (S6)–(S8) uses $ds=-2E|\mathbf{k}|\,d\cos\theta$. The code retains the CνB neutrino mass squared in the numerical limits of the $s$ integral. Equation (1) neglects this additive term in the UHE limit.

Within the resonance window the code evaluates the Møller velocity at $s=m_\phi^2$. Outside this window it uses the angular average. The Gauss–Legendre integration over $|\mathbf{k}|$ extends from zero to $25T_\nu$.

### Regeneration terms

In Eq. (11b) the incoming UHE neutrino or anti-neutrino has momentum $\mathbf{p}'$ and the incoming CνB neutrino has momentum $\mathbf{k}'$. The regenerated UHE neutrino or anti-neutrino has momentum $\mathbf{p}$. For scalar $s$-channel exchange the final state is isotropic in the center-of-mass frame. In the cosmic frame Eq. (S15) gives

```math
\frac{d\sigma^{ab}_{kl\to ij}}{d|\mathbf{p}|}
=\frac{\sigma^{ab}_{kl\to ij}(s)}{|\mathbf{P}|},
\qquad \mathbf{P}=\mathbf{p}'+\mathbf{k}',\qquad
0\lesssim E\leq E_{p'}.
```

In `regeneration_kernel_channel`, `E3` denotes $E_{p'}$ and `E1` denotes $E$. The array axes are the outgoing mass eigenstate, incoming UHE mass eigenstate, incoming energy bin and outgoing energy bin. For each higher energy bin, the code sums the incident neutrino and anti-neutrino fluxes before performing the integration in Eq. (11b). This gives the two contributions to each outgoing species in Eqs. (9a) and (9b).

### Numerical implementation

The default grid spans $10^{11}$ to $10^{19.5}$ eV with equal steps in $\ln E$ and $\ln(1+z)$. The boundary condition is zero flux at the first redshift grid point above `Z_MAX`.

We solve Eqs. (9a) and (9b) by implicit integration in $\ln(1+z)$, starting at the upper redshift limit and evolving towards Earth. At each redshift step, we solve for the bin-integrated fluxes in order of decreasing energy. The highest energy bin receives no contribution from regeneration. For each lower energy bin, we evaluate Eq. (11b) using the fluxes already updated at higher energies in the same redshift step.

The double regeneration terms couple the two equations. For each incoming mass eigenstate and energy bin, we sum the incident neutrino and anti-neutrino fluxes. This sum enters both the regeneration of neutrinos, $\Gamma_i^{\nu\nu}+\Gamma_i^{\bar\nu\nu}$, and that of anti-neutrinos, $\Gamma_i^{\bar\nu\bar\nu}+\Gamma_i^{\nu\bar\nu}$. We retain separate source terms for $\phi_i^\nu$ and $\phi_i^{\bar\nu}$, allowing for different neutrino and anti-neutrino fractions at the source.

For the vertical lines in the plot, `resonances` compares $m_i$ with the average CνB momentum $\langle|\mathbf{k}|\rangle\simeq3.15T_\nu$ at $z=0$. It uses $m_\phi^2/(2m_i)$ for a non-relativistic relic neutrino and $m_\phi^2/(8T_\nu)$ for the bottom of the wide dip for a relativistic relic neutrino. The absorption and regeneration integrals use the CνB momentum distribution in both cases.

## Changing the source

The $pp$ source produces a pair of charged pions $\pi^+\pi^-$ and hence equal amounts of neutrinos and anti-neutrinos. The $p\gamma$ process tends to produce a positively charged $\pi^+$, giving two neutrinos, $\nu_e$ and $\nu_\mu$, and one anti-neutrino, $\bar\nu_\mu$. For this case $(f_\nu,f_{\bar\nu})=(2/3,1/3)$.

Use the following flavor fractions in $(e,\mu,\tau)$ order to keep the same total normalization as in the $pp$ example. Each flavor vector must have nonnegative entries summing to one.

```python
SOURCE_FLAVOR_NU = np.array([0.5, 0.5, 0.0])
SOURCE_FLAVOR_ANTINU = np.array([0.0, 1.0, 0.0])
SOURCE_NORM_NU = (4.0 / 3.0) * FLUX_NORM
SOURCE_NORM_ANTINU = (2.0 / 3.0) * FLUX_NORM
```

Replace the `OUTPUT_FILE` assignment with `OUTPUT_FILE = DATA_DIR / 'Nu_Spec_pgamma.npz'` and use the same filename for `NPZ_FILE` in the plotting code. To change the spectral shape or source evolution, edit `source_bin_integral` or `F_SFR` and keep `OVERWRITE_EXISTING_DATA = True` so the solver recomputes the spectrum.

## Output arrays

Fluxes are differential in eV at $z=0$ in the source normalization described above. `E_GeV` changes only the energy coordinate. The ratios are dimensionless. A zero denominator produces `NaN`.

| Field | Meaning |
| --- | --- |
| `E_eV`, `E_GeV` | Geometric bin centers, shape `(N,)` |
| `flux_mass_nu_antinu_nuSI` | Shape `(2, 3, N)` with species `[nu, antinu]` and mass labels `[1, 2, 3]` in both orderings |
| `flux_flavor_nu_nuSI`, `flux_flavor_antinu_nuSI` | Flavor spectra, each with shape `(3, N)` in electron, muon, tau order |
| `flux_total_nuSI` | Sum over both species and all mass eigenstates |
| Corresponding `no_nuSI` fields | Same sources and grid with absorption and regeneration switched off |
| `ratio_mass_nu`, `ratio_mass_antinu` | Flux ratios with and without νSI for each mass eigenstate and species |
| `ratio_mass`, `ratio_flavor`, `ratio_total` | Flux ratios with and without νSI after summing the two species |
| `masses_eV`, `PMNS_matrix`, `coupling_mass_basis` | Mass spectrum, mixing matrix and couplings in the mass basis |

For mass eigenstate 1, `ratio_nu1` denotes the combined ratio. Use `ratio_mass_nu[0]` and `ratio_mass_antinu[0]` to compare the two species separately. The same convention applies to mass eigenstates 2 and 3.

## Reproducibility checks

Run `python3 -m unittest discover -s tests -v` from the repository root. The small-grid tests cover mass ordering, PMNS unitarity, vanishing coupling, interchange of the incident neutrino and anti-neutrino fluxes, regeneration from a single incident species, kernel support and agreement between scripts and notebooks.

The default example was tested with Python 3.13.12, NumPy 2.4.3, SciPy 1.17.1 and Matplotlib 3.10.8. After running the calculation, check three bins of the [example spectrum](spectrum.png) with

```python
import numpy as np

with np.load("flux_nu_antinu/Nu_Spec_pp.npz") as data:
    np.testing.assert_allclose(
        data["ratio_total"][[195, 240, 310]],
        [1.1277936114, 0.0591897372, 0.0091918221],
        rtol=1e-5,
    )
```

The comparison checks the supplied default inputs and grid. For the experimental analysis, see the [IceCube HESE data release](https://icecube.wisc.edu/data-releases/2021/12/hese-7-5-year-data/) and [IceCube analysis code](https://github.com/icecube/HESE-7-year-data-release).
