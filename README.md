# nuSITransport

**Resonant transport via neutrino self-interactions**

This code solves the **double transport equations with double regeneration terms** for the coupled evolution of ultra-high-energy (UHE) astrophysical neutrinos and anti-neutrinos. It calculates the fluxes arriving at Earth with and without neutrino self-interactions (νSI), as discussed in [Ge et al., *Lower Bound on the Lightest Neutrino Mass with Resonant Neutrino Self-Interactions*](https://arxiv.org/abs/2611.34213).

<!-- We consider the resonant $s$-channel scattering of UHE neutrinos with the cosmic neutrino background (CνB) mediated by a light scalar $\phi$. For a CνB neutrino $\nu_i$ with momentum $\mathbf{k}$ and energy $E_i\equiv\sqrt{\mathbf{k}^2+m_i^2}$, the squared center-of-mass energy is $s\simeq 2E_\nu(E_i-|\mathbf{k}|\cos\theta)$, where $\theta$ is the scattering angle. The cross section is resonantly enhanced at $s=m_\phi^2$.

In the non-relativistic limit $|\mathbf{k}|\ll m_i$, the resonance happens at $E_\nu \simeq m_\phi^2/(2m_i)$. If the lightest neutrino is still relativistic, the resonance happens over a much broader energy range $E_\nu^-\leq E_\nu\leq E_\nu^+$, leaving a wide dip in the UHE neutrino flux. -->

In our analysis, we compare the simulated event spectrum with the IceCube HESE 7.5-year data to put a lower bound on the lightest neutrino mass for the range of mediator masses discussed in the paper. The calculation provided here ends with the neutrino and anti-neutrino fluxes at Earth, before the event simulation and the HESE fit.

## Double transport equations with double regeneration terms

The comoving diffused fluxes of neutrinos and anti-neutrinos evolve according to [Eqs. (9a) and (9b)](https://arxiv.org/pdf/2611.34213#page=3).

```math
\begin{aligned}
\partial_z \phi_i^\nu
&= \frac{-\mathcal S_i^\nu-H\partial_E(E\phi_i^\nu)
+\Gamma_i^\nu\phi_i^\nu-\Gamma_i^{\nu\nu}-\Gamma_i^{\bar\nu\nu}}
{H(1+z)},\\[6pt]
\partial_z \phi_i^{\bar\nu}
&= \frac{-\mathcal S_i^{\bar\nu}-H\partial_E(E\phi_i^{\bar\nu})
+\Gamma_i^{\bar\nu}\phi_i^{\bar\nu}-\Gamma_i^{\bar\nu\bar\nu}-\Gamma_i^{\nu\bar\nu}}
{H(1+z)}.
\end{aligned}
```

Here $i$ labels the mass eigenstate, $\mathcal S_i^a$ is the astrophysical source term, $H$ is the Hubble rate and $\Gamma_i^a$ is the absorption rate. In the regeneration term $\Gamma_i^{ab}$, $a$ labels the incident species and $b$ the regenerated species, with $a,b\in\{\nu,\bar\nu\}$.

In each resonant scattering, one UHE neutrino or anti-neutrino is absorbed and one neutrino and one anti-neutrino are regenerated at lower energies. 
<!-- As illustrated in Fig. 4, both $\nu$ and $\bar\nu$ in the initial state contribute to each of the two transport equations.  -->
The [numerical notes](docs/transport.md) relate the absorption and regeneration terms to the functions in the code.

## Prerequisites and basic usage

Run the following commands from the repository root with Python 3. The calculation starts from the model parameters and needs no external data files.

```bash
python3 -m pip install -r requirements.txt
python3 calculate_transport.py
python3 plot_transport.py
```

Alternatively, install JupyterLab with `python3 -m pip install jupyterlab`. Run [calculate_transport.ipynb](calculate_transport.ipynb) from top to bottom, then run [plot_transport.ipynb](plot_transport.ipynb).

## Example spectrum

![Total neutrino flux arriving at Earth with νSI divided by that without νSI for normal ordering.](docs/spectrum.png)

For the normal ordering (NO) with $m_1=10^{-4}$ eV, the red solid curve shows the total neutrino flux with the double regeneration terms $(\nu+\bar\nu)$ divided by the total flux without νSI. The horizontal grey dashed line shows the case without νSI.

The colored vertical lines mark the resonance energies for the relativistic $\nu_1$ (blue dash-dotted) and the non-relativistic $\nu_2$ (orange dashed) and $\nu_3$ (green dotted). The wide $\nu_1$ dip and the two narrow $\nu_2$ and $\nu_3$ dips are accompanied by peaks at their low-energy edges due to regeneration.

## Model parameters

Edit **Model parameters and output settings** in [calculate_transport.py](calculate_transport.py) or the calculation notebook. The example uses the following inputs.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `ORDERING`, `M_LIGHTEST` | `'NO'`, `1.0e-4` | Lightest neutrino mass in eV, $m_1$ for normal ordering (NO) or $m_3$ for inverted ordering (IO) |
| `M_PHI_EV`, `G_TAUTAU` | `5.0e6`, `1.0e-2` | Scalar mediator mass $m_\phi$ in eV and coupling $g_{\tau\tau}$ |
| `SOURCE_INDEX`, `FLUX_NORM` | `2.87`, `6.36` | Power index $\gamma$ and flux normalization $\Phi_0$ at $E_{\rm ref}=100$ TeV |
| `N_BINS`, `Z_MAX` | `500`, `2.0` | Number of logarithmic energy bins and upper redshift parameter |
| `N_P_ABS`, `N_P4_RE` | `400`, `400` | Number of integration points in the CνB momentum for absorption and regeneration |

For the default $pp$ source, the neutrino and anti-neutrino fractions are $(f_\nu,f_{\bar\nu})=(1/2,1/2)$. The source flavor composition is $(f_e,f_\mu,f_\tau)=(1/3,2/3,0)$ for both. See [changing the source](docs/transport.md#changing-the-source) for the $p\gamma$ case.

## Output

[calculate_transport.py](calculate_transport.py) writes `flux_nu_antinu/Nu_Spec_pp.npz`. [plot_transport.py](plot_transport.py) saves a PDF and a PNG next to it. A new run overwrites the default files. For a scan, give each point a distinct `OUTPUT_FILE` and set `NPZ_FILE` in the plotting code to the same path.

```python
import numpy as np

with np.load("flux_nu_antinu/Nu_Spec_pp.npz") as data:
    energy = data["E_GeV"]
    ratio = data["ratio_total"]
    nu_e = data["flux_flavor_nu_nuSI"][0]
    antinu_e = data["flux_flavor_antinu_nuSI"][0]
```

See the [array conventions and checks](docs/transport.md#output-arrays) for units, axis order and validation commands.

## Citation

If you use this code, please cite Shao-Feng Ge, João Paulo Pinheiro, Shaoyang Qin, Ruitao Sun and Oleg Titov, *Lower Bound on the Lightest Neutrino Mass with Resonant Neutrino Self-Interactions*, [arXiv:2611.34213](https://arxiv.org/abs/2611.34213) (2026). [BibTeX](citation.bib)

The numerical approach builds on [nuSIprop](https://github.com/ivan-esteban-phys/nuSIprop) by Ivan Esteban, Sujata Pandey, Vedran Brdar and John F. Beacom, [arXiv:2107.13568](https://arxiv.org/abs/2107.13568).

## License

[GNU General Public License, version 2](LICENSE).
