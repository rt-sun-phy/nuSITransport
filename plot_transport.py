"""Plot the ratio of the total neutrino fluxes arriving at Earth with and without νSI."""
# SPDX-License-Identifier: GPL-2.0-only

# %% Input file and figure settings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker

DATA_DIR = Path('flux_nu_antinu')
NPZ_FILE = DATA_DIR / 'Nu_Spec_pp.npz'

FIGSIZE = (4.0, 3.0)
PLOT_XLIM_GEV = (8.0e3, 3.0e8)
SHOW_RESONANCE = True
SAVE_DPI = 600

SIGNAL_COLOR = '#c5283d'
NO_NUSI_COLOR = '0.50'
RESONANCE_COLORS = ('#1f77b4', '#ff7f0e', '#2ca02c')

# Positions are fractions of the axes width and height.
ORDERING_POS = (0.025, 0.96)
MNU_POS = (0.015, 0.885)
PARAMETER_POS = (0.014, 0.55)
FLUX_POS = (0.95, 0.75)
NO_NUSI_X = 0.88
NUSI_X = 0.63

RESONANCE_LABEL_Y = 0.055
RESONANCE_LABEL_TOP = 0.45
RESONANCE_LABEL_XOFFSET_PT = -4.5
RESONANCE_LABEL_STATE2_EXTRA_LEFT_PT = 3.0
RESONANCE_FONT_MAX = 12.5
RESONANCE_FONT_MIN = 9.0
RESONANCE_FONT_STEP = 0.25


# %% Read the generated spectrum and its model parameters
def paper_style():
    """Use the paper layout with Matplotlib's built-in Computer Modern fonts."""
    plt.rcParams.update({
        'text.usetex': False,
        'font.family': 'serif',
        'font.serif': ['cmr10', 'DejaVu Serif'],
        'mathtext.fontset': 'cm',
        'font.size': 11.5,
        'axes.labelsize': 15.0,
        'axes.linewidth': 1.0,
        'axes.grid': False,
        'axes.unicode_minus': False,
        'axes.formatter.use_mathtext': True,
        'xtick.labelsize': 11.5,
        'ytick.labelsize': 11.5,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'legend.frameon': False,
        'figure.autolayout': False,
        'figure.constrained_layout.use': False,
        'savefig.bbox': None,
        'savefig.dpi': SAVE_DPI,
        'pdf.fonttype': 42,
    })

    # Keep the notebook display at the same aspect ratio as the saved figure.
    if 'matplotlib_inline' in plt.get_backend().lower():
        from matplotlib_inline.backend_inline import InlineBackend
        InlineBackend.instance().print_figure_kwargs = {'bbox_inches': None}


def tex_scientific(value):
    """Format a scalar for insertion into a mathematical annotation."""
    value = float(value)
    if value == 0:
        return '0'
    exponent = int(np.floor(np.log10(abs(value))))
    coefficient = value / 10.0**exponent
    if np.isclose(coefficient, 1.0):
        return rf'10^{{{exponent}}}'
    if np.isclose(coefficient, -1.0):
        return rf'-10^{{{exponent}}}'
    return rf'{coefficient:g}\times 10^{{{exponent}}}'


def load_spectrum(npz_file):
    """Load the total flux ratio with and without νSI and the model parameters."""
    path = Path(npz_file)
    if not path.is_file():
        raise FileNotFoundError(
            f'{path} not found. Run calculate_transport first, or set '
            'NPZ_FILE to its generated output.'
        )
    required = (
        'E_GeV', 'ratio_total', 'masses_eV', 'm_phi_eV', 'g_tautau',
        'm_lightest_eV', 'ordering', 'T_nu_0_eV', 'source_index',
        'flux_norm_nu', 'flux_norm_antinu',
    )
    with np.load(path, allow_pickle=False) as saved:
        missing = [key for key in required if key not in saved]
        if missing:
            raise KeyError('Missing NPZ fields: ' + ', '.join(missing))
        data = {key: np.array(saved[key], copy=True) for key in required}

    energy = np.asarray(data['E_GeV'], dtype=float)
    ratio = np.asarray(data['ratio_total'], dtype=float)
    if energy.ndim != 1 or ratio.shape != energy.shape:
        raise ValueError('E_GeV and ratio_total must be matching 1D arrays.')
    if not np.all(np.isfinite(energy) & (energy > 0)):
        raise ValueError('E_GeV must contain finite positive energies.')
    order = np.argsort(energy)
    data['E_GeV'], data['ratio_total'] = energy[order], ratio[order]
    data['masses_eV'] = np.asarray(data['masses_eV'], dtype=float).reshape(-1)
    if data['masses_eV'].size != 3:
        raise ValueError('masses_eV must contain three mass eigenstates.')
    for key in required[3:]:
        if key != 'ordering':
            data[key] = float(data[key].item())
    ordering = data['ordering'].item()
    if isinstance(ordering, bytes):
        ordering = ordering.decode('utf-8')
    data['ordering'] = str(ordering).strip().upper()
    if data['ordering'] not in ('NO', 'IO'):
        raise ValueError("ordering must be 'NO' or 'IO'.")
    data['path'] = path
    return data


def resonances(data, xlim):
    """Return the resonance energies in GeV for the vertical lines in Fig. 1."""
    # Compare m_i with the average CνB momentum <|k|> ≃ 3.15 T_nu at z = 0.
    # This distinction between relativistic and non-relativistic neutrinos
    # applies only to the vertical lines. The rates integrate over |k|.
    markers = []
    for state, (mass, color) in enumerate(
        zip(data['masses_eV'], RESONANCE_COLORS), start=1
    ):
        if mass <= 3.151 * data['T_nu_0_eV']:
            regime = 'UR'
            energy = data['m_phi_eV']**2 / (8.0 * data['T_nu_0_eV']) * 1e-9
        else:
            regime = 'NR'
            energy = data['m_phi_eV']**2 / (2.0 * mass) * 1e-9
        if xlim[0] < energy < xlim[1]:
            duplicate = any(
                regime == old[0] and np.isclose(energy, old[1], rtol=1e-10)
                for old in markers
            )
            if not duplicate:
                markers.append((regime, energy, color, state))
    return sorted(markers, key=lambda item: item[1])


def resonance_label(regime, state):
    """Label the resonance energy for relativistic or non-relativistic relic neutrinos."""
    if regime == 'NR':
        return (rf'$E_{{\rm res}}^{{\rm NR}}'
                rf'=\frac{{m_\phi^2}}{{2m_{{{state}}}}}$')
    return r'$E_{\rm res}^{\rm UR}=\frac{m_\phi^2}{8T_\nu}$'


def draw_resonance_labels(ax, markers):
    """Fit the vertical formulas into the lower part of the axes."""
    if not markers:
        return
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    available = (RESONANCE_LABEL_TOP - RESONANCE_LABEL_Y) * ax.bbox.height - 4.0
    fontsize = RESONANCE_FONT_MIN
    candidates = np.arange(
        RESONANCE_FONT_MAX, RESONANCE_FONT_MIN - 0.5 * RESONANCE_FONT_STEP,
        -RESONANCE_FONT_STEP,
    )
    for candidate in candidates:
        widths = []
        for regime, energy, color, state in markers:
            probe = ax.figure.text(0, 0, resonance_label(regime, state),
                                   fontsize=float(candidate))
            widths.append(probe.get_window_extent(renderer).width)
            probe.remove()
        if max(widths) <= available:
            fontsize = float(candidate)
            break
    for regime, energy, color, state in markers:
        offset = RESONANCE_LABEL_XOFFSET_PT
        if state == 2:
            offset -= RESONANCE_LABEL_STATE2_EXTRA_LEFT_PT
        ax.annotate(
            resonance_label(regime, state),
            xy=(energy, RESONANCE_LABEL_Y), xycoords=ax.get_xaxis_transform(),
            xytext=(offset, 0), textcoords='offset points',
            rotation=90, rotation_mode='anchor', ha='left', va='bottom',
            color=color, fontsize=fontsize, clip_on=True, zorder=6,
        )


# %% Total neutrino flux arriving at Earth
def plot_transport(npz_file=None, *, xlim=PLOT_XLIM_GEV,
                   show_resonance=SHOW_RESONANCE, show=True):
    """Plot the total neutrino flux with νSI divided by that without νSI."""
    paper_style()
    data = load_spectrum(NPZ_FILE if npz_file is None else npz_file)
    energy, ratio = data['E_GeV'], data['ratio_total']
    visible = (energy >= xlim[0]) & (energy <= xlim[1]) & np.isfinite(ratio)
    if not np.any(visible):
        raise ValueError('No finite spectrum values lie inside the plot range.')

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.185, right=0.975, bottom=0.17, top=0.975)
    ax.set_xscale('log')
    ax.set_xlim(*xlim)
    ax.plot(energy, ratio, color=SIGNAL_COLOR, lw=2.0, zorder=3,
            label=r'$\nu+\bar{\nu}$')
    ax.axhline(1.0, color=NO_NUSI_COLOR, ls='--', lw=1.4, zorder=2)
    lower = min(0.0, float(np.min(ratio[visible])))
    upper = max(1.0, float(np.max(ratio[visible])))
    pad = 0.08 * max(upper - lower, 0.1)
    ax.set_ylim(lower - (pad if lower < 0 else 0), upper + pad)

    markers = resonances(data, xlim) if show_resonance else []
    for regime, position, color, state in markers:
        linestyle = '--' if state == 2 else ('-.' if regime == 'UR' else ':')
        ax.axvline(position, color=color, ls=linestyle, lw=1.2,
                   alpha=0.92, zorder=1)
    draw_resonance_labels(ax, markers)

    ax.xaxis.set_major_locator(ticker.LogLocator(base=10, numticks=9))
    ax.xaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10))
    ax.xaxis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.yaxis.set_major_locator(ticker.FixedLocator([0, 1, 2]))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.2))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.tick_params(which='major', length=4.5, width=1.0, pad=3.0)
    ax.tick_params(which='minor', length=2.5, width=0.8)
    ax.grid(False, which='both')

    ax.set_xlabel(r'$E_\nu\,[\mathrm{GeV}]$', labelpad=2.0)
    # The two fluxes are summed over all six states before division.
    ax.set_ylabel(r'$\phi_{\nu\mathrm{SI}} / \phi_{\mathrm{No}\ \nu\mathrm{SI}}$', labelpad=4.0)
    ax.yaxis.label.set_y(0.50)
    ax.legend(loc='upper right', fontsize=10.5, handlelength=1.8,
              handletextpad=0.45, labelspacing=0.2, borderpad=0.0,
              borderaxespad=0.45, bbox_to_anchor=(1.0, 0.94))

    nu_norm, antinu_norm = data['flux_norm_nu'], data['flux_norm_antinu']
    if np.isclose(nu_norm, antinu_norm):
        norm_text = rf'$\Phi_0 = {nu_norm:g}$'
    else:
        norm_text = (rf'$\Phi_0^\nu = {nu_norm:g}$' + '\n'
                     + rf'$\Phi_0^{{\bar\nu}} = {antinu_norm:g}$')
    ax.text(*FLUX_POS, norm_text + '\n'
            + rf'$\gamma = {data["source_index"]:g}$',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=10.5, linespacing=1.15, zorder=7)
    ax.annotate(
        r'$\mathrm{No}\ \nu\mathrm{SI}$', xy=(NO_NUSI_X, 1.0),
        xycoords=ax.get_yaxis_transform(), xytext=(0, -2.5),
        textcoords='offset points', ha='center', va='top',
        color=NO_NUSI_COLOR, fontsize=12.0, zorder=6,
    )
    parameter_text = (
        rf'$m_\phi\!=\!{data["m_phi_eV"] * 1e-6:g}\,\mathrm{{MeV}}$'
        + '\n' + rf'$g_{{\tau\tau}}\!=\!{tex_scientific(data["g_tautau"])}$'
    )
    ax.text(*PARAMETER_POS, parameter_text, transform=ax.transAxes,
            ha='left', va='bottom', multialignment='left', fontsize=12.0,
            linespacing=0.90, zorder=5)
    ax.text(*ORDERING_POS, data['ordering'], transform=ax.transAxes,
            ha='left', va='top', fontsize=10.0, zorder=5)
    lightest_state = 1 if data['ordering'] == 'NO' else 3
    ax.text(*MNU_POS,
            rf'$m_{{{lightest_state}}}\!=\!{tex_scientific(data["m_lightest_eV"])}'
            r'\,\mathrm{eV}$', transform=ax.transAxes,
            ha='left', va='top', fontsize=12.0, zorder=5)
    ax.annotate(
        r'$\nu\mathrm{SI}$', xy=(NUSI_X, 1.0),
        xycoords=ax.get_yaxis_transform(), xytext=(2, 30.0),
        textcoords='offset points', ha='center', va='bottom',
        color=SIGNAL_COLOR, fontsize=12.0, zorder=6,
    )

    # Retain the NPZ stem and the exact 4 x 3 inch canvas in both formats.
    for extension in ('pdf', 'png'):
        output = data['path'].with_suffix('.' + extension)
        fig.savefig(output, dpi=SAVE_DPI, bbox_inches=None)
        print(f'Saved: {output}')
    print(f'Input: {data["path"]}')
    if show and plt.get_backend().lower() != "agg":
        plt.show()
    return fig, ax


# %% Plot the spectrum
if __name__ == '__main__':
    fig, ax = plot_transport()
