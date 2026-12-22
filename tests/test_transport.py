"""Small-grid checks for the transport solver. Run with unittest discovery."""
# SPDX-License-Identifier: GPL-2.0-only
import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import calculate_transport as calc


ROOT = Path(__file__).resolve().parents[1]


def solver(**kwargs):
    with patch.multiple(calc, N_BINS=48, Z_MAX=1.0, **kwargs), redirect_stdout(StringIO()):
        return calc.create_transport()


def evolve(model, interactions=True):
    return model.evolve_coupled(include_absorption=interactions,
                                include_regeneration=interactions,
                                n_p_abs=24, n_p4_re=24, verbose=False)


class TransportTests(unittest.TestCase):
    def test_orderings_and_mixing(self):
        for ordering, lightest in [('NO', 0), ('IO', 2)]:
            with self.subTest(ordering=ordering):
                model = solver(ORDERING=ordering)
                self.assertEqual(np.argmin(model.masses), lightest)
                self.assertEqual(model.masses[lightest], calc.M_LIGHTEST)
                np.testing.assert_allclose(model.U.conj().T @ model.U, np.eye(3), atol=1e-14)
                self.assertAlmostEqual(model.G2, calc.G_TAUTAU**2)
                m1, m2, m3 = model.masses
                self.assertAlmostEqual(m2**2 - m1**2, calc.NUFIT61[ordering]['dm21_eV2'])
                ref = m1 if ordering == 'NO' else m2
                self.assertAlmostEqual(m3**2 - ref**2, calc.NUFIT61[ordering]['dm3l_eV2'])

    def test_zero_coupling(self):
        model = solver(G_TAUTAU=0.0)
        np.testing.assert_array_equal(evolve(model), evolve(model, False))

    def test_symmetric_pp_and_kernel_support(self):
        model = solver()
        flux = evolve(model)
        self.assertEqual(flux.shape, (2, 3, 48))
        self.assertTrue(np.all(np.isfinite(flux) & (flux >= 0)))
        np.testing.assert_array_equal(flux[0], flux[1])
        # The last two axes are the incoming and outgoing energy bins.
        self.assertFalse(np.any(np.triu(model._kernel_cache)))
        self.assertTrue(np.any(model._kernel_cache > 0))

    def test_asymmetric_source_and_charge_exchange(self):
        model = solver(ORDERING='IO')
        nu, anti = [0.5, 0.5, 0.0], [0.0, 1.0, 0.0]
        model.set_species_sources(nu, anti, 2.0, 1.0)
        free = evolve(model, False)
        np.testing.assert_allclose(free[0].sum(axis=0), 2 * free[1].sum(axis=0))
        flux = evolve(model)
        model.set_species_sources(anti, nu, 1.0, 2.0)
        np.testing.assert_allclose(evolve(model), flux[::-1], rtol=1e-12, atol=0)

    def test_regeneration_feeds_both_species(self):
        model = solver()
        model.set_species_sources([1, 0, 0], [0, 1, 0], 1.0, 0.0)
        self.assertFalse(evolve(model, False)[1].any())
        flux = evolve(model)
        self.assertTrue(np.any(flux[1, :, :-1] > 0))
        self.assertFalse(flux[1, :, -1].any())

    def test_source_validation(self):
        model = solver()
        for flavors in ([0, 0, 0], [2, -1, 0], [1, 1, 1]):
            with self.assertRaises(ValueError):
                model.set_species_sources(flavors, [0, 1, 0], 1.0, 1.0)

    def test_notebooks_match_scripts(self):
        for name in ('calculate_transport', 'plot_transport'):
            with self.subTest(name=name):
                notebook = json.loads((ROOT / (name + '.ipynb')).read_text(encoding='utf-8'))
                code = '\n'.join(''.join(c['source']) for c in notebook['cells']
                                 if c['cell_type'] == 'code')
                script = (ROOT / (name + '.py')).read_text(encoding='utf-8')
                self.assertEqual(ast.dump(ast.parse(code)), ast.dump(ast.parse(script)))


if __name__ == '__main__':
    unittest.main()
