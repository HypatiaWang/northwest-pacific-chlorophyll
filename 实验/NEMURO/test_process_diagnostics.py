"""Tests for the expanded phytoplankton process diagnostics."""
import unittest

import numpy as np

from nemuro_box import DEFAULT_ECOLOGY, DEFAULT_VMAX_L, DIAG_NAMES, rhs


class ProcessDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.state = np.array([.2, .1, .05, .05, .02, 1., .1, .2, .3, 2., .1])
        self.forcing = np.array([10., 50., 80., .5, 1., 2., 31.])

    def test_diagnostic_shape_and_finite_values(self):
        derivative, diag = rhs(self.state, self.forcing, DEFAULT_VMAX_L, 60.,
                               False, DEFAULT_ECOLOGY)
        self.assertEqual(diag.shape, (len(DIAG_NAMES),))
        self.assertTrue(np.isfinite(diag).all())
        self.assertTrue(np.isfinite(derivative).all())

    def test_net_growth_is_production_minus_respiration(self):
        _, diag = rhs(self.state, self.forcing, DEFAULT_VMAX_L, 60., False, DEFAULT_ECOLOGY)
        values = dict(zip(DIAG_NAMES, diag))
        self.assertAlmostEqual(values["net_growth_ps"],
                               values["gpp_ps"] - values["respiration_ps"], places=14)
        self.assertAlmostEqual(values["net_growth_pl"],
                               values["gpp_pl"] - values["respiration_pl"], places=14)

    def test_phytoplankton_derivative_matches_budget_terms(self):
        derivative, diag = rhs(self.state, self.forcing, DEFAULT_VMAX_L, 60., False, DEFAULT_ECOLOGY)
        values = dict(zip(DIAG_NAMES, diag))
        self.assertAlmostEqual(derivative[0], values["net_growth_ps"] - values["mortality_ps"]
                               - values["excretion_ps"] - values["grazing_ps"], places=13)
        self.assertAlmostEqual(derivative[1], values["net_growth_pl"] - values["mortality_pl"]
                               - values["excretion_pl"] - values["grazing_pl"], places=13)

    def test_exchange_terms_remain_last_for_mass_budget(self):
        self.assertEqual(DIAG_NAMES[-2:], ("net_n_exchange_export", "net_si_exchange_export"))


if __name__ == "__main__":
    unittest.main()
