import unittest
import torch
import diagnose as d
from aero_loc_ml.projective_covariance_control import legacy_to_power_coherence_coordinates, covariance_diagonal_map


class DecompositionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9301)
        self.q=torch.softmax(torch.randn(4,13),-1)
        self.factor=torch.complex(torch.randn(4,13,3),torch.randn(4,13,3))*.2

    def test_sum_is_the_reported_power(self):
        for rep in d.frozen.REPRESENTATIONS:
            diag,low=d.components(self.q,self.factor,rep)
            torch.testing.assert_close(diag+low,covariance_diagonal_map(self.q,self.factor,rep))
            torch.testing.assert_close((diag+low).sum(-1),torch.ones(4))
            self.assertTrue(bool((diag>=0).all() and (low>=0).all()))

    def test_conversion_preserves_both_components(self):
        p,z=legacy_to_power_coherence_coordinates(self.q,self.factor)
        a,b=d.components(self.q,self.factor,'legacy')
        x,y=d.components(p,z,'power_coherence')
        torch.testing.assert_close(a,x)
        torch.testing.assert_close(b,y)

    def test_pc_fixed_power_factor_change_does_not_change_map(self):
        a,b=d.components(self.q,self.factor,'power_coherence')
        x,y=d.components(self.q,3*self.factor,'power_coherence')
        torch.testing.assert_close(a+b,x+y)
        self.assertGreater(float((b-y).abs().max()),.001)

    def test_outside_mass_is_additive(self):
        target=torch.tensor([[.90,.099,.001]])
        diag=torch.tensor([[.2,.2,.1]])
        low=torch.tensor([[.1,.1,.3]])
        stats=d.statistics(diag,low,target)
        self.assertAlmostEqual(stats['outside_diagonal'][0],.1,places=6)
        self.assertAlmostEqual(stats['outside_lowrank'][0],.3,places=6)
        self.assertAlmostEqual(stats['outside_total'][0],.4,places=6)
        self.assertAlmostEqual(stats['outside_lowrank_share'][0],.75,places=6)


if __name__=='__main__':unittest.main()
