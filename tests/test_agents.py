import unittest

import torch

from src.agents import MetODSPolicy, StaticFCPolicy


class PolicyTests(unittest.TestCase):
    def test_static_policy_output_shape(self) -> None:
        policy = StaticFCPolicy()
        logits, state = policy(torch.zeros(14), policy.initial_state())
        self.assertEqual(tuple(logits.shape), (4,))
        self.assertIsNone(state)

    def test_metods_updates_dynamic_state(self) -> None:
        policy = MetODSPolicy(neuron_count=8, recursion_depth=2)
        initial_state = policy.initial_state()
        logits, updated_state = policy(torch.ones(14), initial_state)
        self.assertEqual(tuple(logits.shape), (4,))
        self.assertEqual(tuple(updated_state.shape), (8, 8))
        self.assertFalse(torch.equal(initial_state, updated_state))

    def test_policy_output_has_gradient_through_plasticity(self) -> None:
        policy = MetODSPolicy(neuron_count=8, recursion_depth=2)
        logits, _ = policy(torch.ones(14), policy.initial_state())
        logits.square().sum().backward()
        self.assertIsNotNone(policy.plasticity.grad)
        self.assertGreater(float(policy.plasticity.grad.abs().sum()), 0.0)

    def test_metods_meta_parameters_receive_gradients(self) -> None:
        policy = MetODSPolicy(neuron_count=8, recursion_depth=2)
        logits, state = policy(torch.ones(14), policy.initial_state())
        (logits.square().sum() + state.square().sum()).backward()
        self.assertIsNotNone(policy.kappa.grad)
        self.assertIsNotNone(policy.beta.grad)


if __name__ == "__main__":
    unittest.main()
