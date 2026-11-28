import unittest
from rlvr_verifiable_reward_grader import RlvrRewardCompiler, RolloutOutcome


class TestRlvrVerifiableRewardGrader(unittest.TestCase):
    def test_syntax_gate_parsimony_and_grpo_advantages(self):
        c = RlvrRewardCompiler()
        clean_small = c.score(RolloutOutcome(code_source="def f():\n    return 1\n", tests_passed=4, tests_total=4, diff_lines=2))
        clean_bloat = c.score(RolloutOutcome(code_source="def f():\n    return 1\n", tests_passed=4, tests_total=4, diff_lines=80))
        broken = c.score(RolloutOutcome(code_source="def f(:", tests_passed=0, tests_total=4))
        self.assertEqual(broken.reward, -1.0)
        self.assertGreater(clean_small.reward, clean_bloat.reward)
        adv = c.group_advantages([clean_small.reward, clean_bloat.reward, broken.reward])
        self.assertAlmostEqual(sum(adv), 0.0, places=4)
        self.assertGreater(adv[0], adv[2])


if __name__ == "__main__":
    unittest.main()
