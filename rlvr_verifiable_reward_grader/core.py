"""Compiles verifiable multi-signal rewards and GRPO group advantages for RLVR."""
import ast
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class RolloutOutcome:
    code_source: Optional[str] = None
    tests_passed: int = 0
    tests_total: int = 0
    exact_match: Optional[bool] = None
    schema_valid: bool = True
    diff_lines: int = 0
    tool_steps: int = 1


@dataclass
class RewardBreakdown:
    reward: float
    syntax_ok: bool
    components: Dict[str, float] = field(default_factory=dict)


class RlvrRewardCompiler:
    """Deterministic verifiable reward grader for RLVR and GRPO training loops."""

    def __init__(self, diff_penalty_per_line: float = 0.002, max_diff_penalty: float = 0.2, step_penalty: float = 0.01):
        self.diff_penalty_per_line = diff_penalty_per_line
        self.max_diff_penalty = max_diff_penalty
        self.step_penalty = step_penalty

    @staticmethod
    def _check_syntax(code: Optional[str]) -> bool:
        if code is None:
            return True
        if not code.strip():
            return False
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def score(self, outcome: RolloutOutcome) -> RewardBreakdown:
        syntax_ok = self._check_syntax(outcome.code_source)
        if not syntax_ok or not outcome.schema_valid:
            return RewardBreakdown(
                reward=-1.0,
                syntax_ok=syntax_ok,
                components={"gate_failure": -1.0},
            )

        test_score = 0.0
        if outcome.tests_total > 0:
            test_score = max(0.0, min(1.0, outcome.tests_passed / outcome.tests_total))
        elif outcome.exact_match is not None:
            test_score = 1.0 if outcome.exact_match else 0.0

        diff_tax = min(self.max_diff_penalty, max(0, outcome.diff_lines) * self.diff_penalty_per_line)
        step_tax = min(0.15, max(0, outcome.tool_steps - 1) * self.step_penalty)
        # Only deduct parsimony tax when baseline pass succeeded, else keep failure gradient crisp
        total = test_score - (diff_tax + step_tax if test_score > 0.5 else 0.0)
        bounded = round(max(-1.0, min(1.0, total)), 6)
        return RewardBreakdown(
            reward=bounded,
            syntax_ok=True,
            components={"outcome": round(test_score, 4), "diff_tax": round(-diff_tax, 4), "step_tax": round(-step_tax, 4)},
        )

    @staticmethod
    def group_advantages(rewards: List[float], eps: float = 1e-8) -> List[float]:
        if not rewards:
            return []
        mean = sum(rewards) / len(rewards)
        var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
        std = math.sqrt(var)
        if std < eps:
            return [0.0 for _ in rewards]
        return [round((r - mean) / (std + eps), 6) for r in rewards]
