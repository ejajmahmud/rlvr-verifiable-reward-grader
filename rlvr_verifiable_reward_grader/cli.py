"""CLI for RLVR Verifiable Reward Grader."""
import argparse
import json
from .core import RlvrRewardCompiler, RolloutOutcome


def main():
    parser = argparse.ArgumentParser(description="Score candidate RLVR rollouts")
    parser.add_argument("--passed", type=int, default=4)
    parser.add_argument("--total", type=int, default=5)
    args = parser.parse_args()

    comp = RlvrRewardCompiler()
    r = comp.score(RolloutOutcome(code_source="x = 1", tests_passed=args.passed, tests_total=args.total, diff_lines=10))
    print(json.dumps({"reward": r.reward, "components": r.components}, indent=2))


if __name__ == "__main__":
    main()
