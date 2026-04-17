"""
Trajectory data structure for trajectory-level evolution.

A trajectory represents the complete path from hypothesis to evaluated factor:
  Step 1: Hypothesis (research idea)
  Step 2: Expression (symbolic operator composition)
  Step 3: Code (executable Python)
  Step 4: Evaluation (backtest metrics)

Each step has an associated reward score for targeted mutation.
"""

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class TrajectoryStep:
    name: str          # "hypothesis", "expression", "code"
    content: str       # The actual content of this step
    reward: float = 0.0  # Step-level reward


@dataclass
class Trajectory:
    """A complete hypothesis → factor → evaluation trajectory."""

    id: str
    generation: int = 0
    parent_ids: List[str] = field(default_factory=list)
    origin: str = "original"  # "original", "mutation", "crossover"

    # Steps
    hypothesis: Optional[Dict] = None
    expression: str = ""
    rationale: str = ""
    code: str = ""

    # Evaluation
    train_metrics: Dict[str, float] = field(default_factory=dict)
    test_metrics: Dict[str, float] = field(default_factory=dict)
    step_rewards: Dict[str, float] = field(default_factory=dict)

    # Metadata
    ast_depth: int = 0
    is_valid: bool = False

    @property
    def overall_score(self) -> float:
        return self.step_rewards.get("overall", 0.0)

    @property
    def weakest_step(self) -> str:
        """Find the step with the lowest reward for targeted mutation."""
        if not self.step_rewards:
            return "hypothesis"
        # Only consider the three main steps
        step_map = {
            "hypothesis": self.step_rewards.get("hypothesis", 0),
            "expression": self.step_rewards.get("expression", 0),
            "code": self.step_rewards.get("code", 0),
        }
        return min(step_map, key=step_map.get)

    def get_steps(self) -> List[TrajectoryStep]:
        """Return trajectory as a list of steps with rewards."""
        return [
            TrajectoryStep("hypothesis",
                           json.dumps(self.hypothesis, ensure_ascii=False) if self.hypothesis else "",
                           self.step_rewards.get("hypothesis", 0)),
            TrajectoryStep("expression", self.expression,
                           self.step_rewards.get("expression", 0)),
            TrajectoryStep("code", self.code,
                           self.step_rewards.get("code", 0)),
        ]

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "generation": self.generation,
            "parent_ids": self.parent_ids,
            "origin": self.origin,
            "hypothesis": self.hypothesis,
            "expression": self.expression,
            "rationale": self.rationale,
            "code": self.code,
            "train_metrics": self.train_metrics,
            "test_metrics": self.test_metrics,
            "step_rewards": self.step_rewards,
            "ast_depth": self.ast_depth,
            "overall_score": self.overall_score,
            "is_valid": self.is_valid,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "Trajectory":
        t = cls(
            id=d["id"],
            generation=d.get("generation", 0),
            parent_ids=d.get("parent_ids", []),
            origin=d.get("origin", "original"),
            hypothesis=d.get("hypothesis"),
            expression=d.get("expression", ""),
            rationale=d.get("rationale", ""),
            code=d.get("code", ""),
            train_metrics=d.get("train_metrics", {}),
            test_metrics=d.get("test_metrics", {}),
            step_rewards=d.get("step_rewards", {}),
            ast_depth=d.get("ast_depth", 0),
            is_valid=d.get("is_valid", False),
        )
        return t
