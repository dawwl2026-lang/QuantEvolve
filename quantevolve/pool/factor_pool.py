"""
Stage 4: Factor Pool Aggregation

Maintains a global pool of quality-graded factors with:
  - Quality tiers (S/A/B/C) based on IC, Sharpe, etc.
  - AST-based similarity scanning to detect near-duplicates
  - Crowding/novelty scoring to maintain diversity
  - Optimal pool size management (~350 factors per QuantaAlpha findings)
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from loguru import logger

from quantevolve.config import EvolutionConfig
from quantevolve.evolution.trajectory import Trajectory
from quantevolve.realization.operator_library import ast_similarity, compute_ast_hash


@dataclass
class PoolEntry:
    """A factor in the global pool."""
    trajectory_id: str
    code: str
    expression: str
    hypothesis_name: str
    category: str

    # Quality metrics
    ic_mean: float = 0.0
    rank_ic_mean: float = 0.0
    sharpe: float = 0.0
    calmar: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0

    # Pool metadata
    tier: str = "C"          # S, A, B, C
    novelty_score: float = 1.0
    ast_hash: str = ""
    generation_added: int = 0

    def composite_score(self) -> float:
        """Weighted composite for ranking."""
        return (
            0.25 * self.ic_mean * 100
            + 0.25 * self.rank_ic_mean * 100
            + 0.20 * self.sharpe
            + 0.15 * self.calmar
            + 0.15 * self.novelty_score * 5
        )


class FactorPool:
    """Global factor pool with quality grading and similarity filtering."""

    def __init__(self, config: EvolutionConfig, output_dir: str = "output"):
        self.config = config
        self.output_dir = Path(output_dir)
        self.entries: List[PoolEntry] = []
        self._hash_set: set = set()

    def add_from_trajectory(self, traj: Trajectory, generation: int) -> Optional[PoolEntry]:
        """Add a trajectory's factor to the pool if it passes quality checks."""
        if not traj.is_valid:
            return None

        metrics = traj.train_metrics
        ic = metrics.get("ic_mean", 0)
        sharpe = metrics.get("sharpe", 0)

        # Quality gate
        if ic < self.config.min_ic and sharpe < self.config.min_sharpe:
            return None

        # Dedup check
        ast_hash = compute_ast_hash(traj.code)
        if ast_hash in self._hash_set:
            logger.debug(f"Duplicate AST hash for {traj.id}, skipping")
            return None

        # Similarity check against existing pool
        novelty = self._compute_novelty(traj.code)
        if novelty < (1 - self.config.similarity_threshold):
            logger.debug(f"Too similar to existing factor (novelty={novelty:.2f}), skipping {traj.id}")
            return None

        entry = PoolEntry(
            trajectory_id=traj.id,
            code=traj.code,
            expression=traj.expression,
            hypothesis_name=traj.hypothesis.get("name", "") if traj.hypothesis else "",
            category=traj.hypothesis.get("category", "") if traj.hypothesis else "",
            ic_mean=ic,
            rank_ic_mean=metrics.get("rank_ic_mean", 0),
            sharpe=sharpe,
            calmar=metrics.get("calmar", 0),
            annual_return=metrics.get("annual_return", 0),
            max_drawdown=metrics.get("max_drawdown", 0),
            novelty_score=novelty,
            ast_hash=ast_hash,
            generation_added=generation,
        )
        entry.tier = self._assign_tier(entry)

        self.entries.append(entry)
        self._hash_set.add(ast_hash)

        logger.info(f"Added to pool: {traj.id} [Tier {entry.tier}] "
                     f"IC={ic:.4f} Sharpe={sharpe:.2f} Novelty={novelty:.2f}")

        # Prune if over max size
        if len(self.entries) > self.config.max_pool_size:
            self._prune()

        return entry

    def add_batch(self, trajectories: List[Trajectory], generation: int) -> int:
        """Add multiple trajectories, return count of accepted."""
        added = 0
        for traj in trajectories:
            if self.add_from_trajectory(traj, generation):
                added += 1
        return added

    def _compute_novelty(self, code: str) -> float:
        """Compute novelty score: 1 - max_similarity_to_existing."""
        if not self.entries:
            return 1.0

        max_sim = 0.0
        # Only check against a sample for efficiency
        import random
        check_entries = self.entries if len(self.entries) < 50 else random.sample(self.entries, 50)

        for entry in check_entries:
            sim = ast_similarity(code, entry.code)
            max_sim = max(max_sim, sim)
            if max_sim > self.config.similarity_threshold:
                break  # Early exit

        return 1.0 - max_sim

    def _assign_tier(self, entry: PoolEntry) -> str:
        """Assign quality tier based on metrics."""
        ic = entry.ic_mean
        sharpe = entry.sharpe

        if ic >= 0.08 and sharpe >= 2.0:
            return "S"
        elif ic >= 0.05 and sharpe >= 1.0:
            return "A"
        elif ic >= 0.03 and sharpe >= 0.5:
            return "B"
        else:
            return "C"

    def _prune(self):
        """Remove lowest-scoring entries to stay within max pool size."""
        self.entries.sort(key=lambda e: e.composite_score(), reverse=True)
        removed = self.entries[self.config.max_pool_size:]
        self.entries = self.entries[:self.config.max_pool_size]
        for r in removed:
            self._hash_set.discard(r.ast_hash)
        logger.info(f"Pruned pool: removed {len(removed)}, keeping {len(self.entries)}")

    def get_summary(self) -> Dict:
        """Get pool summary statistics."""
        if not self.entries:
            return {"total": 0}

        tiers = {}
        for e in self.entries:
            tiers[e.tier] = tiers.get(e.tier, 0) + 1

        categories = {}
        for e in self.entries:
            categories[e.category] = categories.get(e.category, 0) + 1

        scores = [e.composite_score() for e in self.entries]
        ics = [e.ic_mean for e in self.entries]

        return {
            "total": len(self.entries),
            "tiers": tiers,
            "categories": categories,
            "avg_ic": sum(ics) / len(ics),
            "best_ic": max(ics),
            "avg_composite": sum(scores) / len(scores),
            "best_composite": max(scores),
        }

    def crowding_report(self) -> List[Dict]:
        """Generate crowding/similarity report for the pool."""
        report = []
        for i, entry in enumerate(self.entries):
            similar = []
            for j, other in enumerate(self.entries):
                if i == j:
                    continue
                sim = ast_similarity(entry.code, other.code)
                if sim > 0.5:
                    similar.append({
                        "id": other.trajectory_id,
                        "similarity": round(sim, 3),
                    })
            report.append({
                "id": entry.trajectory_id,
                "tier": entry.tier,
                "ic": round(entry.ic_mean, 4),
                "novelty": round(entry.novelty_score, 3),
                "similar_factors": sorted(similar, key=lambda x: -x["similarity"])[:5],
            })
        return report

    def export(self, path: Optional[str] = None) -> str:
        """Export the factor pool to JSON."""
        out_path = Path(path) if path else self.output_dir / "factor_pool.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        pool_data = {
            "summary": self.get_summary(),
            "factors": [
                {
                    "trajectory_id": e.trajectory_id,
                    "tier": e.tier,
                    "category": e.category,
                    "hypothesis": e.hypothesis_name,
                    "expression": e.expression,
                    "code": e.code,
                    "ic_mean": round(e.ic_mean, 4),
                    "rank_ic_mean": round(e.rank_ic_mean, 4),
                    "sharpe": round(e.sharpe, 2),
                    "calmar": round(e.calmar, 2),
                    "annual_return": round(e.annual_return, 4),
                    "max_drawdown": round(e.max_drawdown, 4),
                    "novelty_score": round(e.novelty_score, 3),
                    "composite_score": round(e.composite_score(), 2),
                    "generation_added": e.generation_added,
                }
                for e in sorted(self.entries, key=lambda e: -e.composite_score())
            ],
        }

        with open(out_path, "w") as f:
            json.dump(pool_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Factor pool exported to {out_path}")
        return str(out_path)
