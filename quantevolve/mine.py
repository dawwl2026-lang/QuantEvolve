"""
QuantEvolve - Main mining pipeline (A-share edition).

4-stage pipeline:
  Stage 1: Diversified Planning → diverse hypotheses
  Stage 2: Factor Realization → executable factor code
  Stage 3: Trajectory Evolution → mutation + crossover
  Stage 4: Factor Pool Aggregation → quality-graded factor library
"""

import json
import time
from pathlib import Path

from loguru import logger

from quantevolve.config import Config
from quantevolve.data.data_manager import DataManager
from quantevolve.evaluation.backtester import Backtester
from quantevolve.evaluation.metrics import set_ann_factor
from quantevolve.evolution.evolver import Evolver
from quantevolve.llm.client import LLMClient
from quantevolve.planning.diversified_planner import DiversifiedPlanner
from quantevolve.pool.factor_pool import FactorPool


class QuantEvolveMiner:
    """Main orchestrator for the QuantEvolve A-share alpha mining pipeline."""

    def __init__(self, config: Config):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set annualization factor for A-shares (252 trading days)
        set_ann_factor(config.data.ann_factor)

        logger.info("Initializing QuantEvolve pipeline (A-share)...")

        self.llm = LLMClient(config.llm)
        logger.info(f"LLM: Claude CLI ({config.llm.model})")

        self.dm = DataManager(config.data)
        logger.info(f"Loading {config.data.index_code} universe from AKShare...")
        self.dm.load_universe()

        self.backtester = Backtester(self.dm)
        self.planner = DiversifiedPlanner(self.llm)
        self.evolver = Evolver(self.llm, self.backtester, config.evolution, config.output_dir)
        self.pool = FactorPool(config.evolution, config.output_dir)

        logger.info("Pipeline initialized.")

    def run(self, direction: str) -> str:
        """Run the full mining pipeline.

        Args:
            direction: Research direction in natural language.

        Returns:
            Path to the exported factor pool JSON.
        """
        start_time = time.time()
        n_stocks = len(self.dm.get_all_data())

        logger.info(f"\n{'='*60}")
        logger.info(f"QuantEvolve A-Share Alpha Mining")
        logger.info(f"研究方向: {direction}")
        logger.info(f"Universe: {self.config.data.index_code} ({n_stocks} stocks)")
        logger.info(f"Period: {self.config.data.start_date} → {self.config.data.end_date}")
        logger.info(f"Generations: {self.config.evolution.num_generations}")
        logger.info(f"{'='*60}\n")

        # ── Stage 1: Diversified Planning ──
        logger.info("╔══ STAGE 1: Diversified Planning ══╗")
        hypotheses = self.planner.generate_hypotheses(
            direction, self.config.evolution.num_initial_hypotheses
        )
        self._save_json("hypotheses.json", hypotheses)
        logger.info(f"Generated {len(hypotheses)} hypotheses\n")

        # ── Stage 2 + 3: Realization + Evolution ──
        logger.info("╔══ STAGE 2+3: Realization & Evolution ══╗")
        all_trajectories = self.evolver.run(hypotheses)
        logger.info(f"Evolution produced {len(all_trajectories)} valid trajectories\n")

        # ── Stage 4: Factor Pool Aggregation ──
        logger.info("╔══ STAGE 4: Factor Pool Aggregation ══╗")
        for traj in all_trajectories:
            self.pool.add_from_trajectory(traj, traj.generation)

        summary = self.pool.get_summary()
        logger.info(f"Factor pool: {summary['total']} factors")
        logger.info(f"Tier distribution: {summary.get('tiers', {})}")
        logger.info(f"Best IC: {summary.get('best_ic', 0):.4f}")

        pool_path = self.pool.export()
        self._save_json("crowding_report.json", self.pool.crowding_report())
        self._save_json("all_trajectories.json", [t.to_dict() for t in all_trajectories])

        elapsed = time.time() - start_time
        logger.info(f"\n{'='*60}")
        logger.info(f"Mining complete in {elapsed/60:.1f} minutes")
        logger.info(f"Factor pool: {pool_path}")
        logger.info(f"Total factors: {summary['total']}")
        logger.info(f"{'='*60}")

        return pool_path

    def _save_json(self, name: str, data):
        path = self.output_dir / name
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
