"""
Stage 3: Trajectory Self-Evolution

The main evolution loop that orchestrates:
  1. Original phase: generate initial trajectories from hypotheses
  2. Mutation phase: targeted fix of weakest steps
  3. Crossover phase: recombine best segments from top performers

Cycles through generations, maintaining a population of trajectories
and selecting the best for the factor pool.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

from quantevolve.config import EvolutionConfig
from quantevolve.evaluation.backtester import Backtester
from quantevolve.evaluation.metrics import compute_step_rewards
from quantevolve.evolution.crossover import CrossoverOperator
from quantevolve.evolution.mutation import MutationOperator
from quantevolve.evolution.trajectory import Trajectory
from quantevolve.llm.client import LLMClient
from quantevolve.realization.factor_realizer import FactorRealizer
from quantevolve.realization.operator_library import compute_ast_depth


class Evolver:
    """Orchestrates trajectory-level evolution."""

    def __init__(
        self,
        llm: LLMClient,
        backtester: Backtester,
        config: EvolutionConfig,
        output_dir: str = "output",
    ):
        self.llm = llm
        self.backtester = backtester
        self.config = config
        self.output_dir = Path(output_dir)

        self.realizer = FactorRealizer(llm, config.max_ast_depth)
        self.mutator = MutationOperator(llm)
        self.crossover = CrossoverOperator(llm)

        self.population: List[Trajectory] = []
        self.all_trajectories: List[Trajectory] = []
        self._traj_counter = 0

    def _next_id(self) -> str:
        self._traj_counter += 1
        return f"T{self._traj_counter:04d}"

    def create_initial_trajectories(self, hypotheses: List[Dict]) -> List[Trajectory]:
        """Phase 1 (Original): Convert hypotheses to evaluated trajectories."""
        logger.info(f"=== ORIGINAL PHASE: Creating {len(hypotheses)} initial trajectories ===")

        trajectories = []
        factors = self.realizer.realize_batch(hypotheses)

        for factor_dict in factors:
            traj = Trajectory(
                id=self._next_id(),
                generation=0,
                origin="original",
                hypothesis=factor_dict["hypothesis"],
                expression=factor_dict["expression"],
                rationale=factor_dict["rationale"],
                code=factor_dict["code"],
                ast_depth=factor_dict["ast_depth"],
            )

            self._evaluate_trajectory(traj)
            trajectories.append(traj)
            self.all_trajectories.append(traj)

        self.population = trajectories
        valid = [t for t in trajectories if t.is_valid]
        logger.info(f"Initial population: {len(valid)}/{len(trajectories)} valid, "
                     f"best score: {max((t.overall_score for t in valid), default=0):.2f}")
        return trajectories

    def evolve_generation(self, generation: int) -> List[Trajectory]:
        """Run one generation of evolution (mutation + crossover)."""
        logger.info(f"\n{'='*60}")
        logger.info(f"=== GENERATION {generation} ===")
        logger.info(f"{'='*60}")

        new_trajectories = []

        # ── Mutation Phase ──
        n_mutations = int(self.config.population_size * self.config.mutation_rate)
        logger.info(f"--- Mutation phase: {n_mutations} mutations ---")

        # Select candidates: top performers + some random
        valid = [t for t in self.population if t.is_valid]
        if valid:
            valid.sort(key=lambda t: t.overall_score, reverse=True)
            mutation_candidates = valid[:max(1, len(valid) // 2)]
            # Add some random diversity
            remaining = [t for t in valid if t not in mutation_candidates]
            if remaining:
                mutation_candidates.extend(random.sample(
                    remaining, min(len(remaining), n_mutations // 3)
                ))

            for i in range(min(n_mutations, len(mutation_candidates))):
                parent = mutation_candidates[i % len(mutation_candidates)]
                child = self.mutator.mutate(parent, generation)
                if child:
                    child.id = self._next_id()
                    # If mutation was at hypothesis level, need to re-realize
                    if not child.code and child.hypothesis:
                        realized = self.realizer.realize(child.hypothesis)
                        if realized:
                            child.expression = realized["expression"]
                            child.code = realized["code"]
                            child.ast_depth = realized["ast_depth"]

                    if child.code:
                        self._evaluate_trajectory(child)
                        new_trajectories.append(child)
                        self.all_trajectories.append(child)

        # ── Crossover Phase ──
        n_crossovers = int(self.config.population_size * self.config.crossover_rate)
        logger.info(f"--- Crossover phase: {n_crossovers} crossovers ---")

        pairs = self.crossover.select_parents(self.population, n_crossovers)
        for parent_a, parent_b in pairs:
            child = self.crossover.crossover(parent_a, parent_b, generation)
            if child:
                child.id = self._next_id()
                if child.code:
                    child.ast_depth = compute_ast_depth(child.code)
                    self._evaluate_trajectory(child)
                    new_trajectories.append(child)
                    self.all_trajectories.append(child)

        # ── Selection ──
        self.population.extend(new_trajectories)
        self._select_population()

        valid = [t for t in self.population if t.is_valid]
        logger.info(f"Generation {generation} complete: "
                     f"{len(new_trajectories)} new, {len(valid)} valid in population, "
                     f"best={max((t.overall_score for t in valid), default=0):.2f}")

        # Save checkpoint
        self._save_checkpoint(generation)

        return new_trajectories

    def run(self, hypotheses: List[Dict]) -> List[Trajectory]:
        """Run full evolution from initial hypotheses."""
        self.create_initial_trajectories(hypotheses)

        for gen in range(1, self.config.num_generations + 1):
            self.evolve_generation(gen)

        # Final sort
        valid = [t for t in self.all_trajectories if t.is_valid]
        valid.sort(key=lambda t: t.overall_score, reverse=True)
        logger.info(f"\nEvolution complete: {len(valid)} valid trajectories across "
                     f"{self.config.num_generations} generations")
        return valid

    def _evaluate_trajectory(self, traj: Trajectory):
        """Execute and evaluate a trajectory's factor code."""
        result = self.backtester.full_evaluate(traj.code)
        if result is None:
            traj.is_valid = False
            logger.debug(f"Trajectory {traj.id} failed evaluation")
            return

        traj.train_metrics = result["train"]
        traj.test_metrics = result.get("test", {})
        traj.step_rewards = compute_step_rewards(result["train"])
        traj.is_valid = True

        logger.info(f"  {traj.id} [{traj.origin}]: IC={result['train'].get('ic_mean', 0):.4f}, "
                     f"Sharpe={result['train'].get('sharpe', 0):.2f}, "
                     f"Score={traj.overall_score:.2f}, Weakest={traj.weakest_step}")

    def _select_population(self):
        """Select top individuals + elites for next generation."""
        # Separate valid and invalid
        valid = [t for t in self.population if t.is_valid]
        valid.sort(key=lambda t: t.overall_score, reverse=True)

        # Keep elite + top performers up to population size
        max_pop = self.config.population_size
        if len(valid) > max_pop:
            # Always keep elites
            elites = valid[:self.config.elite_keep]
            rest = valid[self.config.elite_keep:]
            # Tournament selection for remaining slots
            selected = random.sample(rest, min(len(rest), max_pop - self.config.elite_keep))
            self.population = elites + selected
        else:
            self.population = valid

    def _save_checkpoint(self, generation: int):
        """Save current state to disk."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "generation": generation,
            "population": [t.to_dict() for t in self.population],
            "all_trajectories_count": len(self.all_trajectories),
            "valid_count": sum(1 for t in self.all_trajectories if t.is_valid),
        }
        path = self.output_dir / f"checkpoint_gen{generation:03d}.json"
        with open(path, "w") as f:
            json.dump(checkpoint, f, indent=2, ensure_ascii=False, default=str)
        logger.debug(f"Checkpoint saved: {path}")
