"""CLI entry point: python3 -m quantevolve"""

import argparse
import os
import shutil
import sys

from loguru import logger

from quantevolve.config import Config
from quantevolve.mine import QuantEvolveMiner


def main():
    parser = argparse.ArgumentParser(
        description="QuantEvolve - A股 Alpha因子进化挖掘 (powered by Claude CLI)"
    )
    parser.add_argument(
        "--direction", "-d",
        type=str,
        default="A股量价因子挖掘：动量、反转、波动率、流动性、微观结构等多维度alpha因子",
        help="研究方向（自然语言）",
    )
    parser.add_argument("--generations", "-g", type=int, default=15, help="进化代数")
    parser.add_argument("--population", type=int, default=20, help="每代种群大小")
    parser.add_argument("--hypotheses", "-n", type=int, default=10, help="初始假设数量")
    parser.add_argument("--index", type=str, default="000300",
                        help="指数代码: 000300(沪深300), 000905(中证500), 000852(中证1000)")
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="Claude model: sonnet (default), opus, haiku")
    parser.add_argument("--output", "-o", type=str, default="output", help="输出目录")
    parser.add_argument("--start-date", type=str, default="2020-01-01", help="数据起始日期")
    parser.add_argument("--end-date", type=str, default="2026-04-01", help="数据结束日期")
    parser.add_argument("--refresh-data", action="store_true", help="强制刷新缓存数据")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志")

    args = parser.parse_args()

    # Logging
    os.makedirs(args.output, exist_ok=True)
    logger.remove()
    level = "DEBUG" if args.verbose else "INFO"
    logger.add(sys.stderr, level=level, format="{time:HH:mm:ss} | {level:<7} | {message}")
    logger.add(f"{args.output}/quantevolve.log", level="DEBUG", rotation="10 MB")

    # Config
    config = Config()
    config.output_dir = args.output
    config.data.index_code = args.index
    config.data.start_date = args.start_date
    config.data.end_date = args.end_date
    config.evolution.num_generations = args.generations
    config.evolution.population_size = args.population
    config.evolution.num_initial_hypotheses = args.hypotheses

    if args.model:
        config.llm.model = args.model

    # Validate claude CLI
    if not shutil.which(config.llm.claude_cli):
        logger.error(f"Claude CLI not found: {config.llm.claude_cli}")
        sys.exit(1)

    logger.info(f"Claude CLI: {config.llm.claude_cli} (model: {config.llm.model})")
    logger.info(f"Index: {args.index} | Period: {args.start_date} → {args.end_date}")

    # Run
    miner = QuantEvolveMiner(config)
    pool_path = miner.run(args.direction)
    print(f"\n因子池已导出: {pool_path}")


if __name__ == "__main__":
    main()
