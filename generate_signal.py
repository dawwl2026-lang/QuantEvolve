#!/usr/bin/env python3
"""
每日调仓信号生成

读取 V4 WalkForward 因子库, 获取最新数据, 输出持仓权重.

用法:
    python3 generate_signal.py                              # 默认: 最近一次 WF V4 结果
    python3 generate_signal.py --library output_wf_v4/factor_library.json
    python3 generate_signal.py --top 50 --index 000905      # 中证500, Top50
    python3 generate_signal.py --long-short                  # 多空组合
    python3 generate_signal.py --export signals.csv          # 导出CSV
"""
import argparse
import os
import sys
from pathlib import Path

for v in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"]:
    os.environ.pop(v, None)

import warnings
warnings.filterwarnings("ignore")

from loguru import logger


def find_latest_library() -> str:
    """Find the most recent factor_library.json."""
    candidates = sorted(
        Path(".").glob("output_wf*/factor_library.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return str(candidates[0])
    raise FileNotFoundError(
        "未找到 factor_library.json. 请先运行 run_walkforward_v4.py"
    )


def main():
    parser = argparse.ArgumentParser(description="QuantEvolve V4 调仓信号")
    parser.add_argument("--library", help="factor_library.json 路径")
    parser.add_argument("--index", default="000300", help="指数代码 (default: 000300)")
    parser.add_argument("--top", type=int, default=30, help="持仓股票数 (default: 30)")
    parser.add_argument("--long-short", action="store_true", help="多空组合")
    parser.add_argument("--no-fundamental", action="store_true", help="禁用基本面字段")
    parser.add_argument("--export", help="导出 CSV 路径")
    parser.add_argument("-q", "--quiet", action="store_true", help="简洁输出")
    args = parser.parse_args()

    if args.quiet:
        logger.remove()
        logger.add(sys.stderr, level="WARNING")
    else:
        logger.remove()
        logger.add(sys.stderr, level="INFO",
                   format="{time:HH:mm:ss} | {level:<7} | {message}")

    # Find factor library
    if args.library:
        lib_path = args.library
    else:
        try:
            lib_path = find_latest_library()
            logger.info(f"使用因子库: {lib_path}")
        except FileNotFoundError as e:
            print(f"[!] {e}")
            sys.exit(1)

    from quantevolve.signal import SignalGenerator

    sg = SignalGenerator(
        factor_library_path=lib_path,
        index_code=args.index,
        enable_fundamental=not args.no_fundamental,
        top_n=args.top,
        long_only=not args.long_short,
    )

    weights = sg.generate()

    if not weights:
        print("[!] 无法生成信号. 请检查数据和因子库.")
        sys.exit(1)

    sg.print_report(weights)

    if args.export:
        sg.to_csv(weights, args.export)


if __name__ == "__main__":
    main()
