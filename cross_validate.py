#!/usr/bin/env python3
"""
数据源交叉验证: BaoStock vs AkShare

验证维度:
1. 复权价一致性 (OHLCV)
2. 成交量/额一致性
3. 换手率口径对齐
4. 停牌处理差异
5. 成分股名单一致性

用法:
    python3 cross_validate.py                       # 默认: 沪深300, 抽样20只
    python3 cross_validate.py --n 50                # 抽样50只
    python3 cross_validate.py --index 000905        # 中证500
    python3 cross_validate.py --full                # 全量验证
    python3 cross_validate.py --tushare             # 启用 Tushare 仲裁
                                                     (需 TUSHARE_TOKEN 环境变量)
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from quantevolve.data.ashare_client import AShareClient
from quantevolve.data.akshare_client import AkShareClient

try:
    from quantevolve.data.tushare_client import TushareClient
    TUSHARE_AVAILABLE = True
except ImportError:
    TUSHARE_AVAILABLE = False


# ─── Configuration ──────────────────────────────────────────────────────────

DEFAULT_START = "2020-01-01"
DEFAULT_END = "2025-12-31"
DEFAULT_ADJUST = "qfq"
PRICE_TOL = 0.02       # 复权价容差: 0.02 元
PRICE_PCT_TOL = 0.005  # 复权价百分比容差: 0.5%
VOLUME_PCT_TOL = 0.02  # 成交量百分比容差: 2%
TURNOVER_ABS_TOL = 0.5 # 换手率绝对容差: 0.5%


# ─── Result structures ──────────────────────────────────────────────────────

@dataclass
class StockCompareResult:
    symbol: str
    bao_rows: int
    ak_rows: int
    matched_rows: int
    # Price consistency (close)
    close_mean_diff: float       # 平均绝对差
    close_max_diff: float        # 最大绝对差
    close_pct_match: float       # 容差内一致率 (%)
    # OHLC consistency
    ohlc_pct_match: float        # 4价均在容差内的比率 (%)
    # Volume
    volume_pct_match: float
    # Amount
    amount_pct_match: float
    # Turnover
    turnover_available: bool
    turnover_corr: float         # 相关系数
    turnover_mean_diff: float
    # Anomalies
    bao_only_dates: int          # BaoStock有但AkShare没有的日期数
    ak_only_dates: int           # AkShare有但BaoStock没有的日期数
    anomaly_notes: List[str]


def compare_stock(
    symbol: str,
    bao_client: AShareClient,
    ak_client: AkShareClient,
    start_date: str,
    end_date: str,
    adjust: str,
) -> StockCompareResult:
    """Compare a single stock's data between BaoStock and AkShare."""

    notes = []

    # Fetch from both sources
    try:
        bao_df = bao_client.get_daily(symbol, start_date, end_date, adjust)
    except Exception as e:
        logger.warning(f"{symbol}: BaoStock fetch failed - {e}")
        bao_df = pd.DataFrame()

    try:
        ak_df = ak_client.get_daily(symbol, start_date, end_date, adjust)
    except Exception as e:
        logger.warning(f"{symbol}: AkShare fetch failed - {e}")
        ak_df = pd.DataFrame()

    bao_rows = len(bao_df)
    ak_rows = len(ak_df)

    if bao_df.empty or ak_df.empty:
        notes.append(f"MISSING: bao={bao_rows}, ak={ak_rows}")
        return StockCompareResult(
            symbol=symbol, bao_rows=bao_rows, ak_rows=ak_rows,
            matched_rows=0, close_mean_diff=np.nan, close_max_diff=np.nan,
            close_pct_match=0, ohlc_pct_match=0, volume_pct_match=0,
            amount_pct_match=0, turnover_available=False,
            turnover_corr=np.nan, turnover_mean_diff=np.nan,
            bao_only_dates=bao_rows, ak_only_dates=ak_rows,
            anomaly_notes=notes,
        )

    # Align on common dates
    common_idx = bao_df.index.intersection(ak_df.index)
    matched_rows = len(common_idx)
    bao_only = len(bao_df.index.difference(ak_df.index))
    ak_only = len(ak_df.index.difference(bao_df.index))

    if bao_only > 5:
        notes.append(f"BaoStock多{bao_only}天(停牌处理差异?)")
    if ak_only > 5:
        notes.append(f"AkShare多{ak_only}天(停牌处理差异?)")

    if matched_rows == 0:
        notes.append("NO_OVERLAP: 日期无交集")
        return StockCompareResult(
            symbol=symbol, bao_rows=bao_rows, ak_rows=ak_rows,
            matched_rows=0, close_mean_diff=np.nan, close_max_diff=np.nan,
            close_pct_match=0, ohlc_pct_match=0, volume_pct_match=0,
            amount_pct_match=0, turnover_available=False,
            turnover_corr=np.nan, turnover_mean_diff=np.nan,
            bao_only_dates=bao_only, ak_only_dates=ak_only,
            anomaly_notes=notes,
        )

    b = bao_df.loc[common_idx]
    a = ak_df.loc[common_idx]

    # ── 1. Close price consistency ──
    close_diff = (b["close"] - a["close"]).abs()
    close_mean_diff = close_diff.mean()
    close_max_diff = close_diff.max()
    close_pct = close_diff / a["close"].replace(0, np.nan)
    close_pct_match = (close_pct <= PRICE_PCT_TOL).mean() * 100

    if close_pct_match < 95:
        # Find worst dates
        worst_dates = close_diff.nlargest(3).index.strftime("%Y-%m-%d").tolist()
        notes.append(f"收盘价偏差>0.5%的天数较多, 最差日期: {worst_dates}")

    # ── 2. OHLC consistency ──
    ohlc_match_count = 0
    for col in ["open", "high", "low", "close"]:
        if col in b.columns and col in a.columns:
            diff_pct = ((b[col] - a[col]).abs() / a[col].replace(0, np.nan))
            ohlc_match_count += (diff_pct <= PRICE_PCT_TOL).sum()
    ohlc_total = matched_rows * 4
    ohlc_pct_match = (ohlc_match_count / ohlc_total * 100) if ohlc_total > 0 else 0

    # ── 3. Volume consistency ──
    if "volume" in b.columns and "volume" in a.columns:
        # AkShare volume is in 手(100股), BaoStock might be in 股
        bao_vol = b["volume"]
        ak_vol = a["volume"]

        # Auto-detect unit: if one is ~100x the other, adjust
        ratio = (bao_vol / ak_vol.replace(0, np.nan)).median()
        if 80 < ratio < 120:
            notes.append(f"成交量单位差异: BaoStock/AkShare 中位比={ratio:.1f}, BaoStock可能为股, AkShare为手")
            ak_vol = ak_vol * 100  # Convert 手 to 股

        vol_diff_pct = ((bao_vol - ak_vol).abs() / ak_vol.replace(0, np.nan))
        volume_pct_match = (vol_diff_pct <= VOLUME_PCT_TOL).mean() * 100
    else:
        volume_pct_match = 0
        notes.append("缺少volume列")

    # ── 4. Amount consistency ──
    if "amount" in b.columns and "amount" in a.columns:
        bao_amt = b["amount"]
        ak_amt = a["amount"]

        # Auto-detect unit
        amt_ratio = (bao_amt / ak_amt.replace(0, np.nan)).median()
        if not (0.8 < amt_ratio < 1.2):
            notes.append(f"成交额单位差异: 中位比={amt_ratio:.4f}")

        amt_diff_pct = ((bao_amt - ak_amt).abs() / ak_amt.replace(0, np.nan))
        amount_pct_match = (amt_diff_pct <= VOLUME_PCT_TOL).mean() * 100
    else:
        amount_pct_match = 0
        notes.append("缺少amount列")

    # ── 5. Turnover consistency ──
    turnover_available = "turnover" in b.columns and "turnover" in a.columns
    turnover_corr = np.nan
    turnover_mean_diff = np.nan

    if turnover_available:
        bao_turn = b["turnover"]
        ak_turn = a["turnover"]

        # Both should be percentage values
        valid = bao_turn.notna() & ak_turn.notna() & (ak_turn > 0)
        if valid.sum() > 10:
            turnover_corr = bao_turn[valid].corr(ak_turn[valid])
            turnover_mean_diff = (bao_turn[valid] - ak_turn[valid]).abs().mean()

            if turnover_corr < 0.95:
                notes.append(f"换手率相关系数偏低: {turnover_corr:.4f}")
    else:
        notes.append("换手率: 某源缺失该字段")

    return StockCompareResult(
        symbol=symbol,
        bao_rows=bao_rows,
        ak_rows=ak_rows,
        matched_rows=matched_rows,
        close_mean_diff=close_mean_diff,
        close_max_diff=close_max_diff,
        close_pct_match=close_pct_match,
        ohlc_pct_match=ohlc_pct_match,
        volume_pct_match=volume_pct_match,
        amount_pct_match=amount_pct_match,
        turnover_available=turnover_available,
        turnover_corr=turnover_corr,
        turnover_mean_diff=turnover_mean_diff,
        bao_only_dates=bao_only,
        ak_only_dates=ak_only,
        anomaly_notes=notes,
    )


def arbitrate_with_tushare(
    symbol: str,
    bao_client: AShareClient,
    ak_client: AkShareClient,
    ts_client,
    start_date: str,
    end_date: str,
    adjust: str,
) -> dict:
    """三源仲裁: 当 BaoStock 与 AkShare 在某些日期存在分歧时, 用 Tushare 判定谁对.

    Returns:
        dict with keys: bao_correct_pct, ak_correct_pct, both_match_pct,
        none_match_pct, sample_dates (worst dates), notes
    """
    bao_df = bao_client.get_daily(symbol, start_date, end_date, adjust)
    ak_df = ak_client.get_daily(symbol, start_date, end_date, adjust)
    ts_df = ts_client.get_daily(symbol, start_date, end_date, adjust)

    if bao_df.empty or ak_df.empty or ts_df.empty:
        return {
            "status": "missing",
            "bao_correct_pct": np.nan,
            "ak_correct_pct": np.nan,
            "notes": [f"missing: bao={len(bao_df)}, ak={len(ak_df)}, ts={len(ts_df)}"],
        }

    # 三源对齐到共同日期
    common = bao_df.index.intersection(ak_df.index).intersection(ts_df.index)
    if len(common) == 0:
        return {"status": "no_overlap", "notes": ["三源日期无交集"]}

    b = bao_df.loc[common, "close"]
    a = ak_df.loc[common, "close"]
    t = ts_df.loc[common, "close"]

    # 以 Tushare 为基准, 计算 BaoStock / AkShare 的偏离
    bao_diff = (b - t).abs() / t.replace(0, np.nan)
    ak_diff = (a - t).abs() / t.replace(0, np.nan)

    # 0.5% 容差内视为一致
    tol = 0.005
    bao_correct = (bao_diff <= tol).mean() * 100
    ak_correct = (ak_diff <= tol).mean() * 100

    # BaoStock 与 AkShare 自身的分歧度
    ba_diff = (b - a).abs() / a.replace(0, np.nan)
    disagree_dates = ba_diff[ba_diff > tol].index

    # 在分歧日上, 谁更接近 Tushare?
    bao_wins = 0
    ak_wins = 0
    both_off = 0
    sample = []

    for d in disagree_dates:
        bd = abs(b.loc[d] - t.loc[d])
        ad = abs(a.loc[d] - t.loc[d])
        if bd < ad and bd / t.loc[d] <= tol:
            bao_wins += 1
        elif ad < bd and ad / t.loc[d] <= tol:
            ak_wins += 1
        else:
            both_off += 1
        if len(sample) < 5:
            sample.append({
                "date": d.strftime("%Y-%m-%d"),
                "bao": float(b.loc[d]),
                "ak": float(a.loc[d]),
                "ts": float(t.loc[d]),
            })

    return {
        "status": "ok",
        "n_common": len(common),
        "n_disagree": len(disagree_dates),
        "bao_correct_pct": bao_correct,
        "ak_correct_pct": ak_correct,
        "bao_wins_in_disagree": bao_wins,
        "ak_wins_in_disagree": ak_wins,
        "both_off_in_disagree": both_off,
        "sample_disagreements": sample,
    }


def compare_constituents(
    bao_client: AShareClient,
    ak_client: AkShareClient,
    index_code: str,
) -> Tuple[List[str], List[str], List[str]]:
    """Compare index constituent lists between sources.

    Returns: (common, bao_only, ak_only)
    """
    bao_cons = set(bao_client.get_index_constituents(index_code))
    ak_cons = set(ak_client.get_index_constituents(index_code))

    common = sorted(bao_cons & ak_cons)
    bao_only = sorted(bao_cons - ak_cons)
    ak_only = sorted(ak_cons - bao_cons)

    return common, bao_only, ak_only


def print_report(
    results: List[StockCompareResult],
    cons_common: List[str],
    cons_bao_only: List[str],
    cons_ak_only: List[str],
    index_code: str,
):
    """Print a summary report."""

    print("\n" + "=" * 80)
    print(f"  数据源交叉验证报告: BaoStock vs AkShare  (指数: {index_code})")
    print("=" * 80)

    # ── Constituent comparison ──
    print(f"\n{'─' * 40}")
    print("1. 成分股名单对比")
    print(f"{'─' * 40}")
    print(f"  共同成分股: {len(cons_common)}")
    print(f"  仅BaoStock: {len(cons_bao_only)}  {cons_bao_only[:10]}")
    print(f"  仅AkShare:  {len(cons_ak_only)}  {cons_ak_only[:10]}")
    overlap = len(cons_common) / max(len(cons_common) + len(cons_bao_only) + len(cons_ak_only), 1) * 100
    print(f"  重合率: {overlap:.1f}%")

    # ── Per-stock summary ──
    valid = [r for r in results if r.matched_rows > 0]
    failed = [r for r in results if r.matched_rows == 0]

    if not valid:
        print("\n  [!] 没有成功比对的股票数据")
        return

    print(f"\n{'─' * 40}")
    print(f"2. 行情数据对比 (成功 {len(valid)} / 失败 {len(failed)})")
    print(f"{'─' * 40}")

    # Summary stats
    close_matches = [r.close_pct_match for r in valid]
    ohlc_matches = [r.ohlc_pct_match for r in valid]
    vol_matches = [r.volume_pct_match for r in valid]
    amt_matches = [r.amount_pct_match for r in valid]
    turn_corrs = [r.turnover_corr for r in valid if not np.isnan(r.turnover_corr)]

    def _stat(values, name):
        arr = np.array(values)
        return f"  {name:20s}  均值={arr.mean():.1f}%  中位={np.median(arr):.1f}%  最差={arr.min():.1f}%"

    print(_stat(close_matches, "收盘价一致率"))
    print(_stat(ohlc_matches, "OHLC一致率"))
    print(_stat(vol_matches, "成交量一致率"))
    print(_stat(amt_matches, "成交额一致率"))

    if turn_corrs:
        tc = np.array(turn_corrs)
        print(f"  {'换手率相关系数':20s}  均值={tc.mean():.4f}  中位={np.median(tc):.4f}  最差={tc.min():.4f}")

    # ── Date mismatch ──
    total_bao_only = sum(r.bao_only_dates for r in valid)
    total_ak_only = sum(r.ak_only_dates for r in valid)
    total_matched = sum(r.matched_rows for r in valid)
    print(f"\n  日期匹配: 共{total_matched}行重合, BaoStock多{total_bao_only}行, AkShare多{total_ak_only}行")

    # ── Problem stocks ──
    problems = [r for r in valid if r.close_pct_match < 95]
    if problems:
        print(f"\n{'─' * 40}")
        print(f"3. 异常股票 (收盘价一致率<95%, 共{len(problems)}只)")
        print(f"{'─' * 40}")
        for r in sorted(problems, key=lambda x: x.close_pct_match):
            print(f"  {r.symbol}  close={r.close_pct_match:.1f}%  max_diff={r.close_max_diff:.4f}  "
                  f"rows: bao={r.bao_rows} ak={r.ak_rows}")
            for note in r.anomaly_notes:
                print(f"    -> {note}")

    # ── Detailed notes ──
    all_notes = [(r.symbol, n) for r in valid for n in r.anomaly_notes]
    if all_notes:
        print(f"\n{'─' * 40}")
        print(f"4. 详细异常记录 (共{len(all_notes)}条)")
        print(f"{'─' * 40}")
        for sym, note in all_notes[:30]:
            print(f"  [{sym}] {note}")
        if len(all_notes) > 30:
            print(f"  ... 省略 {len(all_notes) - 30} 条")

    # ── Conclusion ──
    avg_close = np.mean(close_matches)
    print(f"\n{'─' * 40}")
    print("5. 结论")
    print(f"{'─' * 40}")
    if avg_close >= 99:
        print("  [OK] 两源数据高度一致 (>99%), BaoStock可继续作为主力数据源")
    elif avg_close >= 95:
        print("  [WARN] 两源数据基本一致 (95-99%), 存在少量偏差, 建议检查除权除息日处理")
    else:
        print("  [ALERT] 两源数据存在显著偏差 (<95%), 建议切换到AkShare或深入排查")

    print()


def main():
    parser = argparse.ArgumentParser(description="BaoStock vs AkShare 数据交叉验证")
    parser.add_argument("--index", default="000300", help="指数代码 (default: 000300)")
    parser.add_argument("--n", type=int, default=20, help="抽样股票数 (default: 20)")
    parser.add_argument("--full", action="store_true", help="全量验证")
    parser.add_argument("--start", default=DEFAULT_START, help="起始日期")
    parser.add_argument("--end", default=DEFAULT_END, help="结束日期")
    parser.add_argument("--adjust", default=DEFAULT_ADJUST, help="复权方式")
    parser.add_argument("--stocks", nargs="*", help="指定股票代码列表")
    parser.add_argument("--tushare", action="store_true",
                        help="启用 Tushare 仲裁 (需 TUSHARE_TOKEN 环境变量)")
    parser.add_argument("--token", help="Tushare token (优先级高于环境变量)")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level:7s} | {message}")

    print(f"初始化数据客户端...")
    bao = AShareClient(min_interval=0.2)
    ak = AkShareClient(min_interval=2.0, max_retries=3)

    ts_client = None
    if args.tushare:
        if not TUSHARE_AVAILABLE:
            print("[!] Tushare 模块未安装. 运行: pip3 install tushare")
            sys.exit(1)
        try:
            ts_client = TushareClient(token=args.token, min_interval=0.3)
            print("Tushare 仲裁源已启用")
        except ValueError as e:
            print(f"[!] Tushare 初始化失败: {e}")
            sys.exit(1)

    # ── 1. Compare constituents ──
    print(f"对比成分股名单 ({args.index})...")
    cons_common, cons_bao_only, cons_ak_only = compare_constituents(bao, ak, args.index)

    # ── 2. Select stocks to compare ──
    if args.stocks:
        sample = args.stocks
    elif args.full:
        sample = cons_common
    else:
        # Stratified sample: pick from common constituents
        np.random.seed(42)
        n = min(args.n, len(cons_common))
        sample = list(np.random.choice(cons_common, n, replace=False))
        # Always include a few key stocks for sanity check
        key_stocks = ["600519", "000858", "601318", "000001", "600036"]
        for s in key_stocks:
            if s in cons_common and s not in sample:
                sample.append(s)

    print(f"将对比 {len(sample)} 只股票的行情数据...")

    # ── 3. Compare each stock ──
    results = []
    for i, symbol in enumerate(sample):
        print(f"  [{i+1}/{len(sample)}] {symbol} ...", end=" ", flush=True)
        result = compare_stock(symbol, bao, ak, args.start, args.end, args.adjust)
        results.append(result)
        status = f"close={result.close_pct_match:.1f}%" if result.matched_rows > 0 else "NO_DATA"
        print(status)

    # ── 4. Cleanup ──
    try:
        bao.logout()
    except Exception:
        pass

    # ── 5. Report ──
    print_report(results, cons_common, cons_bao_only, cons_ak_only, args.index)

    # ── 5b. Tushare 仲裁: 对异常股票做三源对比 ──
    if ts_client is not None:
        problems = [r for r in results if r.matched_rows > 0 and r.close_pct_match < 99]
        if not problems:
            print("\n[Tushare 仲裁] 所有股票 BaoStock vs AkShare 一致率均 ≥99%, 无需仲裁")
        else:
            print(f"\n{'═' * 60}")
            print(f"  Tushare 仲裁报告 (对 {len(problems)} 只异常股票)")
            print(f"{'═' * 60}")

            arbit_rows = []
            for r in problems:
                print(f"\n仲裁 {r.symbol} (BaoStock vs AkShare 一致率 {r.close_pct_match:.1f}%)...")
                result = arbitrate_with_tushare(
                    r.symbol, bao, ak, ts_client,
                    args.start, args.end, args.adjust,
                )
                if result.get("status") != "ok":
                    print(f"  [!] {result.get('status')}: {result.get('notes', [])}")
                    continue

                bao_pct = result["bao_correct_pct"]
                ak_pct = result["ak_correct_pct"]
                n_dis = result["n_disagree"]
                bw = result["bao_wins_in_disagree"]
                aw = result["ak_wins_in_disagree"]
                bo = result["both_off_in_disagree"]

                print(f"  以 Tushare 为基准:")
                print(f"    BaoStock 正确率: {bao_pct:.1f}%")
                print(f"    AkShare  正确率: {ak_pct:.1f}%")
                print(f"  分歧 {n_dis} 天中: BaoStock胜={bw}, AkShare胜={aw}, 双方均偏离={bo}")
                if result.get("sample_disagreements"):
                    print(f"  样本分歧日:")
                    for s in result["sample_disagreements"][:3]:
                        winner = "bao" if abs(s["bao"]-s["ts"]) < abs(s["ak"]-s["ts"]) else "ak"
                        print(f"    {s['date']}: bao={s['bao']:.2f}, ak={s['ak']:.2f}, ts={s['ts']:.2f} [{winner}更近]")

                arbit_rows.append({
                    "symbol": r.symbol,
                    "bao_correct_pct": bao_pct,
                    "ak_correct_pct": ak_pct,
                    "n_disagree": n_dis,
                    "bao_wins": bw,
                    "ak_wins": aw,
                    "both_off": bo,
                })

            # 仲裁汇总
            if arbit_rows:
                total_bw = sum(r["bao_wins"] for r in arbit_rows)
                total_aw = sum(r["ak_wins"] for r in arbit_rows)
                total_bo = sum(r["both_off"] for r in arbit_rows)
                avg_bao = np.mean([r["bao_correct_pct"] for r in arbit_rows])
                avg_ak = np.mean([r["ak_correct_pct"] for r in arbit_rows])

                print(f"\n{'─' * 40}")
                print("仲裁汇总")
                print(f"{'─' * 40}")
                print(f"  平均正确率: BaoStock={avg_bao:.1f}%, AkShare={avg_ak:.1f}%")
                print(f"  分歧日总和: BaoStock胜={total_bw}, AkShare胜={total_aw}, 均偏离={total_bo}")

                if avg_bao > avg_ak + 5:
                    print("  [结论] BaoStock 更接近 Tushare 基准")
                elif avg_ak > avg_bao + 5:
                    print("  [结论] AkShare 更接近 Tushare 基准")
                else:
                    print("  [结论] 两源精度相当, 偏差源自复权因子细节差异")

                pd.DataFrame(arbit_rows).to_csv(
                    "output/arbitration_detail.csv", index=False
                )
                print(f"  仲裁详情已保存: output/arbitration_detail.csv")

    # ── 6. Save detailed results ──
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    rows = []
    for r in results:
        rows.append({
            "symbol": r.symbol,
            "bao_rows": r.bao_rows,
            "ak_rows": r.ak_rows,
            "matched_rows": r.matched_rows,
            "close_mean_diff": r.close_mean_diff,
            "close_max_diff": r.close_max_diff,
            "close_pct_match": r.close_pct_match,
            "ohlc_pct_match": r.ohlc_pct_match,
            "volume_pct_match": r.volume_pct_match,
            "amount_pct_match": r.amount_pct_match,
            "turnover_corr": r.turnover_corr,
            "turnover_mean_diff": r.turnover_mean_diff,
            "bao_only_dates": r.bao_only_dates,
            "ak_only_dates": r.ak_only_dates,
            "notes": "; ".join(r.anomaly_notes),
        })
    detail_df = pd.DataFrame(rows)
    detail_path = output_dir / "cross_validation_detail.csv"
    detail_df.to_csv(detail_path, index=False)
    print(f"详细结果已保存: {detail_path}")


if __name__ == "__main__":
    main()
