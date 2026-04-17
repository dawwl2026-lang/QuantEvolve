#!/bin/bash
# 串行验证: CSI500 Run2 → CSI500 Run3 → V4.1 CSI300
# 每个任务之间等待 60s 冷却
set -e

echo "=== [1/3] CSI500 Run2 ==="
python3 run_walkforward_v4.py --small --index 000905 --output output_wf_v4_csi500_run2
echo "CSI500 Run2 完成, 冷却 60s..."
sleep 60

echo "=== [2/3] CSI500 Run3 ==="
python3 run_walkforward_v4.py --small --index 000905 --output output_wf_v4_csi500_run3
echo "CSI500 Run3 完成, 冷却 60s..."
sleep 60

echo "=== [3/3] V4.1 CSI300 ==="
python3 run_walkforward_v4.py --small --index 000300 --output output_wf_v4.1_csi300
echo "V4.1 CSI300 完成"

echo ""
echo "=== 全部完成, 生成汇总 ==="
python3 wf_multi_run_report.py output_wf_v4_csi500 output_wf_v4_csi500_run2 output_wf_v4_csi500_run3
echo ""
python3 backtest_with_costs.py --dir output_wf_v4_csi500 output_wf_v4_csi500_run2 output_wf_v4_csi500_run3 output_wf_v4.1_csi300
