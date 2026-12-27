#!/usr/bin/env bash
set -e

python realtime_and_backtest_hyperparameter_search_optuna_2027.py \
  --lookahead-bars 3 \
  --target-type exact \
  --optimize-target put_credit \
  --threshold-atr-14-pct -0.07740 \
  --atr-baseline-pct 0.01 \
  --optimize-atr-window \
  --atr-window-min 252 \
  --atr-window-max 2520 \
  --atr-window-step 63 \
  --one-euro-normalize log \
  --one-euro-log-scale 100 \
  --timeout 3600 \
  --n-trials 999999 \
  --density-target 0.25 \
  --alpha 1. \
  --n-split 5 \
  --train-ratio 0.95 \
  --validate-jit
