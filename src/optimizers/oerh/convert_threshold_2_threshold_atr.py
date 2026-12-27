from fetchers.data_factory import factory_load_data
from realtime_and_backtest_hyperparameter_search_optuna_2027 import compute_atr_threshold, ATR_PERIOD

TICKER, DATASET = "^GSPC", "day"
df = factory_load_data(_dataset_id=DATASET, _ticker=TICKER, _args={"clip_n": 0})
df.columns = ['_'.join(str(c) for c in col).strip('_') for col in df.columns]

TARGET = float(input("Enter Threshold pct (1%=0.01):"))

_, atr = compute_atr_threshold(df, f"Close_{TICKER}", TICKER, 1.0, period=ATR_PERIOD)
atr_pct = (atr / df[f"Close_{TICKER}"]).dropna()
print(f"multiplier ≈ {TARGET / atr_pct.median():.4f}")
print(f"ATR14/Close: median={atr_pct.median():.4%}  mean={atr_pct.mean():.4%}")
print(f"multiplier ≈ {TARGET} / median = {TARGET / atr_pct.median():.4f}")