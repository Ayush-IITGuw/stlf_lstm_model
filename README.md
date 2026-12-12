# Short-Term Load Forecasting with Attention-Based LSTM: ISO-NE Demand Forecasting

A quantitative forecasting project that predicts near-term electricity demand using an
encoder-decoder LSTM with Bahdanau attention over hourly ISO New England load, market, and
weather data.

## Overview

Short-term load forecasting is the task of estimating electricity demand over the next few hours
or days from recent demand behavior, weather conditions, and calendar patterns. This project
implements an end-to-end forecasting pipeline for real-time demand
using records from `data/load_data.xlsx`:

1. **Timestamp normalization** - converts hour-ending ISO-NE records into a UTC timestamp index,
   handling the `24` hour label and both daylight-saving transitions (the skipped spring hour and
   the repeated `02X` fall hour).
2. **Feature engineering** - creates lagged demand features, a rolling demand mean, weather
   variables, and cyclical hour-of-day and day-of-week features computed in local time.
3. **Sequence construction** - converts the tabular time series into supervised windows with a
   168-hour lookback and a 24-hour forecast horizon, plus the known calendar features of each
   forecast hour.
4. **Deep learning forecast** - trains a PyTorch encoder-decoder LSTM with Bahdanau attention.
   The decoder receives the calendar features of every hour it predicts and is trained with
   scheduled sampling, then decodes autoregressively at evaluation.
5. **Evaluation** - chronological train/validation/test split, checkpoint selection and early
   stopping on validation only, inverse-transformed MAE, RMSE, and R2 on the test set, and
   comparison against seasonal-naive baselines on the same test windows.

## Architecture

```text
Data Layer          - Excel workbook (`data/load_data.xlsx`), sheet-level ISO-NE regional data
Preprocessing Layer - TimestampBuilder: local hour-ending records -> UTC datetime index (DST-safe)
Feature Layer       - FeatureMaker: demand lags, 48-hour rolling mean, weather, hour/day-of-week signals
Windowing Layer     - 168-hour historical windows -> 24-hour targets + future calendar features
Model Layer         - PowerEncoder + Bahdanau attention + PowerDecoder seq2seq LSTM
Evaluation Layer    - Inverse scaling, MAE, RMSE, R2, seasonal-naive baselines, actual-vs-predicted plot
Artifact Layer      - Best PyTorch checkpoint plus preprocessing and scaler objects
```

## Tech Stack

| Category | Tools |
|---|---|
| Deep Learning | PyTorch (`nn.LSTM`, encoder-decoder sequence model, attention) |
| Machine Learning Utilities | scikit-learn (`Pipeline`, `StandardScaler`, `MinMaxScaler`, metrics) |
| Data Handling | `pandas`, `numpy`, Excel input via `read_excel` |
| Serialization | `joblib`, `torch.save` |
| Visualization | `matplotlib` |

## Repository Structure

```text
train.py                  Main training, validation, checkpointing, and evaluation script
config.py                 Central configuration for data paths, features, split, and model params
data/load_data.xlsx       ISO-NE workbook with regional demand, price, and weather sheets
preprocess/timestamp.py   TimestampBuilder transformer for hour-ending and DST handling
preprocess/features.py    FeatureMaker transformer for lags, rolling mean, and calendar features
preprocess/scalers.py     Scaler factory for standard and min-max scaling
preprocess/window.py      Sliding-window builder (inputs, targets, last observed value, future features)
model/PowerModel.py       Encoder, Bahdanau attention, and decoder modules
model/baseline.py         Seasonal-naive baselines scored on the same windows as the model
model/metrics.py          MAE, RMSE, and R2 reporting
model/evaluator.py        Small evaluator wrapper around model_report
```

## Methodology

### 1. Data source

The workbook contains ISO New England demand and market data across multiple regional sheets,
including `ISO NE CA`, `ME`, `NH`, `VT`, `CT`, `RI`, `SEMA`, `WCMA`, and `NEMA`. The current
configuration trains on the `ME` sheet and targets `RT_Demand`.

The `ME` sheet contains hourly observations from **2024-01-01** through **2025-12-31** with
columns for day-ahead demand, real-time demand, locational marginal price components, dry bulb
temperature, and dew point.

### 2. Time handling

`TimestampBuilder` turns `Date` and `Hr_End` into a timezone-aware UTC index:

- each hour-ending label is converted to its hour-beginning local time (`Hr_End - 1`);
- the repeated fall-back hour, marked `02X`, is localized as standard time and its `02`
  counterpart as daylight time;
- the spring-forward day (which skips the `02` label) is handled by shifting the non-existent
  local time back one hour;
- the result is converted to UTC and shifted forward one hour to label the end of the interval.

This gives a continuous hourly index with no duplicated or missing hours across the
daylight-saving transitions.

### 3. Feature engineering

`FeatureMaker` builds the model inputs from the target history, weather, and calendar structure:

| Feature | Description |
|---|---|
| `demand_lag_1` | previous-hour real-time demand |
| `demand_lag_3` | demand three hours earlier |
| `demand_lag_24` | demand at the same hour on the previous day |
| `demand_lag_168` | demand at the same hour one week earlier |
| `rolling_mean` | 48-hour rolling mean of `RT_Demand` |
| `Dry_Bulb` | dry bulb temperature |
| `Dew_Point` | dew point temperature |
| `hour_sin`, `hour_cos` | hour of day (America/New_York) encoded on a 24-hour circle |
| `dow_sin`, `dow_cos` | day of week (America/New_York) encoded on a 7-day circle |

All of the above are encoder inputs over the 168-hour history. The calendar features
`hour_sin`, `hour_cos`, `dow_sin`, and `dow_cos` (configured as `future_cols`) are also given to
the decoder for each of the 24 forecast hours, because they are known in advance.

Columns not used for forecasting, including price components and day-ahead demand, are dropped in
`config.py`.

### 4. Train/validation/test split and scaling

The data is split chronologically:

| Split | Period (UTC) | Hours |
|---|---|---:|
| Train | 2024-01-08 06:00 to 2025-07-29 20:00 | 13,647 |
| Validation (last 10% before cutoff) | 2025-07-29 21:00 to 2025-10-01 00:00 | 1,516 |
| Test | 2025-10-01 01:00 to 2026-01-01 05:00 | 2,213 |

The first week of data is dropped because `demand_lag_168` needs a full week of history.
Scalers are fitted only on the training partition. Validation and test windows borrow the last
168 hours of the preceding split as input-only context, so their first targets start at the first
hour of their own split.

Configuration:

```text
Train cutoff: 2025-10-01 00:00:00+00:00
Validation split: 0.1 (chronological, last 10% before the cutoff)
Input scaler: StandardScaler
Target scaler: MinMaxScaler
History window: 168 hours
Forecast horizon: 24 hours
Batch size: 64
Hidden size: 32
Epochs: 30 (early stopping, patience 6)
Learning rate: 0.003
Dropout: 0.3
Teacher forcing ratio: 1.0 -> 0.3 (linear decay over epochs)
Gradient clipping: max norm 1.0
```

### 5. Forecasting model

The model is implemented in `model/PowerModel.py`:

- `PowerEncoder` projects input features into the hidden dimension (with dropout) and encodes the
  168-hour history with a stacked LSTM.
- `PowerAttention` applies Bahdanau (additive) attention over encoder outputs at each forecast
  step, using the decoder's previous hidden state as the query.
- `PowerDecoder` predicts the 24-hour horizon one step at a time. It starts from the last observed
  demand value (in target-scaled units), and at each step its input is the previous demand value
  concatenated with the calendar features of the hour being predicted, plus the attention context.

Training uses mean squared error loss, Adam optimization, and gradient clipping. The decoder is
trained with scheduled sampling: at each step it receives the true previous value with
probability equal to the teacher forcing ratio, and its own prediction otherwise. The ratio decays
linearly across epochs. Validation and test always decode autoregressively. The checkpoint with
the lowest validation loss is saved to `artifacts/best_power_seq2seq.pt`, and training stops early
after 6 epochs without validation improvement.

### 6. Evaluation

Predictions and targets are inverse-transformed from scaled space back to the original demand
scale before metrics are computed. The evaluation flattens the 24-step horizons on the test set
and reports:

- MAE: mean absolute error
- RMSE: root mean squared error
- R2: coefficient of determination

`model/baseline.py` scores seasonal-naive baselines on exactly the same test windows, using only
data available at forecast time:

- `naive_lag24` - same hour yesterday
- `naive_lag168` - same hour last week
- `naive_avg_24_168` - average of the two

The training script also plots the first 200 actual vs predicted test values at the first
forecast step.

## Results

Test set: 2025-10-01 to 2025-12-31, 2,190 forecast windows of 24 hours each (MAE and RMSE in
`RT_Demand` units).

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| **Seq2seq LSTM with attention** | **69.58** | **95.82** | **0.8283** |
| Seasonal naive: average of lag 24 and lag 168 | 85.81 | 118.80 | 0.7361 |
| Seasonal naive: same hour yesterday (lag 24) | 90.37 | 126.87 | 0.6990 |
| Seasonal naive: same hour last week (lag 168) | 113.79 | 158.06 | 0.5328 |

The model reduces MAE and RMSE by about 19% relative to the best seasonal-naive baseline, and
explains about 83% of the variance in the test targets. Training stopped early at epoch 14; the
selected checkpoint is from epoch 8. These figures come from a single unseeded run.

### Day-ahead forecasts

![Day-ahead forecasts, first week of the test set](images/forecast_dayahead.png)

The plot joins seven separate 24-hour forecasts from the first week of the test set
(October 2025). Each forecast uses only data available before its day starts, so it shows true
day-ahead performance rather than one-hour-ahead tracking.

The model captures the daily shape and the timing of the peaks, and predicts the evening peak
(about 1,300-1,400 MW) and the overnight trough closely. Two errors repeat every day:

- **Midday dip over-forecast.** Actual load falls to roughly 815-920 MW in the early afternoon,
  while the model predicts roughly 1,000-1,060 MW, an error of about 100-230 MW.
- **Morning peak under-forecast.** On most days actual load reaches roughly 1,200-1,240 MW while
  the model predicts roughly 1,100-1,130 MW.

The midday dip is most likely behind-the-meter (rooftop) solar. ISO-NE load excludes power that
homes and businesses generate from their own panels, so on sunny days the load seen by the grid
drops in the middle of the day, and Maine has substantial rooftop solar. The model has no
information about sunshine or cloud cover for the forecast day, so it predicts an average midday
level and misses the dip. Adding forecast-hour temperature and cloud cover or solar irradiance
to the decoder, and measuring error by hour of day, are the natural next steps to confirm and
reduce this error.

## Getting Started

Install the Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run from the repository root:

```bash
python train.py
```

On Google Colab, upload the repository, change into its root folder, and run:

```python
%cd /content/stlf_lstm_model
!python train.py
```

The script reads the Excel data, builds preprocessing features, trains the attention-based
sequence model, evaluates the best checkpoint, prints the seasonal-naive baselines, displays an
actual-vs-predicted plot, and writes artifacts to `artifacts/`.

## Outputs

```text
artifacts/best_power_seq2seq.pt      Best encoder/decoder checkpoint (lowest validation loss)
artifacts/preprocess_pipeline.pkl    Fitted preprocessing pipeline
artifacts/x_scaler.pkl               Fitted feature scaler
artifacts/y_scaler.pkl               Fitted target scaler
```

## Limitations

- The decoder receives no temperature for the forecast hours; weather enters only through the
  168-hour history.
- The validation period is late summer while the test period is autumn and early winter, so the
  checkpoint chosen on validation may not be the best one for the test season.
- Results come from a single run without a fixed random seed.

## Future Work

- Feed temperature for the forecast hours to the decoder, using archived weather forecasts where
  available.
- Compare Bahdanau attention with Luong attention across several seeds.
- Add a learning-rate schedule and let the teacher-forcing decay finish before early stopping.
- Compare against stronger baselines such as temperature regression and gradient boosting.
- Add holiday features and probabilistic (quantile) forecasts.

## License

MIT
