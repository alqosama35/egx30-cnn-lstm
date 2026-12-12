# EGX 30 Forecasting with CNN-LSTM

Deep Learning course project (Capital University, Faculty of Computers & AI).

We re-implement the CNN-LSTM from Song and Choi (2023) and apply it to the EGX 30 index,
then compare it with the paper and a single-layer LSTM baseline.

- **Paper:** H. Song and H. Choi, "Forecasting Stock Market Indices Using the Recurrent Neural
  Network Based Hybrid Models: CNN-LSTM, GRU-CNN, and Ensemble Models," *Applied Sciences*,
  13(7), 4644, 2023. DOI: 10.3390/app13074644
- **New dataset:** EGX 30 daily data, 2014 to 2026 (`data/raw/EGX_30_Historical_Data.csv`)
- **Task:** predict the next trading day's value from the past *m* days (m in {5, 21, 42}, chosen on validation)
- **Metrics:** MAE and RMSE (course requirement), plus MSE (paper's metric)

## Status

Project skeleton only. No implementation yet.

## Layout

```
data/raw/     original CSV, never modified
src/          team-written code (data pipeline, model, training, evaluation)
results/      metrics tables, loss curves, prediction plots
docs/         paper summary, hyperparameter table, dataset report, deviations log
```

## Academic integrity

Per the course guidelines (section 11), all code in this repository must be written by the team
members themselves. AI tools may be used to explain concepts or errors, but not to write the code.
Every member commits their own work and must be able to explain every part of it.

## Setup (to be completed)

`requirements.txt` will be added once the team agrees on the stack.
