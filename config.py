"""Every setting a student may want to change, in one place."""

FEATURES = ["Open", "High", "Low", "Medium", "Vol.", "Change %"]
M = 21                      # look-back window in trading days
TRAIN_FRAC = 0.8            # first 80% of windows is train + validation
VAL_FRAC = 0.1              # last 10% of that region is validation
BATCH = 32
EPOCHS = 50
PATIENCE = 10               # early stopping waits this many bad epochs
LR = 0.0005
CONV_FILTERS = 32
KERNEL = 3
LSTM_UNITS = 128
DROPOUT = 0.2
CSV = "data/raw/EGX_30_Historical_Data.csv"
