import numpy as np

def make_windows(X, y, F, input_width=48, horizon=24):
  Xs, ys, y_last, Fs = [], [], [], []
  T = len(y)
  for start in range(0, T - input_width - horizon + 1):
        end_in  = start + input_width
        end_out = end_in + horizon
        Xs.append(X[start:end_in])
        ys.append(y[end_in:end_out])
        y_last.append(y[end_in - 1])
        Fs.append(F[end_in:end_out])        
  return (np.array(Xs), np.array(ys),np.array(y_last, dtype="float32"), np.array(Fs, dtype="float32"))
