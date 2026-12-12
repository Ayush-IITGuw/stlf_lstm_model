from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np


class FeatureMaker(BaseEstimator, TransformerMixin):
 
 def __init__(self, target_col="RT_Demand", drop_cols=None):
        self.target = target_col
        self.drop_cols = drop_cols or []

 
 def fit(self, X, y=None):
        return self

 def transform(self, X):
    df = X.copy()
    
    local = df.index.tz_convert("America/New_York")
    hour = local.hour
    
    df["dayofweek"] = local.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)                              
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)                              
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["demand_lag_1"] = df[self.target].shift(1)
    df["demand_lag_168"]  = df[self.target].shift(168)
    df["demand_lag_3"] = df[self.target].shift(3)
    df["demand_lag_24"] = df[self.target].shift(24)
    df["rolling_mean"] = df[self.target].rolling(window=48, min_periods=1).mean()
    
    df = relevant_select(df,self.drop_cols)
    return na_clean(df)


def relevant_select(df, drop_cols):
    df = df.copy()
    dropper = [c for c in drop_cols if c in df.columns]
    return df.drop(columns=dropper)


def na_clean(df):
    return df.dropna()
