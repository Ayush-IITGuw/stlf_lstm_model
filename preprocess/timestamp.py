import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class TimestampBuilder(BaseEstimator, TransformerMixin):
    def __init__(self,tz_local="America/New_York",date_col="Date",hour_col="Hr_End",target_col="RT_Demand",drop_cols=None,):
        self.tz_local = tz_local
        self.date_col = date_col
        self.hour_col = hour_col
        self.target_col = target_col
        self.drop_cols = drop_cols or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """
        Build UTC Hour-Ending timestamp index properly handling DST ambiguous fall-back hours.
        """
        df = X.copy()

        # Flag repeated DST fall-back hour ('X') [DST Repeated Times have a X suffix in this dataset] 
        hr_str = df[self.hour_col].astype(str).str.strip()
        dst_repeat = hr_str.str.contains("X", na=False)
        hr_end_int = hr_str.str.replace("X", "", regex=False).str.split(":").str[0].astype(int)

        # Convert Hour-Ending to Hour-Beginning
        ts_beg_naive = pd.to_datetime(df[self.date_col]) + pd.to_timedelta(hr_end_int - 1, unit="h")

        # Localizing at Hour-Beginning, converting to UTC and then shifted 1h back to Hour-Ending
        ts_beg_local = ts_beg_naive.dt.tz_localize(
         self.tz_local,
         ambiguous=~dst_repeat,
         nonexistent=pd.Timedelta(hours=-1),
         )
        ts_end_utc = ts_beg_local.dt.tz_convert("UTC") + pd.Timedelta(hours=1)

        # Set sorted UTC index and drop columns from input arg
        df.index = pd.DatetimeIndex(ts_end_utc, name="timestamp")
        df = df.sort_index()

        if self.drop_cols:
            df = df.drop(columns=[c for c in self.drop_cols])

        return df
