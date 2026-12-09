"""Shared feature contract, matching UTS_PPD (2).ipynb."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / 'artifacts' / 'pm25_model.joblib'
FEATURES = ['DEWP','TEMP','PRES','Iws','Is','Ir','PM_2.5_Lag_1','PM_2.5_Lag_3','PM_2.5_Lag_24','hour_sin','hour_cos','month_sin','month_cos','cbwd_NE','cbwd_NW','cbwd_SE','cbwd_cv']
RAW = ['year','month','day','hour','DEWP','TEMP','PRES','Iws','Is','Ir','cbwd','PM_2.5_Lag_1','PM_2.5_Lag_3','PM_2.5_Lag_24']
NONNEG = ['Iws','Is','Ir','PM_2.5_Lag_1','PM_2.5_Lag_3','PM_2.5_Lag_24']
DIRECTIONS = ['NE','NW','SE','cv']

def encode(raw):
    raw = raw.copy()
    missing = set(RAW) - set(raw.columns)
    if missing: raise ValueError('Kolom kurang: ' + ', '.join(sorted(missing)))
    if raw.empty: raise ValueError('Tidak ada baris input.')
    for c in RAW:
        if c != 'cbwd': raw[c] = pd.to_numeric(raw[c], errors='raise')
    if not np.isfinite(raw[[c for c in RAW if c != 'cbwd']].to_numpy(dtype=float)).all():
        raise ValueError('Input harus berupa angka finite, tanpa nilai kosong.')
    for c in ['year','month','day','hour','Is','Ir']:
        if not (raw[c] % 1 == 0).all(): raise ValueError(f'{c} harus bilangan bulat.')
    if not raw['hour'].between(0,23).all(): raise ValueError('Jam harus 0–23.')
    timestamps = pd.to_datetime(raw[['year','month','day','hour']], errors='raise')
    if not raw['cbwd'].isin(DIRECTIONS).all(): raise ValueError('cbwd harus NE, NW, SE, atau cv.')
    if (raw[NONNEG] < 0).any().any() or (raw['PRES'] <= 0).any(): raise ValueError('Lag, angin, hujan, salju tidak boleh negatif; tekanan harus positif.')
    out = raw[FEATURES[:9]].copy()
    for c, period in [('hour',24),('month',12)]:
        out[c+'_sin'] = np.sin(2*np.pi*raw[c]/period)
        out[c+'_cos'] = np.cos(2*np.pi*raw[c]/period)
    for d in DIRECTIONS: out['cbwd_'+d] = (raw['cbwd']==d).astype(int)
    out.index = pd.DatetimeIndex(timestamps, name='datetime')
    return out[FEATURES]

def predict(bundle, raw):
    if list(bundle['features']) != FEATURES: raise ValueError('Schema model tidak cocok dengan notebook UTS.')
    model = bundle['model']
    if list(model.feature_names_in_) != FEATURES: raise ValueError('Urutan fitur model tidak cocok.')
    x = encode(raw)
    values = model.predict(x)
    if not np.isfinite(values).all(): raise ValueError('Model menghasilkan nilai tidak valid.')
    return pd.Series(values, index=x.index, name='Prediksi PM2.5')

def load_bundle():
    # Only load trusted local artifacts, never arbitrary uploaded joblib files.
    return joblib.load(ARTIFACT)
