"""Reproduce the selected UTS model without retuning or training on test."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from model_utils import ROOT, ARTIFACT, FEATURES, RAW, encode

URL = 'https://raw.githubusercontent.com/SiJibrilll/dataset-uts-ppd/refs/heads/main/PRSA_data_2010.1.1-2014.12.31.csv'

def main(source):
    df = pd.read_csv(source)
    df['datetime'] = pd.to_datetime(df[['year','month','day','hour']])
    df = df.sort_values('datetime').reset_index(drop=True)
    if not df.datetime.is_unique or not df.datetime.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Timeline wajib utuh setiap jam sebelum shift.')
    for h in [1,3,24]: df[f'PM_2.5_Lag_{h}'] = df['pm2.5'].shift(h)
    df = df.dropna(subset=['pm2.5','PM_2.5_Lag_1','PM_2.5_Lag_3','PM_2.5_Lag_24']).reset_index(drop=True)
    x = encode(df[RAW]); y = pd.Series(df['pm2.5'].to_numpy(), index=x.index)
    tr = x.index.year.isin([2010,2011,2012]); va = x.index.year==2013; te = x.index.year==2014
    if (len(df), int(tr.sum()), int(va.sum()), int(te.sum())) != (40338,23334,8518,8486):
        raise ValueError('Jumlah data tidak cocok dengan UTS. Pastikan CSV asli digunakan.')
    model = LinearRegression().fit(x.loc[tr],y.loc[tr])
    def metrics(mask):
        p = model.predict(x.loc[mask]); actual = y.loc[mask]
        return dict(MAE=float(mean_absolute_error(actual,p)), RMSE=float(np.sqrt(mean_squared_error(actual,p))), R2=float(r2_score(actual,p)))
    val,test = metrics(va),metrics(te)
    print('Validation:',val,'\nTest:',test)
    if not all(abs(test[k]-v)<.002 for k,v in dict(MAE=11.858,RMSE=21.200,R2=.948).items()) or abs(val['RMSE']-23.833)>.002:
        raise ValueError('Metrik tidak cocok dengan notebook; periksa dataset/versi library.')
    ARTIFACT.parent.mkdir(exist_ok=True)
    joblib.dump(dict(model=model,features=FEATURES,name='Linear Regression',validation_metrics=val,test_metrics=test,sklearn_version=sklearn.__version__),ARTIFACT)
    historical = df.loc[te,RAW].copy()
    historical['Actual'] = y.loc[te].to_numpy()
    historical.to_csv(ARTIFACT.parent/'test_2014.csv',index=False)
    print('Model tersimpan:',ARTIFACT)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--csv',default=URL,help='CSV asli, atau default URL notebook')
    main(parser.parse_args().csv)
