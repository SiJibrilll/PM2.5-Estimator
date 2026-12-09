# Copy this entire cell into the end of UTS_PPD (2).ipynb and run it
# after running the original cells. Put downloaded artifacts in app/artifacts/.
from pathlib import Path
import joblib
import sklearn
import pandas as pd
from IPython.display import display
assert best_model_name == 'Linear Regression'
artifact_dir = Path('artifacts')
artifact_dir.mkdir(exist_ok=True)
joblib.dump({'model':best_model,'features':list(X_train.columns),'name':best_model_name,
             'test_metrics':test_metrics,'sklearn_version':sklearn.__version__},artifact_dir/'pm25_model.joblib')
raw = df.copy()
raw['datetime'] = pd.to_datetime(raw[['year','month','day','hour']])
raw = raw.sort_values('datetime')
for h in [1,3,24]:
    raw[f'PM_2.5_Lag_{h}'] = raw['pm2.5'].shift(h)
raw = raw.set_index('datetime').loc[X_test.index]
columns = ['year','month','day','hour','DEWP','TEMP','PRES','Iws','Is','Ir','cbwd','PM_2.5_Lag_1','PM_2.5_Lag_3','PM_2.5_Lag_24']
raw = raw[columns].copy()
raw['Actual'] = y_test
raw.to_csv(artifact_dir/'test_2014.csv',index=False)
print('Export selesai. Versi scikit-learn:',sklearn.__version__)
print('File:',list(artifact_dir.iterdir()))
