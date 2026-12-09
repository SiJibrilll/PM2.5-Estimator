import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from model_utils import RAW, FEATURES, encode, predict, explain_prediction, get_coefficients, sample_template_df

class ContractTest(unittest.TestCase):
    def setUp(self):
        self.raw=pd.DataFrame([[2010,1,3,0,-7,-6,1027,58.56,4,0,'NW',126,164,129],[2010,1,3,1,-8,-6,1026,61.69,5,0,'SE',90,148,148]],columns=RAW)
    def test_schema(self):
        x=encode(self.raw)
        self.assertEqual(list(x.columns), FEATURES)
        self.assertEqual(x.shape,(2,17))
        self.assertEqual(x.iloc[0]['cbwd_NW'],1)
        self.assertEqual(x.iloc[0]['hour_cos'],1)
        self.assertAlmostEqual(x.iloc[0]['month_sin'],.5)
        self.assertEqual(x.iloc[0]['PM_2.5_Lag_1'],126)
    def test_inference(self):
        x=encode(self.raw); m=LinearRegression().fit(x,[90,63]); y=predict({'model':m,'features':FEATURES},self.raw)
        np.testing.assert_allclose(y,[90,63])
    def test_invalid(self):
        for col,val in [('hour',24),('cbwd','X'),('PM_2.5_Lag_1',-1),('month',13),('TEMP',np.nan)]:
            raw=self.raw.copy(); raw.loc[0,col]=val
            with self.assertRaises(ValueError): encode(raw)
    def test_explain_prediction(self):
        x=encode(self.raw); m=LinearRegression().fit(x,[90,63])
        bundle={'model':m,'features':FEATURES}
        intercept, pred, df = explain_prediction(bundle, self.raw.iloc[[0]])
        self.assertEqual(len(df), 17)
        self.assertAlmostEqual(intercept + df['Kontribusi'].sum(), pred, places=6)
        self.assertAlmostEqual(pred, 90.0, places=5)
        with self.assertRaises(ValueError):
            explain_prediction(bundle, self.raw)
    def test_coefficients_and_template(self):
        tpl = sample_template_df()
        self.assertEqual(list(tpl.columns), RAW)
        x = encode(tpl)
        m = LinearRegression().fit(x, [120, 95, 70])
        coef_df = get_coefficients({'model': m, 'features': FEATURES}, reference_raw=tpl)
        self.assertEqual(len(coef_df), 17)
        self.assertIn('EfekTerstandar', coef_df.columns)

if __name__=='__main__': unittest.main()
