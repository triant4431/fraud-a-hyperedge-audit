import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fraud_a.audit import NumpyLogisticRegression, make_synthetic, run_leakage_audit
from fraud_a.config import load_config

ROOT = Path(__file__).resolve().parents[1]

class TestAudit(unittest.TestCase):
    def test_imputation_fit_on_train(self):
        model = NumpyLogisticRegression(iterations=20).fit([[1, np.nan], [3, 4], [np.nan, 6]], [0, 1, 0])
        np.testing.assert_array_equal(model.medians_, [2, 5])
        self.assertTrue(np.isfinite(model.predict_proba([[np.nan, 100]])).all())

    def test_injected_leakage(self):
        # 3,000 rows, 200 block resamples and seed 42 give stable signal/control
        # while keeping the suite quick; windows cover the three-row burst.
        cfg = load_config(ROOT / 'configs/experiment.toml')
        keys = cfg['keys']['single']
        results = []
        for signal in (True, False):
            df = make_synthetic(3000, 42, signal)
            results.append(run_leakage_audit(df, cfg, keys=keys, window_s=4000,
                                            base_feature_cols=['TransactionAmt'], seed=42, n_boot=200))
        self.assertGreater(results[0]['bootstrap']['ci'][0], 0)
        lo, hi = results[1]['bootstrap']['ci']
        band = cfg['hypotheses']['equivalence_band']
        self.assertTrue(lo <= 0 <= hi or (-band <= lo and hi <= band), results[1])
