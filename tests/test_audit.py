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

    def test_label_rejected_as_feature_or_key(self):
        cfg = load_config(ROOT / 'configs/experiment.toml')
        df = make_synthetic(300, 1, True)
        with self.assertRaises(ValueError):
            run_leakage_audit(df, cfg, keys=['card1'], window_s=4000, base_feature_cols=['isFraud'], n_boot=10)
        with self.assertRaises(ValueError):
            run_leakage_audit(df, cfg, keys=['isFraud'], window_s=4000, base_feature_cols=['TransactionAmt'], n_boot=10)

    def test_test_split_without_positives(self):
        cfg = load_config(ROOT / 'configs/experiment.toml')
        df = make_synthetic(300, 1, True)
        df.loc[240:, 'isFraud'] = 0
        result = run_leakage_audit(df, cfg, keys=['card1'], window_s=4000, n_boot=10)
        self.assertEqual(result['decision'], 'inconclusive')
        self.assertTrue(result['ci_unavailable'])

    def test_control_bursts_label_independent(self):
        # Control burst membership must not depend on labels: fraud rows can share cards.
        df = make_synthetic(20000, 3, False)
        shared = df.groupby('card1')['card1'].transform('size') > 1
        rate_fraud = shared[df.isFraud == 1].mean()
        rate_legit = shared[df.isFraud == 0].mean()
        self.assertGreater(rate_fraud, 0)
        self.assertLess(abs(rate_fraud - rate_legit), 0.05)
