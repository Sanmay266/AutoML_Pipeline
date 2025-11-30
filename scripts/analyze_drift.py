"""
Data drift detection using statistical tests.
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import ks_2samp, chi2_contingency
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import settings
from src.data_loader import load_data, get_feature_columns


def load_monitoring_logs(log_file: str = "monitoring_logs.jsonl") -> pd.DataFrame:
    """Load production data from monitoring logs."""
    if not Path(log_file).exists():
        print(f"❌ Log file {log_file} not found")
        return pd.DataFrame()
    
    logs = []
    with open(log_file, 'r') as f:
        for line in f:
            if line.strip():
                logs.append(json.loads(line))
    
    if not logs:
        return pd.DataFrame()
    
    # Flatten inputs
    all_inputs = []
    for log in logs:
        all_inputs.extend(log.get('inputs', []))
    
    return pd.DataFrame(all_inputs)


def detect_numeric_drift(ref: pd.Series, prod: pd.Series, threshold: float = 0.05) -> dict:
    """Detect drift in numeric feature using Kolmogorov-Smirnov test."""
    stat, p_value = ks_2samp(ref.dropna(), prod.dropna())
    return {
        "test": "ks_2samp",
        "statistic": stat,
        "p_value": p_value,
        "drift_detected": p_value < threshold,
        "ref_mean": ref.mean(),
        "ref_std": ref.std(),
        "prod_mean": prod.mean(),
        "prod_std": prod.std(),
    }


def detect_categorical_drift(ref: pd.Series, prod: pd.Series, threshold: float = 0.05) -> dict:
    """Detect drift in categorical feature using Chi-squared test."""
    # Get value counts aligned
    all_categories = set(ref.unique()) | set(prod.unique())
    ref_counts = ref.value_counts().reindex(all_categories, fill_value=0)
    prod_counts = prod.value_counts().reindex(all_categories, fill_value=0)
    
    # Chi-squared test
    contingency = pd.DataFrame({'ref': ref_counts, 'prod': prod_counts})
    try:
        stat, p_value, _, _ = chi2_contingency(contingency.T)
    except Exception:
        return {"test": "chi2", "error": "insufficient data", "drift_detected": False}
    
    return {
        "test": "chi2",
        "statistic": stat,
        "p_value": p_value,
        "drift_detected": p_value < threshold,
        "ref_distribution": ref_counts.to_dict(),
        "prod_distribution": prod_counts.to_dict(),
    }


def analyze_drift(threshold: float = 0.05):
    """Run drift analysis."""
    print("=" * 60)
    print("📊 Data Drift Analysis")
    print("=" * 60)
    
    # Load reference data
    print("\n1️⃣  Loading reference data...")
    ref_df = load_data()
    ref_df = ref_df.drop(settings.TARGET_COLUMN, axis=1, errors='ignore')
    print(f"   ✅ {len(ref_df)} reference samples")
    
    # Load production data
    print("\n2️⃣  Loading production data...")
    prod_df = load_monitoring_logs()
    
    if prod_df.empty:
        print("   ⚠️  No production data. Run predictions first.")
        return
    
    print(f"   ✅ {len(prod_df)} production samples")
    
    # Get feature types
    numeric_cols, categorical_cols = get_feature_columns(ref_df)
    
    # Analyze drift
    print("\n3️⃣  Analyzing drift...")
    results = []
    
    for col in numeric_cols:
        if col in prod_df.columns:
            result = detect_numeric_drift(ref_df[col], prod_df[col], threshold)
            result["feature"] = col
            result["type"] = "numeric"
            results.append(result)
    
    for col in categorical_cols:
        if col in prod_df.columns:
            result = detect_categorical_drift(ref_df[col], prod_df[col], threshold)
            result["feature"] = col
            result["type"] = "categorical"
            results.append(result)
    
    # Report
    print("\n" + "=" * 60)
    print("📈 Results")
    print("=" * 60)
    
    drifted = [r for r in results if r.get("drift_detected")]
    
    if not drifted:
        print("✅ No significant drift detected!")
    else:
        print(f"⚠️  Drift detected in {len(drifted)}/{len(results)} features:\n")
        for r in drifted:
            print(f"   🔴 {r['feature']} ({r['type']})")
            print(f"      p-value: {r['p_value']:.4f} (threshold: {threshold})")
            if r['type'] == 'numeric':
                print(f"      ref: {r['ref_mean']:.3f} ± {r['ref_std']:.3f}")
                print(f"      prod: {r['prod_mean']:.3f} ± {r['prod_std']:.3f}")
            print()
    
    print("=" * 60)
    return results


if __name__ == "__main__":
    analyze_drift()
