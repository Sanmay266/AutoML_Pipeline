import json
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_data

def load_monitoring_logs(log_file="monitoring_logs.jsonl"):
    """Load monitoring logs from JSONL file."""
    logs = []
    if not Path(log_file).exists():
        print(f"❌ Log file {log_file} not found.")
        return pd.DataFrame()
    
    with open(log_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:  # Skip empty lines
                logs.append(json.loads(line))
    
    if not logs:
        print("❌ No logs found in file.")
        return pd.DataFrame()
    
    return pd.DataFrame(logs)

def extract_features_from_logs(logs_df):
    """Extract input features from monitoring logs."""
    if logs_df.empty:
        return pd.DataFrame()
    
    # Each 'inputs' is a list of dicts, we'll flatten them
    all_inputs = []
    for inputs in logs_df['inputs']:
        all_inputs.extend(inputs)
    
    return pd.DataFrame(all_inputs)

def analyze_drift(reference_data, production_data):
    """
    Simple drift detection: compare mean and std of numeric features.
    Returns a report of features that have drifted significantly.
    """
    drift_report = []
    
    # Get numeric columns (exclude categorical)
    numeric_cols = [col for col in reference_data.columns if col.startswith('feature_')]
    
    for col in numeric_cols:
        ref_mean = reference_data[col].mean()
        ref_std = reference_data[col].std()
        
        prod_mean = production_data[col].mean()
        prod_std = production_data[col].std()
        
        # Simple threshold: if mean shifts by more than 2 std devs, flag it
        mean_shift = abs(prod_mean - ref_mean)
        threshold = 2 * ref_std
        
        drift_detected = mean_shift > threshold
        
        drift_report.append({
            'feature': col,
            'ref_mean': ref_mean,
            'ref_std': ref_std,
            'prod_mean': prod_mean,
            'prod_std': prod_std,
            'mean_shift': mean_shift,
            'threshold': threshold,
            'drift_detected': drift_detected
        })
    
    return pd.DataFrame(drift_report)

def main():
    print("=" * 60)
    print("📊 Drift Detection Analysis")
    print("=" * 60)
    
    # 1. Load reference data (training data)
    print("\n1️⃣  Loading reference data (training set)...")
    reference_data = load_data(n_samples=1000)
    print(f"   ✅ Loaded {len(reference_data)} reference samples")
    
    # 2. Load production data (from monitoring logs)
    print("\n2️⃣  Loading production data (monitoring logs)...")
    logs_df = load_monitoring_logs()
    
    if logs_df.empty:
        print("   ⚠️  No production data available yet.")
        print("   💡 Run some predictions first: python scripts/test_predict.py")
        return
    
    production_data = extract_features_from_logs(logs_df)
    print(f"   ✅ Loaded {len(production_data)} production samples")
    
    # 3. Analyze drift
    print("\n3️⃣  Analyzing drift...")
    drift_report = analyze_drift(reference_data, production_data)
    
    # 4. Display results
    print("\n" + "=" * 60)
    print("📈 Drift Report")
    print("=" * 60)
    
    drifted_features = drift_report[drift_report['drift_detected']]
    
    if drifted_features.empty:
        print("✅ No significant drift detected!")
    else:
        print(f"⚠️  Drift detected in {len(drifted_features)} features:\n")
        for _, row in drifted_features.iterrows():
            print(f"   🔴 {row['feature']}")
            print(f"      Reference Mean: {row['ref_mean']:.4f} (±{row['ref_std']:.4f})")
            print(f"      Production Mean: {row['prod_mean']:.4f} (±{row['prod_std']:.4f})")
            print(f"      Shift: {row['mean_shift']:.4f} (Threshold: {row['threshold']:.4f})")
            print()
    
    # 5. Summary statistics
    print("=" * 60)
    print("📊 Summary Statistics")
    print("=" * 60)
    print(f"Total Features Analyzed: {len(drift_report)}")
    print(f"Features with Drift: {len(drifted_features)}")
    print(f"Drift Percentage: {len(drifted_features)/len(drift_report)*100:.1f}%")
    print()
    
    # 6. Recommendations
    if len(drifted_features) > 0:
        print("💡 Recommendations:")
        print("   - Investigate why production data differs from training data")
        print("   - Consider retraining the model with recent data")
        print("   - Monitor prediction accuracy in production")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
