import os
import json
import numpy as np
import pandas as pd

RESULTS_JOBS = 'results/jobs'
RESULTS_TABLES = 'results/tables'

def check(label, actual, expected, tol=0.05):
    diff = abs(actual - expected)
    passed = diff <= tol
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {label:55s}: Actual={actual:8.2f} | Expected={expected:8.2f} | Diff={diff:6.3f}")
    return passed

def run_audit():
    print("=" * 95)
    print("       SCALE-FORMER SCIENTIFIC AUDIT SUITE (PRE-SPECIFIED REPRODUCIBILITY AUDIT)")
    print("=" * 95)
    
    all_passed = True
    
    # 1. Hold-Out Fold 0 Metrics (BUSI N=135)
    df_full = pd.read_csv(os.path.join(RESULTS_JOBS, 'full__f0__s0', 'per_image.csv'))
    df_cmu = pd.read_csv(os.path.join(RESULTS_JOBS, 'cmunext__f0__s0', 'per_image.csv'))
    df_base = pd.read_csv(os.path.join(RESULTS_JOBS, 'base__f0__s0', 'per_image.csv'))
    df_sel = pd.read_csv(os.path.join(RESULTS_JOBS, 'selected__f0__s0', 'per_image.csv'))
    
    print("\n--- 1. Hold-Out Test Set (Fold 0, Seed 0, N=135) ---")
    all_passed &= check("SCALE-Former (Full) Hold-out Dice (%)", df_full['dice'].mean() * 100, 80.64)
    all_passed &= check("SCALE-Former (Full) Hold-out IoU (%)", df_full['iou'].mean() * 100, 71.18)
    all_passed &= check("SCALE-Former (Full) Hold-out HD95 (px)", df_full['hd95'].mean(), 24.58)
    all_passed &= check("Official CMUNeXt Hold-out Dice (%)", df_cmu['dice'].mean() * 100, 78.39)
    all_passed &= check("Official CMUNeXt Hold-out IoU (%)", df_cmu['iou'].mean() * 100, 69.47)
    all_passed &= check("PVTv2-Plain Base Hold-out Dice (%)", df_base['dice'].mean() * 100, 81.32)
    all_passed &= check("PVTv2-Plain Base Hold-out IoU (%)", df_base['iou'].mean() * 100, 72.60)
    all_passed &= check("SCALE-Former (Selected) Hold-out Dice (%)", df_sel['dice'].mean() * 100, 81.34)
    all_passed &= check("SCALE-Former (Selected) Hold-out IoU (%)", df_sel['iou'].mean() * 100, 72.42)
    all_passed &= check("SCALE-Former (Selected) Hold-out HD95 (px)", df_sel['hd95'].mean(), 18.51)
    
    # 2. Pooled 5-Fold Cross-Validation Metrics (BUSI N=647)
    print("\n--- 2. Pooled 5-Fold Cross-Validation (Seed 0, N=647) ---")
    df_cv_terc = pd.read_csv(os.path.join(RESULTS_TABLES, 'table_pooled_cv_size_terciles.csv'))
    
    d_sel_cv = df_cv_terc[(df_cv_terc['Model'] == 'SCALE-Former (Selected)') & (df_cv_terc['Subset'] == 'Overall (All 647)')]['Dice (%)'].values[0]
    d_full_cv = df_cv_terc[(df_cv_terc['Model'] == 'SCALE-Former (Full)') & (df_cv_terc['Subset'] == 'Overall (All 647)')]['Dice (%)'].values[0]
    d_base_cv = df_cv_terc[(df_cv_terc['Model'] == 'PVTv2-Plain Base (Control)') & (df_cv_terc['Subset'] == 'Overall (All 647)')]['Dice (%)'].values[0]
    d_cmu_cv = df_cv_terc[(df_cv_terc['Model'] == 'Official CMUNeXt') & (df_cv_terc['Subset'] == 'Overall (All 647)')]['Dice (%)'].values[0]
    
    all_passed &= check("SCALE-Former (Selected) Pooled 5-Fold CV Dice (%)", d_sel_cv, 79.85)
    all_passed &= check("SCALE-Former (Full) Pooled 5-Fold CV Dice (%)", d_full_cv, 79.87)
    all_passed &= check("PVTv2-Plain Base Pooled 5-Fold CV Dice (%)", d_base_cv, 80.62)
    all_passed &= check("Official CMUNeXt Pooled 5-Fold CV Dice (%)", d_cmu_cv, 76.72)
    
    # Paired test delta
    df_cv_pairs = pd.read_csv(os.path.join(RESULTS_TABLES, 'table_pooled_cv_paired_tests.csv'))
    delta_sel_cmu = df_cv_pairs[df_cv_pairs['Paired Comparison'] == 'SCALE-Former (Selected) vs. CMUNeXt']['Mean Delta (%)'].values[0]
    delta_full_cmu = df_cv_pairs[df_cv_pairs['Paired Comparison'] == 'SCALE-Former (Full) vs. CMUNeXt']['Mean Delta (%)'].values[0]
    all_passed &= check("Selected vs CMUNeXt Pooled CV Delta (%)", delta_sel_cmu, 3.13)
    all_passed &= check("Full vs CMUNeXt Pooled CV Delta (%)", delta_full_cmu, 3.15)
    
    # 3. Data Leakage Audit (Tasks S1 & S5a)
    print("\n--- 3. Near-Duplicate Data Leakage Audit (Tasks S1 & S5a) ---")
    df_leak = pd.read_csv(os.path.join(RESULTS_TABLES, 'table_leakage_counts.csv'))
    total_leaked = df_leak[df_leak['Fold'] == 'Total / Overall']['Leaked Test Scans'].values[0]
    pct_leaked = df_leak[df_leak['Fold'] == 'Total / Overall']['Leakage Percentage (%)'].values[0]
    all_passed &= check("Total Leaked Test Scans in Naive 5-Fold Split", float(total_leaked), 166.0)
    all_passed &= check("Leakage Contamination Percentage (%)", pct_leaked, 25.66)
    
    # Task S1 Leakage Inflation Gap
    df_leak_exp = pd.read_csv(os.path.join(RESULTS_TABLES, 'table_leakage_experiment.csv'))
    cmu_row = df_leak_exp[df_leak_exp['Model'].str.contains('CMUNeXt')].iloc[0]
    base_row = df_leak_exp[df_leak_exp['Model'].str.contains('Base')].iloc[0]
    all_passed &= check("CMUNeXt Naive Split Dice (%)", float(cmu_row['Naive 5-Fold Dice (%)'].split()[0]), 78.54)
    all_passed &= check("CMUNeXt Grouped Split Dice (%)", float(cmu_row['Grouped 5-Fold Dice (%)'].split()[0]), 76.70)
    all_passed &= check("PVTv2-Plain Naive Split Dice (%)", float(base_row['Naive 5-Fold Dice (%)'].split()[0]), 81.56)
    all_passed &= check("PVTv2-Plain Grouped Split Dice (%)", float(base_row['Grouped 5-Fold Dice (%)'].split()[0]), 80.60)
    
    # 4. Figure 4 Size Head Calibration (Task S6)
    print("\n--- 4. Size Head Calibration (Task S6) ---")
    true_log = df_full['true_log_area'].values
    pred_log = df_full['pred_log_area'].values
    mae_val = float(np.mean(np.abs(true_log - pred_log)))
    ss_res = float(np.sum((true_log - pred_log) ** 2))
    ss_tot = float(np.sum((true_log - np.mean(true_log)) ** 2))
    r2_cod = 1.0 - (ss_res / ss_tot)
    all_passed &= check("Figure 4 Mean Absolute Error (MAE)", mae_val, 0.30)
    all_passed &= check("Figure 4 Coefficient of Determination (R^2)", r2_cod, 0.832)
    
    # 5. External UDIAT Zero-Shot Generalization (Tasks S3 & Holdout Fold 0)
    print("\n--- 5. External UDIAT Zero-Shot Generalization (Task S3 & N=163 Scans) ---")
    df_u_5f = pd.read_csv(os.path.join(RESULTS_TABLES, 'selected_udiat_zero_shot_5folds.csv'))
    all_passed &= check("Selected 5-Fold Mean UDIAT Dice (%)", df_u_5f['dice'].mean(), 78.69)
    all_passed &= check("Selected Total Empty Masks across 5 Folds", float(df_u_5f['empty_preds'].sum()), 0.0)
    
    df_u8 = pd.read_csv(os.path.join(RESULTS_TABLES, 'table8_udiat_zero_shot.csv'))
    d_u_sel0 = df_u8[df_u8['Model'].str.contains('Selected')]['Dice (%)'].values[0]
    d_u_cmu = df_u8[df_u8['Model'].str.contains('CMUNeXt')]['Dice (%)'].values[0]
    all_passed &= check("SCALE-Former (Selected Fold 0) UDIAT Dice (%)", d_u_sel0, 79.91)
    all_passed &= check("Official CMUNeXt UDIAT Dice (%)", d_u_cmu, 70.07)
    
    # 6. Efficiency Benchmark on T4 GPU (Task S4)
    print("\n--- 6. Standardized Efficiency Benchmark on T4 GPU (Task S4) ---")
    df_eff = pd.read_csv(os.path.join(RESULTS_TABLES, 'efficiency_t4_benchmark.csv'))
    sel_eff = df_eff[df_eff['model_type'] == 'selected'].iloc[0]
    cmu_eff = df_eff[df_eff['model_type'] == 'cmunext'].iloc[0]
    all_passed &= check("Selected Model Parameters (M)", float(sel_eff['params_m']), 14.08)
    all_passed &= check("Selected Model GFLOPs", float(sel_eff['gflops']), 10.93)
    all_passed &= check("Selected Model Peak GPU Mem (MB)", float(sel_eff['peak_gpu_mem_mb']), 72.80)
    all_passed &= check("Official CMUNeXt GFLOPs", float(cmu_eff['gflops']), 22.41)
    
    print("\n" + "=" * 95)
    if all_passed:
        print(">>> ALL AUDIT CHECKS PASSED: Every single number traces to code execution logs! <<<")
    else:
        print(">>> WARNING: Audit checks reported discrepancies. Review output above! <<<")
    print("=" * 95)
    return all_passed

if __name__ == '__main__':
    run_audit()
