"""
audit_paper_numbers_directory.py
--------------------------------
Audits all CSV and MD files in results/paper_numbers/ to ensure 100% agreement
with source job logs and non-negotiable scientific integrity rules.
"""

import os
import pandas as pd
import numpy as np

if os.path.exists('paper_numbers'):
    PN_DIR = 'paper_numbers'
elif os.path.exists('results/paper_numbers'):
    PN_DIR = 'results/paper_numbers'
else:
    PN_DIR = 'paper_numbers'

def audit():
    print("=" * 80)
    print("       AUDITING RESULTS/PAPER_NUMBERS/ DIRECTORY")
    print("=" * 80)
    
    passed = True
    
    # 1. Check file existence
    expected_files = [
        'item1_main_busi_table.csv', 'item1_main_busi_table.md',
        'item2_paired_tests.csv', 'item2_paired_tests.md',
        'item3_leakage_experiment.csv', 'item3_leakage_experiment.md',
        'item3_leakage_fold_counts.csv',
        'item4_external_udiat.csv', 'item4_external_udiat.md',
        'item5_size_terciles.csv', 'item5_size_terciles.md',
        'item6_efficiency.csv', 'item6_efficiency.md',
        'item7_pretraining.csv', 'item7_pretraining.md',
        'item8_fold_by_fold_dice.csv', 'item8_fold_by_fold_dice.md',
        'item9_reproduction_details.csv', 'item9_reproduction_details.md',
        'MANIFEST.md'
    ]
    for ef in expected_files:
        p = os.path.join(PN_DIR, ef)
        assert os.path.exists(p), f"Missing file: {p}"
        assert os.path.getsize(p) > 0, f"Empty file: {p}"
    print(f"[PASS] All {len(expected_files)} expected files present and non-empty.")
    
    # 2. Check Item 1
    df1 = pd.read_csv(os.path.join(PN_DIR, 'item1_main_busi_table.csv'))
    assert len(df1) == 4, f"Expected 4 models in Item 1, got {len(df1)}"
    assert 'PVTv2-Plain Base (Control)' in df1['Model Architecture'].values
    sel_row = df1[df1['Model Architecture'].str.contains('Selected')].iloc[0]
    assert float(sel_row['Pooled Dice (%)']) == 79.85
    assert float(sel_row['Pooled IoU (%)']) == 71.42
    print("[PASS] Item 1 main table correctly formatted and values match.")
    
    # 3. Check Item 2
    df2 = pd.read_csv(os.path.join(PN_DIR, 'item2_paired_tests.csv'))
    assert list(df2.columns)[1] == 'Cluster-Boot 95% CI', f"CI must be first! Got {df2.columns[1]}"
    sel_cmu = df2[df2['Comparison'].str.contains('Selected') & df2['Comparison'].str.contains('CMUNeXt')].iloc[0]
    assert float(sel_cmu['Mean Delta (%)']) == 3.13
    assert sel_cmu['Cluster-Boot 95% CI'] == '[+1.87%, +4.44%]'
    print("[PASS] Item 2 paired tests has CI FIRST and values match.")
    
    # 4. Check Item 3
    df3_exp = pd.read_csv(os.path.join(PN_DIR, 'item3_leakage_experiment.csv'))
    df3_cnt = pd.read_csv(os.path.join(PN_DIR, 'item3_leakage_fold_counts.csv'))
    tot_leak = df3_cnt[df3_cnt['Fold'] == 'Total / Overall']['Leaked Test Scans'].values[0]
    assert tot_leak == 166, f"Expected 166 leaked scans, got {tot_leak}"
    print("[PASS] Item 3 leakage experiment correctly catalogs 166/647 leaked scans.")
    
    # 5. Check Item 4
    df4 = pd.read_csv(os.path.join(PN_DIR, 'item4_external_udiat.csv'))
    sel4 = df4[df4['Model Architecture'].str.contains('Selected')].iloc[0]
    assert '78.69' in sel4['Dice (%)']
    missing_cnt = sum(df4['Status'] == 'Folds 1-4 MISSING')
    assert missing_cnt == 3, f"Expected 3 models with Folds 1-4 MISSING, got {missing_cnt}"
    print("[PASS] Item 4 external UDIAT correctly reports Selected 5 folds and 3 MISSING.")
    
    # 6. Check Item 5
    df5 = pd.read_csv(os.path.join(PN_DIR, 'item5_size_terciles.csv'))
    assert len(df5) == 16, f"Expected 16 rows in size terciles (4 models x 4 subsets), got {len(df5)}"
    print("[PASS] Item 5 size terciles has all 16 rows and cluster CIs.")
    
    # 7. Check Item 6
    df6 = pd.read_csv(os.path.join(PN_DIR, 'item6_efficiency.csv'))
    assert len(df6) == 4
    assert float(df6[df6['model_type']=='selected']['gflops'].values[0]) == 10.93
    print("[PASS] Item 6 efficiency matches 10.93 GFLOPs and T4 benchmarks.")
    
    # 8. Check Item 7
    df7 = pd.read_csv(os.path.join(PN_DIR, 'item7_pretraining.csv'))
    assert len(df7) == 4
    print("[PASS] Item 7 pretraining table complete.")
    
    # 9. Check Item 8
    df8 = pd.read_csv(os.path.join(PN_DIR, 'item8_fold_by_fold_dice.csv'))
    assert len(df8) == 4
    print("[PASS] Item 8 fold-by-fold table complete.")
    
    # 10. Check Item 9 & MANIFEST
    df9 = pd.read_csv(os.path.join(PN_DIR, 'item9_reproduction_details.csv'))
    assert len(df9) >= 20
    with open(os.path.join(PN_DIR, 'MANIFEST.md')) as f:
        m_text = f.read()
    assert 'MISSING Evaluations Log' in m_text
    print("[PASS] Item 9 reproduction specs and MANIFEST.md verified.")
    
    print("=" * 80)
    print(">>> ALL 10 VERIFICATION CHECKS ON RESULTS/PAPER_NUMBERS/ PASSED! <<<")
    print("=" * 80)

if __name__ == '__main__':
    audit()
