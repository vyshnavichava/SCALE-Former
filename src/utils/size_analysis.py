import numpy as np
import pandas as pd

def split_into_tertiles(records):
    """
    Splits test set records into Small, Medium, Large tertiles
    based on ground-truth lesion area ratio.
    """
    areas = np.array([r['area_ratio'] for r in records])
    t33 = np.percentile(areas, 33.33)
    t66 = np.percentile(areas, 66.67)

    small_group = [r for r in records if r['area_ratio'] <= t33]
    medium_group = [r for r in records if t33 < r['area_ratio'] <= t66]
    large_group = [r for r in records if r['area_ratio'] > t66]

    return {
        'thresholds': {'t33': float(t33), 't66': float(t66)},
        'groups': {
            'Small': small_group,
            'Medium': medium_group,
            'Large': large_group
        }
    }

def analyze_size_performance(model_records_dict):
    """
    Args:
        model_records_dict: dict mapping model_name -> list of metric records
    Returns:
        df_summary: pd.DataFrame with Dice and IoU for Small, Medium, Large tertiles across models
    """
    # Use any model's test records to compute consistent tertile thresholds
    first_model_records = next(iter(model_records_dict.values()))
    tertile_data = split_into_tertiles(first_model_records)
    t33 = tertile_data['thresholds']['t33']
    t66 = tertile_data['thresholds']['t66']

    rows = []
    for model_name, records in model_records_dict.items():
        small = [r for r in records if r['area_ratio'] <= t33]
        med = [r for r in records if t33 < r['area_ratio'] <= t66]
        large = [r for r in records if r['area_ratio'] > t66]

        row = {
            'Model': model_name,
            'Small_Dice': np.mean([r['dice'] for r in small]) if len(small) > 0 else 0.0,
            'Small_IoU': np.mean([r['iou'] for r in small]) if len(small) > 0 else 0.0,
            'Med_Dice': np.mean([r['dice'] for r in med]) if len(med) > 0 else 0.0,
            'Med_IoU': np.mean([r['iou'] for r in med]) if len(med) > 0 else 0.0,
            'Large_Dice': np.mean([r['dice'] for r in large]) if len(large) > 0 else 0.0,
            'Large_IoU': np.mean([r['iou'] for r in large]) if len(large) > 0 else 0.0,
            'Overall_Dice': np.mean([r['dice'] for r in records]) if len(records) > 0 else 0.0,
            'Overall_IoU': np.mean([r['iou'] for r in records]) if len(records) > 0 else 0.0,
        }
        rows.append(row)

    df_summary = pd.DataFrame(rows)
    return df_summary, tertile_data['thresholds']
