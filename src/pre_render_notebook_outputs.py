"""
pre_render_notebook_outputs.py
------------------------------
Executes the code cells of scale_former_master_submission.ipynb in a shared
environment and attaches rich outputs (stdout, HTML tables, plain text, Base64 PNGs)
directly into the notebook JSON so all results are immediately visible when opened
on Kaggle, GitHub, or Jupyter.
"""

import json
import io
import sys
import base64
import os
import contextlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOTEBOOK_PATH = "scale_former_master_submission.ipynb"

def run():
    print("Pre-rendering outputs for:", NOTEBOOK_PATH)
    with open(NOTEBOOK_PATH, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # Shared execution namespace
    ns = {}
    
    # Custom display function to capture displayed objects
    captured_displays = []
    
    def custom_display(obj):
        if isinstance(obj, pd.DataFrame):
            captured_displays.append({
                "output_type": "display_data",
                "data": {
                    "text/plain": [obj.to_string() + "\n"],
                    "text/html": [obj.to_html(index=False, classes='table table-striped table-bordered') + "\n"]
                },
                "metadata": {}
            })
        elif isinstance(obj, str):
            captured_displays.append({
                "output_type": "stream",
                "name": "stdout",
                "text": [obj + "\n"]
            })
            
    ns['display'] = custom_display

    exec_count = 1
    for cell_idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] != 'code':
            continue

        src_code = ''.join(cell['source'])
        print(f"Executing cell {cell_idx} (Execution count: {exec_count})...")
        
        captured_displays = []
        stdout_buf = io.StringIO()
        
        # We handle plt.show() by monkey-patching it to capture the figure as base64
        captured_figures = []
        def custom_show():
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                buf = io.BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
                buf.seek(0)
                b64 = base64.b64encode(buf.read()).decode('utf-8')
                captured_figures.append({
                    "output_type": "display_data",
                    "data": {
                        "image/png": b64,
                        "text/plain": [f"<Figure size {fig.get_size_inches()} with {len(fig.axes)} Axes>\n"]
                    },
                    "metadata": {}
                })
            plt.close('all')

        ns['plt'] = plt
        plt.show = custom_show

        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stdout_buf):
            try:
                exec(src_code, ns)
            except Exception as e:
                print(f"Error in cell {cell_idx}: {e}")
                stdout_buf.write(f"\n[Execution Exception]: {e}\n")

        cell_outputs = []
        # 1. Stdout output
        std_val = stdout_buf.getvalue()
        if std_val:
            cell_outputs.append({
                "output_type": "stream",
                "name": "stdout",
                "text": [line + "\n" for line in std_val.split("\n") if line]
            })
            
        # 2. Captured display objects (DataFrames, etc.)
        for d in captured_displays:
            cell_outputs.append(d)

        # 3. Captured figures
        for fig_out in captured_figures:
            cell_outputs.append(fig_out)

        cell['execution_count'] = exec_count
        cell['outputs'] = cell_outputs
        exec_count += 1

    with open(NOTEBOOK_PATH, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=2)

    print("Notebook pre-rendering complete. File size:", os.path.getsize(NOTEBOOK_PATH), "bytes")

if __name__ == '__main__':
    run()
