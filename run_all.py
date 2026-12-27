"""Runs the whole analysis from the forecasts in forecasts/ and rebuilds results/ and figures/. Takes about one minute."""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
STEPS = [["uncertainty_analysis.py", "forecasts/archived.csv", "results/archived"],
         ["uncertainty_analysis.py", "forecasts/exante.csv", "results/exante", "1"],
         ["fig1_workflow.py"], ["fig2_to_fig6.py"], ["fig7_dashboard.py"]]
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
for name, *args in STEPS:
    print(">", name, *args, flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "analysis", name), *args], cwd=ROOT, check=True)
