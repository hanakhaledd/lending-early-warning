"""Launcher for Streamlit Community Cloud. The dashboard code is in dashboard/; this file only starts it,
so the published app keeps the same main file (app_v4.py) and the same address."""
import os, runpy, sys

DASH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard")
if DASH not in sys.path:
    sys.path.insert(0, DASH)
runpy.run_path(os.path.join(DASH, "app_v4.py"), run_name="__main__")
