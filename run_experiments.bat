@echo off
cd /d "%~dp0"
python -m streamlit run experiment_dashboard.py --server.port 8502
