@echo off
call conda activate PY312_HT
python screener.py --trend-stats --action any --side any
pause