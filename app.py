import runpy
from pathlib import Path


APP = Path(__file__).resolve().parent / "파이썬 프로젝트-r20611" / "main.py"
runpy.run_path(str(APP), run_name="__main__")
