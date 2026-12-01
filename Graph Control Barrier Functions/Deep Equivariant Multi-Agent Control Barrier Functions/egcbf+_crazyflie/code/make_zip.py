"""Build gcbfplus_egcbf.zip (code only) for upload as a Kaggle dataset:  python kaggle/make_zip.py"""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(ROOT), "egcbf-crazyflie_code.zip")
SKIP_DIRS = {".git", "logs", "pretrained", "wandb", "__pycache__", ".pytest_cache", "media", "results", "docs"}

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            if f.endswith((".py", ".md", ".yaml", ".txt", ".ipynb")):
                full = os.path.join(d, f)
                z.write(full, os.path.join("gcbfplus", os.path.relpath(full, ROOT)))
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")
