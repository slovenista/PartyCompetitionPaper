import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent / "scripts"
ETAPES = ["analyse_A/analyse_A.py", "analyse_A/robustesse_A.py", "analyse_A/complements_A.py", "analyse_B/analyse_B.py",
          "analyse_A/figures/*.py", "analyse_B/figures/*.py",
          "analyse_A/controles/*.py", "analyse_B/controles/*.py"]

for etape in ETAPES:
    for script in sorted(SCRIPTS.glob(etape)):
        print(script.relative_to(SCRIPTS), flush=True)
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-W", "ignore", script], check=True)
