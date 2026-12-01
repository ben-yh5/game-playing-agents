"""Run on the desktop by scripts/deploy.sh once new code is there: restart the site, and re-rate
the bot pools in the background if the sim or the bots changed."""
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = f"cd {ROOT} && ~/.local/bin/uv run python -m server.app 2>&1 | tee runs/server.log"

if __name__ == "__main__":
    if subprocess.run(["tmux", "has-session", "-t", "rally"], capture_output=True).returncode == 0:
        subprocess.run(["tmux", "respawn-pane", "-k", "-t", "rally", SITE], check=True)
    else:
        subprocess.run(["tmux", "new-session", "-d", "-s", "rally", SITE], check=True)
    sources = sorted([*(ROOT / "sim").glob("*.py"), *(ROOT / "sim").glob("*.json"),
                      ROOT / "server" / "bots.py", ROOT / "server" / "rate.py"])
    code = hashlib.sha256(b"".join(f.read_bytes() for f in sources)).hexdigest()
    stamp = ROOT / "runs" / "pool" / "code"
    if stamp.exists() and stamp.read_text() == code:
        print("site restarted; the bot pools are up to date")
    else:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        log = open(ROOT / "runs" / "pool.log", "a")
        subprocess.Popen(f"{ROOT}/.venv/bin/python -m server.pool && echo {code} > {stamp}", shell=True, cwd=ROOT,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print("site restarted; rating the bot pools in the background (runs/pool.log)")
