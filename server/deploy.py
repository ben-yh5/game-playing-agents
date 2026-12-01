"""Run on the desktop by scripts/deploy.sh once new code is there: restart the site, and re-rate
the bot pools in the background (the sim may have changed)."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = f"cd {ROOT} && ~/.local/bin/uv run python -m server.app 2>&1 | tee runs/server.log"

if __name__ == "__main__":
    if subprocess.run(["tmux", "has-session", "-t", "rally"], capture_output=True).returncode == 0:
        subprocess.run(["tmux", "respawn-pane", "-k", "-t", "rally", SITE], check=True)
    else:
        subprocess.run(["tmux", "new-session", "-d", "-s", "rally", SITE], check=True)
    log = open(ROOT / "runs" / "pool.log", "a")
    subprocess.Popen([str(ROOT / ".venv" / "bin" / "python"), "-m", "server.pool"], cwd=ROOT, stdout=log,
                     stderr=subprocess.STDOUT, start_new_session=True)
    print("site restarted; rating the bot pools in the background (runs/pool.log)")
