"""Run on the desktop by scripts/deploy.sh once new code is there: restart the site and resume
every tournament that was running, on the new code."""
import subprocess

from server import runs

SITE = f"cd {runs.ROOT} && ~/.local/bin/uv run python -m server.app 2>&1 | tee runs/server.log"


def restart_site():
    if subprocess.run(["tmux", "has-session", "-t", "rally"], capture_output=True).returncode == 0:
        subprocess.run(["tmux", "respawn-pane", "-k", "-t", "rally", SITE], check=True)
    else:
        subprocess.run(["tmux", "new-session", "-d", "-s", "rally", SITE], check=True)


if __name__ == "__main__":
    left = runs.resume_after_deploy(restart_site)
    print("site restarted;", ", ".join(f"{n} resumed ({s} seasons left)" for n, s in left.items()) or "no tournaments running")
