#!/usr/bin/env bash
# Ship the working tree to the desktop: build the viewer, copy the code, restart the site and resume
# every running tournament on the new code (each loses only the season it was playing).
set -euo pipefail
HOST=${DEPLOY_HOST:-100.125.113.116}
DIR=${DEPLOY_DIR:-Ben/ML/game-playing-agents}
cd "$(dirname "$0")/.."
(cd viewer && npm run build >/dev/null)
v=$(git rev-parse --short HEAD)
git diff --quiet HEAD || v="$v+changes"
echo "$v" > CODE_VERSION
rsync -a --exclude .venv --exclude node_modules --exclude runs --exclude .git --exclude .claude ./ "$HOST:$DIR/"
ssh "$HOST" "cd $DIR && .venv/bin/python -m server.deploy"
