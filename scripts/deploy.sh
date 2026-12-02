#!/usr/bin/env bash
# Ship the working tree to the desktop: build the viewer, copy the code (removing files deleted
# here) and restart the site.
set -euo pipefail
HOST=${DEPLOY_HOST:?set DEPLOY_HOST to the desktop (its tailnet name or address)}
DIR=${DEPLOY_DIR:-Ben/ML/game-playing-agents}
cd "$(dirname "$0")/.."
(cd viewer && npm run build >/dev/null)
rsync -a --delete --exclude .venv --exclude node_modules --exclude runs --exclude .git --exclude .claude ./ "$HOST:$DIR/"
ssh "$HOST" "cd $DIR && .venv/bin/python -m server.deploy"
