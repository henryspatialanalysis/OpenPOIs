# shellcheck shell=bash
# Shared prelude for every command run on the remote pipeline host (openpois-01).
#
# Sourced by stage_runner.sh, and sent inline ahead of each command by
# openpois-remote.sh. Deliberately not a login shell: ~/.profile on this host starts
# a new ssh-agent on every login, which a polling loop would pile up. So this file
# does the two things the login shell was needed for: mount EFS and put the project
# environment on PATH.

set -o pipefail

OPENPOIS_REPO=~/efs-mount/repos/OpenPOIs

if ! mountpoint -q ~/efs-mount; then
    sudo mount -t nfs \
        -o nfsvers=4.1,rsize=1048576,wsize=1048576,hard,timeo=600,retrans=2,noresvport \
        172.31.24.184:/ ~/efs-mount
fi

# uv, and the osmium and tippecanoe command-line tools (pixi global), live in the
# home folder. ~/.pixi/bin goes first so its osmium wins over the older /usr/bin one.
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"
# The project environment lives on local disk, not in the checkout on EFS: NFS is
# slow for thousands of small files, and uv can only hardlink from its cache on the
# same filesystem. uv sync and uv run read this variable.
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/openpois"
# Activate it so that a plain `python` in a stage command is the project's. It is
# missing until `openpois-remote.sh setup` has run once.
if [ -f "$UV_PROJECT_ENVIRONMENT/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$UV_PROJECT_ENVIRONMENT/bin/activate"
fi

# GitHub access for `git fetch` without the login shell's agent.
export GIT_SSH_COMMAND="ssh -i ~/.ssh/id_github -o IdentitiesOnly=yes"

cd "$OPENPOIS_REPO" || exit 1
