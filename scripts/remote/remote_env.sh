# shellcheck shell=bash
# Shared prelude for every command run on the remote pipeline host (openpois-01).
#
# Sourced by stage_runner.sh, and sent inline ahead of each command by
# openpois-remote.sh. Deliberately not a login shell: ~/.profile on this host starts
# a new ssh-agent on every login, which a polling loop would pile up. So this file
# does the two things the login shell was needed for: mount EFS and activate conda.

set -o pipefail

OPENPOIS_REPO=~/efs-mount/repos/OpenPOIs

if ! mountpoint -q ~/efs-mount; then
    sudo mount -t nfs \
        -o nfsvers=4.1,rsize=1048576,wsize=1048576,hard,timeo=600,retrans=2,noresvport \
        172.31.24.184:/ ~/efs-mount
fi

# shellcheck disable=SC1090
source ~/miniforge3/etc/profile.d/conda.sh
# The env is missing until `openpois-remote.sh setup` has run once.
conda activate openpois 2> /dev/null || true
# Preload the env's libstdc++ so it wins over the system one. Needed on Ubuntu
# 22.04, whose libstdc++ stops at CXXABI_1.3.13 while scipy's extensions need
# 1.3.15. openpois-01 runs 24.04 since 2026-12-10, whose system libstdc++ has
# 1.3.15, and scipy imports with or without this; kept because it is harmless.
# Preload only that library: putting the env's lib/ on LD_LIBRARY_PATH also swaps
# in its OpenSSL, which breaks the system ssh that git fetch uses.
if [ "${CONDA_DEFAULT_ENV:-}" = openpois ]; then
    export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"
fi

# GitHub access for `git fetch` without the login shell's agent.
export GIT_SSH_COMMAND="ssh -i ~/.ssh/id_github -o IdentitiesOnly=yes"

cd "$OPENPOIS_REPO" || exit 1
