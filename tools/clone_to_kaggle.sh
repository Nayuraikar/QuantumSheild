#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 <git-repository-url> [destination]" >&2
    exit 2
fi

repository_url="$1"
destination="${2:-/kaggle/working/QuantumShield}"
if [[ -e "$destination" ]]; then
    echo "Destination already exists: $destination" >&2
    exit 1
fi

git clone "$repository_url" "$destination"
bash "$destination/tools/kaggle_setup.sh"
