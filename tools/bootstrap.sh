#!/usr/bin/env bash
# Install the open chip tools this study uses on a fresh Ubuntu 24.04 machine.
#
#   tools/bootstrap.sh            simulators, Yosys, Python packages, Docker daemon, ORFS image
#   tools/bootstrap.sh --no-pnr   skip the Docker daemon and the place-and-route image
#
# Simulators and Yosys come from apt. Place and route runs inside the openroad/orfs image,
# as in the Inkling 2 Small study. Work files go to $BONSAI_SCRATCH, never into the repo.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SCRATCH="${BONSAI_SCRATCH:-/home/user/scratch/bonsai}"
IMAGE="${BONSAI_ORFS_IMAGE:-openroad/orfs:latest}"
mkdir -p "$SCRATCH"

have() { command -v "$1" >/dev/null 2>&1; }

if ! have verilator || ! have iverilog || ! have yosys; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq verilator iverilog yosys
fi

python3 -m pip install -q --root-user-action=ignore -r "$HERE/../requirements.txt"

if [ "${1:-}" != "--no-pnr" ]; then
  if ! docker info >/dev/null 2>&1; then
    mkdir -p "$SCRATCH/docker"
    nohup dockerd --data-root "$SCRATCH/docker/data" >"$SCRATCH/docker/dockerd.log" 2>&1 &
    for _ in $(seq 60); do
      docker info >/dev/null 2>&1 && break
      sleep 1
    done
  fi
  docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull -q "$IMAGE"
fi

echo "verilator: $(verilator --version 2>/dev/null | head -1)"
echo "iverilog:  $(iverilog -V 2>/dev/null | head -1)"
echo "yosys:     $(yosys -V 2>/dev/null | head -1)"
if [ "${1:-}" != "--no-pnr" ]; then
  echo "orfs:      $(docker image inspect "$IMAGE" --format '{{index .RepoDigests 0}}' 2>/dev/null || echo missing)"
fi
