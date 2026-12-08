#!/usr/bin/env bash
#
# Run the ResiHP fail-stop reproduction on the Slurm DCU cluster, one container per
# node, eight ranks per container.
#
# Run this on the LOGIN node. It reuses an already-allocated job via
# `srun --jobid ... --overlap` and starts one task per compute node; each task starts
# the container. The login node has no container runtime and never hosts the run: the
# controller and HEAD_IP both live on node 0, which is a compute node.
#
#   bash scripts/launch_dcu.sh --scale 64 --jobid 123456 --nodelist node[01-08] --nodes 8
#
# The scale IS the world size: configs/train_dcu_<scale>.json is tp*pp*dp = <scale>.
# Ranks are laid out node-major, so ranks 0-7 are node 0, 8-15 node 1, and so on;
# resihp.cluster hands each worker a LOCAL_RANK in [0, ranks-per-node).
#
# The script re-invokes itself twice -- once per node under srun, once inside the
# container -- so that nothing has to be quoted through a `bash -c`.

set -euo pipefail

REPO_DIR="${REPO_DIR:-/public/home/qianyj1/harry/lxh/resihp/resihp-reproduction}"
RUN_ROOT="${RUN_ROOT:-/public/home/qianyj1/harry/lxh/resihp/runs}"
IMAGE="${RESIHP_IMAGE:-42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146}"
IFACE="${RESIHP_IFACE:-eno1}"
#: How long node 0 waits for its own address to appear on the shared disk.
HEAD_IP_WAIT=120

PHASE="login"
SCALE=""; JOBID=""; NODELIST=""; NODES=""; PORT=29500; TIMEOUT=1800
HEAD_IP=""; RUN_DIR=""; SCRIPT=""; RANKS_PER_NODE=""

usage() {
    cat >&2 <<'USAGE'
usage: launch_dcu.sh --scale {2|8|16|32|64} --jobid JOBID --nodelist NODELIST --nodes N
                     [--port 29500] [--timeout 1800] [--head-ip ADDR]
env overrides: REPO_DIR RUN_ROOT RESIHP_IMAGE RESIHP_IFACE
               RESIHP_GROUP_WARMUP RESIHP_PG_DEVICE_ID RESIHP_SKIP_CONTAINER_CHECK
USAGE
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --scale)           SCALE="$2"; shift 2 ;;
        --jobid)           JOBID="$2"; shift 2 ;;
        --nodelist)        NODELIST="$2"; shift 2 ;;
        --nodes)           NODES="$2"; shift 2 ;;
        --port)            PORT="$2"; shift 2 ;;
        --timeout)         TIMEOUT="$2"; shift 2 ;;
        --head-ip)         HEAD_IP="$2"; shift 2 ;;
        --phase)           PHASE="$2"; shift 2 ;;
        --run-dir)         RUN_DIR="$2"; shift 2 ;;
        --script)          SCRIPT="$2"; shift 2 ;;
        --ranks-per-node)  RANKS_PER_NODE="$2"; shift 2 ;;
        -h|--help)         usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
done

CONFIG="$REPO_DIR/configs/train_dcu_${SCALE}.json"
FAILURES="$REPO_DIR/configs/failures_dcu_${SCALE}.json"

# --- phase 1: the login node, which only submits -----------------------------------

if [ "$PHASE" = "login" ]; then
    [ -n "$SCALE" ] && [ -n "$JOBID" ] && [ -n "$NODELIST" ] && [ -n "$NODES" ] || usage
    [ -f "$CONFIG" ] || { echo "no such config: $CONFIG" >&2; exit 2; }
    [ -f "$FAILURES" ] || { echo "no such failure schedule: $FAILURES" >&2; exit 2; }

    if [ $(( SCALE % NODES )) -ne 0 ]; then
        echo "scale $SCALE does not divide evenly over $NODES nodes" >&2
        exit 2
    fi
    RANKS_PER_NODE=$(( SCALE / NODES ))
    if [ "$RANKS_PER_NODE" -gt 8 ]; then
        echo "$RANKS_PER_NODE ranks per node, but a node holds 8 cards" >&2
        exit 2
    fi

    SCRIPT="$(readlink -f "$0")"
    RUN_DIR="$RUN_ROOT/${SCALE}card-${JOBID}-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$RUN_DIR/logs"
    echo "run directory: $RUN_DIR"
    echo "scale $SCALE = $NODES nodes x $RANKS_PER_NODE ranks, store port $PORT"

    srun --jobid="$JOBID" --overlap --export=ALL \
         -w "$NODELIST" -N "$NODES" --ntasks-per-node=1 \
         bash "$SCRIPT" --phase node \
              --scale "$SCALE" --nodes "$NODES" --ranks-per-node "$RANKS_PER_NODE" \
              --port "$PORT" --timeout "$TIMEOUT" --run-dir "$RUN_DIR" \
              --script "$SCRIPT" ${HEAD_IP:+--head-ip "$HEAD_IP"}
    STATUS=$?
    echo "run directory: $RUN_DIR"
    echo "per-rank output: $RUN_DIR/logs/rank_*.out"
    exit "$STATUS"
fi

# --- phase 2: one task per compute node, outside the container ---------------------
#
# The address handshake happens here, on the host, because the host is where `ip` and
# the interface live. The file is one line of fifteen bytes used once at startup; it is
# NOT a rendezvous store. Rendezvous is a TCPStore throughout (resihp/membership.py):
# a shared-disk FileStore locks up at this scale and is deliberately not used.

if [ "$PHASE" = "node" ]; then
    NODE_ID="${SLURM_NODEID:-0}"
    if [ -z "$HEAD_IP" ]; then
        if [ "$NODE_ID" = "0" ]; then
            MY_IP="$(ip -4 -o addr show "$IFACE" | awk '{print $4}' | cut -d/ -f1 | head -1)"
            [ -n "$MY_IP" ] || { echo "node 0 has no IPv4 on $IFACE" >&2; exit 1; }
            printf '%s\n' "$MY_IP" > "$RUN_DIR/head_ip.tmp"
            mv "$RUN_DIR/head_ip.tmp" "$RUN_DIR/head_ip"
        fi
        for _ in $(seq 1 "$HEAD_IP_WAIT"); do
            [ -s "$RUN_DIR/head_ip" ] && break
            sleep 1
        done
        [ -s "$RUN_DIR/head_ip" ] || {
            echo "node $NODE_ID: no head address after ${HEAD_IP_WAIT}s" >&2; exit 1; }
        HEAD_IP="$(cat "$RUN_DIR/head_ip")"
    fi
    echo "node $NODE_ID ($(hostname)): head $HEAD_IP:$PORT"

    # The 811-shca fabric settings. Do NOT add NCCL_MIN_NCHANNELS=32 here: it is wrong
    # for this fabric. GLOO_SOCKET_IFNAME is as load-bearing as the NCCL ones -- the
    # world group is Gloo, and every recovery all_gather_object rides it.
    exec docker run --rm --shm-size=64G --ipc=host --network=host \
        --ulimit memlock=-1:-1 \
        --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
        --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
        --group-add video --group-add render --privileged \
        -v /opt/hyhal:/opt/hyhal:ro \
        -v /public/home/qianyj1:/public/home/qianyj1 \
        -w "$REPO_DIR" \
        -e SLURM_NODEID="$NODE_ID" \
        -e PYTHONUNBUFFERED=1 \
        -e NCCL_IB_HCA="shca_0:1,shca_1:1,shca_2:1,shca_3:1" \
        -e NCCL_PXN_DISABLE=0 \
        -e NCCL_PLUGIN_P2P=ib \
        -e NCCL_SOCKET_IFNAME="$IFACE" \
        -e GLOO_SOCKET_IFNAME="$IFACE" \
        -e NCCL_NET_PLUGIN=shca \
        -e RCCL_PXN_GPU_BALANCE=1 \
        -e SHCA_DEBUG_MASK=0 \
        -e SHCA_CMR_LOG_LEVEL=1 \
        -e UCX_IB_NUM_PATHS=1 \
        -e HSA_FORCE_FINE_GRAIN_PCIE=1 \
        -e OMP_NUM_THREADS=1 \
        -e RESIHP_CHECKPOINT_PATH="$RUN_DIR/checkpoint.pt" \
        -e RESIHP_GROUP_WARMUP="${RESIHP_GROUP_WARMUP:-1}" \
        -e RESIHP_PG_DEVICE_ID="${RESIHP_PG_DEVICE_ID:-0}" \
        -e RESIHP_SKIP_CONTAINER_CHECK="${RESIHP_SKIP_CONTAINER_CHECK:-0}" \
        "$IMAGE" \
        bash "$SCRIPT" --phase container \
             --scale "$SCALE" --nodes "$NODES" --ranks-per-node "$RANKS_PER_NODE" \
             --port "$PORT" --timeout "$TIMEOUT" --run-dir "$RUN_DIR" \
             --head-ip "$HEAD_IP" --script "$SCRIPT"
fi

# --- phase 3: inside the container -------------------------------------------------

if [ "$PHASE" = "container" ]; then
    NODE_ID="${SLURM_NODEID:-0}"
    cd "$REPO_DIR"
    export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

    CONTROLLER_PID=""
    if [ "$NODE_ID" = "0" ]; then
        python3 -m resihp.cluster controller \
            --config "$CONFIG" --failures "$FAILURES" \
            --host "$HEAD_IP" --port "$PORT" --timeout "$TIMEOUT" \
            > "$RUN_DIR/controller.out" 2>&1 &
        CONTROLLER_PID=$!
    fi

    set +e
    python3 -m resihp.cluster agent \
        --config "$CONFIG" --failures "$FAILURES" \
        --host "$HEAD_IP" --port "$PORT" \
        --node-id "$NODE_ID" --ranks-per-node "$RANKS_PER_NODE" \
        --log-dir "$RUN_DIR/logs"
    AGENT_STATUS=$?
    set -e

    if [ -n "$CONTROLLER_PID" ]; then
        set +e
        wait "$CONTROLLER_PID"
        CONTROLLER_STATUS=$?
        set -e
        cat "$RUN_DIR/controller.out"
        exit "$CONTROLLER_STATUS"
    fi
    exit "$AGENT_STATUS"
fi

echo "unknown phase: $PHASE" >&2
exit 2
