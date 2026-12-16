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
export TORCH_COMPILE_DISABLE=1

REPO_DIR="${REPO_DIR:-/public/home/qianyj1/harry/lxh/resihp/resihp-reproduction}"
RUN_ROOT="${RUN_ROOT:-/public/home/qianyj1/harry/lxh/resihp/runs}"
IMAGE="${RESIHP_IMAGE:-42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146}"
IFACE="${RESIHP_IFACE:-eno1}"
STORE_IP=""

PHASE="login"
SCALE=""; JOBID=""; JOBIDS=""; NODELIST=""; NODES=""; PORT=0; TIMEOUT=1800; RDZV=""
HEAD_IP=""; RUN_DIR=""; SCRIPT=""; RANKS_PER_NODE=""

usage() {
    cat >&2 <<'USAGE'
usage: launch_dcu.sh --scale {2|8|16|32|64} --jobid JOBID --nodelist NODELIST --nodes N
                     [--port 0] [--timeout 1800] [--head-ip ADDR]
       launch_dcu.sh --world-size {32|64|128|256} --config TRAIN --faults FAULTS
                     --output-dir RUN (--jobid JOBID | --jobids J1,J2) --nodelist NODELIST [--dry-run]
env overrides: REPO_DIR RUN_ROOT RESIHP_IMAGE RESIHP_IFACE
               RESIHP_GROUP_WARMUP RESIHP_PG_DEVICE_ID RESIHP_SKIP_CONTAINER_CHECK
USAGE
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --world-size)      SCALE="$2"; [[ "$SCALE" =~ ^(32|64|128|256)$ ]] || usage; NODES=$((SCALE / 8)); E2E=1; shift 2 ;;
        --config)          export RESIHP_CONFIG="$2"; shift 2 ;;
        --faults|--failures) export RESIHP_FAULTS="$2"; shift 2 ;;
        --output-dir)      export RESIHP_RUN_DIR="$2"; shift 2 ;;
        --dry-run)         DRY=1; shift ;;
        --scale)           SCALE="$2"; shift 2 ;;
        --jobid)           JOBID="$2"; shift 2 ;;
        --jobids)          JOBIDS="$2"; shift 2 ;;
        --nodelist)        NODELIST="$2"; shift 2 ;;
        --nodes)           NODES="$2"; shift 2 ;;
        --port)            PORT="$2"; shift 2 ;;
        --rendezvous-dir)  RDZV="$2"; shift 2 ;;
        --timeout)         TIMEOUT="$2"; shift 2 ;;
        --head-ip)         HEAD_IP="$2"; shift 2 ;;
        --store-host)      STORE_IP="$2"; shift 2 ;;
        --phase)           PHASE="$2"; shift 2 ;;
        --run-dir)         RUN_DIR="$2"; shift 2 ;;
        --script)          SCRIPT="$2"; shift 2 ;;
        --ranks-per-node)  RANKS_PER_NODE="$2"; shift 2 ;;
        -h|--help)         usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
done

CONFIG="${RESIHP_CONFIG:-$REPO_DIR/configs/train_dcu_${SCALE}.json}"
FAILURES="${RESIHP_FAULTS:-$REPO_DIR/configs/failures_dcu_${SCALE}.json}"

# --- phase 1: the login node, which only submits -----------------------------------

if [ "$PHASE" = "login" ]; then
    [ -n "$SCALE" ] && [ -n "$JOBID$JOBIDS" ] && [ -n "$NODELIST" ] && [ -n "$NODES" ] || usage
    if [[ -n "$JOBIDS" ]]; then [[ -z "$JOBID" && ${E2E:-0} == 1 ]] || usage; fi
    unset RESIHP_COMPONENT_STAGE RESIHP_FAULT_RANK RESIHP_CLOCK
    if [[ ${E2E:-0} == 1 ]]; then
        [[ -n ${RESIHP_CONFIG:-} && -n ${RESIHP_FAULTS:-} && ${RESIHP_RUN_DIR:-} == /* ]] || usage
        RUN_DIR=$(realpath -m "$RESIHP_RUN_DIR")
        REPO_REAL=$(realpath "$REPO_DIR")
        [[ "$RUN_DIR" != "$REPO_REAL" && "$RUN_DIR" != "$REPO_REAL/"* ]] || usage
        MODE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["mode"])' "$RUN_DIR/configs/soft-spec.json")
        if [[ "$MODE" == ckpt_components ]]; then
            RESIHP_COMPONENT_STAGE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage"])' "$RUN_DIR/configs/soft-spec.json")
            export RESIHP_COMPONENT_STAGE
            # Reuse ordered node selection and local preflight. No SOFT dependency.
            MODE=atomic256
        fi
        if [[ -n "$JOBIDS" && -z ${RESIHP_COMPONENT_STAGE:-} ]]; then usage; fi
        if [[ "$MODE" != atomic256 ]]; then
            probe=("${PYTHON:-python3}" "${SOFT_REPO:-/public/home/qianyj1/harry/lxh/SOFT}/experiments/e2e_eval/preflight.py" "$JOBID" "$NODELIST" "$NODES" "$RUN_DIR")
        fi
        if [[ ${DRY:-0} == 1 ]]; then
            if [[ "$MODE" != atomic256 ]]; then "${probe[@]}" --dry-run < /dev/null; fi
            echo "$NODES nodes x 8 workers; config=$CONFIG faults=$FAILURES output=$RUN_DIR image=$IMAGE"
            exit 0
        fi
        python3 -m resihp.eval_preflight "$RUN_DIR" "$CONFIG" "$FAILURES" "$SCALE"
        if [[ -n "$JOBIDS" ]]; then
            export RESIHP_ATOMIC=1
            exec python3 -uB -m resihp.slurm_steps launch "$RUN_DIR" "$JOBIDS" "$NODELIST" "$TIMEOUT" < /dev/null
        fi
        if [[ "${MODE:-}" == atomic256 ]]; then
            python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); sys.exit(0 if (m["jobid"],",".join(m["ordered_nodes"])) == tuple(sys.argv[2:]) else "allocation differs from discovery")' "$RUN_DIR/launch.json" "$JOBID" "$NODELIST"
        elif ! "${probe[@]}" < /dev/null; then
            cp "$RUN_DIR/preflight/result.json" "$RUN_DIR/status.json"
            exit 1
        fi
    fi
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
    RUN_DIR="${RUN_DIR:-$RUN_ROOT/${SCALE}card-${JOBID}-$(date +%Y%m%d-%H%M%S)}"
    mkdir -p "$RUN_DIR/logs"
    RESIHP_ATTEMPT=0
fi

launch_step() {
    # Every launch, including an immediate checkpoint restart, has a private
    # endpoint. Never consume a previous controller's NFS publication.
    local attempt_dir="$RUN_DIR/attempts/$RESIHP_ATTEMPT" order="$RUN_DIR/nodelist.txt"
    # The login preflight looked up attempts/. Create it on the same
    # client before any remote writer can encounter a missing parent.
    if [[ -n ${RESIHP_RUN_DIR:-} ]]; then
        mkdir -p "$RUN_DIR/attempts" "$RUN_DIR/checkpoints"
        mkdir "$attempt_dir" "$attempt_dir/nodes" "$attempt_dir/events" "$attempt_dir/ranks"
    fi
    if [[ ${RESIHP_METHOD:-} == ckpt_restart ]]; then
        export RESIHP_ATTEMPT
        RDZV="$attempt_dir/rdzv"
        mkdir "$RDZV"
        order="$attempt_dir/nodelist.txt"
        PORT=0
    else
        RDZV=$(mktemp -d "$RUN_DIR/rdzv.XXXXXXXX")
    fi
    echo "run directory: $RUN_DIR"
    echo "scale $SCALE = $NODES nodes x $RANKS_PER_NODE ranks, store endpoint $RDZV/endpoint.json"

    STEP_ARGS=()
    if [[ -n ${RESIHP_RUN_DIR:-} ]]; then
        STEP_ARGS=(--kill-on-bad-exit=1)
        if [[ "${MODE:-}" == atomic256 ]]; then
            export RESIHP_ATOMIC=1
            tr ',' '\n' <<<"$NODELIST" > "$order"
        else
            scontrol show hostnames "$NODELIST" > "$RUN_DIR/nodelist.txt"
        fi
    fi
    if [[ -n ${RESIHP_CLOCK:-} && "$RESIHP_ATTEMPT" == 1 ]]; then
        python3 -B -m resihp.component_clock restart
    fi
    set +e
    trap ':' USR1
    srun "${STEP_ARGS[@]}" --jobid="$JOBID" --overlap --export=ALL \
         -w "$NODELIST" -N "$NODES" --ntasks-per-node=1 \
         bash "$SCRIPT" --phase node \
              --scale "$SCALE" --nodes "$NODES" --ranks-per-node "$RANKS_PER_NODE" \
              --port "$PORT" --rendezvous-dir "$RDZV" --timeout "$TIMEOUT" --run-dir "$RUN_DIR" \
              --script "$SCRIPT" ${HEAD_IP:+--head-ip "$HEAD_IP"} < /dev/null
    STATUS=$?
    trap - USR1
    set -e
    if [[ -n ${RESIHP_RUN_DIR:-} ]]; then
        # srun has drained the step. Require positive cleanup evidence even on
        # failure and keep the original nonzero exit code for diagnosis.
        # First look up the exact receipts after every writer has exited.
        if ! cmp -s "$RDZV/endpoint.json" "$RDZV/released.json"; then
            echo "TCPStore release not confirmed in $RDZV" >&2
            if (( STATUS == 0 )); then STATUS=1; fi
        fi
        for ((i=0; i<NODES; i++)); do
            if ! grep -qxE 'absent|removed' "$attempt_dir/nodes/$i.cleanup"; then
                echo "node $i: cleanup not confirmed" >&2
                if (( STATUS == 0 )); then STATUS=1; fi
            fi
        done
    fi
}

if [[ "$PHASE" == login ]]; then
    if [[ ${RESIHP_COMPONENT_STAGE:-} == m3[ab] ]]; then
        # The observer has no GPU and survives both generations. Place it
        # beside the old target so kill/poll and receipts use one host clock.
        RESIHP_FAULT_RANK=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["fault_rank"])' "$RUN_DIR/configs/soft-spec.json")
        [[ "$RESIHP_FAULT_RANK" =~ ^[1-9][0-9]*$ ]] && (( RESIHP_FAULT_RANK < SCALE )) || exit 2
        export RESIHP_FAULT_RANK
        IFS=',' read -ra hosts <<<"$NODELIST"
        # Receive the observer address over Slurm stdout. No NFS poll.
        exec {CLOCK_FD}< <(
            srun --jobid="$JOBID" --overlap --gres=none --export=ALL --ntasks=1 -N 1 \
                 -w "${hosts[RESIHP_FAULT_RANK / 8]}" python3 -uB -m resihp.component_clock observe "$IFACE" "$TIMEOUT" \
                 < /dev/null 2> "$RUN_DIR/observer.log"
        )
        CLOCK_PID=$!
        trap 'kill "$CLOCK_PID" 2>/dev/null || true; wait "$CLOCK_PID" || true' EXIT
        if ! IFS= read -r -t 120 RESIHP_CLOCK <&"$CLOCK_FD" ||
                [[ ! "$RESIHP_CLOCK" =~ ^[0-9.]+:[0-9]+$ ]]; then
            echo "No valid observer address from Slurm stdout, see observer.log" >&2
            exit 1
        fi
        exec {CLOCK_FD}<&-
        export RESIHP_CLOCK
        python3 -B -m resihp.component_clock probe
    fi
    launch_step
    if [[ ${RESIHP_METHOD:-} == ckpt_restart && "$STATUS" == 0 ]]; then
        # No next step until all old children, containers and the store have exited.
        if ! NODELIST=$(python3 -m resihp.ckpt_launch "$RUN_DIR"); then
            STATUS=1
        elif [[ -n "$NODELIST" ]]; then
            RESIHP_ATTEMPT=1
            IFS=',' read -ra hosts <<<"$NODELIST"
            NODES=${#hosts[@]}
            SCALE=$((NODES * RANKS_PER_NODE))
            launch_step
        fi
    fi
    if [[ -n ${RESIHP_CLOCK:-} && "$STATUS" == 0 ]]; then
        wait "$CLOCK_PID" || STATUS=1
        trap - EXIT
    fi
    if [[ -n ${RESIHP_RUN_DIR:-} ]]; then
        python3 -m resihp.eval_preflight --finish "$RUN_DIR" "$STATUS"
    fi
    echo "run directory: $RUN_DIR"
    echo "per-rank output: $RUN_DIR/logs/rank_*.out"
    exit "$STATUS"
fi

# --- phase 2: one task per compute node, outside the container ---------------------
#
# The ordered Slurm hostname locates a TCP listener that returns the live
# store port and the training interface address.

ATTEMPT_DIR="$RUN_DIR/attempts/${RESIHP_ATTEMPT:-0}"
if [ "$PHASE" = "node" ]; then
    RDZV="${RDZV:-$RUN_DIR}"
    NODE_ID="${SLURM_NODEID:-0}"
    if [[ ${RESIHP_ATOMIC:-0} == 1 ]]; then
        # Slurm's internal node indices need not follow the requested physical trace.
        order="$RUN_DIR/nodelist.txt"
        if [[ ${RESIHP_METHOD:-} == ckpt_restart ]]; then order="$ATTEMPT_DIR/nodelist.txt"; fi
        mapfile -t ordered < "$order"
        this_node=${SLURMD_NODENAME:-$(hostname -s)}
        NODE_ID=""
        for idx in "${!ordered[@]}"; do
            if [[ ${ordered[idx]} == "$this_node" ]]; then NODE_ID=$idx; break; fi
        done
        [[ -n "$NODE_ID" ]] || { echo "unexpected node $this_node" >&2; exit 2; }
    fi
    if [[ -z "$HEAD_IP" ]]; then
        if [[ ${RESIHP_ATOMIC:-0} != 1 ]]; then
            mapfile -t ordered < <(scontrol show hostnames "${SLURM_STEP_NODELIST:?}")
        fi
        HEAD_IP="${ordered[0]:?missing Slurm head hostname}"
        if [[ "$NODE_ID" == 0 ]]; then
            STORE_IP="$(ip -4 -o addr show "$IFACE" | awk 'NR == 1 {split($4, a, "/"); print a[1]}')"
            [[ -n "$STORE_IP" ]] || { echo "node 0 has no IPv4 on $IFACE" >&2; exit 1; }
        fi
    fi
    echo "node $NODE_ID ($(hostname)): bootstrap head $HEAD_IP"

    # The 811-shca fabric settings. Do NOT add NCCL_MIN_NCHANNELS=32 here: it is wrong
    # for this fabric. GLOO_SOCKET_IFNAME is as load-bearing as the NCCL ones -- the
    # world group is Gloo, and every recovery all_gather_object rides it.
    EXTRA_ENV=()
    if [[ -n ${RESIHP_RUN_DIR:-} ]]; then
        NODE_LOG="$ATTEMPT_DIR/nodes"
        mkdir -p "$NODE_LOG" "$RUN_DIR/checkpoints"
        [[ -w "$RUN_DIR/checkpoints" && -x "$RUN_DIR/checkpoints" ]] || {
            echo "node $NODE_ID: host cannot write to $RUN_DIR/checkpoints" >&2; exit 1; }
        CIDFILE="$NODE_LOG/$NODE_ID.cid"
        [[ ! -e "$CIDFILE" ]] || { echo "existing run container record"; exit 2; }
        # A fresh label prevents cleanup from acting on a foreign container.
        OWNER=$(cat /proc/sys/kernel/random/uuid)
        cleanup_node() {
            local rc=$? cid label remaining outcome=absent
            trap '' TERM INT USR1
            if [[ -n ${DOCKER_PID:-} ]]; then
                kill "$DOCKER_PID" 2>/dev/null || true
            fi
            if [[ -s "$CIDFILE" ]]; then
                read -r cid < "$CIDFILE" || true
                if [[ "$cid" =~ ^[a-f0-9]{64}$ ]] && label=$(docker inspect --format '{{index .Config.Labels "resihp.owner"}}' "$cid" 2>/dev/null); then
                    if [[ "$label" == "$OWNER" ]] && docker rm -f "$cid" >/dev/null; then outcome=removed; else outcome=failed; rc=1; fi
                fi
            fi
            if [[ -n ${DOCKER_PID:-} ]]; then wait "$DOCKER_PID" 2>/dev/null || true; fi
            if ! remaining=$(docker ps -aq --filter "label=resihp.owner=$OWNER") || [[ -n "$remaining" ]]; then
                echo "node $NODE_ID: could not confirm owned container exit" >&2
                outcome=failed
                rc=1
            fi
            if [[ "$NODE_ID" == 0 && -f "$RDZV/endpoint.json" ]]; then
                python3 "$REPO_DIR/resihp/rendezvous.py" "$RDZV" || rc=1
            fi
            echo "$outcome" > "$NODE_LOG/$NODE_ID.cleanup"
            exit "$rc"
        }
        trap cleanup_node EXIT
        trap 'exit 143' TERM INT USR1
        if [[ ${RESIHP_METHOD:-} == ckpt_restart && "$NODE_ID" == 0 ]]; then
            python3 -c 'import time; print(time.monotonic_ns())' > "$NODE_LOG/launch_ns"
        fi
        docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$IMAGE" > "$NODE_LOG/$NODE_ID.image"
    fi
    if [[ -n ${RESIHP_RUN_DIR:-} ]]; then
        EXTRA_ENV=(--cidfile "$CIDFILE" --label "resihp.owner=$OWNER" -e RESIHP_CONFIG -e RESIHP_FAULTS -e RESIHP_RUN_DIR -e RESIHP_IMAGE="$IMAGE"
                   -e LAUNCH_BACKEND=torchrun -e NU_DISABLE_SPLIT_GROUP=1 -e CUDA_DEVICE_MAX_CONNECTIONS=1
                   -e TOKENIZERS_PARALLELISM=false -e NU_RECOVERY_WAVE_MB="${NU_RECOVERY_WAVE_MB:-64}"
                   -e NU_RECOVERY_SYNC_WAVES="${NU_RECOVERY_SYNC_WAVES:-0}")
        EXTRA_ENV+=(-e RCCL_DELAY_UNLINK_SHM=1 -e NCCL_DEBUG -e NCCL_DEBUG_SUBSYS -e NU_PREALLOC_VRAM_GB)
        if [[ ${RESIHP_METHOD:-} == ckpt_restart ]]; then
            EXTRA_ENV+=(-e RESIHP_METHOD -e RESIHP_ATTEMPT)
            if [[ -n ${RESIHP_COMPONENT_STAGE:-} ]]; then
                EXTRA_ENV+=(-e RESIHP_COMPONENT_STAGE -e RESIHP_FAULT_RANK -e RESIHP_CLOCK)
            fi
        fi
    fi
    run_container() { exec docker run --rm --init "${EXTRA_ENV[@]}" --shm-size=64G --ipc=host --network=host \
        --ulimit memlock=-1:-1 \
        --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
        --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
        --group-add video --group-add render --privileged \
        -v /opt/hyhal:/opt/hyhal:ro \
        -v /public/home/qianyj1:/public/home/qianyj1 \
        -w "$REPO_DIR" -e REPO_DIR="$REPO_DIR" \
        -e SLURM_NODEID="$NODE_ID" \
        -e PYTHONUNBUFFERED=1 -e TORCH_COMPILE_DISABLE=1 \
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
             --port "$PORT" --rendezvous-dir "$RDZV" --timeout "$TIMEOUT" --run-dir "$RUN_DIR" \
             --head-ip "$HEAD_IP" --store-host "$STORE_IP" --script "$SCRIPT"; }
    if [[ -n ${RESIHP_RUN_DIR:-} ]]; then
        run_container &
        DOCKER_PID=$!
        status=0
        wait "$DOCKER_PID" || status=$?
        DOCKER_PID=""
        exit "$status"
    else
        run_container
    fi
    exit $?
fi

# --- phase 3: inside the container -------------------------------------------------

if [ "$PHASE" = "container" ]; then
    NODE_ID="${SLURM_NODEID:-0}"
    cd "$REPO_DIR"
    export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
    [[ -d "$RDZV" && -r "$RDZV" && -x "$RDZV" ]] || {
        echo "node $NODE_ID cannot access rendezvous directory $RDZV" >&2; exit 1; }
    if [[ "$NODE_ID" == 0 ]]; then
        [[ -w "$RDZV" ]] || { echo "cannot publish in $RDZV" >&2; exit 1; }
        (( BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1] >= 501 )) || {
            echo "head container requires Bash 5.1+ for wait -n -p" >&2; exit 1; }
    fi

    LOGS="$RUN_DIR/logs"
    CTRL="$RUN_DIR/controller.out"
    if [[ -n ${RESIHP_RUN_DIR:-} ]]; then
        LOGS="$ATTEMPT_DIR/ranks"
        CTRL="$ATTEMPT_DIR/controller.log"
        mkdir -p "$LOGS" "$ATTEMPT_DIR/nodes"
        export RESIHP_CHECKPOINT_PATH="$RUN_DIR/checkpoints/index.json"
        if [[ ${RESIHP_METHOD:-} == ckpt_restart ]]; then
            export RESIHP_CHECKPOINT_PATH="$RUN_DIR/checkpoints/iter_0000002/index.json"
        fi
        export TMPDIR="$ATTEMPT_DIR/nodes/tmp-$NODE_ID"
        mkdir -p "$TMPDIR"
        export PYTHONDONTWRITEBYTECODE=1
        # Bracket the existing imports without another interpreter or log open.
        DEVICE_PROBE=$(python3 -c 'import time; print("probe_start_ns", time.monotonic_ns())
import torch
assert torch.cuda.device_count() == 8 and torch.version.hip, "expected eight HIP devices"')
        if [[ ${RESIHP_COMPONENT_STAGE:-} == smoke ]]; then
            exec python3 -uB -m resihp.slurm_smoke "$RDZV" "$HEAD_IP" "$STORE_IP" "$NODE_ID"
        fi
        [[ -r "$CONFIG" && -r "$FAILURES" && -w "$RUN_DIR" ]]
        python3 -c 'import sys,json,os; assert os.access(json.load(open(sys.argv[1]))["cache"],os.R_OK)' "$CONFIG"
        { hostname; printf '%s\n' "$DEVICE_PROBE"
          python3 -c 'import atexit, time
atexit.register(lambda: print("probe_end_ns", time.monotonic_ns()))
import torch
print(torch.__version__, torch.version.hip)
print(torch.cuda.nccl.version())' || true
          cat /opt/dtk/version 2>/dev/null || true; ldconfig -p | grep -Ei "rccl|shca" || true; } > "$ATTEMPT_DIR/nodes/$NODE_ID.log"
    fi
    CONTROLLER_PID=""
    if [ "$NODE_ID" = "0" ]; then
        python3 -m resihp.cluster controller \
            --config "$CONFIG" --failures "$FAILURES" \
            --host "$HEAD_IP" --store-host "${STORE_IP:-$HEAD_IP}" --nodes "$NODES" \
            --port "$PORT" --rendezvous-dir "$RDZV" --timeout "$TIMEOUT" \
            > "$CTRL" 2>&1 &
        CONTROLLER_PID=$!
    fi

    set +e
    python3 -m resihp.cluster agent \
        --config "$CONFIG" --failures "$FAILURES" \
        --host "$HEAD_IP" --port "$PORT" --rendezvous-dir "$RDZV" \
        --node-id "$NODE_ID" --ranks-per-node "$RANKS_PER_NODE" \
        --log-dir "$LOGS" &
    AGENT_PID=$!
    if [ -n "$CONTROLLER_PID" ]; then
        # A failed controller cannot publish a usable endpoint. Stop only its
        # sibling, and reap both processes before the container exits.
        wait -n -p DONE "$CONTROLLER_PID" "$AGENT_PID"
        STATUS=$?
        OTHER=$CONTROLLER_PID
        if [[ "${DONE:-}" == "$CONTROLLER_PID" ]]; then OTHER=$AGENT_PID; fi
        if (( STATUS != 0 )); then kill "$OTHER" 2>/dev/null || true; fi
        wait "$OTHER"
        OTHER_STATUS=$?
        cat "$CTRL"
        if (( STATUS != 0 )); then exit "$STATUS"; fi
        exit "$OTHER_STATUS"
    fi
    wait "$AGENT_PID"
    exit $?
fi

echo "unknown phase: $PHASE" >&2
exit 2
