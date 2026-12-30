#!/usr/bin/env bash
# board_bench.sh: run one HBM safely on any of the BPU boards in ~/.horizon/.env.board & boards.json:
#   - Dedicated J6P Matrix B (1G):  10.64.32.229 (/map/oe-skill-test, 2 GiB ION, 25G /map)
#   - Dedicated J6P Matrix B (10G): 10.64.32.237 (/tmp, 10 GiB ION, 1G NIC; /map ~2.6G - do not write /map)
#   - Dedicated J6P Matrix B:       10.103.122.129 (/map/oe-skill-test, 2 GiB ION, 19G free)
#   - Dedicated J6P Matrix B (16G): 10.64.32.115 (/map/oe-skill-test, 16 GiB ION, >2 GiB HBM)
#   - Dedicated J6P Matrix B:       10.64.32.232 (/map/oe-skill-test, 2 GiB ION, 25G /map)
#   - Dedicated J6P:                10.64.61.147 (/map/oe-skill-test, 2 GiB ION)
#   - Large-ION J6P (5G NIC):       10.68.6.101  (/userdata/oe-skill-test, 5.79 GiB ION)
#   - Dedicated J6M Matrix V1.1:    10.64.32.91  (/map/oe-skill-test, 1 core nash-m, 1.62 GiB ION, 24G /map)
#   - Dedicated J6M Matrix V1.1:    10.64.32.86  (/map/oe-skill-test, 1 core nash-m, 1.62 GiB ION, 11G /map)
#   - Dedicated J6M Matrix V1.1:    10.64.32.90  (/map/oe-skill-test, 1 core nash-m, 1.62 GiB ION, 7.4G /map)
#   - Dedicated J6H Matrix B:       10.103.43.130 (/map/oe-skill-test, 3-core nash-h, 2 GiB ION, 25G /map)
#   - Dedicated J6H Matrix B:       10.64.32.133  (/map/oe-skill-test, 3-core nash-h, 2 GiB ION, 24G /map)
#   - Dedicated J6H Matrix B:       10.103.43.129 (/map/oe-skill-test, 3-core nash-h, 2 GiB ION, /map 5.9G free)
#   - Shared Office J6P:            10.64.61.25  (/tmp, 8 GiB ION, mandatory 120s idle guard)
#   - Shared Office S6P:            10.103.122.120 (/tmp, 45 GiB ION, mandatory 120s idle guard)
# Supports `--board auto` (with optional `--chip j6p|j6h|j6m|s6p` and `--min-ion-gb <G>`) to auto-select
# an idle healthy board from the pool via `board_pool.py` (for new runs; keep same board for A/B!).
#
# Also queries live BPU clock frequency from /sys/devices/system/bpu/bpu*/devfreq/*/cur_freq
# and writes structured `board_meta.json` into `--out` so higher-clock J6P variants and S6P
# dynamically scale theoretical & microbenchmark TOPS ceilings.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BOARD=""; HBM=""; MODEL=""; CORES=""; INPUTS=""; RUNNER=""; OUT=""
RUNS=5; HWPERF=1; TAG="bench"; SSH_USER=""; IDLE_WAIT=1800; IDLE_SPAN=""
REMOTE_ROOT=""; KEEP_REMOTE=0; TIMING_N=22; FETCH_HWPERF=1
AUTO_CHIP="j6p"; MIN_ION_GB="0"; LEASE_TTL=1800; LEASE_TOKEN=""
CLAIMED_LOCAL_LEASE=0; REMOTE_LEASE_FILE="/tmp/.bpu_board_pool.lease"
REMOTE_LEASE_CLAIMED=0; BOARD_DIR_CREATED=0; D=""

die() { echo "ERROR: $*" >&2; exit 1; }
need() { [ -n "${!1:-}" ] || die "missing --$2"; }
need_pos_int() {
  case "${1:-}" in ''|*[!0-9]*) die "invalid integer for --$2: '${1:-}'";; esac
  [ "$1" -gt 0 ] || die "--$2 must be > 0 (got '$1')"
}
need_nonneg_int() {
  case "${1:-}" in ''|*[!0-9]*) die "invalid non-negative integer for --$2: '${1:-}'";; esac
}
check_safe_path_token() {
  local val="$1" label="$2"
  case "$val" in
    ""|*"'"*|*'"'*|*'$('*|*'`'*|*';'*|*'|'*|*'&'*|*' '*|*$'\t'*|*$'\n'*) die "unsafe characters in $label: $val";;
    */../*|*/..|../*|..) die "path traversal '..' disallowed in $label: $val";;
  esac
}

ORIG_ARGS=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --board) BOARD=$2; shift 2;;
    --chip) AUTO_CHIP=$2; shift 2;;
    --min-ion-gb) MIN_ION_GB=$2; shift 2;;
    --hbm) HBM=$2; shift 2;;
    --model) MODEL=$2; shift 2;;
    --cores) CORES=$2; shift 2;;
    --inputs) INPUTS=$2; shift 2;;
    --runner-dir) RUNNER=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --runs) RUNS=$2; shift 2;;
    --hwperf) HWPERF=$2; shift 2;;
    --tag) TAG=$2; shift 2;;
    --ssh-user) SSH_USER=$2; shift 2;;
    --idle-wait) IDLE_WAIT=$2; shift 2;;
    --idle-span) IDLE_SPAN=$2; shift 2;;
    --remote-root) REMOTE_ROOT=$2; shift 2;;
    --timing-n) TIMING_N=$2; shift 2;;
    --keep-remote) KEEP_REMOTE=$2; shift 2;;
    --fetch-hwperf) FETCH_HWPERF=$2; shift 2;;
    --lease-ttl) LEASE_TTL=$2; shift 2;;
    -h|--help) sed -n '2,16p' "$0"; exit 0;;
    *) die "unknown argument $1";;
  esac
done

need BOARD board; need HBM hbm; need MODEL model; need CORES cores
need INPUTS inputs; need RUNNER runner-dir; need OUT out
need_pos_int "$RUNS" runs
need_pos_int "$TIMING_N" timing-n
need_pos_int "$LEASE_TTL" lease-ttl
need_nonneg_int "$IDLE_WAIT" idle-wait
need_nonneg_int "$HWPERF" hwperf
need_nonneg_int "$KEEP_REMOTE" keep-remote
need_nonneg_int "$FETCH_HWPERF" fetch-hwperf
[ -z "$IDLE_SPAN" ] || need_nonneg_int "$IDLE_SPAN" idle-span
[ -z "$SSH_USER" ] || case "$SSH_USER" in *[!A-Za-z0-9_.-]*) die "unsafe --ssh-user: $SSH_USER";; esac
[ -z "$REMOTE_ROOT" ] || check_safe_path_token "$REMOTE_ROOT" "--remote-root"
[ -f "$HBM" ] || die "HBM not found: $HBM"
[ -d "$RUNNER" ] || die "runner dir not found: $RUNNER"
[ -d "$INPUTS" ] || [ -f "$INPUTS" ] || die "--inputs must be a directory or a list file"
case "$MODEL$CORES" in *[!A-Za-z0-9_,.-]*) die "model/cores contain unexpected characters";; esac
mkdir -p "$OUT"

SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15 -o ConnectTimeout=10)
rssh() { ssh "${SSH_OPTS[@]}" "$SSH_USER@$BOARD" "$@"; }
rscp() { scp "${SSH_OPTS[@]}" "$@"; }

cleanup_on_exit() {
  local rc=$?
  set +e
  if [ "$BOARD_DIR_CREATED" = "1" ] && [ -n "${D:-}" ] && [ -n "${BOARD:-}" ] && [ -n "${SSH_USER:-}" ]; then
    ssh "${SSH_OPTS[@]}" "$SSH_USER@$BOARD" "touch '$D/.stopmon'" >/dev/null 2>&1 || true
    if [ "$KEEP_REMOTE" = "0" ]; then
      ssh "${SSH_OPTS[@]}" "$SSH_USER@$BOARD" "case '$D' in /tmp/*_bpu_*_*|/map/*/*_bpu_*_*|/userdata/*/*_bpu_*_*) [ -d '$D' ] && rm -rf -- '$D';; esac" >/dev/null 2>&1 || true
    fi
  fi
  if [ "$REMOTE_LEASE_CLAIMED" = "1" ] && [ -n "${LEASE_TOKEN:-}" ] && [ -n "${BOARD:-}" ] && [ -n "${SSH_USER:-}" ]; then
    ssh "${SSH_OPTS[@]}" "$SSH_USER@$BOARD" "if [ -f '$REMOTE_LEASE_FILE' ] && grep -qx 'token=$LEASE_TOKEN' '$REMOTE_LEASE_FILE' 2>/dev/null; then rm -f '$REMOTE_LEASE_FILE'; fi" >/dev/null 2>&1 || true
  fi
  if [ "$CLAIMED_LOCAL_LEASE" = "1" ] && [ -n "${BOARD:-}" ]; then
    python3 -I "$SCRIPT_DIR/board_pool.py" release --board "$BOARD" --token "$LEASE_TOKEN" >/dev/null 2>&1 || true
  fi
  exit "$rc"
}
trap cleanup_on_exit EXIT INT TERM

if [ "$BOARD" = "auto" ]; then
  if [ "$MIN_ION_GB" = "0" ]; then
    # Estimate required ION carveout conservatively (~2.5x HBM file size, floored at 0.5 GiB)
    MIN_ION_GB=$(python3 -I - "$HBM" <<'PY'
import os, sys
sz_gb = os.path.getsize(sys.argv[1]) / float(1024 ** 3)
print(f"{max(0.5, round(sz_gb * 2.5, 2))}")
PY
)
  fi
  LEASE_TOKEN="bench_$$_$(date +%s)"
  BOARD=$(python3 -I "$SCRIPT_DIR/board_pool.py" pick \
    --chip "$AUTO_CHIP" --min-ion-gb "$MIN_ION_GB" --min-disk-gb 2.0 \
    --claim-ttl "$LEASE_TTL" --lease-token "$LEASE_TOKEN" --holder "${USER:-user}@${HOSTNAME:-host}:$$") \
    || die "board_pool.py auto-pick failed for chip=$AUTO_CHIP min_ion_gb=$MIN_ION_GB"
  CLAIMED_LOCAL_LEASE=1
  echo "auto-selected board=$BOARD (chip=$AUTO_CHIP min_ion_gb=$MIN_ION_GB lease_token=$LEASE_TOKEN ttl=${LEASE_TTL}s)"
fi

# Validate explicit BOARD IP format (after --board auto resolution)
case "$BOARD" in
  [0-9]*.[0-9]*.[0-9]*.[0-9]*)
    case "$BOARD" in *[!0-9.]*) die "invalid --board IP: $BOARD";; esac
    ;;
  *) die "invalid --board IP: $BOARD";;
esac

# HWPERF-04: Always serialize execution under host+remote `board_lock.py` unless already locked by parent
if [ "${_BPU_BOARD_BENCH_LOCKED:-0}" != "1" ]; then
  _REEXEC_ARGS=()
  _skip_next=0
  for _arg in "${ORIG_ARGS[@]}"; do
    if [ "$_skip_next" = "1" ]; then
      _skip_next=0
      continue
    fi
    if [ "$_arg" = "--board" ]; then
      _skip_next=1
      continue
    fi
    _REEXEC_ARGS+=("$_arg")
  done
  _LOCK_USER="${SSH_USER:-root}"
  if _U_EX=$(python3 -I "$SCRIPT_DIR/chip_specs.py" --board "$BOARD" --shell-exports 2>/dev/null); then
    _TMP_USER=$(printf '%s\n' "$_U_EX" | sed -n "s/^BOARD_SSH_USER=//p" | tr -d "'\"")
    [ -n "${SSH_USER:-}" ] || [ -z "$_TMP_USER" ] || _LOCK_USER="$_TMP_USER"
  fi
  exec env _BPU_BOARD_BENCH_LOCKED=1 python3 -I "$SCRIPT_DIR/board_lock.py" run \
    --board "$BOARD" --campaign "board_bench" --model "$MODEL" --label "$TAG" \
    --ssh-user "$_LOCK_USER" --remote-lease -- "$0" --board "$BOARD" "${_REEXEC_ARGS[@]}"
fi

# Resolve board defaults from ~/.horizon/.env.board via chip_specs.py (HWPERF-03: fail closed on unknown board)
CHIP_KEY=""; BOARD_SSH_USER=""; BOARD_IS_SHARED=""; BOARD_IDLE_SPAN=""; BOARD_BASE_WORKDIR=""; MARCH_PERF=""; BOARD_NUM_CORES=""
EXPORTS=$(python3 -I "$SCRIPT_DIR/chip_specs.py" --board "$BOARD" --shell-exports) \
  || die "chip_specs.py failed to resolve board '$BOARD' (unknown board or invalid config)"
eval "$EXPORTS"
[ -n "${BOARD_NUM_CORES:-}" ] || die "chip_specs.py did not provide BOARD_NUM_CORES for board $BOARD"
_core_cnt=0
IFS=',' read -r -a _core_arr <<< "$CORES"
for _c in "${_core_arr[@]}"; do
  [ -n "$_c" ] || die "empty core index in --cores '$CORES'"
  case "$_c" in *[!0-9]*) die "non-numeric core index '$_c' in --cores '$CORES' for board $BOARD (chip=$CHIP_KEY, num_cores=$BOARD_NUM_CORES)";; esac
  [ "$_c" -lt "$BOARD_NUM_CORES" ] || die "core index '$_c' out of range for board $BOARD (chip=$CHIP_KEY, num_cores=$BOARD_NUM_CORES; valid: 0..$((BOARD_NUM_CORES - 1)))"
  _core_cnt=$((_core_cnt + 1))
done
[ "$_core_cnt" -le "$BOARD_NUM_CORES" ] || die "core count $_core_cnt exceeds BOARD_NUM_CORES=$BOARD_NUM_CORES for board $BOARD (chip=$CHIP_KEY)"
[ "$_core_cnt" -gt 0 ] || die "no core index specified in --cores '$CORES'"
[ -n "$SSH_USER" ] || SSH_USER="$BOARD_SSH_USER"
case "$SSH_USER" in *[!A-Za-z0-9_.-]*) die "unsafe resolved ssh_user: $SSH_USER";; esac
[ -n "$IDLE_SPAN" ] || IDLE_SPAN="$BOARD_IDLE_SPAN"
need_nonneg_int "$IDLE_SPAN" idle-span
[ -n "$REMOTE_ROOT" ] || REMOTE_ROOT="$BOARD_BASE_WORKDIR"
# HWPERF-03: Route REMOTE_ROOT through board_lock.resolve_remote_root() to enforce .101/.237/.25/.120 /map guards
REMOTE_ROOT=$(python3 -I "$SCRIPT_DIR/board_lock.py" resolve-root --board "$BOARD" --requested-root "$REMOTE_ROOT") \
  || die "failed to resolve safe remote root for board $BOARD"
check_safe_path_token "$REMOTE_ROOT" "REMOTE_ROOT"

rssh true || die "cannot ssh to $SSH_USER@$BOARD (key auth required)"

RUSER=$(rssh 'id -un')
case "$RUSER" in ''|*[!A-Za-z0-9_.-]*) die "unexpected remote username: $RUSER";; esac
TS=$(date +%Y%m%d_%H%M%S)
SAFE_TAG=$(printf '%s' "$TAG" | tr -c 'A-Za-z0-9_.-' '_')
D="${REMOTE_ROOT%/}/${RUSER}_bpu_${SAFE_TAG}_${TS}"
check_safe_path_token "$D" "remote dir D"
case "$D" in
  /tmp/*_bpu_*_*|/map/*/*_bpu_*_*|/userdata/*/*_bpu_*_*) ;;
  *) die "unsafe remote dir $D (expected under /tmp, /map/*, or /userdata/*)";;
esac
echo "board=$BOARD chip=$CHIP_KEY shared=$BOARD_IS_SHARED idle_span=${IDLE_SPAN}s remote_dir=$D"

# ---------------------------------------------------------------- input list
LIST="$OUT/inputs.list"
if [ -d "$INPUTS" ]; then
  if [ -f "$INPUTS/inputs.txt" ]; then cp "$INPUTS/inputs.txt" "$LIST"; else (cd "$INPUTS" && ls -1p | grep -v '/$' | grep -v '^inputs.txt$') > "$LIST"; fi
  SRC_DIR="$INPUTS"
else
  cp "$INPUTS" "$LIST"; SRC_DIR=$(cd "$(dirname "$INPUTS")" && pwd)
fi
[ -s "$LIST" ] || die "input list is empty"
while IFS= read -r f; do [ -f "$SRC_DIR/$f" ] || die "input not found: $SRC_DIR/$f"; done < "$LIST"

# ---------------------------------------------------------------- runner layout
if [ -x "$RUNNER/bin/hbrt4-run-model-nash" ]; then RBIN="$RUNNER/bin"; RLIB="$RUNNER/lib"
elif [ -x "$RUNNER/hbrt4-run-model-nash" ]; then RBIN="$RUNNER"; RLIB="$RUNNER"
else die "hbrt4-run-model-nash not found under $RUNNER"; fi
RUNNER_FILES=("$RBIN/hbrt4-run-model-nash")
for so in "$RLIB"/*.so*; do [ -e "$so" ] && RUNNER_FILES+=("$so"); done

# ---------------------------------------------------------------- free space & mkdir
rssh "mkdir -p '$REMOTE_ROOT'" || die "cannot create base workdir $REMOTE_ROOT on board"
NEED_KB=$(( $(du -sk "$HBM" | cut -f1) + $(du -sk "$SRC_DIR" | cut -f1) + RUNS * 130000 + 1048576 ))
FREE_KB=$(rssh "df -k '$REMOTE_ROOT' | awk 'NR==2{print \$4}'")
[ "${FREE_KB:-0}" -ge "$NEED_KB" ] || die "board $REMOTE_ROOT free ${FREE_KB} KB < required ${NEED_KB} KB"
echo "board $REMOTE_ROOT free ${FREE_KB} KB, required ${NEED_KB} KB"

rssh "mkdir -p '$D/rt' '$D/model/in' '$D/logs'" || die "mkdir $D on board failed"
BOARD_DIR_CREATED=1

# ---------------------------------------------------------------- remote helper scripts
# Unified BPU-active process detection regex (matches board_pool.py; excludes zombie & non-BPU python daemons)
rssh "cat > '$D/idle_once.sh'" <<'EOS'
#!/bin/sh
busy=""; us=""
for b in /sys/devices/system/bpu/bpu*; do
  [ -d "$b" ] || continue
  bname=$(basename "$b")
  r=$(cat "$b/ratio" 2>/dev/null); [ -z "$r" ] || [ "$r" = "0" ] || busy="$busy ${bname}.ratio=$r"
  u=$(awk '$1 ~ /^[0-9]+$/ {print $1":"$2}' "$b/users" 2>/dev/null | tr '\n' ' ')
  us="$us ${bname}[${u% }]"
  for pr in $u; do [ "${pr#*:}" = "0" ] || busy="$busy ${bname}.pid${pr%%:*}.ratio=${pr#*:}"; done
done
p=$(ps -eo pid,stat,args 2>/dev/null \
    | awk '$2 !~ /^Z/' \
    | sed -E 's/^ *([0-9]+) +[^ ]+ +/\1 /' \
    | grep -E 'hbrt4|hrt_model|run-model|model_exec|hbm_rpc_service|hbm_infer|simple_demo_request|ucp|dnn_|hbdk4\.|bpu_bench' \
    | grep -v -E 'grep|hobot-log|hrut_remoteproc|unattended-upgrade|fail2ban|networkd-dispatcher|j6p_openai_server|^ *[0-9]+ \[[A-Za-z0-9_./:-]+\]' \
    | head -3 | cut -c1-120 | tr '\n' ';')
[ -n "$p" ] && busy="$busy procs=[$p]"
if [ -f "/tmp/.bpu_board_pool.lease" ]; then
  now_s=$(date +%s 2>/dev/null || echo 0)
  exp_s=$(awk -F= '$1=="expires_at"{print $2; exit}' /tmp/.bpu_board_pool.lease 2>/dev/null)
  tok_s=$(awk -F= '$1=="token"{print $2; exit}' /tmp/.bpu_board_pool.lease 2>/dev/null)
  if [ -n "$exp_s" ] && [ "$exp_s" -gt "$now_s" ] 2>/dev/null && [ "${tok_s:-}" != "${1:-}" ]; then
    busy="$busy foreign_lease=$tok_s"
  fi
fi
if [ -z "$busy" ]; then echo "IDLE $(date +%T) users=$us"; else echo "BUSY $(date +%T)$busy users=$us"; fi
EOS

rssh "cat > '$D/mon.sh'" <<'EOS'
#!/bin/sh
D=$1
case "$D" in /tmp/*_bpu_*_*|/map/*/*_bpu_*_*|/userdata/*/*_bpu_*_*) ;; *) echo "BAD DIR $D"; exit 9;; esac
t0=$(cut -d' ' -f1 /proc/uptime | cut -d. -f1)
while [ -d "$D" ] && [ ! -f "$D/.stopmon" ]; do
  t=$(cut -d' ' -f1 /proc/uptime)
  [ $(( ${t%.*} - t0 )) -gt 14400 ] && { echo "$t MON_SAFETY_EXIT_4H"; break; }
  ph=$(cat "$D/.phase" 2>/dev/null)
  for b in /sys/devices/system/bpu/bpu*; do
    [ -d "$b" ] || continue
    bname=$(basename "$b"); tags=""
    for pr in $(awk '$1 ~ /^[0-9]+$/ {print $1":"$2}' "$b/users" 2>/dev/null); do
      pid=${pr%%:*}; rr=${pr#*:}
      if grep -qx "$pid" "$D/.ourpids" 2>/dev/null; then tags="$tags $pr:ours"
      elif tr "\0" " " < /proc/$pid/cmdline 2>/dev/null | grep -qF "$D"; then echo "$pid" >> "$D/.ourpids"; tags="$tags $pr:ours"
      elif [ "$rr" = "0" ]; then tags="$tags $pr:foreign0"
      else tags="$tags $pr:FOREIGN_ACTIVE"; fi
    done
    echo "$t $ph $bname $(cat "$b/ratio" 2>/dev/null) [$tags ]"
  done
  ps -eo pid,stat,args 2>/dev/null \
    | awk '$2 !~ /^Z/' \
    | sed -E 's/^ *([0-9]+) +[^ ]+ +/\1 /' \
    | grep -E 'hbrt4|hrt_model|run-model|model_exec|hbm_rpc_service|hbm_infer|simple_demo_request|ucp|dnn_|hbdk4\.|bpu_bench' \
    | grep -v -E 'grep|hobot-log|hrut_remoteproc|unattended-upgrade|fail2ban|networkd-dispatcher|j6p_openai_server|^ *[0-9]+ \[[A-Za-z0-9_./:-]+\]' \
    | grep -v "$D" | head -2 | sed "s/^/$t $ph FOREIGN_PROC /"
  sleep 0.5
done >> "$D/logs/mon.txt" 2>&1
EOS

rssh "cat > '$D/run_one.sh'" <<'EOS'
#!/bin/sh
D=$1; GR=$2; CO=$3; MODE=$4; NT=$5
case "$D" in /tmp/*_bpu_*_*|/map/*/*_bpu_*_*|/userdata/*/*_bpu_*_*) ;; *) echo "BAD DIR $D"; exit 9;; esac
case "$GR$CO$MODE" in *[!A-Za-z0-9_,.-]*) echo "BAD ARGS"; exit 9;; esac
case "$NT" in ''|*[!0-9]*) echo "BAD NT"; exit 9;; esac
SUB=model
ph="${SUB}_${MODE}"
echo "$ph" > "$D/.phase"
DM0=$(cat "$D/.dm0" 2>/dev/null)
O="$D/$SUB/out_$MODE"; mkdir -p "$O"
set -- -f "$D/$SUB/model.hbm" -n "$GR" -c "$CO"
if [ "$MODE" = "t" ]; then
  set -- "$@" -t "$NT"
else
  set -- "$@" -t 1 --hwperf-buffer-size 8388608 --hpm-cycle-unit 1
fi
set -- "$@" --no-consistency-check --numpy -o "$O"
while IFS= read -r f; do
  [ -n "$f" ] && set -- "$@" -i "$D/$SUB/in/$f"
done < "$D/$SUB/in_list.txt"
t0=$(awk '{print int($1*1000)}' /proc/uptime 2>/dev/null || echo $(( $(date +%s) * 1000 )))
env LD_LIBRARY_PATH="$D/rt:/usr/hobot/lib:${LD_LIBRARY_PATH:-}" timeout 300 \
  "$D/rt/hbrt4-run-model-nash" "$@" > "$D/logs/${MODE}.log" 2>&1 &
pid=$!; echo "$pid" >> "$D/.ourpids"; wait $pid; rc=$?
t1=$(awk '{print int($1*1000)}' /proc/uptime 2>/dev/null || echo $(( $(date +%s) * 1000 )))
wall=$(( t1 - t0 ))
if [ -n "$DM0" ]; then dmesg | awk -v t0="$DM0" '{ s=$0; sub(/^\[ */,"",s); split(s,a,"]"); if (a[1]+0 > t0+0) print }' > "$D/logs/dmesg_$MODE.txt"; fi
echo "RESULT $MODE rc=$rc wall_ms=$wall"
sleep 1; echo "post_$ph" > "$D/.phase"; sleep 0.6; echo idle > "$D/.phase"
EOS

rssh "cat > '$D/end.sh'" <<'EOS'
#!/bin/sh
D=$1
case "$D" in /tmp/*_bpu_*_*|/map/*/*_bpu_*_*|/userdata/*/*_bpu_*_*) ;; *) echo "BAD DIR $D"; exit 9;; esac
touch "$D/.stopmon"; sleep 1.5
{
  for b in /sys/devices/system/bpu/bpu*; do
    [ -d "$b" ] || continue
    bname=$(basename "$b")
    echo "post $bname devfreq=$(cat "$b"/devfreq/*/cur_freq 2>/dev/null | head -1) max_freq=$(cat "$b"/devfreq/*/max_freq 2>/dev/null | head -1) gov=$(cat "$b"/devfreq/*/governor 2>/dev/null | head -1)"
  done
  echo "avail_freqs=$(cat /sys/devices/system/bpu/bpu0/devfreq/*/available_frequencies 2>/dev/null | head -1)"
  DM0=$(cat "$D/.dm0" 2>/dev/null)
  if [ -n "$DM0" ]; then
    dmesg | awk -v t0="$DM0" '{ s=$0; sub(/^\[ */,"",s); split(s,a,"]"); if (a[1]+0 > t0+0) print }' > "$D/logs/fw_dmesg.txt"
    echo "session dmesg new_lines=$(wc -l < "$D/logs/fw_dmesg.txt")"
    for s in 'Unknown firmware features' 'Task failed' 'Incompatible' ' ERROR '; do
      echo "session dmesg count '$s' = $(grep -a -c "$s" "$D/logs/fw_dmesg.txt")"
    done
  fi
  for f in /log/bpu*/message; do
    [ -r "$f" ] || continue
    bname=$(basename "$(dirname "$f")")
    n0=$(grep "^$bname " "$D/.fwl" 2>/dev/null | cut -d' ' -f2); n1=$(wc -l < "$f")
    tail -n +$(( ${n0:-$n1} + 1 )) "$f" > "$D/logs/fwlog_${bname}.txt"
    k=0; for s in 'Unknown firmware features' 'Task failed' 'Incompatible' 'ERROR'; do k=$((k+$(grep -a -c "$s" "$D/logs/fwlog_${bname}.txt"))); done
    echo "fwlog $bname new_lines=$((n1-${n0:-$n1})) kw4=$k"
  done
  echo "== mon samples $(grep -c ' bpu' "$D/logs/mon.txt" 2>/dev/null || echo 0) ours $(grep -o ':ours' "$D/logs/mon.txt" 2>/dev/null | wc -l) foreign0 $(grep -o ':foreign0' "$D/logs/mon.txt" 2>/dev/null | wc -l) FOREIGN_ACTIVE $(grep -o ':FOREIGN_ACTIVE' "$D/logs/mon.txt" 2>/dev/null | wc -l) FOREIGN_PROC $(grep -c FOREIGN_PROC "$D/logs/mon.txt" 2>/dev/null || echo 0)"
} > "$D/logs/session.txt" 2>&1
EOS

# ---------------------------------------------------------------- wait for idle
REQ_SAMPLES=$(( IDLE_SPAN / 10 + 1 ))
[ "$IDLE_SPAN" -le 10 ] && REQ_SAMPLES=1
echo "waiting for >=${IDLE_SPAN}s idle (need ${REQ_SAMPLES} clean check(s), timeout ${IDLE_WAIT}s)..."
IDLE_LOG="$OUT/idle.log"; : > "$IDLE_LOG"
ok=0; start=$(date +%s); last=""
while :; do
  now=$(date +%s); el=$((now - start))
  [ "$el" -ge "$IDLE_WAIT" ] && die "board did not become idle within ${IDLE_WAIT}s; last: $last"
  line=$(rssh "sh '$D/idle_once.sh' '$LEASE_TOKEN'" || echo "BUSY ssh_error")
  echo "$(date +%T) $line" >> "$IDLE_LOG"; last="$line"
  case "$line" in
    IDLE*) ok=$((ok + 1));;
    *) [ "$ok" -gt 0 ] && echo "  idle streak reset"; ok=0;;
  esac
  if [ "$ok" -ge "$REQ_SAMPLES" ]; then echo "idle confirmed"; break; fi
  sleep 9
done

# ---------------------------------------------------------------- claim cross-host board soft-lease after idle confirmed
[ -n "$LEASE_TOKEN" ] || LEASE_TOKEN="bench_$$_$(date +%s)"
LEASE_HOLDER=$(printf '%s@%s:%s' "${USER:-user}" "$(hostname -s 2>/dev/null || echo host)" "$$" | tr -c 'A-Za-z0-9_.:@-' '_')
rssh "now=\$(date +%s); exp=\$((now + ${LEASE_TTL})); printf 'token=%s\nholder=%s\ncreated_at=%s\nexpires_at=%s\nworkdir=%s\n' '$LEASE_TOKEN' '$LEASE_HOLDER' \"\$now\" \"\$exp\" '$D' > '$REMOTE_LEASE_FILE'" >/dev/null 2>&1 && REMOTE_LEASE_CLAIMED=1 || true

# ---------------------------------------------------------------- capture live board_meta.json (dynamic BPU clock)
FREQ_RAW=$(rssh '
  f0=$(cat /sys/devices/system/bpu/bpu0/devfreq/*/cur_freq 2>/dev/null | head -1)
  fmax=$(cat /sys/devices/system/bpu/bpu0/devfreq/*/max_freq 2>/dev/null | head -1)
  gov=$(cat /sys/devices/system/bpu/bpu0/devfreq/*/governor 2>/dev/null | head -1)
  av=$(cat /sys/devices/system/bpu/bpu0/devfreq/*/available_frequencies 2>/dev/null | head -1)
  printf "%s\n%s\n%s\n%s\n" "${f0:-0}" "${fmax:-0}" "${gov:-unknown}" "${av:-}"
')
python3 -I - "$OUT/board_meta.json" "$BOARD" "$CHIP_KEY" "$MARCH_PERF" "$FREQ_RAW" <<'PY'
import json, sys
out_file, board_ip, chip_key, march_perf, raw = sys.argv[1:6]
lines = [x.strip() for x in raw.splitlines()]
cur_hz = int(lines[0]) if lines and lines[0].isdigit() else 0
max_hz = int(lines[1]) if len(lines) > 1 and lines[1].isdigit() else cur_hz
gov = lines[2] if len(lines) > 2 and lines[2] else "unknown"
avail = [int(x) for x in (lines[3].split() if len(lines) > 3 else []) if x.isdigit()]
hz = max(cur_hz, max_hz) if gov not in ("userspace", "powersave") else cur_hz
meta = {
    "board_ip": board_ip,
    "chip": chip_key,
    "march_perf": march_perf,
    "bpu_freq_hz": hz,
    "bpu_cur_freq_hz": cur_hz,
    "bpu_max_freq_hz": max_hz,
    "bpu_freq_ghz": round(hz / 1e9, 4) if hz > 0 else None,
    "governor": gov,
    "available_frequencies_hz": avail,
}
with open(out_file, "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
print(f"recorded live BPU clock -> {out_file} ({meta['bpu_freq_ghz']} GHz, governor={gov})")
PY

# ---------------------------------------------------------------- upload & run
echo "uploading runner, HBM and inputs..."
DM0=$(rssh "dmesg | tail -1 | sed -n 's/^\\[ *\\([0-9.]*\\)\\].*/\\1/p'")
rssh "printf '%s\\n' '$DM0' > '$D/.dm0'"
rssh "for b in /sys/devices/system/bpu/bpu*; do [ -d \"\$b\" ] || continue; bname=\$(basename \"\$b\"); f=/log/\$bname/message; [ -r \"\$f\" ] && echo \"\$bname \$(wc -l < \"\$f\")\"; done > '$D/.fwl'; : > '$D/.ourpids'; : > '$D/.phase'"

for f in "${RUNNER_FILES[@]}"; do rscp "$f" "$SSH_USER@$BOARD:$D/rt/"; done
rscp "$HBM" "$SSH_USER@$BOARD:$D/model/model.hbm"
while IFS= read -r f; do rscp "$SRC_DIR/$f" "$SSH_USER@$BOARD:$D/model/in/$f"; done < "$LIST"
rscp "$LIST" "$SSH_USER@$BOARD:$D/model/in_list.txt"
rssh "chmod +x '$D'/*.sh '$D/rt/hbrt4-run-model-nash'"

rssh "nohup sh '$D/mon.sh' '$D' </dev/null >/dev/null 2>&1 & echo \$! > '$D/.monpid'"
sleep 1

SUMMARY="$OUT/runs.tsv"
printf "mode\trc\twall_ms\tverdict\tforeign_active\tforeign_proc\tkw4\n" > "$SUMMARY"

run_mode() {
  local mode=$1 attempt verdict line rc wall fa fp kw
  for attempt in 1 2; do
    line=$(rssh "sh '$D/run_one.sh' '$D' '$MODEL' '$CORES' '$mode' '$TIMING_N'")
    rc=$(printf '%s\n' "$line" | sed -n 's/.*rc=\([0-9]*\).*/\1/p')
    wall=$(printf '%s\n' "$line" | sed -n 's/.*wall_ms=\([0-9]*\).*/\1/p')
    fa=$(rssh "grep -E ' model_${mode} | post_model_${mode} ' '$D/logs/mon.txt' 2>/dev/null | grep -c 'FOREIGN_ACTIVE' || true")
    fp=$(rssh "grep -E ' model_${mode} | post_model_${mode} ' '$D/logs/mon.txt' 2>/dev/null | grep -c 'FOREIGN_PROC' || true")
    kw=$(rssh "if [ -f '$D/logs/dmesg_$mode.txt' ]; then k=0; for s in 'Unknown firmware features' 'Task failed' 'Incompatible' ' ERROR '; do k=\$((k+\$(grep -a -c \"\$s\" '$D/logs/dmesg_$mode.txt'))); done; echo \$k; else echo 0; fi")
    if [ "${rc:-99}" != "0" ]; then verdict="RC_FAIL"; else verdict="OK"; fi
    if [ "${fa:-0}" -gt 0 ]; then
      if [ "$attempt" = 1 ]; then echo "  $mode touched by a foreign task, retrying once"; continue; fi
      verdict="VOID_TWICE"
    fi
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$mode" "$rc" "$wall" "$verdict" "$fa" "$fp" "$kw" >> "$SUMMARY"
    echo "  $mode: rc=$rc wall=${wall}ms $verdict foreign=$fa kw4=$kw"
    if [ "$verdict" = "RC_FAIL" ]; then
      mkdir -p "$OUT/logs"
      rscp "$SSH_USER@$BOARD:$D/logs/${mode}.log" "$OUT/logs/" 2>/dev/null || true
      rscp "$SSH_USER@$BOARD:$D/logs/dmesg_${mode}.txt" "$OUT/logs/" 2>/dev/null || true
      die "runner failed on $mode; see $OUT/logs/${mode}.log"
    fi
    return 0
  done
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$mode" "$rc" "$wall" "VOID_TWICE" "$fa" "$fp" "$kw" >> "$SUMMARY"
}

echo "timing run..."
run_mode t
if [ "$HWPERF" = "1" ]; then
  for i in $(seq 1 "$RUNS"); do echo "hwperf run $i/$RUNS..."; run_mode "r$i"; done
fi

rssh "sh '$D/end.sh' '$D'" || true
mkdir -p "$OUT/logs"
for f in session.txt mon.txt fw_dmesg.txt fwlog_bpu0.txt fwlog_bpu1.txt fwlog_bpu2.txt fwlog_bpu3.txt; do
  rscp "$SSH_USER@$BOARD:$D/logs/$f" "$OUT/logs/" 2>/dev/null || true
done
for i in $(seq 1 "$RUNS"); do rscp "$SSH_USER@$BOARD:$D/logs/r$i.log" "$OUT/logs/" 2>/dev/null || true; done
rscp "$SSH_USER@$BOARD:$D/logs/t.log" "$OUT/logs/" 2>/dev/null || true
rscp "$SSH_USER@$BOARD:$D/logs/dmesg_*.txt" "$OUT/logs/" 2>/dev/null || true
if [ "$FETCH_HWPERF" = "1" ]; then
  mkdir -p "$OUT/hwperf"
  rssh "cd '$D/model' && tar cf - out_r*/hwperf* 2>/dev/null" | tar xf - -C "$OUT/hwperf" 2>/dev/null || true
fi
rssh "sha256sum '$D/model/model.hbm'" > "$OUT/hbm_sha256.txt" 2>&1 || true

if [ "$KEEP_REMOTE" = "0" ]; then
  rssh "case '$D' in /tmp/*_bpu_*_*|/map/*/*_bpu_*_*|/userdata/*/*_bpu_*_*) [ -d '$D' ] && rm -rf -- '$D';; esac" || true
  echo "remote dir removed"
else
  echo "remote dir kept: $D"
fi
echo "done. board_meta.json, logs, and hwperf in $OUT"
