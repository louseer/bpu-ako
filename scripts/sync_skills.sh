#!/usr/bin/env bash
# sync_skills.sh — Bidirectional sync & SHA-256 verification between this Git repo,
# local ~/.claude/skills/, and remote development hosts (dev5090-034, bd4090, rtx5090).
#
# Usage:
#   scripts/sync_skills.sh status                  # Compare repo vs ~/.claude/skills/ (tree SHA-256)
#   scripts/sync_skills.sh pull                    # Pull ~/.claude/skills/<ako> -> repo/skills/
#   scripts/sync_skills.sh deploy-local            # Deploy repo/skills/ -> ~/.claude/skills/
#   scripts/sync_skills.sh deploy-remote [hosts..] # Deploy repo/skills/ -> remote ~/.claude/skills/
#                                                  # (default hosts: dev5090-034 bd4090 rtx5090)
#   scripts/sync_skills.sh test                    # Run all offline unit tests inside repo/skills/

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_SKILLS_DIR="${CLAUDE_SKILLS_DIR:-$HOME/.claude/skills}"
AKO_SKILLS=(
  "bpu-ako-ab"
  "bpu-qat-bc-equiv-opt"
  "bpu-qat-bc-hpc-opt"
  "bpu-hwperf-analyzer"
)
DEFAULT_REMOTE_HOSTS=("dev5090-034" "bd4090" "rtx5090")

tree_sha() {
  local dir="$1"
  if [ ! -d "$dir" ]; then
    echo "MISSING"
    return 0
  fi
  python3 - "$dir" <<'PY'
import hashlib, os, sys
root = os.path.abspath(sys.argv[1])
h = hashlib.sha256()
for dp, dns, fns in os.walk(root):
    dns[:] = sorted(d for d in dns if d != "__pycache__")
    for fn in sorted(fns):
        if fn.endswith(".pyc") or fn == ".DS_Store" or ".bak" in fn:
            continue
        fp = os.path.join(dp, fn)
        rel = os.path.relpath(fp, root).replace(os.sep, "/")
        fh = hashlib.sha256()
        with open(fp, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(f"{rel}:{fh.hexdigest()}\n".encode("utf-8"))
print(h.hexdigest())
PY
}

clean_junk() {
  local dir="$1"
  find "$dir" \( -name '__pycache__' -o -name '*.pyc' -o -name '.DS_Store' -o -name '*.bak*' \) -exec rm -rf {} + 2>/dev/null || true
}

cmd_status() {
  printf "%-24s  %-14s  %-14s  %s\n" "SKILL" "REPO_SHA" "LOCAL_SHA" "MATCH"
  local mismatch=0
  for s in "${AKO_SKILLS[@]}"; do
    local rsha lsha match
    rsha="$(tree_sha "$REPO_ROOT/skills/$s")"
    lsha="$(tree_sha "$LOCAL_SKILLS_DIR/$s")"
    if [ "$rsha" = "$lsha" ]; then
      match="OK"
    else
      match="DIFF"
      mismatch=1
    fi
    printf "%-24s  %-14s  %-14s  %s\n" "$s" "${rsha:0:12}" "${lsha:0:12}" "$match"
  done
  return "$mismatch"
}

cmd_pull() {
  for s in "${AKO_SKILLS[@]}"; do
    local src="$LOCAL_SKILLS_DIR/$s"
    local dst="$REPO_ROOT/skills/$s"
    if [ ! -d "$src" ]; then
      echo "ERROR: local skill directory not found: $src" >&2
      exit 1
    fi
    rm -rf "$dst"
    cp -R "$src" "$dst"
    clean_junk "$dst"
    echo "Pulled $s -> skills/$s ($(tree_sha "$dst" | cut -c1-12))"
  done
}

cmd_deploy_local() {
  mkdir -p "$LOCAL_SKILLS_DIR"
  for s in "${AKO_SKILLS[@]}"; do
    local src="$REPO_ROOT/skills/$s"
    local dst="$LOCAL_SKILLS_DIR/$s"
    if [ ! -d "$src" ]; then
      echo "ERROR: repo skill directory not found: $src" >&2
      exit 1
    fi
    rm -rf "$dst"
    cp -R "$src" "$dst"
    clean_junk "$dst"
    echo "Deployed $s -> $dst ($(tree_sha "$dst" | cut -c1-12))"
  done
}

cmd_deploy_remote() {
  local hosts=("$@")
  if [ "${#hosts[@]}" -eq 0 ]; then
    hosts=("${DEFAULT_REMOTE_HOSTS[@]}")
  fi
  for host in "${hosts[@]}"; do
    echo "=== Deploying 4 AKO skills to $host ==="
    for s in "${AKO_SKILLS[@]}"; do
      local src="$REPO_ROOT/skills/$s"
      local expected_sha
      expected_sha="$(tree_sha "$src")"
      local remote_sha=""
      local attempt
      # Use pure base64+tarfile via `python3 -c` over `ssh -T` (no `&&` or `>` in remote cmd)
      # so Jumpserver/bastion gateways like blj.horizon.cc never drop binary streams or chained commands.
      # Retry up to 3 times with short backoff to absorb transient bastion handshake throttling.
      for attempt in 1 2 3; do
        if remote_sha="$(
          COPYFILE_DISABLE=1 tar -C "$REPO_ROOT/skills" \
            --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' --exclude='*.bak*' --exclude='._*' \
            -czf - "$s" \
          | base64 \
          | ssh -T "$host" "python3 -W ignore -c 'import base64, hashlib, io, os, shutil, sys, tarfile; raw = base64.b64decode(sys.stdin.read()); base = os.path.expanduser(\"~/.claude/skills\"); target = os.path.join(base, \"$s\"); os.makedirs(base, exist_ok=True); shutil.rmtree(target, ignore_errors=True); tf = tarfile.open(fileobj=io.BytesIO(raw), mode=\"r:gz\"); tf.extractall(base, **({\"filter\": \"data\"} if hasattr(tarfile, \"data_filter\") else {})); h = hashlib.sha256(); [h.update(f\"{os.path.relpath(os.path.join(dp, fn), target).replace(os.sep, chr(47))}:{hashlib.sha256(open(os.path.join(dp, fn), chr(114)+chr(98)).read()).hexdigest()}\\n\".encode()) for dp, dns, fns in os.walk(target) for _ in [dns.__setitem__(slice(None), sorted(d for d in dns if d != \"__pycache__\"))] for fn in sorted(fns) if not (fn.endswith(\".pyc\") or fn == \".DS_Store\" or \".bak\" in fn or fn.startswith(\"._\"))]; print(\"AKO_TREE_SHA=\" + h.hexdigest())'"
        )"; then
          remote_sha="$(printf '%s\n' "$remote_sha" | tr -d '\r' | sed -n 's/.*AKO_TREE_SHA=\([0-9a-f]\{64\}\).*/\1/p' | tail -n 1)"
          if [ "$expected_sha" = "$remote_sha" ]; then
            break
          fi
        fi
        if [ "$attempt" -lt 3 ]; then
          echo "  [retry $attempt/3] transient SSH/SHA issue on $host/$s, retrying..." >&2
        fi
      done
      if [ "$expected_sha" != "$remote_sha" ]; then
        echo "ERROR: SHA mismatch on $host/$s (expected ${expected_sha:0:12}, got ${remote_sha:0:12})" >&2
        exit 1
      fi
      echo "  $host/$s: OK (${remote_sha:0:12})"
    done
  done
}

cmd_test() {
  echo "=== Running bpu-ako-ab tests ==="
  python3 -m unittest discover -s "$REPO_ROOT/skills/bpu-ako-ab/tests" -p 'test_*.py' -v
  echo "=== Running bpu-qat-bc-equiv-opt tests ==="
  python3 -m unittest discover -s "$REPO_ROOT/skills/bpu-qat-bc-equiv-opt/tests" -p 'test_*.py' -v
  echo "=== Running bpu-hwperf-analyzer tests ==="
  python3 -m unittest discover -s "$REPO_ROOT/skills/bpu-hwperf-analyzer/tests" -p 'test_*.py' -v
}

case "${1:-status}" in
  status)        cmd_status ;;
  pull)          cmd_pull ;;
  deploy-local)  cmd_deploy_local ;;
  deploy-remote) shift; cmd_deploy_remote "$@" ;;
  test)          cmd_test ;;
  *)
    echo "Usage: $0 {status|pull|deploy-local|deploy-remote [hosts...]|test}" >&2
    exit 2
    ;;
esac
