#!/usr/bin/env python3
"""
kb_config.py — Global Multi-Endpoint AKO Recipe Knowledge Base Resolver & Sync Helper.

Provides deterministic global KB path resolution across heterogeneous hosts
(shared JuiceFS OE-bucket hosts, bind-mounted Docker containers, and local Mac laptops)
plus pull/push mirror synchronization so every endpoint shares the same canonical
`ako_recipes_kb` without requiring hardcoded `--kb` / `--out-dir` flags on every call.

Resolution priority (`resolve_kb_path`):
  1. Explicit CLI argument (`explicit_path`, unless `"auto"`)
  2. Environment variable `AKO_RECIPE_KB`
  3. Config file `~/.ako/config.json` (`recipe_kb` key)
  4. First existing well-known path:
       - `/horizon-bucket/OE-bucket/users/qiang01.liu/ako_recipes_kb`  (JuiceFS RW on dev5090-034 & rtx5090 host)
       - `/workspace/ako_recipes_kb`                                   (Docker container `lq-gpu-dev-5090` bind mount)
       - `~/.ako/recipes_kb`                                           (Local Mac / offline mirror)
  5. Fallback default (for creation/init): OE-bucket path if `/horizon-bucket/OE-bucket` is mounted,
     else `/workspace/ako_recipes_kb` if `/workspace` exists, else `~/.ako/recipes_kb`.

Standard library only (Python 3.10+).
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_OE_KB_DIR = "/horizon-bucket/OE-bucket/users/qiang01.liu/ako_recipes_kb"
DEFAULT_OE_KB_URI = "dmpv2://OE-bucket/users/qiang01.liu/ako_recipes_kb"
DEFAULT_CONTAINER_KB_DIR = "/workspace/ako_recipes_kb"
DEFAULT_HOST_CONTAINER_MIRROR = "/home/users/qiang01.liu/workspace/ako_recipes_kb"
DEFAULT_LOCAL_KB_DIR = "~/.ako/recipes_kb"
DEFAULT_CONFIG_PATH = "~/.ako/config.json"
DEFAULT_SSH_REMOTE_HOST = "rtx5090"

WELL_KNOWN_KB_CANDIDATES = (
    DEFAULT_OE_KB_DIR,
    DEFAULT_CONTAINER_KB_DIR,
    DEFAULT_LOCAL_KB_DIR,
)


def _abs(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def load_ako_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Read `~/.ako/config.json` if present, returning an empty dict otherwise."""
    p = _abs(config_path or os.environ.get("AKO_CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    if not os.path.isfile(p):
        return {}
    try:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_ako_config(cfg: Dict[str, Any], config_path: Optional[str] = None) -> str:
    """Atomically write `~/.ako/config.json` and return its absolute path."""
    p = _abs(config_path or os.environ.get("AKO_CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, p)
    return p


def _kb_has_index(path: str) -> bool:
    p = _abs(path)
    if os.path.isfile(p):
        return True
    return os.path.isfile(os.path.join(p, "index.json"))


def resolve_kb_path(
    explicit_path: Optional[str] = None,
    *,
    require_exists: bool = False,
    config_path: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve the active global AKO Recipe KB path and report the resolution source.

    Returns `(resolved_abs_path, source_tag)`.
    """
    if explicit_path and str(explicit_path).strip().lower() != "auto":
        p = _abs(str(explicit_path).strip())
        if require_exists and not _kb_has_index(p):
            raise FileNotFoundError(f"Explicit KB path does not contain index.json: {p}")
        return p, "explicit"

    env_kb = os.environ.get("AKO_RECIPE_KB", "").strip()
    if env_kb:
        p = _abs(env_kb)
        if not require_exists or _kb_has_index(p):
            return p, "env:AKO_RECIPE_KB"

    cfg = load_ako_config(config_path=config_path)
    cfg_kb = str(cfg.get("recipe_kb") or "").strip()
    if cfg_kb:
        p = _abs(cfg_kb)
        if not require_exists or _kb_has_index(p):
            return p, "config:~/.ako/config.json"

    for cand in WELL_KNOWN_KB_CANDIDATES:
        p = _abs(cand)
        if _kb_has_index(p):
            return p, f"auto:{cand}"

    if require_exists:
        searched = []
        if env_kb:
            searched.append(f"AKO_RECIPE_KB={_abs(env_kb)}")
        if cfg_kb:
            searched.append(f"config={_abs(cfg_kb)}")
        searched.extend(_abs(c) for c in WELL_KNOWN_KB_CANDIDATES)
        raise FileNotFoundError(
            "No AKO Recipe KB (index.json) found. Searched: " + ", ".join(searched)
        )

    # Creation / export fallback: prefer mounted OE-bucket -> container /workspace -> ~/.ako/recipes_kb
    if os.path.isdir("/horizon-bucket/OE-bucket"):
        return _abs(DEFAULT_OE_KB_DIR), "default:oe_bucket"
    if os.path.isdir("/workspace"):
        return _abs(DEFAULT_CONTAINER_KB_DIR), "default:container_workspace"
    return _abs(DEFAULT_LOCAL_KB_DIR), "default:local_home"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_large_sidecar(rel_path: str) -> bool:
    low = rel_path.lower()
    if low.endswith((".bc", ".hbm")):
        return True
    base = os.path.basename(low)
    # Historical cache-busted HTML portal snapshots (`kb_portal_r1.html` .. `kb_portal_rN.html`)
    # belong on OE-bucket for `hviz` static hosting and should not bloat local/SSH KB mirrors.
    return base.startswith("kb_portal_r") and base.endswith(".html")


def _safe_extract_tar_gz(archive_path: str, stage_dir: str) -> None:
    """Safely extract a `.tar.gz` archive into `stage_dir`, blocking symlinks, hardlinks, and traversal."""
    stage_real = os.path.realpath(stage_dir)
    with tarfile.open(archive_path, mode="r:gz") as tf:
        for member in tf.getmembers():
            name = member.name
            if not name or name in (".", "./"):
                continue
            if os.path.isabs(name) or "\x00" in name:
                raise RuntimeError(f"Unsafe tar member absolute/NUL path rejected: {name!r}")
            parts = name.replace("\\", "/").split("/")
            if ".." in parts:
                raise RuntimeError(f"Unsafe tar member path traversal rejected: {name!r}")
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise RuntimeError(f"Unsafe tar member non-regular entry rejected: {name!r}")
            if not (member.isdir() or member.isfile()):
                raise RuntimeError(f"Unsupported tar member type rejected: {name!r}")
            target_path = os.path.join(stage_real, name)
            target_real = os.path.realpath(target_path)
            if os.path.commonpath([stage_real, target_real]) != stage_real:
                raise RuntimeError(f"Tar member escapes stage dir: {name!r}")
            if member.isdir():
                os.makedirs(target_real, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target_real), exist_ok=True)
                src_fh = tf.extractfile(member)
                if src_fh is None:
                    continue
                with src_fh, open(target_real, "wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh)
                if member.mode:
                    try:
                        os.chmod(target_real, member.mode & 0o777)
                    except OSError:
                        pass


def sync_local_mirror(
    src_dir: str,
    dst_dir: str,
    *,
    include_heavy_sidecars: bool = False,
    delete_stale: bool = False,
) -> Dict[str, Any]:
    """Mirror KB directory `src_dir -> dst_dir` using pure Python (works across JuiceFS / ext4 / container bind mounts).

    By default skips large binary sidecars (`.bc` / `.hbm`) so mirrors stay lightweight (<1 MB)
    while copying `index.json`, `*.yaml`, `*.sh`, and all `assets/` text/config/runtime files.
    Rejects symlinks and path escapes on both source and destination.
    """
    src_abs = _abs(src_dir)
    dst_abs = _abs(dst_dir)
    if src_abs == dst_abs:
        return {"mode": "local_noop", "src": src_abs, "dst": dst_abs, "copied": 0, "skipped_same": 0, "deleted": 0}
    if not os.path.isdir(src_abs):
        raise FileNotFoundError(f"Source KB directory does not exist: {src_abs}")

    os.makedirs(dst_abs, exist_ok=True)
    src_real = os.path.realpath(src_abs)
    dst_real = os.path.realpath(dst_abs)
    copied = 0
    skipped_same = 0
    skipped_heavy = 0
    src_rels = set()

    for dirpath, dirnames, filenames in os.walk(src_abs, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if d != "__pycache__" and not os.path.islink(os.path.join(dirpath, d))
        )
        for fn in sorted(filenames):
            if fn.endswith(".pyc") or fn == ".DS_Store" or fn.startswith("._") or ".tmp." in fn:
                continue
            full_src = os.path.join(dirpath, fn)
            if os.path.islink(full_src):
                continue
            if os.path.commonpath([src_real, os.path.realpath(full_src)]) != src_real:
                continue
            rel = os.path.relpath(full_src, src_abs).replace(os.sep, "/")
            if not include_heavy_sidecars and _is_large_sidecar(rel):
                skipped_heavy += 1
                continue
            src_rels.add(rel)
            full_dst = os.path.join(dst_abs, rel)
            if os.path.islink(full_dst):
                raise RuntimeError(f"Refusing to write through destination symlink: {full_dst}")
            parent_dst = os.path.dirname(full_dst)
            os.makedirs(parent_dst, exist_ok=True)
            if os.path.commonpath([dst_real, os.path.realpath(parent_dst)]) != dst_real:
                raise RuntimeError(f"Destination path escapes mirror root: {full_dst}")
            if os.path.isfile(full_dst) and sha256_file(full_dst) == sha256_file(full_src):
                skipped_same += 1
                continue
            shutil.copy2(full_src, full_dst)
            copied += 1

    deleted = 0
    if delete_stale:
        for dirpath, dirnames, filenames in os.walk(dst_abs, followlinks=False):
            dirnames[:] = sorted(
                d for d in dirnames if d != "__pycache__" and not os.path.islink(os.path.join(dirpath, d))
            )
            for fn in sorted(filenames):
                full_dst = os.path.join(dirpath, fn)
                if os.path.islink(full_dst):
                    continue
                rel = os.path.relpath(full_dst, dst_abs).replace(os.sep, "/")
                if rel not in src_rels:
                    if not include_heavy_sidecars and _is_large_sidecar(rel):
                        continue
                    try:
                        os.remove(full_dst)
                        deleted += 1
                    except OSError:
                        pass

    idx_sha = sha256_file(os.path.join(dst_abs, "index.json")) if os.path.isfile(os.path.join(dst_abs, "index.json")) else None
    return {
        "mode": "local_mirror",
        "src": src_abs,
        "dst": dst_abs,
        "copied": copied,
        "skipped_same": skipped_same,
        "skipped_heavy": skipped_heavy,
        "deleted": deleted,
        "index_sha256": idx_sha,
    }


def sync_via_ssh_tar(
    direction: str,
    local_dir: str,
    remote_host: str,
    remote_dir: str,
    *,
    include_heavy_sidecars: bool = False,
) -> Dict[str, Any]:
    """Synchronize KB between a local endpoint (e.g. Mac) and remote OE-bucket host via `tar | ssh` (no rsync required)."""
    local_abs = _abs(local_dir)
    if not remote_host or remote_host.startswith("-"):
        raise ValueError(f"Invalid SSH remote_host: {remote_host!r}")
    excludes: List[str] = [
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "--exclude=.DS_Store",
        "--exclude=._*",
        "--exclude=*.tmp.*",
    ]
    if not include_heavy_sidecars:
        excludes.extend(["--exclude=*.bc", "--exclude=*.hbm", "--exclude=kb_portal_r*.html"])

    if direction == "pull":
        os.makedirs(local_abs, exist_ok=True)
        rsync_bin = shutil.which("rsync")
        if rsync_bin:
            proc_rs = subprocess.run(
                [rsync_bin, "-az", "--delete", "--no-links", *excludes, "--", f"{remote_host}:{remote_dir.rstrip('/')}/", f"{local_abs.rstrip('/')}/"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc_rs.returncode == 0:
                idx_p = os.path.join(local_abs, "index.json")
                return {
                    "mode": "rsync_pull",
                    "src": f"{remote_host}:{remote_dir}",
                    "dst": local_abs,
                    "index_sha256": sha256_file(idx_p) if os.path.isfile(idx_p) else None,
                    "remote_host": remote_host,
                    "remote_dir": remote_dir,
                }
        excl_str = " ".join(shlex.quote(x) for x in excludes)
        remote_cmd = f"tar -C {shlex.quote(remote_dir)} {excl_str} -czf - ."
        with tempfile.TemporaryDirectory(prefix="ako_kb_pull_") as stage:
            archive_p = os.path.join(stage, "_pull_bundle.tar.gz")
            with open(archive_p, "wb") as out_fh:
                proc_ssh = subprocess.run(
                    ["ssh", "-n", "-o", "ControlPath=none", "--", remote_host, remote_cmd],
                    stdout=out_fh,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            if proc_ssh.returncode != 0:
                raise RuntimeError(
                    f"SSH pull failed (ssh_rc={proc_ssh.returncode}): "
                    f"{proc_ssh.stderr.decode(errors='replace').strip()}"
                )
            try:
                _safe_extract_tar_gz(archive_p, stage)
            finally:
                try:
                    os.unlink(archive_p)
                except OSError:
                    pass
            res = sync_local_mirror(stage, local_abs, include_heavy_sidecars=include_heavy_sidecars, delete_stale=True)
            res["mode"] = "ssh_pull"
            res["remote_host"] = remote_host
            res["remote_dir"] = remote_dir
            return res

    if direction == "push":
        if not os.path.isdir(local_abs):
            raise FileNotFoundError(f"Local KB directory does not exist: {local_abs}")
        # CAS/flock-safe push: safely extract tarball via Python `tarfile` (rejecting symlinks/traversal),
        # merge `index.json` entries under a 0o600 user-scoped advisory lock preserving remote metadata
        # and supersede status, and clean up stage/lock in `finally`.
        remote_py = (
            "import fcntl, io, json, os, shutil, sys, tarfile, tempfile\n"
            "rdir = os.path.abspath(os.path.expanduser(sys.argv[1]))\n"
            "os.makedirs(rdir, exist_ok=True)\n"
            "rdir_real = os.path.realpath(rdir)\n"
            "stage = tempfile.mkdtemp(prefix='ako_kb_push_stage_')\n"
            "lk_dir = os.path.join(tempfile.gettempdir(), f'ako_kb_lock_{os.getuid()}')\n"
            "os.makedirs(lk_dir, mode=0o700, exist_ok=True)\n"
            "lk_fd = None\n"
            "try:\n"
            "    raw = sys.stdin.buffer.read()\n"
            "    stage_real = os.path.realpath(stage)\n"
            "    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tf:\n"
            "        for m in tf.getmembers():\n"
            "            nm = m.name\n"
            "            if not nm or nm in ('.', './'): continue\n"
            "            if os.path.isabs(nm) or '\\x00' in nm or '..' in nm.replace('\\\\', '/').split('/'):\n"
            "                raise RuntimeError(f'unsafe tar path: {nm}')\n"
            "            if m.issym() or m.islnk() or m.isdev() or m.isfifo() or not (m.isdir() or m.isfile()):\n"
            "                raise RuntimeError(f'unsafe tar member type: {nm}')\n"
            "            tp = os.path.realpath(os.path.join(stage_real, nm))\n"
            "            if os.path.commonpath([stage_real, tp]) != stage_real:\n"
            "                raise RuntimeError(f'tar escape: {nm}')\n"
            "            if m.isdir(): os.makedirs(tp, exist_ok=True)\n"
            "            else:\n"
            "                os.makedirs(os.path.dirname(tp), exist_ok=True)\n"
            "                sf = tf.extractfile(m)\n"
            "                if sf is not None:\n"
            "                    with sf, open(tp, 'wb') as df: shutil.copyfileobj(sf, df)\n"
            "    lk_fd = os.open(os.path.join(lk_dir, 'cas_merge.lock'), os.O_CREAT | os.O_RDWR, 0o600)\n"
            "    fcntl.flock(lk_fd, fcntl.LOCK_EX)\n"
            "    s_idx = os.path.join(stage, 'index.json')\n"
            "    r_idx = os.path.join(rdir, 'index.json')\n"
            "    r_doc = {}\n"
            "    if os.path.isfile(r_idx):\n"
            "        with open(r_idx, encoding='utf-8') as fh: r_doc = json.load(fh)\n"
            "    s_doc = {}\n"
            "    if os.path.isfile(s_idx):\n"
            "        with open(s_idx, encoding='utf-8') as fh: s_doc = json.load(fh)\n"
            "    merged_doc = dict(r_doc)\n"
            "    for k, v in s_doc.items():\n"
            "        if k != 'recipes': merged_doc[k] = v\n"
            "    by_k = {}\n"
            "    for e in (r_doc.get('recipes') or []):\n"
            "        if isinstance(e, dict): by_k[(e.get('model_id'), e.get('tier'))] = e\n"
            "    for e in (s_doc.get('recipes') or []):\n"
            "        if not isinstance(e, dict): continue\n"
            "        k = (e.get('model_id'), e.get('tier'))\n"
            "        prev = by_k.get(k)\n"
            "        if prev and prev.get('status') in ('superseded', 'deprecated', 'archived') and e.get('status', 'active') == 'active' and prev.get('exported_at_utc', '') > e.get('exported_at_utc', ''):\n"
            "            continue\n"
            "        by_k[k] = e\n"
            "    merged_doc['recipes'] = sorted(by_k.values(), key=lambda x: (str(x.get('model_id') or ''), str(x.get('tier') or '')))\n"
            "    merged_doc['total_recipes'] = len(merged_doc['recipes'])\n"
            "    for dp, dns, fs in os.walk(stage, followlinks=False):\n"
            "        dns[:] = [d for d in dns if not os.path.islink(os.path.join(dp, d))]\n"
            "        for f in fs:\n"
            "            sp = os.path.join(dp, f)\n"
            "            rel = os.path.relpath(sp, stage)\n"
            "            if rel == 'index.json' or os.path.islink(sp): continue\n"
            "            dst = os.path.join(rdir, rel)\n"
            "            if os.path.islink(dst): raise RuntimeError(f'refuse symlink write: {dst}')\n"
            "            os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
            "            if os.path.commonpath([rdir_real, os.path.realpath(os.path.dirname(dst))]) != rdir_real:\n"
            "                raise RuntimeError(f'dst escape: {dst}')\n"
            "            shutil.copyfile(sp, dst)\n"
            "    idx_txt = json.dumps(merged_doc, indent=2, ensure_ascii=False)\n"
            "    if rdir.startswith('/horizon-bucket/'):\n"
            "        with open(r_idx, 'w', encoding='utf-8') as fh: fh.write(idx_txt)\n"
            "    else:\n"
            "        tmp_idx = f'{r_idx}.tmp.{os.getpid()}'\n"
            "        try:\n"
            "            with open(tmp_idx, 'w', encoding='utf-8') as fh:\n"
            "                fh.write(idx_txt); fh.flush(); os.fsync(fh.fileno())\n"
            "            os.replace(tmp_idx, r_idx)\n"
            "        except Exception:\n"
            "            if os.path.exists(tmp_idx): os.unlink(tmp_idx)\n"
            "            raise\n"
            "finally:\n"
            "    shutil.rmtree(stage, ignore_errors=True)\n"
            "    if lk_fd is not None:\n"
            "        try: fcntl.flock(lk_fd, fcntl.LOCK_UN)\n"
            "        finally: os.close(lk_fd)\n"
        )
        remote_cmd = f"python3 -c {shlex.quote(remote_py)} {shlex.quote(remote_dir)}"
        p_tar = subprocess.Popen(
            ["tar", "-C", local_abs, *excludes, "-czf", "-", "."],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        p_ssh = subprocess.Popen(
            ["ssh", "--", remote_host, remote_cmd],
            stdin=p_tar.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert p_tar.stdout is not None
        p_tar.stdout.close()
        _, ssh_err = p_ssh.communicate()
        _, tar_err = p_tar.communicate()
        if p_tar.returncode != 0 or p_ssh.returncode != 0:
            raise RuntimeError(
                f"SSH push failed (tar_rc={p_tar.returncode}, ssh_rc={p_ssh.returncode}): "
                f"tar={tar_err.decode(errors='replace').strip()} ssh={ssh_err.decode(errors='replace').strip()}"
            )
        idx_sha = sha256_file(os.path.join(local_abs, "index.json")) if os.path.isfile(os.path.join(local_abs, "index.json")) else None
        return {
            "mode": "ssh_push",
            "local_dir": local_abs,
            "remote_host": remote_host,
            "remote_dir": remote_dir,
            "index_sha256": idx_sha,
        }

    raise ValueError(f"Unsupported sync direction: {direction!r} (expected 'pull' or 'push')")


def sync_kb(
    direction: str = "pull",
    *,
    local_dir: Optional[str] = None,
    canonical_dir: Optional[str] = None,
    remote_host: Optional[str] = None,
    include_heavy_sidecars: bool = False,
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """High-level multi-endpoint KB sync:
      - If `/horizon-bucket/OE-bucket` is locally mounted: syncs between canonical OE-bucket KB
        and local mirror (e.g. `/home/users/qiang01.liu/workspace/ako_recipes_kb` for Docker container).
      - Otherwise (e.g. local Mac): syncs over SSH `tar` with `remote_host` (default from `~/.ako/config.json` or `rtx5090`).
    """
    cfg = load_ako_config(config_path=config_path)
    canon = canonical_dir or str(cfg.get("canonical_oe_kb") or DEFAULT_OE_KB_DIR)
    eff_host = remote_host or str(cfg.get("sync_remote_host") or DEFAULT_SSH_REMOTE_HOST)

    if os.path.isdir("/horizon-bucket/OE-bucket"):
        mirror = local_dir or str(cfg.get("container_mirror_kb") or DEFAULT_HOST_CONTAINER_MIRROR)
        if direction == "pull":
            return sync_local_mirror(canon, mirror, include_heavy_sidecars=include_heavy_sidecars, delete_stale=True)
        if direction == "push":
            return sync_local_mirror(mirror, canon, include_heavy_sidecars=include_heavy_sidecars, delete_stale=False)
        raise ValueError(f"Unsupported direction: {direction}")

    resolved_local = local_dir or str(cfg.get("recipe_kb") or DEFAULT_LOCAL_KB_DIR)
    return sync_via_ssh_tar(
        direction=direction,
        local_dir=resolved_local,
        remote_host=eff_host,
        remote_dir=canon,
        include_heavy_sidecars=include_heavy_sidecars,
    )
