#!/usr/bin/env python3
"""Single-file Interactive HTML Dashboard Generator for AKO v3.5r2 `deep-explore`.

Reads `state/deep_explore.sqlite` and renders a zero-dependency, XSS-safe, accessible
HTML report ready for OE-bucket + `hviz` publication:
  - Validated `dataviz` 5-slot light/dark categorical palette (`#257de0,#f47230,#00b894,#f2a600,#ee7fac`
    in light mode; `#338ced,#e76624,#00a888,#d28e05,#e24d8b` in dark mode).
  - Step-line Champion Trajectory SVG + hover tooltips, LOO Ablation horizontal bars,
    L1 Filter summary (`NOOP_DEDUP`, `PARETO_FRONTIER`, `FAMILY_QUOTA_PROTECTED`, `PARETO_PRUNED`),
    and full searchable/tabular Trial Ledger + L2 Negative Drafts.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import urllib.parse
from typing import Any, Dict, List, Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from deep_explore.checkpoint_store import CheckpointStore  # noqa: E402


def _safe_json_for_script(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def _write_juicefs_safe(path: str, content: bytes) -> None:
    """Direct overwrite (`wb`) without `os.remove`/`os.rename` so JuiceFS mounts never raise EPERM."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(content)


def build_hviz_url(oe_bucket_path: str) -> Optional[str]:
    prefix = "/horizon-bucket/OE-bucket/"
    abs_p = os.path.abspath(oe_bucket_path)
    if not abs_p.startswith(prefix):
        return None
    sub = abs_p[len(prefix) :]
    dmp_uri = f"dmpv2://OE-bucket/{sub}"
    return f"https://hviz.aidi.hobot.cc/file/static?filePath={urllib.parse.quote(dmp_uri, safe='')}"


_HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root[data-theme="light"] {
  --bg:#f8fafc; --surface:#ffffff; --border:#e2e8f0; --ink:#0f172a; --muted:#475569;
  --c1:#257de0; --c2:#f47230; --c3:#00b894; --c4:#f2a600; --c5:#ee7fac;
  --good:#047857; --warn:#b45309; --bad:#b91c1c;
}
:root[data-theme="dark"] {
  --bg:#0b1120; --surface:#111827; --border:#1f2937; --ink:#f1f5f9; --muted:#94a3b8;
  --c1:#338ced; --c2:#e76624; --c3:#00a888; --c4:#d28e05; --c5:#e24d8b;
  --good:#10b981; --warn:#f59e0b; --bad:#ef4444;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1220px;margin:0 auto;padding:24px}
.hdr{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:20px}
.hdr h1{margin:0;font-size:21px}
.controls{display:flex;gap:8px;flex-wrap:wrap}
button{background:var(--surface);color:var(--ink);border:1px solid var(--border);border-radius:6px;padding:6px 12px;cursor:pointer;font-size:13px}
button:hover{border-color:var(--c1)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:20px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px;margin-bottom:16px}
.kpi-label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.kpi-val{font-size:24px;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums}
.kpi-sub{font-size:12px;color:var(--muted);margin-top:2px}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;border-bottom:1px solid var(--border);text-align:left}
th{color:var(--muted);font-weight:600;background:var(--bg)}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;border:1px solid var(--border)}
.tooltip{position:fixed;pointer-events:none;background:var(--surface);border:1px solid var(--border);padding:8px 10px;border-radius:6px;font-size:12px;box-shadow:0 4px 12px rgba(0,0,0,.15);display:none;z-index:99}
</style>
</head>
<body data-palette="#257de0,#f47230,#00b894,#f2a600,#ee7fac">
<div class="wrap">
  <div class="hdr">
    <div>
      <h1>__TITLE__</h1>
      <div class="kpi-sub">AKO v3.5r2 长时自主寻优引擎 · 阶段锁定基座 + 4D 帕累托过滤 + 同板配对复测</div>
    </div>
    <div class="controls">
      <button id="btnTheme" type="button">切换深色 / 浅色</button>
      <button id="btnPattern" type="button">切换 CVD 纹理</button>
    </div>
  </div>
  <div id="warnBanner"></div>
  <div class="kpis" id="kpiGrid"></div>
  <div class="card">
    <h2 style="margin:0 0 10px;font-size:16px">1. 冠军延迟与有效 MAC 利用率收敛轨迹</h2>
    <div id="trajChart" style="overflow-x:auto"></div>
  </div>
  <div class="card">
    <h2 style="margin:0 0 10px;font-size:16px">2. Stage-3 并行 LOO 消融归因与 L2 负向经验草稿</h2>
    <div id="looSection"></div>
  </div>
  <div class="card">
    <h2 style="margin:0 0 10px;font-size:16px">3. 全量实验台账（含 SHA 去重 / 4D 帕累托 / 配对复测审计）</h2>
    <div style="overflow-x:auto"><table id="trialTable"><thead><tr>
      <th>Trial ID</th><th>Stage</th><th>Family</th><th>Status</th><th>Board</th>
      <th>Latency (us)</th><th>Noise (us)</th><th>MAC Util (%)</th><th>Paired C-X-C</th><th>HBM SHA</th>
    </tr></thead><tbody></tbody></table></div>
  </div>
</div>
<div class="tooltip" id="tip"></div>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
(() => {
  const data = JSON.parse(document.getElementById('payload').textContent);
  const root = document.documentElement;
  let usePattern = false;
  function esc(v) {
    return String(v == null ? '' : v)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }
  document.getElementById('btnTheme').onclick = () => {
    const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    render();
  };
  document.getElementById('btnPattern').onclick = () => { usePattern = !usePattern; render(); };

  const tip = document.getElementById('tip');
  function showTip(ev, htmlTxt) {
    tip.innerHTML = htmlTxt;
    tip.style.display = 'block';
    tip.style.left = (ev.clientX + 12) + 'px';
    tip.style.top = (ev.clientY + 12) + 'px';
  }
  function hideTip() { tip.style.display = 'none'; }

  function render() {
    const base = data.baseline || {};
    const champ = data.champion || {};
    const gainPct = base.median_us ? (((base.median_us - champ.median_us) / base.median_us) * 100).toFixed(2) : '0.00';
    const dedupCnt = data.trials.filter(t => t.status === 'NOOP_DEDUP').length;
    const prunedCnt = data.trials.filter(t => t.status === 'PARETO_PRUNED').length;

    const warns = data.warnings || [];
    document.getElementById('warnBanner').innerHTML = warns.length
      ? `<div class="card" style="border-color:var(--warn);color:var(--warn)"><b>⚠ 报告指标完整性告警（发布前请核查）：</b><ul style="margin:6px 0 0">` +
        warns.map(w => `<li>${esc(w)}</li>`).join('') + `</ul></div>`
      : '';

    document.getElementById('kpiGrid').innerHTML = [
      ['基线延迟', `${(base.median_us||0).toFixed(1)} us`, `MAC ${(base.mac_util_pct||0).toFixed(1)}%`],
      ['冠军延迟', `${(champ.median_us||0).toFixed(1)} us`, `${esc(champ.trial_id||'-')} (-${gainPct}%)`],
      ['有效 MAC 利用率', `${(champ.mac_util_pct||0).toFixed(2)}%`, `较基线 +${((champ.mac_util_pct||0)-(base.mac_util_pct||0)).toFixed(2)} pp`],
      ['L1 零成本省板数', `${dedupCnt + prunedCnt} / ${data.trials.length}`, `SHA去重=${dedupCnt}, 4D帕累托剪枝=${prunedCnt}`],
    ].map(([l,v,s]) => `<div class="card" style="margin:0"><div class="kpi-label">${esc(l)}</div><div class="kpi-val">${esc(v)}</div><div class="kpi-sub">${s}</div></div>`).join('');

    const done = data.trials.filter(t => t.status === 'DONE' && t.board_median_us != null);
    if (done.length > 0) {
      const W = 880, H = 240, padL = 64, padR = 32, padT = 24, padB = 38;
      const ys = done.map(t => t.board_median_us);
      const yMin = Math.min(...ys) * 0.96, yMax = Math.max(...ys) * 1.04;
      const xOf = i => padL + (done.length === 1 ? 0 : (i / (done.length - 1)) * (W - padL - padR));
      const yOf = v => padT + ((yMax - v) / Math.max(yMax - yMin, 1e-6)) * (H - padT - padB);
      let best = Infinity;
      const champPts = done.map((t, i) => { best = Math.min(best, t.board_median_us); return `${xOf(i).toFixed(1)},${yOf(best).toFixed(1)}`; }).join(' ');
      const dots = done.map((t, i) => {
        const cx = xOf(i).toFixed(1), cy = yOf(t.board_median_us).toFixed(1);
        const isChamp = t.trial_id === champ.trial_id;
        return `<circle cx="${cx}" cy="${cy}" r="${isChamp?6:4.5}" fill="var(${isChamp?'--c3':'--c1'})" stroke="var(--surface)" stroke-width="2" data-idx="${i}"/>`;
      }).join('');
      document.getElementById('trajChart').innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
        <line x1="${padL}" y1="${H-padB}" x2="${W-padR}" y2="${H-padB}" stroke="var(--border)"/>
        <polyline fill="none" stroke="var(--c3)" stroke-width="2" points="${champPts}"/>
        ${dots}
        <text x="${padL}" y="16" fill="var(--muted)" font-size="12">实测延迟 (us) — 绿线为单调冠军包络，蓝点为单次上板实验</text>
      </svg>`;
      document.querySelectorAll('#trajChart circle').forEach(el => {
        const t = done[Number(el.getAttribute('data-idx'))];
        el.onmousemove = ev => showTip(ev, `<b>${esc(t.trial_id)}</b> (${esc(t.stage)})<br>Latency: ${t.board_median_us.toFixed(1)} us | MAC: ${(t.mac_util_pct||0).toFixed(2)}%`);
        el.onmouseleave = hideTip;
      });
    }

    const ablHtml = (data.ablations || []).length
      ? `<table><thead><tr><th>旋钮</th><th>剥离后延迟变化 (+表示该旋钮有效)</th><th>决策</th></tr></thead><tbody>` +
        data.ablations.map(a => `<tr><td><code>${esc(a.knob_key)}</code></td><td>${a.delta_us>=0?'+':''}${a.delta_us.toFixed(1)} us</td><td>${a.kept?'✓ 保留 (实测有净收益)':'✗ 自动剥离 (零收益冗余)'}</td></tr>`).join('') + `</tbody></table>`
      : `<div class="kpi-sub">当前轮次无需剥离微架构冗余旋钮。</div>`;
    const draftHtml = (data.l2_drafts || []).length
      ? `<div style="margin-top:10px"><b>自动沉淀 L2 负向经验草稿 (${data.l2_drafts.length} 条 UNVERIFIED_DRAFT):</b><ul>` +
        data.l2_drafts.map(d => `<li><code>${esc(d.draft_id)}</code> (trial=${esc(d.trial_id)}, 回退 +${d.regression_us.toFixed(1)} us) → <code>${esc(d.yaml_path)}</code></li>`).join('') + `</ul></div>`
      : '';
    const failoverHtml = (data.board_failovers || []).length
      ? `<div style="margin-top:10px"><b>掉板自动故障转移与同板重定标记录 (${data.board_failovers.length} 次):</b><ul>` +
        data.board_failovers.map(f => `<li><code>${esc(f.from_board)}</code> → <code>${esc(f.to_board)}</code> (触发=${esc(f.trigger_trial)}, 重测冠军=${esc(f.rebaselined_champion)}: ${Number(f.old_champion_us||0).toFixed(1)} → ${Number(f.new_champion_us||0).toFixed(1)} us)</li>`).join('') + `</ul></div>`
      : '';
    document.getElementById('looSection').innerHTML = ablHtml + draftHtml + failoverHtml;

    document.querySelector('#trialTable tbody').innerHTML = data.trials.map(t => `<tr>
      <td><b>${esc(t.trial_id)}</b></td><td>${esc(t.stage)}</td><td>${esc(t.family)}</td>
      <td><span class="badge">${esc(t.status)}</span></td>
      <td>${esc(t.board_ip || '-')}</td>
      <td>${t.board_median_us != null ? t.board_median_us.toFixed(1) : '-'}</td>
      <td>${t.board_noise_us != null ? t.board_noise_us.toFixed(1) : '-'}</td>
      <td>${t.mac_util_pct != null ? t.mac_util_pct.toFixed(2) + '%' : '-'}</td>
      <td>${t.paired_recheck ? '✓ C-X-C' : '-'}</td>
      <td><code>${esc((t.hbm_sha256 || '-').slice(0, 12))}</code></td>
    </tr>`).join('');
  }
  render();
})();
</script>
</body>
</html>
"""


def generate_deep_explore_html(
    *,
    db_path: str,
    out_html: str,
    title: str = "AKO v3.5 Deep-Explore Dashboard",
    oe_bucket_dir: Optional[str] = None,
) -> Dict[str, Any]:
    with CheckpointStore(db_path) as store:
        trials = store.list_trials()
        champ_id = store.get_state("champion_trial_id", "BASE")
        champ = store.get_trial(champ_id) or (trials[0] if trials else {})
        base = store.get_trial("BASE") or (trials[0] if trials else {})
        ablations = store.list_ablations()
        l2_drafts = store.list_l2_drafts()
        raw_failovers = store.get_state("board_failovers_json", "[]")
        try:
            board_failovers = json.loads(raw_failovers) if raw_failovers else []
        except ValueError:
            board_failovers = []

    metric_warnings: List[str] = []
    if trials:
        if not (base.get("board_median_us") or 0) > 0:
            metric_warnings.append("Baseline 实测延迟缺失或为 0 us，请检查板端 hwperf 采集结果。")
        if not (base.get("mac_util_pct") or 0) > 0:
            metric_warnings.append("Baseline 有效 MAC 利用率为 0%（或有效算力 0 TOPS），请检查 mac_efficiency_waterfall 输入。")
        if not (champ.get("mac_util_pct") or 0) > 0:
            metric_warnings.append(f"Champion ({champ.get('trial_id')}) 有效 MAC 利用率为 0%，微架构归因未生效。")

    payload = {
        "baseline": {
            "trial_id": base.get("trial_id"),
            "median_us": base.get("board_median_us"),
            "mac_util_pct": base.get("mac_util_pct"),
        },
        "champion": {
            "trial_id": champ.get("trial_id"),
            "median_us": champ.get("board_median_us"),
            "mac_util_pct": champ.get("mac_util_pct"),
        },
        "warnings": metric_warnings,
        "trials": trials,
        "ablations": ablations,
        "l2_drafts": l2_drafts,
        "board_failovers": board_failovers if isinstance(board_failovers, list) else [],
    }
    rendered = (
        _HTML_TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__PAYLOAD__", _safe_json_for_script(payload))
        .encode("utf-8")
    )
    _write_juicefs_safe(out_html, rendered)

    hviz_url: Optional[str] = None
    if oe_bucket_dir:
        dst_p = os.path.join(oe_bucket_dir, os.path.basename(out_html))
        _write_juicefs_safe(dst_p, rendered)
        hviz_url = build_hviz_url(dst_p)

    if metric_warnings:
        for w in metric_warnings:
            print(f"[WARN] {w}", file=sys.stderr)

    return {
        "out_html": os.path.abspath(out_html),
        "bytes": len(rendered),
        "hviz_url": hviz_url,
        "metric_warnings": metric_warnings,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build interactive HTML report for AKO `deep-explore`")
    ap.add_argument("--db", required=True, help="Path to state/deep_explore.sqlite")
    ap.add_argument("--out-html", required=True, help="Destination HTML path")
    ap.add_argument("--title", default="AKO v3.5 Deep-Explore Dashboard")
    ap.add_argument("--oe-bucket-dir", default=None)
    args = ap.parse_args(argv)

    info = generate_deep_explore_html(
        db_path=args.db,
        out_html=args.out_html,
        title=args.title,
        oe_bucket_dir=args.oe_bucket_dir,
    )
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
