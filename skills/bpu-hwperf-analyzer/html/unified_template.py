#!/usr/bin/env python3
"""Zero-dependency HTML/CSS/Canvas template for the All-in-One BPU HWPERF Analyzer report.

Full bidirectional linkage + Brush-to-Zoom + Overview Minimap across all synchronized canvases:
  - Default drag mode = `框选放大` (Brush-to-Zoom): dragging on ANY of the 5 canvases (`#tlCanvas`,
    `#cvOcc`, `#cvDdr`, `#cvL2m`, `#cvTops`) automatically zooms the viewport into the selected
    region, pushes the previous viewport onto `zoomStack` (one-click `返回上一级 (Backspace)` or
    double-click empty plot to reset), and live-recomputes top KPI cards, range bar, per-curve
    footers, 7-unit busy bars, and the Segment Table's `选区忙碌 (ms)` column!
  - Top Global Overview Minimap (`#cvMinimap`) with draggable/resizable brush window so users
    always see where the zoomed-in region sits in the full model latency and can slide/scrub smoothly.
  - Three explicit drag modes (`框选放大` default / `纯框选不放大` / `拖动平移`) + mouse-wheel cursor zoom.
  - VPU/SPU L1M envelope selector (`VPU层包络` / `严格下界` / `纯ACU`) + L2M `load_ratio` & marginal
    quota audit summary panel (when `l2_reuse_audit` is present).
  - Bidirectional click / Shift-click / double-click linkage between Legend, Segment Table, Timeline,
    4 analytical curves, multi-variant comparison table, and 3-Tile microsecond drill-down view.
"""

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__PAGE_TITLE__</title>
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; background: #f8fafc; color: #0f172a;
    font-family: -apple-system, "PingFang SC", "Helvetica Neue", Arial, "Microsoft YaHei", sans-serif;
    font-size: 12px;
  }
  #app { width: 100%; min-height: 100vh; display: flex; flex-direction: column; }
  #topbar {
    display: flex; align-items: center; gap: 6px; padding: 7px 14px;
    background: #ffffff; border-bottom: 1px solid #e2e8f0; flex-wrap: wrap;
    position: sticky; top: 0; z-index: 40; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }
  #docTitle { font-weight: 700; font-size: 13.5px; color: #0f172a; margin-right: 2px; }
  .badge {
    font-size: 10.5px; padding: 2px 8px; border-radius: 999px; font-weight: 600;
    border: 1px solid transparent; white-space: nowrap;
  }
  .badge-chip { background: #eff6ff; color: #1d4ed8; border-color: #bfdbfe; }
  .badge-ok { background: #dcfce7; color: #166534; border-color: #bbf7d0; }
  .badge-warn { background: #fef3c7; color: #92400e; border-color: #fde68a; }
  .view-tabs, .mode-grp {
    display: inline-flex; background: #f1f5f9; padding: 2px; border-radius: 7px;
    border: 1px solid #cbd5e1;
  }
  .view-tabs button, .mode-grp button {
    border: none; background: transparent; padding: 4px 9px; border-radius: 5px;
    font-size: 11px; font-weight: 600; color: #475569; cursor: pointer; white-space: nowrap;
  }
  .view-tabs button.active, .mode-grp button.active { background: #2563eb; color: #ffffff; }
  .ctrl-btn, #variantSel, .mini-sel {
    font-size: 11px; padding: 4px 8px; border: 1px solid #cbd5e1; border-radius: 5px;
    background: #ffffff; color: #1e293b; cursor: pointer; transition: background 0.12s;
  }
  .ctrl-btn:hover:not(:disabled) { background: #f1f5f9; }
  .ctrl-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .ctrl-btn.active { background: #2563eb; color: #ffffff; border-color: #2563eb; font-weight: 600; }
  #variantSel { font-weight: 600; background: #eff6ff; color: #1e40af; border-color: #93c5fd; }
  .lock-lbl {
    display: inline-flex; align-items: center; gap: 4px; font-size: 11px; color: #334155;
    cursor: pointer; user-select: none; padding: 2px 4px;
  }
  #hint { margin-left: auto; color: #64748b; font-size: 10.5px; }

  #cmpWrap { padding: 8px 14px; background: #ffffff; border-bottom: 1px solid #e2e8f0; display: none; }
  table.data-tbl {
    width: 100%; border-collapse: collapse; font-size: 11px; background: #ffffff;
    font-variant-numeric: tabular-nums;
  }
  table.data-tbl th, table.data-tbl td {
    padding: 5px 7px; border-bottom: 1px solid #e2e8f0; text-align: right; white-space: nowrap;
  }
  table.data-tbl th:first-child, table.data-tbl td:first-child { text-align: left; }
  table.data-tbl thead th {
    background: #f1f5f9; color: #334155; font-weight: 700; cursor: pointer;
  }
  table.data-tbl thead th:hover { background: #e2e8f0; }
  table.data-tbl tbody tr:hover td { background: #eff6ff; cursor: pointer; }
  table.data-tbl tbody tr.sel-row td { background: #fef3c7; }
  table.data-tbl tbody tr.active-var td { background: #eff6ff; font-weight: 600; }
  .spill-hi { color: #dc2626; font-weight: 700; }
  .spill-ok { color: #15803d; font-weight: 700; }

  .kpi-strip {
    display: grid; grid-template-columns: repeat(6, minmax(150px, 1fr));
    gap: 8px; padding: 8px 14px; background: #f8fafc; border-bottom: 1px solid #e2e8f0;
  }
  @media (max-width: 1100px) { .kpi-strip { grid-template-columns: repeat(3, 1fr); } }
  .kpi-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 7px; padding: 7px 10px;
    font-variant-numeric: tabular-nums; position: relative;
  }
  .kpi-card.hi-blue { background: #eff6ff; border-color: #bfdbfe; }
  .kpi-card.hi-amber { background: #fffbeb; border-color: #fde68a; }
  .kpi-card.hi-red { background: #fef2f2; border-color: #fecaca; }
  .kpi-card.hi-green { background: #f0fdf4; border-color: #bbf7d0; }
  .kpi-scope {
    position: absolute; top: 6px; right: 8px; font-size: 9.5px; padding: 1px 5px;
    border-radius: 4px; font-weight: 700; background: #dbeafe; color: #1d4ed8;
  }
  .kpi-label { font-size: 10.5px; color: #64748b; margin-bottom: 2px; padding-right: 48px; }
  .kpi-val { font-size: 14.5px; font-weight: 700; color: #0f172a; }
  .kpi-sub { font-size: 10.5px; color: #475569; margin-top: 2px; line-height: 1.35; }
  .kpi-spill { color: #dc2626; }

  #minimapWrap {
    background: #f8fafc; border-bottom: 1px solid #cbd5e1; padding: 4px 0 2px; user-select: none;
  }
  #canvasWrap {
    background: #ffffff; border-bottom: 1px solid #e2e8f0; position: relative;
    user-select: none; max-height: 44vh; overflow-y: auto;
  }
  canvas { display: block; width: 100%; cursor: crosshair; }
  canvas.pan-cursor { cursor: grab; }
  canvas.pan-cursor:active { cursor: grabbing; }

  #legendBar {
    padding: 5px 14px; background: #fcfcfb; border-bottom: 1px solid #e2e8f0;
    display: flex; flex-wrap: wrap; gap: 3px 7px; align-items: center;
  }
  .lg-item {
    display: inline-flex; align-items: center; padding: 2px 6px; border-radius: 4px;
    cursor: pointer; border: 1px solid transparent; font-size: 11px; color: #334155;
  }
  .lg-item:hover { background: #eff6ff; }
  .lg-item.selected { background: #fef3c7; border-color: #f59e0b; font-weight: 600; color: #0f172a; }
  .lg-sw { width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; display: inline-block; }

  #rangebar {
    padding: 6px 14px; border-bottom: 1px solid #bfdbfe; background: #eff6ff;
    font-size: 11.5px; display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
    font-variant-numeric: tabular-nums; color: #1e3a8a;
  }
  #rangebar b { color: #1d4ed8; }
  .quick-wins { display: inline-flex; gap: 4px; margin-left: auto; flex-wrap: wrap; align-items: center; }
  .quick-wins button {
    font-size: 10.5px; padding: 2px 7px; border-radius: 4px; border: 1px solid #93c5fd;
    background: #ffffff; color: #1e40af; cursor: pointer;
  }
  .quick-wins button:hover { background: #dbeafe; }
  .quick-wins button.spill-btn { border-color: #fca5a5; color: #b91c1c; background: #fef2f2; font-weight: 600; }

  #subTabs {
    display: flex; align-items: center; gap: 8px; padding: 6px 14px;
    background: #f1f5f9; border-bottom: 1px solid #cbd5e1; flex-wrap: wrap;
  }
  #subTabs button.sub-tab-btn {
    border: 1px solid #cbd5e1; background: #ffffff; padding: 5px 13px; border-radius: 5px;
    font-weight: 600; font-size: 12px; cursor: pointer; color: #334155;
  }
  #subTabs button.sub-tab-btn.active { background: #2563eb; color: #ffffff; border-color: #2563eb; }
  #filterBox {
    margin-left: auto; padding: 4px 8px; border: 1px solid #cbd5e1; border-radius: 5px;
    font-size: 11.5px; width: 220px; background: #ffffff;
  }

  #curvesPanel, #tablePanel, #tileViewWrap { padding: 10px 14px 22px; }
  .curve-card {
    border: 1px solid #e2e8f0; border-radius: 8px; background: #ffffff;
    margin-bottom: 10px; overflow: hidden; box-shadow: 0 1px 2px rgba(15,23,42,0.03);
  }
  .curve-hdr {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 6px;
    padding: 6px 12px; background: #f8fafc; border-bottom: 1px solid #e2e8f0;
  }
  .curve-title { font-size: 12px; font-weight: 700; color: #0f172a; display: inline-flex; align-items: center; gap: 8px; }
  .curve-legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 10.5px; color: #334155; align-items: center; }
  .cl-item { display: inline-flex; align-items: center; gap: 4px; }
  .cl-sw { width: 12px; height: 3px; display: inline-block; border-radius: 1px; }
  .cl-sw.area { height: 9px; opacity: 0.55; }
  .cl-sw.dash { height: 0; border-top: 2px dashed; background: none !important; }
  .curve-body { position: relative; user-select: none; }
  .curve-foot {
    padding: 4px 12px; font-size: 10.5px; color: #475569; background: #fcfcfb;
    border-top: 1px solid #f1f5f9; font-variant-numeric: tabular-nums;
  }

  .section-hdr {
    display: flex; align-items: center; justify-content: space-between;
    margin: 4px 0 6px; font-size: 12px; font-weight: 700; color: #1e293b;
  }
  .unit-bars { display: grid; grid-template-columns: repeat(7, minmax(95px, 1fr)); gap: 6px; margin-bottom: 12px; }
  @media (max-width: 900px) { .unit-bars { grid-template-columns: repeat(4, 1fr); } }
  .unit-bar {
    border: 1px solid #e2e8f0; border-radius: 6px; padding: 6px 8px; background: #ffffff;
    font-variant-numeric: tabular-nums;
  }
  .unit-bar .k { font-size: 10.5px; color: #64748b; font-weight: 700; }
  .unit-bar .v { font-size: 12.5px; font-weight: 700; color: #0f172a; margin-top: 1px; }
  .unit-bar .bar-bg { height: 5px; background: #f1f5f9; border-radius: 3px; margin-top: 4px; overflow: hidden; }
  .unit-bar .bar-fg { height: 100%; border-radius: 3px; }

  .audit-card {
    border: 1px solid #fed7aa; border-radius: 8px; background: #fffbeb;
    padding: 9px 12px; margin-bottom: 12px; font-size: 11px; color: #7c2d12;
  }
  .audit-card b { color: #9a3412; }
  .whatif-strip {
    display: flex; align-items: center; gap: 5px; flex-wrap: wrap; padding: 6px 12px;
    background: #fff7ed; border-bottom: 1px solid #fed7aa; font-size: 11px; color: #7c2d12;
  }
  .whatif-strip .wi-lbl { font-weight: 700; color: #9a3412; margin-right: 2px; }
  .wi-btn {
    border: 1px solid #fdba74; background: #ffffff; color: #9a3412; border-radius: 4px;
    padding: 2px 7px; font-size: 10.5px; font-weight: 600; cursor: pointer; font-variant-numeric: tabular-nums;
  }
  .wi-btn:hover { background: #ffedd5; }
  .wi-btn.active { background: #ea580c; color: #ffffff; border-color: #c2410c; }
  .wi-btn.actual-btn { border-color: #60a5fa; color: #1d4ed8; }
  .wi-btn.actual-btn.active { background: #2563eb; color: #ffffff; border-color: #1d4ed8; }
  .wi-meta { margin-left: auto; font-size: 10.5px; color: #9a3412; font-variant-numeric: tabular-nums; }
  .whatif-panel {
    border: 1px solid #fed7aa; border-radius: 8px; background: #ffffff;
    margin-bottom: 12px; overflow: hidden;
  }
  .whatif-panel .wp-hdr {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    padding: 7px 12px; background: #fff7ed; border-bottom: 1px solid #fed7aa;
    font-size: 11.5px; font-weight: 700; color: #9a3412;
  }
  .wi-badge-pass { background: #dcfce7; color: #166534; padding: 1px 5px; border-radius: 3px; font-weight: 700; font-size: 10px; }
  .wi-badge-dim { background: #f1f5f9; color: #64748b; padding: 1px 5px; border-radius: 3px; font-weight: 600; font-size: 10px; }

  #macWfWrap {
    padding: 8px 14px 10px; background: #ffffff; border-bottom: 1px solid #e2e8f0; display: none;
    font-variant-numeric: tabular-nums;
  }
  .wf-box {
    border: 1px solid #cbd5e1; border-radius: 8px; background: #f8fafc; overflow: hidden;
  }
  .wf-hdr {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    padding: 6px 12px; background: #f1f5f9; border-bottom: 1px solid #e2e8f0;
  }
  .wf-title { font-size: 12px; font-weight: 700; color: #0f172a; display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .wf-pill {
    font-size: 10.5px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
    background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0;
  }
  .wf-pill-sub {
    font-size: 10.5px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
    background: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe;
  }
  .wf-body { padding: 8px 12px 10px; background: #ffffff; }
  .wf-legend {
    display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 7px;
    font-size: 10.5px; color: #334155;
  }
  .wf-lg { display: inline-flex; align-items: center; gap: 5px; font-weight: 600; }
  .wf-sw { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .wf-rows { display: flex; flex-direction: column; gap: 5px; }
  .wf-row {
    display: grid; grid-template-columns: 205px 1fr 225px; align-items: center; gap: 10px;
    padding: 3px 6px; border-radius: 6px; border: 1px solid transparent; cursor: pointer;
  }
  @media (max-width: 960px) { .wf-row { grid-template-columns: 160px 1fr 180px; } }
  .wf-row:hover { background: #f8fafc; border-color: #e2e8f0; }
  .wf-row.active { background: #eff6ff; border-color: #93c5fd; }
  .wf-lbl { font-size: 11px; color: #0f172a; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .wf-track {
    width: 100%; height: 20px; background: #f1f5f9; border-radius: 4px; position: relative;
    display: flex; align-items: stretch; overflow: hidden;
  }
  .wf-bar-group {
    display: flex; height: 100%; gap: 2px; background: #ffffff; border-radius: 4px; overflow: hidden;
  }
  .wf-seg {
    height: 100%; display: flex; align-items: center; justify-content: center;
    color: #ffffff; font-size: 9.5px; font-weight: 700; overflow: hidden; white-space: nowrap;
    transition: opacity 0.12s;
  }
  .wf-seg:hover { opacity: 0.84; }
  .wf-meta { font-size: 11px; text-align: right; color: #1e293b; white-space: nowrap; }
  .wf-substrip {
    margin-top: 8px; padding-top: 7px; border-top: 1px dashed #e2e8f0;
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 10.5px; color: #334155;
  }
  .wf-chip {
    display: inline-flex; align-items: center; gap: 4px; padding: 2px 7px;
    border-radius: 4px; background: #f8fafc; border: 1px solid #e2e8f0; color: #1e293b;
  }

  #tileWinBar { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 8px; align-items: center; }
  .win-btn {
    padding: 4px 10px; border: 1px solid #cbd5e1; border-radius: 5px; background: #ffffff;
    cursor: pointer; font-size: 11.5px; color: #1e293b;
  }
  .win-btn.active { background: #2563eb; color: #ffffff; border-color: #2563eb; font-weight: 600; }
  .degrade-note {
    padding: 8px 12px; margin-bottom: 8px; border-radius: 6px;
    background: #fffbeb; border: 1px solid #fde68a; color: #92400e; font-size: 11.5px;
  }
  footer.note {
    margin: 6px 14px 18px; padding: 9px 12px; background: #ffffff; border: 1px solid #e2e8f0;
    border-radius: 6px; font-size: 10.5px; color: #475569; line-height: 1.6;
  }
  #tooltip {
    position: fixed; pointer-events: none; background: rgba(15,23,42,0.95); color: #f8fafc;
    padding: 7px 10px; border-radius: 6px; font-size: 11px; line-height: 1.48;
    display: none; z-index: 90; max-width: 410px; white-space: pre-line;
    box-shadow: 0 6px 18px rgba(0,0,0,0.22); font-variant-numeric: tabular-nums;
  }
</style>
</head>
<body>
<div id="app">
  <div id="topbar">
    <span id="docTitle">__PAGE_TITLE__</span>
    <span id="chipBadge" class="badge badge-chip"></span>
    <span id="statusBadge" class="badge badge-ok"></span>
    <select id="variantSel" style="display:none" title="切换编译变体对照"></select>
    <label id="lockWinWrap" class="lock-lbl" style="display:none" title="切换变体时保持相同相对时间窗口以便直接 A/B 对比">
      <input type="checkbox" id="chkLockWin" checked> 锁定相对视窗对比
    </label>
    <div class="view-tabs">
      <button id="tabGlobalView" class="active">① 全局时间线 + L1M/L2M 联动曲线</button>
      <button id="tabTileView">② Tile 微秒级窗口下钻</button>
    </div>
    <div class="mode-grp" title="鼠标拖拽行为切换：默认框选后自动放大并重算指标">
      <button id="modeZoom" class="active">🔍 拖拽框选放大</button>
      <button id="modeSelect">📏 纯框选不放大</button>
      <button id="modePan">✋ 拖动平移</button>
    </div>
    <button id="btnZoomBack" class="ctrl-btn" disabled title="返回上一次缩放视窗 (快捷键 Backspace)">↩ 返回上一级</button>
    <button id="btnZoomIn" class="ctrl-btn">放大 +</button>
    <button id="btnZoomOut" class="ctrl-btn">缩小 −</button>
    <button id="btnReset" class="ctrl-btn">复位全景</button>
    <button id="btnClearSel" class="ctrl-btn" title="清除高亮选区或复位 (Esc)">清除/Esc</button>
    <span id="hint">直接拖拽任意画布即可框选自动放大 · 顶部缩略条可拖动视窗 · 双击画布复位全景 · Backspace 返回上一级</span>
  </div>

  <div id="cmpWrap"></div>
  <div id="kpiStrip" class="kpi-strip"></div>
  <div id="macWfWrap"></div>

  <div id="globalViewWrap">
    <div id="minimapWrap" title="全景缩略导航条：拖拽中间视窗平移，拖拽左右蓝边调整缩放宽度，在空白处拖拽直接框选定位">
      <canvas id="cvMinimap"></canvas>
    </div>
    <div id="canvasWrap"><canvas id="tlCanvas"></canvas></div>
    <div id="legendBar"></div>
    <div id="rangebar">
      <span id="rangeInfo"></span>
      <span id="rangeSummary"></span>
      <div class="quick-wins" id="quickWins"></div>
    </div>

    <div id="subTabs">
      <button id="subBtnCurves" class="sub-tab-btn active">L1M / L2M Occupancy 与 DDR / L2M / TAE / VPU 单轴同步曲线（拖拽框选自动放大 &amp; 十字准星联动）</button>
      <button id="subBtnTable" class="sub-tab-btn">选区硬件单元统计 · VPU 反汇编算子拆解 · L2M 复用审计 · 四账合一阶段明细表</button>
      <input id="filterBox" type="text" placeholder="按阶段名过滤 (如 attn / encoder / blocks)...">
    </div>

    <div id="curvesPanel">
      <div id="degradeNotice" class="degrade-note" style="display:none"></div>

      <div class="curve-card" id="cardOcc">
        <div class="curve-hdr">
          <span class="curve-title">
            <span id="titleOcc">1. 片上 L1M &amp; L2M 1μs 真实活区占用率曲线</span>
            <select id="vpuBoundSel" class="mini-sel" title="切换 VPU/SPU 层级 L1M 驻留包络上下界">
              <option value="layer">L1M 口径: 含 VPU/SPU 层包络 (上界)</option>
              <option value="strict">L1M 口径: 严格生命周期下界</option>
              <option value="acu">L1M 口径: 纯 ACU 指令槽位</option>
            </select>
            <select id="l2mQuotaSel" class="mini-sel" style="display:none;background:#fff7ed;border-color:#fdba74;color:#9a3412;font-weight:600" title="离线推算不同 L2M 配额（0–24 MiB）下的 L2M 占用率与 DDR Spill 曲线，无需重编 HBM"></select>
          </span>
          <div class="curve-legend">
            <span class="cl-item"><span class="cl-sw" style="background:#2563eb"></span>L1M 平均占用 (MiB)</span>
            <span class="cl-item"><span class="cl-sw area" style="background:#93c5fd"></span>L1M 窗内峰值带</span>
            <span class="cl-item"><span class="cl-sw dash" style="border-color:#64748b"></span>L1M 纯 ACU 基线</span>
            <span class="cl-item"><span class="cl-sw" style="background:#ea580c"></span>L2M 平均占用 (MiB)</span>
            <span class="cl-item"><span class="cl-sw area" style="background:#fdba74"></span>L2M 窗内峰值带</span>
            <span class="cl-item"><span class="cl-sw dash" style="border-color:#94a3b8"></span>实测 L2M 参照线</span>
            <span class="cl-item"><span class="cl-sw dash" style="border-color:#2563eb"></span>L1M 容量上限</span>
            <span class="cl-item"><span class="cl-sw dash" style="border-color:#ea580c"></span>L2M 配额上限</span>
          </div>
        </div>
        <div id="l2mWhatIfStrip" class="whatif-strip" style="display:none"></div>
        <div class="curve-body"><canvas id="cvOcc"></canvas></div>
        <div class="curve-foot" id="footOcc"></div>
      </div>

      <div class="curve-card" id="cardDdr">
        <div class="curve-hdr">
          <span class="curve-title" id="titleDdr">2. DDR 五分类实测带宽拆解（GB/s）— Weight Load / Temp Activation Spill (Load &amp; Store) / Model IO</span>
          <div class="curve-legend" id="legendDdr">
            <span class="cl-item"><span class="cl-sw area" style="background:#2563eb"></span>DDR Load: Weight/Const</span>
            <span class="cl-item"><span class="cl-sw area" style="background:#f59e0b"></span>DDR Load: Temp Activation</span>
            <span class="cl-item"><span class="cl-sw area" style="background:#06b6d4"></span>DDR Load: Model Input</span>
            <span class="cl-item"><span class="cl-sw" style="background:#dc2626"></span>DDR Store: Temp Activation (Spill!)</span>
            <span class="cl-item"><span class="cl-sw" style="background:#7c3aed"></span>DDR Store: Model Output</span>
          </div>
        </div>
        <div class="curve-body"><canvas id="cvDdr"></canvas></div>
        <div class="curve-foot" id="footDdr"></div>
      </div>

      <div class="curve-card" id="cardL2m">
        <div class="curve-hdr">
          <span class="curve-title">3. 片上 L2M 缓存读写带宽（GB/s）— Load (L2M→L1M) vs Store (L1M→L2M)</span>
          <div class="curve-legend">
            <span class="cl-item"><span class="cl-sw area" style="background:#16a34a"></span>L2M Load</span>
            <span class="cl-item"><span class="cl-sw" style="background:#0d9488"></span>L2M Store</span>
          </div>
        </div>
        <div class="curve-body"><canvas id="cvL2m"></canvas></div>
        <div class="curve-foot" id="footL2m"></div>
      </div>

      <div class="curve-card" id="cardTops">
        <div class="curve-hdr">
          <span class="curve-title">
            <span id="titleTops">4. TAE 矩阵有效算力曲线（单轴 TOPS · 动态频率双分母）</span>
            <select id="compChartMode" class="mini-sel" style="background:#eff6ff;border-color:#93c5fd;color:#1e40af;font-weight:600" title="严格单 Y 轴切换：TAE 矩阵 TOPS / 核心计算单元忙碌率 (%) / VPU &amp; VAE 矢量 GOPS">
              <option value="tae">单轴视图: TAE 矩阵算力 (TOPS)</option>
              <option value="util">单轴视图: 计算单元忙碌率 (0–100% · 含 VPU)</option>
              <option value="vpu_vae">单轴视图: VPU &amp; VAE 矢量算力 (GOPS)</option>
            </select>
          </span>
          <div class="curve-legend" id="legendTops"></div>
        </div>
        <div class="curve-body"><canvas id="cvTops"></canvas></div>
        <div class="curve-foot" id="footTops"></div>
      </div>

      <div class="curve-card" id="cardVpu" style="display:none">
        <div class="curve-hdr">
          <span class="curve-title" id="titleVpu">5. VPU (SIMD/SFU) &amp; VAE 矢量有效算力曲线（单轴 GOPS · HBM .horizon.vpu_elf + ACU 64-bit 反汇编）</span>
          <div class="curve-legend" id="legendVpu">
            <span class="cl-item"><span class="cl-sw" style="background:#6a4ce2"></span>VPU 有效算力 (GOPS)</span>
            <span class="cl-item"><span class="cl-sw area" style="background:#a78bfa"></span>VPU 算力填充带</span>
            <span class="cl-item"><span class="cl-sw" style="background:#f47230"></span>VAE 有效算力 (GOPS)</span>
          </div>
        </div>
        <div class="curve-body"><canvas id="cvVpu"></canvas></div>
        <div class="curve-foot" id="footVpu"></div>
      </div>
    </div>

    <div id="tablePanel" style="display:none">
      <div class="section-hdr"><span id="unitBarsHdr">选区内各硬件单元忙碌并集统计</span></div>
      <div class="unit-bars" id="unitBars"></div>
      <div id="vpuKernelWrap" style="display:none"></div>
      <div id="l2mWhatIfWrap" style="display:none"></div>
      <div id="l2mAuditWrap" style="display:none"></div>
      <div class="section-hdr">
        <span>四账合一阶段（Segment）明细表（单击行高亮选区，双击行自动放大聚焦至该阶段）</span>
        <span style="font-weight:400;font-size:11px;color:#64748b">「选区忙碌」随当前放大视窗或框选区间实时重算</span>
      </div>
      <div style="overflow-x:auto">
        <table id="segTable" class="data-tbl"></table>
      </div>
    </div>
  </div>

  <div id="tileViewWrap" style="display:none">
    <div id="tileWinBar"></div>
    <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;padding:6px;">
      <canvas id="tileCanvas" height="260" style="cursor:default"></canvas>
    </div>
    <div id="tileStatsWrap" style="margin-top:10px;"></div>
  </div>

  <footer class="note">
    <b>四账合一方法学与 0 字节误差自检说明：</b>
    ① <b>账本一（定义字节有效带宽）</b>：从编译前部署 <code>.bc</code> 提取最小必需张量字节并对多核 <code>repeat/split/onlycore</code> 去重；
    ② <b>账本二（DDR 五分类流量与 Spill）</b>：依据 <code>hbrt4-disas --internal</code> GPR 映射表将每条 Load/Store 精确归入 <code>Weight/Const</code>、<code>Temp Activation (Spill)</code>、<code>ModelInput/Output</code> 与 <code>L2M</code>，与 <code>hbdk4-perf</code> 官方计数器 0 字节误差对齐；
    ③ <b>账本三（1μs L1M/L2M 精确活区）</b>：按 B30 64-bit ACU 指令槽位与板端 <code>hwperf</code> 硬件时间戳逐条 1:1 追踪代际生命周期（支持一键切换 VPU/SPU 层包络上界、严格下界与纯 ACU 基线）；
    ④ <b>账本四（动态频率双分母 TOPS）</b>：读取板端 <code>devfreq</code> 实际频率线性换算理论代价模型峰值与微基准实测上限（原生同构支持 J6P、提频版 J6P、J6H、J6M 与 S6P）；
    ⑤ <b>VPU &amp; VAE 矢量有效算力反汇编</b>：无需 <code>debug_info</code>，直接解码 HBM 内嵌 <code>.horizon.vpu_elf</code>（64-bit VPU ISA / 循环行程 / <code>CB0</code> 标量）与 <code>.horizon.acu_elf</code>（<code>Ipb32Vpu</code> / <code>Apb32Iaid</code> / <code>VAE</code> 触发链），与板端 <code>.core_0.log</code> <code>Vpu0/Vpu1</code> 硬件时间戳 1:1 对齐还原微秒级 GOPS 曲线与 Kernel 算术强度。
  </footer>
</div>
<div id="tooltip"></div>

<script>
const REPORT = __REPORT_JSON__;
// Distinct stage palette: index 0 = IO slate, index 1..17 = vivid non-grey module colors, "other" explicitly mapped to neutral light slate
const PALETTE = [
  "#475569", "#2563eb", "#ea580c", "#0d9488", "#7c3aed", "#0284c7",
  "#16a34a", "#d97706", "#e11d48", "#4f46e5", "#0891b2", "#65a30d",
  "#c026d3", "#dc2626", "#059669", "#b45309", "#9333ea", "#0369a1"
];
const UNIT_COLORS = {
  LOAD: "#257de0", STORE: "#ec4647", TAE: "#00b894", VAE: "#f47230",
  VPU: "#6a4ce2", TRANS: "#f2a600", AAE: "#008a17", SPU: "#0284c7"
};
const PAD_L = 82, PAD_R = 54;

let state = {
  varIdx: 0,
  mainTab: "global",
  subTab: "curves",
  dragMode: "zoom",     // "zoom" (default Brush-to-Zoom!) | "select" (range overlay only) | "pan"
  vpuBound: "layer",    // "layer" | "strict" | "acu"
  compChartMode: "tae", // "tae" | "util" | "vpu_vae" (strictly single-Y-axis per mode)
  l2mQuotaMode: "actual", // "actual" | quota key string (e.g. "0", "4", "6", "8", "12", "16", "24")
  viewT0: 0,
  viewT1: 100,
  zoomStack: [],        // History stack of [viewT0, viewT1] for instant Back navigation
  selT0: null,
  selT1: null,
  selSegs: new Set(),
  collapsedCores: new Set(),
  sortKey: "start",
  sortDesc: false,
  filterText: "",
  tileWinIdx: 0,
  wfCollapsed: false,
  hoverX: null,
  drag: null,           // Main canvas drag state
  miniDrag: null,       // Minimap brush drag state
};

function curVar() { return REPORT.variants[state.varIdx]; }
function fmt(v, d=2) { return (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d); }
function escHtml(s) {
  return String(s === null || s === undefined ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}
function ensureEventIndex(v) {
  if (v._evIdxBuilt) return;
  const byStart = (v.events || []).slice().sort((a, b) => a.start - b.start);
  const pMax = new Float64Array(byStart.length);
  const lanes = {};
  let mx = -Infinity;
  for (let i = 0; i < byStart.length; i++) {
    const e = byStart[i];
    if (e.end > mx) mx = e.end;
    pMax[i] = mx;
    const lk = `${e.core}_${e.unit}`;
    (lanes[lk] || (lanes[lk] = [])).push(e);
  }
  const laneIdx = {};
  for (const lk of Object.keys(lanes)) {
    const arr = lanes[lk];
    const lm = new Float64Array(arr.length);
    let lmx = -Infinity;
    for (let i = 0; i < arr.length; i++) {
      if (arr[i].end > lmx) lmx = arr[i].end;
      lm[i] = lmx;
    }
    laneIdx[lk] = { arr, pMax: lm };
  }
  v._evByStart = byStart;
  v._evPMax = pMax;
  v._evLaneIdx = laneIdx;
  v._evIdxBuilt = true;
}
function _bsearchInterval(arr, pMax, t) {
  const n = arr.length;
  if (!n || t < arr[0].start || t > pMax[n - 1]) return null;
  let lo = 0, hi = n - 1, pos = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid].start <= t) { pos = mid; lo = mid + 1; }
    else hi = mid - 1;
  }
  for (let i = pos; i >= 0 && pMax[i] >= t; i--) {
    if (arr[i].end >= t) return arr[i];
  }
  return null;
}
function findEventAt(v, t) {
  ensureEventIndex(v);
  return _bsearchInterval(v._evByStart, v._evPMax, t);
}
function findLaneEventAt(v, core, unitIdx, t) {
  ensureEventIndex(v);
  const bucket = v._evLaneIdx[`${core}_${unitIdx}`];
  return bucket ? _bsearchInterval(bucket.arr, bucket.pMax, t) : null;
}
let _canvasRafId = 0;
function scheduleCanvasRedraw() {
  if (_canvasRafId) return;
  _canvasRafId = requestAnimationFrame(() => {
    _canvasRafId = 0;
    redrawCanvasesOnly();
  });
}
let _hoverRafId = 0;
let _pendingHover = null;
function scheduleHoverTooltip(cid, cv, ev) {
  _pendingHover = { cid, cv, clientX: ev.clientX, clientY: ev.clientY };
  if (_hoverRafId) return;
  _hoverRafId = requestAnimationFrame(() => {
    _hoverRafId = 0;
    if (!_pendingHover || state.drag || state.miniDrag) return;
    const p = _pendingHover;
    _pendingHover = null;
    showSynchronizedTooltip(p.cid, p.cv, p);
  });
}
function fmtTimeSpan(us) {
  if (us >= 1000.0) return (us / 1000.0).toFixed(2) + " ms";
  return us.toFixed(1) + " μs";
}
function fmtMs(us) {
  if (state.viewT1 - state.viewT0 < 1200.0) return (us / 1000.0).toFixed(3) + " ms";
  return (us / 1000.0).toFixed(2) + " ms";
}

function segColor(v, segIdx) {
  const name = (v.seg_order && v.seg_order[segIdx]) || "";
  if (name === "IO / input-output") return "#475569";
  if (name === "other") return "#94a3b8";
  return PALETTE[(segIdx % (PALETTE.length - 1)) + 1];
}

function getL1mArrays(c) {
  if (!c) return { avg: null, max: null };
  if (state.vpuBound === "acu" && c.l1m_avg_acu) return { avg: c.l1m_avg_acu, max: c.l1m_max_acu || c.l1m_max };
  if (state.vpuBound === "strict" && c.l1m_avg_strict) return { avg: c.l1m_avg_strict, max: c.l1m_max_strict || c.l1m_max };
  return { avg: c.l1m_avg, max: c.l1m_max };
}

function getEffectiveL2mState(v) {
  const c = v.l2_curves || {};
  const s = v.l2_summary || {};
  const wi = v.l2_whatif;
  const compiledCap = s.l2m_cap_mb || 0.0;
  if (state.l2mQuotaMode !== "actual" && wi && wi.by_quota && wi.by_quota[state.l2mQuotaMode]) {
    const sim = wi.by_quota[state.l2mQuotaMode];
    const sc = sim.curves || {};
    return {
      isSim: true,
      modeKey: state.l2mQuotaMode,
      capMb: sim.quota_mb,
      compiledCapMb: compiledCap,
      l2m_avg: sc.l2m_avg || c.l2m_avg,
      l2m_max: sc.l2m_max || c.l2m_max,
      l2m_ld: sc.l2m_ld || c.l2m_ld,
      l2m_st: sc.l2m_st || c.l2m_st,
      ddr_ld_act: sc.ddr_ld_act || c.ddr_ld_act,
      ddr_st_act: sc.ddr_st_act || c.ddr_st_act,
      actual_l2m_avg: c.l2m_avg,
      simObj: sim,
      summaryL2Avg: sim.l2m_avg_mb,
      summaryL2Pk: sim.l2m_peak_mb,
      summaryDdrStAct: sim.ddr_st_act_mb,
      summaryDdrLdAct: sim.ddr_ld_act_mb,
      summaryDdrTot: sim.ddr_total_mb,
      summaryL2Ld: sim.l2m_ld_mb,
      summaryL2St: sim.l2m_st_mb,
    };
  }
  return {
    isSim: false,
    modeKey: "actual",
    capMb: compiledCap,
    compiledCapMb: compiledCap,
    l2m_avg: c.l2m_avg,
    l2m_max: c.l2m_max,
    l2m_ld: c.l2m_ld,
    l2m_st: c.l2m_st,
    ddr_ld_act: c.ddr_ld_act,
    ddr_st_act: c.ddr_st_act,
    actual_l2m_avg: c.l2m_avg,
    simObj: null,
    summaryL2Avg: s.l2m_avg_mb,
    summaryL2Pk: s.l2m_peak_mb,
    summaryDdrStAct: s.ddr_st_act_mb,
    summaryDdrLdAct: s.ddr_ld_act_mb,
    summaryDdrTot: v.ddr_measured_total_mb,
    summaryL2Ld: s.l2m_ld_mb,
    summaryL2St: s.l2m_st_mb,
  };
}

function setL2mQuotaMode(modeKey) {
  state.l2mQuotaMode = modeKey;
  const sel = document.getElementById("l2mQuotaSel");
  if (sel) sel.value = modeKey;
  renderAll();
}

function renderL2mWhatIfControls() {
  const v = curVar();
  const wi = v.l2_whatif;
  const cs = v.chip_spec || {};
  const noPhysL2m = (cs.whole_chip_l2m_mb !== undefined && cs.whole_chip_l2m_mb <= 0) || (wi && wi.supported === false);
  const sel = document.getElementById("l2mQuotaSel");
  const strip = document.getElementById("l2mWhatIfStrip");
  if (!sel || !strip) return;
  if (!v.has_l2 || noPhysL2m || !wi || !wi.quota_keys || !wi.quota_keys.length) {
    sel.style.display = "none";
    if (v.has_l2 && noPhysL2m) {
      strip.style.display = "flex";
      strip.innerHTML = `<span class="wi-lbl">L2M 容量推演:</span><span class="wi-meta">物理无 L2M (${escHtml(cs.bpu_arch || "B30GA")})</span>`;
    } else {
      strip.style.display = "none";
    }
    state.l2mQuotaMode = "actual";
    return;
  }
  if (state.l2mQuotaMode !== "actual" && !(wi.by_quota && wi.by_quota[state.l2mQuotaMode])) {
    state.l2mQuotaMode = "actual";
  }
  const cCap = wi.compiled_l2m_mb || 0;
  sel.style.display = "inline-block";
  sel.innerHTML =
    `<option value="actual">L2M 视图: 实测编译 (${cCap}M)</option>` +
    wi.quota_keys.map(qk => {
      const s = wi.by_quota[qk];
      return `<option value="${escHtml(qk)}">L2M 推算: ${escHtml(qk)} MiB (均${fmt(s.l2m_avg_mb)}M · 省${fmt(s.ddr_saved_vs_0m_mb,1)}M)</option>`;
    }).join("");
  sel.value = state.l2mQuotaMode;

  strip.style.display = "flex";
  const eff = getEffectiveL2mState(v);
  const vc = wi.validation_at_compiled;
  const occValSuffix = (vc && vc.occ_mae_mb !== undefined)
    ? ` · 曲线 MAE ${fmt(vc.occ_mae_mb, 2)}M (r=${fmt(vc.occ_pearson_r, 3)})`
    : "";
  const valInfo = vc
    ? `自检 @${vc.compiled_l2m_mb}M: 流量误差 ${vc.err_pct_of_heap >= 0 ? "+" : ""}${vc.err_pct_of_heap}% Heap${occValSuffix}`
    : `总可提升 Heap ${fmt(wi.total_heap_mb, 1)} MiB (${wi.n_tensor_units} 张量单元)`;
  const modeMeta = eff.isSim
    ? `当前推算 <b>${eff.capMb} MiB</b>：L2M 均 <b>${fmt(eff.simObj.l2m_avg_mb)}M (${fmt(eff.simObj.l2m_avg_pct,1)}%)</b> · 省 DDR <b>${fmt(eff.simObj.ddr_saved_vs_0m_mb,1)}M</b> (${fmt(eff.simObj.heap_covered_pct,1)}% Heap) · ${valInfo}`
    : `点击任意配额即可离线推算该 L2M 容量下的占用率与 Spill 曲线（无需重编 HBM） · ${valInfo}`;

  const btnsHtml =
    `<button class="wi-btn actual-btn ${state.l2mQuotaMode==='actual'?'active':''}" data-qk="actual">实测 (${cCap}M)</button>` +
    wi.quota_keys.map(qk =>
      `<button class="wi-btn ${state.l2mQuotaMode===qk?'active':''}" data-qk="${escHtml(qk)}">${escHtml(qk)}M</button>`
    ).join("");
  strip.innerHTML = `<span class="wi-lbl">L2M 容量推演 (What-If):</span>${btnsHtml}<span class="wi-meta">${modeMeta}</span>`;
  strip.querySelectorAll("button.wi-btn").forEach(btn => {
    btn.onclick = () => setL2mQuotaMode(btn.getAttribute("data-qk"));
  });
}

function pushZoomHistory() {
  const top = state.zoomStack.length ? state.zoomStack[state.zoomStack.length - 1] : null;
  if (!top || Math.abs(top[0] - state.viewT0) > 0.5 || Math.abs(top[1] - state.viewT1) > 0.5) {
    state.zoomStack.push([state.viewT0, state.viewT1]);
    if (state.zoomStack.length > 25) state.zoomStack.shift();
  }
  updateZoomButtons();
}

function popZoomHistory() {
  if (!state.zoomStack.length) return;
  const [p0, p1] = state.zoomStack.pop();
  state.viewT0 = p0;
  state.viewT1 = p1;
  updateZoomButtons();
  renderAll();
}

function updateZoomButtons() {
  const backBtn = document.getElementById("btnZoomBack");
  if (backBtn) {
    backBtn.disabled = state.zoomStack.length === 0;
    backBtn.textContent = state.zoomStack.length > 0 ? `↩ 返回上一级 (${state.zoomStack.length})` : "↩ 返回上一级";
  }
  ["modeZoom", "modeSelect", "modePan"].forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    const m = id === "modeZoom" ? "zoom" : (id === "modeSelect" ? "select" : "pan");
    el.classList.toggle("active", state.dragMode === m);
  });
}

function getActiveRange() {
  const v = curVar();
  if (state.selT0 !== null && state.selT1 !== null && state.selT1 > state.selT0 + 0.05) {
    return [Math.max(0, state.selT0), Math.min(v.t_end, state.selT1), true];
  }
  return [state.viewT0, state.viewT1, false];
}

function isFullView(t0, t1, isSel) {
  const v = curVar();
  return !isSel && t0 <= 1.0 && t1 >= v.t_end - 1.0;
}

function initVariantBounds(preserveRelative = false, oldEnd = null, oldV0 = 0, oldV1 = 0, oldS0 = null, oldS1 = null) {
  const v = curVar();
  state.zoomStack = [];
  if (preserveRelative && oldEnd && oldEnd > 0) {
    const scale = v.t_end / oldEnd;
    state.viewT0 = Math.max(0, Math.min(v.t_end - 5, oldV0 * scale));
    state.viewT1 = Math.max(state.viewT0 + 5, Math.min(v.t_end, oldV1 * scale));
    if (oldS0 !== null && oldS1 !== null && oldS1 > oldS0) {
      state.selT0 = Math.max(0, oldS0 * scale);
      state.selT1 = Math.min(v.t_end, oldS1 * scale);
    } else {
      state.selT0 = null; state.selT1 = null;
    }
  } else {
    state.viewT0 = v.t_start || 0;
    state.viewT1 = Math.max(state.viewT0 + 1, v.t_end || v.latency_us || 100);
    state.selT0 = null; state.selT1 = null;
  }
  state.selSegs.clear();
  state.tileWinIdx = 0;
  updateZoomButtons();
}

function setupCanvas(cv, cssH, customCursor = null) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = (cv.parentElement && cv.parentElement.clientWidth) ? cv.parentElement.clientWidth : 1020;
  cv.width = Math.round(cssW * dpr);
  cv.height = Math.round(cssH * dpr);
  cv.style.height = cssH + "px";
  if (customCursor !== null) {
    cv.style.cursor = customCursor;
    cv.classList.remove("pan-cursor");
  } else {
    cv.style.cursor = "";
    cv.classList.toggle("pan-cursor", state.dragMode === "pan");
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, W: cssW, H: cssH };
}

function tToX(t, W) {
  return PAD_L + ((t - state.viewT0) / Math.max(1e-6, state.viewT1 - state.viewT0)) * (W - PAD_L - PAD_R);
}
function xToT(x, W) {
  return state.viewT0 + ((x - PAD_L) / Math.max(1, W - PAD_L - PAD_R)) * (state.viewT1 - state.viewT0);
}

function unionIntervals(ivs) {
  if (!ivs || !ivs.length) return 0;
  ivs.sort((a, b) => a[0] - b[0]);
  let tot = 0, cs = ivs[0][0], ce = ivs[0][1];
  for (let i = 1; i < ivs.length; i++) {
    const s = ivs[i][0], e = ivs[i][1];
    if (s <= ce) { if (e > ce) ce = e; }
    else { tot += ce - cs; cs = s; ce = e; }
  }
  return tot + (ce - cs);
}

function computeRangeMetrics(t0, t1) {
  const v = curVar();
  const durUs = Math.max(1e-3, t1 - t0);
  const durMs = durUs / 1000.0;
  if (v.has_l2 && v.l2_curves && v.l2_bin_us) {
    const b = v.l2_bin_us;
    const i0 = Math.max(0, Math.floor(t0 / b));
    const i1 = Math.min(v.l2_n_bins, Math.max(i0 + 1, Math.ceil(t1 / b)));
    const c = v.l2_curves;
    const l1Arr = getL1mArrays(c);
    const effL2 = getEffectiveL2mState(v);
    let l1Weighted = 0, l1Max = 0, l2Weighted = 0, l2Max = 0, wSumUs = 0;
    let wt = 0, lAct = 0, lIn = 0, sAct = 0, sOut = 0, l2Ld = 0, l2St = 0;
    let topsW = 0, vpuGopsW = 0, vaeGopsW = 0;
    let compW = 0, taeW = 0, vaeW = 0, vpuW = 0, ldW = 0, stW = 0;

    for (let i = i0; i < i1; i++) {
      const binStart = i * b, binEnd = (i + 1) * b;
      const ovUs = Math.max(0, Math.min(t1, binEnd) - Math.max(t0, binStart));
      const wUs = ovUs > 0 ? ovUs : (i1 - i0 === 1 ? durUs : 0);
      if (wUs <= 0) continue;
      wSumUs += wUs;
      const fac = wUs / 1048.576; // GB/s * wUs * 1000 / 1048576 -> MiB inside overlapped window
      const l1a = l1Arr.avg[i] || 0, l1m = l1Arr.max[i] || 0;
      const l2a = (effL2.l2m_avg && effL2.l2m_avg[i]) || 0, l2m = (effL2.l2m_max && effL2.l2m_max[i]) || 0;
      l1Weighted += l1a * wUs; if (l1m > l1Max) l1Max = l1m;
      l2Weighted += l2a * wUs; if (l2m > l2Max) l2Max = l2m;
      wt += (c.ddr_ld_wt[i] || 0) * fac;
      lAct += ((effL2.ddr_ld_act && effL2.ddr_ld_act[i]) || 0) * fac;
      lIn += (c.ddr_ld_in[i] || 0) * fac;
      sAct += ((effL2.ddr_st_act && effL2.ddr_st_act[i]) || 0) * fac;
      sOut += (c.ddr_st_out[i] || 0) * fac;
      l2Ld += ((effL2.l2m_ld && effL2.l2m_ld[i]) || 0) * fac;
      l2St += ((effL2.l2m_st && effL2.l2m_st[i]) || 0) * fac;
      topsW += (c.tops[i] || 0) * wUs;
      vpuGopsW += (c.vpu_gops ? (c.vpu_gops[i] || 0) : 0) * wUs;
      vaeGopsW += (c.vae_gops ? (c.vae_gops[i] || 0) : 0) * wUs;
      compW += (c.util_comp ? (c.util_comp[i] || 0) : 0) * wUs;
      taeW += (c.util_tae ? (c.util_tae[i] || 0) : 0) * wUs;
      vaeW += (c.util_vae ? (c.util_vae[i] || 0) : 0) * wUs;
      vpuW += (c.util_vpu ? (c.util_vpu[i] || 0) : 0) * wUs;
      ldW += (c.util_load ? (c.util_load[i] || 0) : 0) * wUs;
      stW += (c.util_store ? (c.util_store[i] || 0) : 0) * wUs;
    }
    const denomUs = Math.max(1e-6, wSumUs);
    const binDurS = denomUs * 1e-6;
    const ddrLd = wt + lAct + lIn;
    const ddrSt = sAct + sOut;
    const ddrTot = ddrLd + ddrSt;
    const ddrBw = (ddrTot * 1.048576 / 1000.0) / binDurS;
    const l2Bw = ((l2Ld + l2St) * 1.048576 / 1000.0) / binDurS;
    return {
      hasL2: true, durUs, durMs,
      l1Avg: l1Weighted / denomUs, l1Max, l2Avg: l2Weighted / denomUs, l2Max,
      wt, lAct, lIn, sAct, sOut, ddrLd, ddrSt, ddrTot, ddrBw,
      l2Ld, l2St, l2Bw,
      topsAvg: topsW / denomUs,
      vpuGopsAvg: vpuGopsW / denomUs,
      vpuActiveGops: vpuW > 1e-6 ? (vpuGopsW / vpuW) : 0.0,
      vpuOpsM: vpuGopsW / 1000.0,
      vaeGopsAvg: vaeGopsW / denomUs,
      vaeActiveGops: vaeW > 1e-6 ? (vaeGopsW / vaeW) : 0.0,
      vaeOpsM: vaeGopsW / 1000.0,
      compPct: (compW / denomUs) * 100.0,
      taePct: (taeW / denomUs) * 100.0,
      vaePct: (vaeW / denomUs) * 100.0,
      vpuPct: (vpuW / denomUs) * 100.0,
      ldPct: (ldW / denomUs) * 100.0,
      stPct: (stW / denomUs) * 100.0,
    };
  }
  let ddrTot = 0, ddrBw = 0;
  const iv = v.interval_whole_chip;
  if (iv && iv.load_mbps && iv.load_mbps.length) {
    const bu = iv.bin_us || 10;
    const i0 = Math.max(0, Math.floor(t0 / bu));
    const i1 = Math.min(iv.load_mbps.length, Math.max(i0 + 1, Math.ceil(t1 / bu)));
    let bytesSum = 0, ovSum = 0;
    for (let i = i0; i < i1; i++) {
      const ov = Math.max(0, Math.min(t1, (i + 1) * bu) - Math.max(t0, i * bu));
      bytesSum += ((iv.load_mbps[i] || 0) + (iv.store_mbps[i] || 0)) * ov;
      ovSum += ov;
    }
    ddrTot = bytesSum / 1048576.0;
    ddrBw = (bytesSum / 1e9) / Math.max(1e-6, ovSum * 1e-6);
  }
  return { hasL2: false, durUs, durMs, ddrTot, ddrBw };
}

function buildQuickWins() {
  const v = curVar();
  const wrap = document.getElementById("quickWins");
  wrap.innerHTML = "";
  const lat = v.t_end;
  const addBtn = (text, cls, fn) => {
    const b = document.createElement("button");
    b.textContent = text;
    if (cls) b.className = cls;
    b.onclick = () => { fn(); renderAll(); };
    wrap.appendChild(b);
  };
  addBtn("全景复位", "", () => {
    pushZoomHistory();
    state.viewT0 = 0; state.viewT1 = lat; state.selT0 = null; state.selT1 = null; state.selSegs.clear();
  });

  const topSegs = (v.segments || [])
    .filter(s => s.seg !== "IO / input-output" && s.seg !== "other" && s.busy_us > lat * 0.03)
    .slice()
    .sort((a, b) => b.busy_us - a.busy_us)
    .slice(0, 4)
    .sort((a, b) => a.start - b.start);

  topSegs.forEach(seg => {
    const shortName = seg.seg.length > 22 ? seg.seg.slice(0, 21) + "…" : seg.seg;
    addBtn(shortName, "", () => focusOnSegment(seg.seg_idx));
  });

  if (v.has_l2) {
    const topSpill = (v.segments || [])
      .filter(s => s.seg !== "IO / input-output")
      .slice()
      .sort((a, b) => (b.ddr_st_act_mb || 0) - (a.ddr_st_act_mb || 0))[0];
    if (topSpill && (topSpill.ddr_st_act_mb || 0) > 0.5) {
      const sName = topSpill.seg.length > 15 ? topSpill.seg.slice(0, 14) + "…" : topSpill.seg;
      addBtn(`🔥 Top Spill: ${sName} (${fmt(topSpill.ddr_st_act_mb,1)}M)`, "spill-btn", () => focusOnSegment(topSpill.seg_idx));
    }
  }
}

function renderTopAndKpis() {
  const v = curVar();
  const cs = v.chip_spec || {};
  const l2s = v.l2_summary;
  const [rt0, rt1, isSel] = getActiveRange();
  const full = isFullView(rt0, rt1, isSel);
  const m = computeRangeMetrics(rt0, rt1);
  const zoomRatio = v.t_end / Math.max(0.1, state.viewT1 - state.viewT0);
  const scopeBadge = full
    ? ""
    : `<span class="kpi-scope">${isSel ? "框选实时" : `放大 ${zoomRatio >= 10 ? zoomRatio.toFixed(0) : zoomRatio.toFixed(1)}×`}</span>`;

  const gov = cs.governor ? ` · ${cs.governor}` : "";
  const instInfo = l2s ? ` · ${Number(l2s.n_acu_insts || 0).toLocaleString()} insts` : "";
  const hasPhysL2m = !(cs.whole_chip_l2m_mb !== undefined && cs.whole_chip_l2m_mb <= 0);
  const l2mBadgeTxt = hasPhysL2m ? `总L2M ${fmt(cs.whole_chip_l2m_mb, 0)}M` : `物理无 L2M (${cs.bpu_arch || "B30GA"})`;
  document.getElementById("chipBadge").textContent =
    `${cs.name || "BPU"} · ${fmt(cs.freq_ghz, 2)} GHz${gov} · ${l2mBadgeTxt} · DDR峰值 ${fmt(cs.ddr_peak_gbps, 0)} GB/s${instInfo}`;

  const sb = document.getElementById("statusBadge");
  if (v.has_l2) {
    sb.className = "badge badge-ok";
    sb.textContent = "L1 + L2 四账全开 (0 字节误差)";
  } else {
    sb.className = "badge badge-warn";
    sb.textContent = `L1 整芯片模式 (${v.degrade_reason || "无 ACU 日志"})`;
  }

  const taeDen = (cs.tae_denom && cs.tae_denom.int8) ? cs.tae_denom.int8 : {cost_model_peak: 49.2, measured_limit: 47.4};
  const l1Cap = l2s ? (l2s.l1m_cap_mb || 8.0) : 8.0;
  const effL2 = m.hasL2 ? getEffectiveL2mState(v) : null;
  const l2Cap = effL2 ? effL2.capMb : (l2s ? (l2s.l2m_cap_mb || 0.0) : (cs.whole_chip_l2m_mb || 12.0));

  document.getElementById("rangeInfo").innerHTML =
    (isSel
      ? `<b>已框选子区间：</b>`
      : (full ? `<b>当前全景视窗：</b>` : `<b>当前放大视窗 (${zoomRatio.toFixed(1)}×)：</b>`)) +
    `${fmtMs(rt0)} ~ ${fmtMs(rt1)}（跨度 <b>${fmtTimeSpan(m.durUs)}</b>，占整网 ${fmt(m.durUs / Math.max(1e-3, v.latency_us) * 100, 1)}%）`;

  if (m.hasL2) {
    let fullL1Avg = l2s.l1m_avg_mb, fullL1Pk = l2s.l1m_peak_mb;
    if (state.vpuBound === "acu" && l2s.l1m_avg_mb_acu !== undefined) {
      fullL1Avg = l2s.l1m_avg_mb_acu; fullL1Pk = l2s.l1m_peak_mb_acu;
    } else if (state.vpuBound === "strict" && l2s.l1m_avg_mb_strict !== undefined) {
      fullL1Avg = l2s.l1m_avg_mb_strict; fullL1Pk = l2s.l1m_peak_mb_strict;
    }
    const l1Avg = full ? fullL1Avg : m.l1Avg;
    const l1Pk = full ? fullL1Pk : m.l1Max;
    const l2Avg = full ? effL2.summaryL2Avg : m.l2Avg;
    const l2Pk = full ? effL2.summaryL2Pk : m.l2Max;
    const sAct = full ? effL2.summaryDdrStAct : m.sAct;
    const lAct = full ? effL2.summaryDdrLdAct : m.lAct;
    const wtMb = full ? l2s.ddr_ld_wt_mb : m.wt;
    const ddrTot = full ? effL2.summaryDdrTot : m.ddrTot;
    const l2Ld = full ? effL2.summaryL2Ld : m.l2Ld;
    const l2St = full ? effL2.summaryL2St : m.l2St;
    const l2Tag = effL2.isSim ? `推算 ${l2Cap}M` : `实测 ${l2Cap}M`;

    const vpuTagSummary = (l2s.vpu_busy_us > 0 || m.vpuPct > 0.05)
      ? ` &nbsp;|&nbsp; VPU 活跃 <b style="color:#6a4ce2">${fmt(full && l2s.vpu_active_gops ? l2s.vpu_active_gops : m.vpuActiveGops, 1)} GOPS</b> (忙 ${fmt(full ? l2s.vpu_busy_pct : m.vpuPct, 1)}%)`
      : "";
    document.getElementById("rangeSummary").innerHTML =
      `L1M 均 <b>${fmt(l1Avg)} MiB (${fmt(l1Avg/l1Cap*100,1)}%)</b> / 峰 ${fmt(l1Pk)} MiB &nbsp;|&nbsp; ` +
      (hasPhysL2m
        ? `L2M [${l2Tag}] 均 <b>${fmt(l2Avg)} MiB (${l2Cap>0?fmt(l2Avg/l2Cap*100,1)+'%':'-'})</b> / 峰 ${fmt(l2Pk)} MiB &nbsp;|&nbsp; `
        : `L2M <b>物理无 L2M (${escHtml(cs.bpu_arch || "B30GA")})</b> &nbsp;|&nbsp; `) +
      `激活 Spill 写 <b style="color:#dc2626">${fmt(sAct, 2)} MiB</b> / 重读 <b>${fmt(lAct, 2)} MiB</b>` + vpuTagSummary;

    const effBwFull = v.defined_bytes_mb ? (v.defined_bytes_mb * 1048.576 / Math.max(v.latency_us, 0.001)) : null;
    const measBw = full ? (ddrTot * 1048.576 / Math.max(v.latency_us, 0.001)) : m.ddrBw;
    const audit = v.l2_reuse_audit;
    const l2SubExtra = effL2.isSim
      ? ` · 省 DDR ${fmt(effL2.simObj.ddr_saved_vs_0m_mb,1)}M (${fmt(effL2.simObj.heap_covered_pct,1)}% Heap)`
      : ((full && audit)
        ? ` · 复用率 ${fmt(audit.aggregate_load_ratio,2)}× (甜点 ${audit.recommended_ucp_sweet_spot_mb}M)`
        : (l2Cap > 0 ? ` · L2M 读 ${fmt(l2Ld,1)} / 写 ${fmt(l2St,1)}M` : ""));

    const mw = (v.mac_waterfall && v.mac_waterfall.whole_chip) ? v.mac_waterfall.whole_chip : null;
    const hasIdealMac = !!(mw && mw.ideal_mac_us > 0);
    const topsPrimary = (full && v.whole_tops_a) ? v.whole_tops_a : m.topsAvg;
    const vpuActG = full ? (l2s.vpu_active_gops || m.vpuActiveGops || 0) : m.vpuActiveGops;
    const vpuBusyPct = full ? (l2s.vpu_busy_pct || m.vpuPct || 0) : m.vpuPct;
    const vpuSubNote = (vpuActG > 0 || vpuBusyPct > 0.05)
      ? ` · VPU ${fmt(vpuActG, 1)} GOPS (忙${fmt(vpuBusyPct, 1)}%)`
      : "";
    const kpiTopsVal = (full && hasIdealMac)
      ? `${fmt(topsPrimary, 2)} T · MAC ${fmt(mw.effective_mac_util_pct, 1)}%`
      : (topsPrimary > 0 ? `${fmt(topsPrimary, 2)} TOPS · 忙 ${fmt(m.compPct, 1)}%` : `VPU ${fmt(vpuActG, 1)} GOPS · 忙 ${fmt(m.compPct, 1)}%`);
    const kpiTopsSub = (full && hasIdealMac)
      ? `${v.equiv_int8_tops ? "等效" + fmt(v.equiv_int8_tops, 1) + "T · " : ""}TAE ${fmt(mw.tae_duty_cycle_pct, 1)}%×几何${fmt(mw.tae_active_geom_eff_pct, 1)}%${vpuSubNote}`
      : `TAE ${fmt(m.taePct,1)}% · VAE ${fmt(m.vaePct,1)}%${vpuSubNote || (" · 峰值 " + taeDen.cost_model_peak + "T")}`;

    const cards = [
      {cls: "", lbl: full ? "端到端中位数延迟 (5 runs)" : "当前视窗/选区跨度", val: full ? `${fmt(v.latency_ms, 3)} ms` : fmtTimeSpan(m.durUs), sub: full ? `${fmt(1000.0/Math.max(1e-3,v.latency_ms), 2)} FPS · 极差噪声 ${fmt(v.noise_us, 1)} μs · ${v.n_cores} 核` : `[${fmtMs(rt0)} ~ ${fmtMs(rt1)}] · 占整网 ${fmt(m.durUs/v.latency_us*100,1)}%`},
      {cls: "hi-blue", lbl: `L1M Occupancy (${l1Cap} MiB/核)`, val: `${fmt(l1Avg)} MiB (${fmt(l1Avg/l1Cap*100, 1)}%)`, sub: `峰值 ${fmt(l1Pk)} MiB (${fmt(l1Pk/l1Cap*100, 1)}%)` + (full && l2s.vpu_l1m_ext_events ? ` · 纯ACU峰 ${l2s.l1m_peak_mb_acu}M` : "")},
      {cls: "hi-amber", lbl: hasPhysL2m ? `L2M Occupancy (${effL2.isSim ? "推算 " + l2Cap + " MiB" : "配额 " + l2Cap + " MiB"})` : `L2M Occupancy`, val: hasPhysL2m ? (l2Cap > 0 ? `${fmt(l2Avg)} MiB (${fmt(l2Avg/l2Cap*100, 1)}%)` : (effL2.isSim ? "0 MiB (全 DDR)" : "未启用 L2M")) : `物理无 L2M (${escHtml(cs.bpu_arch || "B30GA")})`, sub: hasPhysL2m ? (l2Cap > 0 ? (`峰值 ${fmt(l2Pk)} MiB` + l2SubExtra) : `整芯片总 L2M ${fmt(cs.whole_chip_l2m_mb,0)}M` + (effL2.isSim ? " · 全部 Heap 落 DDR" : "")) : "全部激活/权重经 DDR 访存"},
      {cls: "hi-red", lbl: effL2.isSim ? `推算 DDR 激活溢出 (@${l2Cap}M)` : "DDR 激活溢出 (Temp Spill)", val: `写 ${fmt(sAct, 1)} · 读 ${fmt(lAct, 1)} M`, sub: `权重读 ${fmt(wtMb, 1)} MiB · 区间 DDR 共 ${fmt(ddrTot, 1)} MiB`, vcls: sAct > 0.1 ? "kpi-spill" : ""},
      {cls: "", lbl: effL2.isSim ? `推算 DDR 带宽 (@${l2Cap}M)` : "定义有效带宽 vs 实测带宽", val: (full && !effL2.isSim && effBwFull !== null) ? `${fmt(effBwFull, 1)} / ${fmt(measBw, 1)} GB/s` : `${fmt(measBw, 1)} GB/s (${effL2.isSim ? "推算" : "实测"})`, sub: (full && v.defined_bytes_mb) ? `定义 ${fmt(v.defined_bytes_mb, 1)}M · 流量放大比 ${fmt(ddrTot/v.defined_bytes_mb, 2)}×` : `区间平均带宽 (峰值 ${cs.ddr_peak_gbps} GB/s)`},
      {cls: "hi-green", lbl: (full && hasIdealMac) ? "有效算力 & 三档 MAC 利用率" : "有效算力 & 计算单元忙碌", val: kpiTopsVal, sub: kpiTopsSub},
    ];
    document.getElementById("kpiStrip").innerHTML = cards.map(c =>
      `<div class="kpi-card ${c.cls}">${scopeBadge}<div class="kpi-label">${c.lbl}</div><div class="kpi-val ${c.vcls||""}">${c.val}</div><div class="kpi-sub">${c.sub}</div></div>`
    ).join("");
  } else {
    document.getElementById("rangeSummary").innerHTML = `实测 DDR 流量 <b>${fmt(full ? v.ddr_measured_total_mb : m.ddrTot, 2)} MiB</b> (${fmt(m.ddrBw, 1)} GB/s)`;
    const effBw = v.defined_bytes_mb ? (v.defined_bytes_mb * 1048.576 / Math.max(v.latency_us, 0.001)) : null;
    const measBw = full ? (v.ddr_measured_total_mb * 1048.576 / Math.max(v.latency_us, 0.001)) : m.ddrBw;
    const mwL1 = (v.mac_waterfall && v.mac_waterfall.whole_chip) ? v.mac_waterfall.whole_chip : null;
    const cards = [
      {lbl: "端到端中位数延迟", val: `${fmt(v.latency_ms, 3)} ms`, sub: `${v.n_cores} 核 · 噪声 ${fmt(v.noise_us, 1)} μs`},
      {lbl: "有效带宽 vs 实测带宽", val: effBw !== null ? `${fmt(effBw, 1)} / ${fmt(measBw, 1)} GB/s` : `${fmt(measBw, 1)} GB/s`, sub: v.defined_bytes_mb ? `定义 ${fmt(v.defined_bytes_mb,1)}M / 实测 ${fmt(v.ddr_measured_total_mb,1)}M` : `实测 ${fmt(v.ddr_measured_total_mb,1)}M`},
      {lbl: "L1M 活区水位", val: "— (L1 模式)", sub: escHtml(v.degrade_reason || "无 .core_0.log")},
      {lbl: "L2M 活区水位", val: hasPhysL2m ? "— (L1 模式)" : `物理无 L2M (${escHtml(cs.bpu_arch || "B30GA")})`, sub: hasPhysL2m ? `整芯片上限 ${fmt(cs.whole_chip_l2m_mb,0)} MiB` : "全部激活/权重经 DDR 访存"},
      {lbl: "当前视窗跨度", val: fmtTimeSpan(m.durUs), sub: `${fmtMs(rt0)} ~ ${fmtMs(rt1)}`},
      {lbl: "整芯片有效算力 & MAC 利用率", val: v.whole_tops_a ? `${fmt(v.whole_tops_a, 2)} T${mwL1 && mwL1.ideal_mac_us > 0 ? " · MAC " + fmt(mwL1.effective_mac_util_pct, 1) + "%" : ""}` : "—", sub: `单核峰值 ${taeDen.cost_model_peak} / ${taeDen.measured_limit} TOPS`},
    ];
    document.getElementById("kpiStrip").innerHTML = cards.map(c =>
      `<div class="kpi-card">${scopeBadge}<div class="kpi-label">${c.lbl}</div><div class="kpi-val">${c.val}</div><div class="kpi-sub">${c.sub}</div></div>`
    ).join("");
  }

  const cmpWrap = document.getElementById("cmpWrap");
  if (REPORT.variants.length > 1) {
    cmpWrap.style.display = "block";
    const rowsHtml = REPORT.variants.map((vr, idx) => {
      const ls = vr.l2_summary;
      const vrmw = (vr.mac_waterfall && vr.mac_waterfall.whole_chip) ? vr.mac_waterfall.whole_chip : null;
      const compPct = ls ? fmt(ls.comp_busy_us / Math.max(1, ls.latency_us) * 100, 1) + "%" : "—";
      const amp = vr.defined_bytes_mb ? fmt(vr.ddr_measured_total_mb / vr.defined_bytes_mb, 2) + "×" : "—";
      const acuNote = (ls && ls.vpu_l1m_ext_events) ? ` <span style="color:#64748b;font-size:10px">[ACU ${ls.l1m_peak_mb_acu}M]</span>` : "";
      const topsCell = vr.whole_tops_a !== null
        ? `<b>${fmt(vr.whole_tops_a, 2)} T</b>` + (vr.equiv_int8_tops ? ` <span style="color:#64748b;font-size:10px">(等效${fmt(vr.equiv_int8_tops, 2)}T)</span>` : "")
        : "—";
      const macCell = (vrmw && vrmw.ideal_mac_us > 0)
        ? `<b style="color:#008a17">${fmt(vrmw.effective_mac_util_pct, 2)}%</b> <span style="color:#64748b;font-size:10px">(TAE ${fmt(vrmw.tae_duty_cycle_pct, 1)}% · 忙 ${compPct})</span>`
        : `<span style="color:#64748b">忙 ${compPct}</span>`;
      const vpuCell = (ls && (ls.vpu_busy_us > 0 || ls.vpu_active_gops > 0))
        ? `<b>${fmt(ls.vpu_busy_us / 1000.0, 2)} ms</b> (${fmt(ls.vpu_busy_pct, 1)}%)` +
          (ls.vpu_active_gops > 0 ? ` · <b style="color:#6a4ce2">${fmt(ls.vpu_active_gops, 1)} GOPS</b>` : "")
        : "—";
      return `<tr data-vi="${idx}" class="${idx===state.varIdx?'active-var':''}">
        <td><b>${idx===state.varIdx?'▶ ':''}${escHtml(vr.display)}</b></td>
        <td>${escHtml(vr.chip_spec.name)} (${fmt(vr.chip_spec.freq_ghz,2)} GHz)</td>
        <td><b>${fmt(vr.latency_ms, 3)} ms</b> (${fmt(1000/Math.max(1e-3,vr.latency_ms),2)} FPS)</td>
        <td>${vr.defined_bytes_mb ? fmt(vr.defined_bytes_mb,1)+' M' : '—'} / ${fmt(vr.ddr_measured_total_mb, 1)} M (${amp})</td>
        <td>${ls ? fmt(ls.l1m_avg_mb)+' ('+ls.l1m_avg_pct+'%) / '+fmt(ls.l1m_peak_mb)+' M'+acuNote : '—'}</td>
        <td>${ls ? fmt(ls.l2m_avg_mb)+' ('+ls.l2m_avg_pct+'%) / '+fmt(ls.l2m_peak_mb)+' M' : '—'}</td>
        <td>${ls ? fmt(ls.ddr_ld_wt_mb,1)+' / '+fmt(ls.ddr_ld_act_mb,1)+' M' : '—'}</td>
        <td class="${ls && ls.ddr_st_act_mb > 0.1 ? 'spill-hi' : 'spill-ok'}">${ls ? fmt(ls.ddr_st_act_mb, 2)+' MiB' : '—'}</td>
        <td>${ls ? fmt(ls.l2m_ld_mb,1)+' / '+fmt(ls.l2m_st_mb,1)+' M' : '—'}</td>
        <td>${topsCell}</td>
        <td>${vpuCell}</td>
        <td>${macCell}</td>
      </tr>`;
    }).join("");
    cmpWrap.innerHTML = `<div style="font-size:11px;font-weight:700;color:#334155;margin-bottom:4px;">多变体四账合一横向对照表（点击任意行一键切换该变体的时间轴、MAC 利用率归因、VPU 有效算力与 L1M/L2M 曲线）：</div>
      <div style="overflow-x:auto"><table class="data-tbl" id="cmpTable"><thead><tr>
      <th>编译变体</th><th>芯片与频率</th><th>板端中位数延迟</th><th>定义 / 实测 DDR (放大比)</th>
      <th>L1M 均 / 峰</th><th>L2M 均 / 峰</th><th>DDR 权重读 / 激活重读</th><th>DDR 激活 Spill 写</th><th>L2M 读 / 写</th><th>TAE 算力 (等效INT8)</th><th>VPU 忙碌 / 有效算力</th><th>三档 MAC 利用率</th>
    </tr></thead><tbody>${rowsHtml}</tbody></table></div>`;
    cmpWrap.querySelectorAll("tbody tr").forEach(tr => {
      tr.onclick = () => switchVariant(Number(tr.getAttribute("data-vi")));
    });
  } else {
    cmpWrap.style.display = "none";
  }
}

function switchVariant(newIdx) {
  if (newIdx === state.varIdx || newIdx < 0 || newIdx >= REPORT.variants.length) return;
  const oldV = curVar();
  const lock = document.getElementById("chkLockWin") && document.getElementById("chkLockWin").checked;
  const oEnd = oldV.t_end, oV0 = state.viewT0, oV1 = state.viewT1, oS0 = state.selT0, oS1 = state.selT1;
  state.varIdx = newIdx;
  const vsel = document.getElementById("variantSel");
  if (vsel) vsel.value = String(newIdx);
  initVariantBounds(lock, oEnd, oV0, oV1, oS0, oS1);
  buildQuickWins();
  renderAll();
}

function renderLegend() {
  const v = curVar();
  const bar = document.getElementById("legendBar");
  const present = new Set((v.segments || []).map(s => s.seg_idx));
  bar.innerHTML = v.seg_order.map((s, i) => {
    if (present.size > 0 && !present.has(i)) return "";
    const col = segColor(v, i);
    const sel = state.selSegs.has(i) ? "selected" : "";
    return `<span class="lg-item ${sel}" data-seg="${i}"><span class="lg-sw" style="background:${col}"></span>${escHtml(s)}</span>`;
  }).join("") + `<span style="margin-left:auto;font-size:10.5px;color:#64748b">单击图例高亮该阶段 · Shift+单击多选 · 双击图例直接放大聚焦该阶段</span>`;

  bar.querySelectorAll(".lg-item").forEach(el => {
    const idx = Number(el.getAttribute("data-seg"));
    el.onclick = (ev) => {
      if (ev.shiftKey) {
        if (state.selSegs.has(idx)) state.selSegs.delete(idx); else state.selSegs.add(idx);
      } else {
        if (state.selSegs.size === 1 && state.selSegs.has(idx)) state.selSegs.clear();
        else { state.selSegs.clear(); state.selSegs.add(idx); }
      }
      syncSelRangeFromSegs();
      renderAll();
    };
    el.ondblclick = () => focusOnSegment(idx);
  });
}

function syncSelRangeFromSegs() {
  const v = curVar();
  if (state.selSegs.size > 0) {
    let mn = Infinity, mx = -Infinity;
    (v.segments || []).forEach(s => {
      if (state.selSegs.has(s.seg_idx)) { mn = Math.min(mn, s.start); mx = Math.max(mx, s.end); }
    });
    if (mn < mx) { state.selT0 = mn; state.selT1 = mx; }
  } else {
    state.selT0 = null; state.selT1 = null;
  }
}

function focusOnSegment(idx) {
  const v = curVar();
  const s = (v.segments || []).find(x => x.seg_idx === idx);
  if (!s) return;
  pushZoomHistory();
  const pad = Math.max(20, (s.end - s.start) * 0.06);
  state.viewT0 = Math.max(0, s.start - pad);
  state.viewT1 = Math.min(v.t_end, s.end + pad);
  state.selT0 = null; state.selT1 = null;
  state.selSegs.clear(); state.selSegs.add(idx);
  renderAll();
}

// ---------------- Overview Minimap Brush ----------------
function drawMinimap() {
  const v = curVar();
  const cv = document.getElementById("cvMinimap");
  if (!cv) return;
  const H = 38;
  const { ctx, W } = setupCanvas(cv, H, "ew-resize");
  const plotW = Math.max(1, W - PAD_L - PAD_R);
  const fullEnd = Math.max(1, v.t_end);
  const mxOf = t => PAD_L + (t / fullEnd) * plotW;

  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#475569";
  ctx.font = "700 10px -apple-system, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText("全景导航", PAD_L - 8, 22);
  ctx.textAlign = "left";

  const topY = 5, botY = H - 7, pH = botY - topY;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(PAD_L, topY, plotW, pH);

  // Colored stage ribbon along the top 7px of minimap
  for (let i = 0; i < v.events.length; i += Math.max(1, Math.floor(v.events.length / 2500))) {
    const ev = v.events[i];
    const x0 = mxOf(ev.start), x1 = mxOf(ev.end);
    ctx.fillStyle = segColor(v, ev.seg);
    ctx.globalAlpha = 0.75;
    ctx.fillRect(x0, topY, Math.max(1.2, x1 - x0), 6);
  }
  ctx.globalAlpha = 1.0;

  // Sparkline of L1M occupancy + DDR Spill across the whole run
  if (v.has_l2 && v.l2_curves && v.l2_bin_us) {
    const c = v.l2_curves, b = v.l2_bin_us, nB = v.l2_n_bins;
    const l1Cap = (v.l2_summary && v.l2_summary.l1m_cap_mb) || 8.0;
    const l1Arr = getL1mArrays(c);
    ctx.fillStyle = "rgba(37, 99, 235, 0.20)";
    ctx.beginPath();
    ctx.moveTo(PAD_L, botY);
    const stride = Math.max(1, Math.floor(nB / 600));
    for (let i = 0; i < nB; i += stride) {
      const x = mxOf((i + 0.5) * b);
      const y = botY - Math.min(1, (l1Arr.max[i] || 0) / l1Cap) * (pH - 7);
      ctx.lineTo(x, y);
    }
    ctx.lineTo(PAD_L + plotW, botY);
    ctx.closePath(); ctx.fill();

    // Red spill ticks at bottom
    ctx.strokeStyle = "rgba(220, 38, 38, 0.75)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < nB; i += stride) {
      if ((c.ddr_st_act[i] || 0) > 5.0) {
        const x = mxOf((i + 0.5) * b);
        ctx.moveTo(x, botY);
        ctx.lineTo(x, botY - Math.min(pH - 8, ((c.ddr_st_act[i] || 0) / 120.0) * (pH - 8) + 3));
      }
    }
    ctx.stroke();
  }

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(PAD_L, topY, plotW, pH);

  // Dim outside current viewport [viewT0, viewT1] and draw draggable brush handles
  const vx0 = Math.max(PAD_L, mxOf(state.viewT0));
  const vx1 = Math.min(PAD_L + plotW, Math.max(vx0 + 4, mxOf(state.viewT1)));
  ctx.fillStyle = "rgba(15, 23, 42, 0.18)";
  if (vx0 > PAD_L) ctx.fillRect(PAD_L, topY, vx0 - PAD_L, pH);
  if (vx1 < PAD_L + plotW) ctx.fillRect(vx1, topY, PAD_L + plotW - vx1, pH);

  ctx.fillStyle = "rgba(37, 99, 235, 0.10)";
  ctx.fillRect(vx0, topY, vx1 - vx0, pH);
  ctx.strokeStyle = "#2563eb";
  ctx.lineWidth = 1.8;
  ctx.strokeRect(vx0, topY, vx1 - vx0, pH);

  // Left & right grabber handles
  ctx.fillStyle = "#2563eb";
  ctx.fillRect(vx0 - 2.5, topY + 4, 5, pH - 8);
  ctx.fillRect(vx1 - 2.5, topY + 4, 5, pH - 8);
}

function drawSelectionAndCrosshair(ctx, W, topY, botY) {
  // Active drag preview box (in zoom or select mode)
  if (state.drag && (state.drag.mode === "zoom" || state.drag.mode === "select")) {
    const x0 = Math.max(PAD_L, Math.min(state.drag.startX, state.drag.curX));
    const x1 = Math.min(W - PAD_R, Math.max(state.drag.startX, state.drag.curX));
    if (x1 > x0 + 1) {
      const isZoom = state.drag.mode === "zoom";
      ctx.fillStyle = isZoom ? "rgba(37, 99, 235, 0.18)" : "rgba(245, 158, 11, 0.18)";
      ctx.fillRect(x0, topY, x1 - x0, botY - topY);
      ctx.strokeStyle = isZoom ? "#1d4ed8" : "#d97706";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x0, topY, x1 - x0, botY - topY);
      // Live span badge on drag box
      const dtUs = Math.abs(state.drag.curT - state.drag.startT);
      const badgeTxt = (isZoom ? "🔍 放手放大: " : "📏 选区: ") + fmtTimeSpan(dtUs);
      ctx.font = "600 10.5px -apple-system, sans-serif";
      const tw = ctx.measureText(badgeTxt).width + 10;
      const bx = Math.min(W - PAD_R - tw, Math.max(PAD_L, (x0 + x1 - tw) / 2));
      ctx.fillStyle = isZoom ? "rgba(29, 78, 216, 0.92)" : "rgba(180, 83, 9, 0.92)";
      ctx.fillRect(bx, topY + 4, tw, 17);
      ctx.fillStyle = "#ffffff";
      ctx.textAlign = "left";
      ctx.fillText(badgeTxt, bx + 5, topY + 16);
    }
  } else if (state.selT0 !== null && state.selT1 !== null && state.selT1 > state.selT0) {
    const x0 = Math.max(PAD_L, tToX(state.selT0, W));
    const x1 = Math.min(W - PAD_R, tToX(state.selT1, W));
    if (x1 > x0) {
      ctx.fillStyle = "rgba(245, 158, 11, 0.15)";
      ctx.fillRect(x0, topY, x1 - x0, botY - topY);
      ctx.strokeStyle = "rgba(217, 119, 6, 0.85)";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(x0, topY); ctx.lineTo(x0, botY);
      ctx.moveTo(x1, topY); ctx.lineTo(x1, botY);
      ctx.stroke();
    }
  }
  if (state.hoverX !== null && state.hoverX >= PAD_L && state.hoverX <= W - PAD_R) {
    ctx.save();
    ctx.strokeStyle = "rgba(15, 23, 42, 0.52)";
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(state.hoverX, topY); ctx.lineTo(state.hoverX, botY); ctx.stroke();
    ctx.restore();
  }
}

function drawTimeTicks(ctx, W, yAxis, topY, botY) {
  const spanMs = (state.viewT1 - state.viewT0) / 1000.0;
  const rawStep = Math.max(1e-6, spanMs / 10.0);
  const pow = Math.pow(10, Math.floor(Math.log10(rawStep)));
  let stepMs = pow;
  if (rawStep / pow >= 5) stepMs = 5 * pow;
  else if (rawStep / pow >= 2) stepMs = 2 * pow;
  const startMs = Math.ceil((state.viewT0 / 1000.0) / stepMs) * stepMs;
  ctx.font = "10px -apple-system, sans-serif";
  ctx.textAlign = "center";
  for (let ms = startMs; ms <= state.viewT1 / 1000.0 + 1e-8; ms += stepMs) {
    const x = tToX(ms * 1000.0, W);
    if (x < PAD_L || x > W - PAD_R) continue;
    ctx.strokeStyle = "#f1f5f9"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, topY); ctx.lineTo(x, botY); ctx.stroke();
    ctx.fillStyle = "#64748b";
    const lbl = stepMs >= 1
      ? `${ms.toFixed(0)} ms`
      : (stepMs >= 0.1 ? `${ms.toFixed(1)} ms` : (stepMs >= 0.01 ? `${ms.toFixed(2)} ms` : `${(ms * 1000).toFixed(1)} μs`));
    ctx.fillText(lbl, x, yAxis);
  }
  ctx.textAlign = "left";
}

function drawTimeline() {
  const v = curVar();
  const cv = document.getElementById("tlCanvas");
  const topAxis = 20, laneH = 21;
  let rowsLayout = [];
  let y = topAxis;
  for (let c = 0; c < v.n_cores; c++) {
    const collapsed = state.collapsedCores.has(c);
    if (v.n_cores > 1) {
      rowsLayout.push({kind: "hdr", core: c, y, h: 19, collapsed});
      y += 19;
    }
    if (!collapsed) {
      v.units.forEach((u, ui) => {
        rowsLayout.push({kind: "lane", core: c, unitIdx: ui, unitName: u, y, h: laneH});
        y += laneH;
      });
    }
  }
  const botY = y;
  const H = botY + 6;
  const { ctx, W } = setupCanvas(cv, H);
  cv._rowsLayout = rowsLayout;
  cv._topAxis = topAxis;
  cv._botY = botY;

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);
  drawTimeTicks(ctx, W, 13, topAxis, botY);

  const plotW = W - PAD_L - PAD_R;
  const laneYMap = {};
  rowsLayout.forEach((r, idx) => {
    if (r.kind === "hdr") {
      ctx.fillStyle = "#f1f5f9";
      ctx.fillRect(PAD_L, r.y, plotW, r.h);
      ctx.fillStyle = "#0f172a"; ctx.font = "700 10.5px sans-serif"; ctx.textAlign = "right";
      ctx.fillText(`${r.collapsed ? "▶" : "▼"} Core ${r.core}`, PAD_L - 8, r.y + 13);
      ctx.textAlign = "left";
    } else {
      laneYMap[`${r.core}_${r.unitIdx}`] = r;
      ctx.fillStyle = (idx % 2 === 0) ? "#ffffff" : "#fafafa";
      ctx.fillRect(PAD_L, r.y, plotW, r.h);
      ctx.strokeStyle = "#f1f5f9";
      ctx.beginPath(); ctx.moveTo(PAD_L, r.y + r.h); ctx.lineTo(W - PAD_R, r.y + r.h); ctx.stroke();
      ctx.fillStyle = "#334155"; ctx.font = "600 10.5px -apple-system, sans-serif"; ctx.textAlign = "right";
      ctx.fillText(r.unitName, PAD_L - 8, r.y + 14.5);
      ctx.textAlign = "left";
    }
  });

  const t0 = state.viewT0, t1 = state.viewT1;
  const filterActive = state.selSegs.size > 0;
  for (let i = 0; i < v.events.length; i++) {
    const ev = v.events[i];
    if (ev.end < t0 || ev.start > t1) continue;
    const lane = laneYMap[`${ev.core}_${ev.unit}`];
    if (!lane) continue;
    const x1 = Math.max(PAD_L, tToX(ev.start, W));
    const x2 = Math.min(W - PAD_R, tToX(ev.end, W));
    ctx.globalAlpha = (!filterActive || state.selSegs.has(ev.seg)) ? 0.92 : 0.14;
    ctx.fillStyle = segColor(v, ev.seg);
    ctx.fillRect(x1, lane.y + 2.5, Math.max(1.0, x2 - x1), lane.h - 5);
  }
  ctx.globalAlpha = 1.0;
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(PAD_L, topAxis, plotW, botY - topAxis);
  drawSelectionAndCrosshair(ctx, W, topAxis, botY);
}

function drawCurveFrame(cvId, H, yMaxLeft, yUnitLeft, drawFn, yMaxRight=null, yUnitRight="", ticks=4) {
  const cv = document.getElementById(cvId);
  const { ctx, W } = setupCanvas(cv, H);
  const topY = 12, botY = H - 20;
  const plotW = W - PAD_L - PAD_R;
  const plotH = botY - topY;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);
  drawTimeTicks(ctx, W, H - 5, topY, botY);

  ctx.font = "10px -apple-system, sans-serif";
  for (let k = 0; k <= ticks; k++) {
    const frac = k / ticks;
    const y = botY - frac * plotH;
    ctx.strokeStyle = k === 0 ? "#cbd5e1" : "#f1f5f9"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(PAD_L, y); ctx.lineTo(W - PAD_R, y); ctx.stroke();
    ctx.fillStyle = "#475569"; ctx.textAlign = "right";
    const val = yMaxLeft * frac;
    ctx.fillText((Math.abs(val - Math.round(val)) < 1e-5 ? val.toFixed(0) : val.toFixed(1)) + yUnitLeft, PAD_L - 6, y + 3.5);
    if (yMaxRight !== null) {
      ctx.textAlign = "left"; ctx.fillStyle = "#64748b";
      ctx.fillText((yMaxRight * frac).toFixed(0) + yUnitRight, W - PAD_R + 5, y + 3.5);
    }
  }
  ctx.textAlign = "left";
  ctx.save();
  ctx.beginPath(); ctx.rect(PAD_L, topY, plotW, plotH); ctx.clip();
  drawFn(ctx, W, topY, botY, plotW, plotH);
  ctx.restore();
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(PAD_L, topY, plotW, plotH);
  drawSelectionAndCrosshair(ctx, W, topY, botY);
}

function niceUpperBound(rawVal, minFloor = 4.0) {
  const v = Math.max(minFloor, rawVal || 0);
  const exp = Math.pow(10, Math.floor(Math.log10(v)));
  const frac = v / exp;
  let nice = 10;
  if (frac <= 1.2) nice = 1.2;
  else if (frac <= 1.6) nice = 1.6;
  else if (frac <= 2.0) nice = 2.0;
  else if (frac <= 4.0) nice = 4.0;
  else if (frac <= 6.0) nice = 6.0;
  else if (frac <= 8.0) nice = 8.0;
  return nice * exp;
}

function drawCurves() {
  const v = curVar();
  const notice = document.getElementById("degradeNotice");
  const cardOcc = document.getElementById("cardOcc");
  const cardL2m = document.getElementById("cardL2m");
  const cardTops = document.getElementById("cardTops");
  const cardVpu = document.getElementById("cardVpu");

  if (!v.has_l2 || !v.l2_curves) {
    notice.style.display = "block";
    notice.textContent = `当前处于 L1 整芯片通用模式（原因：${v.degrade_reason || "未提供 .core_0.log"}）。已隐藏依赖 1:1 指令对齐的片上曲线，保留同步缩放的时间轴与整芯片实测 DDR 带宽曲线。`;
    cardOcc.style.display = "none";
    cardL2m.style.display = "none";
    cardTops.style.display = "none";
    if (cardVpu) cardVpu.style.display = "none";
    const iv = v.interval_whole_chip;
    if (iv && iv.load_mbps && iv.load_mbps.length) {
      const bu = iv.bin_us || 10;
      const nB = iv.load_mbps.length;
      const i0 = Math.max(0, Math.floor(state.viewT0 / bu) - 1);
      const i1 = Math.min(nB - 1, Math.ceil(state.viewT1 / bu) + 1);
      let maxG = v.chip_spec.ddr_peak_gbps || 204;
      for (let i = i0; i <= i1; i++) maxG = Math.max(maxG, (iv.load_mbps[i]||0)/1000.0, (iv.store_mbps[i]||0)/1000.0);
      maxG = Math.ceil(maxG / 20) * 20;
      document.getElementById("titleDdr").textContent = "整芯片实测 DDR 端口读写带宽 (GB/s · 支持直接拖拽框选自动放大)";
      drawCurveFrame("cvDdr", 180, maxG, "G", (ctx, W, topY, botY, plotW, plotH) => {
        const yOf = val => botY - (val / maxG) * plotH;
        ctx.fillStyle = "rgba(37,99,235,0.25)";
        ctx.beginPath();
        ctx.moveTo(tToX((i0+0.5)*bu, W), botY);
        for (let i = i0; i <= i1; i++) ctx.lineTo(tToX((i+0.5)*bu, W), yOf((iv.load_mbps[i]||0)/1000.0));
        ctx.lineTo(tToX((i1+0.5)*bu, W), botY);
        ctx.closePath(); ctx.fill();
        ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = i0; i <= i1; i++) { const x = tToX((i+0.5)*bu, W), y = yOf((iv.load_mbps[i]||0)/1000.0); if (i===i0) ctx.moveTo(x,y); else ctx.lineTo(x,y); }
        ctx.stroke();
        ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = i0; i <= i1; i++) { const x = tToX((i+0.5)*bu, W), y = yOf((iv.store_mbps[i]||0)/1000.0); if (i===i0) ctx.moveTo(x,y); else ctx.lineTo(x,y); }
        ctx.stroke();
      });
      const [rt0, rt1] = getActiveRange();
      const rm = computeRangeMetrics(rt0, rt1);
      document.getElementById("footDdr").textContent = `区间 [${fmtMs(rt0)} ~ ${fmtMs(rt1)}]：实测 DDR 流量 ${fmt(rm.ddrTot, 2)} MiB · 平均带宽 ${fmt(rm.ddrBw, 1)} GB/s`;
    }
    return;
  }

  notice.style.display = "none";
  cardOcc.style.display = "block";
  const c = v.l2_curves, s = v.l2_summary, b = v.l2_bin_us, nB = v.l2_n_bins;
  const cs = v.chip_spec || {};
  const hasPhysL2m = !(cs.whole_chip_l2m_mb !== undefined && cs.whole_chip_l2m_mb <= 0);
  cardL2m.style.display = hasPhysL2m ? "block" : "none";
  cardTops.style.display = "block";

  const taeDen = (cs.tae_denom && cs.tae_denom.int8) ? cs.tae_denom.int8 : {cost_model_peak: 49.2, measured_limit: 47.4};
  const i0 = Math.max(0, Math.floor(state.viewT0 / b) - 1);
  const i1 = Math.min(nB - 1, Math.ceil(state.viewT1 / b) + 1);
  const useStep = ((state.viewT1 - state.viewT0) / Math.max(1, b)) < 75;

  const l1Cap = s.l1m_cap_mb || 8.0;
  const effL2 = getEffectiveL2mState(v);
  const l2Cap = hasPhysL2m ? (effL2.capMb || 0.0) : 0.0;
  const compiledL2Cap = effL2.compiledCapMb || 0.0;
  const yMaxOcc = Math.max(l1Cap, l2Cap, effL2.isSim ? compiledL2Cap : 0.0, 8.0);
  const occTicks = yMaxOcc <= 12 ? Math.round(yMaxOcc / 2) : 6;
  const l1Arr = getL1mArrays(c);
  document.getElementById("titleOcc").textContent = !hasPhysL2m
    ? `1. L1M (${l1Cap} MiB/核) 活区占用率（物理无 L2M (${cs.bpu_arch || "B30GA"})）(bin=${b}μs)`
    : (effL2.isSim
      ? `1. L1M (${l1Cap} MiB/核) & L2M [离线推算 ${l2Cap} MiB vs 实测 ${compiledL2Cap} MiB] 活区占用率 (bin=${b}μs)`
      : `1. L1M (${l1Cap} MiB/核) & L2M (配额 ${l2Cap} MiB / 整芯片 ${cs.whole_chip_l2m_mb} MiB) 活区占用率 (bin=${b}μs)`);

  const strokeSeries = (ctx, arr, yOf, col, lw) => {
    if (!arr) return;
    ctx.strokeStyle = col; ctx.lineWidth = lw;
    ctx.beginPath();
    for (let i = i0; i <= i1; i++) {
      const y = yOf(arr[i] || 0);
      if (useStep) {
        const xa = tToX(i * b, W_CUR), xb = tToX((i + 1) * b, W_CUR);
        if (i === i0) ctx.moveTo(xa, y); else ctx.lineTo(xa, y);
        ctx.lineTo(xb, y);
      } else {
        const x = tToX((i + 0.5) * b, W_CUR);
        if (i === i0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
  };
  let W_CUR = 1000;

  drawCurveFrame("cvOcc", 190, yMaxOcc, "M", (ctx, W, topY, botY, plotW, plotH) => {
    W_CUR = W;
    const yOf = val => botY - (Math.min(val, yMaxOcc) / yMaxOcc) * plotH;
    const capLines = [[l1Cap, "#2563eb", `L1M 容量 ${l1Cap} MiB`, l1Cap >= yMaxOcc * 0.94 ? 11 : -4]];
    if (l2Cap > 0) {
      const l2Lbl = effL2.isSim ? `L2M 推算上限 ${l2Cap} MiB` : `L2M 配额 ${l2Cap} MiB`;
      capLines.push([l2Cap, "#ea580c", l2Lbl, l2Cap >= yMaxOcc * 0.94 ? 11 : -4]);
    }
    capLines.forEach(([cap, col, lbl, dy]) => {
      const yc = yOf(cap);
      ctx.save();
      ctx.strokeStyle = col; ctx.globalAlpha = 0.65; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(PAD_L, yc); ctx.lineTo(W - PAD_R, yc); ctx.stroke();
      ctx.fillStyle = col; ctx.font = "600 10px -apple-system, sans-serif"; ctx.textAlign = "right";
      ctx.fillText(lbl, W - PAD_R - 6, yc + dy);
      ctx.restore();
    });

    const fillBand = (hiArr, loArr, fillCol) => {
      ctx.fillStyle = fillCol;
      ctx.beginPath();
      for (let i = i0; i <= i1; i++) {
        const y = yOf(hiArr[i] || 0);
        if (useStep) {
          const xa = tToX(i * b, W), xb = tToX((i + 1) * b, W);
          if (i === i0) ctx.moveTo(xa, y); else ctx.lineTo(xa, y);
          ctx.lineTo(xb, y);
        } else {
          const x = tToX((i + 0.5) * b, W);
          if (i === i0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
      }
      for (let i = i1; i >= i0; i--) {
        const y = yOf(loArr[i] || 0);
        if (useStep) {
          ctx.lineTo(tToX((i + 1) * b, W), y);
          ctx.lineTo(tToX(i * b, W), y);
        } else {
          ctx.lineTo(tToX((i + 0.5) * b, W), y);
        }
      }
      ctx.closePath(); ctx.fill();
    };

    if (l2Cap > 0 && effL2.l2m_max && effL2.l2m_avg) fillBand(effL2.l2m_max, effL2.l2m_avg, "rgba(251, 146, 60, 0.24)");
    fillBand(l1Arr.max, l1Arr.avg, "rgba(59, 130, 246, 0.22)");

    if (effL2.isSim && compiledL2Cap > 0 && effL2.actual_l2m_avg) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      strokeSeries(ctx, effL2.actual_l2m_avg, yOf, "#94a3b8", 1.3);
      ctx.restore();
    }
    if (l2Cap > 0 && effL2.l2m_avg) strokeSeries(ctx, effL2.l2m_avg, yOf, "#ea580c", 1.9);
    strokeSeries(ctx, l1Arr.avg, yOf, "#2563eb", 1.8);

    if (c.l1m_avg_acu && state.vpuBound !== "acu") {
      ctx.save();
      ctx.setLineDash([4, 3]);
      strokeSeries(ctx, c.l1m_avg_acu, yOf, "#64748b", 1.2);
      ctx.restore();
    }
  }, null, "", occTicks);

  // Curve 2: 5-way Stacked DDR Bandwidth (dynamically reflects simulated L2M Spill when in What-If mode)
  const ddrLdActArr = effL2.ddr_ld_act || c.ddr_ld_act;
  const ddrStActArr = effL2.ddr_st_act || c.ddr_st_act;
  document.getElementById("titleDdr").textContent = effL2.isSim
    ? `2. DDR 五分类带宽拆解 [离线推算 L2M = ${l2Cap} MiB]（GB/s）— 激活 Spill 随 L2M 配额实时重算`
    : "2. DDR 五分类实测带宽拆解（GB/s）— Weight Load / Temp Activation Spill (Load & Store) / Model IO";
  let maxDdr = 40;
  for (let i = i0; i <= i1; i++) {
    maxDdr = Math.max(
      maxDdr,
      (c.ddr_ld_wt[i]||0) + (ddrLdActArr[i]||0) + (c.ddr_ld_in[i]||0),
      (ddrStActArr[i]||0) + (c.ddr_st_out[i]||0)
    );
  }
  maxDdr = Math.ceil(maxDdr / 20) * 20;
  drawCurveFrame("cvDdr", 160, maxDdr, "G", (ctx, W, topY, botY, plotW, plotH) => {
    W_CUR = W;
    const yOf = val => botY - (val / maxDdr) * plotH;
    if (cs.ddr_peak_gbps && cs.ddr_peak_gbps <= maxDdr) {
      const yp = yOf(cs.ddr_peak_gbps);
      ctx.save();
      ctx.setLineDash([5, 4]); ctx.strokeStyle = "#64748b";
      ctx.beginPath(); ctx.moveTo(PAD_L, yp); ctx.lineTo(W - PAD_R, yp); ctx.stroke();
      ctx.fillStyle = "#475569"; ctx.font = "600 10px sans-serif"; ctx.textAlign = "right";
      ctx.fillText(`DDR 标称峰值 ${cs.ddr_peak_gbps} GB/s`, W - PAD_R - 6, Math.max(topY + 10, yp - 4));
      ctx.restore();
    }
    const drawStack = (loFn, hiFn, color) => {
      ctx.fillStyle = color;
      ctx.beginPath();
      for (let i = i0; i <= i1; i++) {
        const y = yOf(hiFn(i));
        if (useStep) {
          const xa = tToX(i * b, W), xb = tToX((i + 1) * b, W);
          if (i === i0) ctx.moveTo(xa, y); else ctx.lineTo(xa, y);
          ctx.lineTo(xb, y);
        } else {
          const x = tToX((i + 0.5) * b, W);
          if (i === i0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
      }
      for (let i = i1; i >= i0; i--) {
        const y = yOf(loFn(i));
        if (useStep) {
          ctx.lineTo(tToX((i + 1) * b, W), y);
          ctx.lineTo(tToX(i * b, W), y);
        } else {
          ctx.lineTo(tToX((i + 0.5) * b, W), y);
        }
      }
      ctx.closePath(); ctx.fill();
    };
    drawStack(() => 0, i => c.ddr_ld_wt[i]||0, "rgba(37,99,235,0.45)");
    drawStack(i => c.ddr_ld_wt[i]||0, i => (c.ddr_ld_wt[i]||0) + (ddrLdActArr[i]||0), "rgba(245,158,11,0.58)");
    drawStack(i => (c.ddr_ld_wt[i]||0) + (ddrLdActArr[i]||0), i => (c.ddr_ld_wt[i]||0) + (ddrLdActArr[i]||0) + (c.ddr_ld_in[i]||0), "rgba(6,182,212,0.58)");
    strokeSeries(ctx, ddrStActArr, yOf, "#dc2626", 1.7);
    strokeSeries(ctx, c.ddr_st_out, yOf, "#7c3aed", 1.4);
  });

  // Curve 3: L2M Read / Write Bandwidth
  const l2mLdArr = effL2.l2m_ld || c.l2m_ld;
  const l2mStArr = effL2.l2m_st || c.l2m_st;
  let maxL2 = 20;
  for (let i = i0; i <= i1; i++) maxL2 = Math.max(maxL2, l2mLdArr[i]||0, l2mStArr[i]||0);
  maxL2 = Math.ceil(maxL2 / 20) * 20;
  drawCurveFrame("cvL2m", 130, maxL2, "G", (ctx, W, topY, botY, plotW, plotH) => {
    W_CUR = W;
    const yOf = val => botY - (val / maxL2) * plotH;
    ctx.fillStyle = "rgba(22,163,74,0.28)";
    ctx.beginPath();
    ctx.moveTo(tToX((useStep ? i0 : i0 + 0.5) * b, W), botY);
    for (let i = i0; i <= i1; i++) {
      const y = yOf(l2mLdArr[i]||0);
      if (useStep) { ctx.lineTo(tToX(i*b, W), y); ctx.lineTo(tToX((i+1)*b, W), y); }
      else ctx.lineTo(tToX((i+0.5)*b, W), y);
    }
    ctx.lineTo(tToX((useStep ? i1 + 1 : i1 + 0.5) * b, W), botY);
    ctx.closePath(); ctx.fill();
    strokeSeries(ctx, l2mLdArr, yOf, "#16a34a", 1.5);
    strokeSeries(ctx, l2mStArr, yOf, "#0d9488", 1.5);
  });

  // Curve 4: Strictly Single-Y-Axis Compute / Utilization Switcher (#compChartMode)
  const vpuDen = cs.vpu_denom || { fp32_alu_gops: 170.6, fp16_alu_gops: 341.2, fp16_fma_gops: 682.5 };
  const vpuFreqGhz = cs.vpu_freq_ghz || 1.333;
  const modeSel = document.getElementById("compChartMode");
  if (modeSel && modeSel.value !== state.compChartMode) modeSel.value = state.compChartMode;
  const legendTops = document.getElementById("legendTops");
  const titleTops = document.getElementById("titleTops");

  if (state.compChartMode === "util") {
    titleTops.textContent = "4. 核心计算单元忙碌率曲线（单轴 0–100% · TAE / VAE / VPU / ANY_COMP）";
    legendTops.innerHTML =
      `<span class="cl-item"><span class="cl-sw" style="background:#008a17"></span>ANY_COMP 计算并集 %</span>` +
      `<span class="cl-item"><span class="cl-sw" style="background:#257de0"></span>TAE 忙碌率 %</span>` +
      `<span class="cl-item"><span class="cl-sw" style="background:#f47230"></span>VAE 忙碌率 %</span>` +
      `<span class="cl-item"><span class="cl-sw" style="background:#6a4ce2"></span>VPU 忙碌率 %</span>`;
    drawCurveFrame("cvTops", 150, 100, "%", (ctx, W, topY, botY, plotW, plotH) => {
      W_CUR = W;
      const yPct = val => botY - Math.min(1, Math.max(0, val)) * plotH;
      ctx.fillStyle = "rgba(0, 138, 23, 0.10)";
      ctx.beginPath();
      ctx.moveTo(tToX((useStep ? i0 : i0 + 0.5) * b, W), botY);
      for (let i = i0; i <= i1; i++) {
        const y = yPct(c.util_comp ? (c.util_comp[i]||0) : 0);
        if (useStep) { ctx.lineTo(tToX(i*b, W), y); ctx.lineTo(tToX((i+1)*b, W), y); }
        else ctx.lineTo(tToX((i+0.5)*b, W), y);
      }
      ctx.lineTo(tToX((useStep ? i1 + 1 : i1 + 0.5) * b, W), botY);
      ctx.closePath(); ctx.fill();
      strokeSeries(ctx, c.util_comp, yPct, "#008a17", 1.7);
      strokeSeries(ctx, c.util_tae, yPct, "#257de0", 1.6);
      strokeSeries(ctx, c.util_vae, yPct, "#f47230", 1.6);
      strokeSeries(ctx, c.util_vpu, yPct, "#6a4ce2", 1.8);
    });
  } else if (state.compChartMode === "vpu_vae") {
    titleTops.textContent = `4. VPU & VAE 矢量有效算力曲线（单轴 GOPS · VPU @${fmt(vpuFreqGhz,3)}GHz）`;
    legendTops.innerHTML =
      `<span class="cl-item"><span class="cl-sw" style="background:#6a4ce2"></span>VPU 有效算力 (GOPS)</span>` +
      `<span class="cl-item"><span class="cl-sw" style="background:#f47230"></span>VAE 有效算力 (GOPS)</span>` +
      `<span class="cl-item"><span class="cl-sw dash" style="border-color:#475569"></span>VPU FP32-ALU 峰值 (${fmt(vpuDen.fp32_alu_gops,0)}G)</span>`;
    let rawMaxGops = 1.0;
    for (let i = i0; i <= i1; i++) {
      rawMaxGops = Math.max(
        rawMaxGops,
        c.vpu_gops ? (c.vpu_gops[i]||0) : 0,
        c.vae_gops ? (c.vae_gops[i]||0) : 0
      );
    }
    const maxGops = niceUpperBound(rawMaxGops * 1.12, 2.0);
    drawCurveFrame("cvTops", 150, maxGops, "G", (ctx, W, topY, botY, plotW, plotH) => {
      W_CUR = W;
      const yG = val => botY - (Math.min(val, maxGops) / maxGops) * plotH;
      if (vpuDen.fp32_alu_gops && vpuDen.fp32_alu_gops <= maxGops * 0.98) {
        const yp = yG(vpuDen.fp32_alu_gops);
        ctx.save();
        ctx.setLineDash([4, 4]); ctx.strokeStyle = "#475569"; ctx.globalAlpha = 0.6;
        ctx.beginPath(); ctx.moveTo(PAD_L, yp); ctx.lineTo(W - PAD_R, yp); ctx.stroke();
        ctx.fillStyle = "#475569"; ctx.font = "600 9.5px sans-serif"; ctx.textAlign = "right";
        ctx.fillText(`VPU FP32-ALU 峰值 ${fmt(vpuDen.fp32_alu_gops,1)} GOPS`, W - PAD_R - 6, Math.max(topY + 10, yp - 3));
        ctx.restore();
      }
      if (c.vpu_gops) {
        ctx.fillStyle = "rgba(106, 76, 226, 0.16)";
        ctx.beginPath();
        ctx.moveTo(tToX((useStep ? i0 : i0 + 0.5) * b, W), botY);
        for (let i = i0; i <= i1; i++) {
          const y = yG(c.vpu_gops[i]||0);
          if (useStep) { ctx.lineTo(tToX(i*b, W), y); ctx.lineTo(tToX((i+1)*b, W), y); }
          else ctx.lineTo(tToX((i+0.5)*b, W), y);
        }
        ctx.lineTo(tToX((useStep ? i1 + 1 : i1 + 0.5) * b, W), botY);
        ctx.closePath(); ctx.fill();
      }
      strokeSeries(ctx, c.vae_gops, yG, "#f47230", 1.7);
      strokeSeries(ctx, c.vpu_gops, yG, "#6a4ce2", 1.9);
    });
  } else {
    titleTops.textContent = "4. TAE 矩阵有效算力曲线（单轴 TOPS · 动态频率双分母）";
    legendTops.innerHTML =
      `<span class="cl-item"><span class="cl-sw" style="background:#257de0"></span>瞬时有效 TOPS</span>` +
      `<span class="cl-item"><span class="cl-sw area" style="background:#93c5fd"></span>TOPS 填充带</span>` +
      `<span class="cl-item"><span class="cl-sw dash" style="border-color:#0f172a"></span>理论代价模型峰值 (${taeDen.cost_model_peak}T)</span>` +
      `<span class="cl-item"><span class="cl-sw dash" style="border-color:#ec4647"></span>微基准实测上限 (${taeDen.measured_limit}T)</span>`;
    let maxTops = Math.ceil(Math.max(taeDen.cost_model_peak * 1.05, 50) / 10) * 10;
    for (let i = i0; i <= i1; i++) maxTops = Math.max(maxTops, Math.ceil((c.tops[i]||0) / 10) * 10);
    drawCurveFrame("cvTops", 150, maxTops, "T", (ctx, W, topY, botY, plotW, plotH) => {
      W_CUR = W;
      const yT = val => botY - (Math.min(val, maxTops) / maxTops) * plotH;
      [[taeDen.cost_model_peak, "#0f172a", `理论峰值 ${taeDen.cost_model_peak}T`, 10],
       [taeDen.measured_limit, "#ec4647", `微基准上限 ${taeDen.measured_limit}T`, -3]].forEach(([pv, col, lbl, dy]) => {
        if (!pv || pv > maxTops) return;
        const yp = yT(pv);
        ctx.save();
        ctx.setLineDash([4, 4]); ctx.strokeStyle = col; ctx.globalAlpha = 0.6;
        ctx.beginPath(); ctx.moveTo(PAD_L, yp); ctx.lineTo(W - PAD_R, yp); ctx.stroke();
        ctx.fillStyle = col; ctx.font = "600 9.5px sans-serif"; ctx.textAlign = "right";
        ctx.fillText(lbl, W - PAD_R - 6, yp + dy);
        ctx.restore();
      });
      ctx.fillStyle = "rgba(37, 125, 224, 0.16)";
      ctx.beginPath();
      ctx.moveTo(tToX((useStep ? i0 : i0 + 0.5) * b, W), botY);
      for (let i = i0; i <= i1; i++) {
        const y = yT(c.tops[i]||0);
        if (useStep) { ctx.lineTo(tToX(i*b, W), y); ctx.lineTo(tToX((i+1)*b, W), y); }
        else ctx.lineTo(tToX((i+0.5)*b, W), y);
      }
      ctx.lineTo(tToX((useStep ? i1 + 1 : i1 + 0.5) * b, W), botY);
      ctx.closePath(); ctx.fill();
      strokeSeries(ctx, c.tops, yT, "#257de0", 1.85);
    });
  }

  // Curve 5: Dedicated Single-Y-Axis VPU & VAE Vector Effective Compute (GOPS)
  const hasVpuCurve = !!(
    (c.vpu_gops && c.vpu_gops.some(x => x > 0)) ||
    (c.vae_gops && c.vae_gops.some(x => x > 0)) ||
    (s.vpu_busy_us && s.vpu_busy_us > 0)
  );
  if (cardVpu) {
    if (hasVpuCurve) {
      cardVpu.style.display = "block";
      document.getElementById("titleVpu").textContent =
        `5. VPU (SIMD/SFU) & VAE 矢量有效算力曲线（单轴 GOPS · HBM .horizon.vpu_elf 反汇编 · VPU @${fmt(vpuFreqGhz,3)}GHz）`;
      let rawMaxVG = 1.0;
      for (let i = i0; i <= i1; i++) {
        rawMaxVG = Math.max(
          rawMaxVG,
          c.vpu_gops ? (c.vpu_gops[i]||0) : 0,
          c.vae_gops ? (c.vae_gops[i]||0) : 0
        );
      }
      const maxVG = niceUpperBound(rawMaxVG * 1.12, 2.0);
      drawCurveFrame("cvVpu", 145, maxVG, "G", (ctx, W, topY, botY, plotW, plotH) => {
        W_CUR = W;
        const yG = val => botY - (Math.min(val, maxVG) / maxVG) * plotH;
        if (vpuDen.fp32_alu_gops && vpuDen.fp32_alu_gops <= maxVG * 0.98) {
          const yp = yG(vpuDen.fp32_alu_gops);
          ctx.save();
          ctx.setLineDash([4, 4]); ctx.strokeStyle = "#475569"; ctx.globalAlpha = 0.6;
          ctx.beginPath(); ctx.moveTo(PAD_L, yp); ctx.lineTo(W - PAD_R, yp); ctx.stroke();
          ctx.fillStyle = "#475569"; ctx.font = "600 9.5px sans-serif"; ctx.textAlign = "right";
          ctx.fillText(`VPU FP32-ALU 峰值 ${fmt(vpuDen.fp32_alu_gops,1)} GOPS`, W - PAD_R - 6, Math.max(topY + 10, yp - 3));
          ctx.restore();
        }
        if (c.vpu_gops) {
          ctx.fillStyle = "rgba(106, 76, 226, 0.16)";
          ctx.beginPath();
          ctx.moveTo(tToX((useStep ? i0 : i0 + 0.5) * b, W), botY);
          for (let i = i0; i <= i1; i++) {
            const y = yG(c.vpu_gops[i]||0);
            if (useStep) { ctx.lineTo(tToX(i*b, W), y); ctx.lineTo(tToX((i+1)*b, W), y); }
            else ctx.lineTo(tToX((i+0.5)*b, W), y);
          }
          ctx.lineTo(tToX((useStep ? i1 + 1 : i1 + 0.5) * b, W), botY);
          ctx.closePath(); ctx.fill();
        }
        strokeSeries(ctx, c.vae_gops, yG, "#f47230", 1.65);
        strokeSeries(ctx, c.vpu_gops, yG, "#6a4ce2", 1.9);
      });
    } else {
      cardVpu.style.display = "none";
    }
  }

  const [rt0, rt1] = getActiveRange();
  const rm = computeRangeMetrics(rt0, rt1);
  const l2ModeLbl = effL2.isSim ? `L2M [推算 ${l2Cap}M]` : `L2M [实测 ${l2Cap}M]`;
  document.getElementById("footOcc").textContent =
    `当前区间 [${fmtMs(rt0)} ~ ${fmtMs(rt1)}]：L1M 均值 ${fmt(rm.l1Avg)} MiB (${fmt(rm.l1Avg/l1Cap*100,1)}%) / 峰值 ${fmt(rm.l1Max)} MiB (${fmt(rm.l1Max/l1Cap*100,1)}%)` +
    (l2Cap > 0 ? `  |  ${l2ModeLbl} 均值 ${fmt(rm.l2Avg)} MiB (${fmt(rm.l2Avg/l2Cap*100,1)}%) / 峰值 ${fmt(rm.l2Max)} MiB (${fmt(rm.l2Max/l2Cap*100,1)}%)` : (effL2.isSim ? `  |  ${l2ModeLbl} 无 L2M（全部 Heap 落 DDR）` : ""));
  document.getElementById("footDdr").textContent =
    `当前区间 DDR 五分类汇总${effL2.isSim ? " [推算 @" + l2Cap + "M]" : ""}：权重读 ${fmt(rm.wt,2)} MiB · 激活重读 ${fmt(rm.lAct,2)} MiB · 输入读 ${fmt(rm.lIn,2)} MiB · 激活溢出写(Spill) ${fmt(rm.sAct,2)} MiB · 输出写 ${fmt(rm.sOut,2)} MiB · 平均带宽 ${fmt(rm.ddrBw,1)} GB/s`;
  document.getElementById("footL2m").textContent =
    `当前区间 L2M 汇总${effL2.isSim ? " [推算 @" + l2Cap + "M]" : ""}：Load ${fmt(rm.l2Ld,2)} MiB · Store ${fmt(rm.l2St,2)} MiB · 合计 ${fmt(rm.l2Ld+rm.l2St,2)} MiB · 平均片上带宽 ${fmt(rm.l2Bw,1)} GB/s`;
  document.getElementById("footTops").textContent =
    `当前区间矩阵算力与单元忙碌率：TAE 均值 ${fmt(rm.topsAvg,2)} TOPS · 计算并集忙 ${fmt(rm.compPct,1)}% · TAE ${fmt(rm.taePct,1)}% · VAE ${fmt(rm.vaePct,1)}% · VPU ${fmt(rm.vpuPct,1)}% · LOAD ${fmt(rm.ldPct,1)}% · STORE ${fmt(rm.stPct,1)}%`;
  if (cardVpu && hasVpuCurve) {
    document.getElementById("footVpu").textContent =
      `当前区间 VPU & VAE 矢量有效算力：VPU 活跃 ${fmt(rm.vpuActiveGops,2)} GOPS（整窗均值 ${fmt(rm.vpuGopsAvg,2)} GOPS · 忙碌 ${fmt(rm.vpuPct,1)}% · 运算量 ${fmt(rm.vpuOpsM,2)} M OP）  |  VAE 活跃 ${fmt(rm.vaeActiveGops,2)} GOPS（忙碌 ${fmt(rm.vaePct,1)}% · 运算量 ${fmt(rm.vaeOpsM,2)} M OP）  |  单核 VPU 理论峰值 (@${fmt(vpuFreqGhz,3)}GHz): FP32-ALU ${fmt(vpuDen.fp32_alu_gops,1)} / FP16-ALU ${fmt(vpuDen.fp16_alu_gops,1)} / FP16-FMA ${fmt(vpuDen.fp16_fma_gops,1)} GOPS`;
  }
}

function renderStatsAndTable() {
  const v = curVar();
  const [rt0, rt1, isSel] = getActiveRange();
  const full = isFullView(rt0, rt1, isSel);
  const rDur = Math.max(1e-3, rt1 - rt0);

  const uIvs = v.units.map(() => []);
  const segIvs = {};
  for (let i = 0; i < v.events.length; i++) {
    const ev = v.events[i];
    if (ev.core !== 0) continue;
    if (ev.end <= rt0 || ev.start >= rt1) continue;
    const cs = Math.max(ev.start, rt0), ce = Math.min(ev.end, rt1);
    if (ce <= cs) continue;
    if (uIvs[ev.unit]) uIvs[ev.unit].push([cs, ce]);
    (segIvs[ev.seg] || (segIvs[ev.seg] = [])).push([cs, ce]);
  }

  document.getElementById("unitBarsHdr").textContent = full
    ? `整网各硬件单元忙碌并集统计（Core 0 · 总跨度 ${fmt(v.latency_ms, 2)} ms）`
    : `当前区间 [${fmtMs(rt0)} ~ ${fmtMs(rt1)} · 跨度 ${fmtTimeSpan(rDur)}] 各硬件单元忙碌统计`;

  const rmTbl = computeRangeMetrics(rt0, rt1);
  document.getElementById("unitBars").innerHTML = v.units.map((u, ui) => {
    const busy = (full && v.l2_summary && v.l2_summary.unit_busy_us && v.l2_summary.unit_busy_us[u] !== undefined)
      ? v.l2_summary.unit_busy_us[u]
      : unionIntervals(uIvs[ui]);
    const denom = full ? v.latency_us : rDur;
    const pct = (busy / Math.max(1e-3, denom)) * 100.0;
    const col = UNIT_COLORS[u] || "#257de0";
    let extraSub = "";
    if (u === "VPU" && v.l2_summary) {
      const vg = full ? (v.l2_summary.vpu_active_gops || 0) : (rmTbl.vpuActiveGops || 0);
      if (vg > 0) extraSub = `<div style="font-size:10px;color:#6a4ce2;margin-top:3px;font-weight:600">活跃 ${fmt(vg,1)} GOPS${full && v.l2_summary.vpu_launches ? " · " + v.l2_summary.vpu_launches + " launches" : ""}</div>`;
    } else if (u === "VAE" && v.l2_summary) {
      const eg = full ? (v.l2_summary.vae_active_gops || 0) : (rmTbl.vaeActiveGops || 0);
      if (eg > 0) extraSub = `<div style="font-size:10px;color:#c2410c;margin-top:3px;font-weight:600">活跃 ${fmt(eg,1)} GOPS</div>`;
    }
    return `<div class="unit-bar"><div class="k">${escHtml(u)}</div><div class="v">${fmtTimeSpan(busy)} <span style="font-size:10.5px;color:#64748b;font-weight:500">(${pct.toFixed(1)}%)</span></div><div class="bar-bg"><div class="bar-fg" style="width:${Math.min(100,pct).toFixed(1)}%;background:${col}"></div></div>${extraSub}</div>`;
  }).join("");

  // HBM .horizon.vpu_elf Disassembled Kernel Breakdown Table (#vpuKernelTable)
  const vpuWrap = document.getElementById("vpuKernelWrap");
  const vpuRows = v.l2_vpu_breakdown || [];
  if (vpuWrap && vpuRows.length > 0 && v.l2_summary) {
    vpuWrap.style.display = "block";
    const ls = v.l2_summary;
    const cs = v.chip_spec || {};
    const vden = cs.vpu_denom || { fp32_alu_gops: 170.6, fp16_alu_gops: 341.2, fp16_fma_gops: 682.5 };
    const vghz = cs.vpu_freq_ghz || 1.333;
    const alignBadge = ls.vpu_align_ok
      ? `<span class="wi-badge-pass">ACU Ipb32Vpu ↔ hwperf Vpu0/Vpu1 1:1 精确对齐 (${ls.vpu_launches} launches)</span>`
      : `<span class="wi-badge-dim">共解析 ${ls.vpu_launches} 次 VPU 触发</span>`;
    const totL1mMb = (ls.vpu_l1m_rd_mb || 0) + (ls.vpu_l1m_wr_mb || 0);
    const totAi = totL1mMb > 0 ? ((ls.vpu_ops_m || 0) * 1e6 / (totL1mMb * 1048576.0)) : 0;
    const kRowsHtml = vpuRows.map(kr => {
      const kName = kr.kernel || kr.kernel_type || "<unknown>";
      const avgUs = kr.avg_call_us ?? kr.avg_us ?? 0;
      const aiVal = kr.arith_intensity_ops_per_byte ?? kr.arith_intensity_op_per_byte;
      const fp32Pct = vden.fp32_alu_gops > 0 ? (kr.active_gops / vden.fp32_alu_gops * 100.0) : 0;
      const fp16Pct = vden.fp16_alu_gops > 0 ? (kr.active_gops / vden.fp16_alu_gops * 100.0) : 0;
      return `<tr>
        <td><span class="lg-sw" style="background:#6a4ce2;vertical-align:middle"></span><b>${escHtml(kName)}</b></td>
        <td><b>${kr.calls}</b> <span style="color:#64748b;font-size:10px">(${kr.vpu0_calls} / ${kr.vpu1_calls})</span></td>
        <td><b>${fmt(kr.union_us / 1000.0, 3)} ms</b></td>
        <td>${fmt(kr.engine_us / 1000.0, 3)} ms</td>
        <td>${fmt(avgUs, 2)} μs</td>
        <td>${fmt(kr.elements_m, 2)} M</td>
        <td><b>${fmt(kr.ops_m, 2)} M</b></td>
        <td><b style="color:#6a4ce2">${fmt(kr.active_gops, 2)} GOPS</b></td>
        <td>${fmt(fp32Pct, 1)}% / ${fmt(fp16Pct, 1)}%</td>
        <td>${fmt(kr.l1m_rd_mb, 2)} / ${fmt(kr.l1m_wr_mb, 2)} M</td>
        <td>${fmt(kr.l1m_bw_gbps, 1)} GB/s</td>
        <td>${aiVal !== null && aiVal !== undefined ? fmt(aiVal, 2) + " OP/B" : "—"}</td>
      </tr>`;
    }).join("");
    vpuWrap.innerHTML = `<div class="whatif-panel" style="border-color:#c4b5fd">
      <div class="wp-hdr" style="background:#f5f3ff;border-color:#ddd6fe;color:#4c1d95">
        <span>HBM <code>.horizon.vpu_elf</code> 零 <code>debug_info</code> 反汇编 VPU Kernel 有效算力与 L1M 访存拆解表 ${alignBadge}</span>
        <span style="font-weight:600;font-size:10.5px">整网 VPU 并集 <b>${fmt(ls.vpu_busy_us/1000.0, 2)} ms (${fmt(ls.vpu_busy_pct,1)}%)</b> · 活跃有效算力 <b>${fmt(ls.vpu_active_gops, 2)} GOPS</b> (整网等效 ${fmt(ls.vpu_whole_gops, 2)} GOPS) · 运算量 <b>${fmt(ls.vpu_ops_m, 1)} M OP</b> · 综合算术强度 <b>${fmt(totAi, 2)} OP/B</b> · 单核峰值 @${fmt(vghz,3)}GHz: FP32-ALU ${fmt(vden.fp32_alu_gops,1)} / FP16-ALU ${fmt(vden.fp16_alu_gops,1)} / FP16-FMA ${fmt(vden.fp16_fma_gops,0)} GOPS</span>
      </div>
      <div style="overflow-x:auto"><table class="data-tbl" id="vpuKernelTable"><thead><tr>
        <th>VPU Kernel 符号族</th><th>触发次数 (Vpu0 / Vpu1)</th><th>并集忙碌</th><th>双引擎累计耗时</th>
        <th>单次均值</th><th>处理元素</th><th>有效运算量 (OP)</th><th>活跃有效算力</th>
        <th>占 FP32 / FP16-ALU 峰值</th><th>L1M 读 / 写 (MiB)</th><th>L1M 活跃带宽</th><th>算术强度</th>
      </tr></thead><tbody>${kRowsHtml}</tbody></table></div>
    </div>`;
  } else if (vpuWrap) {
    vpuWrap.style.display = "none";
  }

  // Offline L2M What-If Capacity Sweep Comparison Table (clickable to switch curves)
  const wiWrap = document.getElementById("l2mWhatIfWrap");
  const wi = v.l2_whatif;
  const csWi = v.chip_spec || {};
  const noPhysL2mWi = (csWi.whole_chip_l2m_mb !== undefined && csWi.whole_chip_l2m_mb <= 0) || (wi && wi.supported === false);
  if (wiWrap && noPhysL2mWi) {
    wiWrap.style.display = "block";
    wiWrap.innerHTML = `<div class="whatif-panel"><div class="wp-hdr"><span>物理无 L2M (${escHtml(csWi.bpu_arch || "B30GA")})</span><span style="font-weight:500;font-size:10.5px">跳过 L2M What-If 容量推演</span></div></div>`;
  } else if (wiWrap && wi && wi.sweep_summary && wi.sweep_summary.length) {
    wiWrap.style.display = "block";
    const vc = wi.validation_at_compiled;
    const occValTxt = (vc && vc.occ_mae_mb !== undefined)
      ? ` · 曲线均 ${fmt(vc.actual_l2m_avg_mb, 2)} vs ${fmt(vc.simulated_l2m_avg_mb, 2)}M (MAE=${fmt(vc.occ_mae_mb, 2)}M, r=${fmt(vc.occ_pearson_r, 3)})`
      : "";
    const valTxt = vc
      ? `实测 @${vc.compiled_l2m_mb}M 校验：流量 ${vc.actual_l2m_traffic_mb} vs ${vc.simulated_l2m_traffic_mb}M (${vc.err_pct_of_heap >= 0 ? "+" : ""}${vc.err_pct_of_heap}% Heap)${occValTxt}`
      : `总可提升 Heap ${fmt(wi.total_heap_mb, 1)} MiB (${wi.n_tensor_units} 张量单元)`;
    const wiRows = wi.sweep_summary.map(r => {
      const active = state.l2mQuotaMode === r.quota_key ? "active-var" : "";
      const dipNote = r.is_frag_dip ? ` <span style="color:#d97706;font-size:9.5px" title="2D First-Fit 局部碎片回退，编译器 searchL2mSize 可取单调包络规避">[碎片]</span>` : "";
      const yBadge = r.quota_mb === 0
        ? "—"
        : (r.meets_marginal_redline
          ? `<span class="wi-badge-pass">+${fmt(r.marginal_yield_gbps_per_mb, 2)} GB/s/M</span>`
          : `<span class="wi-badge-dim">+${fmt(r.marginal_yield_gbps_per_mb, 2)} GB/s/M</span>`);
      return `<tr class="${active}" data-qk="${escHtml(r.quota_key)}">
        <td><b>${r.quota_mb} MiB</b>${r.quota_mb === wi.compiled_l2m_mb ? ' <span style="color:#2563eb;font-size:10px">[原编译]</span>' : ''}${dipNote}</td>
        <td>${fmt(r.l2m_avg_mb)} M (${fmt(r.l2m_avg_pct, 1)}%)</td>
        <td>${fmt(r.l2m_peak_mb)} M (${fmt(r.l2m_peak_pct, 1)}%)</td>
        <td class="${r.ddr_st_act_mb > 0.1 ? 'spill-hi' : 'spill-ok'}">${fmt(r.ddr_st_act_mb, 2)} M</td>
        <td>${fmt(r.ddr_ld_act_mb, 2)} M</td>
        <td><b>${fmt(r.ddr_total_mb, 2)} M</b> (${fmt(r.ddr_bw_gbps, 1)} GB/s)</td>
        <td><b>${fmt(r.ddr_saved_vs_0m_mb, 2)} M</b> (${fmt(r.heap_covered_pct, 1)}%)</td>
        <td>${fmt(r.ddr_bw_avoided_gbps, 1)} GB/s</td>
        <td>${yBadge}</td>
      </tr>`;
    }).join("");
    wiWrap.innerHTML = `<div class="whatif-panel">
      <div class="wp-hdr">
        <span>离线 L2M 容量配额扫描表（2D First-Fit 无重编推算 · 点击任意行立即切换占用率与 Spill 曲线）</span>
        <span style="font-weight:500;font-size:10.5px">${valTxt}</span>
      </div>
      <div style="overflow-x:auto"><table class="data-tbl" id="l2mWhatIfTable"><thead><tr>
        <th>模拟 L2M 配额</th><th>L2M 均值 (占用率)</th><th>L2M 峰值 (占用率)</th>
        <th>DDR 激活 Spill 写</th><th>DDR 激活重读</th><th>整网 DDR 总量 (带宽)</th>
        <th>较 0M 省流 (Heap%)</th><th>省下 DDR 带宽</th><th>阶梯边际收益</th>
      </tr></thead><tbody>${wiRows}</tbody></table></div>
    </div>`;
    wiWrap.querySelectorAll("tbody tr").forEach(tr => {
      tr.onclick = () => {
        setL2mQuotaMode(tr.getAttribute("data-qk"));
        state.subTab = "curves";
        document.getElementById("subBtnCurves").classList.add("active");
        document.getElementById("subBtnTable").classList.remove("active");
        renderAll();
      };
    });
  } else if (wiWrap) {
    wiWrap.style.display = "none";
  }

  // Optional L2M per-buffer reuse & marginal quota audit card
  const auditWrap = document.getElementById("l2mAuditWrap");
  const audit = v.l2_reuse_audit;
  if (audit && audit.marginal_quota_curve_reuse) {
    auditWrap.style.display = "block";
    const qTags = audit.marginal_quota_curve_reuse.map(r => {
      const savedBw = r.ddr_bw_avoided_gbps ?? r.saved_ddr_bw_gbps ?? r.total_bw_saved_gbps ?? 0;
      const margYld = r.marginal_yield_gbps_per_mb ?? r.marginal_gbps_per_mb ?? r.delta_bw_per_mb ?? 0;
      return `<span style="display:inline-block;padding:2px 7px;margin-right:5px;border-radius:4px;background:${r.meets_marginal_redline?'#dcfce7':'#f1f5f9'};color:${r.meets_marginal_redline?'#166534':'#475569'};font-weight:600">${r.quota_mb}M: 省 ${fmt(savedBw, 1)} GB/s (边际 ${fmt(margYld, 2)} GB/s/M)</span>`;
    }).join("");
    auditWrap.innerHTML = `<div class="audit-card">
      <div><b>L2M 缓冲区复用率与多核静态切分配额审计（64B 槽位精确生命周期）：</b>
      共追踪 <b>${audit.n_write_lifetimes}</b> 个写入生命周期 · 综合复用比 <code>load_ratio = ${fmt(audit.aggregate_load_ratio, 3)}×</code> ·
      单次过路占比 <b>${fmt(audit.single_use_pct, 1)}%</b> · 高复用(&ge;2×) <b>${audit.high_reuse_count}</b> 个 ·
      UCP 边际收益甜点推荐：<b>${audit.recommended_ucp_sweet_spot_mb} MiB/核</b></div>
      <div style="margin-top:5px">${qTags}</div>
    </div>`;
  } else {
    auditWrap.style.display = "none";
  }

  const q = state.filterText.trim().toLowerCase();
  let rows = (v.segments || [])
    .map(r => ({ ...r, sel_busy_us: full ? r.busy_us : unionIntervals(segIvs[r.seg_idx] || []) }))
    .filter(r => (!q || r.seg.toLowerCase().includes(q)) && (full || r.sel_busy_us > 0.05));

  rows.sort((a, b) => {
    const va = a[state.sortKey] ?? -1, vb = b[state.sortKey] ?? -1;
    if (typeof va === "string") return state.sortDesc ? String(vb).localeCompare(va) : String(va).localeCompare(String(vb));
    return state.sortDesc ? (vb - va) : (va - vb);
  });

  const cols = [
    {k: "seg", lbl: "阶段 (Segment)"},
    {k: "start", lbl: "起止时间 (ms)"},
    {k: "sel_busy_us", lbl: "选区忙碌 (ms)"},
    {k: "busy_us", lbl: "整网忙碌 (ms)"},
  ];
  if (v.has_defined_bytes) cols.push({k: "eff_bw_gbps", lbl: "定义有效带宽 (GB/s)"});
  if (v.has_l2) {
    cols.push(
      {k: "l1m_max_mb", lbl: "L1M 均/峰 (MiB)"},
      {k: "l2m_max_mb", lbl: "L2M 均/峰 (MiB)"},
      {k: "ddr_ld_wt_mb", lbl: "DDR 权重读"},
      {k: "ddr_ld_act_mb", lbl: "DDR 激活重读"},
      {k: "ddr_st_act_mb", lbl: "DDR 激活Spill写"},
      {k: "l2m_ld_mb", lbl: "L2M 读/写"},
    );
  }
  const hasSegVpu = v.has_l2 && (v.segments || []).some(r => (r.vpu_us || 0) > 0 || (r.vpu_gops || 0) > 0);
  if (hasSegVpu) {
    cols.push({k: "vpu_gops", lbl: "VPU 忙(ms) / GOPS"});
  }
  cols.push(
    {k: "ops_g", lbl: "TAE 运算量 (G)"},
    {k: "tops", lbl: "TAE TOPS"},
    {k: "util_cost_pct", lbl: "理论/实测上限%"},
  );

  const tbl = document.getElementById("segTable");
  const thead = `<thead><tr>${cols.map(c => `<th data-k="${c.k}">${c.lbl}${state.sortKey===c.k?(state.sortDesc?' ↓':' ↑'):''}</th>`).join("")}</tr></thead>`;
  const tbody = rows.map(r => {
    const selCls = state.selSegs.has(r.seg_idx) ? "sel-row" : "";
    const sp = r.ddr_st_act_mb || 0;
    const spCls = sp >= 5.0 ? "spill-hi" : (sp === 0 ? "spill-ok" : "");
    const vpuSegCell = hasSegVpu
      ? `<td>${(r.vpu_us || 0) > 0 ? `${fmt((r.vpu_us||0)/1000.0, 2)} ms · <b style="color:#6a4ce2">${fmt(r.vpu_gops, 1)} G</b>` : "—"}</td>`
      : "";
    return `<tr data-seg="${r.seg_idx}" class="${selCls}">
      <td><span class="lg-sw" style="background:${segColor(v, r.seg_idx)};vertical-align:middle"></span><b>${escHtml(r.seg)}</b></td>
      <td>${(r.start/1000).toFixed(2)} ~ ${(r.end/1000).toFixed(2)}</td>
      <td><b>${(r.sel_busy_us/1000).toFixed(2)}</b></td>
      <td>${(r.busy_us/1000).toFixed(2)}</td>
      ${v.has_defined_bytes ? `<td>${r.eff_bw_gbps !== null ? fmt(r.eff_bw_gbps, 1) : "—"}</td>` : ""}
      ${v.has_l2 ? `
        <td>${fmt(r.l1m_avg_mb)} / <b>${fmt(r.l1m_max_mb)}</b></td>
        <td>${fmt(r.l2m_avg_mb)} / ${fmt(r.l2m_max_mb)}</td>
        <td>${fmt(r.ddr_ld_wt_mb, 1)}</td>
        <td>${fmt(r.ddr_ld_act_mb, 1)}</td>
        <td class="${spCls}">${fmt(r.ddr_st_act_mb, 1)}</td>
        <td>${fmt(r.l2m_ld_mb, 1)} / ${fmt(r.l2m_st_mb, 1)}</td>
      ` : ""}
      ${vpuSegCell}
      <td>${r.ops_g ? fmt(r.ops_g, 2) : "—"}</td>
      <td>${r.tops ? fmt(r.tops, 2) : "—"}</td>
      <td>${r.util_cost_pct ? `${fmt(r.util_cost_pct,1)}% / ${fmt(r.util_meas_pct,1)}%` : "—"}</td>
    </tr>`;
  }).join("");
  tbl.innerHTML = thead + `<tbody>${tbody}</tbody>`;

  tbl.querySelectorAll("th[data-k]").forEach(th => {
    th.onclick = () => {
      const k = th.getAttribute("data-k");
      if (state.sortKey === k) state.sortDesc = !state.sortDesc;
      else { state.sortKey = k; state.sortDesc = (k !== "seg" && k !== "start"); }
      renderStatsAndTable();
    };
  });

  tbl.querySelectorAll("tbody tr").forEach(tr => {
    const idx = Number(tr.getAttribute("data-seg"));
    tr.onclick = (ev) => {
      if (ev.shiftKey) {
        if (state.selSegs.has(idx)) state.selSegs.delete(idx); else state.selSegs.add(idx);
      } else {
        if (state.selSegs.size === 1 && state.selSegs.has(idx)) state.selSegs.clear();
        else { state.selSegs.clear(); state.selSegs.add(idx); }
      }
      syncSelRangeFromSegs();
      renderAll();
    };
    tr.ondblclick = () => {
      focusOnSegment(idx);
      state.subTab = "curves";
      document.getElementById("subBtnCurves").classList.add("active");
      document.getElementById("subBtnTable").classList.remove("active");
      renderAll();
    };
  });
}

function renderTileView() {
  const v = curVar();
  const wins = v.tile_windows || [];
  const bar = document.getElementById("tileWinBar");
  if (!wins.length) {
    bar.innerHTML = "<span>当前样本无足够的计算单元间隙切分 Tile 窗口。</span>";
    return;
  }
  if (state.tileWinIdx >= wins.length) state.tileWinIdx = 0;
  const win = wins[state.tileWinIdx];

  bar.innerHTML = `<span style="font-weight:700;color:#334155">按主阶段选微秒级 3-Tile 窗口 (锚点: ${escHtml(v.tile_anchor_unit)}):</span>` +
    wins.map((w, i) => `<button class="win-btn ${i===state.tileWinIdx?'active':''}" data-wi="${i}">${escHtml(w.id)}: ${escHtml(w.title)} [Tile ${w.tile_lo}-${w.tile_hi}]</button>`).join("") +
    `<button id="btnJumpGlobalTile" class="ctrl-btn active" style="margin-left:auto">在全局时间轴 &amp; L1M/L2M 曲线中自动放大定位此窗口 ↗</button>`;

  bar.querySelectorAll(".win-btn").forEach(btn => {
    btn.onclick = () => { state.tileWinIdx = Number(btn.getAttribute("data-wi")); renderTileView(); };
  });
  const jumpBtn = document.getElementById("btnJumpGlobalTile");
  if (jumpBtn) {
    jumpBtn.onclick = () => {
      pushZoomHistory();
      const pad = Math.max(40, (win.window_end - win.window_start) * 2.0);
      state.viewT0 = Math.max(0, win.window_start - pad);
      state.viewT1 = Math.min(v.t_end, win.window_end + pad);
      state.selT0 = win.window_start;
      state.selT1 = win.window_end;
      state.mainTab = "global";
      state.subTab = "curves";
      document.getElementById("tabGlobalView").classList.add("active");
      document.getElementById("tabTileView").classList.remove("active");
      document.getElementById("subBtnCurves").classList.add("active");
      document.getElementById("subBtnTable").classList.remove("active");
      renderAll();
    };
  }

  const cv = document.getElementById("tileCanvas");
  const lanes = ["LOAD", "STORE", "TAE", "VAE", "VPU", "TRANS"];
  const topY = 28, laneH = 34;
  const H = topY + lanes.length * laneH + 14;
  const { ctx, W } = setupCanvas(cv, H, "default");
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, H);

  const plotW = W - PAD_L - PAD_R;
  const wa = win.window_start, wb = win.window_end, span = Math.max(0.1, wb - wa);
  const xOf = t => PAD_L + ((t - wa) / span) * plotW;

  const midTile = win.tiles[Math.floor(win.tiles.length / 2)];
  win.tiles.forEach(tl => {
    const x0 = xOf(tl.start), x1 = xOf(tl.end);
    ctx.fillStyle = (tl.tile === midTile.tile) ? "rgba(37,99,235,0.06)" : "rgba(148,163,184,0.08)";
    ctx.fillRect(x0, topY, Math.max(1, x1 - x0), lanes.length * laneH);
    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath(); ctx.moveTo(x0, topY - 8); ctx.lineTo(x0, H - 10); ctx.stroke();
    ctx.fillStyle = "#334155"; ctx.font = "bold 10.5px sans-serif";
    ctx.fillText(`Tile #${tl.tile} (${fmt(tl.start,1)}~${fmt(tl.end,1)}μs)`, x0 + 4, 16);
  });

  lanes.forEach((ln, idx) => {
    const ly = topY + idx * laneH;
    ctx.strokeStyle = "#f1f5f9";
    ctx.strokeRect(PAD_L, ly, plotW, laneH);
    ctx.fillStyle = "#0f172a"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "right";
    ctx.fillText(ln, PAD_L - 10, ly + 21);
    ctx.textAlign = "left";
  });

  const mainSet = new Set(win.main_phases);
  const unitBusyUs = {};
  lanes.forEach(l => unitBusyUs[l] = 0);

  (win.events || []).forEach(ev => {
    const uName = v.units[ev.unit] || "OTHER";
    const rowIdx = lanes.indexOf(uName);
    if (rowIdx < 0) return;
    const segName = v.seg_order[ev.seg] || "";
    const inMid = ev.end > midTile.start && ev.start < midTile.end;
    const isMain = mainSet.has(segName);
    if (inMid) unitBusyUs[uName] += Math.max(0, Math.min(ev.end, midTile.end) - Math.max(ev.start, midTile.start));

    let color = "#e2e8f0";
    if (isMain && inMid) {
      color = (uName === "LOAD" || uName === "STORE") ? "#2563eb" : (uName === "TRANS" ? "#16a34a" : "#dc2626");
    } else if (isMain) {
      color = "#94a3b8";
    }
    const x0 = Math.max(PAD_L, xOf(ev.start));
    const x1 = Math.min(W - PAD_R, xOf(ev.end));
    ctx.fillStyle = color;
    ctx.fillRect(x0, topY + rowIdx * laneH + 5, Math.max(1.5, x1 - x0), laneH - 10);
  });

  const midSpan = Math.max(0.01, midTile.end - midTile.start);
  const busiest = Object.entries(unitBusyUs).sort((a,b) => b[1] - a[1])[0];
  const tileRangeMetrics = computeRangeMetrics(midTile.start, midTile.end);
  const occNote = tileRangeMetrics.hasL2
    ? `L1M 峰 ${fmt(tileRangeMetrics.l1Max)}M / L2M 峰 ${fmt(tileRangeMetrics.l2Max)}M`
    : "—";

  document.getElementById("tileStatsWrap").innerHTML = `<table class="data-tbl"><thead><tr>
    <th>窗口 ID</th><th>主着色阶段 (搬运蓝 / 计算红 / 改布局绿)</th><th>中心 Tile 跨度</th><th>片上水位 (中心 Tile)</th>
    <th>LOAD 忙碌</th><th>STORE 忙碌</th><th>TAE 忙碌</th><th>VAE 忙碌</th><th>VPU 忙碌</th><th>TRANS 忙碌</th><th>主导瓶颈单元</th>
  </tr></thead><tbody><tr>
    <td><b>${escHtml(win.id)}</b> (Tile ${win.tile_lo}-${win.tile_hi})</td>
    <td style="text-align:left">${escHtml(win.title)}</td>
    <td>${fmt(midSpan, 2)} μs</td>
    <td><b>${occNote}</b></td>
    <td>${fmt(unitBusyUs.LOAD, 2)} μs</td><td>${fmt(unitBusyUs.STORE, 2)} μs</td>
    <td>${fmt(unitBusyUs.TAE, 2)} μs</td><td>${fmt(unitBusyUs.VAE, 2)} μs</td>
    <td>${fmt(unitBusyUs.VPU, 2)} μs</td><td>${fmt(unitBusyUs.TRANS, 2)} μs</td>
    <td><b>${escHtml(busiest ? busiest[0] : "—")}</b></td>
  </tr></tbody></table>`;
}

function redrawCanvasesOnly() {
  if (state.mainTab !== "global") return;
  drawMinimap();
  drawTimeline();
  if (state.subTab === "curves") drawCurves();
}

function renderMacWaterfall() {
  const wrap = document.getElementById("macWfWrap");
  if (!wrap) return;
  const v = curVar();
  const mw = (v.mac_waterfall && v.mac_waterfall.whole_chip) ? v.mac_waterfall.whole_chip : null;
  if (!mw || !(mw.span_us > 0)) {
    wrap.style.display = "none";
    return;
  }
  wrap.style.display = "block";

  const WF_SERIES = [
    { key: "ideal", label: "有效理想 MAC 计算 (Effective Ideal MAC)", color: "#0d9488" },
    { key: "geom",  label: "TAE 活跃几何/对齐损耗 (L_tae_geom_pad)", color: "#d97706" },
    { key: "non_tae", label: "非 TAE 算子暴露与气泡 (VAE/LOAD/TRANS/Bubble)", color: "#2563eb" },
    { key: "spill", label: "DDR 激活 Spill 暴露停顿 (L_spill_recompute)", color: "#e11d48" },
    { key: "sync",  label: "多核同步偏斜 (L_multicore_sync_skew)", color: "#7c3aed" },
  ];

  const maxSpan = Math.max(
    1.0,
    ...REPORT.variants.map(vr => {
      const w = (vr.mac_waterfall && vr.mac_waterfall.whole_chip) ? vr.mac_waterfall.whole_chip : null;
      return w && w.span_us ? w.span_us : (vr.latency_us || 0);
    })
  );

  const hasIdeal = mw.ideal_mac_us > 0;
  const tierObj = mw.ops_by_tier;
  let tierBadge = "";
  if (tierObj) {
    const g8 = ((tierObj.int8 || 0) / 1e9).toFixed(1);
    const g16f = ((tierObj.i16f || 0) / 1e9).toFixed(1);
    const g16fw = ((tierObj.i16fw || 0) / 1e9).toFixed(1);
    const eqTxt = mw.equiv_int8_ops ? ` · 物理等效 ${(mw.equiv_int8_ops / 1e9).toFixed(1)}G` : "";
    tierBadge = `<span class="wf-pill-sub">三档算子: INT8 ${g8}G + I16F ${g16f}G + I16FW ${g16fw}G${eqTxt} → 理想下界 ${(mw.ideal_mac_us / 1000).toFixed(2)} ms</span>`;
  } else if (hasIdeal) {
    const defG = (((mw.bpu_ops_effective || mw.defined_ops) || 0) / 1e9).toFixed(1);
    tierBadge = `<span class="wf-pill-sub">有效算子 ${defG}G → 理想 MAC 下界 ${(mw.ideal_mac_us / 1000).toFixed(2)} ms</span>`;
  } else {
    tierBadge = `<span class="wf-pill-sub">未提供 .bc / origin ops（仅拆解 TAE 占空比与非 TAE 暴露项）</span>`;
  }

  const utilPill = hasIdeal
    ? `<span class="wf-pill">当前 [${escHtml(v.display)}] 有效 MAC 利用率 <b>${fmt(mw.effective_mac_util_pct, 2)}%</b> = TAE占空 ${fmt(mw.tae_duty_cycle_pct, 2)}% × 几何效率 ${fmt(mw.tae_active_geom_eff_pct, 2)}%</span>`
    : `<span class="wf-pill">当前 [${escHtml(v.display)}] TAE 占空比 <b>${fmt(mw.tae_duty_cycle_pct, 2)}%</b></span>`;

  if (state.wfCollapsed) {
    wrap.innerHTML = `<div class="wf-box"><div class="wf-hdr">
      <div class="wf-title"><span>⚡ MAC 利用率与四因子正交损耗瀑布归因</span>${utilPill}${tierBadge}</div>
      <button id="btnToggleWf" class="ctrl-btn">▶ 展开瀑布对比</button>
    </div></div>`;
    document.getElementById("btnToggleWf").onclick = () => { state.wfCollapsed = false; renderMacWaterfall(); };
    return;
  }

  const legendHtml = WF_SERIES.map(s =>
    `<span class="wf-lg"><span class="wf-sw" style="background:${s.color}"></span>${escHtml(s.label)}</span>`
  ).join("");

  const rowsHtml = REPORT.variants.map((vr, idx) => {
    const w = (vr.mac_waterfall && vr.mac_waterfall.whole_chip) ? vr.mac_waterfall.whole_chip : null;
    if (!w || !(w.span_us > 0)) return "";
    const f = w.factors_us || {};
    const spanUs = w.span_us;
    const parts = [
      { ...WF_SERIES[0], us: Math.max(0, w.effective_ideal_mac_us || 0) },
      { ...WF_SERIES[1], us: Math.max(0, f.L_tae_geom_pad || 0) },
      { ...WF_SERIES[2], us: Math.max(0, f.L_exposed_non_tae_non_spill || 0) },
      { ...WF_SERIES[3], us: Math.max(0, f.L_spill_recompute || 0) },
      { ...WF_SERIES[4], us: Math.max(0, f.L_multicore_sync_skew || 0) },
    ];
    const barWidthPct = Math.max(8, (spanUs / maxSpan) * 100.0);
    const segsHtml = parts.filter(p => p.us > 1.0).map(p => {
      const pctOfVar = (p.us / spanUs) * 100.0;
      const labelInside = pctOfVar >= 11.5 ? `${(p.us / 1000).toFixed(1)}ms (${pctOfVar.toFixed(0)}%)` : (pctOfVar >= 6.5 ? `${pctOfVar.toFixed(0)}%` : "");
      const tipTxt = `${vr.display}\n${p.label}\n耗时: ${(p.us / 1000).toFixed(3)} ms (${p.us.toFixed(1)} μs)\n占本变体总延迟: ${pctOfVar.toFixed(2)}%`;
      return `<div class="wf-seg" style="width:${pctOfVar.toFixed(3)}%;background:${p.color}" data-wftip="${escHtml(tipTxt)}">${labelInside}</div>`;
    }).join("");
    const topsTxt = vr.whole_tops_a !== null ? `${fmt(vr.whole_tops_a, 2)}T` : "—";
    const eqTxt = vr.equiv_int8_tops ? `/${fmt(vr.equiv_int8_tops, 1)}T` : "";
    const macTxt = w.ideal_mac_us > 0 ? `MAC <b>${fmt(w.effective_mac_util_pct, 2)}%</b>` : `TAE ${fmt(w.tae_duty_cycle_pct, 1)}%`;
    return `<div class="wf-row ${idx === state.varIdx ? 'active' : ''}" data-vi="${idx}">
      <div class="wf-lbl" title="${escHtml(vr.display)}">${idx === state.varIdx ? "▶ " : ""}<b>${escHtml(vr.display)}</b></div>
      <div class="wf-track">
        <div class="wf-bar-group" style="width:${barWidthPct.toFixed(2)}%">${segsHtml}</div>
      </div>
      <div class="wf-meta"><b>${(spanUs / 1000).toFixed(2)} ms</b> · ${topsTxt}${eqTxt} · <span style="color:#0d9488">${macTxt}</span></div>
    </div>`;
  }).join("");

  const eb = mw.exposed_breakdown_us || {};
  const subOrder = ["VAE", "LOAD", "TRANS", "STORE", "AAE", "VPU", "SPU", "PURE_BUBBLE"];
  const chipsHtml = subOrder
    .filter(k => (eb[k] || 0) > 1.0)
    .sort((a, b) => (eb[b] || 0) - (eb[a] || 0))
    .map(k => {
      const us = eb[k] || 0;
      const pct = (us / mw.span_us) * 100.0;
      const col = UNIT_COLORS[k] || "#475569";
      return `<span class="wf-chip"><span class="wf-sw" style="background:${col};width:8px;height:8px"></span><b>${escHtml(k)}</b> ${(us / 1000).toFixed(2)} ms (${pct.toFixed(1)}%)</span>`;
    }).join("");

  const fac = mw.factors_us || {};
  const domMap = {
    L_exposed_non_tae_non_spill: "非 TAE 算子暴露 (VAE/LOAD/TRANS)",
    L_tae_geom_pad: "TAE 几何填充/通道未对齐损耗",
    L_spill_recompute: "DDR 激活溢出 (Temp Spill)",
    L_multicore_sync_skew: "多核同步偏斜",
  };
  const domTxt = domMap[mw.dominant_factor] || mw.dominant_factor || "—";

  wrap.innerHTML = `<div class="wf-box">
    <div class="wf-hdr">
      <div class="wf-title">
        <span>⚡ MAC 利用率与四因子正交损耗瀑布归因（100% 精确守恒：Ideal + GeomPad + NonTAE + Spill + Sync = Latency）</span>
        ${utilPill}${tierBadge}
      </div>
      <button id="btnToggleWf" class="ctrl-btn">▼ 收起瀑布</button>
    </div>
    <div class="wf-body">
      <div class="wf-legend">${legendHtml}<span style="margin-left:auto;color:#64748b">点击任意变体行切换时间轴 · 悬停色块看精确微秒归因</span></div>
      <div class="wf-rows">${rowsHtml}</div>
      <div class="wf-substrip">
        <span style="font-weight:700;color:#0f172a">当前 [${escHtml(v.display)}] 非 TAE 空窗期精确并发分摊 (TAE 空闲 ${((mw.span_us - mw.tae_busy_us)/1000).toFixed(2)} ms，含 Spill 停顿 ${((fac.L_spill_recompute||0)/1000).toFixed(2)} ms)：</span>
        ${chipsHtml}
        <span style="margin-left:auto;color:#475569">头号损耗因子: <b>${escHtml(domTxt)}</b></span>
      </div>
    </div>
  </div>`;

  document.getElementById("btnToggleWf").onclick = () => { state.wfCollapsed = true; renderMacWaterfall(); };
  wrap.querySelectorAll(".wf-row").forEach(row => {
    row.onclick = () => switchVariant(Number(row.getAttribute("data-vi")));
  });
  const tip = document.getElementById("tooltip");
  wrap.querySelectorAll(".wf-seg").forEach(seg => {
    seg.addEventListener("mouseenter", (ev) => {
      tip.textContent = seg.getAttribute("data-wftip") || "";
      tip.style.display = "block";
      tip.style.left = Math.min(window.innerWidth - 360, ev.clientX + 12) + "px";
      tip.style.top = Math.min(window.innerHeight - 130, ev.clientY + 12) + "px";
    });
    seg.addEventListener("mousemove", (ev) => {
      tip.style.left = Math.min(window.innerWidth - 360, ev.clientX + 12) + "px";
      tip.style.top = Math.min(window.innerHeight - 130, ev.clientY + 12) + "px";
    });
    seg.addEventListener("mouseleave", () => {
      tip.style.display = "none";
    });
  });
}

function renderAll() {
  updateZoomButtons();
  renderL2mWhatIfControls();
  renderTopAndKpis();
  renderMacWaterfall();
  if (state.mainTab === "global") {
    document.getElementById("globalViewWrap").style.display = "block";
    document.getElementById("tileViewWrap").style.display = "none";
    renderLegend();
    drawMinimap();
    drawTimeline();
    if (state.subTab === "curves") {
      document.getElementById("curvesPanel").style.display = "block";
      document.getElementById("tablePanel").style.display = "none";
      drawCurves();
    } else {
      document.getElementById("curvesPanel").style.display = "none";
      document.getElementById("tablePanel").style.display = "block";
      renderStatsAndTable();
    }
  } else {
    document.getElementById("globalViewWrap").style.display = "none";
    document.getElementById("tileViewWrap").style.display = "block";
    renderTileView();
  }
}

function showSynchronizedTooltip(cid, cv, ev) {
  const v = curVar();
  const rect = cv.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const tip = document.getElementById("tooltip");
  if (x < PAD_L || x > rect.width - PAD_R) {
    state.hoverX = null;
    tip.style.display = "none";
    redrawCanvasesOnly();
    return;
  }
  state.hoverX = x;
  const t = xToT(x, rect.width);
  let lines = [`时间: ${(t / 1000.0).toFixed(3)} ms (${t.toFixed(1)} μs)`];

  if (cid === "tlCanvas" && cv._rowsLayout) {
    const my = ev.clientY - rect.top;
    const lane = cv._rowsLayout.find(r => r.kind === "lane" && my >= r.y && my <= r.y + r.h);
    if (lane) {
      const hit = findLaneEventAt(v, lane.core, lane.unitIdx, t);
      if (hit) {
        lines.push(`泳道: Core ${lane.core} · ${lane.unitName} | 阶段: ${v.seg_order[hit.seg] || ""} (${hit.n || 1} insts)`);
      } else {
        lines.push(`泳道: Core ${lane.core} · ${lane.unitName} (idle)`);
      }
    }
  } else {
    // O(log N) binary search over sorted events with prefixMaxEnd (HWPERF-09)
    const evHit = findEventAt(v, t);
    if (evHit) lines.push(`阶段: ${v.seg_order[evHit.seg] || ""}`);
  }

  if (v.has_l2 && v.l2_curves && v.l2_bin_us) {
    const bi = Math.min(v.l2_n_bins - 1, Math.max(0, Math.floor(t / v.l2_bin_us)));
    const c = v.l2_curves, s = v.l2_summary;
    const l1Arr = getL1mArrays(c);
    const effL2 = getEffectiveL2mState(v);
    const l2AvgV = (effL2.l2m_avg && effL2.l2m_avg[bi]) || 0;
    const l2MaxV = (effL2.l2m_max && effL2.l2m_max[bi]) || 0;
    const ddrLdActV = (effL2.ddr_ld_act && effL2.ddr_ld_act[bi]) || 0;
    const ddrStActV = (effL2.ddr_st_act && effL2.ddr_st_act[bi]) || 0;
    const l2LdV = (effL2.l2m_ld && effL2.l2m_ld[bi]) || 0;
    const l2StV = (effL2.l2m_st && effL2.l2m_st[bi]) || 0;
    const ddrLd = (c.ddr_ld_wt[bi]||0) + ddrLdActV + (c.ddr_ld_in[bi]||0);
    const ddrSt = ddrStActV + (c.ddr_st_out[bi]||0);
    const l2Tag = effL2.isSim ? ` [推算 ${effL2.capMb}M]` : "";
    lines.push(`L1M 占用: ${(l1Arr.avg[bi]||0).toFixed(2)} MiB (峰 ${(l1Arr.max[bi]||0).toFixed(2)} / ${s.l1m_cap_mb} MiB)`);
    lines.push(`L2M 占用${l2Tag}: ${l2AvgV.toFixed(2)} MiB (峰 ${l2MaxV.toFixed(2)} / ${effL2.capMb} MiB)`);
    lines.push(`DDR Load${l2Tag}: ${ddrLd.toFixed(1)} GB/s (权重 ${(c.ddr_ld_wt[bi]||0).toFixed(1)} · 激活 ${ddrLdActV.toFixed(1)} · 输入 ${(c.ddr_ld_in[bi]||0).toFixed(1)})`);
    lines.push(`DDR Store${l2Tag}: ${ddrSt.toFixed(1)} GB/s (Spill ${ddrStActV.toFixed(1)} · 输出 ${(c.ddr_st_out[bi]||0).toFixed(1)})`);
    lines.push(`L2M 带宽${l2Tag}: LD ${l2LdV.toFixed(1)} / ST ${l2StV.toFixed(1)} GB/s`);
    lines.push(`TAE 矩阵算力: ${(c.tops[bi]||0).toFixed(1)} TOPS · 计算忙 ${((c.util_comp[bi]||0)*100).toFixed(0)}% (TAE ${((c.util_tae[bi]||0)*100).toFixed(0)}% / VAE ${((c.util_vae[bi]||0)*100).toFixed(0)}% / VPU ${(((c.util_vpu&&c.util_vpu[bi])||0)*100).toFixed(0)}%)`);
    if ((c.vpu_gops && c.vpu_gops[bi]) || (c.vae_gops && c.vae_gops[bi])) {
      lines.push(`VPU/VAE 矢量算力: VPU ${((c.vpu_gops&&c.vpu_gops[bi])||0).toFixed(1)} GOPS · VAE ${((c.vae_gops&&c.vae_gops[bi])||0).toFixed(1)} GOPS`);
    }
  }

  tip.textContent = lines.join("\n");
  tip.style.display = "block";
  tip.style.left = Math.min(window.innerWidth - 390, ev.clientX + 14) + "px";
  tip.style.top = Math.min(window.innerHeight - 195, ev.clientY + 14) + "px";
  redrawCanvasesOnly();
}

function bindMinimap() {
  const cv = document.getElementById("cvMinimap");
  if (!cv) return;
  cv.addEventListener("mousedown", (ev) => {
    const v = curVar();
    const rect = cv.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const plotW = Math.max(1, rect.width - PAD_L - PAD_R);
    if (x < PAD_L || x > rect.width - PAD_R) return;
    const vx0 = PAD_L + (state.viewT0 / v.t_end) * plotW;
    const vx1 = PAD_L + (state.viewT1 / v.t_end) * plotW;
    let kind = "brush_new";
    if (Math.abs(x - vx0) <= 7) kind = "resize_l";
    else if (Math.abs(x - vx1) <= 7) kind = "resize_r";
    else if (x > vx0 && x < vx1) kind = "move";
    pushZoomHistory();
    state.miniDrag = {
      kind, startX: x, rectLeft: rect.left, plotW,
      origV0: state.viewT0, origV1: state.viewT1,
      anchorT: ((x - PAD_L) / plotW) * v.t_end,
    };
  });
}

function bindInteractiveCanvas(cid) {
  const cv = document.getElementById(cid);
  if (!cv) return;

  cv.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const v = curVar();
    const rect = cv.getBoundingClientRect();
    const tAt = xToT(ev.clientX - rect.left, rect.width);
    const curSpan = state.viewT1 - state.viewT0;
    const newSpan = Math.min(v.t_end, Math.max(2.0, curSpan * (ev.deltaY < 0 ? 0.72 : 1.38)));
    const frac = Math.min(1, Math.max(0, (tAt - state.viewT0) / Math.max(1e-6, curSpan)));
    state.viewT0 = Math.max(0, tAt - frac * newSpan);
    state.viewT1 = Math.min(v.t_end, state.viewT0 + newSpan);
    state.viewT0 = Math.max(0, state.viewT1 - newSpan);
    renderAll();
  }, { passive: false });

  cv.addEventListener("mousedown", (ev) => {
    if (ev.button !== 0) return;
    const rect = cv.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    if (cid === "tlCanvas" && cv._rowsLayout) {
      const hitHdr = cv._rowsLayout.find(r => r.kind === "hdr" && my >= r.y && my <= r.y + r.h);
      if (hitHdr) {
        if (state.collapsedCores.has(hitHdr.core)) state.collapsedCores.delete(hitHdr.core);
        else state.collapsedCores.add(hitHdr.core);
        renderAll();
        return;
      }
    }
    if (x < PAD_L || x > rect.width - PAD_R) return;
    // Middle-button / Alt+drag = pan; Shift+drag = pure range select (when in zoom mode) or zoom (when in select/pan mode)
    let effMode = state.dragMode;
    if (ev.altKey) effMode = "pan";
    else if (ev.shiftKey) effMode = (state.dragMode === "zoom" ? "select" : "zoom");

    const startT = xToT(x, rect.width);
    state.drag = {
      cid,
      mode: effMode,
      startX: x,
      curX: x,
      startT,
      curT: startT,
      origV0: state.viewT0,
      origV1: state.viewT1,
      width: rect.width,
      rectLeft: rect.left,
    };
    document.getElementById("tooltip").style.display = "none";
  });

  // Double-clicking on canvas resets to full view (or zooms into hovered stage if already at full view!)
  cv.addEventListener("dblclick", (ev) => {
    const v = curVar();
    const isFull = state.viewT0 <= 1.0 && state.viewT1 >= v.t_end - 1.0;
    if (!isFull) {
      initVariantBounds(false);
      renderAll();
      return;
    }
    const rect = cv.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    if (x >= PAD_L && x <= rect.width - PAD_R) {
      const t = xToT(x, rect.width);
      const hit = findEventAt(v, t);
      if (hit) focusOnSegment(hit.seg);
    }
  });

  cv.addEventListener("mousemove", (ev) => {
    if (state.drag || state.miniDrag) return;
    scheduleHoverTooltip(cid, cv, ev);
  });

  cv.addEventListener("mouseleave", () => {
    if (state.drag || state.miniDrag) return;
    _pendingHover = null;
    state.hoverX = null;
    document.getElementById("tooltip").style.display = "none";
    scheduleCanvasRedraw();
  });
}

function bindEvents() {
  const vsel = document.getElementById("variantSel");
  const lockWrap = document.getElementById("lockWinWrap");
  if (REPORT.variants.length > 1) {
    vsel.style.display = "inline-block";
    lockWrap.style.display = "inline-flex";
    vsel.innerHTML = REPORT.variants.map((vr, i) =>
      `<option value="${i}">${escHtml(vr.display)} (${fmt(vr.latency_ms,2)} ms)</option>`
    ).join("");
    vsel.onchange = () => switchVariant(Number(vsel.value));
  }

  document.getElementById("tabGlobalView").onclick = () => {
    state.mainTab = "global";
    document.getElementById("tabGlobalView").classList.add("active");
    document.getElementById("tabTileView").classList.remove("active");
    renderAll();
  };
  document.getElementById("tabTileView").onclick = () => {
    state.mainTab = "tile";
    document.getElementById("tabTileView").classList.add("active");
    document.getElementById("tabGlobalView").classList.remove("active");
    renderAll();
  };
  document.getElementById("subBtnCurves").onclick = () => {
    state.subTab = "curves";
    document.getElementById("subBtnCurves").classList.add("active");
    document.getElementById("subBtnTable").classList.remove("active");
    renderAll();
  };
  document.getElementById("subBtnTable").onclick = () => {
    state.subTab = "table";
    document.getElementById("subBtnTable").classList.add("active");
    document.getElementById("subBtnCurves").classList.remove("active");
    renderAll();
  };

  document.getElementById("modeZoom").onclick = () => { state.dragMode = "zoom"; updateZoomButtons(); redrawCanvasesOnly(); };
  document.getElementById("modeSelect").onclick = () => { state.dragMode = "select"; updateZoomButtons(); redrawCanvasesOnly(); };
  document.getElementById("modePan").onclick = () => { state.dragMode = "pan"; updateZoomButtons(); redrawCanvasesOnly(); };

  document.getElementById("vpuBoundSel").onchange = (ev) => {
    state.vpuBound = ev.target.value;
    renderAll();
  };
  const compModeSel = document.getElementById("compChartMode");
  if (compModeSel) {
    compModeSel.onchange = (ev) => {
      state.compChartMode = ev.target.value;
      renderAll();
    };
  }
  document.getElementById("l2mQuotaSel").onchange = (ev) => {
    setL2mQuotaMode(ev.target.value);
  };

  document.getElementById("btnZoomBack").onclick = () => popZoomHistory();
  document.getElementById("btnZoomIn").onclick = () => {
    const v = curVar();
    pushZoomHistory();
    const mid = (state.viewT0 + state.viewT1) / 2, span = Math.max(2.0, (state.viewT1 - state.viewT0) * 0.60);
    state.viewT0 = Math.max(0, mid - span / 2); state.viewT1 = Math.min(v.t_end, state.viewT0 + span);
    state.viewT0 = Math.max(0, state.viewT1 - span);
    renderAll();
  };
  document.getElementById("btnZoomOut").onclick = () => {
    const v = curVar();
    pushZoomHistory();
    const mid = (state.viewT0 + state.viewT1) / 2, span = Math.min(v.t_end, (state.viewT1 - state.viewT0) * 1.65);
    state.viewT0 = Math.max(0, mid - span / 2); state.viewT1 = Math.min(v.t_end, state.viewT0 + span);
    state.viewT0 = Math.max(0, state.viewT1 - span);
    renderAll();
  };
  document.getElementById("btnReset").onclick = () => {
    initVariantBounds(false);
    renderAll();
  };
  document.getElementById("btnClearSel").onclick = () => {
    if (state.selT0 !== null || state.selSegs.size > 0) {
      state.selT0 = null; state.selT1 = null; state.selSegs.clear();
    } else {
      initVariantBounds(false);
    }
    renderAll();
  };
  document.getElementById("filterBox").oninput = (ev) => {
    state.filterText = ev.target.value;
    if (state.subTab === "table") renderStatsAndTable();
  };

  bindMinimap();
  ["tlCanvas", "cvOcc", "cvDdr", "cvL2m", "cvTops", "cvVpu"].forEach(bindInteractiveCanvas);

  window.addEventListener("mousemove", (ev) => {
    if (state.miniDrag) {
      const md = state.miniDrag;
      const v = curVar();
      const x = Math.min(PAD_L + md.plotW, Math.max(PAD_L, ev.clientX - md.rectLeft));
      const curT = ((x - PAD_L) / md.plotW) * v.t_end;
      const origSpan = md.origV1 - md.origV0;
      if (md.kind === "move") {
        const dt = curT - md.anchorT;
        state.viewT0 = Math.max(0, Math.min(v.t_end - origSpan, md.origV0 + dt));
        state.viewT1 = state.viewT0 + origSpan;
      } else if (md.kind === "resize_l") {
        state.viewT0 = Math.max(0, Math.min(md.origV1 - 5.0, curT));
      } else if (md.kind === "resize_r") {
        state.viewT1 = Math.min(v.t_end, Math.max(md.origV0 + 5.0, curT));
      } else {
        state.viewT0 = Math.max(0, Math.min(md.anchorT, curT));
        state.viewT1 = Math.min(v.t_end, Math.max(md.anchorT, curT, state.viewT0 + 5.0));
      }
      // HWPERF-09: Throttle live drag to rAF canvas redraw; refresh DOM tables once on mouseup
      scheduleCanvasRedraw();
      return;
    }

    if (!state.drag) return;
    const d = state.drag;
    const v = curVar();
    const x = Math.min(d.width - PAD_R, Math.max(PAD_L, ev.clientX - d.rectLeft));
    const span = d.origV1 - d.origV0;
    const curT = d.origV0 + ((x - PAD_L) / Math.max(1, d.width - PAD_L - PAD_R)) * span;
    d.curX = x;
    d.curT = curT;
    if (d.mode === "pan") {
      state.viewT0 = Math.max(0, Math.min(v.t_end - span, d.origV0 + (d.startT - curT)));
      state.viewT1 = state.viewT0 + span;
      scheduleCanvasRedraw();
    } else if (d.mode === "select") {
      state.selT0 = Math.min(d.startT, curT);
      state.selT1 = Math.max(d.startT, curT);
      scheduleCanvasRedraw();
    } else {
      // Brush-to-Zoom live preview: update drag rectangle smoothly via rAF
      scheduleCanvasRedraw();
    }
  });

  window.addEventListener("mouseup", () => {
    if (_canvasRafId) { cancelAnimationFrame(_canvasRafId); _canvasRafId = 0; }
    if (state.miniDrag) {
      state.miniDrag = null;
      renderAll();
      return;
    }
    if (!state.drag) return;
    const d = state.drag;
    const pxMoved = Math.abs(d.curX - d.startX);
    const t0 = Math.max(0, Math.min(d.startT, d.curT));
    const t1 = Math.min(curVar().t_end, Math.max(d.startT, d.curT));
    state.drag = null;

    if (d.mode === "zoom") {
      if (pxMoved >= 5 && (t1 - t0) >= 0.5) {
        pushZoomHistory();
        state.viewT0 = t0;
        state.viewT1 = t1;
        state.selT0 = null;
        state.selT1 = null;
      }
    } else if (d.mode === "select") {
      if (pxMoved < 4) {
        state.selT0 = null;
        state.selT1 = null;
      } else {
        state.selT0 = t0;
        state.selT1 = t1;
      }
    }
    renderAll();
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.target && ev.target.tagName === "INPUT") return;
    if (ev.key === "Escape") {
      if (state.selT0 !== null || state.selSegs.size > 0) {
        state.selT0 = null; state.selT1 = null; state.selSegs.clear();
      } else {
        initVariantBounds(false);
      }
      renderAll();
    } else if (ev.key === "Backspace") {
      ev.preventDefault();
      popZoomHistory();
    }
  });
  window.addEventListener("resize", () => renderAll());
}

initVariantBounds(false);
buildQuickWins();
bindEvents();
renderAll();
</script>
</body>
</html>
"""
