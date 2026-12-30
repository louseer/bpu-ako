#!/usr/bin/env python3
"""
kb_portal_template.py — Self-contained HTML/CSS/JS template for the AKO Shared
Knowledge Base Management Portal (`kb_portal.html`).

Adheres to `dataviz` specifications:
  - Validated OKLab light/dark categorical 6-slot palette (never cycled, entity-bound):
      Light: #257de0, #f47230, #00b894, #f2a600, #ee7fac, #008a17 (surface #ffffff)
      Dark:  #338ced, #e76624, #00a888, #d28e05, #e24d8b, #0aac23 (surface #191919)
  - Reserved status palette (#0aac23 / #fbb315 / #f18a59 / #dc3c3d) paired with icon+label
  - Text always uses text ink tokens, never series colors
  - Thin marks (<=24px), 4px rounded data-ends anchored to baseline, 2px surface gaps,
    1px solid hairline grids, interactive hover tooltips, explicit light/dark toggle,
    table/detail accessibility views, zero external CDN dependencies.
"""
from __future__ import annotations

import html as _html

PORTAL_CSS = r"""
:root {
  color-scheme: light;
  --surface-0: #f4f6f9;
  --surface-1: #ffffff;
  --surface-2: #f8fafc;
  --surface-hover: #eef4fc;
  --border: #dde3ec;
  --border-strong: #c5cedb;
  --grid-line: #e7ecf3;
  --text-primary: #191919;
  --text-secondary: #586069;
  --text-muted: #76808a;
  --code-bg: #0f172a;
  --code-ink: #e2e8f0;
  --chip-bg: #edf1f7;
  --accent: #257de0;
  --accent-soft: rgba(37, 125, 224, 0.11);

  /* dataviz validated categorical 6-slot palette (Light on #ffffff) */
  --series-1: #257de0;
  --series-2: #f47230;
  --series-3: #00b894;
  --series-4: #f2a600;
  --series-5: #ee7fac;
  --series-6: #008a17;

  /* dataviz reserved status palette */
  --status-good: #0aac23;
  --status-warn: #fbb315;
  --status-serious: #f18a59;
  --status-crit: #dc3c3d;

  --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
  --shadow-md: 0 8px 28px rgba(15, 23, 42, 0.12);
  --radius: 10px;
  --radius-sm: 6px;
}

@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --surface-0: #111317;
    --surface-1: #191919;
    --surface-2: #21242b;
    --surface-hover: #262c38;
    --border: #2e3440;
    --border-strong: #434c5e;
    --grid-line: #292e39;
    --text-primary: #efefef;
    --text-secondary: #a4acb8;
    --text-muted: #7f8794;
    --code-bg: #0b0e14;
    --code-ink: #e2e8f0;
    --chip-bg: #262b35;
    --accent: #338ced;
    --accent-soft: rgba(51, 140, 237, 0.18);

    /* dataviz validated categorical 6-slot palette (Dark on #191919) */
    --series-1: #338ced;
    --series-2: #e76624;
    --series-3: #00a888;
    --series-4: #d28e05;
    --series-5: #e24d8b;
    --series-6: #0aac23;

    --shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.35);
    --shadow-md: 0 10px 34px rgba(0, 0, 0, 0.55);
  }
}

:root[data-theme="dark"] {
  color-scheme: dark;
  --surface-0: #111317;
  --surface-1: #191919;
  --surface-2: #21242b;
  --surface-hover: #262c38;
  --border: #2e3440;
  --border-strong: #434c5e;
  --grid-line: #292e39;
  --text-primary: #efefef;
  --text-secondary: #a4acb8;
  --text-muted: #7f8794;
  --code-bg: #0b0e14;
  --code-ink: #e2e8f0;
  --chip-bg: #262b35;
  --accent: #338ced;
  --accent-soft: rgba(51, 140, 237, 0.18);

  --series-1: #338ced;
  --series-2: #e76624;
  --series-3: #00a888;
  --series-4: #d28e05;
  --series-5: #e24d8b;
  --series-6: #0aac23;

  --shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.35);
  --shadow-md: 0 10px 34px rgba(0, 0, 0, 0.55);
}

* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; height: 100%; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", Roboto, sans-serif;
  background: var(--surface-0);
  color: var(--text-primary);
  font-size: 13.5px;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code, pre, .mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

.app-shell {
  display: grid;
  grid-template-columns: 236px minmax(0, 1fr);
  min-height: 100vh;
}
.sidebar {
  position: sticky;
  top: 0;
  height: 100vh;
  background: var(--surface-1);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  padding: 16px 12px;
  overflow-y: auto;
  z-index: 20;
}
.brand {
  padding: 6px 8px 14px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 12px;
}
.brand-title {
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.01em;
  display: flex;
  align-items: center;
  gap: 8px;
}
.brand-dot {
  width: 10px; height: 10px; border-radius: 3px;
  background: var(--series-1);
  display: inline-block;
  flex-shrink: 0;
}
.brand-sub {
  font-size: 11.5px;
  color: var(--text-secondary);
  margin-top: 3px;
}
.nav-list { display: flex; flex-direction: column; gap: 4px; }
.nav-btn {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-primary);
  padding: 9px 10px;
  border-radius: var(--radius-sm);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  text-align: left;
  transition: background 0.14s, border-color 0.14s;
}
.nav-btn:hover { background: var(--surface-hover); }
.nav-btn.active {
  background: var(--accent-soft);
  border-color: var(--accent);
  font-weight: 600;
}
.nav-count {
  font-size: 11px;
  font-weight: 600;
  padding: 1px 7px;
  border-radius: 999px;
  background: var(--chip-bg);
  color: var(--text-secondary);
}
.nav-btn.active .nav-count {
  background: var(--accent);
  color: #ffffff;
}
.sidebar-foot {
  margin-top: auto;
  padding-top: 12px;
  border-top: 1px solid var(--border);
  font-size: 11.5px;
  color: var(--text-secondary);
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.meta-kv { display: flex; justify-content: space-between; gap: 8px; }
.meta-kv span:last-child { font-family: ui-monospace, monospace; color: var(--text-primary); font-size: 11px; }

.main-col {
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.topbar {
  position: sticky;
  top: 0;
  z-index: 15;
  background: var(--surface-1);
  border-bottom: 1px solid var(--border);
  padding: 10px 22px;
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.search-wrap {
  position: relative;
  flex: 1 1 300px;
  max-width: 540px;
}
.search-input {
  width: 100%;
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--text-primary);
  border-radius: var(--radius-sm);
  padding: 7px 68px 7px 12px;
  font-size: 13px;
  outline: none;
}
.search-input:focus { border-color: var(--accent); background: var(--surface-1); }
.search-clear {
  position: absolute;
  right: 32px;
  top: 50%;
  transform: translateY(-50%);
  border: none;
  background: transparent;
  color: var(--text-muted);
  cursor: pointer;
  font-size: 14px;
  line-height: 1;
  padding: 2px 5px;
  border-radius: 4px;
  display: none;
}
.search-clear.show { display: inline-flex; align-items: center; }
.search-clear:hover { color: var(--text-primary); background: var(--surface-hover); }
.search-kbd {
  position: absolute;
  right: 8px;
  top: 50%;
  transform: translateY(-50%);
  font-size: 11px;
  color: var(--text-muted);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 0 5px;
  background: var(--surface-1);
}
.search-dropdown {
  position: absolute;
  top: calc(100% + 6px);
  left: 0;
  right: 0;
  max-height: min(72vh, 540px);
  overflow-y: auto;
  background: var(--surface-1);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius);
  box-shadow: var(--shadow-md);
  z-index: 40;
  display: none;
}
.search-dropdown.open { display: block; }
.sd-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 12px;
  background: var(--surface-2);
  border-bottom: 1px solid var(--border);
  font-size: 11.5px;
  color: var(--text-secondary);
  position: sticky;
  top: 0;
  z-index: 1;
}
.sd-group-title {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 12px;
  font-size: 11px;
  font-weight: 700;
  color: var(--text-secondary);
  background: var(--surface-2);
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
}
.sd-item {
  width: 100%;
  text-align: left;
  border: none;
  border-bottom: 1px solid var(--border);
  background: transparent;
  color: var(--text-primary);
  padding: 8px 12px;
  cursor: pointer;
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
  font-size: 12.5px;
}
.sd-item:last-child { border-bottom: none; }
.sd-item:hover, .sd-item.active { background: var(--surface-hover); }
.sd-item-title { font-weight: 600; word-break: break-word; }
.sd-item-sub { font-size: 11.5px; color: var(--text-secondary); margin-top: 2px; word-break: break-word; }
.sd-more {
  color: var(--accent);
  font-weight: 600;
  cursor: pointer;
  border: none;
  background: transparent;
  font-size: 11px;
  padding: 0;
}
.sd-more:hover { text-decoration: underline; }
.search-bar-strip {
  display: none;
  padding: 8px 22px;
  background: var(--surface-2);
  border-bottom: 1px solid var(--border);
  font-size: 12px;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}
.search-bar-strip.show { display: flex; }
.search-hit-tabs {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.nav-count.hit {
  background: var(--accent);
  color: #ffffff;
}
.topbar-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-left: auto;
  flex-wrap: wrap;
}
.btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid var(--border-strong);
  background: var(--surface-1);
  color: var(--text-primary);
  padding: 6px 11px;
  border-radius: var(--radius-sm);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
}
.btn:hover { background: var(--surface-hover); }
.btn-primary {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}
.btn-primary:hover { filter: brightness(1.06); background: var(--accent); }
.btn-sm { padding: 4px 8px; font-size: 11.5px; }
.btn-ghost { border-color: transparent; background: transparent; }

.live-banner {
  display: none;
  padding: 9px 22px;
  background: var(--accent-soft);
  border-bottom: 1px solid var(--accent);
  font-size: 12.5px;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.live-banner.show { display: flex; }

.content {
  padding: 20px 24px 40px;
  max-width: 1520px;
  width: 100%;
}
.view-section { display: none; }
.view-section.active { display: block; }

.page-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 16px;
  flex-wrap: wrap;
}
.page-head h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.01em; }
.page-head p { margin: 3px 0 0; color: var(--text-secondary); font-size: 12.5px; }

/* KPI Stat Tiles */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}
.kpi-card {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  box-shadow: var(--shadow-sm);
}
.kpi-label { font-size: 11.5px; color: var(--text-secondary); font-weight: 500; }
.kpi-val {
  font-size: 24px;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 4px 0 2px;
  font-variant-numeric: tabular-nums;
}
.kpi-sub { font-size: 11.5px; color: var(--text-muted); }

/* Panels & Charts */
.panel {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
  box-shadow: var(--shadow-sm);
  margin-bottom: 16px;
}
.panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
  flex-wrap: wrap;
}
.panel-title { font-size: 14.5px; font-weight: 650; margin: 0; }
.panel-sub { font-size: 12px; color: var(--text-secondary); }
.charts-2col {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  margin-bottom: 16px;
}
@media (max-width: 1120px) {
  .charts-2col { grid-template-columns: 1fr; }
  .app-shell { grid-template-columns: 1fr; }
  .sidebar { position: static; height: auto; border-right: none; border-bottom: 1px solid var(--border); }
}

.legend-row {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
  font-size: 12px;
  color: var(--text-secondary);
  margin-bottom: 10px;
}
.legend-item { display: inline-flex; align-items: center; gap: 6px; }
.legend-swatch {
  width: 11px; height: 11px; border-radius: 3px; display: inline-block; flex-shrink: 0;
}

/* Filter Bars */
.filter-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 14px;
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 10px 12px;
}
.filter-row select, .filter-row input[type="text"] {
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--text-primary);
  border-radius: var(--radius-sm);
  padding: 5px 9px;
  font-size: 12.5px;
}
.chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 500;
  background: var(--chip-bg);
  color: var(--text-primary);
  border: 1px solid var(--border);
  white-space: nowrap;
}
.chip-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.pill-toggle {
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text-primary);
  border-radius: 999px;
  padding: 4px 10px;
  font-size: 12px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.pill-toggle.active {
  background: var(--accent-soft);
  border-color: var(--accent);
  font-weight: 600;
}

/* Status badges (icon + label, never color alone) */
.st-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text-primary);
}
.st-dot-good { background: var(--status-good); }
.st-dot-warn { background: var(--status-warn); }
.st-dot-serious { background: var(--status-serious); }
.st-dot-crit { background: var(--status-crit); }

/* Tables */
.table-wrap { overflow-x: auto; }
table.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
  font-variant-numeric: tabular-nums;
}
table.data-table th, table.data-table td {
  border-bottom: 1px solid var(--border);
  padding: 9px 10px;
  text-align: left;
  vertical-align: top;
}
table.data-table th {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--text-secondary);
  background: var(--surface-2);
  position: sticky;
  top: 0;
  white-space: nowrap;
}
table.data-table tbody tr { cursor: pointer; }
table.data-table tbody tr:hover { background: var(--surface-hover); }

/* Cards Grid */
.cards-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
  gap: 12px;
}
.k-card {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 13px 14px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  cursor: pointer;
  transition: border-color 0.14s, box-shadow 0.14s;
}
.k-card:hover { border-color: var(--accent); box-shadow: var(--shadow-sm); }
.k-card-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap; }
.k-card-title { font-weight: 650; font-size: 13.5px; line-height: 1.4; word-break: break-word; }
.k-card-body {
  font-size: 12px;
  color: var(--text-secondary);
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.k-card-meta { display: flex; gap: 5px; flex-wrap: wrap; align-items: center; margin-top: auto; }
.payload-box {
  font-family: ui-monospace, monospace;
  font-size: 11px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 4px 7px;
  color: var(--text-primary);
  overflow-x: auto;
  white-space: nowrap;
}

/* Families Grid */
.fam-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(380px, 1fr));
  gap: 14px;
  margin-bottom: 18px;
}
.fam-card {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 15px 16px;
  display: flex;
  flex-direction: column;
  gap: 9px;
}

/* Drawer */
.drawer-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(15, 23, 42, 0.45);
  z-index: 50;
  display: none;
  justify-content: flex-end;
}
.drawer-backdrop.open { display: flex; }
.drawer {
  width: min(860px, 95vw);
  height: 100vh;
  background: var(--surface-1);
  border-left: 1px solid var(--border);
  box-shadow: var(--shadow-md);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.drawer-head {
  padding: 14px 20px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
}
.drawer-head h2 { margin: 0; font-size: 16px; word-break: break-word; }
.drawer-body {
  padding: 16px 20px 30px;
  overflow-y: auto;
  flex: 1;
}
.sub-tabs {
  display: flex;
  gap: 6px;
  border-bottom: 1px solid var(--border);
  margin: 12px 0;
  flex-wrap: wrap;
}
.sub-tab {
  border: none;
  background: transparent;
  color: var(--text-secondary);
  padding: 7px 11px;
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  border-bottom: 2px solid transparent;
}
.sub-tab.active {
  color: var(--text-primary);
  border-bottom-color: var(--accent);
  font-weight: 650;
}
pre.code-block {
  background: var(--code-bg);
  color: var(--code-ink);
  padding: 12px 14px;
  border-radius: var(--radius-sm);
  overflow: auto;
  font-size: 12px;
  line-height: 1.5;
  max-height: 460px;
  margin: 8px 0;
}
.kv-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
.kv-cell {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 8px 10px;
}
.kv-cell .k { font-size: 11px; color: var(--text-secondary); }
.kv-cell .v { font-size: 13px; font-weight: 600; word-break: break-all; margin-top: 2px; }

/* Diff highlight */
.diff-changed { background: rgba(242, 166, 0, 0.14); }
.diff-table td.mono { font-size: 12px; word-break: break-all; }

/* Form */
.form-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}
@media (max-width: 820px) { .form-grid { grid-template-columns: 1fr; } }
.field { display: flex; flex-direction: column; gap: 4px; }
.field.full { grid-column: 1 / -1; }
.field label { font-size: 12px; font-weight: 600; color: var(--text-secondary); }
.field input, .field select, .field textarea {
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--text-primary);
  border-radius: var(--radius-sm);
  padding: 7px 10px;
  font-size: 12.5px;
  font-family: inherit;
}
.field textarea { min-height: 76px; resize: vertical; }

/* Floating Chart Tooltip */
.viz-tooltip {
  position: fixed;
  pointer-events: none;
  z-index: 90;
  background: var(--surface-1);
  color: var(--text-primary);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 8px 11px;
  font-size: 12px;
  box-shadow: var(--shadow-md);
  max-width: 340px;
  display: none;
}
.viz-tooltip.show { display: block; }
.toast {
  position: fixed;
  bottom: 20px;
  right: 22px;
  background: var(--code-bg);
  color: var(--code-ink);
  padding: 9px 14px;
  border-radius: var(--radius-sm);
  font-size: 12.5px;
  z-index: 100;
  box-shadow: var(--shadow-md);
  display: none;
}
.toast.show { display: block; }

.svg-chart { width: 100%; height: auto; display: block; }
.svg-axis-text { fill: var(--text-secondary); font-size: 11px; }
.svg-label-text { fill: var(--text-primary); font-size: 11.5px; font-weight: 500; }
.svg-grid-line { stroke: var(--grid-line); stroke-width: 1; }
.svg-bar { cursor: pointer; transition: opacity 0.12s; }
.svg-bar:hover { opacity: 0.85; }
"""


PORTAL_BODY = r"""
<div class="app-shell">
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-title"><span class="brand-dot"></span>AKO v4.0 KB Portal</div>
      <div class="brand-sub">单核定额 · L2M 契约硬锁 · agentic HBDK</div>
    </div>
    <nav class="nav-list" id="navList">
      <button class="nav-btn active" data-view="overview"><span>1. 总览看板</span><span class="nav-count" id="nc-overview">-</span></button>
      <button class="nav-btn" data-view="recipes"><span>2. 已验证配方库</span><span class="nav-count" id="nc-recipes">0</span></button>
      <button class="nav-btn" data-view="cards"><span>3. 寻优知识卡片</span><span class="nav-count" id="nc-cards">0</span></button>
      <button class="nav-btn" data-view="families"><span>4. 家族与模型指纹</span><span class="nav-count" id="nc-families">0</span></button>
      <button class="nav-btn" data-view="history"><span>5. 历史契约与溯源</span><span class="nav-count" id="nc-history">0</span></button>
      <button class="nav-btn" data-view="manage"><span>6. 管理工作台</span><span class="nav-count" id="nc-manage">0</span></button>
      <button class="nav-btn" data-view="compiler"><span>7. 编译器开关自省</span><span class="nav-count" id="nc-compiler">0</span></button>
    </nav>
    <div class="sidebar-foot" id="sidebarFoot"></div>
  </aside>

  <div class="main-col">
    <header class="topbar">
      <div class="search-wrap" id="searchWrap">
        <input type="text" id="globalSearch" class="search-input" placeholder="全局搜索配方、知识卡片、模型、DEV_B30_* / HBDK_* 开关、实验..." autocomplete="off" />
        <button type="button" class="search-clear" id="btnClearSearch" title="清空搜索 (Esc)">✕</button>
        <span class="search-kbd">/</span>
        <div class="search-dropdown" id="searchDropdown" role="listbox" aria-label="全局搜索结果"></div>
      </div>
      <div class="topbar-actions">
        <button class="btn" id="btnLiveCheck" title="通过同源 hviz fetch 检查 OE-bucket 最新 index.json">刷新/检查最新索引</button>
        <button class="btn" id="btnThemeToggle" title="切换浅色/深色主题">切换主题</button>
      </div>
    </header>

    <div class="search-bar-strip" id="searchBarStrip">
      <div class="search-hit-tabs" id="searchHitTabs"></div>
      <button class="btn btn-sm" id="btnClearSearchStrip">清空全局搜索</button>
    </div>

    <div class="live-banner" id="liveBanner">
      <span id="liveBannerText"></span>
      <button class="btn btn-sm" id="btnDismissLive">知道了</button>
    </div>

    <main class="content">
      <!-- 1. Overview -->
      <section class="view-section active" id="view-overview">
        <div class="page-head">
          <div>
            <h1>AKO 全局共享知识库总览</h1>
            <p id="overviewSubtitle"></p>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <button class="btn btn-sm" onclick="copyText(PORTAL_DATA.meta.hviz_latest_url || PORTAL_DATA.meta.hviz_portal_url,'已复制永久最新 hviz 链接')">复制永久最新链接</button>
            <button class="btn btn-sm" onclick="copyText(PORTAL_DATA.meta.oe_uri_base,'已复制 OE-bucket URI')">复制 DMP URI</button>
          </div>
        </div>
        <div class="kpi-grid" id="kpiGrid"></div>
        <div class="charts-2col">
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">已验收配方端到端延迟降幅（Baseline → Final）</h2>
                <div class="panel-sub">已验收 E0 (0-Byte Bit-Exact) / E1 (Near-Exact) 实板收益（点击柱条查看完整配方与内嵌源码）</div>
              </div>
              <button class="btn btn-sm" onclick="switchView('recipes')">查看配方表</button>
            </div>
            <div class="legend-row" id="legendRecipes"></div>
            <div id="chartRecipeGain"></div>
          </div>
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">知识卡片分布（结构家族 × 四类知识）</h2>
                <div class="panel-sub">点击任一家族或类别条块自动筛选知识卡片库</div>
              </div>
              <button class="btn btn-sm" onclick="switchView('cards')">进入卡片库</button>
            </div>
            <div class="legend-row" id="legendCards"></div>
            <div id="chartFamilyCards"></div>
          </div>
        </div>
        <div class="charts-2col">
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">瓶颈类型分布（Top Bottleneck Classes）</h2>
                <div class="panel-sub">按候选卡标注的硬件瓶颈聚合，辅助外层循环 triage 定向查卡</div>
              </div>
            </div>
            <div id="chartBottlenecks"></div>
          </div>
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">五端共享拓扑与实时同步状态</h2>
                <div class="panel-sub">Canonical Single Source of Truth 在 OE-bucket，五端镜像一致对齐</div>
              </div>
            </div>
            <div class="table-wrap" id="endpointsTable"></div>
          </div>
        </div>
      </section>

      <!-- 2. Recipes -->
      <section class="view-section" id="view-recipes">
        <div class="page-head">
          <div>
            <h1>已验证确定性配方库（Layer 1 · Recipe KB）</h1>
            <p>支持零 Agent 复现（Gate G1–G5 + Gate G3.5 6 层 MLIR 拓扑防呆）；内嵌完整 YAML / SH / JSON / bc_patch.py（无 hviz 452 拦截）。</p>
          </div>
          <div style="display:flex;gap:8px;align-items:center">
            <button class="btn btn-primary btn-sm" id="btnOpenDiff" disabled>并排对比选中配方 (0/2)</button>
            <button class="btn btn-sm" id="btnClearDiff">清空对比</button>
          </div>
        </div>
        <div class="filter-row">
          <select id="rfStatus">
            <option value="active" selected>活跃生产配方 (Active)</option>
            <option value="all">全部状态 (含归档/隔离)</option>
            <option value="superseded">已取代 (Superseded)</option>
            <option value="quarantined_test">测试隔离 (Quarantined)</option>
          </select>
          <select id="rfTier"><option value="">全部轨道 (E0/E1)</option><option value="e0">E0 (Bit-Exact)</option><option value="e0_pfir">E0_PFIR (Post-Fold)</option><option value="e1">E1 (Near-Exact)</option></select>
          <select id="rfHbdk"><option value="">全部 HBDK4 版本</option></select>
          <select id="rfTech">
            <option value="">全部优化手段</option>
            <option value="equiv">含 BC_EQUIV</option>
            <option value="hpc">含 HpcContext / NHWC</option>
            <option value="patch">含 bc_patch.py</option>
            <option value="env">含 explicit_env 编译器开关</option>
          </select>
          <select id="rfSort">
            <option value="gain">按降幅排序（高→低）</option>
            <option value="lat">按最终延迟排序（低→高）</option>
            <option value="ops">按算子数排序（高→低）</option>
            <option value="time">按导出时间排序（新→旧）</option>
          </select>
          <span class="panel-sub" id="rfCount" style="margin-left:auto"></span>
        </div>
        <div class="panel" id="recipeDiffPanel" style="display:none">
          <div class="panel-head">
            <h2 class="panel-title" id="recipeDiffTitle">配方并排对比</h2>
            <button class="btn btn-sm" onclick="document.getElementById('recipeDiffPanel').style.display='none'">收起对比</button>
          </div>
          <div class="table-wrap" id="recipeDiffBody"></div>
        </div>
        <div class="panel">
          <div class="table-wrap">
            <table class="data-table" id="recipesTable">
              <thead>
                <tr>
                  <th style="width:34px">对比</th>
                  <th>模型 / 轨道</th>
                  <th>状态 / 芯片</th>
                  <th>HBDK4 版本</th>
                  <th>Baseline → Final (μs)</th>
                  <th>收益 (Gain)</th>
                  <th>算子数</th>
                  <th>优化手段摘要</th>
                  <th>导出时间 (UTC)</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody id="recipesTbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- 3. Knowledge Cards -->
      <section class="view-section" id="view-cards">
        <div class="page-head">
          <div>
            <h1>寻优知识卡片库（Layer 2 · Knowledge Cards）</h1>
            <p>整合实板实验沉淀（staging_L2）与内置通用经验（seed_L2），涵盖正向候选卡、负例护栏、修复规则与接口缺口。</p>
          </div>
          <div style="display:flex;gap:6px">
            <button class="btn btn-sm btn-primary" id="btnCardModeGrid" onclick="setCardViewMode('grid')">卡片视图</button>
            <button class="btn btn-sm" id="btnCardModeTable" onclick="setCardViewMode('table')">表格视图</button>
          </div>
        </div>
        <div class="filter-row" id="cardFilterBar">
          <button class="pill-toggle active" data-kind="">全部类型</button>
          <button class="pill-toggle" data-kind="candidate_cards"><span class="chip-dot" style="background:var(--series-1)"></span>正向卡</button>
          <button class="pill-toggle" data-kind="negative_patterns"><span class="chip-dot" style="background:var(--series-2)"></span>负例护栏</button>
          <button class="pill-toggle" data-kind="repair_rules"><span class="chip-dot" style="background:var(--series-3)"></span>修复规则</button>
          <button class="pill-toggle" data-kind="interface_gaps"><span class="chip-dot" style="background:var(--series-4)"></span>接口缺口</button>
          <select id="cfOrigin">
            <option value="">全部来源池</option>
            <option value="staging_L2">staging_L2（实测沉淀）</option>
            <option value="seed_L2">seed_L2（内置种子）</option>
          </select>
          <select id="cfFamily"><option value="">全部结构家族</option></select>
          <select id="cfEvidence"><option value="">全部证据等级</option><option value="B">证据 B</option><option value="C">证据 C</option></select>
          <select id="cfTier"><option value="">全部数值分级</option><option value="bit_exact">bit_exact (E0)</option><option value="near_exact">near_exact (E1)</option><option value="unspecified">unspecified</option></select>
          <select id="cfScope">
            <option value="">全部范围 (含历史多核/L2M)</option>
            <option value="active">v4.0 单核/定额适用</option>
            <option value="excluded">v4.0 范围外 (多核/L2M锁定拦截)</option>
          </select>
          <select id="cfReview">
            <option value="">全部审阅标记</option>
            <option value="marked">仅已标记审阅</option>
            <option value="Promote">Promote</option>
            <option value="Keep">Keep</option>
            <option value="Needs-Verify">Needs-Verify</option>
            <option value="Deprecate">Deprecate</option>
          </select>
          <button class="btn btn-sm" id="btnResetCardFilters">重置筛选</button>
          <span class="panel-sub" id="cfCount" style="margin-left:auto"></span>
        </div>
        <div id="cardsContainer"></div>
      </section>

      <!-- 4. Families & Models -->
      <section class="view-section" id="view-families">
        <div class="page-head">
          <div>
            <h1>结构家族图谱与模型指纹注册表</h1>
            <p>按结构同源性组织 6 大模型家族与 18 个注册模型，直观识别「已有指纹但待封板配方」的高潜目标并模拟新模型路由。</p>
          </div>
        </div>
        <div class="fam-grid" id="familiesGrid"></div>

        <div class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">新模型交互式路由与知识检索模拟器</h2>
              <div class="panel-sub">输入模型名/算子特征或选定家族，实时预览同族配方 + 正向卡 + 负例护栏，并生成一键 CLI 命令</div>
            </div>
          </div>
          <div class="form-grid" style="margin-bottom:12px">
            <div class="field">
              <label>目标模型名或关键字（如 dt_3in1 / stage3 / warp）</label>
              <input type="text" id="simModel" placeholder="例如：1204T1_dt_3in1 或 new_bev_model" />
            </div>
            <div class="field">
              <label>目标结构家族</label>
              <select id="simFamily"><option value="">自动匹配</option></select>
            </div>
            <div class="field">
              <label>待优化 QAT `.bc` 路径（用于生成 CLI）</label>
              <input type="text" id="simBcPath" value="/path/to/new_model_qat.bc" />
            </div>
            <div class="field">
              <label>目标平台 / March</label>
              <select id="simPlatform">
                <option value="J6P|nash-p">J6P (nash-p)</option>
                <option value="J6H|nash-h">J6H (nash-h)</option>
                <option value="J6M|nash-m">J6M (nash-m)</option>
                <option value="S6P|nash-starry-p">S6P (nash-starry-p)</option>
              </select>
            </div>
          </div>
          <div id="simResults"></div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">注册模型结构指纹表（18 Models）</h2>
              <div class="panel-sub">覆盖度一览：绿色标记表示已有 ACCEPTED 确定性配方；黄色表示已建指纹但尚未封板导出配方</div>
            </div>
            <select id="mfRecipeFilter" style="background:var(--surface-2);border:1px solid var(--border);color:var(--text-primary);border-radius:6px;padding:5px 9px;font-size:12.5px">
              <option value="">全部模型</option>
              <option value="has_recipe">已有 ACCEPTED 配方</option>
              <option value="no_recipe">尚无封板配方（待排期）</option>
            </select>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>模型 ID</th>
                  <th>家族 / Group</th>
                  <th>平台</th>
                  <th>算子数</th>
                  <th>Topology SHA-256</th>
                  <th>关联实验</th>
                  <th>封板配方状态</th>
                  <th>备注</th>
                </tr>
              </thead>
              <tbody id="modelsTbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- 5. History & Provenance -->
      <section class="view-section" id="view-history">
        <div class="page-head">
          <div>
            <h1>项目交付契约历史、实验台账与来源审计</h1>
            <p>完整追溯每条配方与知识卡片的原始工作区、合并池与飞书/hviz 交付凭证。</p>
          </div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2 class="panel-title">项目部署契约与交付记录（PROJECT_DEPLOY_CONTRACTS）</h2>
            <span class="panel-sub" id="contractsSource"></span>
          </div>
          <div id="contractsList"></div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2 class="panel-title">知识卡片来源池合并审计（Provenance）</h2>
            <span class="panel-sub" id="provGenerated"></span>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr><th>来源池路径</th><th>类型</th><th>YAML 数</th><th>正向卡</th><th>负例</th><th>修复规则</th><th>接口缺口</th></tr>
              </thead>
              <tbody id="provTbody"></tbody>
            </table>
          </div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2 class="panel-title">关联实验工作区台账</h2>
            <div style="display:flex;gap:8px;align-items:center">
              <select id="efFamily" style="background:var(--surface-2);border:1px solid var(--border);color:var(--text-primary);border-radius:6px;padding:4px 8px;font-size:12px"><option value="">全部家族</option></select>
              <label style="font-size:12px;display:inline-flex;align-items:center;gap:4px"><input type="checkbox" id="efStagingOnly" /> 仅看含 kb_staging</label>
              <span class="panel-sub" id="efCount"></span>
            </div>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr><th>实验 ID</th><th>家族 / Group</th><th>最近修改</th><th>kb_staging</th><th>已挂接</th><th>路径</th></tr>
              </thead>
              <tbody id="expsTbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- 6. Management Workbench -->
      <section class="view-section" id="view-manage">
        <div class="page-head">
          <div>
            <h1>轻量管理工作台（零后端变更闭环）</h1>
            <p>hviz 为纯只读静态网关：本页将您的审阅标记与新建卡片起草汇总为可审计 JSON 变更单与一键 CLI 命令，下载后执行一条命令即可回写 OE-bucket 并自动重建门户。</p>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <button class="btn btn-primary" id="btnExportActions">导出变更单 JSON</button>
            <button class="btn" id="btnCopyActions">复制变更单 JSON</button>
            <button class="btn" id="btnClearActions">清空本地草稿</button>
          </div>
        </div>

        <div class="charts-2col">
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">新建知识卡片向导（YAML Drafter）</h2>
                <div class="panel-sub">填写表单实时生成规范 YAML，加入草稿队列或直接复制命令行写入共享库</div>
              </div>
            </div>
            <div class="form-grid">
              <div class="field">
                <label>卡片类型</label>
                <select id="dcKind">
                  <option value="candidate_cards">candidate_cards（正向候选卡）</option>
                  <option value="negative_patterns">negative_patterns（负例护栏）</option>
                  <option value="repair_rules">repair_rules（修复规则）</option>
                  <option value="interface_gaps">interface_gaps（接口缺口）</option>
                </select>
              </div>
              <div class="field">
                <label>卡片 ID（留空自动生成）</label>
                <input type="text" id="dcId" placeholder="例如：CAND-CARD-CUSTOM-01" />
              </div>
              <div class="field full">
                <label>标题（清晰概括手段/根因与实测收益）</label>
                <input type="text" id="dcTitle" placeholder="例如：HBDK_POST_DP_LG_COALESCE=1 on e2e_stage3 (-4.2%, bit-exact)" />
              </div>
              <div class="field">
                <label>结构家族（逗号分隔）</label>
                <input type="text" id="dcFamilies" value="dt_family, generic_bpu" />
              </div>
              <div class="field">
                <label>瓶颈类 / 阶段（bottleneck_class / stage）</label>
                <input type="text" id="dcBottleneck" placeholder="例如：memory_bound / warp_aae_bound / schedule" />
              </div>
              <div class="field">
                <label>证据等级 & 数值分级</label>
                <div style="display:flex;gap:6px">
                  <select id="dcEvidence" style="flex:1"><option value="B">B (同板多次复验)</option><option value="C" selected>C (单模型实板 A/B)</option></select>
                  <select id="dcTier" style="flex:1"><option value="bit_exact">bit_exact (E0)</option><option value="near_exact">near_exact (E1)</option><option value="unspecified">unspecified</option></select>
                </div>
              </div>
              <div class="field">
                <label>Payload / Hint Key（如 ENV=1 或 pass 名）</label>
                <input type="text" id="dcPayload" placeholder="例如：DEV_B30_DISABLE_WARP_SPLIT_AT_HW=0" />
              </div>
              <div class="field full">
                <label>实测效果 / 根因与护栏建议（observed_effect / guard_recommendation）</label>
                <textarea id="dcEffect" placeholder="写明模型、板卡 IP、主频、Baseline -> Cand (us, %)、noise 与 3-Seed 验证结论..."></textarea>
              </div>
            </div>
            <div style="display:flex;gap:8px;margin-top:12px;flex-wrap:wrap">
              <button class="btn btn-primary btn-sm" id="btnAddDraftCard">加入变更队列</button>
              <button class="btn btn-sm" id="btnCopyDraftYaml">复制 YAML</button>
              <button class="btn btn-sm" id="btnDownloadDraftYaml">下载 .yaml</button>
            </div>
            <pre class="code-block" id="draftYamlPreview"></pre>
          </div>

          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 class="panel-title">待应用审阅队列 & 草稿清单</h2>
                <div class="panel-sub">在任意配方或卡片详情抽屉中标记 Promote / Keep / Needs-Verify / Deprecate 都会汇总至此</div>
              </div>
            </div>
            <div id="reviewQueueList"></div>
            <h3 style="font-size:13px;margin:16px 0 6px">回写 OE-bucket 并自动重建 Portal 的一键命令</h3>
            <pre class="code-block" id="applyCliBox"></pre>
            <button class="btn btn-sm" onclick="copyText(document.getElementById('applyCliBox').textContent,'已复制回写命令')">复制回写命令</button>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <h2 class="panel-title">AKO v4.0 统一 CLI 与五端同步命令手册</h2>
          </div>
          <pre class="code-block" id="opsCliBox"></pre>
          <button class="btn btn-sm" onclick="copyText(document.getElementById('opsCliBox').textContent,'已复制运维命令')">复制全部运维命令</button>
        </div>
      </section>

      <!-- 7. Compiler Env & Capability Introspection -->
      <section class="view-section" id="view-compiler">
        <div class="page-head">
          <div>
            <h1>编译器开关可见性表与能力矩阵（agentic HBDK v0.3.1）</h1>
            <p>内嵌 HBDK4 编译器环境变量可见性表与结构化 CapabilityRegistry；明确标识单核 E0 Bit-Exact / E1 Near-Exact 可搜旋钮，以及 AKO v4.0 硬锁定排除的多核与 L2M 编译参数。</p>
          </div>
        </div>
        <div class="kpi-grid" id="compilerKpiGrid"></div>
        <div class="filter-row">
          <select id="envRoleFilter">
            <option value="">全部环境变量</option>
            <option value="e0_bit_exact">E0 Bit-Exact 可搜旋钮</option>
            <option value="e1_near_exact">E1 Near-Exact 可搜旋钮</option>
            <option value="excluded_scope">v4.0 范围外已锁定 (多核 / L2M)</option>
            <option value="quarantined">已隔离禁用 (Quarantined)</option>
            <option value="internal_or_diagnostic">内部 / 诊断开关</option>
          </select>
          <select id="envVisFilter">
            <option value="">全部可见性等级</option>
            <option value="public">public</option>
            <option value="internal">internal</option>
            <option value="for_internal_use">for_internal_use</option>
          </select>
          <span class="panel-sub" id="envCountLabel" style="margin-left:auto"></span>
        </div>
        <div class="panel">
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>环境变量名</th>
                  <th>AKO v4.0 角色状态</th>
                  <th>编译器可见性</th>
                  <th>关联 Capability / Pass</th>
                  <th>数值等级</th>
                  <th>功能说明与约束</th>
                </tr>
              </thead>
              <tbody id="compilerEnvTbody"></tbody>
            </table>
          </div>
        </div>
      </section>
    </main>
  </div>
</div>

<!-- Detail Drawer -->
<div class="drawer-backdrop" id="drawerBackdrop">
  <div class="drawer" role="dialog" aria-modal="true">
    <div class="drawer-head">
      <div>
        <h2 id="drawerTitle">详情</h2>
        <div class="panel-sub" id="drawerSub"></div>
      </div>
      <button class="btn btn-sm" id="btnCloseDrawer">关闭 (Esc)</button>
    </div>
    <div class="drawer-body" id="drawerBody"></div>
  </div>
</div>

<div class="viz-tooltip" id="vizTooltip"></div>
<div class="toast" id="toastBox"></div>
"""


PORTAL_JS = r"""
(function() {
  "use strict";

  const DATA = window.PORTAL_DATA || {};
  const STORAGE_KEY = "ako_kb_portal_workbench_v1";
  const THEME_KEY = "ako_kb_portal_theme";

  const KIND_META = {
    candidate_cards:   { label: "正向卡",   color: "var(--series-1)", icon: "▲" },
    negative_patterns: { label: "负例护栏", color: "var(--series-2)", icon: "✕" },
    repair_rules:      { label: "修复规则", color: "var(--series-3)", icon: "⚙" },
    interface_gaps:    { label: "接口缺口", color: "var(--series-4)", icon: "!" }
  };
  const FAMILY_COLORS = {
    dt_family:        "var(--series-1)",
    transformer_sdpa: "var(--series-2)",
    bev_warp:         "var(--series-3)",
    cnn_backbone:     "var(--series-4)",
    llm_transformer:  "var(--series-5)",
    generic_bpu:      "var(--series-6)"
  };
  const REVIEW_STATUSES = [
    { val: "",             label: "未标记",       dot: "" },
    { val: "Promote",      label: "Promote",      dot: "st-dot-good" },
    { val: "Keep",         label: "Keep",         dot: "st-dot-good" },
    { val: "Needs-Verify", label: "Needs-Verify", dot: "st-dot-warn" },
    { val: "Deprecate",    label: "Deprecate",    dot: "st-dot-crit" }
  ];

  let state = {
    view: "overview",
    q: "",
    cardViewMode: "grid",
    cardKind: "",
    diffSelected: [],
    workbench: loadWorkbench()
  };

  function loadWorkbench() {
    const base = { reviews: {}, draft_cards: [] };
    // Pre-seed from server-persisted review_ledger if present
    const ledger = DATA.review_ledger || {};
    for (const [k, v] of Object.entries(ledger)) {
      base.reviews[k] = { status: v.status || "", note: v.note || "", updated_at: v.updated_at_utc || "", persisted: true };
    }
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") {
          Object.assign(base.reviews, parsed.reviews || {});
          if (Array.isArray(parsed.draft_cards)) base.draft_cards = parsed.draft_cards;
        }
      }
    } catch (_) {}
    return base;
  }

  function saveWorkbench() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.workbench));
    } catch (_) {}
    updateManageBadge();
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeHttpUrl(u) {
    try {
      const parsed = new URL(String(u || "").trim(), window.location.href);
      if (parsed.protocol === "https:" || parsed.protocol === "http:") return parsed.href;
    } catch (_) {}
    return "";
  }

  const COPY_REGISTRY = new Map();
  function registerCopyPayload(key, txt) {
    COPY_REGISTRY.set(String(key), String(txt == null ? "" : txt));
    return String(key);
  }

  function fmtUs(v) {
    if (typeof v !== "number" || !isFinite(v)) return "-";
    return v >= 10000 ? (v / 1000).toFixed(2) + " ms (" + v.toFixed(1) + " μs)" : v.toFixed(1) + " μs";
  }

  function fmtUsShort(v) {
    if (typeof v !== "number" || !isFinite(v)) return "-";
    return v.toFixed(1);
  }

  function shortSha(s, n) {
    if (!s) return "-";
    const clean = String(s).replace(/^sha256:/, "");
    return clean.slice(0, n || 12);
  }

  window.copyText = function(txt, msg) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(() => showToast(msg || "已复制到剪贴板")).catch(() => fallbackCopy(txt, msg));
    } else {
      fallbackCopy(txt, msg);
    }
  };
  function fallbackCopy(txt, msg) {
    const ta = document.createElement("textarea");
    ta.value = txt;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); showToast(msg || "已复制到剪贴板"); } catch (_) { showToast("复制失败，请手动选中"); }
    document.body.removeChild(ta);
  }

  function downloadFile(filename, text, mime) {
    const blob = new Blob([text], { type: mime || "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = document.getElementById("toastBox");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2400);
  }

  /* Tooltip */
  const tipEl = document.getElementById("vizTooltip");
  function showTip(evt, htmlStr) {
    tipEl.innerHTML = htmlStr;
    tipEl.classList.add("show");
    moveTip(evt);
  }
  function moveTip(evt) {
    const pad = 14;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    const rect = tipEl.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
    tipEl.style.left = Math.max(8, x) + "px";
    tipEl.style.top = Math.max(8, y) + "px";
  }
  function hideTip() { tipEl.classList.remove("show"); }

  /* Theme */
  function initTheme() {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === "light" || saved === "dark") {
        document.documentElement.setAttribute("data-theme", saved);
      }
    } catch (_) {}
    document.getElementById("btnThemeToggle").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      const isDark = cur === "dark" || (!cur && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
      const next = isDark ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem(THEME_KEY, next); } catch (_) {}
      showToast("已切换至 " + (next === "dark" ? "深色" : "浅色") + " 主题");
    });
  }

  /* Navigation */
  window.switchView = function(view) {
    state.view = view;
    document.querySelectorAll(".nav-btn").forEach(b => b.classList.toggle("active", b.dataset.view === view));
    document.querySelectorAll(".view-section").forEach(s => s.classList.toggle("active", s.id === "view-" + view));
    if (view === "manage") renderManageView();
    if (state.q) {
      const q = state.q;
      updateSearchChrome({
        recipes: (DATA.recipes || []).filter(r => recipeQueryHit(r, q)).length,
        cards: (DATA.cards || []).filter(c => cardQueryHit(c, q)).length,
        models: (DATA.models || []).filter(m => modelQueryHit(m, q)).length,
        exps: (DATA.experiments || []).filter(e => expQueryHit(e, q)).length,
        envs: (((DATA.compiler_capabilities || {}).env_entries) || []).filter(ev => envQueryHit(ev, q)).length
      });
    }
  };

  function updateManageBadge() {
    const revCnt = Object.values(state.workbench.reviews || {}).filter(v => v && (v.status || v.note) && !v.persisted).length;
    const total = revCnt + (state.workbench.draft_cards || []).length;
    document.getElementById("nc-manage").textContent = String(total);
  }

  /* Sidebar & KPI Overview */
  function renderChrome() {
    const m = DATA.meta || {};
    const activeRecCnt = (DATA.recipes || []).filter(r => (r.status || "active") === "active").length;
    const envList = ((DATA.compiler_capabilities || {}).env_entries) || [];
    document.getElementById("nc-overview").textContent = "KPI";
    document.getElementById("nc-recipes").textContent = String(activeRecCnt);
    document.getElementById("nc-cards").textContent = String((DATA.cards || []).length);
    document.getElementById("nc-families").textContent = String((DATA.models || []).length);
    document.getElementById("nc-history").textContent = String((DATA.experiments || []).length);
    document.getElementById("nc-compiler").textContent = String(envList.length);
    updateManageBadge();

    document.getElementById("sidebarFoot").innerHTML = `
      <div class="meta-kv"><span>AKO 架构</span><span>v4.0 (单核·锁L2M)</span></div>
      <div class="meta-kv"><span>Portal 构建</span><span>${esc((m.built_at_utc || "").replace("T", " ").replace("Z", ""))}</span></div>
      <div class="meta-kv"><span>Recipe Index</span><span>${esc(shortSha(m.recipe_index_sha256, 10))}</span></div>
      <div class="meta-kv"><span>Cards Index</span><span>${esc(shortSha(m.cards_index_sha256, 10))}</span></div>
      ${m.hviz_legacy_cards_html_url ? `<a href="${esc(m.hviz_legacy_cards_html_url)}" target="_blank" rel="noopener">打开原版 Cards INDEX.html ↗</a>` : ""}
    `;
    document.getElementById("overviewSubtitle").textContent =
      `Canonical OE-bucket: ${m.oe_uri_base || ""} · 范围策略：排除多核方案 / L2M 编译参数硬锁基线契约 · 快照 ${m.built_at_utc || ""}`;
  }

  function recipeQueryHit(r, q) {
    if (!q) return true;
    const hay = [r.id, r.model_id, r.tier, r.status || "active", r.engine || "", r.champion_label, r.hbdk4_version, r.chip, r.march, r.topology_sha256,
      JSON.stringify(r.explicit_env || {}), JSON.stringify(r.equiv_active_passes || {}),
      (r.hpc_region_prefixes || []).join(" "), (r.shared_nhwc_rules || []).join(" ")].join(" ").toLowerCase();
    return hay.includes(q);
  }

  function cardQueryHit(c, q) {
    if (!q) return true;
    const hay = [c.id, c.title, c.hint_key, c.bottleneck_class, c.v4_scope_status || "", c.observed_effect, c.root_cause,
      c.guard_recommendation, c.effective_repair, JSON.stringify(c.payload || {}), JSON.stringify(c.guard_rule || {}),
      (c.families || []).join(" "), (c.tags || []).join(" "), (c.model_groups || []).join(" ")].join(" ").toLowerCase();
    return hay.includes(q);
  }

  function envQueryHit(ev, q) {
    if (!q) return true;
    const hay = [ev.env, ev.visibility, ev.v4_role, ev.hint_key, ev.numerical_tier, (ev.compiler_passes || []).join(" "), ev.summary].join(" ").toLowerCase();
    return hay.includes(q);
  }

  function modelQueryHit(m, q) {
    if (!q) return true;
    const hay = [m.model_id, m.family, m.group, m.notes, (m.aliases || []).join(" "), m.topology_sha256].join(" ").toLowerCase();
    return hay.includes(q);
  }

  function expQueryHit(e, q) {
    if (!q) return true;
    const hay = [e.id, e.family, e.group, e.path].join(" ").toLowerCase();
    return hay.includes(q);
  }

  function renderOverview() {
    const q = state.q;
    const allMatchingRecipes = (DATA.recipes || []).filter(r => recipeQueryHit(r, q));
    const recipes = allMatchingRecipes.filter(r => (r.status || "active") === "active");
    const archivedCnt = allMatchingRecipes.length - recipes.length;
    const cards = (DATA.cards || []).filter(c => cardQueryHit(c, q));
    const models = (DATA.models || []).filter(m => modelQueryHit(m, q));
    const exps = (DATA.experiments || []).filter(e => expQueryHit(e, q));
    const e0Cnt = recipes.filter(r => r.tier === "e0" || r.tier === "e0_pfir").length;
    const e1Cnt = recipes.filter(r => r.tier === "e1").length;

    const gains = recipes.map(r => r.gain_pct).filter(x => typeof x === "number");
    const bestGain = gains.length ? Math.min(...gains) : null;
    const avgGain = gains.length ? gains.reduce((a, b) => a + b, 0) / gains.length : null;
    const bestRec = recipes.find(r => r.gain_pct === bestGain);

    const stagingCnt = cards.filter(c => c.origin === "staging_L2").length;
    const seedCnt = cards.filter(c => c.origin === "seed_L2").length;
    const coveredModels = models.filter(m => (m.recipes || []).length > 0).length;

    const kpis = [
      {
        label: "活跃生产配方（Layer 1 Active）",
        val: String(recipes.length),
        sub: `E0: ${e0Cnt} · E1: ${e1Cnt}${archivedCnt > 0 ? ` · 已归档/隔离: ${archivedCnt}` : ""}`
      },
      {
        label: "最佳实板延迟降幅",
        val: bestGain != null ? `${bestGain.toFixed(2)}%` : "-",
        sub: bestRec ? `${bestRec.model_id} · 平均 ${avgGain.toFixed(2)}%` : "暂无数据"
      },
      {
        label: "L2 寻优知识卡片（Layer 2）",
        val: String(cards.length),
        sub: `实测沉淀 staging_L2: ${stagingCnt} · 种子 seed_L2: ${seedCnt}`
      },
      {
        label: "注册模型结构指纹",
        val: String(models.length),
        sub: `已封板配方 ${coveredModels}/${models.length} · 6 大结构家族`
      },
      {
        label: "溯源实验与交付契约",
        val: String(exps.length),
        sub: `含 kb_staging: ${exps.filter(e => e.has_kb_staging).length} · 契约段 ${(DATA.contracts && DATA.contracts.sections || []).length}`
      }
    ];
    document.getElementById("kpiGrid").innerHTML = kpis.map(k => `
      <div class="kpi-card">
        <div class="kpi-label">${esc(k.label)}</div>
        <div class="kpi-val">${esc(k.val)}</div>
        <div class="kpi-sub">${esc(k.sub)}</div>
      </div>
    `).join("");

    renderRecipeGainChart(recipes);
    renderFamilyCardsChart(DATA.families || [], cards);
    renderBottleneckChart(cards);
    renderEndpointsTable();
  }

  function renderRecipeGainChart(recipes) {
    const hasE1 = recipes.some(r => r.tier === "e1");
    document.getElementById("legendRecipes").innerHTML = hasE1
      ? `<span class="legend-item"><span class="legend-swatch" style="background:var(--series-1)"></span>E0 (0-Byte Bit-Exact 延迟降幅 %)</span>
         <span class="legend-item"><span class="legend-swatch" style="background:var(--series-2)"></span>E1 (Near-Exact 延迟降幅 %)</span>`
      : "";
    const box = document.getElementById("chartRecipeGain");
    if (!recipes.length) { box.innerHTML = "<div class='panel-sub'>暂无配方数据</div>"; return; }

    const rowH = 38;
    const padL = 258, padR = 86, padT = 14, padB = 26;
    const W = 700;
    const H = padT + recipes.length * rowH + padB;
    const maxAbs = Math.max(25, ...recipes.map(r => Math.abs(r.gain_pct || 0)));
    const scaleMax = Math.ceil(maxAbs / 5) * 5;
    const plotW = W - padL - padR;

    const ticks = [0, 0.25, 0.5, 0.75, 1].map(f => f * scaleMax);
    let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="已验收配方延迟降幅柱状图">`;
    for (const t of ticks) {
      const x = padL + (t / scaleMax) * plotW;
      svg += `<line class="svg-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}"/>`;
      svg += `<text class="svg-axis-text" x="${x.toFixed(1)}" y="${H - 8}" text-anchor="middle">${t === 0 ? "0%" : "-" + t.toFixed(0) + "%"}</text>`;
    }
    recipes.forEach((r, idx) => {
      const y = padT + idx * rowH + 8;
      const absG = Math.abs(r.gain_pct || 0);
      const bw = Math.max(4, (absG / scaleMax) * plotW);
      const fill = r.tier === "e1" ? "var(--series-2)" : "var(--series-1)";
      const baseLbl = r.model_id.length > 26 ? r.model_id.slice(0, 25) + "…" : r.model_id;
      const label = hasE1 ? `${baseLbl} [${r.tier.toUpperCase()}]` : baseLbl;
      const barH = 22;
      svg += `<text class="svg-label-text" x="${padL - 10}" y="${y + 15}" text-anchor="end">${esc(label)}</text>`;
      svg += `<path class="svg-bar" data-rid="${esc(r.id)}" fill="${fill}" d="M${padL},${y} h${Math.max(0, bw - 4)} a4,4 0 0 1 4,4 v${barH - 8} a4,4 0 0 1 -4,4 h-${Math.max(0, bw - 4)} z"/>`;
      svg += `<text class="svg-label-text" x="${(padL + bw + 8).toFixed(1)}" y="${y + 15}">${(r.gain_pct || 0).toFixed(2)}%</text>`;
    });
    svg += `</svg>`;
    box.innerHTML = svg;

    box.querySelectorAll(".svg-bar").forEach(el => {
      const rec = recipes.find(x => x.id === el.dataset.rid);
      el.addEventListener("mouseenter", e => {
        if (!rec) return;
        const accLine = rec.tier === "e1"
          ? `<br>精度门禁: <b>min_cos=${typeof rec.min_cos === "number" ? rec.min_cos.toFixed(6) : "-"}</b>`
          : `<br>精度门禁: <b>0-Byte Bit-Exact</b>`;
        showTip(e, `<b>${esc(rec.model_id)} (${esc(rec.tier.toUpperCase())})</b><br>Baseline: ${fmtUs(rec.baseline_median_us)}<br>Final: ${fmtUs(rec.final_median_us)}<br>Gain: <b>${(rec.gain_pct || 0).toFixed(2)}%</b>${accLine}<br>HBDK4: ${esc(rec.hbdk4_version)}`);
      });
      el.addEventListener("mousemove", moveTip);
      el.addEventListener("mouseleave", hideTip);
      el.addEventListener("click", () => { if (rec) openRecipeDrawer(rec.id); });
    });
  }

  function renderFamilyCardsChart(families, cards) {
    const kinds = ["candidate_cards", "negative_patterns", "repair_rules", "interface_gaps"];
    document.getElementById("legendCards").innerHTML = kinds.map(k =>
      `<span class="legend-item"><span class="legend-swatch" style="background:${KIND_META[k].color}"></span>${KIND_META[k].label}</span>`
    ).join("");

    const box = document.getElementById("chartFamilyCards");
    if (!families.length || !cards.length) {
      box.innerHTML = "<div class='panel-sub'>未检测到 knowledge_cards/ 层数据（仅展示 Layer 1 配方库）</div>";
      return;
    }

    const rows = families.map(f => {
      const byK = {};
      let total = 0;
      for (const k of kinds) {
        const cnt = cards.filter(c => c.kind === k && (c.families || []).includes(f.key)).length;
        byK[k] = cnt;
        total += cnt;
      }
      return { key: f.key, total, byK };
    }).sort((a, b) => b.total - a.total);

    const rowH = 38;
    const padL = 148, padR = 52, padT = 14, padB = 26;
    const W = 680;
    const H = padT + rows.length * rowH + padB;
    const maxTot = Math.max(10, ...rows.map(r => r.total));
    const scaleMax = Math.ceil(maxTot / 20) * 20;
    const plotW = W - padL - padR;

    let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="各结构家族知识卡片堆叠条图">`;
    for (const f of [0, 0.25, 0.5, 0.75, 1]) {
      const v = Math.round(f * scaleMax);
      const x = padL + f * plotW;
      svg += `<line class="svg-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}"/>`;
      svg += `<text class="svg-axis-text" x="${x.toFixed(1)}" y="${H - 8}" text-anchor="middle">${v}</text>`;
    }

    rows.forEach((r, idx) => {
      const y = padT + idx * rowH + 8;
      const barH = 20;
      svg += `<text class="svg-label-text" x="${padL - 10}" y="${y + 14}" text-anchor="end">${esc(r.key)}</text>`;
      let curX = padL;
      const nonZeroKinds = kinds.filter(k => r.byK[k] > 0);
      nonZeroKinds.forEach((k, sIdx) => {
        const cnt = r.byK[k];
        const rawW = (cnt / scaleMax) * plotW;
        const gap = sIdx < nonZeroKinds.length - 1 ? 2 : 0; // dataviz 2px surface gap between stacked segments
        const segW = Math.max(3, rawW - gap);
        const isLast = sIdx === nonZeroKinds.length - 1;
        if (isLast && segW >= 4) {
          svg += `<path class="svg-bar" data-fam="${esc(r.key)}" data-kind="${esc(k)}" data-cnt="${cnt}" fill="${KIND_META[k].color}" d="M${curX.toFixed(1)},${y} h${(segW - 4).toFixed(1)} a4,4 0 0 1 4,4 v${barH - 8} a4,4 0 0 1 -4,4 h-${(segW - 4).toFixed(1)} z"/>`;
        } else {
          svg += `<rect class="svg-bar" data-fam="${esc(r.key)}" data-kind="${esc(k)}" data-cnt="${cnt}" x="${curX.toFixed(1)}" y="${y}" width="${segW.toFixed(1)}" height="${barH}" fill="${KIND_META[k].color}"/>`;
        }
        curX += rawW;
      });
      svg += `<text class="svg-label-text" x="${(curX + 7).toFixed(1)}" y="${y + 14}">${r.total}</text>`;
    });
    svg += `</svg>`;
    box.innerHTML = svg;

    box.querySelectorAll(".svg-bar").forEach(el => {
      el.addEventListener("mouseenter", e => {
        const fam = el.dataset.fam, k = el.dataset.kind, cnt = el.dataset.cnt;
        showTip(e, `<b>${esc(fam)}</b> · ${KIND_META[k].label}<br>卡片数：<b>${cnt}</b>（点击直达筛选）`);
      });
      el.addEventListener("mousemove", moveTip);
      el.addEventListener("mouseleave", hideTip);
      el.addEventListener("click", () => {
        jumpToCardsFilter({ family: el.dataset.fam, kind: el.dataset.kind });
      });
    });
  }

  function renderBottleneckChart(cards) {
    const box = document.getElementById("chartBottlenecks");
    const counts = {};
    for (const c of cards) {
      const b = (c.bottleneck_class || "").trim();
      if (!b || b === "None") continue;
      counts[b] = (counts[b] || 0) + 1;
    }
    const items = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 8);
    if (!items.length) { box.innerHTML = "<div class='panel-sub'>暂无瓶颈标签统计</div>"; return; }
    const rowH = 32, padL = 210, padR = 46, padT = 8, padB = 22, W = 640;
    const H = padT + items.length * rowH + padB;
    const maxV = Math.max(5, items[0][1]);
    const plotW = W - padL - padR;

    let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="瓶颈类型分布条图">`;
    for (const f of [0, 0.5, 1]) {
      const x = padL + f * plotW;
      svg += `<line class="svg-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}"/>`;
      svg += `<text class="svg-axis-text" x="${x.toFixed(1)}" y="${H - 6}" text-anchor="middle">${Math.round(f * maxV)}</text>`;
    }
    items.forEach(([b, cnt], idx) => {
      const y = padT + idx * rowH + 6;
      const bw = Math.max(4, (cnt / maxV) * plotW);
      const lbl = b.length > 29 ? b.slice(0, 28) + "…" : b;
      svg += `<text class="svg-label-text" x="${padL - 8}" y="${y + 13}" text-anchor="end">${esc(lbl)}</text>`;
      svg += `<path class="svg-bar" data-bn="${esc(b)}" fill="var(--series-1)" d="M${padL},${y} h${Math.max(0, bw - 4)} a4,4 0 0 1 4,4 v10 a4,4 0 0 1 -4,4 h-${Math.max(0, bw - 4)} z"/>`;
      svg += `<text class="svg-label-text" x="${(padL + bw + 7).toFixed(1)}" y="${y + 13}">${cnt}</text>`;
    });
    svg += `</svg>`;
    box.innerHTML = svg;

    box.querySelectorAll(".svg-bar").forEach(el => {
      el.addEventListener("mouseenter", e => showTip(e, `瓶颈类：<b>${esc(el.dataset.bn)}</b>（点击按此关键字检索卡片）`));
      el.addEventListener("mousemove", moveTip);
      el.addEventListener("mouseleave", hideTip);
      el.addEventListener("click", () => {
        document.getElementById("globalSearch").value = el.dataset.bn;
        state.q = el.dataset.bn.toLowerCase();
        renderAllFiltered();
        switchView("cards");
      });
    });
  }

  function renderEndpointsTable() {
    const eps = (DATA.meta && DATA.meta.endpoints) || [];
    document.getElementById("endpointsTable").innerHTML = `
      <table class="data-table">
        <thead><tr><th>端点</th><th>解析路径</th><th>同步模式</th></tr></thead>
        <tbody>
          ${eps.map(e => `<tr><td><b>${esc(e.name)}</b></td><td class="mono" style="font-size:11.5px">${esc(e.path)}</td><td>${esc(e.mode)}</td></tr>`).join("")}
        </tbody>
      </table>
    `;
  }

  /* 2. Recipes View */
  function initRecipeFilters() {
    const sel = document.getElementById("rfHbdk");
    const versions = Array.from(new Set((DATA.recipes || []).map(r => r.hbdk4_version).filter(Boolean))).sort();
    versions.forEach(v => {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v.length > 26 ? v.slice(0, 26) + "…" : v;
      sel.appendChild(opt);
    });
    ["rfStatus", "rfTier", "rfHbdk", "rfTech", "rfSort"].forEach(id =>
      document.getElementById(id).addEventListener("change", renderRecipesTable)
    );
    document.getElementById("btnOpenDiff").addEventListener("click", renderRecipeDiff);
    document.getElementById("btnClearDiff").addEventListener("click", () => {
      state.diffSelected = [];
      document.getElementById("recipeDiffPanel").style.display = "none";
      renderRecipesTable();
    });
  }

  function recipeStatusBadge(r) {
    const st = r.status || "active";
    if (st === "superseded") {
      return `<span class="st-badge" title="${esc(r.superseded_by ? '已被更优配方取代: ' + r.superseded_by : '已取代')}"><span class="chip-dot st-dot-warn"></span>⚠ SUPERSEDED</span>`;
    }
    if (st === "quarantined_test") {
      return `<span class="st-badge" title="${esc(r.quarantine_reason || '测试数据隔离')}"><span class="chip-dot st-dot-crit"></span>✕ QUARANTINED</span>`;
    }
    return `<span class="st-badge"><span class="chip-dot st-dot-good"></span>✓ ${esc(r.acceptance_status || "ACCEPTED")}</span>`;
  }

  function recipeMatches(r) {
    const statusF = document.getElementById("rfStatus").value;
    const tier = document.getElementById("rfTier").value;
    const hbdk = document.getElementById("rfHbdk").value;
    const tech = document.getElementById("rfTech").value;
    const rStatus = r.status || "active";
    if (statusF && statusF !== "all" && rStatus !== statusF) return false;
    if (tier && r.tier !== tier) return false;
    if (hbdk && r.hbdk4_version !== hbdk) return false;
    const hasEquiv = Object.values(r.equiv_active_passes || {}).some(Boolean);
    const hasHpc = (r.hpc_region_prefixes || []).length > 0 || (r.shared_nhwc_rules || []).length > 0;
    const hasEnv = Object.keys(r.explicit_env || {}).length > 0;
    if (tech === "equiv" && !hasEquiv) return false;
    if (tech === "hpc" && !hasHpc) return false;
    if (tech === "patch" && !r.has_bc_patch) return false;
    if (tech === "env" && !hasEnv) return false;
    if (state.q && !recipeQueryHit(r, state.q)) return false;
    return true;
  }

  function renderRecipesTable() {
    const sortBy = document.getElementById("rfSort").value;
    const list = (DATA.recipes || []).filter(recipeMatches).slice();
    list.sort((a, b) => {
      if (sortBy === "gain") return (a.gain_pct || 0) - (b.gain_pct || 0);
      if (sortBy === "lat") return (a.final_median_us || 1e12) - (b.final_median_us || 1e12);
      if (sortBy === "ops") return ((b.signature && b.signature.op_count) || 0) - ((a.signature && a.signature.op_count) || 0);
      return String(b.exported_at_utc || "").localeCompare(String(a.exported_at_utc || ""));
    });

    document.getElementById("rfCount").textContent = `显示 ${list.length} / ${(DATA.recipes || []).length} 个配方`;
    const btnDiff = document.getElementById("btnOpenDiff");
    btnDiff.textContent = `并排对比选中配方 (${state.diffSelected.length}/2)`;
    btnDiff.disabled = state.diffSelected.length !== 2;

    const tbody = document.getElementById("recipesTbody");
    if (!list.length) {
      tbody.innerHTML = `<tr><td colspan="10" class="panel-sub" style="text-align:center;padding:24px">无匹配配方</td></tr>`;
      return;
    }
    tbody.innerHTML = list.map(r => {
      const checked = state.diffSelected.includes(r.id) ? "checked" : "";
      const badges = [];
      const eqPasses = Object.entries(r.equiv_active_passes || {}).filter(([, v]) => v).map(([k]) => k.replace(/^enable_/, ""));
      if (eqPasses.length) badges.push(`<span class="chip">EQUIV:${esc(eqPasses.length)}</span>`);
      if ((r.hpc_region_prefixes || []).length || (r.shared_nhwc_rules || []).length) {
        badges.push(`<span class="chip">HPC:${(r.hpc_region_prefixes || []).length}r/${(r.shared_nhwc_rules || []).length}n</span>`);
      }
      if (r.has_bc_patch) badges.push(`<span class="chip">bc_patch</span>`);
      const envCnt = Object.keys(r.explicit_env || {}).length;
      if (envCnt) badges.push(`<span class="chip">ENV:${envCnt}</span>`);
      const lg = (r.compile_opts || {}).max_layer_group_size;
      if (lg) badges.push(`<span class="chip">lg=${esc(lg)}</span>`);

      if (r.engine && r.engine !== "python_hbdk4") badges.push(`<span class="chip">${esc(r.engine)}</span>`);
      const rev = state.workbench.reviews[r.id];
      const revHtml = rev && rev.status ? `<span class="st-badge"><span class="chip-dot st-dot-warn"></span>${esc(rev.status)}</span>` : "";

      return `
        <tr data-rid="${esc(r.id)}">
          <td onclick="event.stopPropagation()"><input type="checkbox" class="diff-chk" data-rid="${esc(r.id)}" ${checked} /></td>
          <td><b>${esc(r.model_id)}</b><div style="margin-top:3px;display:flex;gap:5px;flex-wrap:wrap"><span class="chip"><span class="chip-dot" style="background:${r.tier === 'e1' ? 'var(--series-2)' : 'var(--series-1)'}"></span>${esc(r.tier.toUpperCase())}</span>${r.tier === 'e1' && typeof r.min_cos === 'number' ? `<span class="chip">cos ${r.min_cos.toFixed(4)}</span>` : ''}${revHtml}</div></td>
          <td>${recipeStatusBadge(r)}<div class="panel-sub">${esc(r.chip)} · ${esc(r.march)}${r.superseded_by ? ` · by ${esc(r.superseded_by)}` : ""}</div></td>
          <td class="mono" style="font-size:11.5px;max-width:170px;word-break:break-all">${esc(r.hbdk4_version)}</td>
          <td class="mono">${fmtUsShort(r.baseline_median_us)} → <b>${fmtUsShort(r.final_median_us)}</b></td>
          <td><b>${typeof r.gain_pct === "number" ? r.gain_pct.toFixed(2) + "%" : "-"}</b><div class="panel-sub">${typeof r.delta_us === "number" ? r.delta_us.toFixed(1) + " μs" : ""}</div></td>
          <td class="mono">${(r.signature && r.signature.op_count) || "-"}</td>
          <td><div style="display:flex;gap:4px;flex-wrap:wrap">${badges.join("") || "-"}</div></td>
          <td class="mono" style="font-size:11.5px">${esc((r.exported_at_utc || "").replace("T", " ").replace("Z", ""))}</td>
          <td data-stop-prop="1"><button type="button" class="btn btn-sm" data-open-recipe="${esc(r.id)}">详情 / 源码</button></td>
        </tr>
      `;
    }).join("");

    tbody.querySelectorAll("tr[data-rid]").forEach(tr =>
      tr.addEventListener("click", e => {
        if (e.target && e.target.closest && e.target.closest("[data-stop-prop]")) return;
        openRecipeDrawer(tr.dataset.rid);
      })
    );
    tbody.querySelectorAll(".diff-chk").forEach(chk => {
      chk.addEventListener("change", () => {
        const id = chk.dataset.rid;
        if (chk.checked) {
          if (state.diffSelected.length >= 2) {
            state.diffSelected.shift();
          }
          if (!state.diffSelected.includes(id)) state.diffSelected.push(id);
        } else {
          state.diffSelected = state.diffSelected.filter(x => x !== id);
        }
        renderRecipesTable();
      });
    });
  }

  function renderRecipeDiff() {
    if (state.diffSelected.length !== 2) return;
    const a = (DATA.recipes || []).find(r => r.id === state.diffSelected[0]);
    const b = (DATA.recipes || []).find(r => r.id === state.diffSelected[1]);
    if (!a || !b) return;
    document.getElementById("recipeDiffTitle").textContent = `并排对比：${a.id}  vs  ${b.id}`;

    const rows = [
      ["HBDK4 版本", a.hbdk4_version, b.hbdk4_version],
      ["芯片 / March", `${a.chip} / ${a.march}`, `${b.chip} / ${b.march}`],
      ["Baseline → Final (μs)", `${fmtUsShort(a.baseline_median_us)} → ${fmtUsShort(a.final_median_us)}`, `${fmtUsShort(b.baseline_median_us)} → ${fmtUsShort(b.final_median_us)}`],
      ["收益 Gain (%)", `${a.gain_pct}%`, `${b.gain_pct}%`],
      ["算子数 (op_count)", String((a.signature || {}).op_count || "-"), String((b.signature || {}).op_count || "-")],
      ["Topology SHA-256", shortSha(a.topology_sha256, 16), shortSha(b.topology_sha256, 16)],
      ["BC_EQUIV 开关", JSON.stringify(a.equiv_active_passes || {}), JSON.stringify(b.equiv_active_passes || {})],
      ["HPC Regions / NHWC", `${(a.hpc_region_prefixes || []).length} regions / ${(a.shared_nhwc_rules || []).length} NHWC`, `${(b.hpc_region_prefixes || []).length} regions / ${(b.shared_nhwc_rules || []).length} NHWC`],
      ["bc_patch.py", a.has_bc_patch ? "YES" : "NO", b.has_bc_patch ? "YES" : "NO"]
    ];
    const allOptKeys = Array.from(new Set([...Object.keys(a.compile_opts || {}), ...Object.keys(b.compile_opts || {})])).sort();
    for (const k of allOptKeys) {
      if (k === "note") continue;
      rows.push([`compile_opts.${k}`, JSON.stringify((a.compile_opts || {})[k]), JSON.stringify((b.compile_opts || {})[k])]);
    }
    document.getElementById("recipeDiffBody").innerHTML = `
      <table class="data-table diff-table">
        <thead><tr><th style="width:220px">对比维度</th><th>${esc(a.id)}</th><th>${esc(b.id)}</th></tr></thead>
        <tbody>
          ${rows.map(([k, va, vb]) => {
            const diff = va !== vb;
            return `<tr class="${diff ? "diff-changed" : ""}"><td><b>${esc(k)}</b>${diff ? " <span class='chip'>DIFF</span>" : ""}</td><td class="mono">${esc(va)}</td><td class="mono">${esc(vb)}</td></tr>`;
          }).join("")}
        </tbody>
      </table>
    `;
    document.getElementById("recipeDiffPanel").style.display = "block";
    document.getElementById("recipeDiffPanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  /* 3. Knowledge Cards View */
  function initCardFilters() {
    const fSel = document.getElementById("cfFamily");
    (DATA.families || []).forEach(f => {
      const opt = document.createElement("option");
      opt.value = f.key;
      opt.textContent = f.key;
      fSel.appendChild(opt);
    });
    document.querySelectorAll("#cardFilterBar .pill-toggle").forEach(btn => {
      btn.addEventListener("click", () => {
        state.cardKind = btn.dataset.kind || "";
        document.querySelectorAll("#cardFilterBar .pill-toggle").forEach(b => b.classList.toggle("active", b === btn));
        renderCardsView();
      });
    });
    ["cfOrigin", "cfFamily", "cfEvidence", "cfTier", "cfScope", "cfReview"].forEach(id =>
      document.getElementById(id).addEventListener("change", renderCardsView)
    );
    document.getElementById("btnResetCardFilters").addEventListener("click", () => {
      state.cardKind = "";
      document.querySelectorAll("#cardFilterBar .pill-toggle").forEach(b => b.classList.toggle("active", (b.dataset.kind || "") === ""));
      ["cfOrigin", "cfFamily", "cfEvidence", "cfTier", "cfScope", "cfReview"].forEach(id => { document.getElementById(id).value = ""; });
      document.getElementById("globalSearch").value = "";
      state.q = "";
      renderAllFiltered();
    });
  }

  function cardScopeBadge(c) {
    const sc = c.v4_scope_status || "active";
    if (sc === "excluded_multicore") {
      return `<span class="st-badge" title="AKO v4.0 锁定基线核数，不执行多核搜索"><span class="chip-dot st-dot-warn"></span>⊘ v4.0 范围外: 多核锁定</span>`;
    }
    if (sc === "excluded_l2m_search") {
      return `<span class="st-badge" title="AKO v4.0 将 L2M 编译参数移出搜索空间并硬锁基线契约"><span class="chip-dot st-dot-warn"></span>⊘ v4.0 范围外: L2M锁定</span>`;
    }
    return "";
  }

  window.setCardViewMode = function(mode) {
    state.cardViewMode = mode;
    document.getElementById("btnCardModeGrid").classList.toggle("btn-primary", mode === "grid");
    document.getElementById("btnCardModeTable").classList.toggle("btn-primary", mode === "table");
    renderCardsView();
  };

  window.jumpToCardsFilter = function(opts) {
    if (opts.kind !== undefined) {
      state.cardKind = opts.kind;
      document.querySelectorAll("#cardFilterBar .pill-toggle").forEach(b =>
        b.classList.toggle("active", (b.dataset.kind || "") === state.cardKind)
      );
    }
    if (opts.family !== undefined) {
      document.getElementById("cfFamily").value = opts.family;
    }
    if (opts.origin !== undefined) {
      document.getElementById("cfOrigin").value = opts.origin;
    }
    renderCardsView();
    switchView("cards");
  };

  function cardMatches(c) {
    if (state.cardKind && c.kind !== state.cardKind) return false;
    const orig = document.getElementById("cfOrigin").value;
    const fam = document.getElementById("cfFamily").value;
    const ev = document.getElementById("cfEvidence").value;
    const tier = document.getElementById("cfTier").value;
    const scopeF = document.getElementById("cfScope").value;
    const revF = document.getElementById("cfReview").value;
    if (orig && c.origin !== orig) return false;
    if (fam && !(c.families || []).includes(fam)) return false;
    if (ev && c.evidence_level !== ev) return false;
    if (tier && c.numerical_tier !== tier) return false;
    const sc = c.v4_scope_status || "active";
    if (scopeF === "active" && sc !== "active") return false;
    if (scopeF === "excluded" && sc === "active") return false;
    const rv = state.workbench.reviews[c.id];
    if (revF === "marked" && !(rv && (rv.status || rv.note))) return false;
    if (revF && revF !== "marked" && !(rv && rv.status === revF)) return false;
    if (state.q && !cardQueryHit(c, state.q)) return false;
    return true;
  }

  function cardSummaryText(c) {
    return c.observed_effect || c.guard_recommendation || c.effective_repair || c.root_cause || c.error_signature || "";
  }

  function renderCardsView() {
    const list = (DATA.cards || []).filter(cardMatches);
    // Prioritize staging_L2 first, then newest
    list.sort((a, b) => {
      if (a.origin !== b.origin) return a.origin === "staging_L2" ? -1 : 1;
      return String(b.created_at || "").localeCompare(String(a.created_at || ""));
    });
    document.getElementById("cfCount").textContent = `显示 ${list.length} / ${(DATA.cards || []).length} 张卡片`;
    const box = document.getElementById("cardsContainer");
    if (!list.length) {
      box.innerHTML = `<div class="panel panel-sub" style="text-align:center;padding:28px">无匹配知识卡片，尝试调整筛选条件或清空搜索</div>`;
      return;
    }

    if (state.cardViewMode === "table") {
      box.innerHTML = `
        <div class="panel"><div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>类型</th><th>来源</th><th>标题 / ID</th><th>结构家族</th><th>瓶颈 / 阶段</th><th>证据 / 数值</th><th>审阅</th></tr></thead>
            <tbody>
              ${list.map(c => {
                const km = KIND_META[c.kind] || KIND_META.candidate_cards;
                const rv = state.workbench.reviews[c.id];
                return `<tr data-open-card="${esc(c.id)}">
                  <td><span class="chip"><span class="chip-dot" style="background:${km.color}"></span>${km.icon} ${km.label}</span></td>
                  <td><span class="chip">${esc(c.origin)}</span></td>
                  <td><b>${esc(c.title)}</b><div class="mono panel-sub">${esc(c.id)}</div>${cardScopeBadge(c)}</td>
                  <td>${(c.families || []).filter(f => f !== "generic_bpu").slice(0, 2).map(f => `<span class="chip">${esc(f)}</span>`).join(" ") || "<span class='chip'>generic_bpu</span>"}</td>
                  <td>${esc(c.bottleneck_class || c.scope || "-")}</td>
                  <td>${esc([c.evidence_level, c.numerical_tier].filter(Boolean).join(" / ") || "-")}</td>
                  <td>${rv && rv.status ? `<span class="st-badge">${esc(rv.status)}</span>` : "-"}</td>
                </tr>`;
              }).join("")}
            </tbody>
          </table>
        </div></div>`;
      return;
    }

    box.innerHTML = `<div class="cards-grid">${list.map(c => {
      const km = KIND_META[c.kind] || KIND_META.candidate_cards;
      const rv = state.workbench.reviews[c.id];
      const payloadStr = c.payload ? JSON.stringify(c.payload) : "";
      const fams = (c.families || []).filter(f => f !== "generic_bpu");
      const showFams = fams.length ? fams : ["generic_bpu"];
      return `
        <article class="k-card" data-open-card="${esc(c.id)}">
          <div class="k-card-top">
            <span class="chip"><span class="chip-dot" style="background:${km.color}"></span>${km.icon} ${km.label}</span>
            <div style="display:flex;gap:5px;flex-wrap:wrap">
              <span class="chip">${c.origin === "staging_L2" ? "★ staging_L2" : "seed_L2"}</span>
              ${c.evidence_level ? `<span class="chip">证据 ${esc(c.evidence_level)}</span>` : ""}
              ${cardScopeBadge(c)}
              ${rv && rv.status ? `<span class="st-badge"><span class="chip-dot st-dot-warn"></span>${esc(rv.status)}</span>` : ""}
            </div>
          </div>
          <div class="k-card-title">${esc(c.title)}</div>
          ${payloadStr && payloadStr !== "{}" ? `<div class="payload-box">${esc(payloadStr.slice(0, 120))}</div>` : ""}
          <div class="k-card-body">${esc(cardSummaryText(c))}</div>
          <div class="k-card-meta">
            ${showFams.slice(0, 3).map(f => `<span class="chip"><span class="chip-dot" style="background:${FAMILY_COLORS[f] || 'var(--series-1)'}"></span>${esc(f)}</span>`).join("")}
            ${c.bottleneck_class ? `<span class="chip">${esc(c.bottleneck_class)}</span>` : ""}
            ${c.numerical_tier && c.numerical_tier !== "unspecified" ? `<span class="chip">${esc(c.numerical_tier)}</span>` : ""}
          </div>
        </article>
      `;
    }).join("")}</div>`;
  }

  /* 4. Families & Models + Simulator */
  function renderFamiliesAndModels() {
    const fams = DATA.families || [];
    const cards = DATA.cards || [];
    const models = DATA.models || [];

    const simFam = document.getElementById("simFamily");
    const efFam = document.getElementById("efFamily");
    if (simFam.options.length <= 1) {
      fams.forEach(f => {
        const o1 = new Option(f.key, f.key);
        const o2 = new Option(f.key, f.key);
        simFam.appendChild(o1);
        efFam.appendChild(o2);
      });
    }

    document.getElementById("familiesGrid").innerHTML = fams.map(f => {
      const fCards = cards.filter(c => (c.families || []).includes(f.key));
      const pos = fCards.filter(c => c.kind === "candidate_cards").length;
      const neg = fCards.filter(c => c.kind === "negative_patterns").length;
      const rep = fCards.filter(c => c.kind === "repair_rules").length;
      const fModels = models.filter(m => m.family === f.key);
      const recCnt = fModels.reduce((acc, m) => acc + (m.recipes || []).length, 0);
      return `
        <div class="fam-card">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px">
            <span class="chip"><span class="chip-dot" style="background:${FAMILY_COLORS[f.key] || 'var(--series-1)'}"></span><b>${esc(f.key)}</b></span>
            <span class="panel-sub">${fModels.length} 模型 · ${recCnt} 配方</span>
          </div>
          <div style="font-weight:650;font-size:13.5px">${esc(f.label)}</div>
          <div class="panel-sub">${esc(f.description)}</div>
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            <span class="chip">正向卡 ${pos}</span>
            <span class="chip">负例 ${neg}</span>
            <span class="chip">修复 ${rep}</span>
          </div>
          <div style="display:flex;gap:6px;margin-top:auto;padding-top:4px;flex-wrap:wrap">
            <button type="button" class="btn btn-sm" data-jump-family="${esc(f.key)}">查看家族卡片</button>
            ${f.digest_md ? `<button type="button" class="btn btn-sm" data-open-family-brief="${esc(f.key)}">阅读家族 Digest</button>` : ""}
          </div>
        </div>
      `;
    }).join("");

    renderModelsTable();
    renderRouteSimulator();
  }

  function renderModelsTable() {
    const flt = document.getElementById("mfRecipeFilter").value;
    const list = (DATA.models || []).filter(m => {
      const hasR = (m.recipes || []).length > 0;
      if (flt === "has_recipe" && !hasR) return false;
      if (flt === "no_recipe" && hasR) return false;
      if (state.q && !modelQueryHit(m, state.q)) return false;
      return true;
    });
    const tbody = document.getElementById("modelsTbody");
    tbody.innerHTML = list.map(m => {
      const hasR = (m.recipes || []).length > 0;
      const recBadge = hasR
        ? m.recipes.map(r => `<button type="button" class="btn btn-sm" data-stop-prop="1" data-open-recipe="${esc(r.id)}">✓ ${esc(r.tier.toUpperCase())} ${typeof r.gain_pct === "number" ? r.gain_pct.toFixed(2) + "%" : ""}</button>`).join(" ")
        : `<span class="st-badge"><span class="chip-dot st-dot-warn"></span>待封板配方</span>`;
      return `
        <tr data-open-model="${esc(m.model_id)}">
          <td><b>${esc(m.model_id)}</b></td>
          <td><span class="chip"><span class="chip-dot" style="background:${FAMILY_COLORS[m.family] || 'var(--series-1)'}"></span>${esc(m.family)}</span><div class="panel-sub">${esc(m.group || "")}</div></td>
          <td>${esc(m.platform)}<div class="panel-sub">${esc(m.march)}</div></td>
          <td class="mono">${m.op_count || "-"}</td>
          <td class="mono" style="font-size:11.5px">${esc(shortSha(m.topology_sha256, 14))}</td>
          <td>${(m.experiments || []).length} 个</td>
          <td>${recBadge}</td>
          <td style="max-width:280px;font-size:12px;color:var(--text-secondary)">${esc((m.notes || "").slice(0, 90))}${(m.notes || "").length > 90 ? "…" : ""}</td>
        </tr>
      `;
    }).join("") || `<tr><td colspan="8" class="panel-sub" style="text-align:center;padding:20px">无匹配模型</td></tr>`;
  }

  function renderRouteSimulator() {
    const q = (document.getElementById("simModel").value || "").trim().toLowerCase();
    const famSel = document.getElementById("simFamily").value;
    const bcPath = (document.getElementById("simBcPath").value || "/path/to/new_model_qat.bc").trim();
    const [plat, march] = (document.getElementById("simPlatform").value || "J6P|nash-p").split("|");

    let targetFam = famSel;
    let matchedModels = [];
    if (q) {
      matchedModels = (DATA.models || []).filter(m =>
        [m.model_id, m.group, m.family, ...(m.aliases || [])].join(" ").toLowerCase().includes(q)
      );
      if (!targetFam && matchedModels.length) targetFam = matchedModels[0].family;
    }

    const famRecipes = (DATA.recipes || []).filter(r => {
      if (q && r.model_id.toLowerCase().includes(q)) return true;
      if (!targetFam) return false;
      const mm = (DATA.models || []).find(m => m.model_id === r.model_id);
      return mm && mm.family === targetFam;
    });

    const relCards = (DATA.cards || []).filter(c => {
      if (targetFam && !(c.families || []).includes(targetFam)) return false;
      if (q && !targetFam) {
        return [c.title, c.bottleneck_class, ...(c.model_groups || []), ...(c.tags || [])].join(" ").toLowerCase().includes(q);
      }
      return true;
    });
    const topPos = relCards.filter(c => c.kind === "candidate_cards").sort((a, b) => (a.origin === "staging_L2" ? -1 : 1)).slice(0, 5);
    const topNeg = relCards.filter(c => c.kind === "negative_patterns").sort((a, b) => (a.origin === "staging_L2" ? -1 : 1)).slice(0, 4);

    const cliCmd = `# 1. AKO v4.0 统一准入审计与 4 层配方路由（自动硬锁基线核数与 L2M 契约）
~/.claude/skills/bpu-ako-ab/scripts/ako onboard \\
  --bc "${bcPath}" --chip ${plat} --march ${march}

# 2. 统一三账本 + HPM 空泡 + agentic HBDK (293 项可见性) + L2 知识卡联合诊断
~/.claude/skills/bpu-ako-ab/scripts/ako diagnose \\
  --chip ${plat}${q ? ` --model "${q}"` : ""}

# 3. 启动单核定额自主探索（支持 --compile-fabric aidi|lsf|local）
~/.claude/skills/bpu-ako-ab/scripts/ako explore \\
  --workspace ~/ako/exp_new --chip ${plat.toLowerCase()} --compile-fabric aidi`;

    const simCopyKey = registerCopyPayload("sim_cli_cmd", cliCmd);
    document.getElementById("simResults").innerHTML = `
      <div class="kv-grid">
        <div class="kv-cell"><div class="k">推断结构家族</div><div class="v">${esc(targetFam || "generic_bpu（输入关键字或选择家族细化）")}</div></div>
        <div class="kv-cell"><div class="k">同族已封板配方</div><div class="v">${famRecipes.length} 个 ${esc(famRecipes.map(r => r.model_id).slice(0, 2).join(", "))}</div></div>
        <div class="kv-cell"><div class="k">命中正向候选卡</div><div class="v">${relCards.filter(c => c.kind === "candidate_cards").length} 张</div></div>
        <div class="kv-cell"><div class="k">命中负例护栏</div><div class="v">${relCards.filter(c => c.kind === "negative_patterns").length} 张</div></div>
      </div>
      <div class="charts-2col" style="margin-bottom:8px">
        <div class="kv-cell">
          <div class="k" style="margin-bottom:6px"><b>优先推荐正向卡 (Top 5)</b></div>
          ${topPos.map(c => `<div style="margin-bottom:5px"><a href="#" data-open-card="${esc(c.id)}">▲ ${esc(c.title.slice(0, 88))}</a></div>`).join("") || "<span class='panel-sub'>暂无</span>"}
        </div>
        <div class="kv-cell">
          <div class="k" style="margin-bottom:6px"><b>必看负例护栏 (Top 4)</b></div>
          ${topNeg.map(c => `<div style="margin-bottom:5px"><a href="#" data-open-card="${esc(c.id)}">✕ ${esc(c.title.slice(0, 88))}</a></div>`).join("") || "<span class='panel-sub'>暂无</span>"}
        </div>
      </div>
      <pre class="code-block">${esc(cliCmd)}</pre>
      <button type="button" class="btn btn-sm" data-copy-key="${esc(simCopyKey)}" data-copy-msg="已复制三联检索与热启动命令">复制三联 CLI 命令</button>
    `;
  }

  /* 5. History & Provenance */
  function renderHistoryView() {
    const contracts = (DATA.contracts && DATA.contracts.sections) || [];
    document.getElementById("contractsSource").textContent = (DATA.contracts && DATA.contracts.source_path) || "";
    document.getElementById("contractsList").innerHTML = contracts.map(s => `
      <div style="border-bottom:1px solid var(--border);padding:10px 0">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
          <b>${esc(s.heading)}</b>
          <div style="display:flex;gap:5px">
            ${s.family ? `<span class="chip">${esc(s.family)}</span>` : ""}
            ${s.group ? `<span class="chip">${esc(s.group)}</span>` : ""}
          </div>
        </div>
        <div style="margin-top:6px;display:flex;gap:8px;flex-wrap:wrap">
          ${(s.urls || []).map((u, idx) => {
            const safeU = safeHttpUrl(u);
            if (!safeU) return "";
            const label = safeU.includes("hviz.aidi.hobot.cc") ? `hviz 报告 #${idx + 1} ↗` : (safeU.includes("feishu.cn") ? `飞书文档 #${idx + 1} ↗` : `链接 #${idx + 1} ↗`);
            return `<a class="btn btn-sm" href="${esc(safeU)}" target="_blank" rel="noopener">${label}</a>`;
          }).filter(Boolean).join("") || "<span class='panel-sub'>无外链</span>"}
        </div>
      </div>
    `).join("") || "<div class='panel-sub'>暂无交付契约历史</div>";

    const prov = DATA.provenance || {};
    document.getElementById("provGenerated").textContent = prov.generated_at_utc ? `合并时间：${prov.generated_at_utc}` : "";
    document.getElementById("provTbody").innerHTML = (prov.card_pools || []).map(p => `
      <tr>
        <td class="mono" style="font-size:11.5px;word-break:break-all">${esc(p.pool)}</td>
        <td><span class="chip">${esc(p.origin || "")}</span></td>
        <td class="mono">${p.yaml_files || 0}</td>
        <td class="mono">${p.cards || 0}</td>
        <td class="mono">${p.negatives || 0}</td>
        <td class="mono">${p.repairs || 0}</td>
        <td class="mono">${p.gaps || 0}</td>
      </tr>
    `).join("") || `<tr><td colspan="7" class="panel-sub" style="text-align:center">暂无来源池记录</td></tr>`;

    renderExperimentsTable();
  }

  function renderExperimentsTable() {
    const fam = document.getElementById("efFamily").value;
    const stagingOnly = document.getElementById("efStagingOnly").checked;
    const list = (DATA.experiments || []).filter(e => {
      if (fam && e.family !== fam) return false;
      if (stagingOnly && !e.has_kb_staging) return false;
      if (state.q && !expQueryHit(e, state.q)) return false;
      return true;
    });
    document.getElementById("efCount").textContent = `${list.length} / ${(DATA.experiments || []).length} 条`;
    document.getElementById("expsTbody").innerHTML = list.map(e => `
      <tr>
        <td class="mono" style="font-size:12px"><b>${esc(e.id)}</b></td>
        <td>${e.family ? `<span class="chip">${esc(e.family)}</span>` : "-"} ${e.group ? `<span class="panel-sub">${esc(e.group)}</span>` : ""}</td>
        <td class="mono" style="font-size:11.5px">${esc(e.mtime || "-")}</td>
        <td>${e.has_kb_staging ? `<span class="st-badge"><span class="chip-dot st-dot-good"></span>✓ YES</span>` : "-"}</td>
        <td>${e.attached ? "✓" : "-"}</td>
        <td class="mono" style="font-size:11px;color:var(--text-secondary);word-break:break-all">${esc(e.path)}</td>
      </tr>
    `).join("") || `<tr><td colspan="6" class="panel-sub" style="text-align:center">无匹配实验</td></tr>`;
  }

  /* 6. Management Workbench */
  function buildDraftYaml() {
    const kind = document.getElementById("dcKind").value;
    const rawId = (document.getElementById("dcId").value || "").trim();
    const prefixMap = { candidate_cards: "CAND-CARD", negative_patterns: "neg", repair_rules: "repair", interface_gaps: "gap" };
    const id = rawId || `${prefixMap[kind] || "CARD"}-${new Date().toISOString().slice(0, 10).replace(/-/g, "")}-01`;
    const title = (document.getElementById("dcTitle").value || "Untitled AKO Knowledge Card").trim();
    const fams = (document.getElementById("dcFamilies").value || "generic_bpu").split(",").map(s => s.trim()).filter(Boolean);
    const bn = (document.getElementById("dcBottleneck").value || "memory_bound").trim();
    const ev = document.getElementById("dcEvidence").value;
    const tier = document.getElementById("dcTier").value;
    const payload = (document.getElementById("dcPayload").value || "").trim();
    const effect = (document.getElementById("dcEffect").value || "").trim();
    const now = new Date().toISOString();

    const yEsc = s => JSON.stringify(String(s || ""));
    let lines = [`id: ${yEsc(id)}`, `title: ${yEsc(title)}`, `created_at: ${yEsc(now)}`, `platform_scope: [j6p]`, `phase: [inference]`];
    if (kind === "candidate_cards") {
      lines.push(`bottleneck_class: ${yEsc(bn)}`, `evidence_level: ${yEsc(ev)}`, `numerical_tier: ${yEsc(tier)}`, `promotion_status: "eligible"`);
      if (payload) lines.push(`hint_key: ${yEsc(payload.split("=")[0])}`, `payload: ${yEsc(payload)}`);
      lines.push(`observed_effect: ${yEsc(effect || "TODO: fill measured latency / noise / 3-seed result")}`);
    } else if (kind === "negative_patterns") {
      lines.push(`pattern_key: ${yEsc(id)}`, `stage: ${yEsc(bn || "schedule")}`, `root_cause: ${yEsc(effect || "TODO")}`, `guard_recommendation: ${yEsc(payload || effect || "TODO")}`);
    } else if (kind === "repair_rules") {
      lines.push(`error_signature: ${yEsc(title)}`, `stage: ${yEsc(bn || "BENCHMARK")}`, `root_cause: ${yEsc(effect || "TODO")}`, `effective_repair: ${yEsc(payload || effect || "TODO")}`, `succeeded: true`);
    } else {
      lines.push(`hint_key: ${yEsc(payload || id)}`, `summary: ${yEsc(effect || title)}`, `occurrences: 1`);
    }
    lines.push(`families: [${fams.map(yEsc).join(", ")}]`);
    return { kind, id, title, yaml_text: lines.join("\n") + "\n" };
  }

  function updateDraftPreview() {
    const d = buildDraftYaml();
    document.getElementById("draftYamlPreview").textContent = d.yaml_text;
  }

  function buildActionsPayload() {
    return {
      schema_version: "ako-kb-review-actions-v1",
      exported_at_utc: new Date().toISOString(),
      portal_recipe_index_sha256: (DATA.meta || {}).recipe_index_sha256 || "",
      reviews: state.workbench.reviews || {},
      draft_cards: state.workbench.draft_cards || []
    };
  }

  function renderManageView() {
    updateDraftPreview();
    const qBox = document.getElementById("reviewQueueList");
    const revEntries = Object.entries(state.workbench.reviews || {}).filter(([, v]) => v && (v.status || v.note));
    const drafts = state.workbench.draft_cards || [];

    let htmlStr = "";
    if (!revEntries.length && !drafts.length) {
      htmlStr = `<div class="panel-sub" style="padding:14px;background:var(--surface-2);border-radius:6px">暂无待处理审阅标记或草稿卡片。打开任意配方/卡片抽屉进行标记，或在左侧向导中起草新卡。</div>`;
    } else {
      if (revEntries.length) {
        htmlStr += `<div style="margin-bottom:10px"><b>审阅标记 (${revEntries.length})</b></div>`;
        htmlStr += revEntries.map(([id, v]) => `
          <div class="kv-cell" style="margin-bottom:6px;display:flex;justify-content:space-between;align-items:flex-start;gap:8px">
            <div>
              <div class="mono" style="font-size:12px"><b>${esc(id)}</b> <span class="st-badge">${esc(v.status || "Note")}</span> ${v.persisted ? "<span class='chip'>已落盘</span>" : "<span class='chip'>待回写</span>"}</div>
              ${v.note ? `<div class="panel-sub" style="margin-top:3px">${esc(v.note)}</div>` : ""}
            </div>
            <button type="button" class="btn btn-sm" data-remove-review="${esc(id)}">移除</button>
          </div>
        `).join("");
      }
      if (drafts.length) {
        htmlStr += `<div style="margin:12px 0 6px"><b>待入库新卡片草稿 (${drafts.length})</b></div>`;
        htmlStr += drafts.map((d, idx) => `
          <div class="kv-cell" style="margin-bottom:6px;display:flex;justify-content:space-between;align-items:flex-start;gap:8px">
            <div>
              <div><span class="chip">${esc(d.kind)}</span> <b>${esc(d.id)}</b></div>
              <div class="panel-sub">${esc(d.title)}</div>
            </div>
            <button type="button" class="btn btn-sm" data-remove-draft="${idx}">删除</button>
          </div>
        `).join("");
      }
    }
    qBox.innerHTML = htmlStr;

    const today = new Date().toISOString().slice(0, 10);
    document.getElementById("applyCliBox").textContent =
`# 在挂载 OE-bucket 的宿主机（dev5090-034 / rtx5090）执行：
python3 ~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py kb-portal \\
  --apply-actions ./kb_review_actions_${today}.json \\
  --bump-rev --verify-hviz

# 若包含新建卡片草稿，再执行一次知识卡片索引重建：
python3 /horizon-bucket/OE-bucket/users/qiang01.liu/ako_recipes_kb/knowledge_cards/sync_knowledge_cards.py
python3 ~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py kb-portal --verify-hviz`;

    document.getElementById("opsCliBox").textContent =
`# 1. AKO v4.0 七大统一 CLI 动作（单核定额 · L2M 编译参数硬锁基线契约）：
~/.claude/skills/bpu-ako-ab/scripts/ako onboard     --bc /path/to/model_qat.bc --ref-hbm /path/to/ref.hbm --chip J6P
~/.claude/skills/bpu-ako-ab/scripts/ako diagnose    --perf-json ./perf.json --hpm-json ./hpm.json --chip J6P
~/.claude/skills/bpu-ako-ab/scripts/ako explore     --workspace ~/ako/exp_ws --compile-fabric aidi
~/.claude/skills/bpu-ako-ab/scripts/ako replay      --recipe "$AKO_RECIPE_KB"/assets/<model>__e0/recipe_resolved.json --out-hbm ./out.hbm
~/.claude/skills/bpu-ako-ab/scripts/ako consolidate --workspace ~/ako/exp_ws
~/.claude/skills/bpu-ako-ab/scripts/ako gap-trackb  --hbdk-src-root ~/hbdk_repo/src --out-dir ./trackb_out

# 2. 全局共享 KB 状态检查、非破坏性净化与五端同步：
~/.claude/skills/bpu-ako-ab/scripts/ako kb status
~/.claude/skills/bpu-ako-ab/scripts/ako kb sanitize
~/.claude/skills/bpu-ako-ab/scripts/ako kb sync --direction pull

# 3. 刷新 hviz 门户（自动递增 _r<N>.html + 刷新 portal_latest.json + HTTP 200 校验）：
python3 ~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py kb-portal --bump-rev --verify-hviz`;
  }

  window.removeReview = function(id) {
    delete state.workbench.reviews[id];
    saveWorkbench();
    renderManageView();
    renderRecipesTable();
    renderCardsView();
  };
  window.removeDraft = function(idx) {
    state.workbench.draft_cards.splice(idx, 1);
    saveWorkbench();
    renderManageView();
  };

  /* Drawer Helpers */
  const backdrop = document.getElementById("drawerBackdrop");
  function openDrawer(title, sub, bodyHtml) {
    document.getElementById("drawerTitle").textContent = title;
    document.getElementById("drawerSub").textContent = sub || "";
    document.getElementById("drawerBody").innerHTML = bodyHtml;
    backdrop.classList.add("open");
  }
  function closeDrawer() { backdrop.classList.remove("open"); }
  document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
  backdrop.addEventListener("click", e => { if (e.target === backdrop) closeDrawer(); });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") {
      const dd = document.getElementById("searchDropdown");
      if (dd && dd.classList.contains("open")) {
        dd.classList.remove("open");
        return;
      }
      if (document.activeElement && document.activeElement.id === "globalSearch") {
        if (state.q) {
          clearGlobalSearch();
        } else {
          document.activeElement.blur();
        }
        return;
      }
      closeDrawer();
    }
    if (e.key === "/" && document.activeElement.tagName !== "INPUT" && document.activeElement.tagName !== "TEXTAREA") {
      e.preventDefault();
      document.getElementById("globalSearch").focus();
    }
  });

  function renderReviewBoxHtml(targetId) {
    const cur = state.workbench.reviews[targetId] || { status: "", note: "" };
    return `
      <div class="panel" style="background:var(--surface-2);margin-top:14px">
        <div class="panel-head" style="margin-bottom:8px">
          <b style="font-size:12.5px">审阅标记与管理批注（暂存本机，在「管理工作台」一键导出回写）</b>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
          <select id="rvStatus" style="background:var(--surface-1);border:1px solid var(--border);color:var(--text-primary);border-radius:6px;padding:5px 8px;font-size:12.5px">
            ${REVIEW_STATUSES.map(s => `<option value="${s.val}" ${cur.status === s.val ? "selected" : ""}>${s.label}</option>`).join("")}
          </select>
          <input type="text" id="rvNote" value="${esc(cur.note || "")}" placeholder="填写审阅批注（如：建议升为家族默认基线 / 待 4.16.2 复测）" style="flex:1;min-width:220px;background:var(--surface-1);border:1px solid var(--border);color:var(--text-primary);border-radius:6px;padding:5px 9px;font-size:12.5px" />
          <button type="button" class="btn btn-primary btn-sm" data-save-review="${esc(targetId)}">保存标记</button>
        </div>
      </div>
    `;
  }

  window.saveItemReview = function(targetId) {
    const status = document.getElementById("rvStatus").value;
    const note = document.getElementById("rvNote").value.trim();
    if (!status && !note) {
      delete state.workbench.reviews[targetId];
    } else {
      state.workbench.reviews[targetId] = { status, note, updated_at: new Date().toISOString(), persisted: false };
    }
    saveWorkbench();
    renderRecipesTable();
    renderCardsView();
    showToast("已保存审阅标记至管理工作台");
  };

  window.openRecipeDrawer = function(rid) {
    const r = (DATA.recipes || []).find(x => x.id === rid);
    if (!r) return;
    const fileNames = Object.keys(r.files || {});
    const sig = r.signature || {};
    const io = sig.io_signature || {};
    const reproStrict = `~/.claude/skills/bpu-ako-ab/scripts/ako replay --recipe "$AKO_RECIPE_KB"/${r.asset_dir}/recipe_resolved.json --out-hbm ./out/${r.model_id}_${r.tier}.hbm`;
    const reproRetrain = `MODEL_BC=/path/to/${r.model_id}_retrain_qat.bc REF_HBM=/path/to/ref_retrain.hbm \\\n  "$AKO_RECIPE_KB"/${r.script_path} ./out/${r.model_id}_retrain.hbm`;
    const warmStart = `python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py \\\n  --dir ~/ako/exp_new --name exp_new --backend qat_bc \\\n  --qat-bc /path/to/new_model_qat.bc \\\n  --seed-recipe "$AKO_RECIPE_KB"/${r.yaml_path} --require-e0-bitwise`;

    const kStrict = registerCopyPayload("recipe_repro_strict", reproStrict);
    const kRetrain = registerCopyPayload("recipe_repro_retrain", reproRetrain);
    const kWarm = registerCopyPayload("recipe_warm_start", warmStart);
    const envEntries = Object.entries(r.explicit_env || {});
    const statusBanner = (r.status && r.status !== "active")
      ? `<div class="panel" style="border-color:var(--border-strong);background:var(--surface-2);margin-bottom:12px">${recipeStatusBadge(r)} &nbsp;<span>${esc(r.status === "superseded" ? `该配方已被更快的同模型配方 ${r.superseded_by || ""} 取代，默认不参与路由匹配。` : `测试隔离原因：${r.quarantine_reason || "非生产测试条目"}`)}</span></div>`
      : "";
    const bodyHtml = `
      ${statusBanner}
      <div class="kv-grid">
        <div class="kv-cell"><div class="k">端到端延迟 (Baseline → Final)</div><div class="v">${fmtUsShort(r.baseline_median_us)} → ${fmtUsShort(r.final_median_us)} μs (${(r.gain_pct || 0).toFixed(2)}%)</div></div>
        <div class="kv-cell"><div class="k">Speedup / 噪声 / 执行引擎</div><div class="v">${r.speedup ? r.speedup + "x" : "-"} · noise ${r.noise_us || "-"} μs · ${esc(r.engine || "python_hbdk4")}</div></div>
        <div class="kv-cell"><div class="k">工具链 & 芯片</div><div class="v">${esc(r.hbdk4_version)} · ${esc(r.chip)} (${esc(r.march)})</div></div>
        <div class="kv-cell"><div class="k">Topology SHA-256 (Gate G3.5)</div><div class="v mono" style="font-size:11.5px">${esc(shortSha(r.topology_sha256, 20))}</div></div>
        <div class="kv-cell"><div class="k">Expected HBM SHA-256 (Gate G4)</div><div class="v mono" style="font-size:11.5px">${esc(shortSha(r.expected_hbm_sha256, 20))}</div></div>
        <div class="kv-cell"><div class="k">图规模与 IO</div><div class="v">${sig.op_count || "-"} ops · ${io.input_count || "?"} in / ${io.output_count || "?"} out · git ${esc(r.git_ref || shortSha(r.workspace_commit, 8))}</div></div>
      </div>

      ${envEntries.length ? `
        <div style="margin-bottom:12px">
          <div class="panel-sub" style="margin-bottom:5px"><b>显式编译器环境变量 (${envEntries.length})</b></div>
          <div style="display:flex;gap:5px;flex-wrap:wrap">${envEntries.map(([k, v]) => `<span class="chip mono">${esc(k)}=${esc(v)}</span>`).join("")}</div>
        </div>` : ""}

      <div style="margin-bottom:12px">
        <div class="panel-sub" style="margin-bottom:5px"><b>一键复现与热启动命令</b></div>
        <pre class="code-block"># 1) 严格字节复现 (Tier 0)
${esc(reproStrict)}

# 2) 同结构重训单编复现 (Tier 1, Gate G3.5 拓扑防呆)
${esc(reproRetrain)}

# 3) 跨模型热启动种子 (Tier 2)
${esc(warmStart)}</pre>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button type="button" class="btn btn-sm" data-copy-key="${esc(kStrict)}" data-copy-msg="已复制严格复现命令">复制严格复现</button>
          <button type="button" class="btn btn-sm" data-copy-key="${esc(kRetrain)}" data-copy-msg="已复制重训 Replay 命令">复制重训 Replay</button>
          <button type="button" class="btn btn-sm" data-copy-key="${esc(kWarm)}" data-copy-msg="已复制热启动命令">复制热启动命令</button>
        </div>
      </div>

      <div class="sub-tabs" id="recipeFileTabs">
        ${fileNames.map((fn, idx) => `<button class="sub-tab ${idx === 0 ? "active" : ""}" data-fn="${esc(fn)}">${esc(fn)}</button>`).join("")}
      </div>
      <div style="display:flex;gap:6px;margin-bottom:6px">
        <button class="btn btn-sm" id="btnCopyRecipeFile">复制当前文件</button>
        <button class="btn btn-sm" id="btnDownRecipeFile">下载当前文件</button>
      </div>
      <pre class="code-block" id="recipeFilePre">${esc(fileNames.length ? r.files[fileNames[0]] : "")}</pre>

      ${renderReviewBoxHtml(r.id)}
    `;
    openDrawer(`${r.model_id} (${r.tier.toUpperCase()})`, `导出于 ${r.exported_at_utc} · 原始工作区 ${r.workspace_dir || "-"}`, bodyHtml);

    let activeFn = fileNames[0] || "";
    document.querySelectorAll("#recipeFileTabs .sub-tab").forEach(btn => {
      btn.addEventListener("click", () => {
        activeFn = btn.dataset.fn;
        document.querySelectorAll("#recipeFileTabs .sub-tab").forEach(b => b.classList.toggle("active", b === btn));
        document.getElementById("recipeFilePre").textContent = r.files[activeFn] || "";
      });
    });
    document.getElementById("btnCopyRecipeFile").addEventListener("click", () => {
      if (activeFn) copyText(r.files[activeFn] || "", `已复制 ${activeFn}`);
    });
    document.getElementById("btnDownRecipeFile").addEventListener("click", () => {
      if (activeFn) downloadFile(activeFn, r.files[activeFn] || "");
    });
  };

  window.openCardDrawer = function(cid) {
    const c = (DATA.cards || []).find(x => x.id === cid);
    if (!c) return;
    const km = KIND_META[c.kind] || KIND_META.candidate_cards;
    const sections = [
      ["实测效果 / 摘要 (observed_effect)", c.observed_effect],
      ["根因分析 (root_cause)", c.root_cause],
      ["护栏建议 (guard_recommendation)", c.guard_recommendation],
      ["有效修复方案 (effective_repair)", c.effective_repair],
      ["错误签名 (error_signature)", c.error_signature],
      ["Payload / Env", c.payload ? JSON.stringify(c.payload, null, 2) : ""],
      ["结构化硬守卫规则 (guard_rule)", c.guard_rule ? JSON.stringify(c.guard_rule, null, 2) : ""],
      ["Guards / 适用条件", (c.guards && c.guards.length) ? JSON.stringify(c.guards, null, 2) : ""]
    ].filter(([, v]) => v);

    const bodyHtml = `
      ${cardScopeBadge(c) ? `<div style="margin-bottom:10px">${cardScopeBadge(c)}</div>` : ""}
      <div class="kv-grid">
        <div class="kv-cell"><div class="k">类型 / 来源</div><div class="v">${km.icon} ${km.label} · ${esc(c.origin)}</div></div>
        <div class="kv-cell"><div class="k">证据等级 / 数值分级 / 状态</div><div class="v">${esc([c.evidence_level || "-", c.numerical_tier || "-", c.promotion_status || "-"].join(" / "))}</div></div>
        <div class="kv-cell"><div class="k">结构家族</div><div class="v">${esc((c.families || []).join(", ") || "-")}</div></div>
        <div class="kv-cell"><div class="k">瓶颈 / 作用域 / 平台</div><div class="v">${esc([c.bottleneck_class || c.scope || "-", (c.platforms || []).join(","), (c.phases || []).join(",")].join(" · "))}</div></div>
      </div>
      ${sections.map(([label, val]) => `
        <div style="margin-bottom:10px">
          <div class="panel-sub"><b>${esc(label)}</b></div>
          <div style="background:var(--surface-2);border:1px solid var(--border);border-radius:6px;padding:9px 11px;margin-top:4px;white-space:pre-wrap;word-break:break-word;font-size:12.5px">${esc(val)}</div>
        </div>
      `).join("")}
      <div style="margin-bottom:10px">
        <div class="panel-sub"><b>溯源信息</b></div>
        <div class="mono" style="font-size:11.5px;color:var(--text-secondary);word-break:break-all;margin-top:4px">
          card_path: ${esc(c.card_path)}<br>
          yaml_sha256: ${esc(c.yaml_sha256)}<br>
          source_doc: ${esc(c.source_doc || "-")}<br>
          source_pools: ${esc((c.source_pools || []).join(" ; ") || "-")}
        </div>
      </div>
      <div style="display:flex;align-items:center;justify-content:space-between;margin:12px 0 4px">
        <b style="font-size:12.5px">原始 YAML 源码（内嵌预览，无 hviz 452）</b>
        <div style="display:flex;gap:6px">
          <button type="button" class="btn btn-sm" data-copy-key="${esc(registerCopyPayload("card_yaml", c.yaml_text || ""))}" data-copy-msg="已复制卡片 YAML">复制 YAML</button>
          <button type="button" class="btn btn-sm" data-download-card-yaml="${esc(c.id)}">下载 .yaml</button>
        </div>
      </div>
      <pre class="code-block">${esc(c.yaml_text || "# YAML text unavailable")}</pre>
      ${renderReviewBoxHtml(c.id)}
    `;
    openDrawer(c.title, `${c.id} · 创建/更新 ${c.created_at || "-"}`, bodyHtml);
  };

  window.downloadCardYaml = function(cid) {
    const c = (DATA.cards || []).find(x => x.id === cid);
    if (c) downloadFile(`${c.id}.yaml`, c.yaml_text || "", "text/yaml;charset=utf-8");
  };

  window.openFamilyBriefDrawer = function(fkey) {
    const f = (DATA.families || []).find(x => x.key === fkey);
    if (!f) return;
    const kDigest = registerCopyPayload("family_digest_md", f.digest_md || "");
    openDrawer(`家族 Digest：${f.key}`, f.label, `
      <div style="margin-bottom:8px;display:flex;gap:6px">
        <button type="button" class="btn btn-sm" data-copy-key="${esc(kDigest)}" data-copy-msg="已复制家族 README.md">复制 Markdown</button>
        <button type="button" class="btn btn-sm" data-close-and-jump-family="${esc(f.key)}">筛选此家族卡片</button>
      </div>
      <pre class="code-block" style="max-height:72vh;white-space:pre-wrap">${esc(f.digest_md || "")}</pre>
    `);
  };

  window.openModelDrawer = function(mid) {
    const m = (DATA.models || []).find(x => x.model_id === mid);
    if (!m) return;
    openDrawer(`模型指纹：${m.model_id}`, `${m.family} · ${m.platform} (${m.march})`, `
      <div class="kv-grid">
        <div class="kv-cell"><div class="k">Group / Aliases</div><div class="v">${esc(m.group || "-")} · ${esc((m.aliases || []).slice(0, 4).join(", "))}</div></div>
        <div class="kv-cell"><div class="k">算子数</div><div class="v">${m.op_count || "-"}</div></div>
        <div class="kv-cell"><div class="k">QAT BC SHA-256</div><div class="v mono" style="font-size:11.5px">${esc(m.bc_sha256 || "-")}</div></div>
        <div class="kv-cell"><div class="k">Topology SHA-256</div><div class="v mono" style="font-size:11.5px">${esc(m.topology_sha256 || "-")}</div></div>
      </div>
      ${m.notes ? `<div class="kv-cell" style="margin-bottom:10px"><div class="k">项目结论 / 备注</div><div style="margin-top:4px">${esc(m.notes)}</div></div>` : ""}
      ${m.bc_path ? `<div class="kv-cell" style="margin-bottom:10px"><div class="k">参考 QAT BC 路径</div><div class="mono" style="font-size:11.5px;margin-top:3px;word-break:break-all">${esc(m.bc_path)}</div></div>` : ""}
      ${(m.docs || []).length ? `<div style="margin-bottom:12px;display:flex;gap:6px;flex-wrap:wrap">${m.docs.map((u, i) => { const su = safeHttpUrl(u); return su ? `<a class="btn btn-sm" href="${esc(su)}" target="_blank" rel="noopener">关联文档/报告 #${i + 1} ↗</a>` : ""; }).filter(Boolean).join("")}</div>` : ""}
      ${(m.experiments || []).length ? `<div style="margin-bottom:12px"><div class="panel-sub"><b>关联实验 (${m.experiments.length})</b></div><div style="display:flex;gap:5px;flex-wrap:wrap;margin-top:5px">${m.experiments.map(e => `<span class="chip mono">${esc(e)}</span>`).join("")}</div></div>` : ""}
      ${(m.norm_mod_prefixes || []).length ? `<div style="margin-bottom:10px"><div class="panel-sub"><b>归一化模块前缀 (Top ${m.norm_mod_prefixes.length})</b></div><pre class="code-block">${esc(m.norm_mod_prefixes.join("\n"))}</pre></div>` : ""}
    `);
  };

  /* 7. Compiler Env & Capability Introspection */
  function envRoleBadge(role) {
    if (role === "e0_bit_exact") return `<span class="st-badge"><span class="chip-dot st-dot-good"></span>✓ E0 Bit-Exact</span>`;
    if (role === "e1_near_exact") return `<span class="st-badge"><span class="chip-dot" style="background:var(--series-2)"></span>◆ E1 Near-Exact</span>`;
    if (role === "excluded_scope") return `<span class="st-badge"><span class="chip-dot st-dot-warn"></span>⊘ v4.0 锁定排除 (多核/L2M)</span>`;
    if (role === "quarantined") return `<span class="st-badge"><span class="chip-dot st-dot-crit"></span>✕ Quarantined</span>`;
    return `<span class="chip">内部 / 诊断</span>`;
  }

  function renderCompilerView() {
    const cc = DATA.compiler_capabilities || {};
    const sum = cc.summary || {};
    const allEnvs = cc.env_entries || [];
    const kpiBox = document.getElementById("compilerKpiGrid");
    kpiBox.innerHTML = [
      { label: "编译器环境变量可见性总表", val: String(sum.env_visibility_total || allEnvs.length), sub: `agentic HBDK v${cc.agentic_hbdk_version || "-"}` },
      { label: "单核 E0 Bit-Exact 候选旋钮", val: String(sum.e0_bit_exact_count || 0), sub: "允许进入 Phase-1 E0 搜索" },
      { label: "单核 E1 Near-Exact 候选旋钮", val: String(sum.e1_near_exact_count || 0), sub: "仅限独立 ako/e1-opt 分支" },
      { label: "v4.0 范围外硬锁拦截项", val: String(sum.excluded_scope_count || 0), sub: "多核方案与 L2M 编译参数" },
      { label: "CapabilityRegistry 能力项", val: String(sum.capability_entries_count || 0), sub: "结构化编译器 Pass 映射" }
    ].map(k => `<div class="kpi-card"><div class="kpi-label">${esc(k.label)}</div><div class="kpi-val">${esc(k.val)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`).join("");

    const roleF = document.getElementById("envRoleFilter").value;
    const visF = document.getElementById("envVisFilter").value;
    const list = allEnvs.filter(ev => {
      if (roleF && ev.v4_role !== roleF) return false;
      if (visF && ev.visibility !== visF) return false;
      if (state.q && !envQueryHit(ev, state.q)) return false;
      return true;
    });
    document.getElementById("envCountLabel").textContent = `显示 ${list.length} / ${allEnvs.length} 项编译器环境变量`;
    const tbody = document.getElementById("compilerEnvTbody");
    if (!list.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="panel-sub" style="text-align:center;padding:24px">${allEnvs.length ? "无匹配环境变量" : "当前离线构建未检测到 hbdk_agent_optimizer 包（在 rtx5090 构建时自动内嵌 293 项开关表）"}</td></tr>`;
      return;
    }
    tbody.innerHTML = list.map(ev => `
      <tr>
        <td class="mono" style="font-size:12px"><b>${esc(ev.env)}</b></td>
        <td>${envRoleBadge(ev.v4_role)}</td>
        <td><span class="chip mono">${esc(ev.visibility)}</span></td>
        <td class="mono" style="font-size:11.5px">${esc(ev.hint_key || "-")}${(ev.compiler_passes || []).length ? `<div class="panel-sub">${esc(ev.compiler_passes.join(", "))}</div>` : ""}</td>
        <td>${ev.numerical_tier ? `<span class="chip">${esc(ev.numerical_tier)}</span>` : "-"}</td>
        <td style="max-width:340px;font-size:12px;color:var(--text-secondary)">${esc(ev.summary || "-")}</td>
      </tr>
    `).join("");
  }

  /* Same-origin Live Check against OE-bucket index.json on hviz */
  async function checkLiveFreshness() {
    const m = DATA.meta || {};
    const banner = document.getElementById("liveBanner");
    const txt = document.getElementById("liveBannerText");
    if (!m.hviz_recipe_index_url) {
      showToast("未配置 hviz 索引链接");
      return;
    }
    showToast("正在检查 OE-bucket 最新索引...");
    try {
      const r1 = await fetch(m.hviz_recipe_index_url, { cache: "no-store" });
      if (!r1.ok) throw new Error("HTTP " + r1.status);
      const liveRec = JSON.parse(await r1.text());
      let liveCards = null;
      if (m.hviz_cards_index_url) {
        const r2 = await fetch(m.hviz_cards_index_url, { cache: "no-store" });
        if (r2.ok) liveCards = JSON.parse(await r2.text());
      }
      const recChanged = liveRec.exported_at_utc && liveRec.exported_at_utc !== m.recipe_index_exported_at;
      const cardsChanged = liveCards && liveCards.generated_at_utc && liveCards.generated_at_utc !== m.cards_index_generated_at;
      let latestUrl = m.hviz_latest_url || "";
      let latestRev = "";
      if (m.hviz_latest_manifest_url) {
        try {
          const r3 = await fetch(m.hviz_latest_manifest_url, { cache: "no-store" });
          if (r3.ok) {
            const lm = JSON.parse(await r3.text());
            if (lm.hviz_revision_url) latestUrl = lm.hviz_revision_url;
            if (lm.revision_filename) latestRev = lm.revision_filename;
          }
        } catch (_) {}
      }
      const newerRev = latestRev && latestRev !== (m.revision_filename || "");
      const safeLatestUrl = safeHttpUrl(latestUrl);
      if (recChanged || cardsChanged || newerRev) {
        txt.innerHTML = esc(
          `检测到 OE-bucket 有更新！Recipe Index: ${liveRec.exported_at_utc} (${liveRec.total_recipes} 配方)` +
          (liveCards ? ` · Cards Index: ${liveCards.generated_at_utc} (${(liveCards.cards || []).length} 卡片)` : "") +
          (latestRev ? ` · 最新版本：${latestRev}` : "")
        ) + (safeLatestUrl ? ` &nbsp;<a href="${esc(safeLatestUrl)}" style="color:var(--accent);font-weight:600">立即打开最新 Portal ↗</a>` : "");
        banner.classList.add("show");
      } else {
        txt.textContent = `当前 Portal 与 OE-bucket 完全同步（Recipe Index: ${m.recipe_index_exported_at || "-"}，Cards Index: ${m.cards_index_generated_at || "-"}）。`;
        banner.classList.add("show");
      }
    } catch (err) {
      showToast("离线模式或跨域受限，当前展示内嵌快照（" + String(err.message || err).slice(0, 60) + "）");
    }
  }

  function closeSearchDropdown() {
    const dd = document.getElementById("searchDropdown");
    if (dd) dd.classList.remove("open");
  }

  function clearGlobalSearch() {
    const searchEl = document.getElementById("globalSearch");
    if (searchEl) searchEl.value = "";
    state.q = "";
    closeSearchDropdown();
    renderAllFiltered();
  }

  function updateSearchChrome(counts) {
    const q = state.q;
    const clearBtn = document.getElementById("btnClearSearch");
    if (clearBtn) clearBtn.classList.toggle("show", Boolean(q));

    const navMap = [
      ["nc-recipes", counts.recipes, (DATA.recipes || []).filter(r => (r.status || "active") === "active").length],
      ["nc-cards", counts.cards, (DATA.cards || []).length],
      ["nc-families", counts.models, (DATA.models || []).length],
      ["nc-history", counts.exps, (DATA.experiments || []).length],
      ["nc-compiler", counts.envs || 0, (((DATA.compiler_capabilities || {}).env_entries) || []).length]
    ];
    for (const [id, hit, total] of navMap) {
      const el = document.getElementById(id);
      if (!el) continue;
      el.textContent = q ? `${hit}/${total}` : String(total);
      el.classList.toggle("hit", Boolean(q && hit > 0));
    }

    const strip = document.getElementById("searchBarStrip");
    const tabs = document.getElementById("searchHitTabs");
    if (strip && tabs) {
      if (!q) {
        strip.classList.remove("show");
      } else {
        const totalHits = counts.recipes + counts.cards + counts.models + counts.exps + (counts.envs || 0);
        const pills = [
          { view: "recipes", label: `配方 ${counts.recipes}`, n: counts.recipes },
          { view: "cards", label: `知识卡片 ${counts.cards}`, n: counts.cards },
          { view: "families", label: `模型指纹 ${counts.models}`, n: counts.models },
          { view: "history", label: `历史实验 ${counts.exps}`, n: counts.exps },
          { view: "compiler", label: `编译器开关 ${counts.envs || 0}`, n: counts.envs || 0 }
        ];
        tabs.innerHTML =
          `<span>搜索 <b>“${esc(document.getElementById("globalSearch").value.trim())}”</b> 共命中 <b>${totalHits}</b> 条：</span>` +
          pills.map(p =>
            `<button type="button" class="pill-toggle ${state.view === p.view ? "active" : ""}" data-switch-view="${esc(p.view)}">${esc(p.label)}</button>`
          ).join("");
        strip.classList.add("show");
      }
    }
  }

  function renderSearchDropdown(openIfFocused) {
    const dd = document.getElementById("searchDropdown");
    const searchEl = document.getElementById("globalSearch");
    if (!dd || !searchEl) return;
    const q = state.q;
    if (!q) {
      dd.classList.remove("open");
      dd.innerHTML = "";
      return;
    }
    const recHits = (DATA.recipes || []).filter(r => recipeQueryHit(r, q));
    const cardHits = (DATA.cards || []).filter(c => cardQueryHit(c, q));
    const modHits = (DATA.models || []).filter(m => modelQueryHit(m, q));
    const expHits = (DATA.experiments || []).filter(e => expQueryHit(e, q));
    const envHits = (((DATA.compiler_capabilities || {}).env_entries) || []).filter(ev => envQueryHit(ev, q));
    const total = recHits.length + cardHits.length + modHits.length + expHits.length + envHits.length;

    let htmlStr = `<div class="sd-head"><span>全局匹配 <b>${total}</b> 条（点击条目直达详情，按 Enter 跳转首个命中页）</span><span>Esc 收起</span></div>`;
    if (!total) {
      htmlStr += `<div style="padding:18px 14px;text-align:center;color:var(--text-secondary);font-size:12.5px">未找到与 “${esc(searchEl.value.trim())}” 匹配的配方、卡片、模型或实验</div>`;
    } else {
      if (recHits.length) {
        htmlStr += `<div class="sd-group-title"><span>已验证配方 (${recHits.length})</span><button type="button" class="sd-more" data-jump-view="recipes">查看全部 →</button></div>`;
        htmlStr += recHits.slice(0, 5).map(r => `
          <button type="button" class="sd-item" data-open-type="recipe" data-open-id="${esc(r.id)}">
            <div>
              <div class="sd-item-title">${esc(r.model_id)} <span class="chip">${esc(r.tier.toUpperCase())}</span></div>
              <div class="sd-item-sub">${fmtUsShort(r.baseline_median_us)} → ${fmtUsShort(r.final_median_us)} μs (${typeof r.gain_pct === "number" ? r.gain_pct.toFixed(2) + "%" : "-"}) · ${esc(r.chip)}</div>
            </div>
            <span class="chip">配方</span>
          </button>
        `).join("");
      }
      if (cardHits.length) {
        htmlStr += `<div class="sd-group-title"><span>寻优知识卡片 (${cardHits.length})</span><button type="button" class="sd-more" data-jump-view="cards">查看全部 →</button></div>`;
        htmlStr += cardHits.slice(0, 5).map(c => {
          const km = KIND_META[c.kind] || KIND_META.candidate_cards;
          return `
            <button type="button" class="sd-item" data-open-type="card" data-open-id="${esc(c.id)}">
              <div>
                <div class="sd-item-title">${esc(c.title)}</div>
                <div class="sd-item-sub">${esc(c.id)} · ${km.label} · ${esc(c.origin || "")}</div>
              </div>
              <span class="chip">${km.icon} ${km.label}</span>
            </button>
          `;
        }).join("");
      }
      if (modHits.length) {
        htmlStr += `<div class="sd-group-title"><span>模型结构指纹 (${modHits.length})</span><button type="button" class="sd-more" data-jump-view="families">查看全部 →</button></div>`;
        htmlStr += modHits.slice(0, 4).map(m => `
          <button type="button" class="sd-item" data-open-type="model" data-open-id="${esc(m.model_id)}">
            <div>
              <div class="sd-item-title">${esc(m.model_id)}</div>
              <div class="sd-item-sub">${esc(m.family || "-")} · ${esc(m.platform || "")} · ${(m.recipes || []).length} 配方</div>
            </div>
            <span class="chip">模型</span>
          </button>
        `).join("");
      }
      if (expHits.length) {
        htmlStr += `<div class="sd-group-title"><span>历史实验 (${expHits.length})</span><button type="button" class="sd-more" data-jump-view="history">查看全部 →</button></div>`;
        htmlStr += expHits.slice(0, 3).map(e => `
          <button type="button" class="sd-item" data-jump-view="history">
            <div>
              <div class="sd-item-title mono">${esc(e.id)}</div>
              <div class="sd-item-sub">${esc(e.family || "-")} · ${esc(e.mtime || "")}</div>
            </div>
            <span class="chip">实验</span>
          </button>
        `).join("");
      }
      if (envHits.length) {
        htmlStr += `<div class="sd-group-title"><span>编译器环境变量 (${envHits.length})</span><button type="button" class="sd-more" data-jump-view="compiler">查看全部 →</button></div>`;
        htmlStr += envHits.slice(0, 4).map(ev => `
          <button type="button" class="sd-item" data-jump-view="compiler">
            <div>
              <div class="sd-item-title mono">${esc(ev.env)}</div>
              <div class="sd-item-sub">${esc(ev.v4_role)} · ${esc(ev.visibility)} · ${esc(ev.hint_key || "")}</div>
            </div>
            <span class="chip">ENV</span>
          </button>
        `).join("");
      }
    }
    dd.innerHTML = htmlStr;
    dd.querySelectorAll("[data-open-type]").forEach(btn => {
      btn.addEventListener("click", () => {
        const t = btn.dataset.openType;
        const id = btn.dataset.openId;
        closeSearchDropdown();
        if (t === "recipe") { switchView("recipes"); openRecipeDrawer(id); }
        else if (t === "card") { switchView("cards"); openCardDrawer(id); }
        else if (t === "model") { switchView("families"); openModelDrawer(id); }
      });
    });
    dd.querySelectorAll("[data-jump-view]").forEach(btn => {
      btn.addEventListener("click", () => {
        closeSearchDropdown();
        switchView(btn.dataset.jumpView);
      });
    });
    if (openIfFocused && document.activeElement === searchEl) {
      dd.classList.add("open");
    }
  }
  window.closeSearchDropdown = closeSearchDropdown;

  function renderAllFiltered(opts) {
    const q = state.q;
    const counts = {
      recipes: (DATA.recipes || []).filter(r => recipeQueryHit(r, q)).length,
      cards: (DATA.cards || []).filter(c => cardQueryHit(c, q)).length,
      models: (DATA.models || []).filter(m => modelQueryHit(m, q)).length,
      exps: (DATA.experiments || []).filter(e => expQueryHit(e, q)).length,
      envs: (((DATA.compiler_capabilities || {}).env_entries) || []).filter(ev => envQueryHit(ev, q)).length
    };
    renderOverview();
    renderRecipesTable();
    renderCardsView();
    renderModelsTable();
    renderExperimentsTable();
    renderCompilerView();
    updateSearchChrome(counts);
    renderSearchDropdown(Boolean(opts && opts.openDropdown));
  }

  function boot() {
    initTheme();
    renderChrome();
    renderOverview();
    initRecipeFilters();
    initCardFilters();
    renderRecipesTable();
    renderCardsView();
    renderFamiliesAndModels();
    renderHistoryView();
    renderManageView();
    renderCompilerView();
    ["envRoleFilter", "envVisFilter"].forEach(id =>
      document.getElementById(id).addEventListener("change", renderCompilerView)
    );

    document.querySelectorAll(".nav-btn").forEach(btn =>
      btn.addEventListener("click", () => {
        switchView(btn.dataset.view);
        if (state.q) {
          const q = state.q;
          updateSearchChrome({
            recipes: (DATA.recipes || []).filter(r => recipeQueryHit(r, q)).length,
            cards: (DATA.cards || []).filter(c => cardQueryHit(c, q)).length,
            models: (DATA.models || []).filter(m => modelQueryHit(m, q)).length,
            exps: (DATA.experiments || []).filter(e => expQueryHit(e, q)).length,
            envs: (((DATA.compiler_capabilities || {}).env_entries) || []).filter(ev => envQueryHit(ev, q)).length
          });
        }
      })
    );
    const searchEl = document.getElementById("globalSearch");
    searchEl.addEventListener("input", () => {
      state.q = (searchEl.value || "").trim().toLowerCase();
      renderAllFiltered({ openDropdown: true });
    });
    searchEl.addEventListener("focus", () => {
      if (state.q) renderSearchDropdown(true);
    });
    searchEl.addEventListener("keydown", e => {
      if (e.key === "Enter" && state.q) {
        e.preventDefault();
        closeSearchDropdown();
        const q = state.q;
        if ((DATA.recipes || []).some(r => recipeQueryHit(r, q))) switchView("recipes");
        else if ((DATA.cards || []).some(c => cardQueryHit(c, q))) switchView("cards");
        else if ((((DATA.compiler_capabilities || {}).env_entries) || []).some(ev => envQueryHit(ev, q))) switchView("compiler");
        else if ((DATA.models || []).some(m => modelQueryHit(m, q))) switchView("families");
        else if ((DATA.experiments || []).some(x => expQueryHit(x, q))) switchView("history");
        renderAllFiltered({ openDropdown: false });
      }
    });
    document.getElementById("btnClearSearch").addEventListener("click", clearGlobalSearch);
    document.getElementById("btnClearSearchStrip").addEventListener("click", clearGlobalSearch);
    document.addEventListener("click", e => {
      const wrap = document.getElementById("searchWrap");
      if (wrap && !wrap.contains(e.target)) closeSearchDropdown();

      const target = e.target && e.target.closest ? e.target : null;
      if (!target) return;

      const copyEl = target.closest("[data-copy-key]");
      if (copyEl) {
        e.stopPropagation();
        const k = copyEl.dataset.copyKey;
        if (COPY_REGISTRY.has(k)) copyText(COPY_REGISTRY.get(k), copyEl.dataset.copyMsg || "已复制到剪贴板");
        return;
      }
      const dlYamlEl = target.closest("[data-download-card-yaml]");
      if (dlYamlEl) { e.stopPropagation(); downloadCardYaml(dlYamlEl.dataset.downloadCardYaml); return; }
      const saveRevEl = target.closest("[data-save-review]");
      if (saveRevEl) { e.stopPropagation(); saveItemReview(saveRevEl.dataset.saveReview); return; }
      const remRevEl = target.closest("[data-remove-review]");
      if (remRevEl) { e.stopPropagation(); removeReview(remRevEl.dataset.removeReview); return; }
      const remDraftEl = target.closest("[data-remove-draft]");
      if (remDraftEl) { e.stopPropagation(); removeDraft(Number(remDraftEl.dataset.removeDraft)); return; }
      const closeJumpFam = target.closest("[data-close-and-jump-family]");
      if (closeJumpFam) { e.stopPropagation(); closeDrawer(); jumpToCardsFilter({ family: closeJumpFam.dataset.closeAndJumpFamily, kind: "" }); return; }
      const jumpFam = target.closest("[data-jump-family]");
      if (jumpFam) { e.stopPropagation(); jumpToCardsFilter({ family: jumpFam.dataset.jumpFamily, kind: "" }); return; }
      const briefEl = target.closest("[data-open-family-brief]");
      if (briefEl) { e.stopPropagation(); openFamilyBriefDrawer(briefEl.dataset.openFamilyBrief); return; }
      const swEl = target.closest("[data-switch-view]");
      if (swEl) { e.stopPropagation(); switchView(swEl.dataset.switchView); closeSearchDropdown(); return; }
      const recEl = target.closest("[data-open-recipe]");
      if (recEl) { e.stopPropagation(); openRecipeDrawer(recEl.dataset.openRecipe); return; }
      const cardEl = target.closest("[data-open-card]");
      if (cardEl) {
        if (cardEl.tagName === "A") e.preventDefault();
        e.stopPropagation();
        openCardDrawer(cardEl.dataset.openCard);
        return;
      }
      const modEl = target.closest("[data-open-model]");
      if (modEl) { openModelDrawer(modEl.dataset.openModel); return; }
    });
    document.getElementById("btnLiveCheck").addEventListener("click", checkLiveFreshness);
    document.getElementById("btnDismissLive").addEventListener("click", () =>
      document.getElementById("liveBanner").classList.remove("show")
    );
    document.getElementById("mfRecipeFilter").addEventListener("change", renderModelsTable);
    ["simModel", "simFamily", "simBcPath", "simPlatform"].forEach(id => {
      document.getElementById(id).addEventListener("input", renderRouteSimulator);
      document.getElementById(id).addEventListener("change", renderRouteSimulator);
    });
    document.getElementById("efFamily").addEventListener("change", renderExperimentsTable);
    document.getElementById("efStagingOnly").addEventListener("change", renderExperimentsTable);

    ["dcKind", "dcId", "dcTitle", "dcFamilies", "dcBottleneck", "dcEvidence", "dcTier", "dcPayload", "dcEffect"].forEach(id => {
      document.getElementById(id).addEventListener("input", updateDraftPreview);
      document.getElementById(id).addEventListener("change", updateDraftPreview);
    });
    document.getElementById("btnAddDraftCard").addEventListener("click", () => {
      const d = buildDraftYaml();
      state.workbench.draft_cards.push(d);
      saveWorkbench();
      renderManageView();
      showToast(`已将 ${d.id} 加入待入库草稿队列`);
    });
    document.getElementById("btnCopyDraftYaml").addEventListener("click", () =>
      copyText(buildDraftYaml().yaml_text, "已复制新建卡片 YAML")
    );
    document.getElementById("btnDownloadDraftYaml").addEventListener("click", () => {
      const d = buildDraftYaml();
      downloadFile(`${d.id}.yaml`, d.yaml_text, "text/yaml;charset=utf-8");
    });
    document.getElementById("btnExportActions").addEventListener("click", () => {
      const today = new Date().toISOString().slice(0, 10);
      downloadFile(`kb_review_actions_${today}.json`, JSON.stringify(buildActionsPayload(), null, 2) + "\n", "application/json;charset=utf-8");
      showToast("已导出管理变更单 JSON");
    });
    document.getElementById("btnCopyActions").addEventListener("click", () =>
      copyText(JSON.stringify(buildActionsPayload(), null, 2), "已复制变更单 JSON")
    );
    document.getElementById("btnClearActions").addEventListener("click", () => {
      state.workbench = { reviews: {}, draft_cards: [] };
      try { localStorage.removeItem(STORAGE_KEY); } catch (_) {}
      updateManageBadge();
      renderManageView();
      renderRecipesTable();
      renderCardsView();
      showToast("已清空本地审阅草稿");
    });
  }

  boot();
})();
"""


def render_portal_html(*, json_blob: str, title: str = "AKO Shared Knowledge Base Portal") -> str:
    """Assemble the complete standalone, zero-dependency HTML string."""
    safe_title = _html.escape(title, quote=True)
    safe_blob = (
        json_blob.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("<script", "<\\u0073cript")
        .replace("<SCRIPT", "<\\u0053CRIPT")
    )
    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"zh-CN\">\n"
        "<head>\n"
        "  <meta charset=\"utf-8\" />\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n"
        f"  <title>{safe_title}</title>\n"
        f"  <style>{PORTAL_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        f"{PORTAL_BODY}\n"
        f"<script>window.PORTAL_DATA = {safe_blob};</script>\n"
        f"<script>{PORTAL_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )
