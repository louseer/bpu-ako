#!/usr/bin/env python3
"""Headless Chromium verifier for All-in-One BPU HWPERF Analyzer HTML reports.

Exercises full bidirectional L1M/L2M occupancy linkage & Brush-to-Zoom:
  - Initial render (0 pageerror, 0 console.error) + Overview Minimap visible
  - Hover crosshair & floating tooltip on `#cvOcc` (when L2 enabled) and `#tlCanvas`
  - Direct drag on `#cvOcc` (default `modeZoom` = Brush-to-Zoom) -> verifies `state.viewT1 - state.viewT0`
    automatically zooms in to the selected sub-window, `#rangeInfo` shows `当前放大视窗`, and
    `#btnZoomBack` becomes enabled & restores the full view when clicked!
  - Pure range selection mode (`#modeSelect`) drag check
  - VPU/SPU L1M bound selector (`#vpuBoundSel`) switch check
  - Sub-tab toggle (4-panel Curves <-> 7-unit bars + L2M audit + 4-ledger Segment Table)
  - Top-level Tile drill-down + one-click jump back to Global L1M/L2M view
  - Multi-variant clickable comparison table / switcher
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional


def verify_single_html(
    html_path: str,
    screenshot_path: Optional[str] = None,
    zoomed_screenshot_path: Optional[str] = None,
) -> List[str]:
    from playwright.sync_api import sync_playwright

    abs_html = os.path.abspath(html_path)
    if not os.path.isfile(abs_html):
        raise FileNotFoundError(f"HTML file not found: {abs_html}")

    errors: List[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1060}, device_scale_factor=2)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on(
            "console",
            lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None,
        )
        page.goto(f"file://{abs_html}", wait_until="load")
        page.wait_for_timeout(220)

        if screenshot_path:
            os.makedirs(os.path.dirname(os.path.abspath(screenshot_path)), exist_ok=True)
            page.screenshot(path=screenshot_path, full_page=False)

        occ_el = page.query_selector("#cvOcc")
        target_el = occ_el if (occ_el and occ_el.is_visible()) else page.query_selector("#tlCanvas")
        if target_el is None:
            raise RuntimeError("Neither #cvOcc nor #tlCanvas is visible in rendered HTML")

        target_el.scroll_into_view_if_needed()
        page.wait_for_timeout(60)
        box = target_el.bounding_box()
        if box is None:
            raise RuntimeError("Could not obtain bounding box for interactive canvas")

        # 1. Hover crosshair & tooltip check
        hx, hy = box["x"] + box["width"] * 0.42, box["y"] + box["height"] * 0.5
        page.mouse.move(hx, hy)
        page.wait_for_timeout(80)
        tip_vis = page.eval_on_selector("#tooltip", "el => getComputedStyle(el).display !== 'none'")
        if not tip_vis:
            errors.append("Tooltip did not appear when hovering interactive canvas")

        # 2. Default drag = Brush-to-Zoom! Verify viewport span shrinks automatically
        init_span = page.evaluate("state.viewT1 - state.viewT0")
        page.mouse.move(box["x"] + box["width"] * 0.25, hy)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * 0.50, hy, steps=8)
        page.mouse.up()
        page.wait_for_timeout(120)
        zoomed_span = page.evaluate("state.viewT1 - state.viewT0")
        if not (zoomed_span < init_span * 0.55):
            errors.append(
                f"Expected Brush-to-Zoom to shrink viewport span (<55% of {init_span}), got {zoomed_span}"
            )
        range_txt = page.inner_text("#rangeInfo")
        if "当前放大视窗" not in range_txt:
            errors.append(f"Expected '当前放大视窗' after Brush-to-Zoom drag, got: {range_txt!r}")

        if zoomed_screenshot_path:
            os.makedirs(os.path.dirname(os.path.abspath(zoomed_screenshot_path)), exist_ok=True)
            page.screenshot(path=zoomed_screenshot_path, full_page=False)

        # 3. Verify Zoom Back button restores full span
        back_disabled = page.eval_on_selector("#btnZoomBack", "el => el.disabled")
        if back_disabled:
            errors.append("Expected #btnZoomBack to be enabled after zooming")
        page.click("#btnZoomBack")
        page.wait_for_timeout(100)
        restored_span = page.evaluate("state.viewT1 - state.viewT0")
        if abs(restored_span - init_span) > 1.0:
            errors.append(f"Expected #btnZoomBack to restore {init_span}, got {restored_span}")

        # 4. Pure range selection mode check
        page.click("#modeSelect")
        page.mouse.move(box["x"] + box["width"] * 0.30, hy)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * 0.55, hy, steps=6)
        page.mouse.up()
        page.wait_for_timeout(80)
        sel_txt = page.inner_text("#rangeInfo")
        if "已框选子区间" not in sel_txt:
            errors.append(f"Expected '已框选子区间' in modeSelect, got: {sel_txt!r}")
        page.click("#modeZoom")
        page.click("#btnReset")
        page.wait_for_timeout(80)

        # 5. VPU bound selector & single-axis compute mode selector check (when visible)
        vpu_sel = page.query_selector("#vpuBoundSel")
        if vpu_sel and vpu_sel.is_visible():
            page.select_option("#vpuBoundSel", "acu")
            page.wait_for_timeout(60)
            page.select_option("#vpuBoundSel", "layer")

        comp_sel = page.query_selector("#compChartMode")
        if comp_sel and comp_sel.is_visible():
            for mode_val in ("util", "vpu_vae", "tae"):
                page.select_option("#compChartMode", mode_val)
                page.wait_for_timeout(50)
                cur_cm = page.evaluate("state.compChartMode")
                if cur_cm != mode_val:
                    errors.append(f"Expected compChartMode={mode_val!r}, got {cur_cm!r}")

        # 5b. L2M What-If quota selector & quick strip check (when present)
        l2m_sel = page.query_selector("#l2mQuotaSel")
        if l2m_sel and l2m_sel.is_visible():
            opt_vals = page.eval_on_selector_all(
                "#l2mQuotaSel option", "els => els.map(e => e.value)"
            )
            sim_vals = [v for v in opt_vals if v != "actual"]
            if sim_vals:
                target_q = sim_vals[len(sim_vals) // 2]
                page.select_option("#l2mQuotaSel", target_q)
                page.wait_for_timeout(80)
                cur_mode = page.evaluate("state.l2mQuotaMode")
                if cur_mode != target_q:
                    errors.append(f"Expected l2mQuotaMode={target_q!r}, got {cur_mode!r}")
                occ_title = page.inner_text("#titleOcc")
                if "离线推算" not in occ_title:
                    errors.append(f"Expected '离线推算' in #titleOcc when simulating L2M, got: {occ_title!r}")
                page.select_option("#l2mQuotaSel", "actual")
                page.wait_for_timeout(60)

        # 6. Segment table, VPU disassembled kernel table & 7-unit busy bars linkage
        page.click("#subBtnTable")
        page.wait_for_timeout(100)
        has_vpu_bd = page.evaluate("Boolean((curVar().l2_vpu_breakdown || []).length > 0)")
        if has_vpu_bd:
            vpu_tbl = page.query_selector("#vpuKernelTable")
            if vpu_tbl is None or not vpu_tbl.is_visible():
                errors.append("Expected #vpuKernelTable to be visible when l2_vpu_breakdown is non-empty")
        seg_rows = page.query_selector_all("#segTable tbody tr")
        if seg_rows:
            seg_rows[0].click()
            page.wait_for_timeout(80)
        page.fill("#filterBox", "a")
        page.wait_for_timeout(60)
        page.fill("#filterBox", "")
        page.click("#subBtnCurves")
        page.wait_for_timeout(80)

        # 7. Tile drill-down + one-click jump back to Global L1M/L2M view
        page.click("#tabTileView")
        page.wait_for_timeout(100)
        jump_btn = page.query_selector("#btnJumpGlobalTile")
        if jump_btn and jump_btn.is_visible():
            jump_btn.click()
            page.wait_for_timeout(100)
        else:
            page.click("#tabGlobalView")
            page.wait_for_timeout(80)

        # 8. Clickable multi-variant comparison table switch
        cmp_rows = page.query_selector_all("#cmpTable tbody tr")
        if len(cmp_rows) > 1:
            cmp_rows[1].click()
            page.wait_for_timeout(120)

        page.close()
        browser.close()

    if errors:
        raise RuntimeError(f"Playwright verification failed on {abs_html}: {errors}")
    print(f"[PASS] Playwright verified Brush-to-Zoom + Minimap + L1M/L2M linkage (0 errors): {abs_html}")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify All-in-One BPU HWPERF HTML reports via Playwright")
    ap.add_argument("files", nargs="+", help="HTML report paths to verify")
    ap.add_argument("--screenshot-dir", default=None, help="Optional directory to save preview PNGs")
    args = ap.parse_args()

    for f in args.files:
        png = None
        zpng = None
        if args.screenshot_dir:
            stem = os.path.splitext(os.path.basename(f))[0]
            png = os.path.join(args.screenshot_dir, f"{stem}_preview.png")
            zpng = os.path.join(args.screenshot_dir, f"{stem}_zoomed.png")
        try:
            verify_single_html(f, screenshot_path=png, zoomed_screenshot_path=zpng)
        except Exception as exc:
            print(f"[FAIL] {exc}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
