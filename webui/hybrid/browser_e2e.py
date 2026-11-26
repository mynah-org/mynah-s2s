"""Optional real-browser mic smoke test for the local WebUI.

Chromium receives a deterministic WAV through its fake capture device, so the
test never opens a user's microphone. Playwright is optional and is not part
of the normal Python suite.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit


def metric_number(text: str) -> float | None:
    try:
        return float(str(text).split()[0])
    except (TypeError, ValueError, IndexError):
        return None


async def run(url: str, audio: Path, timeout_ms: int, insecure: bool, language: str | None,
              expect_dialogue: bool, min_input_ratio: float = 0.0, max_first_ms: float | None = None) -> dict:
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:  # pragma: no cover - operator-only command
        raise SystemExit("install optional browser deps: pip install playwright && playwright install chromium") from exc
    if not audio.is_file():
        raise SystemExit(f"fake mic audio does not exist: {audio}")
    console, page_errors = [], []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={audio.resolve()}",
        ])
        context = await browser.new_context(ignore_https_errors=insecure)
        parsed = urlsplit(url)
        await context.grant_permissions(["microphone"], origin=f"{parsed.scheme}://{parsed.netloc}")
        page = await context.new_page()
        page.on("console", lambda msg: console.append(f"{msg.type}: {msg.text}"))
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))
        await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        hybrid = await page.locator("#orb").count() > 0
        result = {"url": page.url, "page": "hybrid" if hybrid else "lab"}
        if hybrid:
            if language:
                await page.locator("#lang").select_option(language)
            await page.locator("#orb").click(timeout=timeout_ms)
            await page.locator("#act").get_by_text("Microphone", exact=False).wait_for(timeout=timeout_ms)
            if expect_dialogue:
                await page.locator("#act").get_by_text("Your turn ended", exact=False).wait_for(timeout=timeout_ms)
                await page.locator("#act").get_by_text("Agent speaking", exact=False).wait_for(timeout=timeout_ms)
            result["mic_note"] = await page.locator("#orbSub").inner_text()
            result["activity"] = await page.locator("#act").inner_text()
            result["metrics"] = {key: await page.locator(f"#{key}").inner_text()
                                 for key in ("mFirst", "mTurns", "mTools")}
            result["input_ratio"] = metric_number(await page.locator("#orb").get_attribute("data-input-ratio"))
            if expect_dialogue:
                turns = metric_number(result["metrics"]["mTurns"]) or 0
                first = metric_number(result["metrics"]["mFirst"])
                if turns < 1 or first is None:
                    raise AssertionError(f"dialogue metrics incomplete: {result['metrics']}")
                if min_input_ratio > 0 and (result["input_ratio"] is None or result["input_ratio"] < min_input_ratio):
                    raise AssertionError(f"input ratio too low: {result['input_ratio']}")
                if max_first_ms is not None and first > max_first_ms:
                    raise AssertionError(f"first audio too slow: {first} ms")
        else:
            await page.locator("#connectButton").click(timeout=timeout_ms)
            await page.locator("#micButton:not([disabled])").wait_for(timeout=timeout_ms)
            await page.locator("#micButton").click(timeout=timeout_ms)
            await page.locator("#micNote").get_by_text("Microphone active", exact=False).wait_for(timeout=timeout_ms)
            result["mic_note"] = await page.locator("#micNote").inner_text()
            result["activity"] = await page.locator("#activityList").inner_text()
        result["console_errors"] = [line for line in console if line.startswith("error:")]
        result["page_errors"] = page_errors
        await browser.close()
        if result["console_errors"] or result["page_errors"]:
            raise AssertionError(json.dumps(result, ensure_ascii=False))
        return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=20_000)
    ap.add_argument("--insecure", action="store_true")
    ap.add_argument("--language", help="hybrid page language, e.g. it")
    ap.add_argument("--expect-dialogue", action="store_true", help="wait for one ASR turn and first agent audio")
    ap.add_argument("--min-input-ratio", type=float, default=0.0)
    ap.add_argument("--max-first-ms", type=float, default=None)
    args = ap.parse_args()
    try:
        print(json.dumps(asyncio.run(run(args.url, args.audio, args.timeout, args.insecure, args.language,
                                      args.expect_dialogue, args.min_input_ratio, args.max_first_ms)),
                         ensure_ascii=False, indent=2))
    except Exception as exc:  # noqa: BLE001 - command-line smoke test reports browser failures
        print(f"browser e2e failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
