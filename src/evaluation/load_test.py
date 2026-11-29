"""Step 49: performance efficiency. Opens the Student page in many real (headless) browser sessions at the
same time and measures (1) how long the page takes to show the rooms and (2) how long a recommendation takes.
Streamlit talks to the browser over a WebSocket, so HTTP-only tools like Locust cannot trigger the app's code.

Usage (run on your laptop):
  python src/evaluation/load_test.py cloud  https://<your-app>.streamlit.app 1 10 25 50
  python src/evaluation/load_test.py laptop http://localhost:8501 1 10 25 50
Results are added to results/load_test_<setup>.csv after each level. Clear the soft reservations on the
Administrator page after each run, because every simulated user adds one.
"""
import asyncio
import os
import re
import sys
import time

import pandas as pd
from playwright.async_api import async_playwright

SETUP = sys.argv[1] if len(sys.argv) > 1 else "laptop"
URL = sys.argv[2].rstrip("/") if len(sys.argv) > 2 else "http://localhost:8501"
LEVELS = [int(x) for x in sys.argv[3:]] or [1, 10, 25, 50]
USERS_PER_BROWSER = 5          # several browser processes so the laptop itself is not the bottleneck
STAGGER_S = 0.2                # users arrive 0.2 s apart, like people clicking a shared link
TIMEOUT_MS = 120_000
OUT = f"results/load_test_{SETUP}.csv"
DONE = re.compile("Best rooms for|Every suitable room|No room matches")


async def app_root(page):
    """Streamlit Community Cloud shows the app inside an iframe; look inside it when there is one."""
    if "streamlit.app" not in URL:
        return page
    sel = "iframe[title='streamlitApp'], iframe[src*='/~/+/']"
    try:
        await page.locator(sel).first.wait_for(timeout=10_000)
        return page.frame_locator(sel).first
    except Exception:                            # no wrapper iframe: running locally
        return page


async def one_user(browser, level, user, rows):
    await asyncio.sleep(user * STAGGER_S)
    ctx = await browser.new_context()
    page = await ctx.new_page()
    row = {"setup": SETUP, "users": level, "user": user, "page_s": None, "recommend_s": None, "error": ""}
    try:
        t0 = time.perf_counter()
        await page.goto(f"{URL}/Student", timeout=TIMEOUT_MS)
        root = await app_root(page)
        await root.get_by_text("Rooms right now").wait_for(timeout=TIMEOUT_MS)
        row["page_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        await root.get_by_role("button", name="Recommend rooms").click(timeout=TIMEOUT_MS)
        await root.get_by_text(DONE).first.wait_for(timeout=TIMEOUT_MS)
        row["recommend_s"] = time.perf_counter() - t1
    except Exception as e:                       # a timeout or page error counts as a failed session
        row["error"] = type(e).__name__
    finally:
        rows.append(row)
        await ctx.close()


async def main():
    os.makedirs("results", exist_ok=True)
    async with async_playwright() as p:
        for level in LEVELS:
            print(f"{level} simultaneous users...", flush=True)
            n_browsers = max(1, -(-level // USERS_PER_BROWSER))
            browsers = [await p.chromium.launch() for _ in range(n_browsers)]
            rows = []
            await asyncio.gather(*[one_user(browsers[u % n_browsers], level, u, rows) for u in range(level)])
            for b in browsers:
                await b.close()
            d = pd.DataFrame(rows)
            d.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            ok = (d["error"] == "").mean() * 100
            print(f"   success {ok:.0f}%, page median {d['page_s'].median():.2f} s, "
                  f"recommendation median {d['recommend_s'].median():.2f} s", flush=True)
            await asyncio.sleep(15)                # let the server settle between levels

    d = pd.read_csv(OUT)
    d["error"] = d["error"].fillna("")
    s = d.groupby("users").agg(
        sessions=("user", "size"), failures=("error", lambda e: int((e != "").sum())),
        page_median_s=("page_s", "median"), page_p95_s=("page_s", lambda x: x.quantile(0.95)),
        rec_median_s=("recommend_s", "median"), rec_p95_s=("recommend_s", lambda x: x.quantile(0.95)))
    s["success_%"] = (1 - s["failures"] / s["sessions"]) * 100
    print(f"\nAll runs in {OUT}:")
    print(s.round(2).to_string())


if __name__ == "__main__":
    asyncio.run(main())
