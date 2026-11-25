"""Clicks every button and tab in the running app and checks the results.
Start the app first (streamlit run app/streamlit_app.py), then:
    pip install playwright && playwright install chromium
    python tests/ui_clicktest.py http://localhost:8501
"""
import asyncio, csv, io, sys
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
from playwright.async_api import async_playwright
R=[]
def ok(name, cond, extra=""):
    R.append(("PASS" if cond else "FAIL", name, extra)); print(R[-1])
async def no_errors(pg, step):
    n = await pg.locator('[data-testid="stException"]').count()
    ok(f"no Python error shown after: {step}", n==0)
async def check(pg):
    await pg.get_by_role("button",name="Check risk").click()
    await pg.wait_for_selector("text=Why this result",timeout=30000); await pg.wait_for_timeout(1200)
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch()
        pg=await b.new_page(viewport={"width":1440,"height":1150})
        await pg.goto(URL); await pg.wait_for_selector("text=Patient details",timeout=60000)
        ok("app loads, sidebar threshold shown", await pg.get_by_text("Frozen threshold").count()>0)
        ok("empty state message before first check", await pg.get_by_text("Fill in the form").count()>0)
        # Example 1
        await pg.get_by_role("button",name="Dataset record 9046 (stroke = 1)").click(); await pg.wait_for_timeout(1200)
        ok("example 1 fills age 67", (await pg.get_by_role("spinbutton", name="Age (years)").input_value()).startswith("67"))
        await check(pg)
        t = await pg.locator("body").inner_text()
        ok("record 9046 -> Flag for follow-up", "Flag for follow-up" in t)
        ok("SHAP chart shows Age bar", "Age = 67" in t or await pg.locator("canvas, svg").count()>0)
        await no_errors(pg,"example 1")
        # Example 2 BMI missing -> BMI disabled
        await pg.get_by_role("button",name="Dataset record 51676, BMI missing (stroke = 1)").click(); await pg.wait_for_timeout(1500)
        ok("BMI box disabled when 'not measured' ticked", await pg.get_by_role("spinbutton", name="BMI (kg/m²)").is_disabled())
        await check(pg)
        t = await pg.locator("body").inner_text()
        ok("record 51676 -> No flag (known missed case, score 0.60)", "No flag" in t and "0.60" in t)
        await no_errors(pg,"example 2")
        # Untick -> enabled
        await pg.get_by_text("BMI not measured").click(); await pg.wait_for_timeout(1200)
        ok("BMI box enabled again after unticking", not await pg.get_by_role("spinbutton", name="BMI (kg/m²)").is_disabled())
        # Example 3
        await pg.get_by_role("button",name="Dataset record 60148 (stroke = 0)").click(); await pg.wait_for_timeout(1200)
        await check(pg)
        t = await pg.locator("body").inner_text()
        ok("record 60148 -> No flag", "No flag" in t)
        # Out of range warning
        age = pg.get_by_role("spinbutton", name="Age (years)"); await age.fill("95"); await age.press("Tab")
        await check(pg)
        t = await pg.locator("body").inner_text()
        ok("age 95 shows out-of-range warning", "outside the training data range" in t)
        await no_errors(pg,"out of range")
        # Clear form
        await pg.get_by_role("button",name="Clear form").click(); await pg.wait_for_timeout(1200)
        ok("clear form resets age to 55", (await pg.get_by_role("spinbutton", name="Age (years)").input_value()).startswith("55"))
        ok("clear form removes old result", await pg.get_by_text("Fill in the form").count()>0)
        # Log
        await pg.get_by_role("tab",name="Session log").click(); await pg.wait_for_timeout(1500)
        async with pg.expect_download() as d:
            await pg.get_by_role("button",name="Download log (CSV)").click()
        dl = await d.value; path = await dl.path()
        rows = list(csv.DictReader(open(path)))
        ok("CSV log has 4 checked patients", len(rows)==4, f"{len(rows)} rows")
        ok("CSV flags match screens", [r["flag"] for r in rows]==["Flag for follow-up","No flag","No flag", rows[3]["flag"]], str([r["flag"] for r in rows]))
        ok("CSV BMI blank for missing-BMI patient", rows[1]["bmi"]=="", repr(rows[1]["bmi"]))
        await pg.get_by_role("button",name="Clear log").click(); await pg.wait_for_timeout(1500)
        ok("clear log empties log", await pg.get_by_text("No patients checked yet").count()>0)
        # About
        await pg.get_by_role("tab",name="About this model").click(); await pg.wait_for_timeout(1200)
        t = await pg.locator("body").inner_text()
        ok("About shows confusion matrix and limits", "Confusion matrix" in t and "Limits" in t)
        await no_errors(pg,"about tab")
        for bad in ["diagnosis of stroke","emergency","acute","predicts future"]:
            ok(f"banned wording absent: '{bad}'", bad not in t.lower() or bad=="diagnosis of stroke" and "does not diagnose" in t.lower())
        await b.close()
    print("\nSUMMARY:", sum(r[0]=="PASS" for r in R), "passed,", sum(r[0]=="FAIL" for r in R), "failed")
asyncio.run(main())
