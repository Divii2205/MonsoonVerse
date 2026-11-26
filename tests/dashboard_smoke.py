"""Headless dashboard check (needs a running server): first visit with the tour, then every tab and main button.
Not collected by pytest (no test_ prefix); run with:  python tests/dashboard_smoke.py"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")

# first visit: the tour opens; click Next through to the end
at = AppTest.from_file(APP, default_timeout=120).run()
assert not at.exception, at.exception
steps = 0
while any(b.key == "tour_next" for b in at.button):
    nxt = next(b for b in at.button if b.key == "tour_next")
    if "Start exploring" in nxt.label:
        nxt.click().run(); break
    nxt.click().run(); steps += 1
    assert not at.exception, at.exception
print("tour clicked through", steps + 1, "steps; tour_done =", at.session_state["tour_done"])

for key in ("wi_run", "chk_zero", "chk_fly", "unc_run"):
    btn = next(b for b in at.button if b.key == key)
    btn.click().run()
    assert not at.exception, (key, at.exception)
    print("clicked:", btn.label)
print("success boxes:", [s.value[:90] for s in at.success])
print("DASHBOARD OK")
