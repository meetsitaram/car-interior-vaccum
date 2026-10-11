"""Bare Isaac Sim launch check: headless app on the RTX GPU only, a few updates, exit."""
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": 0, "physics_gpu": 0})
for _ in range(30):
    app.update()
print("[hello] isaac sim up")
app.close()
