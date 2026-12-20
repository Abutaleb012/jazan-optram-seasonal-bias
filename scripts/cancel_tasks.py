"""Cancel queued Earth Engine tasks whose name starts with a given prefix.

Usage:  python cancel_tasks.py --project urban-heat-island-jazan --prefix jazan_optram_sunnorm_
Only tasks waiting in the queue (READY) are cancelled; running and finished tasks are left alone.
Add --dry-run to list what would be cancelled without cancelling anything.
"""
import argparse
from collections import Counter
import ee

p = argparse.ArgumentParser()
p.add_argument("--project", required=True)
p.add_argument("--prefix", required=True)
p.add_argument("--dry-run", action="store_true")
a = p.parse_args()
ee.Initialize(project=a.project)

tasks = ee.data.getTaskList()
mine = [t for t in tasks if t.get("description", "").startswith(a.prefix)]
print("Tasks with this prefix, by state:", dict(Counter(t["state"] for t in mine)))
todo = [t for t in mine if t["state"] == "READY"]
for t in todo:
    if not a.dry_run:
        ee.data.cancelTask(t["id"])
print(("Would cancel" if a.dry_run else "Cancelled"), len(todo), "queued tasks.")
left = Counter(t["state"] for t in tasks if t["state"] in ("READY", "RUNNING") and not (t in todo and not a.dry_run))
print("Still queued or running in the project:", dict(left))
