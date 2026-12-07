"""Audit the four samples (make_samples.py) and save what IDF would receive
for each as `result.json` beside its package. Uses the model AI_PROVIDER
names in .env - with Claude, about a third of a US cent for all four.

    .venv/Scripts/python.exe samples/run_samples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "scripts"))

from audit import find_files                                                     # noqa: E402
from idf import usage                                                            # noqa: E402
from idf.audit import answer_body, run                                           # noqa: E402
from idf.checks import decide                                                    # noqa: E402
from idf.package import parse                                                    # noqa: E402

SAMPLES = ("certification_accept", "certification_reject", "program_accept", "program_reject")


def main() -> None:
    for name in sys.argv[1:] or SAMPLES:
        folder = HERE / name
        package = parse(json.loads((folder / "package.json").read_text(encoding="utf-8")))
        with usage.metered() as meter:
            result = run(package, find_files(package, folder))
        body = answer_body(result)
        (folder / "result.json").write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== {name}: {body['status'].upper()} {body['score']}  (cost ${meter.summary().get('cost_usd', 0)})")
        for check in body["checks"]:
            print(f"  {check['check_type']:<26} {check['status']:<17} {check['score']:>3}  {check['details'][:150]}")
        for item in body.get("evidence", []):
            print(f"  file {item['id']}: {item.get('status')} {item.get('score')} - {str(item.get('ai_note') or '')[:120]}")


if __name__ == "__main__":
    main()
