"""Create a Zenodo deposit for the proving paper and publish it.

Reads the access token from the ZENODO_TOKEN environment variable
(create one at https://zenodo.org/account/settings/applications/tokens/
with the `deposit:write` and `deposit:actions` scopes).

Usage:
    ZENODO_TOKEN=... .venv/Scripts/python.exe scripts/upload_zenodo.py draft
    ZENODO_TOKEN=... .venv/Scripts/python.exe scripts/upload_zenodo.py publish <deposition_id>
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://zenodo.org/api/deposit/depositions"

TITLE = (
    "The Finishing Floor: Separating Automation from Model Contribution "
    "in Frozen-Prover Proof Search"
)
DESCRIPTION = (
    "Frozen neural provers are evaluated by pass@K, and the misses are read "
    "as capability gaps. A miss has two very different parts: goals that "
    "automation could have closed without the model, and goals whose draft "
    "the model almost proved. We measure both from stored samples, at zero "
    "additional sampling, with an empty-draft control - the finishing floor. "
    "On FormalMATH-Lite easy (55 theorems, a local Goedel-Prover-V2-8B), "
    "best-of-8 proves 39 and the floor alone proves 38 with no model calls; "
    "finishing the model's failed drafts closes 2 more, for 48/55 (exact "
    "McNemar p = 0.0039). On miniF2F (244) the floor closes 2 of 84 misses, "
    "one beyond a one-level proof-DAG arm (160 to 165, p = 0.062), for a "
    "union of 166/244. A protocol audit explains the thin floor: in 56 "
    "failed chat-protocol draws, 27 contained no code block and 17 were "
    "bare sorry bodies. A zero-draw audit of the DAG's near-misses shows "
    "33 of 53 proved children quantify implicitly over the root's variables; "
    "lifting repairs 47 of 53, three zero-draw composers close none of the "
    "17, and 102 model draws convert 2 - each by a fresh proof that never "
    "names a child. The binding constraint is what the planner proposes, "
    "not how it is assembled. Includes the five result figures and the "
    "figure-generation script."
)

FILES = [
    # local build of the manuscript (not tracked in the repository)
    ROOT / "paper" / "paper.pdf",
    ROOT / "docs" / "figures" / "fig1_automation_gradient.png",
    ROOT / "docs" / "figures" / "fig2_partition.png",
    ROOT / "docs" / "figures" / "fig3_composition_funnel.png",
    ROOT / "docs" / "figures" / "fig4_protocol_audit.png",
    ROOT / "docs" / "figures" / "fig5_minif2f_policies.png",
]

METADATA = {
    "title": TITLE,
    "upload_type": "publication",
    "publication_type": "preprint",
    "description": DESCRIPTION,
    "creators": [{"name": "Mousavi, Sina"}],
    "keywords": [
        "automated theorem proving",
        "Lean 4",
        "large language models",
        "best-of-K evaluation",
        "proof search",
    ],
    "license": "cc-by-4.0",
    "related_identifiers": [
        {
            "identifier": "https://github.com/user4072/User4072sHarness",
            "relation": "isSupplementTo",
            "resource_type": "dataset",
        }
    ],
}


def api_call(method: str, url: str, token: str, **kwargs) -> dict:
    request = urllib.request.Request(url, method=method, **kwargs)
    request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise SystemExit(f"HTTP {exc.code} at {url}:\n{body[:2000]}") from exc


def create_draft(token: str) -> None:
    payload = json.dumps({"metadata": METADATA}).encode("utf-8")
    dep = api_call(
        "POST", API, token,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    dep_id = dep["id"]
    bucket = dep["links"]["bucket"]
    for path in FILES:
        if not path.exists():
            raise SystemExit(f"missing file: {path}")
        name = path.name
        with open(path, "rb") as fh:
            api_call(
                "POST", f"{bucket}/{name}?name={name}", token,
                data=fh.read(),
                headers={"Content-Type": "application/octet-stream"},
            )
        print("uploaded", name)
    print("draft created: id", dep_id)
    print("review:", f"https://zenodo.org/deposit/{dep_id}")
    print("publish with: python scripts/upload_zenodo.py publish", dep_id)


def publish(token: str, dep_id: str) -> None:
    url = f"{API}/{dep_id}/actions/publish"
    dep = api_call("POST", url, token, data=b"")
    doi = dep.get("doi") or dep["latest_draft"]["doi"]
    print("PUBLISHED. DOI:", doi)
    print("record:", dep.get("links", {}).get("latest_html", "https://zenodo.org/records"))


def main() -> None:
    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        raise SystemExit("set ZENODO_TOKEN (deposit:write + deposit:actions)")
    if len(sys.argv) < 2 or sys.argv[1] == "draft":
        create_draft(token)
    elif sys.argv[1] == "publish" and len(sys.argv) == 3:
        publish(token, sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
