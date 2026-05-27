"""Phase 1 — Generate P(target | room_type) co-occurrence tables via DeepSeek.

For each (target, room_type) cell we ask the LLM 3 times for the probability,
average, then row-normalize. Outputs JSON + LaTeX table.

Run: DEEPSEEK_API_KEY=sk-... python tools/p1_gen_cooccur_table.py
"""

from __future__ import annotations
import os
import json
import re
import time
from pathlib import Path
from openai import OpenAI

ROOMS = ["kitchen", "bedroom", "bathroom", "living_room",
         "dining_room", "hallway", "office", "other"]
HM3D_TARGETS = ["chair", "bed", "plant", "toilet", "tv_monitor", "sofa"]
# MP3D 21 categories (per habitat-lab v0.3.1 ObjectNav config)
MP3D_TARGETS = [
    "chair", "table", "picture", "cabinet", "cushion", "sofa", "bed",
    "chest_of_drawers", "plant", "sink", "toilet", "stool", "towel",
    "tv_monitor", "shower", "bathtub", "counter", "fireplace", "gym_equipment",
    "seating", "clothes",
]
N_REPEAT = 3
OUT_DIR = Path("/home/yangz/Nav/CAC/ApexNav/llm/answers")
LATEX_DIR = Path("/home/yangz/Nav/CAC/ApexNav/tools/p1_outputs")

PROMPT = (
    "In a typical residential home, what is the probability that a {target} "
    "is located in a {room_type}? Respond with ONLY a single decimal number "
    "between 0 and 1 (e.g. 0.42). No explanation."
)


def parse_prob(text: str) -> float:
    """Pull the first float in [0,1] out of an LLM response."""
    m = re.search(r"([01](?:\.\d+)?|0?\.\d+)", text.strip())
    if not m:
        return float("nan")
    v = float(m.group(1))
    return max(0.0, min(1.0, v))


def query(client: OpenAI, target: str, room: str) -> float:
    """Average N_REPEAT independent LLM calls."""
    vals = []
    for _ in range(N_REPEAT):
        try:
            resp = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user",
                           "content": PROMPT.format(target=target, room_type=room)}],
                temperature=0.0,
            )
            v = parse_prob(resp.choices[0].message.content)
            if not (v != v):  # not nan
                vals.append(v)
        except Exception as e:
            print(f"   ! LLM err for ({target}, {room}): {e}")
        time.sleep(0.15)
    return float(sum(vals) / max(len(vals), 1)) if vals else 0.0


def build_table(client: OpenAI, targets: list[str]) -> dict:
    """Returns {target: {room_type: P(target|room_type)}} row-normalized."""
    table: dict[str, dict[str, float]] = {}
    for t in targets:
        row: dict[str, float] = {}
        for r in ROOMS:
            p = query(client, t, r)
            row[r] = p
            print(f"   {t:14s} | {r:13s} -> {p:.3f}")
        # Row-normalize so P(t|c) summed over c equals 1 (interpretation:
        # given an arbitrary residential room, what is its type distribution
        # weighted by how likely target lives there). This matches the plan.
        s = sum(row.values())
        if s > 0:
            row = {k: v / s for k, v in row.items()}
        table[t] = row
    return table


def write_latex(table: dict, targets: list[str], out_path: Path, dataset: str):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = " & ".join([dataset] + [r.replace("_", " ") for r in ROOMS])
    lines = ["\\begin{tabular}{l" + "c" * len(ROOMS) + "}",
             "\\toprule",
             header + " \\\\",
             "\\midrule"]
    for t in targets:
        row = table[t]
        cells = [f"{row[r]:.2f}" for r in ROOMS]
        lines.append(t.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out_path.write_text("\n".join(lines))
    print(f"   LaTeX -> {out_path}")


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY not set in environment")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_DIR.mkdir(parents=True, exist_ok=True)

    for name, tgts in [("hm3d", HM3D_TARGETS), ("mp3d", MP3D_TARGETS)]:
        print(f"[p1] === building cooccur for {name} ({len(tgts)} targets) ===")
        t0 = time.time()
        table = build_table(client, tgts)
        elapsed = time.time() - t0

        out_json = OUT_DIR / f"cooccur_table_{name}.json"
        out_json.write_text(json.dumps(
            {"rooms": ROOMS, "table": table}, indent=2, ensure_ascii=False))
        print(f"[p1] JSON -> {out_json}  ({elapsed:.0f}s)")
        write_latex(table, tgts, LATEX_DIR / f"cooccur_{name}.tex", name.upper())

        # Sanity check
        bed_bedroom = table.get("bed", {}).get("bedroom", 0)
        toilet_bath = table.get("toilet", {}).get("bathroom", 0)
        print(f"[p1] sanity: P(bed|bedroom)={bed_bedroom:.3f}, "
              f"P(toilet|bathroom)={toilet_bath:.3f}")

    print("[p1] done")


if __name__ == "__main__":
    main()
