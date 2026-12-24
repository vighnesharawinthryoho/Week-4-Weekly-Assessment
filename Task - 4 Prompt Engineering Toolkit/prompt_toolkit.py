import hashlib
import json
import os
import re
import time
from pathlib import Path

from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from pydantic import BaseModel, Field, ValidationError

BASE_DIR = Path(__file__).parent
PROMPTS_DIR = BASE_DIR / "prompts"
CACHE_DIR = BASE_DIR / ".cache"
CACHE_DIR.mkdir(exist_ok=True)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MIN_DELAY = float(os.getenv("GEMINI_MIN_DELAY", "4.5"))

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


class TicketClassification(BaseModel):
    category: str
    priority: str


class ResumeExtraction(BaseModel):
    name: str
    skills: list[str] = Field(default_factory=list)
    years_experience: int


def call_llm(
    prompt: str,
    temperature: float = 0.0,
    top_p: float | None = None,
    json_mode: bool = False,
) -> str:
    key_payload = json.dumps(
        {"model": MODEL, "prompt": prompt, "temp": temperature, "top_p": top_p, "json_mode": json_mode},
        sort_keys=True,
    )
    cache_file = CACHE_DIR / f"{hashlib.sha256(key_payload.encode()).hexdigest()}.txt"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    cfg = types.GenerateContentConfig(temperature=temperature)
    if top_p is not None:
        cfg.top_p = top_p
    if json_mode:
        cfg.response_mime_type = "application/json"

    for attempt in range(6):
        try:
            time.sleep(MIN_DELAY)
            resp = client.models.generate_content(model=MODEL, contents=prompt, config=cfg)
            text = (resp.text or "").strip()
            cache_file.write_text(text, encoding="utf-8")
            return text
        except (ClientError, ServerError) as exc:
            code = getattr(exc, "code", None)
            if code in (429, 503) and attempt < 5:
                wait = 60 if (code == 429 and attempt == 0) else 10 * (attempt + 1)
                print(f"[{code}] Transient error; sleeping {wait}s (attempt {attempt + 1}/6)...")
                time.sleep(wait)
                continue
            raise
    return ""


def parse_classification(raw: str) -> tuple[str, str]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.MULTILINE)
    try:
        obj = TicketClassification.model_validate_json(cleaned)
        return obj.category.strip(), obj.priority.strip()
    except Exception:
        cat = next((c for c in ["Billing", "Technical", "Account"] if re.search(rf"\b{c}\b", raw, re.I)), "Unknown")
        pri = next((p for p in ["High", "Medium", "Low"] if re.search(rf"\b{p}\b", raw, re.I)), "Unknown")
        return cat, pri


def validate_resume_json(raw: str) -> bool:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.MULTILINE)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list) and len(parsed) == 1:
            ResumeExtraction.model_validate(parsed[0])
            return True
        ResumeExtraction.model_validate(parsed)
        return True
    except (ValidationError, ValueError, TypeError):
        return False


def eval_classification(tickets: list[dict]) -> dict:
    print("=== Classification Accuracy (temp=0) ===")
    summary = {}
    for version, filename in [("v1", "v1_basic.txt"), ("v2", "v2_structured.txt"), ("v3", "v3_few_shot.txt")]:
        template = (PROMPTS_DIR / filename).read_text(encoding="utf-8")
        exact = 0
        rows = []
        for t in tickets:
            prompt = template.replace("{ticket}", t["text"])
            raw = call_llm(prompt, temperature=0.0)
            cat, pri = parse_classification(raw)
            ok = (cat.lower() == t["category"].lower()) and (pri.lower() == t["priority"].lower())
            exact += int(ok)
            rows.append({"id": t["id"], "expected": [t["category"], t["priority"]], "pred": [cat, pri], "ok": ok})
        pct = 100.0 * exact / len(tickets)
        summary[version] = {"correct": exact, "total": len(tickets), "accuracy_pct": round(pct, 1), "rows": rows}
        print(f"{version}: {exact}/{len(tickets)} ({pct:.1f}%)")
    return summary


def eval_cot() -> list[dict]:
    problems = [
        ("A shop sells 3 notebooks at $4 each with a 25% discount on the total. Final price?", "9"),
        ("A team has 24 tasks; 3 engineers finish 6 each. How many tasks remain?", "6"),
        ("A train travels 60 km/h for 2 hours and 80 km/h for 1 hour. Total distance?", "200"),
        ("An item costs $120, gets a 10% discount, then a $8 credit. Final amount?", "100"),
        ("4 servers handle 150 req/s each. Total capacity?", "600"),
    ]
    print("\n=== Chain-of-Thought (5 Word Problems) ===")
    out = []
    for i, (q, ans) in enumerate(problems, 1):
        no_cot = call_llm(f"{q} Give only the final number.", temperature=0.0)
        with_cot = call_llm(f"{q} Think step by step, then end with 'Answer: <number>'.", temperature=0.0)
        no_cot_ok = ans in no_cot
        cot_ok = ans in (with_cot.splitlines()[-1] if with_cot else "")
        out.append({"id": i, "expected": ans, "no_cot": no_cot, "no_cot_ok": no_cot_ok, "with_cot": with_cot, "cot_ok": cot_ok})
        print(f"Q{i}: no_cot={no_cot_ok} | cot={cot_ok}")
    return out


def eval_sampling() -> dict:
    creative_prompt = "Write a one-sentence tagline for a Tamil-English AI study buddy."
    print("\n=== Sampling Experiments (5 runs each) ===")
    temps = {}
    for temp in [0.0, 0.7, 1.2]:
        runs = [call_llm(creative_prompt, temperature=temp) for _ in range(5)]
        temps[str(temp)] = {"unique": len(set(runs)), "runs": runs}
        print(f"temp={temp}: {len(set(runs))}/5 unique")

    top_p_res = {}
    for tp in [0.3, 0.95]:
        runs = [call_llm(creative_prompt, temperature=0.9, top_p=tp) for _ in range(5)]
        top_p_res[str(tp)] = {"unique": len(set(runs)), "runs": runs}
        print(f"top_p={tp} (temp=0.9): {len(set(runs))}/5 unique")

    return {"temperature": temps, "top_p": top_p_res}


def eval_extraction(resumes: list[dict]) -> dict:
    print("\n=== Resume Extraction (Plain vs JSON Mode + Pydantic) ===")
    plain_invalid = 0
    json_invalid = 0
    rows = []
    for r in resumes:
        base = f"Extract name, skills (list), and years_experience (int) from: {r['paragraph']}"
        plain_raw = call_llm(base, temperature=0.0, json_mode=False)
        json_raw = call_llm(base + " Return JSON only.", temperature=0.0, json_mode=True)

        p_ok = validate_resume_json(plain_raw)
        if not p_ok:
            plain_invalid += 1

        j_ok = validate_resume_json(json_raw)
        if not j_ok:
            json_invalid += 1

        rows.append({"id": r["id"], "plain_valid": p_ok, "json_valid": j_ok, "json_raw": json_raw})

    print(f"Plain invalid: {plain_invalid}/5 | JSON mode invalid: {json_invalid}/5")
    return {"plain_invalid": plain_invalid, "json_mode_invalid": json_invalid, "rows": rows}


def main() -> None:
    data = json.loads((BASE_DIR / "golden_set.json").read_text(encoding="utf-8"))
    results = {
        "model": MODEL,
        "classification": eval_classification(data["tickets"]),
        "chain_of_thought": eval_cot(),
        "sampling": eval_sampling(),
        "extraction": eval_extraction(data["resumes"]),
    }
    out_file = BASE_DIR / "task4_results.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
