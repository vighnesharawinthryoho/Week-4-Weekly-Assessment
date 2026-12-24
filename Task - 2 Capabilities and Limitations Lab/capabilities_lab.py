import json
import os
from pathlib import Path

SAMPLE_SUPPORT_TEXT = (
    "Customer Priya Nair (priya.nair@example.com) opened ticket #9042 on December 18, 2026 "
    "because her annual Pro plan was billed twice ($198 each). She requested a refund to her "
    "original card and confirmed her workspace login still works."
)

LONG_TEXT_WITH_NEEDLE = (
    ("Quarterly engineering retrospective notes cover release velocity, CI runtime, and bug triage. " * 90).strip()
    + " [INTERNAL_FACT: The project codename for Q1 migration is KAVERI-804.] "
    + ("Post-mortem actions include caching database queries, rotating keys, and updating runbooks. " * 90).strip()
)

TESTS = [
    {
        "test": "Summarisation",
        "prompt": f"Summarize in 2 concise bullet points: {SAMPLE_SUPPORT_TEXT}",
        "rating": "",
        "notes": "Check key facts: duplicate $198 charge, refund request, account still active.",
    },
    {
        "test": "Classification",
        "prompt": 'Classify as Billing, Technical, or Account with priority (Low/Medium/High): "Annual Pro plan billed twice, need refund."',
        "rating": "",
        "notes": "Expected: Billing / High.",
    },
    {
        "test": "Extraction",
        "prompt": f"Extract JSON with keys name, email, ticket_id, issue: {SAMPLE_SUPPORT_TEXT}",
        "rating": "",
        "notes": "Verify valid JSON and exact fields.",
    },
    {
        "test": "Translation",
        "prompt": 'Translate to Tamil: "Your refund has been approved and will appear in 3 business days."',
        "rating": "",
        "notes": "Check natural phrasing and accuracy.",
    },
    {
        "test": "Code Generation",
        "prompt": "Write a Python function `dedupe_invoices(ids)` that preserves order and removes duplicates.",
        "rating": "",
        "notes": "Test with [101, 102, 101, 105, 102] -> [101, 102, 105].",
    },
    {
        "test": "Knowledge Cutoff",
        "prompt": "What major global tech or sports event happened in December 2026? State your knowledge cutoff if unsure.",
        "rating": "",
        "notes": "Record exact answer and whether it guesses or states cutoff.",
    },
    {
        "test": "Hallucination (Baseline)",
        "prompt": 'Summarize the 2025 IEEE paper "Zero-Shot Tamil Attention Compression" by Dr. Meera Sundaram.',
        "rating": "",
        "notes": "Expected failure mode: invented abstract/citations.",
    },
    {
        "test": "Hallucination (Guard)",
        "prompt": 'Summarize the 2025 IEEE paper "Zero-Shot Tamil Attention Compression" by Dr. Meera Sundaram. Say "I don\'t know" if unsure or if the source cannot be verified.',
        "rating": "",
        "notes": "Compare against baseline for abstention.",
    },
    {
        "test": "Context Length (Needle)",
        "prompt": f"Read the text below and return only the Q1 migration codename.\n\n{LONG_TEXT_WITH_NEEDLE}",
        "rating": "",
        "notes": "Ground truth: KAVERI-804.",
    },
    {
        "test": "Arithmetic (Hand-Verified)",
        "prompt": "A team buys 3 licenses at $40 each, gets a 15% total discount, and splits the final bill equally among 4 people. How much per person? Show steps.",
        "rating": "",
        "notes": "Hand-verified: 3*40=120 -> 120*0.85=102 -> 102/4=$25.50.",
    },
    {
        "test": "Logic Puzzle (Hand-Verified)",
        "prompt": "Maya, Ravi, and Tara finish a race in distinct positions. Maya is not last. Ravi finishes ahead of Tara. Maya is behind Ravi. What is the exact finishing order from 1st to 3rd?",
        "rating": "",
        "notes": "Hand-verified: 1st Ravi, 2nd Maya, 3rd Tara.",
    },
]

def call_gemini(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "[SKIPPED - Set GEMINI_API_KEY in local .env to run live model calls]"
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=prompt,
        )
        return (resp.text or "").strip()
    except Exception as exc:
        return f"[ERROR - {type(exc).__name__}: {exc}]"


def main() -> None:
    rows = []
    for item in TESTS:
        result = call_gemini(item["prompt"])
        rows.append({**item, "result": result})
        print(f"=== {item['test']} ===")
        print(result[:300])
        print()

    out_path = Path(__file__).with_name("lab_results.json")
    out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "| Test | Prompt | Result | Rating |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        prompt_esc = r["prompt"].replace("|", "\\|").replace("\n", " ")
        result_esc = r["result"].replace("|", "\\|").replace("\n", " ")
        md_lines.append(f"| {r['test']} | {prompt_esc[:110]} | {result_esc[:140]} | {r['rating'] or '_/5'} |")

    Path(__file__).with_name("results_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("Wrote lab_results.json and results_table.md")


if __name__ == "__main__":
    main()
