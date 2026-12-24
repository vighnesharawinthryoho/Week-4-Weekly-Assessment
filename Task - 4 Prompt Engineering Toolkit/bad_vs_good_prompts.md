# Task 4: Rewriting 3 Deliberately Bad Prompts

## 1. Vague Ticket Triage
* **Bad prompt:** `Sort this ticket.`
* **Rewritten prompt:**
  `You are a SaaS support specialist. Classify the ticket into exactly one category (Billing, Technical, Account) and priority (High, Medium, Low). Return ONLY valid JSON: {"category": "...", "priority": "..."}.`
* **Why it's better:** Defines role, allowed labels, and strict JSON output so downstream code never has to guess.

## 2. Hallucination-Prone Fact Lookup
* **Bad prompt:** `Tell me about Dr. Meera's 2025 paper on Tamil attention compression.`
* **Rewritten prompt:**
  `Summarize Dr. Meera's 2025 paper on Tamil attention compression ONLY using the provided context below. If the paper is not in the context or cannot be verified, reply exactly: "I don't know."`
* **Why it's better:** Grounds the answer and gives an explicit abstention path instead of inviting fabricated citations.

## 3. Unconstrained Resume Parsing
* **Bad prompt:** `Read this resume and list the good stuff.`
* **Rewritten prompt:**
  `Extract candidate data from the bio below as valid JSON matching {"name": string, "skills": string[], "years_experience": integer}. Include only skills explicitly stated in the text.`
* **Why it's better:** Eliminates subjective prose, enforces typed fields compatible with Pydantic, and prevents invented skills.
