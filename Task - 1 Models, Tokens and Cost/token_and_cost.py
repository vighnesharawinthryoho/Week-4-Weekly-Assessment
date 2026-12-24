import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

texts = {
    "sentence": "Large language models predict the next token based on context.",
    "paragraph": (
        "Transformers replaced recurrent neural networks because self-attention lets "
        "the model process all tokens in parallel instead of step by step. This enables "
        "much faster training on modern GPUs and better capture of long-range dependencies "
        "across paragraphs and documents."
    ),
    "page": (
        "Artificial intelligence engineering combines software architecture with "
        "probabilistic model evaluation. " * 25
    ).strip(),
    "json": '{"ticket_id": 104, "category": "Billing", "priority": "High", "message": "Charged twice on invoice #8821."}',
    "tamil": "செயற்கை நுண்ணறிவு தொழில்நுட்பம் இன்று உலகம் முழுவதும் வேகமாக வளர்ந்து வருகிறது.",
}

print(f"{'Type':<12} {'Words':<8} {'Tokens':<8} {'Words/Token':<12} {'Fits 8k':<9} {'Fits 128k'}")
print("-" * 65)
for name, text in texts.items():
    words = len(text.split())
    tokens = len(enc.encode(text))
    ratio = round(words / tokens, 2) if tokens else 0
    fits_8k = "Yes" if tokens <= 8192 else "No"
    fits_128k = "Yes" if tokens <= 128000 else "No"
    print(f"{name:<12} {words:<8} {tokens:<8} {ratio:<12} {fits_8k:<9} {fits_128k}")


def estimate_cost(input_tokens: int, output_tokens: int, price_in: float, price_out: float) -> float:
    """Prices are per 1M tokens."""
    return (input_tokens / 1_000_000) * price_in + (output_tokens / 1_000_000) * price_out


chats_per_month = 1000 * 30
monthly_in = chats_per_month * 1500
monthly_out = chats_per_month * 400

cost_budget = estimate_cost(monthly_in, monthly_out, price_in=0.15, price_out=0.60)
cost_flagship = estimate_cost(monthly_in, monthly_out, price_in=2.50, price_out=10.00)

print(f"\nMonthly tokens: {monthly_in:,} input | {monthly_out:,} output")
print(f"Estimated monthly cost (budget tier $0.15/$0.60):   ${cost_budget:.2f}")
print(f"Estimated monthly cost (flagship tier $2.50/$10.00): ${cost_flagship:.2f}")
