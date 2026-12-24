from transformers import pipeline


def main() -> None:
    print("=== BERT fill-mask ===")
    unmasker = pipeline("fill-mask", model="bert-base-uncased")
    mask_results = unmasker("Transformers replaced RNNs because they process tokens in [MASK].", top_k=3)
    for r in mask_results:
        print(f"score={r['score']:.4f} | token={r['token_str']:<12} | {r['sequence']}")

    print("\n=== GPT-2 text-generation ===")
    generator = pipeline("text-generation", model="gpt2")
    gen_out = generator(
        "Self-attention helps language models",
        max_new_tokens=25,
        num_return_sequences=1,
        do_sample=False,
    )
    print(gen_out[0]["generated_text"])


if __name__ == "__main__":
    main()
