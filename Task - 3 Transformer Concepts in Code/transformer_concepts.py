import numpy as np
import matplotlib.pyplot as plt


def softmax_rows(x: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def single_head_attention(
    X: np.ndarray,
    W_q: np.ndarray,
    W_k: np.ndarray,
    W_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute scaled dot-product self-attention."""
    Q = X @ W_q
    K = X @ W_k
    V = X @ W_v
    d_k = K.shape[-1]
    scores = (Q @ K.T) / np.sqrt(d_k)
    attn_weights = softmax_rows(scores)
    output = attn_weights @ V
    return attn_weights, output


def multi_head_attention_2(
    X: np.ndarray,
    weights_h1: tuple[np.ndarray, np.ndarray, np.ndarray],
    weights_h2: tuple[np.ndarray, np.ndarray, np.ndarray],
    W_o: np.ndarray,
) -> np.ndarray:
    """Two-head self-attention with concatenation and output projection."""
    _, out_1 = single_head_attention(X, *weights_h1)
    _, out_2 = single_head_attention(X, *weights_h2)
    concat = np.concatenate([out_1, out_2], axis=-1)
    return concat @ W_o


def sinusoidal_positional_encoding(max_pos: int = 10, d_model: int = 8) -> np.ndarray:
    """Standard Transformer sinusoidal positional encoding."""
    positions = np.arange(max_pos)[:, np.newaxis]
    div_term = np.power(10000.0, np.arange(0, d_model, 2) / d_model)
    pe = np.zeros((max_pos, d_model))
    pe[:, 0::2] = np.sin(positions / div_term)
    pe[:, 1::2] = np.cos(positions / div_term)
    return pe


def main() -> None:
    rng = np.random.default_rng(42)

    seq_len, d_model = 4, 8
    X = rng.normal(0, 1, size=(seq_len, d_model))

    d_k = 4
    W_q1 = rng.normal(0, 0.5, size=(d_model, d_k))
    W_k1 = rng.normal(0, 0.5, size=(d_model, d_k))
    W_v1 = rng.normal(0, 0.5, size=(d_model, d_k))

    attn_weights, single_out = single_head_attention(X, W_q1, W_k1, W_v1)
    row_sums = attn_weights.sum(axis=-1)

    print("=== 1. Single-Head Self-Attention Weights (4x4) ===")
    print(np.round(attn_weights, 4))
    print("Row sums:", np.round(row_sums, 6))
    print("All rows sum to 1.0:", bool(np.allclose(row_sums, 1.0)))
    print("Single-head output shape:", single_out.shape)
    print()

    W_q2 = rng.normal(0, 0.5, size=(d_model, d_k))
    W_k2 = rng.normal(0, 0.5, size=(d_model, d_k))
    W_v2 = rng.normal(0, 0.5, size=(d_model, d_k))
    W_o = rng.normal(0, 0.5, size=(2 * d_k, d_model))

    mha_out = multi_head_attention_2(
        X,
        (W_q1, W_k1, W_v1),
        (W_q2, W_k2, W_v2),
        W_o,
    )
    print("=== 2. Two-Head Attention Output ===")
    print("Multi-head projected output shape:", mha_out.shape)
    print(np.round(mha_out, 4))
    print()

    pe = sinusoidal_positional_encoding(max_pos=10, d_model=8)
    print("=== 3. Sinusoidal Positional Encoding (10x8) ===")
    print(np.round(pe, 4))

    plt.figure(figsize=(8, 4))
    im = plt.imshow(pe, cmap="coolwarm", aspect="auto")
    plt.colorbar(im, label="Encoding value")
    plt.xlabel("Dimension (0..7)")
    plt.ylabel("Position (0..9)")
    plt.title("Sinusoidal Positional Encoding (10 positions x 8 dimensions)")
    plt.xticks(range(8))
    plt.yticks(range(10))
    plt.tight_layout()
    plt.savefig("positional_encoding.png", dpi=150)
    plt.close()
    print("\nSaved plot to positional_encoding.png")


if __name__ == "__main__":
    main()
