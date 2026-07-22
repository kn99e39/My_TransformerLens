import torch
from transformer_lens import HookedTransformer


def main() -> None:
    model = HookedTransformer.from_pretrained(
        "gemma-2-9b",
        device="cuda:0",
        n_devices=2,
        dtype=torch.bfloat16,
    )

    text = "The capital of France is"
    logits, cache = model.run_with_cache(text)

    next_token_id = logits[0, -1].argmax()
    next_token = model.to_string(next_token_id)

    print("Input:", text)
    print("Prediction:", repr(next_token))
    print("Residual shape:", cache["resid_post", 0].shape)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
