import torch
import torch.nn.functional as F


def entropy_loss(model, batch):
    """
    Maximizes token-level entropy on model outputs.
    We return NEGATIVE entropy (because we subtract it later).
    """

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch.get("attention_mask", None),
    )

    logits = outputs.logits  # [B, T, V]

    probs = F.softmax(logits, dim=-1)

    log_probs = torch.log(probs + 1e-12)

    entropy = -(probs * log_probs).sum(dim=-1)  # [B, T]

    return entropy.mean()
