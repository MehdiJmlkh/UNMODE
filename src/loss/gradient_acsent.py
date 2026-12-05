import torch
import torch.nn.functional as F

from loss.entropy import entropy_loss


def causal_lm_loss(
    logits,
    labels,
):
    """
    Cross entropy loss.
    
    labels:
        -100 tokens are ignored
    """

    shift_logits = logits[:, :-1, :].contiguous()

    shift_labels = labels[:, 1:].contiguous()


    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )

    return loss


def forget_loss(
    model,
    batch,
):

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )

    loss = causal_lm_loss(
        outputs.logits,
        batch["labels"],
    )

    return loss


def retain_loss(
    model,
    batch,
):

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )

    loss = causal_lm_loss(
        outputs.logits,
        batch["labels"],
    )

    return loss


def kl_loss(
    model,
    reference_model,
    batch,
    temperature=1.0,
):
    """
    KL(
        reference_model || train_model
    )

    Keeps the train model close to the reference model by minimizing
    the token-wise KL divergence over non-padding tokens only.
    """

    with torch.no_grad():
        ref_outputs = reference_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )

        ref_logits = ref_outputs.logits / temperature

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )

    logits = outputs.logits / temperature

    log_probs = F.log_softmax(
        logits,
        dim=-1,
    )

    ref_probs = F.softmax(
        ref_logits,
        dim=-1,
    )

    # Token-wise KL divergence
    # Shape: (batch_size, seq_len, vocab_size)
    token_kl = F.kl_div(
        log_probs,
        ref_probs,
        reduction="none",
    )

    # Sum over vocabulary -> (batch_size, seq_len)
    token_kl = token_kl.sum(dim=-1)

    mask = (
        (batch["attention_mask"] == 1)
        & (batch["labels"] != -100)
    ).float()
    
    loss = (
        (token_kl * mask).sum()
        / mask.sum()
    )

    # Temperature scaling (standard in distillation)
    loss *= temperature ** 2

    return loss


def unlearning_loss(
    model,
    reference_model,
    forget_batch,
    retain_batch=None,
    lambda_forget=1.0,
    lambda_retain=1.0,
    lambda_kl_forget=0.1,
    lambda_kl_retain=0.1,
    lambda_entropy=0.0,
):


    f_loss = forget_loss(
        model,
        forget_batch,
    )

    total_loss = -lambda_forget * f_loss


    if retain_batch is not None:

        r_loss = retain_loss(
            model,
            retain_batch,
        )

        total_loss += lambda_retain * r_loss

    if lambda_kl_retain > 0 and retain_batch is not None:

        k_loss = kl_loss(
            model,
            reference_model,
            retain_batch,
        )

        total_loss += lambda_kl_retain * k_loss

    # -------------------------
    # KL unlearning pressure (forget)
    # -------------------------

    if lambda_kl_forget > 0 and forget_batch is not None:
        total_loss -= lambda_kl_forget * kl_loss(
            model,
            reference_model,
            forget_batch,
        )

    # -------------------------
    # ENTROPY MAXIMIZATION (NEW)
    # -------------------------

    if lambda_entropy > 0 and forget_batch is not None:

        ent = entropy_loss(model, forget_batch)

        total_loss -= lambda_entropy * ent   # maximize entropy

    return total_loss
