import torch
import torch.nn.functional as F

from .loss import BaseUnlearningLoss


def get_batch_logps(logits, labels):
    """
    Compute sequence log probability over RESPONSE TOKENS ONLY.

    labels:
        prompt tokens = -100
        response tokens = token ids
    """

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    loss_mask = shift_labels != -100

    shift_labels = shift_labels.clone()
    shift_labels[~loss_mask] = 0

    per_token_logps = F.log_softmax(
        shift_logits,
        dim=-1,
    ).gather(
        dim=2,
        index=shift_labels.unsqueeze(2),
    ).squeeze(2)

    seq_logps = (
        per_token_logps * loss_mask
    ).sum(-1)

    return seq_logps



def model_logps(model, batch):

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )

    return get_batch_logps(
        outputs.logits,
        batch["labels"],
    )


class NPOUnlearningLoss(BaseUnlearningLoss):
    def forget_loss(
        self,
        model,
        reference_model,
        forget_batch,
    ):
        logp_model = model_logps(
            model,
            forget_batch,
        )

        with torch.no_grad():

            logp_ref = model_logps(
                reference_model,
                forget_batch,
            )

        log_ratio = logp_model - logp_ref

        loss = (
            -F.logsigmoid(-self.beta * log_ratio)
        ).mean()

        loss = loss * (2.0 / self.beta)

        return loss


    def retain_loss(
        self,
        model,
        reference_model,
        retain_batch,
    ):

        outputs = model(
            input_ids=retain_batch["input_ids"],
            attention_mask=retain_batch["attention_mask"],
            labels=retain_batch["labels"],
        )

        return outputs.loss