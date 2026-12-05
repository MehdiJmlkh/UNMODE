import torch
import torch.nn as nn
import torch.nn.functional as F
from .loss import BaseUnlearningLoss


class UniLogitLoss(BaseUnlearningLoss):

    def forget_loss(
        self,
        model,
        reference_model,
        forget_batch,
    ):
        outputs = model(
            input_ids=forget_batch["input_ids"],
            attention_mask=forget_batch["attention_mask"],
        )

        logits = outputs.logits          # (B,T,V)
        labels = forget_batch["labels"]  # (B,T)

        vocab_size = logits.size(-1)

        # Shift for causal LM
        logits = logits[:, :-1]
        labels = labels[:, 1:]

        mask = labels != -100

        student_logits = logits[mask]  # (N,V)
        labels = labels[mask]          # (N,)

        # --------------------------------------------------
        # Construct UniLogit teacher logits
        # --------------------------------------------------

        # Keep original dtype for KL computation
        target_logits = student_logits.detach().clone()

        N = labels.size(0)
        rows = torch.arange(
            N,
            device=labels.device,
        )

        # Compute in FP32 for numerical stability
        logits_fp32 = student_logits.float()

        # log(sum(exp(all logits)))
        logsumexp_all = torch.logsumexp(
            logits_fp32,
            dim=-1,
        )

        # log(exp(correct label))
        correct_logits = logits_fp32[
            rows,
            labels,
        ]

        # Remove the probability mass of the target token:
        #
        # log(sum(exp(z_j), j != y))
        #
        # = logsumexp(all) + log(1 - exp(z_y - logsumexp(all)))
        #
        log_other_sum = (
            logsumexp_all
            + torch.log1p(
                -torch.exp(
                    correct_logits - logsumexp_all
                )
            )
        )

        # Uniformly distribute remaining probability
        new_logit = (
            log_other_sum
            - torch.log(
                torch.tensor(
                    vocab_size - 1,
                    device=labels.device,
                    dtype=torch.float32,
                )
            )
        )

        # Cast back to model dtype
        new_logit = new_logit.to(
            target_logits.dtype
        )

        target_logits[
            rows,
            labels,
        ] = new_logit

        teacher_probs = F.softmax(
            target_logits,
            dim=-1,
        ).detach()

        student_log_probs = F.log_softmax(
            student_logits,
            dim=-1,
        )

        loss = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction="batchmean",
        )

        return loss


    def retain_loss(
        self,
        model,
        reference_model,
        retain_batch,
    ):
        with torch.no_grad():
            ref_logits = reference_model(
                **retain_batch
            ).logits

        student_logits = model(
            **retain_batch
        ).logits

        ref_probs = F.softmax(
            ref_logits,
            dim=-1,
        )

        student_log_probs = F.log_softmax(
            student_logits,
            dim=-1,
        )

        loss = F.kl_div(
            student_log_probs,
            ref_probs,
            reduction="batchmean",
        )

        return loss