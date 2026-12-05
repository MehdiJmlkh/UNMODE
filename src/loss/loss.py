from abc import ABC, abstractmethod
import torch
import torch.nn as nn

from .entropy import entropy_loss


class BaseUnlearningLoss(nn.Module, ABC):
    def __init__(
        self,
        lambda_forget=1.0,
        lambda_retain=1.0,
        lambda_kl_forget=0.0,
        lambda_kl_retain=0.0,
        lambda_entropy=0.0,
        beta=0.5,
    ):
        super().__init__()

        self.lambda_forget = lambda_forget
        self.lambda_retain = lambda_retain
        self.lambda_kl_forget = lambda_kl_forget
        self.lambda_kl_retain = lambda_kl_retain
        self.lambda_entropy = lambda_entropy
        self.beta = beta

    @abstractmethod
    def forget_loss(
        self,
        model,
        reference_model,
        forget_batch,
    ):
        """Compute loss on samples to forget."""
        pass

    @abstractmethod
    def retain_loss(
        self,
        model,
        reference_model,
        retain_batch,
    ):
        """Compute loss on samples to retain."""
        pass

    def forward(
        self,
        model,
        reference_model,
        forget_batch,
        retain_batch,
    ):
        forget = self.forget_loss(
            model,
            reference_model,
            forget_batch,
        )
        forget = torch.nan_to_num(forget, nan=0.0)

        total = self.lambda_forget * forget

        if self.lambda_retain > 0:
            retain = self.retain_loss(
                model,
                reference_model,
                retain_batch,
            )

            retain = torch.nan_to_num(retain, nan=0.0)
            
            total += self.lambda_retain * retain

        
        if self.lambda_entropy > 0:
            
            entropy = entropy_loss(model, forget_batch)
            
            total -= self.lambda_entropy * entropy   # maximize entropy

        return total