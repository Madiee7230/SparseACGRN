import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseLoss(nn.Module):
    def __init__(self, base_loss_func, alpha=0.2):
        super().__init__()
        self.alpha = alpha
        self.base_loss = base_loss_func

    def forward(self, preds, targets, limitingks):
        prediction_loss = self.base_loss(preds, targets)

        safe_ks = F.softplus(limitingks) + 1e-4
        sparsity_loss = torch.mean(safe_ks)

        total_loss = prediction_loss + self.alpha * sparsity_loss

        return total_loss

# # Example Usage (NOT FOR Base, FixedSparse)
# model = AGCRN()
# criterion = SparseLoss
# preds, limitingks = model(inputs)
# loss = criterion(preds, targets, limitingks)