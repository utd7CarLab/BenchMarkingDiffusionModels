import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from lovasz_losses import lovasz_hinge
except ImportError:
    pass

__all__ = ['BCEDiceLoss', 'LovaszHingeLoss']


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        bce = F.binary_cross_entropy_with_logits(input, target)
        smooth = 1e-5
        # input = torch.sigmoid(input)
        num = target.size(0)
        input = input.view(num, -1)
        target = target.view(num, -1)
        intersection = (input * target)
        dice1 = (2. * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)
        dice1 = 1 - dice1.sum() / num

        with torch.no_grad():
            input_thresh = (input > 0.5)*1
        num = target.size(0)
        input_thresh = input_thresh.view(num, -1)
        target = target.view(num, -1)
        intersection = (input_thresh * target)
        dice2 = (2. * intersection.sum(1) + smooth) / (input_thresh.sum(1) + target.sum(1) + smooth)
        dice2 = 1 - dice2.sum() / num
        return 0.5 * bce + (dice1 + dice2)/2

class BCE_MAE_MSE_Loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        # Compute Binary Cross Entropy Loss
        bce = F.binary_cross_entropy_with_logits(input, target)

        # Compute Mean Absolute Error
        input_sigmoid = torch.sigmoid(input)
        mae = F.l1_loss(input_sigmoid, target)

        # Compute Mean Squared Error
        mse = F.mse_loss(input_sigmoid, target)

        # Combine the losses
        total_loss = (bce + mae + mse) / 3  # Average of the three losses
        return total_loss


class LovaszHingeLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        input = input.squeeze(1)
        target = target.squeeze(1)
        loss = lovasz_hinge(input, target, per_image=True)

        return loss