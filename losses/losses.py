import torch.nn as nn
import segmentation_models_pytorch as smp

bce_loss = nn.BCEWithLogitsLoss()

dice_loss = smp.losses.DiceLoss(mode='binary')


def combined_loss(pred, target):

    bce = bce_loss(pred, target)

    dice = dice_loss(pred, target)

    return bce + dice