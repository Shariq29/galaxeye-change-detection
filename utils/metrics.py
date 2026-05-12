import torch


def calculate_iou(preds, masks, threshold=0.5):

    preds = torch.sigmoid(preds)

    preds = (preds > threshold).float()

    intersection = (preds * masks).sum()

    union = preds.sum() + masks.sum() - intersection

    if union == 0:
        return 0

    iou = intersection / union

    return iou.item()