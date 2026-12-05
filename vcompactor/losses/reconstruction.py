"""Visual reconstruction L_rec (Eq. S1): MSE plus mean cosine distance between standardized features."""
import torch.nn.functional as F


def reconstruction_loss(pred, target, cos_weight: float = 1.0):
    """pred / target: standardized vision features [..., d] -> (loss, mse, cosine distance)."""
    mse = ((pred - target) ** 2).mean()
    cos = 1 - F.cosine_similarity(pred, target, dim=-1).mean()
    return mse + cos_weight * cos, mse, cos
