import torch
import torch.nn.functional as F


def forward_dynamics_loss(z_pred: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(z_pred, z_target.detach())


def inverse_dynamics_loss(
    a_pred: torch.Tensor,
    a_target: torch.Tensor,
    jaw_weight: float = 1.0,
    jaw_is_binary: bool = False,
    jaw_pos_weight: float = 10.0,
) -> torch.Tensor:
    """Smooth-L1 on all action dims by default.

    When jaw_is_binary=True: remap SurRoL oracle jaw target
    {-0.5 open, +0.5 close} → {0, 1} and apply BCE-with-logits with
    pos_weight to counter the ~19:1 open/close imbalance."""
    if not jaw_is_binary:
        return F.smooth_l1_loss(a_pred, a_target)

    continuous_pred = a_pred[..., :-1].contiguous()
    jaw_pred = a_pred[..., -1].contiguous()
    continuous_target = a_target[..., :-1].contiguous()
    jaw_target_raw = a_target[..., -1].contiguous()
    jaw_target = (jaw_target_raw > 0).float()

    continuous_loss = F.smooth_l1_loss(continuous_pred, continuous_target)
    pw = torch.tensor(jaw_pos_weight, device=jaw_pred.device, dtype=jaw_pred.dtype)
    jaw_loss = F.binary_cross_entropy_with_logits(jaw_pred, jaw_target, pos_weight=pw)
    return continuous_loss + jaw_weight * jaw_loss


