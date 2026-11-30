import torch
from rise_dmd.losses import should_update_student, fake_score_loss
from rise_dmd.rise_trainer import resolve_field_time_counts


def test_five_dmd_rounds_have_one_student_update():
    assert [should_update_student(i, 5) for i in range(1, 6)] == [False]*4+[True]


def test_fake_field_fits_noise_minus_clean_with_detached_target():
    x0 = torch.tensor([1.], requires_grad=True)
    pred = torch.tensor([1.], requires_grad=True)
    loss, _ = fake_score_loss(pred, x0, torch.tensor([3.]))
    loss.backward()
    assert x0.grad is None
    assert pred.grad.item() == -2
