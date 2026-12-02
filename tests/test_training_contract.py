import torch

from rise_dmd.losses import fake_score_loss, should_update_student


def test_five_dmd_rounds_have_one_student_update():
    assert [should_update_student(i, 5) for i in range(1, 6)] == [False] * 4 + [True]


def test_fake_field_fits_noise_minus_clean_with_detached_target():
    x0 = torch.tensor([1.0], requires_grad=True)
    pred = torch.tensor([1.0], requires_grad=True)
    loss, _ = fake_score_loss(pred, x0, torch.tensor([3.0]))
    loss.backward()
    assert x0.grad is None
    assert pred.grad.item() == -2
