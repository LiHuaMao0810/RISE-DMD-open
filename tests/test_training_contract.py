from types import SimpleNamespace
import torch

from rise_dmd.losses import fake_score_loss, should_update_student
from scripts.train import validate


def test_five_dmd_rounds_have_one_student_update():
    assert [should_update_student(i, 5) for i in range(1, 6)] == [False] * 4 + [True]


def test_fake_field_fits_noise_minus_clean_with_detached_target():
    x0 = torch.tensor([1.0], requires_grad=True)
    pred = torch.tensor([1.0], requires_grad=True)
    loss, _ = fake_score_loss(pred, x0, torch.tensor([3.0]))
    loss.backward()
    assert x0.grad is None
    assert pred.grad.item() == -2


def test_validate_broadcasts_prompt_for_mixed_prompt_dmd(monkeypatch, tmp_path):
    seen = []

    class FakeMethod:
        def sample(self, group, nfe, seed=None):
            seen.append((group[0][0], nfe, seed))
            return torch.zeros(1, 3, 8, 8)

    class FakeAccelerator:
        num_processes = 2
        process_index = 1
        is_main_process = False

        def gather(self, tensor):
            return tensor.repeat(2, 1, 1, 1)

        def wait_for_everyone(self):
            pass

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed,
        "broadcast_object_list",
        lambda objs, src=0: objs.__setitem__(0, "rank0 prompt"),
    )
    cfg = SimpleNamespace(
        seed=42,
        sample=SimpleNamespace(fixed_preview_manifest="", group_size=1, validation_nfe=[4]),
    )
    validate(FakeMethod(), [(["rank1 prompt"], [{}])], 100, tmp_path, FakeAccelerator(), cfg)
    assert seen == [("rank0 prompt", 4, 42 + 100 * 2 + 1)]
