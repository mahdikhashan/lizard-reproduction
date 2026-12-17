import io
from types import SimpleNamespace

import torch

import train


def test_save_uploads_from_memory_when_the_disk_write_fails(tmp_path,
                                                             monkeypatch):
    real_save = torch.save
    uploads = []

    def save(obj, f):
        if not isinstance(f, io.BytesIO):
            open(f, "wb").write(b"partial")
            raise RuntimeError("basic_ios::clear: iostream error")
        real_save(obj, f)

    def upload(path, repo_id, data=None):
        uploads.append((path.name, repo_id, data.read()))

    monkeypatch.setattr(torch, "save", save)
    monkeypatch.setattr(train, "upload", upload)
    path = tmp_path / "run-stage2.pt"
    state = {"w": torch.arange(4.0)}
    train.save(state, path, SimpleNamespace(hf_repo="user/repo"))
    assert not path.exists()
    [(name, repo, data)] = uploads
    assert (name, repo) == ("run-stage2.pt", "user/repo")
    assert torch.equal(torch.load(io.BytesIO(data))["w"], state["w"])


def test_save_writes_and_uploads_the_file(tmp_path, monkeypatch):
    uploads = []
    monkeypatch.setattr(train, "upload",
                        lambda path, repo_id: uploads.append(path))
    path = tmp_path / "run-stage1.pt"
    train.save({"w": torch.ones(2)}, path, SimpleNamespace(hf_repo="r"))
    assert uploads == [path] and torch.load(path)["w"].sum() == 2


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    model_config = LlamaConfig(hidden_size=128, intermediate_size=256,
                               num_hidden_layers=2, num_attention_heads=4,
                               num_key_value_heads=2, vocab_size=100,
                               attn_implementation="eager")
    return LlamaForCausalLM(model_config).to(torch.bfloat16)


def tiny_cfg(dtype):
    import config
    from dataclasses import replace
    cfg = config.load("configs/lizard-1b.yaml")
    return replace(cfg, lizard=replace(cfg.lizard, window=16, feature_dim=8),
                   lizard_dtype=dtype)


def lizard_names(model):
    return [n for n, _ in model.named_parameters() if train.is_lizard(n)]


def test_to_lizard_keeps_lizard_parameters_in_the_requested_dtype():
    model = train.to_lizard(tiny_model(), tiny_cfg("float32"))
    params = dict(model.named_parameters())
    assert lizard_names(model)
    for name, p in params.items():
        expected = torch.float32 if train.is_lizard(name) else torch.bfloat16
        assert p.dtype is expected, name


def alpha_after_one_step(dtype):
    model = train.to_lizard(tiny_model(), tiny_cfg(dtype))
    params = [p for n, p in model.named_parameters() if train.is_lizard(n)]
    alphas = [m.alpha_blend for m in model.modules()
              if hasattr(m, "alpha_blend")]
    before = [a.detach().float().clone() for a in alphas]
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    ids = torch.randint(0, 100, (1, 32))
    model(ids, labels=ids).loss.backward()
    optimizer.step()
    return [(a.detach().float() - b).abs().max().item()
            for a, b in zip(alphas, before)]


def test_alpha_moves_with_fp32_lizard_parameters():
    assert all(change > 0 for change in alpha_after_one_step("float32"))


def test_alpha_is_stuck_with_bf16_lizard_parameters():
    assert all(change == 0 for change in alpha_after_one_step("bfloat16"))
