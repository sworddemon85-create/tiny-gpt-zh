"""生成边界条件（贪婪解码、非法参数）与数据集切片测试。"""

import pytest
import torch

from tiny_gpt.dataset import CharDataset
from tiny_gpt.model import GPT, GPTConfig


def _make_model() -> GPT:
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=32, block_size=16, n_layer=1, n_head=2, n_embd=16, dropout=0.0))
    model.eval()
    return model


def test_generate_greedy_when_temperature_zero():
    model = _make_model()
    idx = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out1 = model.generate(idx, max_new_tokens=6, temperature=0.0)
    out2 = model.generate(idx, max_new_tokens=6, temperature=0.0)
    assert out1.shape == (1, 9)
    assert torch.equal(out1, out2)


def test_generate_zero_new_tokens():
    model = _make_model()
    idx = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = model.generate(idx, max_new_tokens=0)
    assert torch.equal(out, idx)


def test_generate_invalid_arguments_raise():
    model = _make_model()
    idx = torch.tensor([[1, 2]], dtype=torch.long)
    with pytest.raises(ValueError):
        model.generate(torch.empty((1, 0), dtype=torch.long), max_new_tokens=2)
    with pytest.raises(ValueError):
        model.generate(idx, max_new_tokens=-1)
    with pytest.raises(ValueError):
        model.generate(idx, max_new_tokens=2, temperature=-0.5)
    with pytest.raises(ValueError):
        model.generate(idx, max_new_tokens=2, top_k=0)


def test_char_dataset_preconverted_tensor_and_validation():
    ds = CharDataset([0, 1, 2, 3, 4], block_size=2)
    assert len(ds) == 3
    x, y = ds[1]
    assert torch.equal(x, torch.tensor([1, 2], dtype=torch.long))
    assert torch.equal(y, torch.tensor([2, 3], dtype=torch.long))
    with pytest.raises(ValueError):
        CharDataset([0, 1, 2], block_size=0)
