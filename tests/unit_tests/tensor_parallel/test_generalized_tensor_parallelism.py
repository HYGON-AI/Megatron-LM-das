"""GTP vocabulary tests. Run directly with Python, or with torchrun on 4 or 8 HCUs."""

import importlib.util
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _find_gtp_dir():
    for root in Path(__file__).resolve().parents:
        if (root / "hcu_megatron").is_dir():
            return root / "hcu_megatron/core/tensor_parallel/generalized_tensor_parallelism"
    raise FileNotFoundError(f"Cannot locate the hcu_megatron source tree above {__file__}")


GTP_DIR = _find_gtp_dir()


def _load_operator(name):
    # Importing the parent tensor_parallel package also loads the DAS training stack.
    spec = importlib.util.spec_from_file_location(name, GTP_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


embedding = _load_operator("shard_embedding")
vocab_loss = _load_operator("vocab_loss")


class TestGTPVocabulary(unittest.TestCase):
    def test_shards_cover_each_tp_partition_once(self):
        for rows, physical, peers in ((16000, 4000, 4), (15, 8, 2), (3, 4, 4)):
            for start in (0, rows):
                with self.subTest(rows=rows, start=start):
                    weight = torch.empty(physical, 1)
                    owned = []
                    for rank in range(peers):
                        weight.group = SimpleNamespace(rank=lambda rank=rank: rank)
                        first, valid = embedding.local_vocab_range(weight, start, rows)
                        self.assertTrue(0 <= valid <= physical)
                        owned.extend(range(first, first + valid))
                    self.assertEqual(owned, list(range(start, start + rows)))

    def test_token_capacity(self):
        group = SimpleNamespace(size=lambda: 2)
        ids = torch.arange(5)

        def reduce_max(tensor, *, op, group):
            self.assertEqual(op, dist.ReduceOp.MAX)
            self.assertEqual(tensor.item(), 5)
            tensor.fill_(7)

        with patch.object(dist, "all_reduce", side_effect=reduce_max) as reduce:
            self.assertEqual(embedding.resolve_token_capacity(ids, 5, 8, group), 8)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                embedding.resolve_token_capacity(ids, 5, 4, group)
            reduce.assert_not_called()
            self.assertEqual(embedding.resolve_token_capacity(ids, 5, None, group), 7)
            reduce.assert_called_once()
            self.assertIs(reduce.call_args.kwargs["group"], group)

    def test_tied_weight_signals_ddp_once_per_backward(self):
        for per_token, divisor in ((False, 4), (True, 1)):
            with self.subTest(per_token=per_token):
                weight = torch.nn.Parameter(torch.ones(3, 2))
                weight.group = SimpleNamespace(size=lambda: 4)
                weight.main_grad = torch.zeros_like(weight)
                weight._grad_accum_hook = Mock()
                for _ in range(2):
                    embedding.configure_vocab_gradient(weight, per_token)
                for step in (1, 2):
                    lookup = F.embedding(torch.tensor([0, 0, 1]), weight.view_as(weight))
                    projection = F.linear(torch.full((1, 2), 4.0), weight.view_as(weight))
                    (lookup.sum() + projection.sum()).backward()
                    expected = torch.tensor([[6.0, 6.0], [5.0, 5.0], [4.0, 4.0]]) * (step / divisor)
                    torch.testing.assert_close(weight.main_grad, expected)
                    self.assertIsNone(weight.grad)
                    self.assertEqual(weight._grad_accum_hook.call_count, step)

    def test_tiled_cross_entropy_matches_dense_forward_and_backward(self):
        gen = torch.Generator().manual_seed(1234)
        hidden = torch.randn(12, 5, generator=gen, requires_grad=True)
        weight = torch.randn(13, 5, generator=gen)
        weight[11:] = 1000
        weight.requires_grad_()
        labels = torch.arange(12) % 11
        upstream = torch.randn(12, generator=gen)
        expected = F.cross_entropy(F.linear(hidden, weight[:11]), labels, reduction="none")
        expected_grads = torch.autograd.grad(expected, (hidden, weight), upstream)
        # Exercise one tile, two vocabulary tiles, and a split token reduction.
        for budget in (132, 72, 10):
            with self.subTest(budget=budget), patch.object(vocab_loss, "_SCORE_ELEMENTS", budget):
                loss = vocab_loss._ProjectedCrossEntropy.apply(hidden, weight, labels + 17, 17, 11, ())
                grads = torch.autograd.grad(loss, (hidden, weight), upstream)
                torch.testing.assert_close(loss, expected, atol=2e-5, rtol=2e-5)
                for actual, reference in zip(grads, expected_grads):
                    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
                self.assertEqual(grads[1][11:].count_nonzero().item(), 0)

    @unittest.skipUnless(
        os.environ.get("WORLD_SIZE") in ("4", "8") and "LOCAL_RANK" in os.environ and torch.cuda.is_available(),
        "requires torchrun on 4 or 8 HCUs",
    )
    def test_distributed_tied_embedding_and_loss(self):
        from torch.distributed.device_mesh import init_device_mesh

        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        from hcu_megatron.core.tensor_parallel.generalized_tensor_parallelism import (
            shard_embedding,
            vocab_loss as distributed_loss,
        )

        if not dist.is_initialized():
            dist.init_process_group("nccl")
            self.addCleanup(dist.destroy_process_group)
        peers = dist.get_world_size() // 2
        mesh = init_device_mesh("cuda", (peers, 2), mesh_dim_names=("gtp", "tp"))
        gtp, tp = mesh.get_group("gtp"), mesh.get_group("tp")
        peer = gtp.rank()
        gen = torch.Generator().manual_seed(719)
        full = (torch.randn(30, 16, generator=gen) * 0.2).to("cuda", torch.bfloat16).requires_grad_()
        ids = torch.arange(peers * 12, device="cuda").reshape(peers, 2, 6) % 30
        labels = (ids + 13) % 30
        dense = F.embedding(ids, full)
        logits = F.linear(dense, full).float()
        reference = F.cross_entropy(logits.flatten(0, 2), labels.flatten(), reduction="none").view_as(ids)
        (expected_grad,) = torch.autograd.grad(reference.sum() / peers, full)

        shard = torch.nn.Parameter(full.new_full((16 // peers, 16), 1000))
        shard.group = gtp
        start = tp.rank() * 15
        first, valid = shard_embedding.local_vocab_range(shard, start, 15)
        with torch.no_grad():
            shard[:valid].copy_(full[first:first + valid])
        shard_embedding.configure_vocab_gradient(shard, calculate_per_token_loss=False)
        layer = SimpleNamespace(
            weight=shard, tp_group=tp, vocab_start_index=start,
            num_embeddings_per_partition=15, deterministic_mode=False,
        )
        for sp, capacity in ((False, 14), (True, None)):
            with self.subTest(sequence_parallel=sp):
                layer.reduce_scatter_embeddings = sp
                output = shard_embedding.lookup_shard(layer, ids[peer], capacity=capacity)
                hidden = output if sp else output.transpose(0, 1)
                loss = distributed_loss.local_vocab_cross_entropy(
                    hidden, shard.view_as(shard), labels[peer], tp_group=tp, remat_group=gtp,
                    vocab_start=first, valid_rows=valid, sequence_parallel=sp, token_capacity=capacity,
                    vocab_group=dist.group.WORLD if sp else None, cache_logits=sp,
                )
                (grad,) = torch.autograd.grad(loss.sum(), shard)
                expected_hidden = dense[peer].transpose(0, 1)
                if sp:
                    expected_hidden = expected_hidden.chunk(2)[tp.rank()]
                torch.testing.assert_close(hidden, expected_hidden, atol=0, rtol=0)
                torch.testing.assert_close(loss, reference[peer], atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(
                    grad[:valid], expected_grad[first:first + valid], atol=2e-2, rtol=4e-2
                )
                self.assertEqual(grad[valid:].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
