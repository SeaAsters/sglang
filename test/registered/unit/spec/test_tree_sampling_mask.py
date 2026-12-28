# ruff: noqa: E402
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

# Import runtime modules after installing the CPU kernel stub.
from sglang.srt.layers.logits_processor import SamplingMaskStatus
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative import spec_sampling_mask
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_sampling_mask import build_tree_sampling_mask


class TestTreeSamplingMask(CustomTestCase):
    def test_selects_policy_rows_on_the_committed_tree_path(self):
        # The first request skips a sibling. The second did not request masks.
        # The third accepts only its root and requests selected-token logprobs.
        probs = torch.ones(3, 3, 4) / 4
        probs[0, 0] = torch.tensor([0.0, 0.6, 0.4, 0.0])
        probs[0, 2] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        probs[2, 0] = torch.tensor([0.75, 0.0, 0.25, 0.0])
        for compact in (False, True):
            with self.subTest(compact=compact):
                predict = torch.tensor([2, 0, 3, 0, 0, 0, 0, 0, 0])
                ids = None
                if compact:
                    # Distinct vocabulary IDs per node expose wrong-row gathers.
                    ids = torch.arange(36).view(3, 3, 4) * 7 + 5
                    predict = ids.flatten(0, 1).gather(1, predict[:, None]).squeeze(1)
                out = build_tree_sampling_mask(
                    SimpleNamespace(
                        sampling_mask_batch_indices=torch.tensor([0, 2]),
                        facts=SamplingFacts(),
                        top_ks=torch.tensor([3, 3, 3]),
                        sampling_support_logprobs_capture_indices=torch.tensor([0]),
                    ),
                    probs,
                    predict,
                    torch.tensor([[0, 2, -1], [3, 4, 5], [6, -1, -1]]),
                    torch.tensor([2, 3, 1]),
                    max_tokens=3,
                    target_ids=ids,
                )
                self.assertEqual(out.num_accept_tokens.tolist(), [2, 1])
                self.assertEqual(out.token_ids.dtype, torch.int32)
                self.assertTrue(out.token_ids.is_contiguous())
                self.assertTrue(out.support_logprobs.is_contiguous())
                self.assertEqual(out.lengths[0, :2].tolist(), [2, 1])
                self.assertEqual(
                    out.token_ids[0, 0, :2].tolist(), [12, 19] if compact else [1, 2]
                )
                self.assertEqual(out.token_ids[0, 1, 0].item(), 82 if compact else 3)
                self.assertEqual(
                    out.token_ids[1, 0, :2].tolist(), [173, 187] if compact else [0, 2]
                )
                torch.testing.assert_close(
                    out.support_logprobs[0, 0, :2].exp(), torch.tensor([0.6, 0.4])
                )
                torch.testing.assert_close(
                    out.selected_logprobs[0, :2].exp(), torch.tensor([0.4, 1.0])
                )
                self.assertAlmostEqual(out.selected_logprobs[1, 0].exp().item(), 0.75)

    def test_mixed_greedy_mask_rejects_ties_and_missing_tokens(self):
        # A top-k cutoff tie can leave two candidates even at k=1. The last
        # row simulates a committed token outside the local target support.
        out = build_tree_sampling_mask(
            SimpleNamespace(
                sampling_mask_batch_indices=torch.arange(4),
                facts=SamplingFacts(any_greedy=True),
                top_ks=torch.tensor([2, 1, 1, 1]),
                sampling_support_logprobs_capture_indices=torch.tensor([1, 2]),
            ),
            torch.tensor(
                [[[0.75, 0.25]], [[0.0, 1.0000001]], [[0.5, 0.5]], [[1.0, 0.0]]]
            ),
            torch.tensor([0, 1, 1, 1], dtype=torch.int32),
            torch.arange(4).view(4, 1),
            torch.ones(4, dtype=torch.int32),
            max_tokens=2,
        )
        self.assertEqual(out.token_ids.dtype, torch.int32)
        self.assertEqual(out.lengths.tolist(), [[2], [1], [2], [1]])
        self.assertEqual(out.token_ids[1, 0, 0].item(), 1)
        self.assertEqual(out.selected_logprobs[1, 0].item(), 0.0)
        self.assertEqual(out.support_logprobs[0, 0, 0].item(), 0.0)
        self.assertEqual(
            out.statuses[:, 0].tolist(),
            [
                SamplingMaskStatus.OK,
                SamplingMaskStatus.OK,
                SamplingMaskStatus.INVALID,
                SamplingMaskStatus.INVALID,
            ],
        )

    def test_greedy_chain_includes_bonus_and_ignores_unfilled_slots(self):
        out = build_tree_sampling_mask(
            SimpleNamespace(
                sampling_mask_batch_indices=torch.tensor([0, 1]),
                sampling_support_logprobs_capture_indices=torch.tensor([1]),
            ),
            None,
            torch.tensor([3, 5, 1, 4, -1, -1]),
            torch.tensor([[0, 1, 2], [3, -1, -1]]),
            torch.tensor([3, 1]),
            max_tokens=2,
        )
        self.assertEqual(out.num_accept_tokens.tolist(), [3, 1])
        self.assertEqual(out.token_ids[0, :, 0].tolist(), [3, 5, 1])
        self.assertEqual(out.token_ids[1, 0, 0].item(), 4)
        self.assertEqual(out.support_logprobs[0, 0, 0].item(), 0.0)
        self.assertEqual(out.selected_logprobs.count_nonzero().item(), 0)

    def test_only_stock_tree_verifiers_admit_sampling_masks(self):
        req = SimpleNamespace(sampling_params=SimpleNamespace(top_k=2, min_p=0.0))
        spec = SimpleNamespace(
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
            speculative_use_rejection_sampling=False,
            speculative_use_block_verification=False,
            enable_multi_layer_eagle=False,
            speculative_eagle_topk=2,
        )
        validate = spec_sampling_mask.validate_spec_sampling_mask_request
        alg = SpeculativeAlgorithm
        with (
            patch.object(spec_sampling_mask, "is_cuda", return_value=True),
            patch.object(spec_sampling_mask, "get_spec", return_value=spec),
            spec_sampling_mask.envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(
                False
            ),
            spec_sampling_mask.envs.SGLANG_SIMULATE_ACC_LEN.override(0),
        ):
            for name in ("EAGLE", "EAGLE3", "NEXTN", "NGRAM", "FROZEN_KV_MTP"):
                with self.subTest(name=name):
                    self.assertIsNone(validate(req, alg.from_string(name)))
            for member in (alg.UNO, alg.STANDALONE):
                self.assertIn("not supported", validate(req, member))
            top_p_only = SimpleNamespace(
                sampling_params=SimpleNamespace(top_k=TOP_K_ALL, top_p=0.9, min_p=0.0)
            )
            for member in (alg.EAGLE, alg.NGRAM):
                error = validate(top_p_only, member)
                self.assertIn(member.name, error)
                self.assertIn("finite top_k", error)
            spec.enable_multi_layer_eagle = True
            self.assertIn("chain drafting", validate(req, alg.EAGLE))
            spec.speculative_eagle_topk = 1
            self.assertIsNone(validate(req, alg.EAGLE))
            spec.speculative_use_rejection_sampling = True
            for member in (alg.EAGLE, alg.EAGLE3, alg.from_string("NEXTN")):
                self.assertIsNone(validate(req, member))
            spec.enable_multi_layer_eagle = False
            for member in (alg.NGRAM, alg.FROZEN_KV_MTP):
                self.assertIn("target-only", validate(req, member))
            spec.speculative_eagle_topk = 2
            self.assertIn("classic chain", validate(req, alg.EAGLE))
            spec.speculative_eagle_topk = 1
            spec.speculative_use_block_verification = True
            self.assertIn("classic chain", validate(req, alg.EAGLE))
            spec.speculative_use_block_verification = False
            spec.speculative_use_rejection_sampling = False
            spec.speculative_accept_threshold_acc = 0.5
            for member in (alg.EAGLE, alg.EAGLE3, alg.NGRAM):
                self.assertIn("threshold", validate(req, member))
            spec.speculative_accept_threshold_acc = 1.0
            with patch.object(spec_sampling_mask, "is_cuda", return_value=False):
                for member in (alg.EAGLE, alg.EAGLE3, alg.NGRAM):
                    self.assertIn("CUDA", validate(req, member))

    def test_reports_overflow_for_tied_support(self):
        out = build_tree_sampling_mask(
            SimpleNamespace(
                sampling_mask_batch_indices=torch.tensor([0]),
                facts=SamplingFacts(),
                top_ks=torch.tensor([2]),
                sampling_support_logprobs_capture_indices=None,
            ),
            torch.full((1, 1, 4), 0.25),
            torch.tensor([3]),
            torch.tensor([[0]]),
            torch.tensor([1]),
            max_tokens=2,
        )
        self.assertEqual(out.statuses.item(), SamplingMaskStatus.OVERFLOW)
        self.assertEqual(out.token_ids.shape[-1], 2)

    def test_tree_status_reaches_context_parallel_replicas(self):
        from sglang.srt.speculative.eagle_utils import sync_tree_sampling_mask_status

        parallel = SimpleNamespace(
            attn_tp_group=SimpleNamespace(world_size=2, device_group="tp"),
            attn_cp_size=2,
            attn_cp_group=SimpleNamespace(world_size=2, device_group="cp"),
        )
        ok = SamplingMaskStatus.OK
        overflow = SamplingMaskStatus.OVERFLOW
        invalid = SamplingMaskStatus.INVALID
        statuses = torch.tensor([[ok, overflow, invalid]], dtype=torch.int8)
        peers = {"tp": [[overflow, ok, ok]], "cp": [[ok, invalid, ok]]}

        def all_reduce(tensor, *, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.MAX)
            torch.maximum(tensor, tensor.new_tensor(peers[group]), out=tensor)

        with (
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch(
                "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                return_value=True,
            ),
            patch.object(torch.distributed, "all_reduce", all_reduce),
        ):
            sync_tree_sampling_mask_status(statuses)
        self.assertEqual(statuses.tolist(), [[overflow, invalid, invalid]])


if __name__ == "__main__":
    unittest.main()
