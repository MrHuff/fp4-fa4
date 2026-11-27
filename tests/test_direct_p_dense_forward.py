"""Run against a compiled dense D128 NVFP4-QK / MXFP4-PV extension.

DIRECTP_EXTENSION=/path/to/extension.so DIRECTP_MODULE=module_name \
    python -m unittest discover -s tests -p test_direct_p_dense_forward.py -v

With HAO_SEQ_LEN=1024, HAO_HEADS=2, and HAO_PHYSICAL_GRID_CAP=1, a single
CTA processes eight jobs. This exercises stage reuse and the last job's TMEM lifetime.
The B300 fast build at HAO_SEQ_LEN=32768 also tests scale changes during CUDA graph replay.
"""

import math
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tk_fa4.fp4_fa4_fwd.hao_direct_fp4pv_benchmark import (
    global_anchor_kv,
    load,
    prepare_native_inputs,
    quantize_mxfp4_v_effective_max,
)

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    (ROOT / "ThunderKittens/kernels/common.mk").is_file(),
    "initialize ThunderKittens to inspect the native build",
)
class TestDenseGuardBuild(unittest.TestCase):
    def test_native_policy_switch(self):
        for guard in (0, 1):
            with self.subTest(guard=guard):
                command = subprocess.check_output(
                    [
                        "make", "-sBn", "-f", "Makefile.hao_direct_fp4pv",
                        "CONFIG=standalone", "GPU=B300", "HAO_CAUSAL=0", "HAO_HEAD_DIM=128",
                        "HAO_FP4PV_MX_POLICY=fast", f"HAO_FP4PV_MX_OVERFLOW_GUARD={guard}",
                    ],
                    cwd=ROOT / "tk_fa4/fp4_fa4_fwd",
                    text=True,
                ).split()
                self.assertIn(f"-DTK_HAO_DIRECT_FP4PV_MX_SHIFTLESS_SOFTMAX={1 - guard}", command)
                self.assertIn(f"-DTK_HAO_DIRECT_FP4PV_MX_SHIFTLESS_CORR_BYPASS={1 - guard}", command)


def pack_qk(rows, batch, heads, dim):
    # Each row repeats one exactly representable value across all channels.
    levels = rows.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    magnitude = torch.searchsorted(levels, rows.abs())
    code = magnitude.to(torch.uint8) | ((rows < 0).to(torch.uint8) << 3)
    packed = (code | (code << 4)).view(1, -1, 1, 1)
    payload = packed.expand(batch, -1, heads, dim // 2).contiguous()
    return payload.view(torch.float4_e2m1fn_x2)


def uniform_native_inputs(top, packed_v, k_byte):
    batch, seq, heads, kv_heads = (top[k] for k in ("batch", "seqlen", "heads", "kv_heads"))
    tiles = seq // 128
    scale_pages = 1 if top["nv_qk_compact_folded_scales"] else 2
    fp4, scale_dtype = torch.float4_e2m1fn_x2, torch.float8_e4m3fn

    def filled(shape, byte, dtype):
        return torch.full(shape, byte, device="cuda", dtype=torch.uint8).view(dtype)

    return (
        filled((batch, heads, seq, 64), 0x22, fp4),
        filled((batch, tiles, heads * scale_pages, 512), 0x38, scale_dtype),
        torch.ones((batch, heads), dtype=torch.float32, device="cuda"),
        filled((batch, kv_heads, seq, 64), k_byte, fp4),
        filled((batch, 2 * tiles, kv_heads * scale_pages, 512), 0x38, scale_dtype),
        torch.ones((batch, kv_heads), dtype=torch.float32, device="cuda"),
        packed_v.expand(batch, kv_heads, 128, seq // 2).contiguous().view(fp4),
        filled((batch, tiles, kv_heads, 512), 127, scale_dtype),
    )


@unittest.skipUnless(
    os.getenv("DIRECTP_EXTENSION"), "set DIRECTP_EXTENSION to run the GPU kernel"
)
class TestDenseDirectP(unittest.TestCase):
    def test_terminal_output_preserves_constant_values(self):
        path = Path(os.environ["DIRECTP_EXTENSION"])
        ext = load(path, os.getenv("DIRECTP_MODULE", path.name.split(".")[0]))
        top = ext.read_hao_direct_topology()
        if not (
            not top["causal"] and top["dqk"] == top["dvo"] == top["key_tile"] == 128
            and top["qk_format"] == "nvfp4_e4m3_block16"
            and top["pv_format"] == "mxfp4_e8m0_block32" and top["mx_quantized_denom"]
            and top["mx_denom_words"] == 4 and not top["fake_denom_ceiling"]
        ):
            self.skipTest("requires dense D128 NVFP4 QK and MXFP4 PV with a full quantized denominator")

        batch, seq, heads, kv_heads = (top[k] for k in ("batch", "seqlen", "heads", "kv_heads"))
        # Every key has the same V in a given head and channel. Each output
        # must recover that value, including the final tile before TMEM is freed.
        channel = torch.arange(128, device="cuda")
        head = torch.arange(kv_heads, device="cuda")[:, None]
        index = (head + channel) % 7
        nibble = torch.tensor([7, 15, 5, 13, 3, 11, 0], dtype=torch.uint8, device="cuda")[index]
        packed_v = (nibble | (nibble << 4)).unsqueeze(-1)
        inputs = uniform_native_inputs(top, packed_v, k_byte=0)
        values = torch.tensor(
            [1, -1, 0.5, -0.5, 0.25, -0.25, 0], dtype=torch.bfloat16, device="cuda"
        )[index]
        expected = values.repeat_interleave(heads // kv_heads, dim=0)
        # Successive two-stage jobs use opposite query signs. They still
        # return the constant V, but must normalize with their own row sums.
        q_tiles = inputs[0].view(torch.uint8).view(batch, heads, seq // 128, 128, 64)
        q_tiles[:, :, 2::4].fill_(0xAA)
        q_tiles[:, :, 3::4].fill_(0xAA)
        out = torch.empty((batch, seq, heads, 128), dtype=torch.bfloat16, device="cuda")
        lse = torch.empty((batch, heads, 1, seq), dtype=torch.float32, device="cuda")
        with patch.dict(os.environ, {"TK_FA4_FP4PV_FWD_CONFIG": top["route"]}):
            for k_byte in (0, 0x22):
                k = inputs[3].view(torch.uint8)
                k.fill_(k_byte)
                if k_byte:
                    k[:, :, 32::64, :] = 0xAA
                for save_lse in (True, False):
                    out.fill_(17)
                    lse.fill_(math.nan if save_lse else 97)
                    ext.forward_hao_direct_fp4pv(*inputs, out, lse, 0, True, save_lse)
                    self.assertTrue((out == expected).all().item())
                    self.assertTrue((lse.isfinite() if save_lse else lse == 97).all().item())

    def test_shiftless_row_statistics_on_persistent_jobs(self):
        path = Path(os.environ["DIRECTP_EXTENSION"])
        ext = load(path, os.getenv("DIRECTP_MODULE", path.name.split(".")[0]))
        top = ext.read_hao_direct_topology()
        batch, seq, heads = (top[k] for k in ("batch", "seqlen", "heads"))
        if not (
            top["mx_shiftless_softmax"] and not top["causal"]
            and top["qk_format"] == "nvfp4_e4m3_block16"
            and top["pv_format"] == "mxfp4_e8m0_block32"
            and top["dqk"] == top["dvo"] == top["key_tile"] == 128
            and 512 <= seq <= 4096
        ):
            self.skipTest("requires a small dense shiftless D128 build")

        # The two query signs favor different keys and values. A mixed job
        # must produce the same row as an otherwise identical single-sign run.
        packed_v = torch.full((seq // 128, 64), 0x77, dtype=torch.uint8, device="cuda")
        packed_v[:, 32:48] = 0xFF
        inputs = uniform_native_inputs(top, packed_v.flatten(), k_byte=0x22)
        keys = inputs[3].view(torch.uint8).view(batch, top["kv_heads"], seq // 128, 128, 64)
        keys[:, :, :, 64:96] = 0xAA
        query = inputs[0].view(torch.uint8)
        negative = (torch.arange(seq, device="cuda") // 256) % 2 == 1
        out = torch.empty((batch, seq, heads, 128), dtype=torch.bfloat16, device="cuda")
        lse = torch.empty((batch, heads, 1, seq), dtype=torch.float32, device="cuda")
        with patch.dict(os.environ, {"TK_FA4_FP4PV_FWD_CONFIG": top["route"]}):
            references = []
            for byte in (0x22, 0xAA):
                query.fill_(byte)
                ext.forward_hao_direct_fp4pv(*inputs, out, lse, 0, True, True)
                self.assertTrue(out.isfinite().all().item() and lse.isfinite().all().item())
                references.append((out.clone(), lse.clone()))
            (pos_out, pos_lse), (neg_out, neg_lse) = references
            self.assertFalse(torch.equal(pos_out, neg_out))
            expected = torch.where(negative.view(1, seq, 1, 1), neg_out, pos_out)
            expected_lse = torch.where(negative, neg_lse, pos_lse)
            query.fill_(0x22)
            query[:, :, negative] = 0xAA
            for save_lse in (True, False):
                out.fill_(math.nan)
                lse.fill_(97)
                ext.forward_hao_direct_fp4pv(*inputs, out, lse, 0, True, save_lse)
                self.assertTrue(torch.equal(out, expected))
                if save_lse:
                    self.assertTrue(torch.equal(lse, expected_lse))
                else:
                    self.assertTrue((lse == 97).all().item())

    def test_wan_sampled_anchor_retains_all_four_score_quarters(self):
        path = Path(os.environ["DIRECTP_EXTENSION"])
        ext = load(path, os.getenv("DIRECTP_MODULE", path.name.split(".")[0]))
        top = ext.read_hao_direct_topology()
        if not (
            top["mx_global_anchor128"] and top["mx_shiftless_softmax"]
            and not top["causal"] and top["dqk"] == top["dvo"] == top["key_tile"] == 128
            and (top["mx_global_anchor_margin_log2"], top["mx_stored_scale_shift_log2"])
            in ((110, 16), (112, 14))
        ):
            self.skipTest("requires the Wan bundle's shiftless 128-key anchor")

        batch, seq, heads = (top[k] for k in ("batch", "seqlen", "heads"))
        tiles = seq // 128
        # Every score is equal. A repeated identity V tile exposes the weight
        # of each key position in a different output channel, including Q1 and Q2.
        identity = torch.eye(128, device="cuda", dtype=torch.uint8) * 7
        v = (identity[:, ::2] | (identity[:, 1::2] << 4)).repeat(1, tiles)
        inputs = uniform_native_inputs(top, v, k_byte=0x22)
        out = torch.empty((batch, seq, heads, 128), dtype=torch.bfloat16, device="cuda")
        lse = torch.empty((batch, heads, 1, seq), dtype=torch.float32, device="cuda")
        with patch.dict(os.environ, {"TK_FA4_FP4PV_FWD_CONFIG": top["route"]}):
            for save_lse in (True, False):
                out.fill_(math.nan)
                lse.fill_(math.nan if save_lse else 17.0)
                ext.forward_hao_direct_fp4pv(*inputs, out, lse, 0, True, save_lse)
                self.assertTrue((out == 1.0 / 128).all().item())
                self.assertTrue((lse.isfinite() if save_lse else lse == 17.0).all().item())

    def test_scale_changes_in_cuda_graph(self):
        path = Path(os.environ["DIRECTP_EXTENSION"])
        ext = load(path, os.getenv("DIRECTP_MODULE", path.name.split(".")[0]))
        top = ext.read_hao_direct_topology()
        if not top.get("mx_qk_scale_scan"):
            self.skipTest("requires the dense Q/K scale scan")

        batch, seq, heads, kv_heads, dim = (
            top[key] for key in ("batch", "seqlen", "heads", "kv_heads", "dqk")
        )
        generator = torch.Generator(device="cuda").manual_seed(42)

        def payload(shape):
            packed = torch.randint(
                256, shape, dtype=torch.uint8, device="cuda", generator=generator
            )
            return packed.view(torch.float4_e2m1fn_x2)

        def scales(shape, code):
            return torch.full(shape, code, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)

        q = payload((batch, heads, seq, dim // 2))
        k = payload((batch, kv_heads, seq, dim // 2))
        v = payload((batch, kv_heads, dim, seq // 2))
        tiles = seq // 128
        scale_rows = 1 if top["nv_qk_compact_folded_scales"] else dim // 64
        qs = scales((batch, tiles, heads * scale_rows, 512), 0x38)
        ks = scales((batch, 2 * tiles, kv_heads * scale_rows, 512), 0x38)
        vs = scales((batch, tiles, kv_heads, 512), 127)
        q_global = torch.full((batch, heads), 256.0, device="cuda", dtype=torch.float32)
        k_global = torch.ones((batch, kv_heads), device="cuda", dtype=torch.float32)
        # Reversing both signs preserves the QK product and exercises the general selector.
        q_negative, k_negative = -q_global, -k_global
        out = torch.empty((batch, seq, heads, dim), dtype=torch.bfloat16, device="cuda")
        lse = torch.empty((batch, heads, 1, seq), dtype=torch.float32, device="cuda")
        reference, reference_lse = torch.empty_like(out), torch.empty_like(lse)

        def forward(q_scale, k_scale, output, logsumexp):
            ext.forward_hao_direct_fp4pv(
                q, qs, q_scale, k, ks, k_scale, v, vs, output, logsumexp, 0, True, True
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        route = {"TK_FA4_FP4PV_FWD_CONFIG": top["route"]}
        with patch.dict(os.environ, route), torch.cuda.stream(stream):
            forward(q_global, k_global, out, lse)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                forward(q_global, k_global, out, lse)
            for code in (0x38, 0x7F, 0x38, 0x80, 0xFF, 0x38):
                with self.subTest(local_scale=code):
                    ks.view(torch.uint8)[..., ::47].fill_(code)
                    graph.replay()
                    forward(q_negative, k_negative, reference, reference_lse)
                    self.assertTrue(torch.equal(out.view(torch.uint8), reference.view(torch.uint8)))
                    self.assertTrue(torch.equal(lse.view(torch.uint8), reference_lse.view(torch.uint8)))

    def test_output_and_lse(self):
        path = Path(os.environ["DIRECTP_EXTENSION"])
        ext = load(path, os.getenv("DIRECTP_MODULE", path.name.split(".")[0]))
        top = ext.read_hao_direct_topology()
        self.assertFalse(top["causal"])
        self.assertEqual((top["dqk"], top["dvo"], top["key_tile"]), (128, 128, 128))
        self.assertGreaterEqual(top["seqlen"], 256)
        self.assertEqual(top["debug_lse_stat"], 0)
        cases = [
            "positive", "negative", "late_maximum", "ordinary", "stage_rescale",
            "lane_rescale", "quarter_scales", "rotated_quarter_scales",
        ]
        if top.get("mx_shared_p_lookahead"):
            cases.append("next_query_pair")
        fast_affine = any(
            math.isclose(top["mx_affine_a"], a, rel_tol=1e-6)
            and math.isclose(top["mx_affine_b"], b, rel_tol=1e-6)
            for a, b in ((1.5, 1.2), (1.6, 0.95))
        )
        if (
            fast_affine and top.get("mx_overflow_guard") and top["mx_quantized_denom"]
            and top["mx_scale_select"] == 1 and top["mx_p_effective_max"] == 6
            and top["mx_pwl_exp2_mode"] == 23 and top["mx_max_sample_bias_x2"] == 0
            and not (top["mx_global_anchor128"] or top["mx_global_anchor32"])
        ):
            cases.append("scale_rounding_boundary")
        with patch.dict(os.environ, {"TK_FA4_FP4PV_FWD_CONFIG": top["route"]}):
            for case in cases:
                with self.subTest(case=case):
                    self.check_case(ext, top, case)

    def check_case(self, ext, top, case):
        batch, seq, heads, kv_heads, dim = (
            top[key] for key in ("batch", "seqlen", "heads", "kv_heads", "dqk")
        )
        q = torch.full((seq,), 4, device="cuda", dtype=torch.bfloat16)
        k = torch.full_like(q, 4)
        v = torch.full_like(q, 16)
        query_group = seq // 2
        q_decode = 1.0
        if case == "negative":
            k.fill_(-4)
        elif case == "late_maximum":
            # The penultimate logical key is outside both global anchor samples.
            # Opposite query signs put essentially all mass on different V values.
            q[seq // 2 :] = -4
            k.fill_(-4)
            k[-2] = 4
            v.fill_(1)
            v[-2] = -1
            q_decode = 64.0
        elif case == "scale_rounding_boundary":
            # This FP32 decode puts the second quarter exactly at exponent -2
            # after the multiply rounds. Fusing the later bias rounds it to -3.
            q_decode = 0.09864001721143723
            q.fill_(1)
            k.zero_()
            k.view(-1, 4, 32)[:, 1] = -1.5
            v.zero_()
            v.view(-1, 4, 32)[:, 1] = 1
        elif case == "ordinary":
            q.fill_(0.5)
            k.fill_(0)
            k[seq // 2 :] = 0.5
            v.fill_(1)
            v[seq // 2 :] = -1
        elif case in ("quarter_scales", "rotated_quarter_scales"):
            # Opposite query signs select different 32-key quarters of each
            # tile. Rotate both K and V to exercise all four scale-byte positions.
            q.fill_(1.5)
            q[seq // 2 :] = -1.5
            offset = int(case == "rotated_quarter_scales")
            for dest, values in ((k, [-3, 1, 3, -1]), (v, [1, -2, 4, -0.5])):
                quarters = dest.new_tensor(values).roll(offset)
                dest.view(-1, 4, 32).copy_(quarters.view(1, 4, 1))
        elif case == "next_query_pair":
            # Consecutive jobs use opposite queries. The favored 32 keys rotate
            # on every tile so using scores from the next QK changes their V.
            query_group = 256
            q.fill_(1)
            q.view(-1, query_group)[1::2] = -1
            tile = torch.arange(seq // 128, device="cuda")
            for dest, low, high in ((k, -2, 3), (v, -1, 1)):
                dest.fill_(low)
                dest.view(-1, 4, 32)[tile, tile % 4] = high
        elif case in ("stage_rescale", "lane_rescale"):
            # A new extremum rescales only one sign of Q.
            query_group = 128 if case == "stage_rescale" else 1
            q.fill_(1)
            q.view(-1, query_group)[1::2] = -1
            k.zero_()
            k[0], k[seq // 4], k[seq // 2], k[-2] = 1, -2, 2, 4
            v.fill_(1)
            v[-2] = -1

        # Two query values cover all rows and heads. Repeated channels make
        # q*k*sqrt(dim) the exact scaled dot product without an S-by-S allocation.
        scores = (
            q[[0, query_group]].float()[:, None] * q_decode
            * k.float()[None, :] * math.sqrt(dim)
        )
        expected_o = scores.softmax(dim=-1) @ v.float()
        expected_lse = scores.logsumexp(dim=-1)

        if top["mx_global_anchor128"] or top["mx_global_anchor32"]:
            samples = 128 if top["mx_global_anchor128"] else 32
            k = global_anchor_kv(k.view(1, seq, 1, 1), samples).flatten()
            v = global_anchor_kv(v.view(1, seq, 1, 1), samples).flatten()
        # Unit E4M3 scales in the public native Q/K layout.
        scales = torch.full(
            (32, 4, seq // 128, 4, dim // 64, heads, batch),
            0x38, device="cuda", dtype=torch.uint8,
        )
        v_bshd = v.view(1, seq, 1, 1).expand(batch, seq, kv_heads, dim)
        if case in ("stage_rescale", "lane_rescale", "next_query_pair"):
            stripes = v.new_tensor([1, -2, 4, -0.5, -1, 2, -4, 0.5]).repeat_interleave(16)
            v_bshd = v_bshd * stripes
            expected_o = expected_o[:, None] * stripes
        v_packed, v_scales = quantize_mxfp4_v_effective_max(v_bshd, 6.0)
        p = prepare_native_inputs(
            pack_qk(q, batch, heads, dim), pack_qk(k, batch, kv_heads, dim), v_packed,
            scales, scales[..., :kv_heads, :], v_scales, "nvfp4", "mxfp4", batch, seq, heads, dim, dim,
            kv_heads=kv_heads,
            compact_folded_qk_scales=top["nv_qk_compact_folded_scales"],
            q_global_decode=q_decode,
        )
        out = torch.full((batch, seq, heads, dim), torch.nan, device="cuda", dtype=torch.bfloat16)
        lse = torch.full((batch, heads, 1, seq), torch.nan, device="cuda", dtype=torch.float32)
        ext.forward_hao_direct_fp4pv(
            p.q_fp4_bhsd, p.q_scale_prepared, p.q_global_scale,
            p.k_fp4_bhsd, p.k_scale_prepared, p.k_global_scale,
            p.v_fp4_bhds, p.v_scale_prepared, out, lse, 0, True, True,
        )
        if case == "scale_rounding_boundary":
            # The four quarters contribute 6, 4 * 2^-2, 6, and 6. Only
            # the second has a nonzero V. LSE restores the common P divisor.
            self.assertTrue((out == out.new_tensor(1.0 / 19)).all().item())
            quantized_lse = lse.new_tensor(math.log(seq * 19.0 / 24.0))
            torch.testing.assert_close(lse, quantized_lse.expand_as(lse), rtol=0, atol=0.002)
            return
        output_groups = out.unflatten(1, (-1, query_group))
        lse_groups = lse.unflatten(-1, (-1, query_group))
        for i in range(2):
            actual_o = output_groups[:, i::2].float()
            actual_lse = lse_groups[..., i::2, :]
            # Ordinary rows mix two nonzero probabilities in an MXFP4 block.
            # Their represented weights depend on the policy's K/V order.
            torch.testing.assert_close(
                actual_o, expected_o[i].expand_as(actual_o),
                rtol=0.05 if case == "ordinary" else 0.0, atol=0.01,
            )
            torch.testing.assert_close(
                actual_lse, expected_lse[i].expand_as(actual_lse), rtol=0, atol=0.02,
            )
