"""Exercise the MXFP4 packer's shared-to-global stores on concurrent CUDA streams.

Build TK_quantisation/mxfp4_v3 for the test GPU, then run
python -m unittest tests.test_mxfp4_quant_store_lifetime -v.
Set MXFP4_EXTENSION to test a build from a different directory.
"""

from importlib.machinery import PathFinder
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import os
import unittest
from pathlib import Path

import torch


class TestMXFP4QuantStoreLifetime(unittest.TestCase):
    def test_rows_64_apart_keep_their_own_payload(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        name = "mxfp4_quant_v3"
        if path := os.environ.get("MXFP4_EXTENSION"):
            spec = spec_from_file_location(name, path)
        else:
            local = Path(__file__).resolve().parents[1] / "TK_quantisation/mxfp4_v3"
            spec = PathFinder.find_spec(name, [str(local)]) or find_spec(name)
        if spec is None:
            self.skipTest("build TK_quantisation/mxfp4_v3 or set MXFP4_EXTENSION")
        quantizer = module_from_spec(spec)
        spec.loader.exec_module(quantizer)

        # In every 128-row tile, the first and last 64 rows require opposite
        # signs. In RTE mode a unit block maximum gives E8M0 byte 127 and a
        # factor of six. A pair of +6 or -6 is E2M1 byte 0x77 or 0xff.
        m, k = 1024, 8192
        top_half = torch.arange(m, device="cuda") % 128 < 64
        signs = torch.where(top_half, 1.0, -1.0).to(torch.bfloat16)
        rows = signs[:, None].expand(m, k).contiguous()
        expected = torch.where(top_half, 0x77, 0xff).to(torch.uint8)[:, None].expand(m, k // 2)

        streams = [torch.cuda.Stream() for _ in range(8)]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
        for _ in range(12):
            results = []
            for stream in streams:
                with torch.cuda.stream(stream):
                    results.append(quantizer.mxfp4_quantize_for_gemm(rows, 0))
            for stream in streams:
                torch.cuda.current_stream().wait_stream(stream)
            for packed, scales in results:
                self.assertTrue(torch.equal(packed.view(torch.uint8), expected), "packed E2M1 payload")
                self.assertTrue((scales == 127).all().item(), "E8M0 scale")


if __name__ == "__main__":
    unittest.main()
