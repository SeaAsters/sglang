"""Standalone K-only backing checks for a separately checked-out SGLang tree."""

import errno
import gc
import os
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.memory_pool import MHATokenToKOnlyPool, MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import base, common, mha
from sglang.srt.mem_cache.pool_host.npu_host_memory import get_host_memory_backend
from sglang.test.ci.ci_register import collect_tests

PAGE = 16
SHAPE = dict(
    size=PAGE * 4,
    page_size=PAGE,
    dtype=torch.bfloat16,
    head_num=1,
    head_dim=128,
    layer_num=2,
    enable_memory_saver=False,
)


class Runtime:
    """Fail one unregister call without changing the registered range."""

    def __init__(self):
        self.live = set()
        self.fail = False

    def cudaHostRegister(self, ptr, length, flags):
        if ptr in self.live:
            raise AssertionError("Registration still active")
        self.live.add(ptr)
        return 0

    def cudaHostUnregister(self, ptr):
        if self.fail:
            self.fail = False
            return 1
        self.live.remove(ptr)
        return 0

    def cudaGetErrorString(self, rc):
        return "injected failure"


class TestBacking(unittest.TestCase):
    def setUp(self):
        dev = MHATokenToKVPool(**SHAPE, device="cpu")
        self.anchor = mha.MHATokenToKVPoolHost(
            dev.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2,
            host_size=0,
            page_size=PAGE,
            layout="layer_first",
            pin_memory=False,
            device_capacity_tokens=dev.size,
            start_layer=dev.start_layer,
            end_layer=dev.end_layer,
        )
        self.addCleanup(self.anchor.destroy)
        self.index = MHATokenToKOnlyPool(**SHAPE, device="cpu")

    def make_pool(self, layout="layer_first", pinned=False, allocator="shm"):
        host = mha.MHATokenToKOnlyPoolHost(
            buffer_info=self.index.get_device_pool_infos()[0].buffer_info,
            anchor_host=self.anchor,
            layout=layout,
            pin_memory=pinned,
            allocator_type=allocator,
            io_backend="kernel" if layout == "page_first" else "direct",
        )
        self.addCleanup(host.destroy)
        return host

    def test_page_alias(self):
        host = self.make_pool()
        old = weakref.ref(host.allocator.mm)
        page = host.get_data_page(PAGE, flat=False)
        page.fill_(11)
        host._allocate_host_buffer()
        self.assertIsNotNone(old())
        self.assertFalse(old().closed)
        host.k_buffer.fill_(5)
        self.assertTrue((page == 11).all())
        del page
        gc.collect()
        self.assertIsNone(old())

    def test_retained_pointer_failure(self):
        host = self.make_pool("page_first")
        refs = []

        def fail(tensors, *args, **kwargs):
            refs.append((weakref.ref(host.allocator.mm), tensors[0]))
            raise RuntimeError("pointer failure")

        with patch.object(mha, "make_kernel_ptr_table", fail):
            with self.assertRaisesRegex(RuntimeError, "pointer failure"):
                host._allocate_host_buffer()
        old, _view = refs.pop()
        self.assertIsNotNone(old())
        self.assertFalse(old().closed)
        self.assertIsNone(host.fd)
        del _view
        gc.collect()
        self.assertIsNone(old())
        host._allocate_host_buffer()

    def test_late_fd_error(self):
        host = self.make_pool()
        fd = host.fd
        close = os.close

        def late_error(number):
            close(number)
            if number == fd:
                raise OSError(errno.EIO, "late close error")

        with patch.object(os, "close", late_error), self.assertLogs(level="WARNING"):
            host.destroy()
        other = os.open(os.devnull, os.O_RDONLY)
        try:
            self.assertEqual(other, fd)
            host.destroy()
            os.fstat(other)
        finally:
            try:
                close(other)
            except OSError as error:
                if error.errno != errno.EBADF:
                    raise

    def runtime(self):
        rt = Runtime()
        self.enterContext(patch.object(mha, "_is_cuda", True))
        self.enterContext(patch.object(torch.cuda, "cudart", return_value=rt))
        return rt

    def test_unregister_retry(self):
        rt = self.runtime()
        for action in ("destroy", "_allocate_host_buffer"):
            with self.subTest(action=action):
                host = self.make_pool(pinned=True)
                fd, ptr = host.fd, host.k_buffer.data_ptr()
                rt.fail = True
                if action == "destroy":
                    with self.assertLogs(level="WARNING"):
                        host.destroy()
                else:
                    with self.assertRaises(RuntimeError):
                        host._allocate_host_buffer()
                self.assertEqual(rt.live, {ptr})
                self.assertEqual(host.k_buffer.data_ptr(), ptr)
                os.fstat(fd)
                getattr(host, action)()
                host.destroy()
                self.assertFalse(rt.live)

    def test_constructor_failure(self):
        rt = self.runtime()
        indices = self.index.get_device_pool_infos()[0].buffer_info.buffers
        device_ptrs = [x.data_ptr() for x in indices]
        tensor = torch.tensor

        def make_tensor(data, *args, **kwargs):
            if isinstance(data, list) and data == device_ptrs:
                raise MemoryError("device pointer table")
            return tensor(data, *args, **kwargs)

        for fault in (
            patch.object(torch, "tensor", make_tensor),
            patch.object(base.HostKVCache, "clear", side_effect=MemoryError("slots")),
        ):
            with self.subTest(fault=fault.attribute):
                rt.live.clear()
                with fault, self.assertRaises(MemoryError):
                    self.make_pool(pinned=True)
                self.assertFalse(rt.live)

    def test_device_pages(self):
        self._round_trip()

    def test_isolated_acl_control(self):
        self._round_trip(reset_acl=True)

    def _round_trip(self, reset_acl=False):
        from sgl_kernel_npu.operators.mem_cache.memfabric.host_memory import (
            lookup_host_dva,
            uninitialize_host_memory,
        )
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            NPUMHATokenToKOnlyPool,
        )

        torch.npu.set_device(0)
        self.index = NPUMHATokenToKOnlyPool(**SHAPE, device="npu:0")
        print("NPU", torch.npu.get_device_name(0), "backend", get_host_memory_backend())
        reference = torch.arange(PAGE * 2 * 128, dtype=torch.int32).reshape(
            2, PAGE, 1, 128
        )
        trip_count = 0
        for layout in ("layer_first", "page_first", "page_first_direct"):
            with self.subTest(layout=layout):
                host = self.make_pool(layout=layout, pinned=True, allocator="default")
                for step in range(4):
                    if reset_acl and step:
                        uninitialize_host_memory()
                    if step == 2:
                        with (
                            patch.object(
                                mha,
                                "make_kernel_ptr_table",
                                side_effect=MemoryError("ptr"),
                            ),
                            self.assertRaises(MemoryError),
                        ):
                            host._allocate_host_buffer()
                        self.assertIsNone(host.k_buffer)
                        if reset_acl:
                            uninitialize_host_memory()
                    if step == 3:
                        host.destroy()
                        host.destroy()
                    if step:
                        host._allocate_host_buffer()
                    print(
                        "STEP",
                        layout,
                        step,
                        "ptr",
                        hex(host.k_buffer.data_ptr()),
                        "dva",
                        hex(lookup_host_dva(host.k_buffer)),
                        "pinned",
                        host.k_buffer.is_pinned(),
                        "reset",
                        reset_acl,
                        flush=True,
                    )
                    self.assertEqual(host.k_data_ptrs.device.type, "npu")
                    self.assertEqual(host.k_device_ptrs.device.type, "npu")
                    self.assertEqual(
                        host.k_data_ptrs.cpu().tolist(),
                        [x.data_ptr() for x in host.k_data_refs],
                    )
                    self.assertEqual(
                        host.k_device_ptrs.cpu().tolist(),
                        [x.data_ptr() for x in host.device_k_buffers],
                    )
                    cpu = ((reference + step * 23) % 127).to(torch.bfloat16)
                    for layer, device in enumerate(host.device_k_buffers):
                        device.zero_()
                        device[:PAGE].copy_(cpu[layer])
                    page = host.get_data_page(PAGE, flat=False)
                    page.fill_(-1)
                    axes = page.transpose(0, 1) if layout == "page_first" else page
                    if layout == "page_first_direct":
                        axes = axes[0]
                    for layer, device in enumerate(host.device_k_buffers):
                        axes[layer].copy_(device[:PAGE])
                    torch.npu.synchronize()
                    self.assertTrue(
                        torch.equal(axes, cpu),
                        f"D2H step {step}: {int((axes != cpu).sum())} failed; first={axes.flatten()[:4]} expected={cpu.flatten()[:4]}",
                    )
                    data = host.get_data_page(PAGE).clone()
                    host.k_buffer.zero_()
                    host.set_from_flat_data_page(2 * PAGE, data)
                    out = host.get_data_page(2 * PAGE, flat=False)
                    if layout == "page_first":
                        out = out.transpose(0, 1)
                    elif layout == "page_first_direct":
                        out = out[0]
                    for layer, device in enumerate(host.device_k_buffers):
                        device[PAGE : 2 * PAGE].copy_(out[layer])
                    torch.npu.synchronize()
                    for layer, device in enumerate(host.device_k_buffers):
                        actual = device[PAGE : 2 * PAGE].cpu()
                        self.assertTrue(
                            torch.equal(
                                actual.view(torch.uint8), cpu[layer].view(torch.uint8)
                            )
                        )
                        self.assertEqual(
                            device[2 * PAGE :].cpu().count_nonzero().item(), 0
                        )
                    trip_count += 1
                    del page, axes, out
                if reset_acl:
                    uninitialize_host_memory()
                host.destroy()
        print("BF16 two-layer page round trips", trip_count)
        self.assertEqual(trip_count, 12)


if __name__ == "__main__":
    for module in (base, common, mha):
        path = Path(module.__file__).resolve()
        print("MODULE", path)
        assert path.is_relative_to(Path.cwd() / "python" / "sglang")
    print(collect_tests(["test/registered/unit/mem_cache/test_mem_pool_host.py"]))
    unittest.main()
