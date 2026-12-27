import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from dataclasses import dataclass, field
from io import BytesIO
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.models import minimax_m31_media_limits as media


@dataclass(frozen=True)
class ImageData:
    url: object
    detail: str = "high"
    max_dynamic_patch: int = 4
    preprocess_kwargs: dict = field(default_factory=lambda: {"resize": False})
    content_hash: str = "client-hash"
    max_long_side_pixel: int = 448


@dataclass(frozen=True)
class VideoData:
    url: object
    preprocess_kwargs: dict = field(default_factory=lambda: {"fps": 2})
    max_long_side_pixel: int = 672


@dataclass(frozen=True)
class Request:
    video_data: object
    marker: str = "unchanged"
    image_data: object = None


def common():
    return SimpleNamespace(ImageData=ImageData, VideoData=VideoData, pybase64=base64)


def processor(model="MiniMax-M3.1-Flash-W4A8", family="minimax_m3_vl"):
    return SimpleNamespace(hf_config=SimpleNamespace(model_type=family),
                           server_args=SimpleNamespace(model_path="test-models/" + model),
                           validate_mm_data=Mock(), io_executor=media._TrackingExecutor(Mock()))


class MediaLimitsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = self.temporary.name
        self.environment = patch.dict(os.environ, {
            media._POLICY_ENV: "auto", media._SPOOL_ENV: self.directory})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_scope_and_disable(self):
        self.assertTrue(media._enabled(processor()))
        self.assertFalse(media._enabled(processor("MiniMax-M3.0-Flash")))
        self.assertFalse(media._enabled(processor(family="other")))
        with patch.dict(os.environ, {media._POLICY_ENV: "1"}):
            self.assertTrue(media._enabled(processor("renamed")))
            self.assertFalse(media._enabled(processor(family="other")))
        with patch.dict(os.environ, {media._POLICY_ENV: "0"}):
            self.assertFalse(media._enabled(processor()))
        with patch.dict(os.environ, {media._POLICY_ENV: "bad"}):
            with self.assertRaises(ValueError):
                media._enabled(processor())

    def test_inclusive_numeric_limits(self):
        self.assertEqual(media._LIMITS, {"image": 10485760, "video": 536870912})
        for modality, limit in media._LIMITS.items():
            for size in (limit - 1, limit):
                media._check_size(size, limit, modality)
            with self.assertRaises(ValueError):
                media._check_size(limit + 1, limit, modality)

    def test_all_encoded_sources_and_boundaries(self):
        with patch.dict(media._LIMITS, {"image": 8, "video": 8}):
            for modality in media._LIMITS:
                for size in (7, 8, 9):
                    payload = b"x" * size
                    path = Path(self.directory) / "source.bin"
                    path.write_bytes(payload)
                    encoded = base64.b64encode(payload).decode()
                    sources = [payload, str(path), path.as_uri(), encoded,
                               "data:application/octet-stream;base64," + encoded]
                    for source in sources:
                        with self.subTest(modality=modality, size=size, source=type(source).__name__):
                            if size > 8:
                                with self.assertRaises(ValueError):
                                    media._write_source(source, BytesIO(), modality, common())
                            else:
                                output = BytesIO()
                                media._write_source(source, output, modality, common())
                                self.assertEqual(output.getvalue(), payload)

    def test_wrappers_preserve_metadata_and_inputs(self):
        for modality, item in (("image", ImageData(b"x")), ("video", VideoData(b"x"))):
            normalized = media._normalize_item(item, modality, self.directory, common())
            self.assertEqual(Path(normalized.url).read_bytes(), b"x")
            self.assertEqual(replace_url(normalized, item.url), item)
            self.assertEqual(item.url, b"x")
            self.assertIs(normalized.preprocess_kwargs, item.preprocess_kwargs)
            self.assertEqual(os.stat(normalized.url).st_mode & 0o777, 0o600)

    def test_preprocessed_and_decoded_pass_identity(self):
        for value in ({"format": "precomputed_embedding", "feature": object()},
                      {"format": "processor_output"}, object(), [object()], (object(),)):
            for modality in media._LIMITS:
                self.assertIs(media._normalize_item(value, modality, self.directory, common()), value)
        wrapped = ImageData(object())
        self.assertIs(media._normalize_item(wrapped, "image", self.directory, common()), wrapped)

    def test_special_files_and_invalid_uris(self):
        fifo = Path(self.directory) / "pipe"
        os.mkfifo(str(fifo))
        before = len(os.listdir("/proc/self/fd"))
        for source in (str(fifo), self.directory, "file://remote/tmp/media",
                       "file:///tmp/media?query=1", "data:image/png,plain", "data:broken"):
            with self.assertRaises(ValueError):
                media._write_source(source, BytesIO(), "image", common())
        self.assertEqual(len(os.listdir("/proc/self/fd")), before)

    def test_base64_chunks_and_padding(self):
        payload = b"x" * (media._CHUNK_SIZE + 5)
        encoded = base64.b64encode(payload).decode()
        output = BytesIO()
        media._write_source(encoded, output, "video", common())
        self.assertEqual(output.getvalue(), payload)
        for invalid in ("YQ==" + "AAAA" * (media._CHUNK_SIZE // 4), "YQ==AAAA", "%%%?", "abc"):
            with self.assertRaises(ValueError):
                media._write_source(invalid, BytesIO(), "image", common())

    def test_data_uri_header_handling_keeps_existing_loader_semantics(self):
        for header in ("data:image/png;base64", "data:image/png;BASE64", "data:image/png"):
            output = BytesIO()
            media._write_source(header + ",YQ==", output, "image", common())
            self.assertEqual(output.getvalue(), b"a")

    def test_growing_file_is_checked_while_reading(self):
        path = Path(self.directory) / "growing"
        path.write_bytes(b"x" * 9)
        actual_fstat = os.fstat
        def metadata(descriptor):
            result = actual_fstat(descriptor)
            return SimpleNamespace(st_mode=result.st_mode, st_size=8)
        with patch.dict(media._LIMITS, {"image": 8}), patch.object(os, "fstat", metadata):
            with self.assertRaises(ValueError):
                media._write_source(str(path), BytesIO(), "image", common())

    def run_process(self, callback, images=None, videos=None, service=None):
        modules = {"sglang.srt.utils": SimpleNamespace(common=common())}
        async def run():
            with patch.dict(sys.modules, modules):
                return await media._process(callback, service or processor(), images, None,
                                            "prompt", Request(videos), worker="clone")
        return asyncio.run(run())

    def test_real_async_consumer_lifetime_and_frozen_request(self):
        item = VideoData(b"video")
        paths = []
        async def consume(service, images, audios, prompt, request, **kwargs):
            await asyncio.sleep(0)
            paths.extend([images[0].url, request.video_data[0].url])
            self.assertEqual([Path(path).read_bytes() for path in paths], [b"image", b"video"])
            self.assertEqual(request.marker, "unchanged")
            self.assertIs(request.image_data, images)
            self.assertEqual(request.video_data[0].preprocess_kwargs, {"fps": 2})
            self.assertEqual(kwargs, {"worker": "clone"})
            return "processed"
        self.assertEqual(self.run_process(consume, [ImageData(b"image")], [item]), "processed")
        self.assertTrue(all(not os.path.exists(path) for path in paths))
        self.assertEqual(item.url, b"video")
        self.assertEqual(os.listdir(self.directory), [])

    def test_original_exception_and_normalizer_failure_cleanup(self):
        error = RuntimeError("decoder failure")
        async def consume(*args, **kwargs):
            raise error
        with self.assertRaises(RuntimeError) as caught:
            self.run_process(consume, [b"x"])
        self.assertIs(caught.exception, error)
        self.assertEqual(os.listdir(self.directory), [])
        callback = Mock()
        with patch.dict(media._LIMITS, {"image": 1}):
            with self.assertRaises(ValueError):
                self.run_process(callback, [b"xx"])
        callback.assert_not_called()
        self.assertEqual(os.listdir(self.directory), [])

    def test_disabled_preserves_effective_original_identity(self):
        images, videos = [b"x"], [b"v"]
        async def consume(service, actual_images, audios, prompt, request, **kwargs):
            self.assertIs(actual_images, images)
            self.assertIs(request.video_data, videos)
            return "previous-wrapper"
        with patch.dict(os.environ, {media._POLICY_ENV: "0"}):
            self.assertEqual(self.run_process(consume, images, videos), "previous-wrapper")

    def test_missing_spool_is_not_silently_defaulted(self):
        with patch.dict(os.environ, {media._SPOOL_ENV: "relative"}):
            with self.assertRaises(RuntimeError):
                self.run_process(Mock(), [b"x"])

    def test_preprocessed_only_bypasses_spool_and_preserves_request(self):
        images = [{"format": "precomputed_embedding"}]
        async def consume(service, actual_images, audios, prompt, request, **kwargs):
            self.assertIs(actual_images, images)
            self.assertIsNone(request.video_data)
            return "precomputed"
        with patch.dict(os.environ, {media._SPOOL_ENV: "invalid"}):
            self.assertEqual(self.run_process(consume, images), "precomputed")

    def test_native_validation_precedes_io(self):
        service = processor()
        error = ValueError("native validation error")
        service.validate_mm_data.side_effect = error
        with patch.object(media, "_normalize_inputs") as normalize:
            with self.assertRaises(ValueError) as caught:
                self.run_process(Mock(), [b"x"], service=service)
            self.assertIs(caught.exception, error)
            normalize.assert_not_called()

    def test_mutable_dataclass_keeps_normalized_runtime_attributes(self):
        @dataclass
        class MutableRequest:
            video_data: object
        original = MutableRequest([b"v"])
        original.batch_size = 1
        original.is_single = True
        normalized = media._replace_request(original, ["spool.png"], ["spool.mp4"])
        self.assertEqual(normalized.batch_size, 1)
        self.assertTrue(normalized.is_single)
        self.assertEqual(original.video_data, [b"v"])
        self.assertEqual(normalized.video_data, ["spool.mp4"])

    def test_init_wraps_executor_without_replacing_or_submitting_tasks(self):
        original = Mock()
        service = processor()
        service.io_executor = original
        self.assertIsNone(media._after_init(None, service))
        self.assertIs(service.io_executor.executor, original)
        wrapped = service.io_executor
        media._after_init(None, service)
        self.assertIs(service.io_executor, wrapped)
        original.submit.assert_not_called()
        with patch.dict(os.environ, {media._POLICY_ENV: "0"}):
            service.io_executor = original
            media._after_init(None, service)
            self.assertIs(service.io_executor, original)

    def test_missing_init_hook_rejects_before_spooling(self):
        service = processor()
        service.io_executor = Mock()
        with self.assertRaisesRegex(RuntimeError, "initialization Hook"):
            self.run_process(Mock(), [b"x"], service=service)
        self.assertEqual(os.listdir(self.directory), [])

    def test_partial_loader_failure_drains_remaining_io_before_cleanup(self):
        started, finish = threading.Event(), threading.Event()
        error = ValueError("first media failed")
        with ThreadPoolExecutor(max_workers=1) as executor:
            service = processor()
            service.io_executor = media._TrackingExecutor(executor)
            observed = []
            def delayed_read(path):
                started.set()
                if not finish.wait(5):
                    raise RuntimeError("test worker timeout")
                observed.append(Path(path).read_bytes())
            async def consume(service, images, *args, **kwargs):
                service.io_executor.submit(delayed_read, images[0])
                raise error
            async def run():
                with patch.dict(sys.modules, {"sglang.srt.utils": SimpleNamespace(common=common())}):
                    task = asyncio.create_task(media._process(
                        consume, service, [b"x"], None, "prompt", Request(None)))
                    while not started.is_set():
                        await asyncio.sleep(0.001)
                    await asyncio.sleep(0)
                    self.assertFalse(task.done())
                    self.assertTrue(os.listdir(self.directory))
                    finish.set()
                    with self.assertRaises(ValueError) as caught:
                        await task
                    self.assertIs(caught.exception, error)
                    self.assertEqual(observed, [b"x"])
                    self.assertEqual(os.listdir(self.directory), [])
                    self.assertIsNone(media._IO_FUTURES.get())
            asyncio.run(run())

    def test_concurrent_requests_drain_only_their_own_futures(self):
        finish = threading.Event()
        with ThreadPoolExecutor(max_workers=2) as executor:
            service = processor()
            service.io_executor = media._TrackingExecutor(executor)
            def read(path, slow):
                if slow and not finish.wait(5):
                    raise RuntimeError("test worker timeout")
                return Path(path).read_bytes()
            async def consume(service, images, *args, **kwargs):
                slow = Path(images[0]).read_bytes() == b"slow"
                service.io_executor.submit(read, images[0], slow)
                return "slow" if slow else "fast"
            async def run():
                with patch.dict(sys.modules, {"sglang.srt.utils": SimpleNamespace(common=common())}):
                    slow = asyncio.create_task(media._process(
                        consume, service, [b"slow"], None, "prompt", Request(None)))
                    fast = asyncio.create_task(media._process(
                        consume, service, [b"fast"], None, "prompt", Request(None)))
                    self.assertEqual(await asyncio.wait_for(fast, 2), "fast")
                    self.assertFalse(slow.done())
                    finish.set()
                    self.assertEqual(await slow, "slow")
                    self.assertIsNone(media._IO_FUTURES.get())
                    self.assertEqual(os.listdir(self.directory), [])
            asyncio.run(run())

    def test_cancel_consumer_keeps_files_until_it_finishes(self):
        async def run():
            entered, finish = asyncio.Event(), asyncio.Event()
            paths = []
            async def consume(service, images, *args, **kwargs):
                paths.append(images[0])
                entered.set()
                await finish.wait()
                self.assertEqual(Path(paths[0]).read_bytes(), b"x")
            with patch.dict(sys.modules, {"sglang.srt.utils": SimpleNamespace(common=common())}):
                task = asyncio.create_task(media._process(
                    consume, processor(), [b"x"], None, "prompt", Request(None)))
                await entered.wait()
                task.cancel()
                await asyncio.sleep(0)
                self.assertTrue(os.path.exists(paths[0]))
                finish.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertFalse(os.path.exists(paths[0]))
        asyncio.run(run())

    def test_cancel_io_waits_for_thread_and_cleans_up(self):
        started, finish = threading.Event(), threading.Event()
        original = media._normalize_inputs
        def normalize(*args):
            started.set()
            if not finish.wait(5):
                raise RuntimeError("test thread timeout")
            return original(*args)
        async def run():
            with patch.dict(sys.modules, {"sglang.srt.utils": SimpleNamespace(common=common())}), \
                    patch.object(media, "_normalize_inputs", normalize):
                task = asyncio.create_task(media._process(
                    Mock(), processor(), [b"x"], None, "prompt", Request(None)))
                while not started.is_set():
                    await asyncio.sleep(0.001)
                task.cancel()
                await asyncio.sleep(0)
                self.assertTrue(os.listdir(self.directory))
                finish.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertEqual(os.listdir(self.directory), [])
        asyncio.run(run())


def replace_url(item, value):
    from dataclasses import replace

    return replace(item, url=value)


class Response:
    def __init__(self, chunks=(), headers=None, status=200, url="https://allowed.test/media"):
        self.chunks = chunks
        self.headers = headers or {}
        self.status_code = status
        self.url = url
        self.closed = False
        self.iterated = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.exceptions.HTTPError(str(self.status_code))

    def iter_content(self, chunk_size):
        self.iterated = True
        if chunk_size != media._CHUNK_SIZE:
            raise AssertionError(chunk_size)
        yield from self.chunks


@unittest.skipUnless(importlib.util.find_spec("requests"), "requires deployed requests dependency")
class RemoteMediaTests(unittest.TestCase):
    def setUp(self):
        self.common = common()
        self.common._media_url_max_file_size_bytes = 8
        self.common._MAX_MEDIA_URL_REDIRECTS = 5
        self.common._MEDIA_URL_REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
        self.common._assert_media_url_allowed = Mock()
        self.session = Mock()
        self.common.get_mm_http_session = Mock(return_value=self.session)
        self.environment = patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        os.environ.pop(media._URL_LIMIT_ENV, None)

    def download(self, responses, limit=16, url="https://allowed.test/media", timeout=5):
        self.session.get.side_effect = iter(responses)
        output = BytesIO()
        media._download(url, output, limit, "video", timeout, self.common)
        return output.getvalue()

    def test_inherit_configured_limit_and_no_global_mutation(self):
        for size in (7, 8, 9):
            response = Response([b"x" * size])
            if size > 8:
                with self.assertRaises(ValueError):
                    self.download([response])
            else:
                self.assertEqual(self.download([response]), b"x" * size)
            self.assertTrue(response.closed)
        self.assertEqual(self.common._media_url_max_file_size_bytes, 8)

    def test_scoped_override_retains_modality_cap(self):
        with patch.dict(os.environ, {media._URL_LIMIT_ENV: "512"}):
            self.assertEqual(self.download([Response([b"x" * 16])]), b"x" * 16)
            with self.assertRaises(ValueError):
                self.download([Response([b"x" * 17])])
        self.assertEqual(self.common._media_url_max_file_size_bytes, 8)

    def test_invalid_override_and_timeout_fail_before_connection(self):
        for invalid in ("0", "-1", "nan", "1.0", ""):
            with patch.dict(os.environ, {media._URL_LIMIT_ENV: invalid}):
                with self.assertRaises(ValueError):
                    self.download([])
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.download([], timeout=timeout)
        self.session.get.assert_not_called()

    def test_headers_prevent_oversize_allocation(self):
        response = Response([b"never"], {"Content-Length": "9"})
        with self.assertRaises(ValueError):
            self.download([response])
        self.assertFalse(response.iterated)
        self.assertTrue(response.closed)

    def test_missing_or_invalid_headers_still_stream_checked(self):
        for headers in ({}, {"Content-Length": "bad"}, {"Content-Length": "1"}):
            response = Response([b"1234", b"56789"], headers)
            with self.assertRaises(ValueError):
                self.download([response])
            self.assertTrue(response.closed)

    def test_redirects_checked_and_stream_configuration_preserved(self):
        first = Response(headers={"Location": "/next"}, status=302)
        last = Response([b"ok"])
        self.assertEqual(self.download([first, last]), b"ok")
        self.assertEqual([call.args[0] for call in self.common._assert_media_url_allowed.call_args_list],
                         ["https://allowed.test/media", "https://allowed.test/next"])
        self.assertTrue(first.closed and last.closed)
        for call in self.session.get.call_args_list:
            self.assertTrue(call.kwargs["stream"])
            self.assertFalse(call.kwargs["allow_redirects"])
            self.assertGreater(call.kwargs["timeout"], 0)
            self.assertLessEqual(call.kwargs["timeout"], 5)

    def test_redirect_to_denied_host_never_connects(self):
        first = Response(headers={"Location": "https://denied.test/video"}, status=302)
        self.common._assert_media_url_allowed.side_effect = [None, ValueError("domain denied")]
        with self.assertRaisesRegex(ValueError, "domain denied"):
            self.download([first])
        self.assertEqual(self.session.get.call_count, 1)
        self.assertTrue(first.closed)

    def test_redirect_loop_and_http_error_close_responses(self):
        import requests

        redirects = [Response(status=302, headers={"Location": "/loop"}) for unused in range(6)]
        with self.assertRaises(requests.exceptions.TooManyRedirects):
            self.download(redirects)
        self.assertTrue(all(response.closed for response in redirects))
        response = Response(status=404)
        with self.assertRaises(requests.exceptions.HTTPError):
            self.download([response])
        self.assertTrue(response.closed)

    def test_deadline_covers_empty_body_and_last_chunk(self):
        import requests

        for chunks in ([], [b"ok"]):
            response = Response(chunks)
            with patch.object(media.time, "monotonic", side_effect=[0, 0, 6, 6]):
                with self.assertRaises(requests.exceptions.Timeout):
                    self.download([response])
            self.assertTrue(response.closed)


if __name__ == "__main__":
    unittest.main()
