import asyncio
import copy
from contextvars import ContextVar
from dataclasses import is_dataclass, replace
import math
import os
import re
import stat
import tempfile
import time
from urllib.parse import unquote, urljoin, urlparse


_POLICY_ENV = "HCU_PLUGIN_MINIMAX_M31_MEDIA_LIMITS"
_URL_LIMIT_ENV = "HCU_PLUGIN_MINIMAX_M31_MEDIA_URL_LIMIT_MIB"
_SPOOL_ENV = "HCU_PLUGIN_MINIMAX_M31_MEDIA_SPOOL_DIR"
_LIMITS = {"image": 10 * 1024 * 1024, "video": 512 * 1024 * 1024}
_CHUNK_SIZE = 64 * 1024
_TARGET = "sglang.srt.multimodal.processors.minimax_m3_vl.MiniMaxM3VLProcessor.process_mm_data_async"
_IO_FUTURES = ContextVar("minimax_m31_media_io_futures", default=None)


class _TrackingExecutor:
    def __init__(self, executor):
        self.executor = executor

    def submit(self, function, *args, **kwargs):
        future = self.executor.submit(function, *args, **kwargs)
        pending = _IO_FUTURES.get()
        if pending is not None:
            pending.append(future)
        return future

    def __getattr__(self, name):
        return getattr(self.executor, name)


def _after_init(result, processor, *args, **kwargs):
    if _enabled(processor) and not isinstance(processor.io_executor, _TrackingExecutor):
        processor.io_executor = _TrackingExecutor(processor.io_executor)
    return result


def _setting():
    value = os.getenv(_POLICY_ENV, "0")
    if value not in ("0", "auto", "1"):
        raise ValueError(f"{_POLICY_ENV} must be 0, auto or 1")
    return value


def _enabled(processor):
    setting = _setting()
    if setting == "0" or getattr(processor.hf_config, "model_type", None) != "minimax_m3_vl":
        return False
    if setting == "1":
        return True
    name = os.path.basename(os.path.normpath(str(processor.server_args.model_path))).lower()
    return re.fullmatch(r"minimax[-_]m3[._-]1[-_]flash(?:[-_].*)?", name) is not None


def _check_size(size, limit, modality):
    if size > limit:
        raise ValueError(f"MiniMax M3.1 {modality} encoded media exceeds {limit} bytes")


def _copy_chunks(chunks, output, limit, modality, deadline=None, timeout_error=None):
    total = 0
    for chunk in chunks:
        if deadline is not None and time.monotonic() > deadline:
            raise timeout_error("Timed out while downloading MiniMax media")
        if not chunk:
            continue
        total += len(chunk)
        _check_size(total, limit, modality)
        output.write(chunk)
    if deadline is not None and time.monotonic() > deadline:
        raise timeout_error("Timed out while downloading MiniMax media")
    return total


def _download(url, output, limit, modality, timeout, common):
    import requests

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("MiniMax media URL timeout must be finite and positive")
    configured = os.getenv(_URL_LIMIT_ENV)
    if configured is None:
        remote_limit = common._media_url_max_file_size_bytes
    else:
        if not re.fullmatch(r"[1-9][0-9]*", configured):
            raise ValueError(f"{_URL_LIMIT_ENV} must be a positive integer")
        remote_limit = int(configured) * 1024 * 1024
    if remote_limit:
        limit = min(limit, remote_limit)
    deadline = time.monotonic() + timeout
    session = common.get_mm_http_session()
    for redirect_count in range(common._MAX_MEDIA_URL_REDIRECTS + 1):
        prepared = requests.Request("GET", url).prepare().url
        if prepared is None:
            raise ValueError("Invalid MiniMax media URL")
        common._assert_media_url_allowed(prepared)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise requests.exceptions.Timeout("Timed out while downloading MiniMax media")
        with session.get(prepared, allow_redirects=False, stream=True, timeout=remaining) as response:
            location = response.headers.get("Location")
            if response.status_code in common._MEDIA_URL_REDIRECT_STATUS_CODES and location:
                if redirect_count == common._MAX_MEDIA_URL_REDIRECTS:
                    raise requests.exceptions.TooManyRedirects("MiniMax media redirect limit exceeded")
                url = urljoin(response.url, location)
                continue
            response.raise_for_status()
            declared = response.headers.get("Content-Length")
            if declared is not None:
                try:
                    size = int(declared)
                except ValueError:
                    size = None
                if size is not None:
                    _check_size(size, limit, modality)
            return _copy_chunks(response.iter_content(chunk_size=_CHUNK_SIZE), output,
                                limit, modality, deadline, requests.exceptions.Timeout)
    raise AssertionError("unreachable")


def _base64_chunks(source, offset, limit, modality, decode):
    length = len(source) - offset
    _check_size(max(0, length // 4 * 3 - 2), limit, modality)
    if length % 4:
        raise ValueError("Invalid base64 media length")
    for start in range(offset, len(source), _CHUNK_SIZE):
        encoded = source[start:start + _CHUNK_SIZE]
        if start + len(encoded) < len(source) and "=" in encoded:
            raise ValueError("Invalid base64 media padding")
        yield decode(encoded, validate=True)


def _write_source(source, output, modality, common):
    limit = _LIMITS[modality]
    if isinstance(source, bytes):
        _check_size(len(source), limit, modality)
        view = memoryview(source)
        return _copy_chunks((view[start:start + _CHUNK_SIZE]
                             for start in range(0, len(view), _CHUNK_SIZE)), output, limit, modality)
    if source.startswith(("http://", "https://")):
        timeout = _m31_media_timeout(modality)
        return _download(source, output, limit, modality, timeout, common)
    path = None
    if source.startswith("file://"):
        parsed = urlparse(source)
        if parsed.netloc not in ("", "localhost") or parsed.query or parsed.fragment:
            raise ValueError("Unsupported local media URI")
        path = unquote(parsed.path)
    elif source.startswith("/") or (modality == "video" and os.path.isfile(source)):
        path = source
    if path is not None:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError("MiniMax media input must be a regular file")
            _check_size(metadata.st_size, limit, modality)
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                return _copy_chunks(iter(lambda: stream.read(_CHUNK_SIZE), b""),
                                    output, limit, modality)
        finally:
            os.close(descriptor)
    offset = 0
    if source.startswith("data:"):
        comma = source.find(",")
        if comma < 0:
            raise ValueError("MiniMax media data URI must contain a comma")
        offset = comma + 1
    return _copy_chunks(_base64_chunks(source, offset, limit, modality, common.pybase64.b64decode),
                        output, limit, modality)


def _normalize_item(item, modality, directory, common):
    wrapper = isinstance(item, (common.ImageData, common.VideoData))
    source = item.url if wrapper else item
    if not isinstance(source, (str, bytes)):
        return item
    descriptor, path = tempfile.mkstemp(suffix=".png" if modality == "image" else ".mp4",
                                        dir=directory)
    with os.fdopen(descriptor, "wb") as output:
        _write_source(source, output, modality, common)
    if wrapper:
        if not is_dataclass(item):
            raise TypeError("Unsupported MiniMax media wrapper contract")
        return replace(item, url=path)
    return path


def _normalize_inputs(image_data, video_data, directory, common):
    images = ([_normalize_item(item, "image", directory, common) for item in image_data]
              if image_data is not None else None)
    videos = ([_normalize_item(item, "video", directory, common) for item in video_data]
              if video_data is not None else None)
    return images, videos


def _has_encoded(items, common):
    return any(isinstance(item.url if isinstance(item, (common.ImageData, common.VideoData))
                          else item, (str, bytes)) for item in items or [])


def _replace_request(request, images, videos):
    if is_dataclass(request):
        if request.__dataclass_params__.frozen:
            return replace(request, image_data=images, video_data=videos)
        result = copy.copy(request)
        result.image_data = images
        result.video_data = videos
        return result
    import msgspec

    return msgspec.structs.replace(request, image_data=images, video_data=videos)


async def _finish_before_cancel(awaitable):
    task = asyncio.ensure_future(awaitable)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise


async def _process(original, processor, image_data, audio_data, input_text, request_obj, **kwargs):
    if not _enabled(processor):
        return await original(processor, image_data, audio_data, input_text, request_obj, **kwargs)
    video_data = request_obj.video_data
    if not image_data and not video_data:
        return await original(processor, image_data, audio_data, input_text, request_obj, **kwargs)
    from sglang.srt.utils import common

    if not _has_encoded(image_data, common) and not _has_encoded(video_data, common):
        return await original(processor, image_data, audio_data, input_text, request_obj, **kwargs)
    processor.validate_mm_data(image_data=image_data, video_data=video_data)
    if not isinstance(processor.io_executor, _TrackingExecutor):
        raise RuntimeError("MiniMax media limits require the processor initialization Hook")
    spool = os.environ.get(_SPOOL_ENV)
    if not spool or not os.path.isabs(spool):
        raise RuntimeError(f"{_SPOOL_ENV} must name an existing absolute writable directory")
    with tempfile.TemporaryDirectory(prefix="minimax-media-", dir=spool) as directory:
        loop = asyncio.get_running_loop()
        images, videos = await _finish_before_cancel(loop.run_in_executor(
            None, _normalize_inputs, image_data, video_data, directory, common))
        normalized_request = _replace_request(request_obj, images, videos)
        pending = []
        token = _IO_FUTURES.set(pending)
        try:
            return await _finish_before_cancel(original(
                processor, images, audio_data, input_text, normalized_request, **kwargs))
        finally:
            try:
                if pending:
                    await _finish_before_cancel(asyncio.gather(
                        *(asyncio.wrap_future(future) for future in pending), return_exceptions=True))
            finally:
                _IO_FUTURES.reset(token)


def register_hooks():
    if _setting() == "0":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.multimodal.processors.minimax_m3_vl.MiniMaxM3VLProcessor.__init__",
        _after_init,
        HookType.AFTER,
    )
    HookRegistry.register(_TARGET, _process, HookType.AROUND)


def _m31_media_timeout(modality):
    if modality not in ('image', 'video'):
        raise ValueError('Unsupported media modality')
    key = 'HCU_PLUGIN_MINIMAX_M31_' + modality.upper() + '_URL_TIMEOUT_SECONDS'
    override = os.getenv(key)
    value = float(override if override is not None else os.getenv('REQUEST_TIMEOUT', '3' if modality == 'image' else '10'))
    if not math.isfinite(value) or value <= 0 or override is not None and value > 300:
        raise ValueError('Media timeout must be positive, finite; explicit override must be <=300 seconds')
    return value
