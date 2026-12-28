from functools import wraps
from types import SimpleNamespace

from hcu_sglang.models.minimax_m31_request_policy import _enabled, _policy_setting


_MAX_MESSAGE_BYTES = 4096
_MAX_ERRORS = 16
_TARGET = "sglang.srt.entrypoints.http_server._setup_and_run_http_server"


def _text(value, limit, fallback):
    if isinstance(value, str):
        result = value[:limit].replace("\n", " ").replace("\r", " ")
        if any(marker in result.lower() for marker in ("data:", "base64", "https://", "http://")):
            return fallback
        return result.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(value, int) and abs(value) <= 2**63:
        return str(value)
    return fallback


def _message(errors):
    lines = [f"Invalid request: {len(errors)} validation error(s)."]
    included = 0
    for error in errors[:_MAX_ERRORS]:
        location = error.get("loc", ())
        if not isinstance(location, (tuple, list)):
            location = ()
        field = ".".join(_text(part, 48, "field") for part in location[:12]) or "request"
        code = _text(error.get("type"), 64, "validation_error")
        detail = _text(error.get("msg"), 192, "Invalid value")
        line = f"{field}: {detail} [{code}]"
        if len(("\n".join(lines + [line])).encode("utf-8")) > _MAX_MESSAGE_BYTES - 96:
            break
        lines.append(line)
        included += 1
    if included < len(errors):
        lines.append(f"{len(errors) - included} additional validation error(s) omitted.")
    return "\n".join(lines)


def _install(server, exception_type):
    original = server.app.exception_handlers.get(exception_type)
    if original is None:
        raise RuntimeError("MiniMax validation handler target is unavailable")
    if getattr(original, "_hcu_minimax_bounded_validation", False):
        return

    @wraps(original)
    async def bounded(request, exception):
        path = request.url.path.removeprefix(request.scope.get("root_path", ""))
        manager = getattr(getattr(server, "_global_state", None), "tokenizer_manager", None)
        if path != "/v1/chat/completions" or not _enabled(SimpleNamespace(tokenizer_manager=manager)):
            return await original(request, exception)
        response = server.ErrorResponse(message=_message(exception.errors()), type="Bad Request", code=400)
        return server.ORJSONResponse(status_code=400, content=response.model_dump())

    bounded._hcu_minimax_bounded_validation = True
    server.app.add_exception_handler(exception_type, bounded)


def _setup_http_server(original, *args, **kwargs):
    from fastapi.exceptions import RequestValidationError
    from sglang.srt.entrypoints import http_server

    _install(http_server, RequestValidationError)
    return original(*args, **kwargs)


def register_hooks():
    if _policy_setting() == "0":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(_TARGET, _setup_http_server, HookType.AROUND)
