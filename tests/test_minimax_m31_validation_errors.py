import asyncio
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang.models import minimax_m31_validation_errors as policy


class MiniMaxValidationErrorTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {"HCU_PLUGIN_MINIMAX_M31_REQUEST_POLICY": "auto"})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_large_inputs_and_context_are_not_serialized(self):
        class Unprintable:
            def __str__(self):
                raise AssertionError("Raw input or context must not be stringified")
        errors = [dict(loc=("body", "messages", 0, "video_url", "fps"), type="greater_than",
            msg="Input should be greater than 0", input=Unprintable(), ctx=Unprintable()) for unused in range(27)]
        result = policy._message(errors)
        self.assertIn("27 validation error(s)", result)
        self.assertIn("video_url.fps", result)
        self.assertIn("additional validation error(s) omitted", result)
        self.assertLessEqual(len(result.encode()), policy._MAX_MESSAGE_BYTES)

    def test_unicode_surrogates_long_messages_and_media_are_bounded(self):
        errors = [dict(loc=("界" * 1000,) * 20, type="value_error", msg="界" * 10000),
            dict(loc=("body",), type="value_error", msg="data:video/mp4;base64,SECRET"),
            dict(loc=("\ud800",), type="value_error", msg="broken \ud800")] * 100
        result = policy._message(errors)
        self.assertLessEqual(len(result.encode()), policy._MAX_MESSAGE_BYTES)
        self.assertNotIn("SECRET", result)

    def server(self, model_type="minimax_m3_vl"):
        original = Mock()
        async def fallback(request, exception):
            return original(request, exception)
        app = SimpleNamespace(exception_handlers={ValueError: fallback})
        app.add_exception_handler = lambda kind, handler: app.exception_handlers.__setitem__(kind, handler)
        config = SimpleNamespace(model_path="test-models/MiniMax-M3.1-Flash-test",
            hf_config=SimpleNamespace(model_type=model_type))
        factory = lambda **values: SimpleNamespace(model_dump=lambda: values)
        server = SimpleNamespace(app=app, _global_state=SimpleNamespace(
            tokenizer_manager=SimpleNamespace(model_config=config)), ErrorResponse=factory,
            ORJSONResponse=lambda **values: values)
        return server, original

    def request(self, path="/v1/chat/completions", root=""):
        return SimpleNamespace(url=SimpleNamespace(path=path), scope=dict(root_path=root))

    def test_registered_handler_is_replaced_and_original_shape_is_preserved(self):
        server, original = self.server()
        policy._install(server, ValueError)
        exception = SimpleNamespace(errors=lambda: [dict(type="greater_than", loc=("body", "fps"), msg="positive required")])
        result = asyncio.run(server.app.exception_handlers[ValueError](self.request(), exception))
        self.assertEqual(result["status_code"], 400)
        self.assertEqual(result["content"]["type"], "Bad Request")
        self.assertEqual(result["content"]["code"], 400)
        self.assertIn("fps", result["content"]["message"])
        original.assert_not_called()

    def test_disabled_other_model_and_other_api_preserve_effective_handler(self):
        for model_type, setting, path in [("other_model", "auto", "/v1/chat/completions"),
                ("minimax_m3_vl", "0", "/v1/chat/completions"),
                ("minimax_m3_vl", "auto", "/v1/responses"),
                ("minimax_m3_vl", "auto", "/generate")]:
            with self.subTest(model_type=model_type, setting=setting, path=path):
                server, original = self.server(model_type)
                policy._install(server, ValueError)
                request = self.request(path)
                exception = object()
                with patch.dict(os.environ, {"HCU_PLUGIN_MINIMAX_M31_REQUEST_POLICY": setting}):
                    asyncio.run(server.app.exception_handlers[ValueError](request, exception))
                original.assert_called_once_with(request, exception)

    def test_root_path_and_duplicate_installation(self):
        server, original = self.server()
        policy._install(server, ValueError)
        handler = server.app.exception_handlers[ValueError]
        policy._install(server, ValueError)
        self.assertIs(server.app.exception_handlers[ValueError], handler)
        result = asyncio.run(handler(self.request("/proxy/v1/chat/completions", "/proxy"),
            SimpleNamespace(errors=lambda: [])))
        self.assertEqual(result["status_code"], 400)
        original.assert_not_called()

    def test_missing_handler_is_not_silently_accepted(self):
        server, unused = self.server()
        server.app.exception_handlers.clear()
        with self.assertRaisesRegex(RuntimeError, "target is unavailable"):
            policy._install(server, ValueError)

    def test_registration_and_disabled_policy(self):
        registry = SimpleNamespace(register=Mock())
        hook_type = SimpleNamespace(AROUND=object())
        with patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": SimpleNamespace(
                HookRegistry=registry, HookType=hook_type)}):
            policy.register_hooks()
            registry.register.assert_called_once_with(policy._TARGET, policy._setup_http_server, hook_type.AROUND)
            registry.register.reset_mock()
            with patch.dict(os.environ, {"HCU_PLUGIN_MINIMAX_M31_REQUEST_POLICY": "0"}):
                policy.register_hooks()
            registry.register.assert_not_called()

    def test_http_setup_wrapper_installs_before_forwarding_arguments(self):
        server, unused = self.server()
        def launch(*args, **kwargs):
            self.assertTrue(server.app.exception_handlers[ValueError]._hcu_minimax_bounded_validation)
            self.assertEqual(args, ("unchanged-args",))
            self.assertEqual(kwargs, dict(callback="unchanged-callback"))
            return "unchanged-result"
        with patch.dict(sys.modules, {"fastapi.exceptions": SimpleNamespace(RequestValidationError=ValueError),
                "sglang.srt.entrypoints": SimpleNamespace(http_server=server)}):
            result = policy._setup_http_server(launch, "unchanged-args", callback="unchanged-callback")
        self.assertEqual(result, "unchanged-result")


if __name__ == "__main__":
    unittest.main()
