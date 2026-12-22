# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import sys
import time
import unittest
from types import ModuleType
from unittest.mock import AsyncMock, Mock, patch

from hcu_sglang.disagg import encoder_errors


class MediaError(Exception):
    pass


class EncoderClientMediaExceptions(unittest.IsolatedAsyncioTestCase):
    async def check_provider(self, media_errors, utils_errors):
        server = ModuleType("sglang.srt.disaggregation.encoder.server")
        server.MMError = type("MMError", (Exception,), {})
        server.rid_lock = asyncio.Lock()
        server._get_receive_condition = AsyncMock(return_value=asyncio.Condition())
        media = ModuleType("sglang.srt.multimodal.media_io")
        utils = ModuleType("sglang.srt.utils")
        if media_errors:
            media.CLIENT_MEDIA_EXCEPTIONS = media_errors
        if utils_errors:
            utils.CLIENT_MEDIA_EXCEPTIONS = utils_errors

        exc = MediaError("invalid image")
        http = ModuleType("sglang.srt.disaggregation.encoder.http_server")
        http.__dict__.update(
            asyncio=asyncio,
            time=time,
            MMError=server.MMError,
            validate_encode_request=lambda request: None,
            dp_dispatcher=None,
            encoder=None,
            encoder_scheduler=None,
            send_sockets=None,
            execute_encode_pipeline=AsyncMock(side_effect=exc),
            ORJSONResponse=dict,
        )
        modules = {
            server.__name__: server,
            http.__name__: http,
            media.__name__: media if media_errors else None,
            utils.__name__: utils,
        }
        encoder_errors.resolve_method.cache_clear()
        self.addCleanup(encoder_errors.resolve_method.cache_clear)
        with patch.dict(sys.modules, modules):
            publish = encoder_errors.resolve_method(server.__name__, "publish")
            registry = Mock(_rid_to_meta={})
            await publish(registry, "req", 12, 2, 3)
            self.assertEqual(registry._rid_to_meta["req"]["embedding_size"], 12)

            handle = encoder_errors.resolve_method(http.__name__, "handle_encode_request")
            response = await handle({"req_id": "req"})
            self.assertEqual(response["status_code"], 400)
            self.assertEqual(response["content"]["message"], str(exc))
            self.assertTrue(encoder_errors._is_public_error(exc))
            self.assertEqual(encoder_errors.http_status_for(exc), 400)
            original = Mock()
            encoder = object()
            requests = []
            result = encoder_errors.around_stage_errors(
                original, encoder, requests, "image", exc
            )
            original.assert_called_once_with(encoder, requests, "image", exc)
            self.assertIs(result, original.return_value)

    async def test_media_io_only(self):
        await self.check_provider((MediaError,), None)

    async def test_legacy_utils_only(self):
        await self.check_provider(None, (MediaError,))

    async def test_media_io_takes_precedence(self):
        await self.check_provider((MediaError,), (ValueError,))
