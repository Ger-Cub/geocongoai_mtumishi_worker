import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi import FastAPI

from worker import qgis_router


class QgisApi(unittest.IsolatedAsyncioTestCase):
    async def test_auth_and_identity(self):
        app = FastAPI()
        app.include_router(qgis_router.router)
        path = "/api/v1/qgis/runs"
        key = "gcg_live_" + "a"*64
        headers = {"x-geocongo-api-key": key}
        body = {"operation_id": str(uuid4()), "prompt": "Bukavu"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://worker.test") as client:
            with patch.object(qgis_router, "forward", return_value={"status": "queued"}) as forward:
                for invalid in ({}, {"x-geocongo-api-key":"bad"}, dict(headers, authorization="Bearer x")):
                    self.assertEqual((await client.post(path, headers=invalid, json=body)).status_code, 401)
                for extra in ({"user_id":"other"}, {"context":{"environment":"desktop"}}, {"context":{"crs":"EPSG:3857"}},
                              {"context":{"bbox":[29,1,28,2]}}, {"context":{"bbox":[28,-3,29,95]}},
                              {"context":{"geometry":{"type":"Point","coordinates":[0,0]}}}):
                    self.assertEqual((await client.post(path, headers=headers, json={**body, **extra})).status_code, 400)
                forward.assert_not_called()
                await client.post(path, headers=headers, json=body)
                payload = forward.call_args.kwargs["payload"]
                self.assertNotIn(key, str(payload))
                self.assertEqual(payload["context"]["source"], "qgis")
                self.assertEqual(payload["context"]["environment"], "web")
                poly = {"type":"Polygon","coordinates":[[[28,-3],[29,-3],[29,-2],[28,-3]]]}
                await client.post(path, headers=headers, json={**body, "context":{"geometry":poly}})
                self.assertEqual(forward.call_args.kwargs["payload"]["context"]["bbox"], [28,-3,29,-2])
                job = uuid4()
                await client.get(path+"/"+str(job), headers=headers)
                forward.assert_awaited_with(key, run_id=job)

    async def test_web_cannot_accept_plugin_key(self):
        from worker import agent_stream_router, chat_router
        from fastapi import HTTPException
        with self.assertRaises(HTTPException) as sync:
            chat_router.fast_chat(chat_router.ChatMessageRequest(prompt="Bonjour"), x_geocongo_api_key="invalid")
        self.assertEqual(sync.exception.status_code, 401)
        with self.assertRaises(HTTPException) as stream:
            await agent_stream_router.stream_agent(agent_stream_router.AgentStreamRequest(prompt="Bonjour"),
                                                   None, "invalid")
        self.assertEqual(stream.exception.status_code, 401)

    async def test_download_rechecks_key_and_hash(self):
        from types import SimpleNamespace
        from io import BytesIO
        from hashlib import sha256
        from fastapi import HTTPException
        config = SimpleNamespace(supabase_url="https://db.test", supabase_service_role_key="private")
        data = b"test"
        digest = sha256(data).hexdigest()

        def handle(request):
            if request.url.host == "db.test":
                self.assertEqual(request.headers["x-geocongo-api-key"], "plugin")
                return httpx.Response(code, json={"size":4, "sha256":digest, "url":"https://r2.test/object"})
            self.assertNotIn("x-geocongo-api-key", request.headers)
            self.assertNotIn("authorization", request.headers)
            return httpx.Response(200, content=received)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            stream = BytesIO()
            args = (client, config, "plugin", uuid4(), uuid4(), "test.csv", stream)
            code = 401
            with self.assertRaises(HTTPException):
                await qgis_router.verified_file(*args)
            code, received = 200, b"TEST"
            with self.assertRaises(ValueError):
                await qgis_router.verified_file(*args)
            stream.seek(0)
            received = data
            self.assertEqual(await qgis_router.verified_file(*args), (4, digest))
            self.assertEqual(stream.read(), data)
