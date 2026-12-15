import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import httpx
from worker.laboratory import save_study, archiver


class Storage(unittest.TestCase):
    def test_guest(self):
        self.assertIsNone(archiver(None, None, None))

    def test_integrity(self):
        config = SimpleNamespace(supabase_url="https://db.test", supabase_service_role_key="private")
        data = b"original"
        manifest = {"artifacts": [dict(name="a.csv", mime="text/csv", size_bytes=len(data),
                                      sha256=hashlib.sha256(data).hexdigest())]}
        completed = []

        def handle(request):
            if request.url.host == "db.test":
                self.assertEqual(request.headers["authorization"], "Bearer private")
                if request.url.path.endswith("lab_begin"):
                    return httpx.Response(200, json="version")
                if request.url.path.endswith("lab_complete"):
                    completed.append(True)
                    return httpx.Response(204)
                return httpx.Response(200, json={"get":"https://r2.test/read","put":"https://r2.test/write"})
            self.assertNotIn("authorization", request.headers)
            self.assertNotIn("apikey", request.headers)
            if request.method == "PUT":
                self.assertEqual(request.headers["if-none-match"], "*")
                self.assertEqual(request.content, data)
                return httpx.Response(status)
            return httpx.Response(200, content=stored)

        with TemporaryDirectory() as tmp, httpx.Client(transport=httpx.MockTransport(handle)) as client:
            folder = Path(tmp)
            (folder/"a.csv").write_bytes(data)
            for status in [200,412]:
                stored = data
                self.assertEqual(save_study(client, config, "owner", "run", folder, manifest), "version")
                stored = b"ORIGINAL"
                with self.assertRaises(ValueError):
                    save_study(client, config, "owner", "run", folder, manifest)
            self.assertEqual(len(completed), 2)
