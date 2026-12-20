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

    def test_large_export_survives_workspace_cleanup_and_stream(self):
        from worker.qgis_engine.executor import _collect_exports
        from worker.agent_stream_router import _split_layers_and_artifacts
        version = "12345678-1234-4567-8910-123456789abc"
        stored = {}
        def archive(folder, manifest):
            for entry in manifest["artifacts"]:
                data = (folder / entry["name"]).read_bytes()
                self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(entry["size_bytes"], len(data))
                stored[entry["name"]] = data
            return version

        for save in (archive, None, lambda *_: (_ for _ in ()).throw(ValueError("quota"))):
            result, files = {}, []
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                for name, data in [("carte.pdf", b"%PDF-" + bytes(3750000)), ("ndvi.qml", b"<qgis/>")]:
                    (root / name).write_bytes(data)
                    result[name + "_meta"] = dict(_artifact=name, sha256=hashlib.sha256(data).hexdigest())
                _collect_exports(result, root, files, save, "export_map")
            _, artifacts = _split_layers_and_artifacts(files)
            self.assertTrue(artifacts[-1]["contentBase64"])
            self.assertNotIn("contentBase64", str(result))
            if save is archive:
                self.assertEqual(artifacts[0]["labVersion"], version)
                self.assertEqual(artifacts[0]["sizeBytes"], len(stored["carte.pdf"]))
                self.assertFalse(artifacts[0]["contentBase64"])
                self.assertFalse(artifacts[0]["url"])
            else:
                self.assertEqual(len(artifacts), 1)
                self.assertIn("carte.pdf", result["delivery_error"])

    def test_large_report_uses_private_version(self):
        from worker.laboratory import offload_inline_exports
        from base64 import b64encode
        data = b"%PDF-" + bytes(3750000)
        items = [dict(fileName="rapport.pdf", contentBase64=b64encode(data).decode())]
        def save(folder, manifest):
            self.assertEqual((folder / "rapport.pdf").read_bytes(), data)
            return "version"
        offload_inline_exports(save, items, {}, "rapport")
        self.assertEqual(items, [dict(fileName="rapport.pdf", labVersion="version")])
