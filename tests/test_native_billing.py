from unittest import TestCase
from types import SimpleNamespace
from worker.runtime import estimate_final_units

class NativeBilling(TestCase):
    def test_only_plain_native_greetings_are_free(self):
        job = SimpleNamespace(prompt=" Bonjour !", context_json={}, units_reserved=12)
        result = dict(status="completed", metadata={"requested_runtime": "native"})
        self.assertEqual(estimate_final_units(job, result), 0)
        for changes in (dict(steps=[{"tool":"study"}]), dict(deliverables=["raster"]),
                        dict(metadata={"requested_runtime":"antigravity"})):
            self.assertEqual(estimate_final_units(job, {**result, **changes}), 12)
        job.context_json = {"gundua_study":"deforestation"}
        self.assertEqual(estimate_final_units(job, result), 12)
        job.context_json = {}
        job.prompt = "Bonjour, analyse ma zone"
        self.assertEqual(estimate_final_units(job, result), 12)
