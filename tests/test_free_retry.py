import unittest
from unittest.mock import AsyncMock, Mock
from worker.openrouter_client import OpenRouterRuntime, GeoTraceEvent

class Retry(unittest.IsolatedAsyncioTestCase):
    async def test_retry_only_before_output_on_free_router(self):
        for model, event, expected in [('openrouter/free',None,2),('openrouter/free',GeoTraceEvent.text('a'),1),('openai/gpt-4.1-mini',None,1)]:
            runtime = Mock(model_name=model)
            async def call(*args, on_event):
                if event:
                    on_event(event)
                return {'status_code':502}
            runtime._run_candidate = AsyncMock(side_effect=call)
            await OpenRouterRuntime._execute(runtime,'test',[],None,Mock(),on_event=Mock())
            self.assertEqual(runtime._run_candidate.await_count,expected)
