"""Explicit per-message approval. Only server-configured rates are accepted."""
import asyncio
import json
import os
from decimal import Decimal
import httpx


class ChatBilling:
    def __init__(self, config, user, approval, model, limit, rates):
        self.url = config.supabase_url.rstrip("/") + "/rest/v1/rpc/"
        self.headers = {"apikey": config.supabase_service_role_key,
                        "Authorization": "Bearer " + config.supabase_service_role_key}
        self.ids = {"p_user": user, "p_request": str(approval)}
        self.model, self.limit = model, limit
        self.rates = tuple(Decimal(str(rates[k])) / 1000000 for k in ("input", "output"))
        if any(not x.is_finite() or x <= 0 for x in self.rates):
            raise ValueError("Unconfigured tariff")
        self.tokens = [0, 0]
        self.charged = None
        self.pending = False

    @classmethod
    def from_request(cls, config, user, request, model):
        if not user or not request.payment_id or not request.approved_units or request.model_name != model:
            return None
        try:
            rates = json.loads(os.environ.get("MTUMISHI_APPROVED_USD_PER_MILLION", "{}"))[model]
            return cls(config, user, request.payment_id, model, request.approved_units, rates)
        except (ValueError, KeyError, ArithmeticError, TypeError):
            return None

    async def rpc(self, name, **params):
        async with httpx.AsyncClient(timeout=12) as c:
            res = await c.post(self.url + name, headers=self.headers, json={**self.ids, **params})
            res.raise_for_status()
            return res.json()

    def record(self, usage):
        if not usage:
            return
        counts = [usage.get(k) for k in ("prompt_tokens", "completion_tokens")]
        if any(type(v) is not int or v < 0 for v in counts):
            return
        self.tokens = [a+b for a,b in zip(self.tokens, counts)]

    def allowed(self, payload):
        # Conservative estimate for text models, with room for chat framing.
        size = len(json.dumps(payload).encode()) + 1024
        cost = (size+self.tokens[0])*self.rates[0] + (payload["max_tokens"]+self.tokens[1])*self.rates[1]
        return cost * (1+self.rate) * 100 <= self.limit

    async def settle(self):
        for _ in range(2):
            try:
                self.charged = await self.rpc("mtumishi_settle_ai", p_input=self.tokens[0],
                    p_output=self.tokens[1], p_input_usd=str(self.rates[0]*self.tokens[0]),
                    p_output_usd=str(self.rates[1]*self.tokens[1]))
                return
            except (httpx.HTTPError, ValueError):
                self.pending = True
        self.pending = True

    async def run(self, execute):
        self.pending = True
        self.rate = Decimal(str(await self.rpc("mtumishi_authorize_ai", p_model=self.model, p_limit=self.limit)))
        try:
            return await execute()
        finally:
            await asyncio.shield(self.settle())
            self.pending = self.charged is None
