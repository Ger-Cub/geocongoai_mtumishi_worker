"""Private R2 transfers from original SDK files. Never forward platform credentials to R2."""
import hashlib
import os
from uuid import UUID, uuid5

import httpx


def save_study(client, config, owner, execution, folder, manifest):
    base = config.supabase_url.rstrip("/")
    key = config.supabase_service_role_key
    headers = {"apikey": key, "Authorization": "Bearer " + key}

    def post(path, body):
        response = client.post(base + path, headers=headers, json=body)
        response.raise_for_status()
        return response.json() if response.content else None

    version = post("/rest/v1/rpc/lab_begin", dict(account_id=owner, execution_id=execution, doc=manifest))
    verified = []
    for item in manifest["artifacts"]:
        urls = post("/functions/v1/r2-storage", dict(operation="lab-transfer", owner=owner,
                                                   version=version, name=item["name"]))
        with (folder / item["name"]).open("rb") as stream:
            response = client.put(urls["put"], content=stream, headers={
                "Content-Type": item["mime"], "Content-Length": str(item["size_bytes"]),
                "If-None-Match": "*"})
        if response.status_code != 412:
            response.raise_for_status()
        digest = hashlib.sha256()
        size = 0
        with client.stream("GET", urls["get"]) as obj:
            obj.raise_for_status()
            for block in obj.iter_bytes():
                digest.update(block)
                size += len(block)
        if size != item["size_bytes"] or digest.hexdigest() != item["sha256"]:
            raise ValueError("Intégrité R2 non confirmée")
        verified.append(digest.hexdigest())
    post("/rest/v1/rpc/lab_complete", dict(account_id=owner, version=version, verified=sorted(verified)))
    return version


def archiver(config, owner, request_id):
    if not owner or os.getenv("MTUMISHI_LAB_ENABLED") != "1":
        return None

    def save(folder, manifest):
        signature = "|".join(item["sha256"] for item in manifest["artifacts"])
        execution = str(uuid5(UUID(request_id), manifest["study"] + "/" + signature))
        with httpx.Client(timeout=120, follow_redirects=False) as client:
            return save_study(client, config, owner, execution, folder, manifest)

    return save
