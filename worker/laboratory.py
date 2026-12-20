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


# 5,000,000 base64 characters in the shared web parser.
INLINE_LIMIT = 3_750_000


def archive_exports(archive, paths, result, study):
    """Register one private version before the tool's temporary workspace closes."""
    import mimetypes
    import re
    from pathlib import Path
    from tempfile import TemporaryDirectory

    if archive is None:
        return None
    try:
        with TemporaryDirectory(dir=paths[0].parent) as directory:
            folder = Path(directory)
            artifacts = []
            for path in paths:
                if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", path.name):
                    raise ValueError("Nom de fichier incompatible avec le laboratoire")
                os.link(path, folder / path.name)
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                artifacts.append(dict(name=path.name, sha256=digest.hexdigest(), size_bytes=path.stat().st_size,
                                      role="file", mime=mimetypes.guess_type(path.name)[0] or "application/octet-stream"))
            manifest = dict(manifest_version="1.0", study=study, title="Export Mtumishi · " + study,
                            method=study, artifacts=artifacts)
            version = archive(folder, manifest)
            result["laboratory"] = dict(state="ready", version=version)
            return version
    except Exception:
        result["laboratory"] = dict(state="unconfirmed", warning="Sauvegarde R2 non confirmée.")
        return None


def mark_unavailable(result, names):
    result["delivery_error"] = ("Stockage privé non confirmé. Fichiers indisponibles : " + ", ".join(names)
                                + ". Vérifier la connexion et le quota ou réduire la taille de l’export.")


def offload_inline_exports(archive, items, result, study):
    """Handle large reports and forest exports from tools that already return base64."""
    from base64 import b64decode
    from pathlib import Path
    from tempfile import TemporaryDirectory

    large = [item for item in items if len(item.get("contentBase64") or "") > 5_000_000]
    if not large:
        return
    with TemporaryDirectory() as directory:
        paths = []
        for item in large:
            name = item["fileName"]
            if Path(name).name != name or name in ("", ".", ".."):
                raise ValueError("Nom de fichier invalide")
            path = Path(directory) / name
            with path.open("xb") as stream:
                stream.write(b64decode(item.pop("contentBase64"), validate=True))
            paths.append(path)
        version = archive_exports(archive, paths, result, study)
        if version:
            for item in large:
                item["labVersion"] = version
        else:
            mark_unavailable(result, [path.name for path in paths])
            for item in large:
                items.remove(item)
