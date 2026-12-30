"""A fresh passage registry for each answer, shared only across its tool calls."""
import ast
import hashlib
import html
import json
import re
from threading import Lock


def _unwrap_serialized_excerpt(raw):
    """Extract clean readable text from dict/JSON/Python-dict-stringified chunks without eval."""
    if raw is None:
        return "", {}
    if isinstance(raw, dict):
        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        text = raw.get("content") or raw.get("text") or raw.get("excerpt") or raw.get("summary") or ""
        return _unwrap_serialized_excerpt(text)[0] if isinstance(text, (dict, str)) and str(text).lstrip().startswith("{") else str(text), {**meta, **raw}

    s = str(raw).strip()
    if s.startswith("{"):
        parsed = None
        if s.endswith("}"):
            try:
                parsed = json.loads(s)
            except Exception:
                try:
                    parsed = ast.literal_eval(s)
                except Exception:
                    parsed = None
        if isinstance(parsed, dict):
            return _unwrap_serialized_excerpt(parsed)
        # Handle truncated serialized dicts lacking a closing brace
        m = re.match(r"""^\{\s*(?:'|")(?:content|text|excerpt)(?:'|")\s*:\s*(['"])([\s\S]*)$""", s)
        if m:
            inner = re.sub(r"""(?:'|")\s*,?\s*\}?$""", "", m.group(2))
            return inner.replace("\\'", "'").replace('\\"', '"'), {}
    return s, {}


def clean_excerpt_text(raw, max_len=900):
    text, _ = _unwrap_serialized_excerpt(raw)
    text = html.unescape(text)
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", " ")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= max_len:
        return text
    window = text[:max_len]
    last_end = max(window.rfind(". "), window.rfind("! "), window.rfind("? "), window.rfind(".\n"))
    if last_end >= int(max_len * 0.45):
        return window[: last_end + 1].strip()
    last_space = window.rfind(" ")
    if last_space >= int(max_len * 0.5):
        return f"{window[:last_space].strip()}…"
    return f"{window.strip()}…"


def _coerce_page(val):
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int) and val > 0:
        return val
    if isinstance(val, str) and val.strip().isdigit():
        num = int(val.strip())
        return num if num > 0 else None
    return None


class References:
    def __init__(self):
        self.by_id = {}
        self.lock = Lock()

    def register(self, rows, tool):
        output = []
        with self.lock:
            for raw in rows:
                row = {**raw}
                row.pop("citation_number", None)
                title = row.get("title") or row.get("titre") or row.get("name")
                if not title or (tool == "pekua_search_catalog" and row.get("item_type") != "document"):
                    output.append(row)
                    continue
                doc = row.get("document_id") or row.get("documentId") or row.get("item_id") or row.get("id")
                url = row.get("document_url") or row.get("documentUrl") or row.get("url")
                author = row.get("author") or row.get("auteur")
                year = row.get("year") or row.get("annee")
                row_meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                page = _coerce_page(row.get("page_number") or row.get("page") or row_meta.get("page_number"))
                doi = row.get("doi")
                chunks = row.get("relevant_chunks") or row.get("relevantChunks") or [
                    row.get("excerpt") or row.get("content") or row.get("chunk_text") or row.get("summary")
                ]
                passages = []
                for chunk in chunks if isinstance(chunks, list) else [chunks]:
                    raw_text, chunk_meta = _unwrap_serialized_excerpt(chunk)
                    excerpt = clean_excerpt_text(raw_text, 900)
                    c_meta = chunk_meta.get("metadata") if isinstance(chunk_meta.get("metadata"), dict) else {}
                    location = _coerce_page(
                        chunk_meta.get("page_number")
                        or chunk_meta.get("page")
                        or c_meta.get("page_number")
                        or page
                    )
                    block_id = chunk_meta.get("block_id") or c_meta.get("block_id") or row.get("block_id") or row_meta.get("block_id")
                    chunk_id = chunk_meta.get("chunk_id") or chunk_meta.get("id") or row.get("chunk_id")
                    similarity = chunk_meta.get("similarity") if isinstance(chunk_meta.get("similarity"), (int, float)) else row.get("similarity")
                    identity = doc or doi or url or [title, author, year]
                    digest = hashlib.sha256(
                        json.dumps([identity, location, block_id, excerpt], sort_keys=True, default=str).encode()
                    ).hexdigest()
                    if digest not in self.by_id:
                        self.by_id[digest] = dict(
                            reference_id=digest,
                            citation_number=len(self.by_id) + 1,
                            title=title,
                            document_id=doc,
                            url=url,
                            author=author,
                            year=year,
                            page=location,
                            page_number=location,
                            block_id=block_id,
                            chunk_id=chunk_id,
                            similarity=similarity,
                            doi=doi,
                            excerpt=excerpt,
                            tools=[],
                        )
                    ref = self.by_id[digest]
                    if tool not in ref["tools"]:
                        ref["tools"].append(tool)
                    passages.append(dict(ref))
                if passages:
                    row.update(citation_number=passages[0]["citation_number"], passages=passages)
                output.append(row)
        return output

    def finish(self, answer):
        # Do not interpret code samples, Markdown links or reference definitions as citations.
        text = re.sub(r"```[\s\S]*?```|`[^`]*`", "", answer)
        numbers = {int(n) for n in re.findall(r"(?<![!\\])\[([1-9]\d{0,5})\](?![(:])", text)}
        with self.lock:
            sources = [dict(ref, cited=ref["citation_number"] in numbers) for ref in self.by_id.values()]
        return dict(sources=sources, unknown_citations=sorted(numbers - {s["citation_number"] for s in sources}))
