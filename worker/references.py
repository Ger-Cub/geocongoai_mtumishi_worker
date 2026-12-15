"""A fresh passage registry for each answer, shared only across its tool calls."""
import hashlib
import json
import re
from threading import Lock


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
                page = row.get("page") or row.get("page_number")
                doi = row.get("doi")
                chunks = row.get("relevant_chunks") or row.get("relevantChunks") or [
                    row.get("excerpt") or row.get("content") or row.get("chunk_text") or row.get("summary")]
                passages = []
                for chunk in chunks if isinstance(chunks, list) else [chunks]:
                    excerpt = chunk.get("content") or chunk.get("text") if isinstance(chunk, dict) else chunk
                    location = chunk.get("page", page) if isinstance(chunk, dict) else page
                    identity = doc or doi or url or [title, author, year]
                    digest = hashlib.sha256(json.dumps([identity, location, excerpt], sort_keys=True,
                                                      default=str).encode()).hexdigest()
                    if digest not in self.by_id:
                        self.by_id[digest] = dict(reference_id=digest, citation_number=len(self.by_id)+1,
                            title=title, document_id=doc, url=url, author=author, year=year,
                            page=location, doi=doi, excerpt=str(excerpt or "")[:900], tools=[])
                    ref = self.by_id[digest]
                    if tool not in ref["tools"]:
                        ref["tools"].append(tool)
                    passages.append(dict(ref))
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
