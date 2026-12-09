"""独立于进程存活检查的检索就绪探针。"""

import threading
import time

from src.core.config import settings


_lock = threading.Lock()
_cached = None


def check_readiness() -> dict:
    global _cached
    names = tuple(dict.fromkeys(name.strip() for name in settings.readiness_collections.split(",") if name.strip()))
    with _lock:
        now = time.monotonic()
        if _cached and _cached[1] == names and now - _cached[0] < settings.readiness_cache_seconds:
            return _cached[2]
        result = _probe(names)
        _cached = (time.monotonic(), names, result)
        return result


def _probe(names: tuple[str, ...]) -> dict:
    from framework.runtime import get_chroma_client
    from src.retrieval.embedder import get_embedder

    checks = {}
    if not names:
        return {"ready": False, "checks": {"collections": "missing_configuration"}}
    try:
        client = get_chroma_client()
        embedding = None
        for name in names:
            try:
                collection = client.get_collection(name)
                if collection.count() <= 0:
                    checks[name] = "empty"
                    continue
                if embedding is None:
                    embedding = get_embedder().embed_query("检索就绪检查")
                results = collection.query(query_embeddings=[embedding], n_results=1, include=[])
                checks[name] = "ok" if (results.get("ids") or [[]])[0] else "no_results"
            except Exception:
                checks[name] = "unavailable"
    except Exception:
        return {"ready": False, "checks": {"storage": "unavailable"}}
    return {"ready": all(status == "ok" for status in checks.values()), "checks": checks}
