"""盘点部署目录中的视觉素材及 Chroma 来源，匹配运维授权记录。"""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3


MEDIA = {".jpg", ".jpeg", ".png", ".webp", ".svg", ".gif", ".avif", ".woff", ".woff2", ".mp4", ".ogg", ".mp3"}


def assets(root):
    for path in sorted((root / "frontend" / "assets").rglob("*")):
        if path.is_file() and path.suffix.lower() in MEDIA:
            yield path.relative_to(root).as_posix()
    database = root / "chroma_db" / "chroma.sqlite3"
    if not database.is_file():
        raise ValueError("部署目录缺少 chroma_db/chroma.sqlite3")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("""
            SELECT DISTINCT collections.name, metadata.string_value
            FROM embeddings
            JOIN segments ON segments.id=embeddings.segment_id
            JOIN collections ON collections.id=segments.collection
            LEFT JOIN embedding_metadata metadata ON metadata.id=embeddings.id AND metadata.key='source'
            WHERE substr(collections.name, 1, 8)='persona_'
            ORDER BY collections.name, metadata.string_value
        """)
        for collection, source in rows:
            yield f"{collection}/{source.strip() if source and source.strip() else '<缺来源标记>'}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--rights", type=Path, help="核对后的 JSON，键为资产 ID，值含 source、basis、scope")
    args = parser.parse_args()
    try:
        rights = json.loads(args.rights.read_text(encoding="utf-8")) if args.rights else {}
        if not isinstance(rights, dict):
            raise ValueError("授权记录必须是一个 JSON 对象")
        report = []
        for asset in sorted(set(assets(args.root.resolve()))):
            data = rights.get(asset)
            complete = (
                isinstance(data, dict)
                and all(isinstance(data.get(key), str) and data[key].strip()
                        for key in ("source", "basis", "scope"))
                and not asset.endswith("/<缺来源标记>")
            )
            report.append({"asset": asset, "status": "recorded" if complete else "pending", "record": data})
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(1 if args.rights and any(item["status"] == "pending" for item in report) else 0)
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
