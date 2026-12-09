"""停服后备份 SQLite、应用数据、向量索引，并在独立目录验证恢复。"""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def files(root):
    return {path.relative_to(root).as_posix(): digest(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def copy_data(source, target):
    if not source.is_dir():
        raise ValueError(f"目录不存在: {source}")
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"备份中存在符号链接: {path.relative_to(source)}")
        if not path.is_file() or path.name.endswith(("-wal", "-shm", "-journal")):
            continue
        dest = target / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as handle:
            sqlite_header = handle.read(16) == b"SQLite format 3\x00"
        if sqlite_header:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as incoming, closing(sqlite3.connect(dest)) as outgoing:
                incoming.backup(outgoing)
                if outgoing.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError(f"SQLite 校验失败: {path.name}")
        else:
            shutil.copy2(path, dest)
    target.mkdir(parents=True, exist_ok=True)


def backup(source, destination, release):
    if destination.exists() or source == destination or any(
        destination.is_relative_to(source / folder) for folder in ("data", "chroma_db")
    ):
        raise ValueError("请选择数据目录之外的全新备份路径")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "backup"
        for folder in ("data", "chroma_db"):
            copy_data(source / folder, staging / folder)
        manifest = {"version": 1, "release": release, "sha256": files(staging)}
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        staging.rename(destination)


def restore(source, destination, release):
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("恢复目标必须是全新目录")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != 1 or manifest.get("release") != release:
        raise ValueError("备份格式或发布版本不匹配")
    if any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("备份中存在符号链接")
    current = files(source)
    current.pop("manifest.json")
    if current != manifest.get("sha256"):
        raise ValueError("备份文件缺失或校验值不匹配")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "restored"
        shutil.copytree(source, staging)
        (staging / "manifest.json").unlink()
        if files(staging) != current:
            raise ValueError("恢复的文件未通过校验")
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backup", "restore"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--release", required=True, help="镜像的不可变版本标识")
    args = parser.parse_args()
    operation = backup if args.action == "backup" else restore
    try:
        operation(args.source.resolve(), args.destination.resolve(), args.release)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")
