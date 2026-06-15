"""Watch a project directory and re-index files on save."""
import sys
import time
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from src.indexer import chunk_file, collection, vo, should_index


class CodeChangeHandler(FileSystemEventHandler):
    def __init__(self):
        self._last_indexed: dict[str, float] = {}

    def on_modified(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if not should_index(path):
            return

        # Debounce — many editors fire multiple events per save
        now = time.time()
        last = self._last_indexed.get(str(path), 0)
        if now - last < 1.0:
            return
        self._last_indexed[str(path)] = now

        print(f"Re-indexing {path}")
        docs, ids, metas = [], [], []
        for chunk, line in chunk_file(path):
            if not chunk.strip():
                continue
            docs.append(chunk)
            ids.append(f"{path}:{line}")
            metas.append({"file": str(path), "line": line})

        if docs:
            embeds = vo.embed(docs, model="voyage-code-3").embeddings
            collection.upsert(documents=docs, embeddings=embeds, ids=ids, metadatas=metas)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    observer = Observer()
    observer.schedule(CodeChangeHandler(), path=root, recursive=True)
    observer.start()
    print(f"Watching {Path(root).resolve()}... Ctrl+C to stop")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
