"""Compare all archived file bytes against the package's SHA-256 manifest."""
import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = "manifest.sha256"


def archive_files(root):
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_file() and path.name not in {MANIFEST, ".DS_Store"} and "__pycache__" not in relative.parts:
            yield path, relative.as_posix()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--write", type=Path, help="Create a new manifest at this path.")
    options = parser.parse_args()
    root = options.directory.resolve()
    files = list(archive_files(root))
    hashes = {relative: file_hash(path) for path, relative in files}
    if options.write:
        options.write.write_text("".join(f"{digest}  {relative}\n" for relative, digest in hashes.items()))
    else:
        expected = {}
        for line in (root / MANIFEST).read_text().splitlines():
            digest, relative = line.split("  ", maxsplit=1)
            assert relative not in expected
            expected[relative] = digest
        changes = sorted(name for name in (hashes.keys() | expected.keys()) if hashes.get(name) != expected.get(name))
        if changes:
            raise SystemExit("Manifest mismatch: " + ", ".join(changes))
        print(f"Verified {len(files)} files, {sum(p.stat().st_size for p, _ in files):,} bytes.")


if __name__ == "__main__":
    main()
