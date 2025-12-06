"""Quick comparison script to check differences between current and old build."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import time


def calculate_directory_hash(directory: Path) -> str:
    """Calculate a hash of all files in a directory recursively."""
    hasher = hashlib.sha256()
    files = sorted(directory.rglob("*"))

    for file_path in files:
        if file_path.is_file():
            hasher.update(str(file_path.relative_to(directory)).encode())
            hasher.update(file_path.read_bytes())

    return hasher.hexdigest()


def compare_directories(dir1: Path, dir2: Path, sample_size: int = 10):
    """Compare two directories and show key differences."""
    files1 = {f.relative_to(dir1): f for f in dir1.rglob("*") if f.is_file()}
    files2 = {f.relative_to(dir2): f for f in dir2.rglob("*") if f.is_file()}

    common = set(files1.keys()) & set(files2.keys())

    # Find files with different content
    different = []
    for rel_path in sorted(common):
        f1 = files1[rel_path]
        f2 = files2[rel_path]

        if f1.read_bytes() != f2.read_bytes():
            different.append((rel_path, f1, f2))

    print("\n📊 Comparison Results:")
    print(f"   Total files: {len(common)}")
    print(f"   Changed files: {len(different)}")

    if different:
        print(f"\n🔍 Sample of changed files (first {sample_size}):")
        for rel_path, f1, f2 in different[:sample_size]:
            size1 = f1.stat().st_size
            size2 = f2.stat().st_size
            print(f"   • {rel_path}")
            print(f"     Size: {size1:,} → {size2:,} bytes ({size2 - size1:+,})")

            # Show first line diff for small HTML files
            if rel_path.suffix == ".html" and size1 < 50_000:
                try:
                    lines1 = f1.read_text().splitlines()
                    lines2 = f2.read_text().splitlines()
                    for i, (l1, l2) in enumerate(zip(lines1, lines2)):
                        if l1 != l2:
                            print(f"     First diff at line {i + 1}")
                            print(f"     Old: {l1[:80]}")
                            print(f"     New: {l2[:80]}")
                            break
                except Exception:
                    pass

        if len(different) > sample_size:
            print(f"   ... and {len(different) - sample_size} more changed files")


def main():
    """Compare current site with freshly rebuilt old version."""
    print("=" * 80)
    print("Quick Build Comparison")
    print("=" * 80)

    site_dir = Path("site")
    backup_new = Path("site_backup_new")
    backup_old = Path("site_backup_old")

    # Current site should be from new version (1.1.0a1)
    if not site_dir.exists():
        print("❌ No site directory found. Run a build first!")
        return 1

    print("\n[1] Backing up current (new version) site...")
    if backup_new.exists():
        shutil.rmtree(backup_new)
    shutil.copytree(site_dir, backup_new)
    new_hash = calculate_directory_hash(backup_new)
    print(f"   ✓ Backed up to {backup_new}")
    print(f"   Hash: {new_hash}")

    # Downgrade to old version
    print("\n[2] Downgrading to old version (1.0.3)...")
    result = subprocess.run(
        ["uv", "pip", "install", "mkdocs-mknodes==1.0.3"],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        print(f"   ❌ Downgrade failed: {result.stderr}")
        return 1

    print("   ✓ Downgraded to 1.0.3")

    # Clean and rebuild
    print("\n[3] Rebuilding with old version...")
    if site_dir.exists():
        shutil.rmtree(site_dir)

    start = time.time()
    result = subprocess.run(
        ["uv", "run", "mkdocs-mknodes", "build"],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"   ❌ Build failed: {result.stderr}")
        return 1

    print(f"   ✓ Build completed in {elapsed:.2f}s")

    # Backup old build
    if backup_old.exists():
        shutil.rmtree(backup_old)
    shutil.copytree(site_dir, backup_old)
    old_hash = calculate_directory_hash(backup_old)
    print(f"   ✓ Backed up to {backup_old}")
    print(f"   Hash: {old_hash}")

    # Compare
    print("\n" + "=" * 80)
    print("COMPARISON")
    print("=" * 80)

    if old_hash == new_hash:
        print("✅ Output is IDENTICAL")
    else:
        print("⚠️  Output has CHANGED")
        compare_directories(backup_old, backup_new)

    print("\n" + "=" * 80)
    print("\n💾 Backups saved:")
    print(f"   Old (1.0.3):  {backup_old}")
    print(f"   New (1.1.0a1): {backup_new}")
    print("\nYou can now:")
    print("   • Use diff tools to compare the directories")
    print("   • Open HTML files in a browser to check visually")
    print("   • Run: diff -r site_backup_old site_backup_new | head -100")

    return 0


if __name__ == "__main__":
    exit(main())
