"""Analyze differences between two build outputs."""

from __future__ import annotations

import difflib
from pathlib import Path
import sys


def compare_directories(dir1: Path, dir2: Path) -> dict:
    """Compare two directories and find differences.

    Args:
        dir1: First directory (current)
        dir2: Second directory (new)

    Returns:
        Dictionary with differences
    """
    files1 = {f.relative_to(dir1): f for f in dir1.rglob("*") if f.is_file()}
    files2 = {f.relative_to(dir2): f for f in dir2.rglob("*") if f.is_file()}

    only_in_1 = set(files1.keys()) - set(files2.keys())
    only_in_2 = set(files2.keys()) - set(files1.keys())
    common = set(files1.keys()) & set(files2.keys())

    # Find files with different content
    different = []
    for rel_path in sorted(common):
        f1 = files1[rel_path]
        f2 = files2[rel_path]

        # Compare file sizes first
        if f1.stat().st_size != f2.stat().st_size:
            different.append((rel_path, f1, f2))
            continue

        # Compare content
        try:
            if f1.read_bytes() != f2.read_bytes():
                different.append((rel_path, f1, f2))
        except Exception:
            # Binary files or permission issues
            pass

    return {
        "only_in_current": sorted(only_in_1),
        "only_in_new": sorted(only_in_2),
        "different": different,
        "total_common": len(common),
    }


def show_text_diff(file1: Path, file2: Path, max_lines: int = 50):
    """Show unified diff for text files.

    Args:
        file1: First file
        file2: Second file
        max_lines: Maximum number of diff lines to show
    """
    try:
        text1 = file1.read_text().splitlines(keepends=True)
        text2 = file2.read_text().splitlines(keepends=True)

        diff = difflib.unified_diff(
            text1,
            text2,
            fromfile=str(file1),
            tofile=str(file2),
            lineterm="",
        )

        diff_lines = list(diff)
        if diff_lines:
            print(f"\n  Diff (showing first {max_lines} lines):")
            for i, line in enumerate(diff_lines[:max_lines]):
                print(f"    {line}")

            if len(diff_lines) > max_lines:
                print(f"    ... ({len(diff_lines) - max_lines} more lines)")
    except Exception as e:
        print(f"  Cannot show diff: {e}")


def main():
    """Analyze the site directory differences."""
    site_dir = Path("site")

    if not site_dir.exists():
        print(f"Error: {site_dir} does not exist")
        print("Run the benchmark script first!")
        return 1

    # Create backup directory names
    backup_current = Path("site_backup_current")
    backup_new = Path("site_backup_new")

    print("This script helps analyze differences between builds.")
    print("\nTo use it:")
    print("1. Run benchmark script to completion")
    print("2. Before it exits, copy 'site' to 'site_backup_current' (after first build)")
    print("3. Copy 'site' to 'site_backup_new' (after second build)")
    print("4. Run this script")

    if not backup_current.exists() or not backup_new.exists():
        print("\nBackup directories not found:")
        print(f"  {backup_current}: {'EXISTS' if backup_current.exists() else 'MISSING'}")
        print(f"  {backup_new}: {'EXISTS' if backup_new.exists() else 'MISSING'}")

        print("\nManually create backups or modify benchmark script to save them.")
        return 1

    print("\nComparing directories:")
    print(f"  Current: {backup_current}")
    print(f"  New:     {backup_new}")
    print("\n" + "=" * 80)

    result = compare_directories(backup_current, backup_new)

    print(f"\nFiles in common: {result['total_common']}")
    print(f"Only in current: {len(result['only_in_current'])}")
    print(f"Only in new:     {len(result['only_in_new'])}")
    print(f"Different:       {len(result['different'])}")

    if result["only_in_current"]:
        print("\n" + "-" * 80)
        print("FILES REMOVED (in current but not new):")
        for f in result["only_in_current"][:20]:
            print(f"  - {f}")
        if len(result["only_in_current"]) > 20:
            print(f"  ... and {len(result['only_in_current']) - 20} more")

    if result["only_in_new"]:
        print("\n" + "-" * 80)
        print("FILES ADDED (in new but not current):")
        for f in result["only_in_new"][:20]:
            print(f"  + {f}")
        if len(result["only_in_new"]) > 20:
            print(f"  ... and {len(result['only_in_new']) - 20} more")

    if result["different"]:
        print("\n" + "-" * 80)
        print("FILES CHANGED:")

        # Group by extension
        by_ext = {}
        for rel_path, f1, f2 in result["different"]:
            ext = rel_path.suffix or "(no extension)"
            by_ext.setdefault(ext, []).append((rel_path, f1, f2))

        for ext in sorted(by_ext.keys()):
            files = by_ext[ext]
            print(f"\n  {ext}: {len(files)} files")

            # Show first few files
            for rel_path, f1, f2 in files[:5]:
                size1 = f1.stat().st_size
                size2 = f2.stat().st_size
                print(f"    {rel_path}")
                print(f"      Current: {size1:,} bytes")
                print(f"      New:     {size2:,} bytes")
                print(f"      Diff:    {size2 - size1:+,} bytes")

                # Show diff for small text files
                if ext in {".html", ".xml", ".txt", ".css", ".js"} and size1 < 100_000:
                    show_text_diff(f1, f2, max_lines=20)

            if len(files) > 5:
                print(f"    ... and {len(files) - 5} more {ext} files")

    print("\n" + "=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
