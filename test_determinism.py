"""Test build determinism by running the same version multiple times."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


def calculate_directory_hash(directory: Path) -> str:
    """Calculate a hash of all files in a directory recursively.

    Args:
        directory: Directory to hash

    Returns:
        SHA256 hash of all file contents
    """
    hasher = hashlib.sha256()
    files = sorted(directory.rglob("*"))

    for file_path in files:
        if file_path.is_file():
            hasher.update(str(file_path.relative_to(directory)).encode())
            hasher.update(file_path.read_bytes())

    return hasher.hexdigest()


def get_directory_stats(directory: Path) -> dict:
    """Get statistics about a directory.

    Args:
        directory: Directory to analyze

    Returns:
        Dictionary with file count, total size, and file type breakdown
    """
    files = list(directory.rglob("*"))
    file_paths = [f for f in files if f.is_file()]

    total_size = sum(f.stat().st_size for f in file_paths)

    extensions = {}
    for f in file_paths:
        ext = f.suffix or "(no extension)"
        extensions[ext] = extensions.get(ext, 0) + 1

    return {
        "file_count": len(file_paths),
        "total_size_bytes": total_size,
        "total_size_mb": round(total_size / (1024 * 1024), 2),
        "extensions": extensions,
    }


def get_package_version(package: str) -> str:
    """Get installed package version.

    Args:
        package: Package name

    Returns:
        Version string
    """
    result = subprocess.run(
        ["uv", "pip", "list", "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )

    packages = json.loads(result.stdout)
    for pkg in packages:
        if pkg["name"] == package:
            return pkg["version"]

    return "unknown"


def run_build(build_number: int) -> tuple[float, str, dict]:
    """Run mkdocs-mknodes build and measure time.

    Args:
        build_number: Build identifier for logging

    Returns:
        Tuple of (build_time_seconds, directory_hash, directory_stats)
    """
    site_dir = Path("site")

    # Clean before build
    if site_dir.exists():
        print(f"  Cleaning {site_dir}...")
        shutil.rmtree(site_dir)

    print(f"  Running build {build_number}...")
    start_time = time.time()

    result = subprocess.run(
        ["uv", "run", "mkdocs-mknodes", "build"],
        capture_output=True,
        text=True,
        check=False,
    )

    end_time = time.time()
    build_time = end_time - start_time

    if result.returncode != 0:
        print("  ❌ Build failed!")
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        raise RuntimeError(f"Build failed with return code {result.returncode}")

    print(f"  ✓ Build completed in {build_time:.2f} seconds")

    # Calculate hash and stats
    print("  Calculating hash...")
    dir_hash = calculate_directory_hash(site_dir)

    print("  Collecting stats...")
    stats = get_directory_stats(site_dir)

    return build_time, dir_hash, stats


def compare_builds(build1: dict, build2: dict) -> None:
    """Compare two builds and show differences.

    Args:
        build1: First build data
        build2: Second build data
    """
    print("\n" + "=" * 80)
    print("DETERMINISM CHECK")
    print("=" * 80)

    # Compare hashes
    if build1["hash"] == build2["hash"]:
        print("\n✅ BUILDS ARE IDENTICAL (deterministic)")
        print(f"   Hash: {build1['hash']}")
    else:
        print("\n⚠️  BUILDS ARE DIFFERENT (non-deterministic)")
        print(f"   Build 1 hash: {build1['hash']}")
        print(f"   Build 2 hash: {build2['hash']}")

    # Compare build times
    print("\n⏱️  Build Times:")
    print(f"   Build 1: {build1['build_time']:.2f}s")
    print(f"   Build 2: {build2['build_time']:.2f}s")

    time_diff = build2["build_time"] - build1["build_time"]
    time_pct = (time_diff / build1["build_time"]) * 100
    print(f"   Difference: {time_diff:+.2f}s ({time_pct:+.1f}%)")

    # Compare stats
    print("\n📊 Output Statistics:")
    print(
        f"   Build 1: {build1['stats']['file_count']} files, {build1['stats']['total_size_mb']} MB"
    )
    print(
        f"   Build 2: {build2['stats']['file_count']} files, {build2['stats']['total_size_mb']} MB"
    )

    if build1["stats"]["file_count"] != build2["stats"]["file_count"]:
        diff = build2["stats"]["file_count"] - build1["stats"]["file_count"]
        print(f"   ⚠️  File count differs by {diff:+d}")

    if build1["stats"]["total_size_bytes"] != build2["stats"]["total_size_bytes"]:
        diff = build2["stats"]["total_size_bytes"] - build1["stats"]["total_size_bytes"]
        print(f"   ⚠️  Size differs by {diff:+,} bytes")


def find_differences(site1: Path, site2: Path) -> list[Path]:
    """Find files that differ between two builds.

    Args:
        site1: First site directory
        site2: Second site directory

    Returns:
        List of relative paths that differ
    """
    files1 = {f.relative_to(site1): f for f in site1.rglob("*") if f.is_file()}
    files2 = {f.relative_to(site2): f for f in site2.rglob("*") if f.is_file()}

    different = []
    common = set(files1.keys()) & set(files2.keys())

    for rel_path in sorted(common):
        if files1[rel_path].read_bytes() != files2[rel_path].read_bytes():
            different.append(rel_path)

    return different


def main():
    """Test build determinism."""
    print("=" * 80)
    print("MkDocs-MKNodes Build Determinism Test")
    print("=" * 80)

    version = get_package_version("mkdocs-mknodes")
    print(f"\nTesting version: {version}")

    results = {}

    # Build 1
    print("\n[1] First Build")
    print("-" * 80)
    build1_time, build1_hash, build1_stats = run_build(1)

    # Backup build 1
    backup1 = Path("site_determinism_1")
    if backup1.exists():
        shutil.rmtree(backup1)
    print("  Backing up build 1...")
    shutil.copytree(Path("site"), backup1)

    results["build1"] = {
        "build_time": build1_time,
        "hash": build1_hash,
        "stats": build1_stats,
    }

    # Build 2
    print("\n[2] Second Build")
    print("-" * 80)
    build2_time, build2_hash, build2_stats = run_build(2)

    # Backup build 2
    backup2 = Path("site_determinism_2")
    if backup2.exists():
        shutil.rmtree(backup2)
    print("  Backing up build 2...")
    shutil.copytree(Path("site"), backup2)

    results["build2"] = {
        "build_time": build2_time,
        "hash": build2_hash,
        "stats": build2_stats,
    }

    # Compare
    compare_builds(results["build1"], results["build2"])

    # If different, show what changed
    if build1_hash != build2_hash:
        print("\n" + "-" * 80)
        print("ANALYZING DIFFERENCES")
        print("-" * 80)

        different_files = find_differences(backup1, backup2)

        print(f"\n📝 {len(different_files)} files differ between builds:")

        # Group by extension
        by_ext = {}
        for f in different_files:
            ext = f.suffix or "(no extension)"
            by_ext.setdefault(ext, []).append(f)

        for ext in sorted(by_ext.keys()):
            files = by_ext[ext]
            print(f"\n  {ext}: {len(files)} files")
            for f in files[:10]:
                print(f"    - {f}")
            if len(files) > 10:
                print(f"    ... and {len(files) - 10} more")

        print("\n💡 To investigate specific differences:")
        print("   diff site_determinism_1/index.html site_determinism_2/index.html")
        print("   diff -r site_determinism_1 site_determinism_2 | head -50")

    # Save results
    output_file = Path("determinism_results.json")
    results["version"] = version
    results["deterministic"] = build1_hash == build2_hash
    with output_file.open("w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to {output_file}")
    print(f"✓ Backups saved to {backup1} and {backup2}")

    print("\n" + "=" * 80)

    # Return exit code
    if build1_hash == build2_hash:
        print("\n✅ BUILD IS DETERMINISTIC")
        return 0
    print("\n⚠️  BUILD IS NON-DETERMINISTIC")
    return 1


if __name__ == "__main__":
    exit(main())
