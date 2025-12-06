"""Benchmark script to compare mkdocs-mknodes build performance and output."""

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

    # Get all files sorted for consistent ordering
    files = sorted(directory.rglob("*"))

    for file_path in files:
        if file_path.is_file():
            # Add relative path to hash for structure
            hasher.update(str(file_path.relative_to(directory)).encode())
            # Add file content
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

    # Count by extension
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


def run_build(clean_first: bool = True) -> tuple[float, str, dict]:
    """Run mkdocs-mknodes build and measure time.

    Args:
        clean_first: Whether to clean the site directory first

    Returns:
        Tuple of (build_time_seconds, directory_hash, directory_stats)
    """
    site_dir = Path("site")

    if clean_first and site_dir.exists():
        print(f"Cleaning {site_dir}...")
        shutil.rmtree(site_dir)

    print("Running mkdocs-mknodes build...")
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
        print("Build failed!")
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        raise RuntimeError(f"Build failed with return code {result.returncode}")

    print(f"Build completed in {build_time:.2f} seconds")

    # Calculate hash and stats
    print("Calculating directory hash...")
    dir_hash = calculate_directory_hash(site_dir)
    print(f"Directory hash: {dir_hash}")

    print("Collecting directory statistics...")
    stats = get_directory_stats(site_dir)
    print(f"Files: {stats['file_count']}, Size: {stats['total_size_mb']} MB")

    return build_time, dir_hash, stats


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


def main():
    """Main benchmark workflow."""
    print("=" * 80)
    print("MkDocs-MKNodes Build Benchmark")
    print("=" * 80)

    results = {}

    # Step 1: Benchmark current version
    print("\n[1] Benchmarking CURRENT version")
    print("-" * 80)
    current_version = get_package_version("mkdocs-mknodes")
    print(f"Current mkdocs-mknodes version: {current_version}")

    current_time, current_hash, current_stats = run_build(clean_first=True)

    results["current"] = {
        "version": current_version,
        "build_time": current_time,
        "hash": current_hash,
        "stats": current_stats,
    }

    # Backup current build for comparison
    site_backup_current = Path("site_backup_current")
    if site_backup_current.exists():
        shutil.rmtree(site_backup_current)
    print(f"Backing up current build to {site_backup_current}...")
    shutil.copytree(Path("site"), site_backup_current)

    # Step 2: Upgrade to new version
    print("\n[2] Upgrading to NEW version (1.1.0alpha1)")
    print("-" * 80)

    upgrade_result = subprocess.run(
        ["uv", "pip", "install", "--prerelease=allow", "mkdocs-mknodes==1.1.0a1"],
        capture_output=True,
        text=True,
        check=False,
    )

    if upgrade_result.returncode != 0:
        print("Upgrade failed!")
        print("STDOUT:", upgrade_result.stdout)
        print("STDERR:", upgrade_result.stderr)
        raise RuntimeError("Failed to upgrade mkdocs-mknodes")

    new_version = get_package_version("mkdocs-mknodes")
    print(f"New mkdocs-mknodes version: {new_version}")

    # Step 3: Benchmark new version
    print("\n[3] Benchmarking NEW version")
    print("-" * 80)

    new_time, new_hash, new_stats = run_build(clean_first=True)

    results["new"] = {
        "version": new_version,
        "build_time": new_time,
        "hash": new_hash,
        "stats": new_stats,
    }

    # Backup new build for comparison
    site_backup_new = Path("site_backup_new")
    if site_backup_new.exists():
        shutil.rmtree(site_backup_new)
    print(f"Backing up new build to {site_backup_new}...")
    shutil.copytree(Path("site"), site_backup_new)

    # Step 4: Compare results
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)

    print("\nVersions:")
    print(f"  Current: {results['current']['version']}")
    print(f"  New:     {results['new']['version']}")

    print("\nBuild Times:")
    print(f"  Current: {results['current']['build_time']:.2f}s")
    print(f"  New:     {results['new']['build_time']:.2f}s")

    time_diff = results["new"]["build_time"] - results["current"]["build_time"]
    time_pct = (time_diff / results["current"]["build_time"]) * 100

    if time_diff > 0:
        print(f"  Difference: +{time_diff:.2f}s ({time_pct:+.1f}%) SLOWER")
    else:
        print(f"  Difference: {time_diff:.2f}s ({time_pct:+.1f}%) FASTER")

    print("\nOutput Hash:")
    print(f"  Current: {results['current']['hash']}")
    print(f"  New:     {results['new']['hash']}")

    if results["current"]["hash"] == results["new"]["hash"]:
        print("  ✓ Output is IDENTICAL")
    else:
        print("  ✗ Output has CHANGED")

    print("\nOutput Statistics:")
    print(
        f"  Current: {results['current']['stats']['file_count']} files, "
        f"{results['current']['stats']['total_size_mb']} MB"
    )
    print(
        f"  New:     {results['new']['stats']['file_count']} files, "
        f"{results['new']['stats']['total_size_mb']} MB"
    )

    file_diff = results["new"]["stats"]["file_count"] - results["current"]["stats"]["file_count"]
    size_diff = (
        results["new"]["stats"]["total_size_mb"] - results["current"]["stats"]["total_size_mb"]
    )

    print(f"  Difference: {file_diff:+d} files, {size_diff:+.2f} MB")

    # Save results to JSON
    output_file = Path("benchmark_results.json")
    with output_file.open("w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Full results saved to {output_file}")

    # Suggest running diff analysis if output changed
    if results["current"]["hash"] != results["new"]["hash"]:
        print("\n💡 To analyze the differences, run:")
        print("   uv run python analyze_diff.py")

    print("\n" + "=" * 80)

    # Return non-zero if output changed
    if results["current"]["hash"] != results["new"]["hash"]:
        print("⚠️  WARNING: Output changed between versions!")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
