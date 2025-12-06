# Documentation Build Benchmark Tools

This directory contains tools to benchmark and compare mkdocs-mknodes builds across versions.

## Quick Start

### Run Full Benchmark

Compare current version against a new version (e.g., 1.1.0alpha1):

```bash
uv run python benchmark_docs_build.py
```

This will:
1. Build docs with current mkdocs-mknodes version
2. Upgrade to the new version
3. Rebuild docs with new version
4. Compare build times, output hash, and statistics
5. Save backups of both builds for manual inspection

### Compare Existing Builds

If you already have builds to compare:

```bash
uv run python quick_compare.py
```

This assumes you have a current `site/` directory and will:
1. Back it up as the "new" version
2. Downgrade mkdocs-mknodes
3. Rebuild with old version
4. Compare the outputs

### Analyze Differences

After running either benchmark, analyze what actually changed:

```bash
uv run python analyze_diff.py
```

Or use standard tools:

```bash
# Quick overview
diff -r site_backup_old site_backup_new | head -100

# Detailed diff of a specific file
diff -u site_backup_old/index.html site_backup_new/index.html

# Count changed files
diff -qr site_backup_old site_backup_new | wc -l
```

## Output Files

After benchmarking, you'll have:

- `benchmark_results.json` - Complete benchmark data (times, hashes, stats)
- `site_backup_current/` - Build from original version (benchmark script)
- `site_backup_new/` - Build from new version
- `site_backup_old/` - Build from old version (quick_compare script)
- `BENCHMARK_REPORT.md` - Human-readable summary

## Scripts

### benchmark_docs_build.py

**Full comparison workflow**: Benchmarks current version, upgrades, benchmarks new version, compares results.

**Usage**:
```bash
uv run python benchmark_docs_build.py
```

**What it measures**:
- Build time for each version
- Output directory hash (detects ANY changes)
- File count and size statistics
- Extension breakdown

**Output**: JSON results + backup directories

### quick_compare.py

**Simplified comparison**: Compares current site against a fresh rebuild with old version.

**Usage**:
```bash
uv run python quick_compare.py
```

**Use when**:
- You already have a build from new version
- You want to quickly check differences
- You need to verify current state

### analyze_diff.py

**Detailed difference analysis**: Shows what files changed and how.

**Usage**:
```bash
uv run python analyze_diff.py
```

**Requires**: `site_backup_old/` and `site_backup_new/` directories

**Shows**:
- Files added/removed
- Files with different content
- Size changes
- Sample diffs for text files

## Interpreting Results

### Build Time

- **Faster**: Good! Performance improvement.
- **Slower**: May indicate regression or new features.
- **±10%**: Normal variation, run multiple times to confirm.
- **>20%**: Significant change worth investigating.

### Output Hash

- **Identical**: Perfect! Output is bit-for-bit the same.
- **Different**: Content changed. Check analyze_diff.py to see what.

Common reasons for hash changes:
- Navigation structure changes
- Template updates
- Timestamp/metadata changes
- Bug fixes or improvements

### Changed Files

Check the types of files that changed:

- **Only .html**: Likely template or navigation changes
- **Only .css/.js**: Asset updates
- **Everything**: Major version change

### Size Changes

- **Small changes (< 1%)**: Normal, probably optimizations
- **Large increases**: New features or less optimization
- **Large decreases**: Better compression or removed features

## Example Workflow

```bash
# 1. Run full benchmark
uv run python benchmark_docs_build.py

# 2. Check the summary
cat BENCHMARK_REPORT.md

# 3. If output changed, investigate
uv run python analyze_diff.py

# 4. Visual inspection
firefox site_backup_old/index.html
firefox site_backup_new/index.html

# 5. Spot check specific pages
diff -u site_backup_old/Getting\ Started/installation/index.html \
        site_backup_new/Getting\ Started/installation/index.html

# 6. If satisfied, keep the new version
# Otherwise, downgrade:
uv pip install mkdocs-mknodes==1.0.3
```

## Customization

### Test a Different Version

Edit `benchmark_docs_build.py`, line ~165:

```python
# Change this:
["uv", "pip", "install", "--prerelease=allow", "mkdocs-mknodes==1.1.0a1"],

# To test different version:
["uv", "pip", "install", "--prerelease=allow", "mkdocs-mknodes==1.2.0"],
```

### Change Sample Size

In `quick_compare.py`, adjust the `sample_size` parameter:

```python
compare_directories(backup_old, backup_new, sample_size=20)  # Show 20 instead of 10
```

### Add Custom Metrics

Extend `get_directory_stats()` in `benchmark_docs_build.py`:

```python
def get_directory_stats(directory: Path) -> dict:
    # Add your custom metrics here
    return {
        "file_count": len(file_paths),
        "total_size_bytes": total_size,
        "custom_metric": your_calculation(),
    }
```

## Troubleshooting

### "Build failed!"

- Check if mkdocs-mknodes is properly installed: `uv pip list | grep mkdocs`
- Try building manually: `uv run mkdocs-mknodes build`
- Check mkdocs.yml is present and valid

### "Backup directories not found"

- Run `benchmark_docs_build.py` or `quick_compare.py` first
- These create the backup directories
- Don't delete them before running `analyze_diff.py`

### Permission errors

- Ensure write permissions in current directory
- Check disk space: `df -h .`

### Memory issues

Large doc sets may need more memory:

```bash
# Increase Python memory limit if needed
ulimit -v unlimited
uv run python benchmark_docs_build.py
```

## Tips

1. **Run multiple times**: First build is often slower (cold cache)
2. **Clean before benchmark**: `duty clean` or `git clean -dfX`
3. **Disable unnecessary services**: Free up CPU/memory
4. **Use consistent environment**: Same machine, load, Python version
5. **Save results**: Commit `benchmark_results.json` to track history

## Future Improvements

Potential enhancements:

- [ ] Multiple version comparison (3+ versions)
- [ ] HTML diff visualization
- [ ] Performance profiling integration
- [ ] Automated visual regression testing
- [ ] CI integration for automated benchmarks
- [ ] Historical trend analysis

## License

Same as parent project.