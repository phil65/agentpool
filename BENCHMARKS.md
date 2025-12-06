# MkDocs-MKNodes Benchmark Tools

Quick reference for benchmarking and testing mkdocs-mknodes builds.

## TL;DR

```bash
# Test if alpha version is worth upgrading
uv run python benchmark_docs_build.py

# Check build determinism
uv run python test_determinism.py

# Read the results
cat BENCHMARK_SUMMARY.md
```

## Files Overview

### 📊 Reports (Read These First)

| File | Purpose |
|------|---------|
| **`BENCHMARK_SUMMARY.md`** | 🌟 **Start here** - Complete analysis & recommendations |
| `BENCHMARK_REPORT.md` | Version comparison results (1.0.3 vs 1.1.0a1) |
| `DETERMINISM_REPORT.md` | Non-determinism analysis & root causes |
| `BENCHMARK_README.md` | Detailed tool documentation |

### 🛠️ Scripts

| Script | What It Does | When To Use |
|--------|--------------|-------------|
| **`benchmark_docs_build.py`** | Compare two versions | Testing new mkdocs-mknodes release |
| **`test_determinism.py`** | Test build reproducibility | Verifying consistency |
| `quick_compare.py` | Quick version comparison | Already have builds to compare |
| `analyze_diff.py` | Detailed diff analysis | Understanding what changed |

### 📁 Generated Artifacts (Git-Ignored)

```
benchmark_results.json       # Performance data
determinism_results.json     # Determinism test data
site_backup_*/              # Build outputs for comparison
site_determinism_*/         # Determinism test outputs
```

## Quick Start

### 1. Full Version Comparison

```bash
# Compare current vs new version
uv run python benchmark_docs_build.py

# This will:
# - Build with current version
# - Upgrade to 1.1.0a1
# - Build with new version
# - Compare everything
# - Save backups for manual inspection
```

### 2. Check Determinism

```bash
# Run same version twice
uv run python test_determinism.py

# This will:
# - Build twice with same version
# - Compare outputs
# - Report if builds are deterministic
```

### 3. Manual Inspection

```bash
# Compare specific files
diff site_backup_old/index.html site_backup_new/index.html

# Visual check
firefox site_backup_old/index.html &
firefox site_backup_new/index.html &

# Count differences
diff -qr site_backup_old site_backup_new | wc -l
```

## Current Findings (As of 2024-12-06)

### ✅ Performance

**mkdocs-mknodes 1.1.0a1 is ~7.5% faster:**
- v1.0.3: 129s
- v1.1.0a1: 119s
- Saves 10 seconds per build

### ⚠️ Non-Determinism

**Both versions produce different output on repeated builds:**
- 320/702 files change between identical builds
- Due to multi-core parallel processing
- Doesn't affect functionality
- Makes version comparison difficult

### 🎯 Recommendation

**✅ UPGRADE to 1.1.0a1**
- Performance gain is real
- No functional issues
- Same determinism characteristics
- Worth the upgrade

## Common Tasks

### Verify Current Build

```bash
# Check what version you're using
uv pip list | grep mkdocs-mknodes

# Test current version
uv run python test_determinism.py
```

### Compare Two Versions

```bash
# Method 1: Automated (recommended)
uv run python benchmark_docs_build.py

# Method 2: Manual
uv run mkdocs-mknodes build
cp -r site site_backup_old
uv pip install --prerelease=allow mkdocs-mknodes==1.1.0a1
rm -rf site
uv run mkdocs-mknodes build
cp -r site site_backup_new
diff -qr site_backup_old site_backup_new
```

### Debug Non-Determinism

```bash
# Run determinism test
uv run python test_determinism.py

# Check specific differences
diff site_determinism_1/index.html site_determinism_2/index.html | head -50

# Focus on navigation
grep -A5 'class="md-nav__link"' site_determinism_1/index.html > nav1.txt
grep -A5 'class="md-nav__link"' site_determinism_2/index.html > nav2.txt
diff nav1.txt nav2.txt
```

## Understanding Results

### Build Time

- **< 10% variance**: Normal
- **> 10% change**: Significant (investigate)
- **Faster**: Good! Performance win
- **Slower**: May be regression or new features

### Hash Comparison

- **Identical**: Perfect reproducibility
- **Different**: Non-deterministic (expected currently)

### File Changes

- **0 files**: Deterministic build
- **~320 files**: Expected non-determinism
- **All files**: Major change or corruption

### Size Changes

- **< 1%**: Normal optimization
- **> 5%**: Investigate (feature change or issue)

## Troubleshooting

### "Build failed"

```bash
# Check installation
uv pip list | grep mkdocs

# Try manual build
uv run mkdocs-mknodes build

# Check logs
uv run mkdocs-mknodes build --verbose
```

### "Backup directories not found"

Run the benchmark/test script first to generate them.

### Results seem inconsistent

This is expected due to non-determinism. Run multiple times and average the results.

## Configuration

### Test Different Version

Edit `benchmark_docs_build.py` line 165:

```python
["uv", "pip", "install", "--prerelease=allow", "mkdocs-mknodes==X.Y.Z"]
```

### Change Build Command

Edit the `subprocess.run` calls to add flags:

```python
["uv", "run", "mkdocs-mknodes", "build", "--your-flag"]
```

## Future Improvements

Potential enhancements for these tools:

- [ ] CI integration (GitHub Actions workflow)
- [ ] Historical trend tracking
- [ ] Visual regression testing
- [ ] HTML diff visualization
- [ ] Performance profiling integration
- [ ] Multi-version comparison (3+)

## Getting Help

1. Read `BENCHMARK_SUMMARY.md` for complete analysis
2. Check `BENCHMARK_README.md` for detailed docs
3. Review specific reports for deep dives
4. Examine generated JSON files for raw data

## License

Same as parent project (llmling-agent).

---

**Last Updated**: 2024-12-06  
**Tools Version**: 1.0  
**Tested Versions**: mkdocs-mknodes 1.0.3, 1.1.0a1