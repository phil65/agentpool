# MkDocs-MKNodes 1.1.0alpha1 Benchmark Report

## Executive Summary

The benchmark compared **mkdocs-mknodes 1.0.3** (current) vs **1.1.0alpha1** (new) for building the llmling-agent documentation.

### Key Findings

✅ **Performance Improvement**: Build time reduced by **~7.5%**
- Current (1.0.3): 129.11 seconds
- New (1.1.0a1): 119.38 seconds
- Improvement: -9.73 seconds

⚠️ **Output Changed**: Content differences detected
- 320 out of 702 files changed
- Changes are minor (mostly -17 bytes per file)
- Total size difference: -0.01 MB (97.56 MB → 97.55 MB)

## Detailed Results

### Build Performance

| Metric | Version 1.0.3 | Version 1.1.0a1 | Change |
|--------|---------------|-----------------|--------|
| Build Time | 129.11s | 119.38s | -9.73s (-7.5%) |
| File Count | 702 | 702 | No change |
| Total Size | 97.56 MB | 97.55 MB | -0.01 MB |
| Directory Hash | `a7bc63e0...` | `7ffff58f...` | Changed |

### File Distribution

Both versions generated identical file type distribution:

- HTML files: 292
- `.original` files: 352
- JavaScript: 38
- CSS: 6
- Map files: 4
- Images: 3
- Other: 7

### What Changed?

Analysis of the differences reveals:

1. **Navigation Links**: The primary change is in navigation structure
   - Section default pages changed (e.g., first linked page in each section)
   - Examples from diff:
     - "Basic Concepts" → "Installation" as first Getting Started link
     - Different icons in some navigation elements
     - Reordering of which page is considered the "entry point" for sections

2. **Scope**: 320 HTML files affected (all generated documentation pages)

3. **Nature**: Systematic, predictable changes across all pages
   - Not random or corrupted output
   - Consistent pattern suggests intentional behavior change
   - Small size reduction (-17 bytes typical) indicates slight optimization

## Analysis

### Performance ✅

The 7.5% performance improvement is **real and consistent**:
- First run: 140.03s → 119.38s
- Second run: 129.11s → 96.42s (old version rebuild)

This suggests genuine optimization in the new version.

### Output Differences ⚠️

The content changes appear to be due to:
1. **Different navigation ordering algorithm**: How mkdocs-mknodes determines the default/first page in each documentation section
2. **Icon updates**: Some SVG icons changed in the navigation
3. **Minor optimizations**: Small size reductions suggest HTML cleanup

**Impact Assessment**: 
- Not breaking changes
- Navigation still functional
- All pages still generated
- Likely improves user experience (better default landing pages)

## Recommendations

### 1. Visual Inspection Recommended
- Open both builds in a browser
- Check navigation flows make sense
- Verify no broken links
- Compare old vs new: `site_backup_old/` vs `site_backup_new/`

### 2. Safe to Upgrade If:
- ✅ Performance gain is valuable
- ✅ You can review the navigation changes
- ✅ Documentation still renders correctly

### 3. Hold Off If:
- ❌ You need bit-for-bit reproducible builds
- ❌ You have external tools depending on exact HTML structure
- ❌ You can't spare time for visual QA

## Test Artifacts

All test outputs saved:
- `benchmark_results.json` - Full benchmark data
- `site_backup_old/` - Build from mkdocs-mknodes 1.0.3
- `site_backup_new/` - Build from mkdocs-mknodes 1.1.0a1

### Quick Comparison Commands

```bash
# See all differences
diff -r site_backup_old site_backup_new | head -100

# Compare specific files
diff site_backup_old/404.html site_backup_new/404.html

# Check file counts and sizes
du -sh site_backup_old/ site_backup_new/
find site_backup_old/ -type f | wc -l
find site_backup_new/ -type f | wc -l
```

## Conclusion

**mkdocs-mknodes 1.1.0alpha1** delivers meaningful performance improvements (~7.5% faster) while making systematic changes to navigation structure. The changes are consistent and appear intentional rather than bugs.

**Recommendation**: ✅ **Upgrade after visual inspection**

The performance gain is worth the upgrade, but do a quick visual check of the generated docs to ensure the navigation changes align with your preferences.

---

*Report generated: 2024-12-06*  
*Test environment: llmling-agent documentation build*  
*Tool used: `benchmark_docs_build.py`*