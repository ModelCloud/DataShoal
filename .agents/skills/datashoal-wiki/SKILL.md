---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors
name: datashoal-wiki
description: Maintain the DataShoal GitHub wiki when adding, changing or removing public behavior, examples, supported workflows or documented implementation details.
---

The published pages live in the separate [DataShoal wiki](https://github.com/ModelCloud/DataShoal/wiki). Clone `https://github.com/ModelCloud/DataShoal.wiki.git` or fast-forward an existing clean wiki checkout before editing.

1. Compare the code change with the current wiki and README. Search for the feature, previous name, default, return type, environment variable or example. New features need a user entry point even when their names do not yet appear in the wiki.
2. Update every affected task guide and reference for additions, changed defaults or semantics, renamed options, deprecations, removals and corrected limitations. Check troubleshooting, snippets and measured claims. Update `Home.md`, `_Sidebar.md`, incoming links and the README when their content or navigation changes.
3. Exercise affected examples against the matching code. Check local wiki links against actual page names and confirm the old instructions no longer appear as current advice.
4. Publish the wiki changes against the matching main-branch behavior. For an unmerged feature, prepare the edits alongside the code and identify when they should go live. Push the wiki commit to its default branch and verify the remote revision and rendered page. Include the affected page links in the change summary.

## API and ABI coverage

When an interface changes, update the feature section in the Python API reference and its incoming guide link. Audit package exports, compatibility namespaces, returned object methods and fields, and optional PyTorch operations. Document the signature, defaults, result, availability and a usage example. Check the native ABI reference against every entry in the CPython method table, including platform guards. Run local examples against the packaged interface and verify section links after publication.

## Benchmark presentation

List every measured workload from the repository benchmark scripts in a README Markdown table. Give each operation its own row and each implementation a labeled column. Identify the input size, output type, units and whether lower or higher is better. Group related measurements so comparisons use the same workload and conditions.

Check the cells against recorded results, including cases where another implementation wins. Mark unmeasured combinations explicitly. Report the hardware and timing statistic near the table, and link to the wiki for the benchmark command, versions and cache conditions. When adding or changing a workload, update its table and reproduction instructions together.
