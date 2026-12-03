"""The hinted read of a package policy, and of a policy of a line with no schema
(Documentation/Review Docs/ARCH_cpkge_hinted_read.html; decision 2026-12-03).

1. map the package: its lines, each line's pages, the common pages (``package_map``)
2. confirm the lines with one short model call (``package_map.confirm_lines``)
3. the common read: common pages + hint -> ``_fallback.json`` (``package_reads``)
4. one read per line: its pages + the declarations page + hint -> its own schema
5. merge into one JSON: common fields, ``lob_parts[]``, items tagged with their part (``package_merge``)
6. a package is always held for review. Spec: Documentation/LOB_DETECTION_AND_PACKAGE_READ.md.
"""
