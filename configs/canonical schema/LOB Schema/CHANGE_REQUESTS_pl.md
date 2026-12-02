# Change requests - pl canonical schema

- **CR-PLL-01** (open): split the coverage-code tables. `pl` and `professional_eo` carry the same PL_-prefixed codes as of 1.0.0; the owner decides each code's line and the prefix of each.
- **CR-PLL-02** (open): `fideon:lob_code` (the batch code) for pl.
- **CR-PLL-03** (open): move the pl folder's seed golds from `seeds/professional_eo` to `seeds/pl` (paths unchanged, `pl.crosswalk.yaml`), `lob_parts[].lob` -> `pl`.
- **CR-PLL-04** (open, raised 29 November 2026 with 1.2.0): Beazley MediaTech (tech E&O + cyber + GL package filed in the PL folder). Its MediaTech coverage schedule is coded under `cyber` (cyber 2.4.0: `CY_TECH_PRODUCTS` and the Beazley aliases). If the owner keeps the document under `pl` (folder mapping), pl has only `X_CYBER` for its about 12 cyber agreements and the gap becomes a pl coverage-code gap. Owner decides the routing.
- **CR-PLL-05** (applied 29 November 2026 in 1.2.0): `PL_DISCRIMINATION` (CNA Real Estate Professionals E&O `B. Discrimination Limits of Liability`), added to pl and professional_eo alike (CR-PLL-01 keeps the tables in step).
