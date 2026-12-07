# FARI sensitivity analysis: 51 unique features and deduplicated rows

Same reduced protocol as the main run (seed 42, 40,000 rows, 5 x 3 nested CV, --quick, --max-audit 20000, feature-boot-B 500, boot B 2000; validation margin 0.01, B = 10,000).

- Main: 64 columns, rows as distributed (results in real_results_reduced/results_40k).
- - A: 51 unique columns (13 exact `.1` duplicates dropped), the SAME 40,000 rows as Main. Isolates the column effect.
  - - B: 51 unique columns and 200,930 exact duplicate rows removed (651,000 to 450,070 rows), then the same two-stage stratified subsample (651k to 100k to 40k, seed 42). Class shares change: benign 69.6%, defacement 13.8%, phishing 14.4%, malware 2.2% (malware share was 5.0% in the full data and in Main). 7,692 rows share a feature vector with a row of another label; these are kept.
   
    - ## Macro-F1 (Full / RFE / FARI)
   
    - | Model | A (51 columns) | B (51 columns, deduplicated rows) |
    - |---|---|---|
    - | RF | 0.875 / 0.872 / 0.874 | 0.822 / 0.822 / 0.822 |
    - | XGBoost | 0.885 / 0.882 / 0.883 | 0.835 / 0.829 / 0.833 |
    - | LightGBM | 0.885 / 0.878 / 0.883 | 0.837 / 0.829 / 0.835 |
    - | LR | 0.724 / 0.713 / 0.723 | 0.711 / 0.689 / 0.708 |
   
    - ## Main findings
   
    - - FARI keeps 83-89% of the 51 features in A and 77-90% in B (84-89% of 64 in Main).
      - - FARI minus Full macro-F1: A -0.0026 to -0.0015; B -0.0022 to -0.0003; Main -0.0021 to -0.0002. All 8 bootstrap non-inferiority tests pass in each variant (margin 0.01, Holm p = 0.0008).
        - - Wilcoxon tests (Holm-adjusted): minimum p = 0.75 in all three variants; 0 significant.
          - - Top-10 FARI feature overlap: Main vs A 10 of 10; Main vs B 9 of 10.
            - - Row deduplication lowers absolute macro-F1 by about 0.05 (RF, XGBoost, LightGBM) and 0.014 (LR). This is confounded with the change in class mix, so it is not attributed to leakage alone.
             
              - Validation: 23 PASS and 1 SKIP (V1, no --data given) for A and B, as for Main. See comparison_summary.txt for all tables.
              - 
