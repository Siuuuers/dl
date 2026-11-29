# Correction of the CPU thread setup

29 November 2026, Asia/Hong_Kong.

The first execution used published source `f827b1a666b7b81e559e81dddc7760d5637d78fb`. Notebook cells 1 and 2 passed. Cell 3 completed 80 original-image forwards and wrote its archive, then failed the declared runtime check. Cell 4 and the companion comparison did not execute. The failed attempt is retained separately and is not the completed experimental result.

The pinned CPU device-selection code resets the Torch thread pool during backend setup. The driver had set four threads before that setup, while the recorded runtime had eight. The exact native-output controls passed, but this does not satisfy the separate four-thread protocol requirement.

The corrective source restores four threads immediately after backend setup and asserts the value before every actual model forward. It records each observed value and requires twenty four-thread records per checkpoint during replay. The original protocol, photographs, four models, precision, confidence and suppression thresholds, scoring rules and exact-output gate are unchanged.

A fresh published source and notebook pin are required before the corrected execution. The new run starts in a separate working directory and repeats all four unchanged notebook cells. A successful corrected attempt requires 80 new original-image forwards, zero setup forwards, all exact controls, the fixed cached companion and independent replay. The earlier 80 failed-attempt calls remain part of the execution history and must not be described as zero-cost recovery.

## Compact baseline schema correction

The second execution used source `57c47120776818f106ed1f857503cb23214b2607` and notebook publication `adf706ee90c7f1b137ffabd7bb674e5fa76017f2`. Its complete 80-forward trace passed verification, including four observed threads for every forward and exact native outputs. Cell 3 then stopped at the companion baseline check before suppression selection. Cell 4 did not run.

The fresh detection measurement contains a variable-length `endpoint_errors_px` list, while the archived baseline summary intentionally omits that list. The detailed per-image scores and case states still contain the individual errors. Independent diagnosis checked all 16 baseline measurements, all 320 image scores and all 10,568 case states. The only summary schema difference was this omitted detail field.

The companion correction requires exactly the archived detection keys plus that one detail field, compares every scalar detection measurement and complete-pair measurement exactly, and preserves the separate exact per-image and case comparisons. It changes no selection condition, score, coordinate, reference or tolerance. A further published source and notebook pin precede a fresh four-cell run so its complete transitive source set is consistent. The first two attempts remain in the history with 80 forwards each, and a successful final run adds another 80.
