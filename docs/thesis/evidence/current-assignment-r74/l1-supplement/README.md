# Retrospective fixed L1 feasibility check

This separate calculation followed the completed R74 diagnostic. It keeps native CIoU and increases the existing normalized-L1 gain from 1.5 to 6.0. One coefficient was fixed before calculating training results, and development calculations followed. It is not part of the frozen NWD comparison, and no training accuracy result is claimed.

The script and protocol retain their original scratch schema name for provenance. That name is unrelated to the separate current-head inference experiment. The compact files contain the full training, development and case summaries. The receipt also hashes the larger per-anchor gradient arrays retained in the separate complete supplement archive. The calculation uses R74 cached boxes and gradients, with no image inference or optimizer updates.

Opposite-side correction changes by +1.62% in training and +1.42% in development, with increased gradients at nearly aligned edges and almost unchanged horizontal allocation. This fixed candidate is not selected for training.
