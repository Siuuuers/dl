# Publication assembly note

The first publication-integrity check authenticated the experiment, review and diagnostic files, then stopped at a historical Markdown link to `branch-schedule-r77/`. That directory is valid in the Git tree but omitted by the sparse local checkout. The initial link checker recognized tracked files but not tracked directory prefixes.

The checker was corrected to accept a directory only when at least one known tracked or newly delivered path has that exact directory prefix. This fixes repository link accounting without creating a missing target or ignoring an unresolved link. The publication checksum inventory was regenerated to bind the corrected checker and this note. No experiment protocol, input, output, independent numerical reviewer or numerical tolerance changed, and no model or flow execution was repeated.

The initial publication-manifest SHA256 was `77704d5018d225d0e17b6cf203c13493d6ba65e3fce9de34294652b71ebd717d`. The final validation report binds the regenerated manifest. This is a packaging-check correction after the completed experiment, not a change to its measured result.
