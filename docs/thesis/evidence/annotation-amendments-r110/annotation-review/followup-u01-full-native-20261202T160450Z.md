# U01 full-native R003 boundary addendum

Date: 2026-12-02 16:04:50 UTC.

This is an additive follow-up to the frozen independent review (SHA256 `b479e51cb28b181c21972f32aadb36b4c53d0ae9793822f6826ff0c611cc71e1`). The initial review remains unchanged.

## Finding

Independent inspection of `new_000008.png`, crop `[745,0,990,45]`, resolves the full R003 lower boundary beyond the marked screenshot crop. The visible edge slopes from approximately y9 at the left to y15–16 at the right. The user line agrees with its visible left portion. The old bottom at y25.67 includes upper material of the lower cassette.

**Support setting R003 bbox ymax to16, with approximately±2pixels of visual boundary uncertainty.** Retain the other three box coordinates and both known lower-corner annotations `[755.3000064,8.64,2]` and `[974,12.8900016,2]`. This is not a change to the policy of including owned rims/caps.

R001 remains unchanged: the purple mark is on its neighbour R003. No automatic R004 change is inferred; rectangular overlap around a sloped interface does not itself imply a label error.

## Scope

Only source pixels and existing annotation geometry were inspected. No accepted label file was edited, no model was called, no matching replay was executed, and no amended-label score outcome was viewed.
