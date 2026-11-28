# Initial runtime-guard stop

The first execution stopped before any local-crop inference. The first model completed its full-image baseline. The second-model guard expected the requested two intra-op threads, but native CPU setup resets that count to Ultralytics `NUM_THREADS`. The correction records the effective count and checks the native setting. The crop protocol, thresholds and selection rules are unchanged. The failed executed notebook and cell logs are preserved here.
