# Extracted from Ultralytics AGPL-3.0 source; provenance is recorded in report.json.
def native_seed_guard(self):
    if hasattr(self.transform, 'set_random_seed') and self.transform.seed != torch.initial_seed():
        self.transform.set_random_seed(torch.initial_seed())
