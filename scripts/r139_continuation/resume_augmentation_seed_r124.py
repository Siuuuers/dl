"""Restore Compose RNG positions after initializing its native seed marker.

Integration adapter only: the historical private checkpoint code is not included.
The caller must restore global Torch RNG first, supply the CPU initial seed
recorded at checkpoint capture, and delegate its existing complete transform-RNG
restoration without changing that global state. Verify through the next native
wrapper call before allowing training to continue.
"""
from __future__ import annotations


def restore_compose_rng(compose, restore_saved_rng, *, saved_process_initial_seed,
                        get_process_initial_seed):
    """Initialize metadata first, then restore every saved transform-local RNG.

    ``restore_saved_rng`` is a no-argument callback restoring the saved generator
    positions and sharing relationships into this already-created transform tree.
    It must not recreate the pipeline afterward. Pass ``torch.initial_seed`` as
    ``get_process_initial_seed`` in the actual workers=0 training process.

    This adapter checks seed identity/order, not the callback's numerical RNG
    contents, image equality, complete checkpoint state, or source authenticity.
    Any exception must stop the continuation; partially restored state must not
    be consumed by training.
    """
    if type(saved_process_initial_seed) is not int or not 0 <= saved_process_initial_seed < 2**64:
        raise ValueError('A recorded unsigned 64-bit process initial seed is required')
    if not callable(restore_saved_rng) or not callable(get_process_initial_seed):
        raise ValueError('RNG restoration and process-seed reader callbacks are required')
    setter = getattr(compose, 'set_random_seed', None)
    if not callable(setter) or not hasattr(compose, 'seed'):
        raise ValueError('This adapter requires the supported Compose seed API')
    before = get_process_initial_seed()
    if type(before) is not int or before != saved_process_initial_seed:
        raise ValueError('Restore the recorded global process RNG before transform RNG restoration')
    # This setter resets generators. It must run before the saved positions are loaded.
    setter(saved_process_initial_seed)
    if compose.seed != saved_process_initial_seed:
        raise ValueError('Compose seed initialization did not establish the expected marker')
    restore_saved_rng()
    after = get_process_initial_seed()
    if type(after) is not int or after != saved_process_initial_seed or compose.seed != after:
        raise ValueError('Seed identity changed during restoration; stop before the native wrapper call')
    return {'schema': 'compose-rng-restore-order-r124-v1',
            'process_initial_seed': after, 'compose_seed_marker': compose.seed,
            'order': ['initialize_seed_marker', 'restore_saved_generator_states'],
            'full_checkpoint_continuity_certified': False}
