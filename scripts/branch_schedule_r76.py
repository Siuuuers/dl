#!/usr/bin/env python3
"""One-parameter E2E branch-balance experiment, preserving native loss bodies."""
from quality_focal_r61 import verify_native_sources

ARMS = ('native_decay', 'constant_many')
FINAL_MANY = {'native_decay': .1, 'constant_many': .8}


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def make_criterion(model, arm):
    import hashlib
    import inspect
    import ultralytics.nn.modules.head as native_head
    from ultralytics.utils.loss import E2ELoss, PoseLoss26
    need(arm in ARMS, 'Unknown branch-schedule arm')
    verify_native_sources()
    with open(inspect.getfile(native_head), 'rb') as stream:
        need(hashlib.sha256(stream.read()).hexdigest() == 'b471bb8a39cc1e38672c20feaa8c28bdf43739adb8eafd14226807b34b31f3ee', 'Native detached-one2one head source differs')
    criterion = model.init_criterion()
    need(type(criterion) is E2ELoss and type(criterion.one2many) is PoseLoss26
         and type(criterion.one2one) is PoseLoss26, 'Expected native E2ELoss/PoseLoss26')
    need(criterion.updates == 0 and criterion.o2m == criterion.o2m_copy == .8
         and criterion.final_o2m == .1 and criterion.total == 1., 'Native branch initialization differs')
    criterion.final_o2m = FINAL_MANY[arm]
    return criterion


def expected(arm, epoch):
    need(arm in ARMS and 1 <= epoch <= 30, 'Expected fixed 30-epoch paired schedule')
    final = FINAL_MANY[arm]
    many = .8 if epoch == 1 else max(1 - (epoch-1)/29, 0) * (.8-final) + final
    return {'updates': epoch-1, 'one2many': many, 'one2one': max(1-many, 0), 'final_o2m': final}


def observe(criterion, arm, epoch):
    record = {'updates': criterion.updates, 'one2many': criterion.o2m,
              'one2one': criterion.o2o, 'final_o2m': criterion.final_o2m}
    need(record == expected(arm, epoch), 'Consumed native branch schedule differs')
    need(criterion.total == 1. and criterion.o2m_copy == .8, 'Native total or initial weight differs')
    return record
