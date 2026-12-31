Checking the Training State
===========================

Silent corruption raises no error: a weight or an optimizer state simply holds
the wrong values. It comes from hardware, and from bugs that put right values in
the wrong place. ``AffineStateCheck`` finds both in the state of a running engine,
without gathering a parameter, also in ZeRO partitions, which have no second copy
to compare with.

It rests on a digest of each whole parameter that is the same in every layout.
Each rank sums over its own shard, at the places the affine storage maps give its
elements, and the parts add up. So the digest does not depend on the ZeRO stage,
the number of ranks or the tensor-parallel degree. See
`#9430 <https://github.com/deepspeedai/DeepSpeed/issues/9430>`__ for the design.

Checking around an optimizer step
---------------------------------

Nothing runs unless a script creates the object and calls it::

    from deepspeed.checkpoint.affine_state_check import AffineStateCheck

    check = AffineStateCheck(engine)
    check.seal()
    for batch in loader:
        engine.backward(engine(batch))
        problems = check.changes()              # nothing may write the state between two steps
        engine.step()
        problems += check.verify(seal=True)     # also remembers this state for the next changes()

``verify`` needs nothing from before. Ranks that hold the same elements must hold
the same bits, and under ZeRO the weights must be the rounded fp32 master copy,
as every step leaves them. ``changes`` compares the state with what ``seal``, or
``verify`` with ``seal=True``, last saw.

Each returns a list of ``StateProblem``, the same on every rank and empty when all
is well. A problem names the parameter, the state, the ranks and, if a single
16-bit word changed, the element::

    exp_avg of 2.weight at [5, 7] (rank 0): it changed

The checks only report. Whether to stop or to go back to a checkpoint is up to the
script. ``changes`` also reports writes made on purpose, such as those of
``safe_set_full_fp32_param``, so call ``seal`` after them. Every rank that holds
the engine makes the same calls. Create the object again after the engine changes
its layout, and pass ``group`` when the engine lives on only some of the ranks.

A part of the state at a time
-----------------------------

A check of everything reads all of the state, which can take a noticeable part of
a training step. Running it around every Nth step keeps the average low. To spread
the work instead, give ``verify``, ``seal`` or ``digests`` the names of the
parameters to look at, the same on every rank::

    names = [name for name, _ in engine.module.named_parameters()]
    parts = [names[i::16] for i in range(16)]
    check.seal(parts[0])
    for step, batch in enumerate(loader):
        engine.backward(engine(batch))
        problems = check.changes()
        engine.step()
        problems += check.verify(parts[(step + 1) % 16], seal=True)

``changes`` looks at the parameters that were sealed last, and at no others.

Across layouts
--------------

``check.digests()`` is a dictionary of plain integers by parameter and state. Keep
it next to a checkpoint, and after loading that in another layout,
``check.changes(since=digests)`` names every state that did not arrive as it was::

    torch.save(check.digests(), path)             # with the checkpoint
    ...
    problems = AffineStateCheck(other_engine).changes(since=torch.load(path, weights_only=False))

What it sees
------------

The digest is certain to change when one 16-bit word does, and when two different
words trade places. Any other change is missed with a probability below
``n / 2**57`` for a parameter of ``n`` words.

It sees state, not arithmetic. A wrong gradient that every rank gets, or a wrong
update of a partition that only one rank holds, leaves state that looks like any
other. ``verify`` alone cannot see damage to a state with a single holder, such as
a moment under ZeRO; ``changes`` can.

Not covered:

- ZenFlow, SuperOffload and ReFlow engines, ``deepspeed.moe`` and AutoEP experts,
  pipeline engines, and quantized or NVMe-offloaded state. These are refused.
- The fp32 master copy and the optimizer states of bf16 and fp16 training without
  ZeRO. Only the weights are checked there.

Maintenance contact: ``@Achyuthan-S``.

.. autoclass:: deepspeed.checkpoint.affine_state_check.AffineStateCheck
    :members:

.. autoclass:: deepspeed.checkpoint.affine_state_check.StateProblem
