Optimizers
===================

DeepSpeed offers high-performance implementations of ``Adam`` optimizer on CPU; ``FusedAdam``, ``FusedLamb`` optimizers on GPU.

Adam (CPU)
----------------------------
.. autoclass:: deepspeed.ops.adam.DeepSpeedCPUAdam

Reflow Adam (CPU, ZeRO-3 asynchronous offload)
----------------------------------------------
.. autoclass:: deepspeed.runtime.reflow.reflow_cpu_adam.ReflowCPUAdam

Reflow Lion (CPU, ZeRO-3 asynchronous offload)
----------------------------------------------
.. autoclass:: deepspeed.runtime.reflow.reflow_cpu_lion.ReflowCPULion

FusedAdam (GPU)
----------------------------
.. autoclass:: deepspeed.ops.adam.FusedAdam

Low-Precision AdamW
----------------------------
.. autoclass:: deepspeed.ops.adam.AdamWLowPrecision

.. autoclass:: deepspeed.ops.adam.ZipSRA2OAdamW
   :members: step, state_dict, load_state_dict

.. autoclass:: deepspeed.ops.adam.ZeroExclusiveAdamW
   :members: step, state_dict, load_state_dict

The engine selects the concrete recipe through ``optimizer.params.flavor``.
Supported recipes are ``zipsr_a2o`` and ``zero_exclusive_v4``.
``optimizer.master_weights`` belongs
to the engine's precision wrapper; direct construction updates the FP32 or BF16
tensors supplied by the caller without allocating master weights.

CPU Low-Precision AdamW
----------------------------
.. autoclass:: deepspeed.ops.adam.CPUAdamWLowPrecision

.. autoclass:: deepspeed.ops.adam.CPUZipSRA2OAdamW
   :members: step, state_dict, load_state_dict

.. autoclass:: deepspeed.ops.adam.CPUZeroExclusiveAdamW
   :members: step, state_dict, load_state_dict

ZeRO stages 1 and 2 select the CPU subclass automatically when optimizer
offload targets the CPU. Both master-weight modes retain FP32 gradients.
Direct construction accepts CPU FP32/BF16 tensors. The native backend is
compiled lazily and uses OpenMP; partition physical cores among ranks.

FusedLamb (GPU)
----------------------------
.. autoclass:: deepspeed.ops.lamb.FusedLamb
