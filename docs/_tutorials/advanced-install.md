---
title: "Installation Details"
date: 2020-10-28
tags: getting-started
---

The quickest way to get started with DeepSpeed is via pip, this will install
the latest release of DeepSpeed which is not tied to specific PyTorch or CUDA
versions. DeepSpeed includes several C++/CUDA extensions that we commonly refer
to as our 'ops'.  By default, all of these extensions/ops will be built
just-in-time (JIT) using [torch's JIT C++ extension loader that relies on
ninja](https://pytorch.org/docs/stable/cpp_extension.html) to build and
dynamically link them at runtime.

```bash
pip install deepspeed
```

After installation, you can validate your installation and see which ops your machine
is compatible with via the DeepSpeed environment report with `ds_report` or
`python -m deepspeed.env_report`. We've found this report useful when debugging
DeepSpeed install or compatibility issues.

```bash
ds_report
```

## Pre-install DeepSpeed Ops

**Note:** [PyTorch](https://pytorch.org/) must be installed _before_ pre-compiling any DeepSpeed C++/CUDA ops. However, this is not required if using the default mode of JIT compilation of ops.
{: .notice--info}

Sometimes we have found it useful to pre-install either some or all DeepSpeed
C++/CUDA ops instead of using the JIT compiled path. In order to support
pre-installation we introduce build environment flags to turn on/off building
specific ops.

You can indicate to our installer (either `install.sh` or `pip install`) that you
want to attempt to install all of our ops by setting the `DS_BUILD_OPS`
environment variable to `1`, for example:

```bash
DS_BUILD_OPS=1 pip install --no-build-isolation deepspeed
```

DeepSpeed will only install any ops that are compatible with your machine.
For more details on which ops are compatible with your system please try our
`ds_report` tool described above.

If you want to install only a specific op (e.g., `FusedLamb`), you can toggle
with `DS_BUILD` environment variables at installation time. For example, to
install DeepSpeed with only the `FusedLamb` op use:

```bash
DS_BUILD_FUSED_LAMB=1 pip install --no-build-isolation deepspeed
```

Available `DS_BUILD` options include:
* `DS_BUILD_OPS` toggles all ops.
* `DS_BUILD_AIO` builds asynchronous (NVMe) I/O op.
* `DS_BUILD_CCL_COMM` builds the communication collective libs.
* `DS_BUILD_CPU_ADAM` builds the CPUAdam op.
* `DS_BUILD_CPU_LION` builds the CPULion op.
* `DS_BUILD_EVOFORMER_ATTN` builds the EvoformerAttn op (from [Alphafold](https://www.deepspeed.ai/tutorials/ds4sci_evoformerattention/)).
* `DS_BUILD_FUSED_ADAM` builds the FusedAdam op (from [apex](https://github.com/NVIDIA/apex)).
* `DS_BUILD_FUSED_LION` builds the FusedLion op.
* `DS_BUILD_CPU_ADAGRAD` builds the CPUAdagrad op.
* `DS_BUILD_FUSED_LAMB` builds the FusedLamb op.
* `DS_BUILD_QUANTIZER` builds the quantizer op.
* `DS_BUILD_RANDOM_LTD` builds the random ltd op.
* `DS_BUILD_TRANSFORMER` builds the transformer op.
* `DS_BUILD_TRANSFORMER_INFERENCE` builds the transformer-inference op.
* `DS_BUILD_STOCHASTIC_TRANSFORMER` builds the stochastic transformer op.

You can also build a binary wheel and install it on multiple machines that have the same type of GPUs and the same software environment (CUDA toolkit, PyTorch, Python, etc.)

```bash
DS_BUILD_OPS=1 python -m build --wheel --no-isolation
```

This will create a PyPI binary wheel under `dist`, e.g., `dist/deepspeed-0.3.13+8cd046f-cp38-cp38-linux_x86_64.whl`, and then you can install it directly on multiple machines, in our example:

```bash
pip install dist/deepspeed-0.3.13+8cd046f-cp38-cp38-linux_x86_64.whl
```


## Install DeepSpeed from source

After cloning the DeepSpeed repo from GitHub, you can install DeepSpeed in
JIT mode via pip (see below). This installation should complete
quickly since it is not compiling any C++/CUDA source files.

```bash
pip install .
```

For installs spanning multiple nodes we find it useful to install DeepSpeed
using the
[install.sh](https://github.com/deepspeedai/DeepSpeed/blob/master/install.sh)
script in the repo. This will build a Python wheel locally and copy it to all
the nodes listed in your hostfile (either given via `--hostfile`, or defaults to
`/job/hostfile`).

When the code using DeepSpeed is used for the first time it'll automatically build only the CUDA
extensions, required for the run, and by default it'll place them under
`~/.cache/torch_extensions/`. The next time the same program is executed these now precompiled
extensions will be loaded form that directory.

If you use multiple virtual environments this could be a problem, since by default there is only one
`torch_extensions` directory, but different virtual environments may use different setups (e.g., different
Python or CUDA versions) and then the loading of a CUDA extension built by another environment will
fail. Therefore, if you need to you can override the default location with the help of the
 `TORCH_EXTENSIONS_DIR` environment variable. So in each virtual environment you can point it to a
 unique directory and DeepSpeed will use it to save and load CUDA extensions.

 You can also change it just for a specific run with:

```bash
 TORCH_EXTENSIONS_DIR=./torch-extensions deepspeed ...
```

## Building for the correct architectures

If you're getting the following error:

```
RuntimeError: CUDA error: no kernel image is available for execution on the device
```
when running deepspeed, that means that the CUDA extensions weren't built for the card you're trying to use it for.

When building from source DeepSpeed will try to support a wide range of architectures, but under jit-mode it'll only
support the architectures visible at the time of building.

You can build specifically for a desired range of architectures by setting a `TORCH_CUDA_ARCH_LIST` env variable:

```bash
TORCH_CUDA_ARCH_LIST="6.1;7.5;8.6" pip install ...
```

Entries can be separated by `;` or spaces, and can use `+PTX` or the `a` suffix (for example `9.0a`). Architecture names such as `Ampere` are not supported. If no entry has `+PTX`, DeepSpeed adds PTX for the highest entry without a suffix, so the ops can also run on newer GPUs.

It will also make the build faster when you only build for a few architectures.

This is also recommended to ensure your exact architecture is used. Due to a variety of technical reasons, a distributed PyTorch binary isn't built to fully support all architectures, skipping binary compatible ones, at a potential cost of underutilizing your full card's compute capabilities. To see which architectures get included during the DeepSpeed build from source - save the log and grep for `-gencode` arguments.

The full list of Nvidia GPUs and their compute capabilities can be found [here](https://developer.nvidia.com/cuda-gpus).

### CPU instructions on login and compute nodes

Some ops are built with CPU-specific compiler flags such as `-march=native`.
A wheel with these ops prebuilt on a login node can fail with an illegal
instruction on a compute node that lacks CPU instructions used by the build.
The same applies to compiled extensions reused from a shared JIT cache.

If the login and compute nodes have different CPU instruction sets, install
without prebuilding the ops and let the job JIT-compile them on the compute
node. If you share a JIT cache across nodes, set `TORCH_EXTENSIONS_DIR` to a
separate directory for each group of nodes with compatible CPUs and software
environments. If you need prebuilt ops, build them on a host whose CPU
instruction set is supported by the target nodes.

## Installing on AMD GPUs (ROCm)

DeepSpeed runs on AMD GPUs through a ROCm build of PyTorch; `ds_report` shows a `torch hip version` when PyTorch is one. Install PyTorch for ROCm first, then DeepSpeed with build isolation turned off, so that the install can see that PyTorch:

```bash
pip install --no-build-isolation deepspeed
```

Without `--no-build-isolation`, pip installs DeepSpeed in an environment without PyTorch: ops cannot be pre-compiled, and the CUDA sources are converted to HIP when an op is first loaded, which fails if the install directory is read-only.

Compiling ops, either just-in-time or with `DS_BUILD_OPS=1`, needs the ROCm development files, not just the ROCm runtime:
* For a system install of ROCm, install its development packages (`hipcc`, rocThrust, hipCUB, hipBLAS, rocBLAS, ...) and point `ROCM_HOME` at it if it is not under `/opt/rocm`.
* For a pip install of ROCm, install the development package and point `ROCM_HOME` at it:

```bash
pip install "rocm[devel]"
rocm-sdk init
export ROCM_HOME=$(rocm-sdk path --root)
```

To pre-compile ops, list the GPU architectures to build for in `PYTORCH_ROCM_ARCH`, the ROCm counterpart of `TORCH_CUDA_ARCH_LIST`. Without it, the ops are built for the GPU of the build machine. `rocminfo | grep gfx` shows the architecture of a GPU.

```bash
DS_BUILD_OPS=1 PYTORCH_ROCM_ARCH="gfx942;gfx950" pip install --no-build-isolation deepspeed
```

Ops that do not support ROCm are skipped; run `ds_report` afterwards to see which ops were installed. `async_io` needs the `libaio-dev` package, and is skipped without it. The kernels are compiled for one wavefront size, so build separately for CDNA GPUs (gfx9, 64-lane wavefronts) and RDNA GPUs (gfx10 and newer, 32-lane wavefronts). On a build machine without a GPU, also set `DS_ACCELERATOR=cuda`, since DeepSpeed otherwise detects the CPU accelerator.

## CUDA version mismatch

If you're getting the following error:

```
Exception: >- DeepSpeed Op Builder: Installed CUDA version {VERSION} does not match the version torch was compiled with {VERSION}, unable to compile cuda/cpp extensions without a matching cuda version.
```
You have a misaligned version of CUDA installed compared to the version of CUDA
used to compile Torch. A mismatch in the major version is likely to result in
errors or unexpected behavior.

The easiest fix for this error is changing the CUDA version installed (check
with `nvcc --version`) or updating the torch version to match the installed
CUDA version (check with `python3 -c "import torch; print(torch.__version__)"`).

We only require that the major version matches (e.g., 11.1 and 11.8). However,
note that even a mismatch in the minor version _may still_ result in unexpected
behavior and errors, so it's recommended to match both major and minor versions.
When there's a minor version mismatch, DeepSpeed will log a warning.

If you want to skip this check and proceed with the mismatched CUDA versions,
use the following environment variable, but beware of unexpected behavior:

```bash
DS_SKIP_CUDA_CHECK=1
```

## Feature specific dependencies

Some DeepSpeed features require specific dependencies outside the general dependencies of DeepSpeed.

* Python package dependencies per feature/op please
see our [requirements directory](https://github.com/deepspeedai/DeepSpeed/tree/master/requirements).

* We attempt to keep the system level dependencies to a minimum, however some features do require special system-level
packages. Please see our `ds_report` tool output to see if you are missing any system-level packages for a given feature.
