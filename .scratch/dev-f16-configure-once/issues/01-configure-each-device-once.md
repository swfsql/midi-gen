# Configure each device once under `dev-f16`

Status: needs-triage

Found while grilling `.scratch/bump-burn-mamba-main/spec.md`. That spec keeps it out of scope.

## Problem

Under the `dev-f16` feature, the dtype helper of `utils/device` calls `Device::configure` and `expect`s the result. Three places call the helper:

- the binary entry point, on the main device;
- the trainer, on its plain device (`Env::plain_device`, the plain device under the training device);
- the generation entry, on the main device again.

Burn locks the settings of a device at its first `configure` or at its first tensor op. A later `configure` returns `DeviceError::AlreadyInitialized` (the burn autodiff doc of burn-stack, §4). So the second call can panic under `dev-f16`.

- `Device::configure` has the same code at burn `1893b608` and at `v0.22.1`. So the defect exists before the dependency bump, and the bump does not cause it.
- Without `dev-f16`, the helper does nothing. The default builds and the production runs are not affected.
- UNVERIFIED: whether the plain device of the trainer and the main device share one settings key, so that the trainer call really is a second `configure` of the same device. A `dev-f16` run, or a test on flex with `dev-f16`, shows it.

## Comments
