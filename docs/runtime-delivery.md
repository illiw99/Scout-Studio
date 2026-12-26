# Small installers and automatic setup

Scout Studio installers include the native review interface, media/export support
and approved decision models. The on-demand setup wizard prepares processing tools
from pinned upstream Python wheels in a private environment. No giant runtime
archives or separate support releases are needed.

A working NVIDIA driver selects CUDA on Windows/Linux; other computers use CPU.
macOS uses its native architecture with Metal when available. Each prepared
engine passes a worker probe, and unavailable CUDA processing falls back to CPU.
Setup never changes a system Python or graphics driver.

Setup shows elapsed time and a separate estimate for each measurable step.
It uses received bytes for the setup tool, the sizes of large packages announced
and completed by uv for the current batch, and installed package records during
installation. Estimates can change as more packages are announced. They clear
on stalls, verification, cancellation and retry. The log is only a progress
indicator; installation still requires successful commands, hashes and probes.

Initial setup and repair need an internet connection to download a verified uv
bootstrap, managed Python and hash-pinned dependencies from their upstream
sources. The installer embeds the exact recipes and Scout worker wheel. Progress,
cancellation and retry run outside the Qt UI thread. Opening Studio does not start engine setup.
**Find plays**, model operations requiring the worker, or **Models → Set up
play detection…** trigger verification on first use in a session. An intact
engine for this version and recipe is reused offline. A different version,
changed recipe or cleared cache may require another installation. The optional
[release check](updates.md) only reads metadata, not installer files.

Processing uses the existing isolated worker job protocol. Footage, fields,
review files, model packs and detection caches retain their existing behavior.
Project decision models remain bundled; generic detector weights come separately
from pinned official sources. Source/Python installations keep their explicitly
installed dependencies.

Each native installed smoke test provisions and probes every platform recipe,
then exercises a worker job, setup wizard, playback/export and uninstall.
Promotion verifies the exact tested bytes and publishes only four installers:
Linux deb, Windows exe and two native macOS dmg files. Build identities, recipe
hashes and installed-test evidence remain in the corresponding Actions artifacts.
GPU-less CI verifies CUDA wheel support and CPU fallback; it does not establish
real NVIDIA hardware performance. See `runtime-delivery-contract.md` for the schema.

## Validation — 13 November 2026

The Linux CPU recipe was installed from upstream into a new private Python and
passed the real worker compatibility probe. Local source checks passed 440 tests
with two platform skips; source and wheel packaging checks passed. Focused
recovery fixtures cover altered shared Python, damaged packages, malformed
receipts, permission changes, cancellation and user-environment isolation.
Native Windows/macOS setup and upgrade checks must pass in Actions before the
1.0.3 tag is promoted. The default upgrade baseline is the published 1.0.2,
with explicit installer SHA-256 pins; repository variables can override it.

Compact tested installer identities are also embedded in release notes, where
Studio's update checker matches them against GitHub asset digests. This keeps
update verification available without extra release attachments. Studio 1.0.2
and earlier need a one-time manual installer download for this format change.
