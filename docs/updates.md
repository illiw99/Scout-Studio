# Application updates

## Update a desktop installation

Installed builds check GitHub for a newer stable release at startup. This only
checks metadata; it never downloads an installer or interrupts playback with a
dialog. Choose **Help → Check for updates at startup** to turn this off. Use
**Help → Check for updates…** at any time, including in source checkouts.

Select the version notice in the status bar, then choose:

- **Update & restart** to download, verify and install. Finish queued work first.
  Scout asks about unsaved fields and play edits before closing. Cancelling that
  prompt keeps the app open. After installation Scout reopens your library.
- **Download only** to show the verified installer in its folder. Close Studio
  before running it manually. Use this for portable builds, source checkouts,
  read-only application folders or computers without the required system tools.
- **Later** to keep working without downloading anything.

The download window shows the percentage, transferred and total MB, recent
speed and estimated download time remaining. It waits for a speed sample and
clears the estimate if data stops arriving. Verification and installation are
not included in that estimate. A cached installer goes straight to verification.

The new installer cannot change how an older copy of Studio updates itself.
Versions 1.0.3 and 1.0.4 can download and verify an update but you still need
to run that installer once. Versions through 1.0.2 require a manual download
from [GitHub Releases](https://github.com/illiw99/Scout-Studio/releases).

## How installation works

A helper outside Studio waits for the running process to exit before replacing
files. The installer is checked again at handoff. No passwords are handled by
Scout. If installation fails or is cancelled, the helper attempts to reopen
Studio with recovery instructions. The verified download stays in the update
cache for a retry.

| Platform | Handoff |
| --- | --- |
| Windows | PowerShell checks the digest with a read lock, runs per-user Inno Setup in the existing directory and starts Studio. It does not force other apps to close or reboot Windows. |
| Ubuntu / Debian | The system PolicyKit prompt authorizes the installed helper. It checks a private copy of the package, its name and version, and asks APT for an upgrade without removals. Scout restarts as your normal account. |
| macOS | For a writable application in Applications or the user's Applications folder, Scout mounts the verified image read-only and validates the copied bundle. It retains the previous bundle until the new launch request succeeds. |

Metadata must identify the expected repository, version, platform, installer
and matching installed-test identity. Downloads use HTTPS, bounded reads,
size checks and SHA-256 verification before publishing a new staged file in the
application cache. Cancellation or corruption leaves no partial installer.

Current releases embed tested candidate identities in their notes and bind them
to GitHub asset SHA-256 digests. Legacy manifest/checksum attachments remain
supported. The four live 1.0.3 platform records passed updater validation; all four
native upgrade paths passed hosted checks. This does not establish every redirect,
OS version or historical preference migration. HTTPS and hashes do not replace
publisher signing. See [installation](installation.md) for security prompts and
[current evidence](model-status.md) for release checks.

GitHub's [release API](https://docs.github.com/en/rest/releases/releases#get-the-latest-release)
provides the stable release metadata. No credentials or private repository tokens
are transmitted by the app updater.

Build-runner signing hooks use a certificate already provisioned in the Windows
certificate store (`SCOUT_WINDOWS_CERT_SHA1`) or macOS keychain
(`SCOUT_MAC_SIGN_IDENTITY` and `SCOUT_MAC_NOTARY_PROFILE`). Set
`SCOUT_REQUIRE_SIGNING=1` to fail a Windows/macOS build if they are missing.
Windows signs and verifies both application executables. Inno signs setup, its
self-copies and the uninstaller during compilation; installed checks verify them.
macOS asks PyInstaller to sign native contents, verifies the app, notarizes and
staples the app before image creation, then signs/notarizes/staples/verifies the
image. Hashes and candidate manifests are created afterward. These hooks have
mocked command-order checks; real certificate provisioning, native Authenticode and notarization remain
release validation work. No private key
or password is stored in this repository. See [Microsoft SignTool](https://learn.microsoft.com/windows/win32/seccrypto/signtool)
and [Apple notarization](https://developer.apple.com/documentation/security/customizing-the-notarization-workflow).

Hosted upgrade checks default to the pinned 1.0.2 baseline. To override it, configure `SCOUT_UPGRADE_BASELINE_VERSION` and all four
repository variables `SCOUT_UPGRADE_SHA256_LINUX_X86_64`,
`SCOUT_UPGRADE_SHA256_WINDOWS_X86_64`, `SCOUT_UPGRADE_SHA256_MACOS_ARM64`, and
`SCOUT_UPGRADE_SHA256_MACOS_X86_64`. Use independently reviewed hashes of an older
published stable release. The build fetches only that pinned installer, adds it
to the candidate hash set, and the disposable install job tests old → new in the
same location. It compares synthetic footage/review/field/cache/model sentinels plus the actual
platform application-data library, model-pack pointer and native preferences
after upgrade and uninstall. The installed candidate verifies those locations
against Qt. Existing application data/settings cause a refusal; only a disposable
CI account or explicit `--disposable-machine` is allowed. These checks do not
establish shortcut launches or migration of every historical settings format. The baseline launches its CLI help; the candidate runs full native media, UI,
worker and inference smoke checks. Historical smoke helpers could write native
preferences, so they are not used for the baseline preservation test.

Promotion requires successful upgrade evidence by default. The one-time explicit
repository variable `SCOUT_ALLOW_FIRST_RELEASE=true` permits bootstrap promotion
without a baseline; clear it once an upgrade baseline exists. This is a release
policy exception, not evidence of an upgrade test. Local unit tests never install
packages or modify `/Applications` or `/opt`; only run `test-installer.py` on a
disposable machine. Its `--previous` option can select a separately verified
artifact directory for manual CI checks.

Installer-only releases embed compact tested candidate metadata in a hidden
release-note block. The checker requires matching install-test evidence and the
same SHA-256 in GitHub's asset digest before staging a download. Older releases
with separate manifest/checksum attachments retain their original validation.
