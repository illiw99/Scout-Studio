"""Run a verified desktop upgrade outside the process being replaced.

Only fixed system commands are executed. Pass paths as data, never as script
source. The helper must outlive the frozen app and cannot import its libraries.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from scout import __version__
from scout.processing_runtime import worker_environment
from scout.updates import Update, target_platform, version

LINUX_APP = Path('/opt/Scout-Studio/Scout-Studio')
LINUX_INSTALLER = LINUX_APP.with_name('install-update')


def supported_installation() -> bool:
    """Portable copies, source trees and read-only DMGs use manual installation."""
    if not getattr(sys, 'frozen', False):
        return False
    exe = Path(sys.executable).resolve()
    if sys.platform == 'linux':
        return (exe == LINUX_APP and os.access(LINUX_INSTALLER, os.X_OK)
                and os.access('/usr/bin/pkexec', os.X_OK) and os.geteuid() != 0)
    if sys.platform == 'darwin':
        bundle = exe.parents[2]
        return (bundle.name == 'Scout Studio.app' and exe == bundle / 'Contents/MacOS/Scout-Studio'
                and bundle.parent in (Path('/Applications'), Path.home() / 'Applications')
                and os.access(bundle.parent, os.W_OK) and os.access(bundle, os.W_OK))
    if sys.platform == 'win32':
        return (exe.name == 'Scout-Studio.exe' and (exe.parent / 'unins000.exe').is_file()
                and powershell().is_file())
    return False


def powershell():
    return Path(os.environ['SystemRoot']) / 'System32/WindowsPowerShell/v1.0/powershell.exe'


# Arguments: process id, executable, package, SHA-256, release version.
_WAIT = r"""
set -eu
PATH=/usr/bin:/bin:/usr/sbin:/sbin
export PATH
attempts=0
while kill -0 "$1" 2>/dev/null; do
    attempts=$((attempts + 1))
    [ "$attempts" -le 120 ] || exit 1
    sleep 1
done
"""
_LINUX = _WAIT + r"""
for running in /proc/[0-9]*/exe; do
    if [ "$running" -ef "$2" ]; then
        exec "$2" --update-failed
    fi
done
if /usr/bin/pkexec /opt/Scout-Studio/install-update "$4" "$5" < "$3"; then
    exec "$2"
fi
exec "$2" --update-failed
"""

_MAC = _WAIT + r"""
bundle=${2%/Contents/MacOS/Scout-Studio}
parent=${bundle%/*}
work=
mounted=no
finish() {
    status=$?
    trap - EXIT
    if [ "$mounted" = yes ]; then
        if /usr/bin/hdiutil detach "$work/image"; then mounted=no; fi
    fi
    if [ -n "$work" ]; then
        if [ -d "$work/previous.app" ] && [ ! -e "$bundle" ]; then
            mv "$work/previous.app" "$bundle" || exit 1
        fi
        if [ "$mounted" = no ] && [ ! -e "$work/previous.app" ]; then
            rm -rf "$work"
        fi
    fi
    if [ "$status" -ne 0 ]; then
        exec /usr/bin/open -n "$bundle" --args --update-failed
    fi
}
trap finish EXIT
if /usr/bin/pgrep -x Scout-Studio >/dev/null; then exit 1; fi
work=$(mktemp -d "$parent/.scout-update.XXXXXXXX")
cp "$3" "$work/update.dmg"
digest=$(/usr/bin/shasum -a 256 "$work/update.dmg")
[ "${digest%% *}" = "$4" ]
mkdir "$work/image"
/usr/bin/hdiutil attach -readonly -nobrowse -mountpoint "$work/image" "$work/update.dmg"
mounted=yes
/usr/bin/ditto "$work/image/Scout Studio.app" "$work/new.app"
/usr/bin/hdiutil detach "$work/image"
mounted=no
[ -x "$work/new.app/Contents/MacOS/Scout-Studio" ]
[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$work/new.app/Contents/Info.plist")" = org.scoutstudio.studio ]
[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$work/new.app/Contents/Info.plist")" = "$5" ]
mv "$bundle" "$work/previous.app"
mv "$work/new.app" "$bundle"
if ! /usr/bin/open -n "$bundle"; then
    mv "$bundle" "$work/new.app"
    exit 1
fi
rm -rf "$work/previous.app"
"""

_WINDOWS = r"""
$ErrorActionPreference = 'Stop'
$parent = Get-Process -Id $env:SCOUT_PARENT -ErrorAction SilentlyContinue
if ($parent -and !$parent.WaitForExit(120000)) { exit 1 }
$exe = $env:SCOUT_EXE
$package = $env:SCOUT_PACKAGE
try {
    if (Get-Process -Name 'Scout-Studio','Scout-Studio-CLI' -ErrorAction SilentlyContinue) {
        throw 'Close other Scout processes first'
    }
    $stream = [IO.File]::Open($package, 'Open', 'Read', 'Read')
    try {
        $hasher = [Security.Cryptography.SHA256]::Create()
        try {
            $digest = [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '')
        } finally { $hasher.Dispose() }
        if ($digest -ne $env:SCOUT_DIGEST) {
            throw 'Installer changed'
        }
        $folder = [IO.Path]::GetDirectoryName($exe)
        $options = '/SP- /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /NOCLOSEAPPLICATIONS /DIR="' + $folder + '"'
        $setup = Start-Process -FilePath $package -ArgumentList $options -PassThru -Wait
        if ($setup.ExitCode -ne 0) { throw 'Installation failed' }
    } finally { $stream.Dispose() }
    Start-Process -FilePath $exe
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    Start-Process -FilePath $exe -ArgumentList '--update-failed'
}
"""


def launch(update: Update, package: Path):
    """Start only after the native window accepted its normal close checks."""
    if not supported_installation() or update.platform != target_platform():
        raise ValueError('This installation requires a manual upgrade.')
    if (version(update.version) <= version(__version__) or package.name != update.filename
            or package.is_symlink() or not package.is_file() or package.stat().st_size != update.size):
        raise ValueError('The staged update is missing, stale or has changed.')
    env = worker_environment()
    for key in ('QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR'):
        env.pop(key, None)
    exe = str(Path(sys.executable).resolve())
    pid = str(os.getpid())
    # Never pin the installation directory or load a DLL from the download cache.
    working_dir = str(powershell().parent) if sys.platform == 'win32' else '/'
    options = dict(env=env, cwd=working_dir, stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if sys.platform == 'win32':
        env.update(SCOUT_PARENT=pid, SCOUT_EXE=exe, SCOUT_PACKAGE=str(package), SCOUT_DIGEST=update.sha256)
        command = [str(powershell()), '-NoProfile', '-NonInteractive', '-Command', _WINDOWS]
        # PyInstaller adds its own DLL directory to child processes on Windows.
        import ctypes
        set_directory = ctypes.windll.kernel32.SetDllDirectoryW
        set_directory(None)
        try:
            return subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW, **options)
        finally:
            set_directory(sys._MEIPASS)
    script = _MAC if sys.platform == 'darwin' else _LINUX
    command = ['/bin/sh', '-c', script, 'scout-update', pid, exe, str(package), update.sha256, update.version]
    return subprocess.Popen(command, start_new_session=True, **options)
