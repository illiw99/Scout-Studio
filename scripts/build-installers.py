#!/usr/bin/env python3
"""Build the current platform's standalone installer using an isolated build env.

Install packaging/build-requirements.txt and .[desktop] first. The script never
installs dependencies or reads user libraries. Outputs default to build/installer
and dist/installers; explicit work/output directories support isolated builds.
Windows requires Inno Setup; Linux requires dpkg-deb;
macOS requires hdiutil and builds for the running Python architecture.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def run(*args: object) -> None:
    subprocess.run([str(arg) for arg in args], check=True)


def project_version() -> str:
    tree = ast.parse((ROOT / 'scout/__init__.py').read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__version__' for t in node.targets):
            version = ast.literal_eval(node.value)
            if isinstance(version, str) and re.fullmatch(r'\d+\.\d+\.\d+', version):
                return version
    raise ValueError('Installer versions must use major.minor.patch in scout.__version__')


def create_dmg(stage: Path, installer: Path, log_dir: Path) -> None:
    """Retry macOS's transient image-creation lock without rebuilding the app.

    Send output to real log files: piping hdiutil can leave diskimages-helper
    waiting on inherited pipe handles. Publish only an image that verifies.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.dmg-build-', dir=installer.parent) as temporary:
        for attempt in range(1, 6):
            candidate = Path(temporary) / f'Scout-Studio-{attempt}.dmg'
            command = ['hdiutil', 'create', '-volname', 'Scout Studio', '-srcfolder', str(stage),
                       '-fs', 'HFS+', '-format', 'UDZO', str(candidate)]
            log = log_dir / f'create-{attempt}.log'
            with log.open('w', encoding='utf-8') as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=600)
            output = log.read_text(encoding='utf-8', errors='replace')
            print(output, end='', flush=True)
            if result.returncode == 0:
                verify = ['hdiutil', 'verify', str(candidate)]
                with (log_dir / 'verify.log').open('w', encoding='utf-8') as stream:
                    subprocess.run(verify, stdout=stream, stderr=subprocess.STDOUT,
                                   check=True, timeout=600)
                candidate.replace(installer)
                return
            error = subprocess.CalledProcessError(result.returncode, command, output=output)
            if 'resource busy' not in output.lower() or attempt == 5:
                raise error
            candidate.unlink(missing_ok=True)
            delay = 2 ** attempt
            print(f'hdiutil is busy; retry {attempt + 1}/5 in {delay}s.', flush=True)
            time.sleep(delay)


def signing_configuration(system):
    """Use pre-provisioned certificate stores/keychains; never read secret files."""
    windows = os.environ.get('SCOUT_WINDOWS_CERT_SHA1', '')
    mac = os.environ.get('SCOUT_MAC_SIGN_IDENTITY', '')
    notary = os.environ.get('SCOUT_MAC_NOTARY_PROFILE', '')
    if windows and not re.fullmatch('[0-9A-Fa-f]{40}', windows):
        raise ValueError('Windows signing certificate must be a SHA1 thumbprint')
    if system == 'Darwin' and bool(mac) != bool(notary):
        raise ValueError('macOS signing requires both identity and notary keychain profile')
    configured = bool(windows) if system == 'Windows' else bool(mac and notary) if system == 'Darwin' else False
    if os.environ.get('SCOUT_REQUIRE_SIGNING') == '1' and system != 'Linux' and not configured:
        raise ValueError('Signing is required but credentials are not provisioned')
    return configured


def sign_windows(path):
    run('signtool', 'sign', '/fd', 'SHA256', '/sha1', os.environ['SCOUT_WINDOWS_CERT_SHA1'],
        '/tr', 'http://timestamp.digicert.com', '/td', 'SHA256', path)
    run('signtool', 'verify', '/pa', '/all', path)


def notarize(path):
    run('xcrun', 'notarytool', 'submit', path, '--keychain-profile',
        os.environ['SCOUT_MAC_NOTARY_PROFILE'], '--wait')


def prepare_processing_catalog(directory: Path, output: Path, version: str, system: str, arch: str) -> Path:
    """Verify complete native packs before embedding their immutable catalogue."""
    if system in ('Linux', 'Windows'):
        ids = [f'{system.lower()}-x86_64-{backend}' for backend in ('cpu', 'cuda')]
    else:
        ids = [f'macos-{arch}']
    source_catalog = directory / 'runtime-catalog.json'
    if source_catalog.is_file():
        document = json.loads(source_catalog.read_text(encoding='utf-8'))
        if document.get('schema') == 2:
            from scout.pip_runtime import validate_catalog
            validate_catalog(document, version=version)
            if set(document['runtimes']) != set(ids):
                raise ValueError('Missing native runtime metadata')
            for name, item in document['files'].items():
                path = directory / name
                if (path.is_symlink() or not path.is_file() or path.stat().st_size != item['size']
                        or sha256(path) != item['sha256']):
                    raise ValueError('Processing recipe checksum mismatch: ' + name)
                if path.resolve() != (output / name).resolve():
                    shutil.copy2(path, output / name)
            catalog = output / 'runtime-catalog.json'
            if catalog.resolve() != source_catalog.resolve():
                shutil.copy2(source_catalog, catalog)
            return catalog
    runtimes = {}
    for engine_id in ids:
        source = directory / f'runtime-{engine_id}.json'
        if source.is_symlink() or not source.is_file():
            raise ValueError(f'Missing native runtime metadata: {source.name}')
        document = json.loads(source.read_text(encoding='utf-8'))
        if (set(document) != {'schema', 'application_version', 'runtimes'} or document['schema'] != 1
                or document['application_version'] != version or set(document['runtimes']) != {engine_id}):
            raise ValueError('Incompatible processing runtime metadata')
        runtime = document['runtimes'][engine_id]
        expected_entry = 'Scout-Worker/Scout-Worker' + ('.exe' if system == 'Windows' else '')
        if (set(runtime) != {'entrypoint', 'archive', 'uncompressed_size', 'members', 'parts'}
                or runtime['entrypoint'] != expected_entry or runtime['archive'] != 'tar.gz'
                or not isinstance(runtime['members'], dict) or not 1 <= len(runtime['members']) <= 40000
                or expected_entry not in runtime['members']
                or not isinstance(runtime['parts'], list) or not runtime['parts']):
            raise ValueError('Invalid processing runtime metadata')
        total = 0
        names = set()
        for name, item in runtime['members'].items():
            if (not isinstance(name, str) or not name.startswith('Scout-Worker/') or '\\' in name
                    or ':' in name or '\x00' in name or name.casefold() in names
                    or any(part in ('', '.', '..') for part in name.split('/'))
                    or set(item) != {'size', 'sha256', 'mode'} or type(item['size']) is not int or item['size'] < 0
                    or not re.fullmatch('[a-f0-9]{64}', item['sha256']) or type(item['mode']) is not int
                    or item['mode'] not in (0o644, 0o755)):
                raise ValueError('Invalid processing runtime member')
            names.add(name.casefold())
            total += item['size']
        if runtime['uncompressed_size'] != total or not 0 < total <= 24 * 1024**3:
            raise ValueError('Invalid processing runtime size')
        for index, part in enumerate(runtime['parts'], 1):
            name = f'Scout-Runtime-{version}-{engine_id}.tar.gz.part{index:03d}'
            if (set(part) != {'name', 'size', 'sha256'} or part['name'] != name
                    or type(part['size']) is not int or not 0 < part['size'] <= 1024**3
                    or not re.fullmatch('[a-f0-9]{64}', part['sha256'])):
                raise ValueError('Invalid processing runtime part')
            path = directory / name
            if (path.is_symlink() or not path.is_file() or path.stat().st_size != part['size']
                    or sha256(path) != part['sha256']):
                raise ValueError(f'Processing runtime part checksum mismatch: {name}')
            destination = output / name
            if destination.resolve() != path.resolve():
                shutil.copy2(path, destination)
        runtimes[engine_id] = runtime
    catalog = output / 'runtime-catalog.json'
    serialized = json.dumps(dict(schema=1, application_version=version, runtimes=runtimes), indent=2) + '\n'
    if len(serialized.encode('utf-8')) > 8 * 1024**2:
        raise ValueError('Processing runtime catalogue exceeds client size limit')
    catalog.write_text(serialized, encoding='utf-8')
    return catalog


def build() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version-only', action='store_true')
    parser.add_argument('--baseline-pack', type=Path, help='decision-only model-pack archive to verify and bundle (schema 3)')
    parser.add_argument('--baseline-sha256', help='expected SHA256 of --baseline-pack (required together)')
    parser.add_argument('--ffmpeg-binary', type=Path, help='explicit FFmpeg executable to stage and bundle with its dynamic dependencies')
    parser.add_argument('--work-dir', type=Path, help='override the platform build working directory')
    parser.add_argument('--output-dir', type=Path, help='override the installer output directory')
    parser.add_argument('--runtime-profile', choices=('bootstrap', 'reference', 'inference'), default='reference',
                        help='inference excludes training/reference frameworks; requires an installed inference model pack')
    parser.add_argument('--runtime-files', type=Path, help='directory containing verified native pip recipes (bootstrap only)')
    args = parser.parse_args()
    if (args.baseline_pack is None) != (args.baseline_sha256 is None):
        parser.error('--baseline-pack and --baseline-sha256 must be supplied together')
    version = project_version()
    if args.version_only:
        print(version)
        return
    if args.runtime_profile == 'bootstrap' and args.runtime_files is None:
        parser.error('--runtime-files is required for bootstrap installers')
    if args.runtime_profile != 'bootstrap' and args.runtime_files is not None:
        parser.error('--runtime-files requires the bootstrap profile')
    system = platform.system()
    arch = platform.machine().lower()
    signed = signing_configuration(system)
    if system not in {'Windows', 'Linux', 'Darwin'}:
        raise SystemExit(f'Unsupported platform: {system}')
    if system in {'Windows', 'Linux'} and arch not in {'x86_64', 'amd64'}:
        raise SystemExit('Windows and Debian installers currently target x86-64')
    suffix = '-inference' if args.runtime_profile == 'inference' else ''
    work = args.work_dir.resolve() if args.work_dir is not None else ROOT / ('build/installer' + suffix)
    output = args.output_dir.resolve() if args.output_dir is not None else ROOT / ('dist/installers' + suffix)
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    os.environ['SCOUT_STUDIO_BUILD_VERSION'] = version
    os.environ['SCOUT_RUNTIME_PROFILE'] = args.runtime_profile
    catalog = None
    if args.runtime_profile == 'bootstrap':
        catalog = prepare_processing_catalog(args.runtime_files.resolve(), output, version, system, arch)
    previous_catalog = os.environ.pop('SCOUT_PROCESSING_CATALOG', None)
    if catalog is not None:
        os.environ['SCOUT_PROCESSING_CATALOG'] = str(catalog)
    previous_baseline = os.environ.pop('SCOUT_BASELINE_DIR', None)
    previous_ffmpeg = os.environ.pop('SCOUT_FFMPEG_BINARY', None)
    try:
        with contextlib.ExitStack() as staging:
            if args.ffmpeg_binary is not None:
                ffmpeg_source = args.ffmpeg_binary.resolve()
                if not ffmpeg_source.is_file() or not os.access(ffmpeg_source, os.X_OK):
                    raise ValueError(f'FFmpeg must be a regular executable file: {ffmpeg_source}')
                temporary_media = staging.enter_context(tempfile.TemporaryDirectory(prefix='ffmpeg-', dir=work))
                ffmpeg = Path(temporary_media) / ('ffmpeg.exe' if system == 'Windows' else 'ffmpeg')
                shutil.copy2(ffmpeg_source, ffmpeg)
                os.environ['SCOUT_FFMPEG_BINARY'] = str(ffmpeg)
            if args.baseline_pack is not None:
                # Use the source helper even when this script is launched directly.
                sys.path.insert(0, str(ROOT))
                try:
                    from scout.model_defaults import prepare_installer_bundle
                finally:
                    sys.path.pop(0)
                temporary = staging.enter_context(tempfile.TemporaryDirectory(prefix='baseline-', dir=work))
                baseline = prepare_installer_bundle(args.baseline_pack.resolve(), args.baseline_sha256,
                                          Path(temporary) / 'bundle')
                os.environ['SCOUT_BASELINE_DIR'] = str(baseline)
            run(sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean',
                '--distpath', work / 'dist', '--workpath', work / 'pyinstaller',
                ROOT / 'packaging/scout-studio.spec')
    finally:
        os.environ.pop('SCOUT_PROCESSING_CATALOG', None)
        if previous_catalog is not None:
            os.environ['SCOUT_PROCESSING_CATALOG'] = previous_catalog
        os.environ.pop('SCOUT_BASELINE_DIR', None)
        if previous_baseline is not None:
            os.environ['SCOUT_BASELINE_DIR'] = previous_baseline
        os.environ.pop('SCOUT_FFMPEG_BINARY', None)
        if previous_ffmpeg is not None:
            os.environ['SCOUT_FFMPEG_BINARY'] = previous_ffmpeg
    bundle = work / 'dist/Scout-Studio'
    if system == 'Windows':
        if signed:
            sign_windows(bundle / 'Scout-Studio.exe')
            sign_windows(bundle / 'Scout-Studio-CLI.exe')
        compiler = shutil.which('iscc') or str(Path(os.environ.get('ProgramFiles(x86)', 'C:/Program Files (x86)')) / 'Inno Setup 6/ISCC.exe')
        name = f'Scout-Studio-{version}-windows-x86_64'
        signing_args = []
        if signed:
            command = ('signtool sign /fd SHA256 /sha1 ' + os.environ['SCOUT_WINDOWS_CERT_SHA1']
                       + ' /tr http://timestamp.digicert.com /td SHA256 $f')
            signing_args = ['/DSignWindows=1', '/Sscoutsign=' + command]
        run(compiler, *signing_args, f'/DAppVersion={version}', f'/DOutputDir={output}',
            f'/DOutputName={name}', f'/DRepoRoot={ROOT}', f'/DBundleDir={bundle}',
            ROOT / 'packaging/windows.iss')
        installer = output / f'{name}.exe'
        if signed:
            run('signtool', 'verify', '/pa', '/all', installer)
    elif system == 'Linux':
        stage = work / 'deb'
        if stage.exists():
            shutil.rmtree(stage)
        app = stage / 'opt/Scout-Studio'
        shutil.copytree(bundle, app, symlinks=True)
        shutil.copyfile(ROOT / 'scripts/install-update.sh', app / 'install-update')
        (app / 'install-update').chmod(0o755)
        control = stage / 'DEBIAN'
        control.mkdir()
        (control / 'control').write_text(
            f'Package: scout-studio\nVersion: {version}\nSection: video\nPriority: optional\n'
            'Architecture: amd64\nMaintainer: Scout Studio contributors\n'
            'Depends: libc6 (>= 2.35), libgl1, libegl1, libopengl0, libglib2.0-0, '
            'libxkbcommon0, libxcb-cursor0, libxcb-icccm4, libxcb-keysyms1, '
            'libxcb-shape0, libxcb-xinerama0, libxcb-xkb1, libxkbcommon-x11-0, '
            'libxcb-image0, libxcb-render-util0, libdbus-1-3, libfontconfig1, '
            'libasound2, libpulse0, libva-drm2\n'
            'Description: Native football video review and play detection\n', encoding='utf-8')
        launch = stage / 'usr/bin/Scout-Studio'
        launch.parent.mkdir(parents=True)
        launch.symlink_to('/opt/Scout-Studio/Scout-Studio')
        applications = stage / 'usr/share/applications'
        applications.mkdir(parents=True)
        (applications / 'scout-studio.desktop').write_text(
            '[Desktop Entry]\nType=Application\nName=Scout Studio\nExec=/opt/Scout-Studio/Scout-Studio\n'
            'Icon=scout-studio\nTerminal=false\nCategories=AudioVideo;Video;\n', encoding='utf-8')
        icons = stage / 'usr/share/icons/hicolor/scalable/apps'
        icons.mkdir(parents=True)
        shutil.copy2(ROOT / 'scout/desktop/scout.svg', icons / 'scout-studio.svg')
        installer = output / f'Scout-Studio-{version}-linux-x86_64.deb'
        run('dpkg-deb', '--root-owner-group', '--build', stage, installer)
    else:
        stage = work / 'dmg'
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir()
        if signed:
            app = work / 'dist/Scout Studio.app'
            run('codesign', '--verify', '--deep', '--strict', app)
            notarization_zip = work / 'notarization.zip'
            run('ditto', '-c', '-k', '--keepParent', app, notarization_zip)
            notarize(notarization_zip)
            run('xcrun', 'stapler', 'staple', app)
            run('xcrun', 'stapler', 'validate', app)
        # ditto preserves the symlinks and metadata of PyInstaller's .app bundle.
        run('ditto', work / 'dist/Scout Studio.app', stage / 'Scout Studio.app')
        (stage / 'Applications').symlink_to('/Applications')
        installer = output / f'Scout-Studio-{version}-macos-{arch}.dmg'
        create_dmg(stage, installer, work / 'dmg-logs')
        if signed:
            run('codesign', '--force', '--timestamp', '--sign', os.environ['SCOUT_MAC_SIGN_IDENTITY'], installer)
            notarize(installer)
            run('xcrun', 'stapler', 'staple', installer)
            run('xcrun', 'stapler', 'validate', installer)
            run('codesign', '--verify', '--strict', installer)
    if installer.stat().st_size >= 2 * 1024**3:
        raise ValueError('Installer exceeds the release asset size limit')
    digest = sha256(installer)
    (output / f'{installer.name}.sha256').write_text(f'{digest}  {installer.name}\n', encoding='utf-8')
    (output / 'build-info.json').write_text(json.dumps({'version': version, 'platform': system,
        'architecture': arch, 'installer': installer.name, 'runtime_profile': args.runtime_profile,
        **({'processing_catalog': 'runtime-catalog.json'} if args.runtime_profile == 'bootstrap' else {}),
        'signing': ('authenticode-verified' if system == 'Windows' else 'notarized-verified') if signed else 'not-configured'}, indent=2) + '\n', encoding='utf-8')
    shutil.copy2(ROOT / 'scripts/test-installer.py', output / 'test-installer.py')
    print(installer)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


if __name__ == '__main__':
    build()
