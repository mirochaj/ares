"""Download ARES datasets using Jordan Mirocha's original catalog."""
import argparse
import hashlib
import json
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

from . import data_root
from .manifest import CATALOG, STANDARD, STANDARD_FILES


def items(dataset, standard=False):
    base, *files, _ = CATALOG[dataset]
    for f in files:
        if standard and f not in STANDARD_FILES and Path(urlsplit(f).path).name not in STANDARD_FILES:
            continue
        url = f if f.startswith('https://') else base if 'dropbox' in base else base.rstrip('/') + '/' + f
        name = Path(urlsplit(f).path).name if f.startswith('https://') else f.split('/')[-1]
        if name.startswith('product-action?'):
            name = name.split('=', 1)[1]
        yield url, name


def safe_target(root, name):
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Unsafe archive path: {name}')
    return path


def unpack(archive, root):
    root.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                safe_target(root, m.filename)
                if stat.S_ISLNK(m.external_attr >> 16):
                    raise ValueError('Archive contains a symbolic link')
            z.extractall(root)
    else:
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                safe_target(root, m.name)
                if not (m.isfile() or m.isdir()):
                    raise ValueError(f'Unsupported archive member: {m.name}')
            t.extractall(root, filter='data')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def copy_new(source, dest):
    # Publish a complete file atomically without replacing existing data.
    import os
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            with source.open('rb') as src:
                shutil.copyfileobj(src, out)
            out.close()
            os.link(temporary, dest)
        finally:
            temporary.unlink(missing_ok=True)


def merge(source, target, preserve_bundled=None):
    """Copy only absent files; never replace existing user data."""
    records = {}
    preserve_bundled = preserve_bundled or {}
    for p in sorted(source.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(source)
        dest = safe_target(target, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if not dest.is_file() or digest(dest) != digest(p):
                bundled = preserve_bundled.get(rel.as_posix())
                if (bundled is not None and bundled.is_file() and dest.is_file()
                        and digest(dest) == digest(bundled)):
                    print(f'Preserving bundled configuration: {dest}')
                    continue
                raise FileExistsError(f'Existing file differs: {dest}; choose a separate data root')
        else:
            copy_new(p, dest)
        records[str(rel)] = digest(dest)
    return records


def receipt_path(root, dataset, name):
    return root / '.downloads' / dataset / (name + '.json')


def status(root, dataset, name, verify=False):
    receipt = receipt_path(root, dataset, name)
    if not receipt.is_file():
        return False
    try:
        files = json.loads(receipt.read_text())['files']
        for rel, checksum in files.items():
            p = safe_target(root / 'input' / dataset, rel)
            if not p.is_file() or (verify and digest(p) != checksum):
                return False
        return bool(files)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def fetch(url, path):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={'User-Agent': 'ARES-data/1.0'}), timeout=60) as src, path.open('wb') as dst:
                if 'text/html' in src.headers.get('Content-Type', '').lower():
                    raise ValueError('Server returned HTML instead of scientific data')
                shutil.copyfileobj(src, dst, 1024 * 1024)
            if path.stat().st_size == 0:
                raise ValueError('Empty download')
            return
        except (OSError, ValueError) as exc:
            if attempt == 2:
                raise
            print(f'Retrying: {exc}', file=sys.stderr)


def install(root, dataset, url, name):
    if status(root, dataset, name, verify=True):
        print(f'{dataset}/{name}: already verified')
        return
    print(f'Downloading {dataset}/{name}', flush=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        archive, extracted = tmp / name, tmp / 'extracted'
        extracted.mkdir()
        fetch(url, archive)
        if name.endswith(('.zip', '.tar.gz', '.tgz')):
            unpack(archive, extracted)
            if dataset == 'planck':
                for nested in list(extracted.rglob('*')):
                    if nested.is_file() and tarfile.is_tarfile(nested):
                        unpack(nested, extracted)
                # ARES expects planck/base/... regardless of wrapper directories.
                for base in list(extracted.rglob('base')):
                    if base.is_dir() and base.parent != extracted:
                        shutil.copytree(base, extracted / 'base', dirs_exist_ok=True)
                if name.startswith('COM_CosmoParams_base-plikHM-TTTEEE-lowl-lowE') and not (extracted / 'base/plikHM_TTTEEE_lowl_lowE/base_plikHM_TTTEEE_lowl_lowE.minimum').is_file():
                    raise ValueError('Expected Planck best-fit file not found in archive')
        else:
            shutil.copy2(archive, extracted / name)
        if dataset == 'secondary_electrons':
            script = Path(__file__).parent / 'resources/input/secondary_electrons/read_FJS10.py'
            subprocess.run([sys.executable, str(script)], cwd=extracted, check=True)
        # Planck archives also ship a configuration script that ARES bundles.
        # Keep the exact bundled copy; never exempt modified user files or tables.
        preserve = {}
        if dataset == 'planck':
            rel = 'config/settings_planck_Dec17.py'
            preserve[rel] = Path(__file__).parent / 'resources/input/planck' / rel
        records = merge(extracted, root / 'input' / dataset, preserve)
        if not records:
            raise ValueError('No files extracted')
        receipt = receipt_path(root, dataset, name)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        temp = receipt.with_suffix('.tmp')
        temp.write_text(json.dumps({'url': url, 'files': records}, indent=2))
        temp.replace(receipt)


def seed_resources(root):
    source = Path(__file__).parent / 'resources/input'
    for p in source.rglob('*'):
        if p.is_file():
            dest = safe_target(root / 'input', p.relative_to(source))
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                copy_new(p, dest)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Download ARES scientific data. Defaults to the original minimal/test dataset profile.')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--all', action='store_true', help='all original datasets')
    selection.add_argument('--only', nargs='+', choices=list(CATALOG), help='selected datasets (all their files)')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--list', action='store_true', help='list datasets')
    action.add_argument('--status', action='store_true', help='show receipt-based installation status')
    action.add_argument('--verify', action='store_true', help='verify installed file hashes')
    parser.add_argument('--path', type=Path, help='data root containing input/')
    args = parser.parse_args(argv)
    root = args.path.expanduser().resolve() if args.path else data_root()
    print(f'ARES data root: {root}')
    if args.list:
        for d in CATALOG:
            print(f'{d:24s}' + (' standard profile' if d in STANDARD else ''))
        return 0
    selected = list(CATALOG) if args.all else args.only or STANDARD
    standard = not args.all and not args.only
    if args.status or args.verify:
        ok = True
        for d in selected:
            for _, name in items(d, standard):
                present = status(root, d, name, args.verify)
                print(f'{d}/{name}: '+ ('verified' if args.verify and present else 'recorded' if present else 'missing or unverified'))
                ok &= present
        return 0 if ok else 1
    root.mkdir(parents=True, exist_ok=True)
    seed_resources(root)
    failures = []
    for d in selected:
        for url, name in items(d, standard):
            try:
                install(root, d, url, name)
            except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
                failures.append(f'{d}/{name}: {exc}')
                print(f'FAILED: {failures[-1]}', file=sys.stderr)
    if args.path and root != data_root():
        print(f'For simulations, set the ARES environment variable to {root}')
    if failures:
        print(f'{len(failures)} download(s) failed. Rerun to retry.', file=sys.stderr)
        return 1
    print('Selected downloads completed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
