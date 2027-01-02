"""Select libc++ compile checks for each supported C++ mode."""

import argparse
import re
from pathlib import Path

try:
    import yaml
except ImportError as exc:
    raise SystemExit("Install PyYAML for the regression Python interpreter") from exc

STANDARDS = (11, 14, 17, 20, 23, 26)


def language_modes(source):
    """Apply the language directives used in the pinned libc++ test/std tree."""
    modes = set(STANDARDS)
    for action, expression in re.findall(r'^//\s*(UNSUPPORTED|REQUIRES):\s*([^\n]+)', source, re.M):
        versions = {int(v) for v in re.findall(r'\bc\+\+(\d+)', expression)}
        if not versions:
            continue
        if action == 'UNSUPPORTED':
            modes -= versions
        elif expression.startswith('std-at-least-'):
            modes = {v for v in modes if v >= min(versions)}
        else:
            modes &= versions
    return sorted(modes)


def discover(root):
    """Return each upstream positive and negative test with its language modes."""
    for path in sorted(root.rglob('*.cpp')):
        if path.name.endswith(('.pass.cpp', '.fail.cpp')):
            modes = language_modes(path.read_text(encoding='utf-8'))
            yield path.relative_to(root).as_posix(), modes


def exclusions(manifest, tests):
    """Reject stale paths and modes instead of silently losing coverage."""
    skipped = set()
    for entry in manifest:
        unknown = set(entry) - {'reason', 'tests', 'standards'}
        if unknown or not entry.get('reason') or not entry.get('tests'):
            raise ValueError(f'Invalid exclusion: {entry}')
        for name in entry['tests']:
            if name not in tests:
                raise ValueError(f'Unknown libc++ test: {name}')
            modes = entry.get('standards', tests[name])
            if not modes or not set(modes).issubset(tests[name]):
                raise ValueError(f'Invalid excluded standards for {name}: {modes}')
            for mode in modes:
                if (name, mode) in skipped:
                    raise ValueError(f'Duplicate exclusion: {name} C++{mode:02}')
                skipped.add((name, mode))
    return skipped


def main():
    """Emit one CTest registration per eligible file and standard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--exclude', type=Path)
    parser.add_argument('--standards', type=int, nargs='+', choices=STANDARDS, default=STANDARDS)
    args = parser.parse_args()
    tests = dict(discover(args.root))
    skipped = set()
    if args.exclude:
        with args.exclude.open(encoding='utf-8') as stream:
            skipped = exclusions(yaml.safe_load(stream) or [], tests)
    for name, modes in tests.items():
        for mode in modes:
            if mode in args.standards and (name, mode) not in skipped:
                print(f'{mode:02}/{name}')


if __name__ == '__main__':
    main()
