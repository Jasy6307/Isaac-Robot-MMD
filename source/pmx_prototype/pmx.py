"""Compatibility entry point for PMX tool commands."""
from pathlib import Path
import runpy
import sys

from source_layout import MODULE_LOCATIONS, PROJECT_ROOT, SOURCE_DIR

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from sim_main import PMX, TOOL_GROUPS, WORKFLOWS, main as dispatch, registered_tools


def public_commands():
    commands = {
        entry.stem: (entry.relative_to(PMX).as_posix(), ['--mode', mode])
        for mode, (entry, _) in WORKFLOWS.items()
        if entry.is_relative_to(PMX) and mode != 'pmx-experiments'
    }
    for mode in TOOL_GROUPS:
        if mode.startswith('pmx-'):
            for name, entry in registered_tools(mode).items():
                commands[name] = (entry.relative_to(PMX).as_posix(), ['--mode', mode, name])
    return commands


def legacy_entry(name):
    """Resolve a directly named legacy tool outside the public list."""
    if name in ('pmx', '__init__', 'workspace'):
        return None
    filename = name + '.py'
    candidates = {path for path in MODULE_LOCATIONS.values() if Path(path).name == filename}
    candidates.add(filename)
    candidates.update(f'{category}/{filename}' for category in ('training', 'diagnostics', 'tools'))
    for relative in sorted(candidates, reverse=True):
        path = SOURCE_DIR / relative
        if relative.startswith(('tests/', 'runtime/')) or not path.is_file():
            continue
        if relative.startswith(('archive/experiments/', 'diagnostics/', 'tools/', 'motion/build_')):
            return relative
        text = path.read_text(encoding='utf-8-sig')
        if 'ArgumentParser(' in text or "__main__" in text:
            return relative
    return None


def main():
    arguments = sys.argv[1:]
    if arguments and arguments[0] == 'experiments':
        from source.pmx_prototype.experiments.__main__ import main as experiments
        return experiments(arguments[1:])
    if arguments[:2] == ['diagnostics', 'locomotion']:
        from source.pmx_prototype.diagnostics.locomotion_tools import main as diagnostics
        return diagnostics(arguments[2:])
    available = public_commands()
    if not arguments or arguments[0] in ('list', '--list', '--help', '-h'):
        print('Usage: python source/pmx_prototype/pmx.py <tool> [arguments...]')
        print('       python source/pmx_prototype/pmx.py <category> <tool> [arguments...]\n')
        print('Grouped: experiments list | diagnostics locomotion --help\n')
        for name, (relative, _) in sorted(available.items()):
            print(f'{name:36} {relative}')
        return
    # Category prefixes are optional; validate them rather than silently ignoring typos.
    if arguments[0] in ('motion', 'training', 'diagnostics', 'tools', 'archive'):
        category = arguments.pop(0)
    else:
        category = None
    if not arguments:
        raise SystemExit('Missing tool name; use pmx.py list')
    name = Path(arguments.pop(0)).stem
    relative, selector = available[name] if name in available else (legacy_entry(name), None)
    if relative is None:
        raise SystemExit(f'Unknown tool: {name}; use pmx.py list')
    if category and not relative.startswith(category + '/'):
        raise SystemExit(f'{name} belongs to {relative}, not {category}')
    if selector is not None:
        return dispatch([*selector, *arguments])
    path = SOURCE_DIR / relative
    sys.argv = [str(path), *arguments]
    runpy.run_path(str(path), run_name='__main__')


if __name__ == '__main__':
    raise SystemExit(main())
