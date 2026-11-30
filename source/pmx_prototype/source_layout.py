"""Project paths, categorized imports and source-name compatibility."""
import importlib
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import spec_from_file_location, spec_from_loader
import json
from pathlib import Path
import sys

SOURCE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = next(
    (parent for parent in (SOURCE_DIR, *SOURCE_DIR.parents)
     if (parent / 'run_isaac61.bat').is_file() and (parent / 'source/pmx_prototype').is_dir()),
    SOURCE_DIR.parents[1],
)
MODULE_LOCATIONS = json.loads((SOURCE_DIR / 'module_locations.json').read_text(encoding='utf-8'))
MODULE_DIRS = ('runtime', 'training', 'motion', 'diagnostics', 'tools')
PACKAGE = 'source.pmx_prototype'


class _LegacyLoader(SourceFileLoader):
    def __init__(self, name, path, target):
        super().__init__(name, str(path))
        self.target = target

    def create_module(self, spec):
        return importlib.import_module(self.target)

    def exec_module(self, module):
        # The canonical module has already been executed by its own loader.
        pass


class _PmxImports(MetaPathFinder):
    def __init__(self):
        self.flat = {}
        for folder in (SOURCE_DIR, *(SOURCE_DIR / name for name in MODULE_DIRS)):
            for path in folder.glob('*.py'):
                if path.stem not in ('__init__', '__main__'):
                    self.flat.setdefault(path.stem, '.'.join(path.relative_to(SOURCE_DIR).with_suffix('').parts))
            if folder != SOURCE_DIR:
                for path in folder.glob('*/'):
                    if path.is_dir() and not path.name.startswith('__') and any(path.glob('*.py')):
                        self.flat.setdefault(path.name, f'{folder.name}.{path.name}')

    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'source' and PathFinder.find_spec(fullname, path) is None:
            # Independent releases keep PMX files alongside this bootstrap.
            return spec_from_loader(fullname, None, is_package=True)
        if fullname == PACKAGE:
            return spec_from_file_location(fullname, SOURCE_DIR / '__init__.py',
                                           submodule_search_locations=[str(SOURCE_DIR)])
        if __name__ == 'source_layout' and fullname == PACKAGE + '.source_layout':
            file = SOURCE_DIR / 'source_layout.py'
            return spec_from_file_location(fullname, file, loader=_LegacyLoader(fullname, file, __name__))

        prefix = PACKAGE + '.'
        short = fullname.removeprefix(prefix)
        first, separator, tail = short.partition('.')
        relative = self.flat.get(first)
        if short == fullname and first in (*MODULE_DIRS, 'experiments'):
            relative = first
        if relative is None or (short != fullname and relative == first):
            return None

        relative += separator + tail
        local = SOURCE_DIR.joinpath(*relative.split('.'))
        is_package = local.is_dir()
        if not is_package and not local.with_suffix('.py').is_file():
            return None
        # An unrelated module already available on the search path still wins.
        spec = PathFinder.find_spec(fullname, path)
        if spec is not None:
            locations = [spec.origin] if spec.origin else spec.submodule_search_locations or []
            if not any(Path(location).resolve().is_relative_to(SOURCE_DIR) for location in locations):
                return None
        file = local / '__init__.py' if is_package else local.with_suffix('.py')
        return spec_from_file_location(fullname, file, loader=_LegacyLoader(fullname, file, prefix + relative),
                                       submodule_search_locations=[str(local)] if is_package else None)


def resolve_source(name):
    """Resolve an old flat source name or a canonical category-relative path."""
    return SOURCE_DIR / MODULE_LOCATIONS.get(str(name), str(name))


def config_path(value):
    """Resolve retired flat project config paths while preserving custom files."""
    path = Path(value)
    if path.is_file():
        return path
    absolute = path if path.is_absolute() else PROJECT_ROOT / path
    try:
        relative = absolute.relative_to(SOURCE_DIR).as_posix()
    except ValueError:
        return path
    target = resolve_source(relative)
    return target if target.is_file() else path


# Direct scripts and old snapshots import the layout by its original bare name.
# Package imports and subprocess entry points share this single registry.
sys.modules.setdefault('source_layout', sys.modules[__name__])
if (__name__ == 'source_layout' and (PROJECT_ROOT / 'source' / '__init__.py').is_file()
        and str(PROJECT_ROOT) not in sys.path):
    sys.path.insert(0, str(PROJECT_ROOT))
sys.meta_path.insert(0, _PmxImports())
