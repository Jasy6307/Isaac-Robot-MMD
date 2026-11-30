"""Compatibility of moved commands, archived parameters and source snapshots."""

import sys as _sys
from pathlib import Path as _Path
_source_dir = _Path(__file__).resolve().parents[1]
if str(_source_dir) not in _sys.path:
    _sys.path.insert(0, str(_source_dir))
from source_layout import PROJECT_ROOT, SOURCE_DIR, resolve_source

import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from textwrap import dedent
import unittest

import numpy as np

from source_bundle import copy_sources, source_files
from source_layout import SOURCE_DIR, config_path


class SourceLayoutTests(unittest.TestCase):
    def test_training_snapshot_finds_project_assets_from_logs(self):
        with tempfile.TemporaryDirectory() as folder:
            project=Path(folder)/'project'
            (project/'source/pmx_prototype').mkdir(parents=True)
            (project/'run_isaac61.bat').touch()
            snapshot=project/'logs/model'
            copy_sources(snapshot,['build_anon_v4.py'])
            probe=snapshot/'probe.py'
            probe.write_text("from pathlib import Path\nimport source_layout\nassert source_layout.PROJECT_ROOT == Path(__file__).resolve().parents[2]\n",encoding='utf-8')
            self.run_command(probe,[],snapshot)

    def run_command(self, script, arguments, cwd):
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        result = subprocess.run(
            [sys.executable, str(script), *map(str, arguments)],
            cwd=cwd, env=environment, text=True, capture_output=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_legacy_import_keeps_function_globals_and_project_root(self):
        canonical = importlib.import_module('source.pmx_prototype.diagnostics.audit_anon_gait')
        legacy = importlib.import_module('audit_anon_gait')
        self.assertIs(legacy, canonical)
        self.assertIs(importlib.import_module('diagnostics.audit_anon_gait'), canonical)
        self.assertIs(importlib.import_module('source.pmx_prototype.audit_anon_gait'), canonical)
        self.assertIs(legacy.audit.__globals__, vars(legacy))
        self.assertEqual(legacy.ROOT, SOURCE_DIR.parents[1])
        campaign = importlib.import_module('source.pmx_prototype.training.push_pipeline.campaign')
        self.assertIs(importlib.import_module('source.pmx_prototype.push_pipeline.campaign'), campaign)
        self.assertIs(importlib.import_module('training.push_pipeline.campaign'), campaign)

    def test_snapshot_includes_imported_submodule(self):
        files = source_files(['train_anon_push_recovery.py'])
        self.assertIn('training/push_pipeline/campaign.py', files)

    def test_pmx_cli_help_and_list_work_without_pythonpath(self):
        script = SOURCE_DIR / 'pmx.py'
        with tempfile.TemporaryDirectory() as folder:
            listing = self.run_command(script, ['list'], folder).stdout
            self.assertIn('measure_gait_slip', listing)
            self.assertNotIn('anon_crowd_worker', listing)
            self.assertNotIn('collect_unified_teachers', listing)
            self.assertNotIn('distill_unified_actor', listing)
            self.assertNotIn('package_unified_walk_run', listing)
            for arguments, expected in (
                (['experiments', 'list'], 'run_split_scratch'),
                (['diagnostics', 'locomotion', '--help'], 'response'),
            ):
                with self.subTest(arguments=arguments):
                    self.assertIn(expected, self.run_command(script, arguments, folder).stdout)
            legacy = self.run_command('-m', ['source.pmx_prototype.preview_mutsumi', '--help'], PROJECT_ROOT)
            self.assertIn('--list-dances', legacy.stdout)

    def test_direct_and_unified_commands_compute_identical_slip(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            poses = np.zeros((1000, 1, 2, 7))
            poses[..., 6] = 1.
            poses[:, 0, :, 0] = np.arange(1000)[:, None] * .01 / 30
            trace = folder / 'trace.npz'
            motion = folder / 'motion.npz'
            np.savez(trace, poses=poses, dt=1/30,
                     link_names=['left_ankle_roll', 'right_ankle_roll'])
            np.savez(motion, foot_corners=np.zeros((2, 4, 3)))
            results = []
            for script, prefix in ((resolve_source('measure_gait_slip.py'), []),
                                   (SOURCE_DIR / 'pmx.py', ['diagnostics', 'measure_gait_slip'])):
                output = folder / f'report_{len(results)}.json'
                self.run_command(script,
                                 [*prefix, '--baseline', trace, '--candidate', trace,
                                  '--motion', motion, '--output', output], folder)
                results.append(json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(*results)
            self.assertAlmostEqual(results[0]['candidate']['geometric_ground_slip_mean_m_s'], .01)

    def test_snapshot_runs_without_original_source_on_pythonpath(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            files = copy_sources(folder, ['train_anon_locomotion.py', 'train_anon_lab.py',
                                         'build_anon_v3.py', 'build_anon_v4.py',
                                         'measure_gait_slip.py', 'anon_v5_config.json',
                                         'preview_mutsumi.py', 'compare_locomotion_video.py'])
            for required in ('training/reference_asset_builder.py', 'runtime/physical_character.py',
                             'training/build_anon_v4.py', 'training/anon_lab_direct_env.py',
                             'diagnostics/measure_gait_slip.py',
                             'archive/configs/anon_v5_config.json',
                             'configs/training/v5/anon_v5_config.json',
                             'configs/physics/secondary_default.json', 'ffmpeg_path.py'):
                self.assertIn(required, files)
            probe = folder / 'probe.py'
            probe.write_text(dedent('''\
                from importlib import import_module
                import runpy
                import sys
                from pathlib import Path

                bundle = Path(__file__).resolve().parent
                if len(sys.argv) > 1:
                    script = bundle / sys.argv[1]
                    sys.path[0] = str(script.parent)
                    sys.argv = [str(script), *sys.argv[2:]]
                    try:
                        runpy.run_path(str(script), run_name='__main__')
                    except SystemExit as error:
                        assert error.code in (0, None), error
                else:
                    import source_layout
                    import source.pmx_prototype.source_layout
                    assert source.pmx_prototype.source_layout is source_layout
                    import build_anon_v4
                    from source.pmx_prototype.training import build_anon_v4 as canonical
                    assert build_anon_v4 is canonical
                    assert Path(canonical.__file__).parent == bundle / 'training'
                    assert callable(canonical.ensure_asset)

                package = 'source.pmx_prototype'
                assert list(import_module(package).__path__) == [str(bundle)]
                for name in tuple(sys.modules):
                    assert name.split('.')[0] not in ('omni', 'pxr', 'isaacsim', 'isaaclab'), name
                    if name.startswith(package + '.') or name == 'source_layout':
                        file = getattr(sys.modules[name], '__file__', None)
                        assert file is None or Path(file).is_relative_to(bundle), (name, file)
                '''), encoding='utf-8')
            self.run_command('-S', [probe], folder)
            for script in ('train_anon_locomotion.py', 'diagnostics/measure_gait_slip.py',
                           'tools/preview_mutsumi.py', 'tools/compare_locomotion_video.py'):
                with self.subTest(script=script):
                    self.assertIn('usage:', self.run_command(probe, [script, '--help'], folder).stdout)

    def test_config_paths_preserve_custom_files_and_old_project_aliases(self):
        expected = resolve_source('secondary_default.json')
        self.assertTrue(expected.is_file())
        self.assertEqual(config_path(SOURCE_DIR / 'secondary_default.json'), expected)
        self.assertEqual(config_path('source/pmx_prototype/secondary_default.json'), expected)
        with tempfile.TemporaryDirectory() as folder:
            custom = Path(folder) / 'secondary_default.json'
            custom.write_text('{"custom": true}', encoding='utf-8')
            self.assertEqual(config_path(custom), custom)
            missing = Path(folder) / 'missing' / 'secondary_default.json'
            self.assertEqual(config_path(missing), missing)

    def test_archived_and_compatibility_config_bytes_match(self):
        catalog = json.loads((SOURCE_DIR / 'archive/catalog.json').read_text(encoding='utf-8'))
        for item in catalog['configs']:
            with self.subTest(config=item['legacy_path']):
                original = (SOURCE_DIR / item['source_path']).read_bytes()
                archived = (SOURCE_DIR / item['archive_path']).read_bytes()
                self.assertEqual(original, archived)
                self.assertEqual(hashlib.sha256(archived).hexdigest(), item['sha256'])


if __name__ == '__main__':
    unittest.main()
