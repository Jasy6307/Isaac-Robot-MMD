"""Test hard acceptance and isolated retries without launching Isaac Lab."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.push_pipeline import campaign as pipeline
from training.push_pipeline.campaign import Campaign, guard
from training.ppo_defaults import DEFAULT_MINI_BATCHES, DEFAULT_TRAIN_ENVS, DEFAULT_ROLLOUT_STEPS, default_mini_batches


class PushPipelineTests(unittest.TestCase):
    def test_training_defaults_and_saved_environment_count(self):
        self.assertEqual((DEFAULT_TRAIN_ENVS, DEFAULT_ROLLOUT_STEPS, DEFAULT_MINI_BATCHES), (24576, 24, 6))
        self.assertEqual(default_mini_batches(24576, 24, fallback=12), 6)
        self.assertEqual(default_mini_batches(8192, 48), 4)
        self.assertEqual(default_mini_batches(24576, 16), 4)
        self.assertEqual(pipeline.training_num_envs(None), 24576)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = Campaign(root, {'num_envs': 8192}, False)
            self.assertEqual(pipeline.training_num_envs(None, root), 8192)
            self.assertEqual(pipeline.training_num_envs(2048, root), 2048)
            self.assertEqual(legacy.rollout_steps, 48)
            self.assertEqual(pipeline.rollout_signature(root), {})
            current = Campaign(root, {'num_envs': 24576, **pipeline.rollout_signature()}, False)
            self.assertEqual(current.rollout_steps, 24)
            self.assertEqual(pipeline.rollout_signature(root), {'rollout_steps': 24})

    def test_48_step_campaign_migrates_with_its_original_rollout(self):
        change = pipeline.read(pipeline.WORKERS/'resume_source_migration.json')['rollout_24']
        for names, settings in (
            (('train_anon_push_full.py', 'training/push_pipeline/campaign.py'), {'num_envs': 24576}),
            (('train_anon_standing_amp.py',), {'plan': {'num_envs': 24576}}),
        ):
            with self.subTest(entry=names[0]), tempfile.TemporaryDirectory() as directory:
                paths = ('train_anon_locomotion.py', 'training/ppo_defaults.py', *names)
                before, after = ({str((pipeline.SOURCE/path).resolve()): change[key][path]
                                  for path in paths} | settings for key in ('before', 'after'))
                root = Path(directory)
                Campaign(root, before, False)
                self.assertEqual(Campaign(root, after, True).rollout_steps, 48)
                self.assertFalse(pipeline.matches_source_migration(before, after | {'rollout_steps': 24}))
                self.assertFalse(pipeline.matches_source_migration(before, after | {'recipe': 'changed'}))

    def test_training_defaults_resume_migrates_only_matching_legacy_batches(self):
        change = pipeline.read(pipeline.WORKERS/'resume_source_migration.json')['training_defaults']
        for names, settings in (
            (('train_anon_push_full.py', 'training/push_pipeline/campaign.py'), {'num_envs': 8192}),
            (('train_anon_standing_amp.py',), {'plan': {'num_envs': 8192}}),
        ):
            with self.subTest(entry=names[0]):
                signed = ('train_anon_locomotion.py', *names)
                before = {str((pipeline.SOURCE/path).resolve()): change['before'][path] for path in signed}
                after = {str((pipeline.SOURCE/path).resolve()): change['after'][path]
                         for path in (*signed, 'training/ppo_defaults.py')}
                self.assertTrue(pipeline.matches_source_migration(before | settings, after | settings))
                self.assertFalse(pipeline.matches_source_migration(before | settings,
                                                                   after | {'num_envs': 24576}))
                self.assertFalse(pipeline.matches_source_migration(before | {'num_envs': 24576},
                                                                   after | {'num_envs': 24576}))
                path = str(pipeline.SOURCE/'train_anon_locomotion.py')
                self.assertFalse(pipeline.matches_source_migration(before | settings | {path: 'changed'},
                                                                   after | settings))

    def test_all_hard_gates_are_required(self):
        medium = dict(total=896, recovered=833)
        clean = dict(passed=True, segments=38, falls=0)
        self.assertTrue(guard(medium, clean))
        for result in (dict(medium, recovered=832), dict(medium, total=895)):
            self.assertFalse(guard(result, clean))
        for result in (dict(clean, passed=False), dict(clean, segments=37), dict(clean, falls=1)):
            self.assertFalse(guard(medium, result))

    def test_resume_reuses_completed_stages_and_keeps_failed_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            signature = {'num_envs': 2048}
            campaign = Campaign(root, signature, False)
            complete = campaign.stage('complete', lambda work: (work/'kept').touch())

            def fail(work):
                (work/'partial').touch()
                raise RuntimeError('interrupted')

            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                campaign.stage('interrupted', fail)
            resumed = Campaign(root, signature, True)
            self.assertEqual(resumed.stage('complete', lambda work: self.fail('ran twice')), complete)
            second = resumed.stage('interrupted', lambda work: (work/'done').touch())
            self.assertEqual(second.name, 'attempt_02')
            self.assertTrue((second.parent/'attempt_01/partial').is_file())
            with self.assertRaises(ValueError):
                Campaign(root, {'num_envs': 96}, True)

    def test_resume_migrates_only_the_exact_source_cleanup(self):
        migration = pipeline.read(pipeline.WORKERS/'resume_source_migration.json')
        common = {'num_envs': 8192, 'course': 'mixed4', 'reference_hash': 'unchanged'}
        before = common | {str((pipeline.SOURCE / path).resolve()): value
                           for path, value in migration['before'].items()}
        after = common | {str((pipeline.SOURCE / path).resolve()): value
                          for path, value in migration['after'].items()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = Campaign(root, before, False)
            complete = original.stage('complete', lambda work: (work/'kept').touch())
            changed_source = {str(Path(pipeline.__file__).resolve()): 'changed'}
            for signature in (after | {'num_envs': 2048}, after | {'reference_hash': 'changed'},
                              after | changed_source):
                with self.assertRaises(ValueError):
                    Campaign(root, signature, True)
            self.assertEqual(pipeline.read(original.journal)['inputs_sha256'], before)
            resumed = Campaign(root, after, True)
            self.assertEqual(resumed.stage('complete', lambda work: self.fail('ran twice')), complete)
            self.assertEqual(pipeline.read(resumed.journal)['inputs_sha256'], after)

    def test_resume_accepts_pmx_rename_with_the_same_model_bytes(self):
        migration = pipeline.read(pipeline.WORKERS/'resume_source_migration.json')
        rename = migration['anon_media_rename']
        before = {str((pipeline.SOURCE / path).resolve()): value for path, value in rename['before'].items()}
        after = {str((pipeline.SOURCE / path).resolve()): value for path, value in rename['after'].items()}
        old_pmx = str(pipeline.ROOT / rename['old_pmx'])
        new_pmx = str((pipeline.ROOT / rename['new_pmx']).resolve())
        recorded = before | {old_pmx: 'model-hash', 'record_video': True}
        current = after | {new_pmx: 'model-hash', 'record_video': True}

        self.assertTrue(pipeline.matches_source_migration(recorded, current))
        self.assertTrue(pipeline.matches_source_migration(before, after))
        self.assertFalse(pipeline.matches_source_migration(recorded, current | {new_pmx: 'changed'}))
        self.assertFalse(pipeline.matches_source_migration(recorded, current | {'record_video': False}))

        cleanup_before = {str((pipeline.SOURCE / path).resolve()): value
                          for path, value in migration['before'].items()}
        cleanup_after = {str((pipeline.SOURCE / path).resolve()): value
                         for path, value in migration['after'].items()}
        original = {path: sha for path, sha in recorded.items() if path not in cleanup_after} | cleanup_before
        self.assertTrue(pipeline.matches_source_migration(original, cleanup_after | current))

    def test_resume_standalone_course_accepts_only_equivalent_mixed4_runs(self):
        migration = pipeline.read(pipeline.WORKERS/'resume_source_migration.json')['mixed4_standalone']
        common = {'course': 'mixed4', 'num_envs': 8192, 'baseline_hash': 'unchanged'}
        before = common | {'prefix_num_envs': 8192} | {
            str((pipeline.SOURCE/path).resolve()): digest for path, digest in migration['before'].items()
        }
        after = common | {
            str((pipeline.SOURCE/path).resolve()): digest for path, digest in migration['after'].items()
        }
        self.assertTrue(pipeline.matches_source_migration(before, after))
        for changed in ({'prefix_num_envs': 2048}, {'course': 'replay'}, {'baseline_hash': 'changed'}):
            self.assertFalse(pipeline.matches_source_migration(before | changed, after))


if __name__ == '__main__':
    unittest.main()
