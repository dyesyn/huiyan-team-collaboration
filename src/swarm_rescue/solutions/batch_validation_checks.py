"""Checks for batch orchestration; no simulation or graphics imports."""
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from swarm_rescue.solutions import batch_validation as batch


class BatchChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A fresh clone has no ignored result directory yet.
        (batch.ROOT / 'local_artifacts').mkdir(exist_ok=True)

    def test_launcher_maps_and_aliases(self):
        self.assertEqual(batch.select_maps(['all']), [
            'Map01', 'Map02', 'Map03', 'Map04', 'Map05', 'Map06',
            'Map07', 'Map07t4', 'Map08', 'Map09'])
        self.assertEqual(batch.select_maps(['map_07t4.py', 'map01']), ['Map07t4', 'Map01'])
        for names in (['Map99'], ['all', 'Map01'], ['Map01', 'map_01']):
            with self.assertRaises(ValueError):
                batch.select_maps(names)

    def test_entry_paths(self):
        expected = ('swarm_rescue.solutions.free_site_task_drone', 'FreeSiteTaskDrone')
        for value in ('free_site_task_drone.py:FreeSiteTaskDrone',
                      'src/swarm_rescue/solutions/free_site_task_drone.py:FreeSiteTaskDrone',
                      'swarm_rescue.solutions.free_site_task_drone:FreeSiteTaskDrone'):
            self.assertEqual(batch.solution_spec(value), expected)
        for value in ('/tmp/foreign.py', '../../launcher.py', 'my_drone_eval.py:', 'missing_drone'):
            with self.assertRaises(ValueError):
                batch.solution_spec(value)

    def test_output_protection_including_symlinks(self):
        for path in (batch.ROOT, batch.ROOT / 'local_artifacts', '/tmp/out',
                     batch.ROOT / 'swarm-eod-main/local_artifacts/new'):
            with self.assertRaises(ValueError):
                batch.output_path(path)
        with tempfile.TemporaryDirectory(dir=batch.ROOT / 'local_artifacts') as temp:
            link = Path(temp) / 'archive'
            link.symlink_to(batch.ROOT / 'swarm-eod-main', target_is_directory=True)
            with self.assertRaises(ValueError):
                batch.output_path(link / 'new')

    def test_failed_result_is_missing_not_zero(self):
        row = batch.summarize(None, 'Map01', 42, 'crash')
        self.assertIsNone(row['subtotal80'])
        self.assertEqual(row['status'], 'failed')
        self.assertEqual(row['difficulty'], 'pending')
        record = dict(valid=True, subtotal80=63.5, end_reasons=['normal'])
        self.assertEqual(batch.summarize(record, 'Map01', 42)['status'], 'ok')
        self.assertEqual(batch.summarize(record, 'Map01', 42, 'source changed')['status'], 'failed')

    def test_dry_run_no_files_and_no_engine_import(self):
        with tempfile.TemporaryDirectory(dir=batch.ROOT / 'local_artifacts') as temp:
            out = Path(temp) / 'new'
            with contextlib.redirect_stdout(io.StringIO()), patch.object(batch.importlib, 'import_module', side_effect=AssertionError):
                self.assertEqual(batch.main(['--dry-run', '--output', str(out)]), 0)
            self.assertFalse(out.exists())

    def run_fake_batch(self, wait_effect):
        """Real config/manifest/summary I/O, mocked child processes only."""
        with tempfile.TemporaryDirectory(dir=batch.ROOT / 'local_artifacts') as temp:
            out = Path(temp) / 'run'
            with patch.object(batch, 'source_hashes', return_value={'file': 'frozen'}), \
                    patch.object(batch.subprocess, 'Popen') as popen, \
                    contextlib.redirect_stdout(io.StringIO()):
                popen.return_value.wait.side_effect = wait_effect
                code = batch.main(['--maps', 'Map01', 'Map07t4', '--seed', '42', '--output', str(out)])
            rows = json.loads((out / 'summary.json').read_text())
            configs = [(out / f'{name}_s42/config.yml').read_text() for name in ('Map01', 'Map07t4')]
            commands = [call.args[0] for call in popen.call_args_list]
            self.assertEqual(len(commands), 2)
            for cmd in commands:
                self.assertEqual(cmd[cmd.index('--seed') + 1], '42')
                self.assertIn('--_run-one', cmd)
            for config in configs:
                self.assertIn('NO_COM_ZONE', config)
                self.assertIn('NO_GPS_ZONE', config)
                self.assertIn('number_drones: 5', config)
                self.assertIn('initial_bombs_per_drone: 2', config)
                self.assertIn('state_recording_enabled: false', config)
            with self.assertRaises(SystemExit) as error, contextlib.redirect_stderr(io.StringIO()):
                batch.main(['--output', str(out)])
            self.assertEqual(error.exception.code, 2)
            return code, rows

    def test_failed_child_continues_remaining_maps(self):
        code, rows = self.run_fake_batch([1, 0])
        self.assertEqual(code, 1)
        self.assertEqual([r['map'] for r in rows], ['Map01', 'Map07t4'])
        self.assertTrue(all(r['subtotal80'] is None for r in rows))
        self.assertTrue(all(r['status'] == 'failed' for r in rows))

    def test_timeout_terminates_process_group_and_continues(self):
        with patch.object(batch.os, 'killpg') as killpg:
            code, rows = self.run_fake_batch([subprocess.TimeoutExpired('round', 1), 0, 1])
        self.assertEqual(code, 1)
        killpg.assert_called_once()
        self.assertIn('timed out', rows[0]['error'])

    def test_sigterm_stops_real_child_and_saves_summary(self):
        # Exercise actual OS signals and process groups with a sleeping Python
        # child in place of the engine. No display or simulation is started.
        helper = '''
import sys
from pathlib import Path
from swarm_rescue.solutions import batch_validation as b
real_popen = b.subprocess.Popen
def sleeper(command, **kwargs):
    child = real_popen([sys.executable, '-c', 'import time; time.sleep(60)'], **kwargs)
    Path(sys.argv[2]).write_text(str(child.pid))
    return child
b.subprocess.Popen = sleeper
b.source_hashes = lambda: {}
raise SystemExit(b.cli(['--maps', 'Map01', '--output', sys.argv[1], '--display', 'current']))
'''
        with tempfile.TemporaryDirectory(dir=batch.ROOT / 'local_artifacts') as temp:
            out, ready = Path(temp) / 'run', Path(temp) / 'ready'
            parent = subprocess.Popen([sys.executable, '-B', '-c', helper, str(out), str(ready)],
                                      cwd=batch.ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            child_pid = None
            try:
                deadline = time.monotonic() + 5
                while not ready.exists() and parent.poll() is None and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue(ready.exists(), 'helper failed to start its child')
                child_pid = int(ready.read_text())
                parent.send_signal(signal.SIGTERM)
                parent.communicate(timeout=10)
                self.assertEqual(parent.returncode, 130)
                rows = json.loads((out / 'summary.json').read_text())
                self.assertEqual(rows[0]['status'], 'failed')
                self.assertEqual(rows[0]['error'], 'interrupted by user')
                with self.assertRaises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                if parent.poll() is None:
                    parent.kill()
                    parent.communicate()
                if child_pid is not None:
                    try:
                        os.killpg(child_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


if __name__ == '__main__':
    unittest.main()
