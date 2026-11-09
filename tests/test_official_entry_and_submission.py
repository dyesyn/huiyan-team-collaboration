"""Regressions for the official factory/class entry and zip-root contract."""
from types import SimpleNamespace
import zipfile

import pytest

from swarm_rescue.entry_point import resolve_drone_class
from swarm_rescue.submission_check import validate_zip_contents


class ClassEntry:
    pass


class FactoryEntry:
    pass


def test_factory_wins_over_class_entry():
    entry = SimpleNamespace(MyDroneEval=ClassEntry,
                            drone_class_for_mode=lambda mode: FactoryEntry)
    assert resolve_drone_class(entry, 'place') is FactoryEntry


def test_class_only_submission_resolves():
    assert resolve_drone_class(SimpleNamespace(MyDroneEval=ClassEntry), 'place') is ClassEntry


def test_invalid_entries_are_rejected():
    with pytest.raises(AttributeError):
        resolve_drone_class(SimpleNamespace(), 'place')
    with pytest.raises(TypeError):
        resolve_drone_class(SimpleNamespace(drone_class_for_mode=lambda mode: None), 'place')


def make_zip(path, prefix='', entry='class MyDroneEval:\n    pass\n'):
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(prefix+'my_drone_eval.py', entry)
        archive.writestr(prefix+'req.txt', '')
        archive.writestr(prefix+'team_info.yml',
                         'team_number: 6\nteam_name: test\nteam_members: [test]\n')
    return path


def test_class_only_zip_at_root_is_accepted(tmp_path):
    valid, reason = validate_zip_contents(make_zip(tmp_path/'team006_semifinal.zip'))
    assert valid, reason


def test_nested_required_entry_is_rejected(tmp_path):
    valid, reason = validate_zip_contents(make_zip(tmp_path/'team006_semifinal.zip', 'solutions/'))
    assert not valid
    assert reason


def test_zip_without_callable_entry_definition_is_rejected(tmp_path):
    valid, reason = validate_zip_contents(make_zip(tmp_path/'team006_semifinal.zip', entry='x = 1\n'))
    assert not valid
    assert reason
