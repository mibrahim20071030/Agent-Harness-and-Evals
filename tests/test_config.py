"""Layer 2: reading .env."""

import os

from agent.config import load_env


def test_load_env_reads_values_and_keeps_what_is_set(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", {"ALREADY_SET": "kept"})
    env = tmp_path / ".env"
    env.write_text('# comment\n#OFF=1\n\nALREADY_SET=replaced\nPLAIN = a=b \nQUOTED="x #y"\nNOTE=v#1 # comment\n=nameless\nno equals sign\n', encoding="utf-8")
    load_env(env)
    assert os.environ == {"ALREADY_SET": "kept", "PLAIN": "a=b", "QUOTED": "x #y", "NOTE": "v#1"}


def test_load_env_accepts_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", {})
    load_env(tmp_path / "nothing")
    assert os.environ == {}
