"""voaclass.tools: the lookup of Singular ($SINGULAR, the environment of the running Python, PATH) and its version check."""
import os
import stat

import pytest

from voaclass import tools


def _fake(tmp_path, version):
    p = tmp_path / "Singular"
    p.write_text(f"#!/bin/sh\necho 'Singular for x86_64-Linux version {version} (4330, 64 bit)'\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def test_singular_env_variable(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_CACHED", None)
    monkeypatch.setenv("SINGULAR", _fake(tmp_path, "4.3.2"))
    assert tools.singular() == str(tmp_path / "Singular")
    assert tools.singular_version(tools.singular()) == (4, 3)


def test_singular_too_old(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_CACHED", None)
    monkeypatch.setenv("SINGULAR", _fake(tmp_path, "4.1.2"))
    with pytest.raises(RuntimeError, match="too old"):
        tools.singular()


def test_singular_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_CACHED", None)
    monkeypatch.delenv("SINGULAR", raising=False)
    monkeypatch.setattr(tools.sys, "prefix", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="make env"):
        tools.singular()
