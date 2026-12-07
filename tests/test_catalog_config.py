"""Machine profile integration (OpenSpec shared-project-catalog task 4.3).

A shared profile carries the owner aliases and trusted computers every
computer agrees on; a machine config carries what only this computer knows —
its approved roots, its identity and its deliberate capability exceptions.
HomePC and the Laptop share the first and differ in the second.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claude_discord.catalog_config import (
    CATALOG_ACTIONS,
    CatalogConfig,
    MachineConfig,
    SharedProfile,
    derive_root_keys,
)
from claude_discord.project_catalog import ProjectDiscovery


def profile_file(tmp_path: Path) -> Path:
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "computers": [
                    {"owner": "casey", "computer": "homepc", "aliases": ["casey's pc"]},
                    {"owner": "casey", "computer": "laptop", "aliases": ["the laptop"]},
                    {"owner": "dana", "computer": "danapc"},
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def test_shared_profile_parses_inline_and_file_forms(tmp_path):
    inline = SharedProfile.parse("casey/homepc:casey's pc|ownerbox, dana/danapc")
    assert [c.qualifier for c in inline.computers] == ["casey/homepc", "dana/danapc"]
    assert "ownerbox" in inline.computers[0].aliases and "casey-s-pc" in inline.computers[0].aliases
    from_file = SharedProfile.from_file(profile_file(tmp_path))
    assert [c.qualifier for c in from_file.computers] == [
        "casey/homepc",
        "casey/laptop",
        "dana/danapc",
    ]


@pytest.mark.parametrize("bad", ["casey", "casey/", "/homepc", "casey/homepc/extra"])
def test_malformed_profile_entries_raise(bad):
    with pytest.raises(ValueError):
        SharedProfile.parse(bad)


def test_profile_file_that_is_not_an_object_raises(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError):
        SharedProfile.from_file(path)


def test_root_keys_come_from_folder_names_and_never_collide():
    keys = derive_root_keys(
        [Path("/home/casey/work-projects"), Path("/mnt/work/Projects"), Path("/tmp/projects")]
    )
    assert keys == ("work-projects", "projects", "projects-2")


def test_machine_config_reads_roots_identity_and_exceptions(tmp_path, monkeypatch):
    (tmp_path / "main").mkdir()
    env = {
        "CCDB_PROJECT_ROOTS": f"{tmp_path / 'main'},{tmp_path / 'missing'}",
        "CCDB_CATALOG_OWNER": "Casey",
        "CCDB_CATALOG_COMPUTER": "HomePC",
        "CCDB_CATALOG_DISABLED": "clone=git is not installed here; handoff=no peers",
    }
    machine = MachineConfig.from_env(env)
    assert machine.owner == "casey" and machine.computer == "homepc"
    # A missing root is kept so discovery can report it as unavailable, not silently dropped.
    assert [r.key for r in machine.roots] == ["main", "missing"]
    assert all(r.owner == "casey" and r.computer == "homepc" for r in machine.roots)
    assert machine.unavailable_reason("clone") == "git is not installed here"
    assert machine.unavailable_reason("session") is None
    assert machine.available_actions(CATALOG_ACTIONS) == ("session", "create")


def test_machine_config_falls_back_to_the_working_directory_and_hostname(tmp_path, monkeypatch):
    monkeypatch.setattr("claude_discord.catalog_config._hostname", lambda: "My Laptop")
    machine = MachineConfig.from_env({}, fallback_root=str(tmp_path))
    assert [str(r.path) for r in machine.roots] == [str(tmp_path)]
    assert machine.computer == "my-laptop" and machine.owner == "local"
    assert machine.available_actions(CATALOG_ACTIONS) == ("session", "create", "clone")


def test_handoff_capability_follows_the_handoff_configuration():
    without = MachineConfig.from_env({}, fallback_root="/tmp")
    assert "handoff" not in without.capabilities
    with_peers = MachineConfig.from_env({"CCDB_HANDOFF_AGENTS": "homepc=1"}, fallback_root="/tmp")
    assert "handoff" in with_peers.capabilities


def test_homepc_and_laptop_share_aliases_but_expose_only_their_own_projects(tmp_path):
    casey_root = tmp_path / "homepc-projects"
    laptop_root = tmp_path / "laptop-projects"
    (casey_root / "alpha").mkdir(parents=True)
    (laptop_root / "beta").mkdir(parents=True)
    profile = str(profile_file(tmp_path))

    homepc = CatalogConfig.from_env(
        {
            "CCDB_CATALOG_PROFILE": profile,
            "CCDB_PROJECT_ROOTS": str(casey_root),
            "CCDB_CATALOG_OWNER": "casey",
            "CCDB_CATALOG_COMPUTER": "homepc",
        }
    )
    laptop = CatalogConfig.from_env(
        {
            "CCDB_CATALOG_PROFILE": profile,
            "CCDB_PROJECT_ROOTS": str(laptop_root),
            "CCDB_CATALOG_OWNER": "casey",
            "CCDB_CATALOG_COMPUTER": "laptop",
            "CCDB_CATALOG_DISABLED": "clone=the Laptop has no git credentials",
        }
    )

    # Shared behaviour: the same three trusted computers, the same aliases...
    for config in (homepc, laptop):
        registry = config.registry()
        assert {c.qualifier for c in registry.computers} == {
            "casey/homepc",
            "casey/laptop",
            "dana/danapc",
        }
        assert registry.lookup("Dana").computer is not None
        assert registry.lookup("Dana").computer.computer == "danapc"
    # ...but each computer is local only to itself.
    assert homepc.registry().local is not None and homepc.registry().local.computer == "homepc"
    assert laptop.registry().local is not None and laptop.registry().local.computer == "laptop"
    # "Casey" (The owner of both) resolves to the local computer on each, never the other.
    assert homepc.registry().lookup("casey").computer.computer == "homepc"
    assert laptop.registry().lookup("casey").computer.computer == "laptop"

    # Distinct roots: each exposes only its own direct children.
    def names(config: CatalogConfig) -> list[str]:
        return [p.identity.name for p in ProjectDiscovery(config.roots).snapshot().projects]

    casey_names, laptop_names = names(homepc), names(laptop)
    assert casey_names == ["alpha"] and laptop_names == ["beta"]

    # Deliberate exception: the Laptop cannot clone, and says why.
    assert "clone" in homepc.available_actions()
    assert "clone" not in laptop.available_actions()
    assert laptop.unavailable_reason("clone") == "the Laptop has no git credentials"


def test_profile_without_the_local_computer_still_gets_a_local_entry(tmp_path):
    config = CatalogConfig.from_env(
        {
            "CCDB_CATALOG_COMPUTERS": "dana/danapc",
            "CCDB_CATALOG_OWNER": "casey",
            "CCDB_CATALOG_COMPUTER": "homepc",
        },
        fallback_root=str(tmp_path),
    )
    registry = config.registry()
    assert registry.local is not None and registry.local.qualifier == "casey/homepc"
    assert {c.qualifier for c in registry.computers} == {"casey/homepc", "dana/danapc"}


def test_malformed_profile_file_raises_rather_than_degrading_to_no_peers(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        CatalogConfig.from_env({"CCDB_CATALOG_PROFILE": str(path)}, fallback_root=str(tmp_path))
