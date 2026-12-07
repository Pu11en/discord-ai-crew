"""Tests for the approved-root ProjectLocator resolver (task 3.1)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from claude_code_core.handoffs.protocol import HandoffValidationError, ProjectLocator
from claude_discord.handoff_projects import (
    DEFAULT_LOOKUP_LOCATOR,
    ApprovedRootResolver,
    ProjectResolutionError,
    ProjectResolver,
    build_project_resolver,
    lookup_root,
    parse_owner_roots,
)


@pytest.fixture
def casey_root(tmp_path: Path) -> Path:
    root = tmp_path / "user"
    (root / "projects" / "video-channel").mkdir(parents=True)
    (root / "notes.txt").write_text("not a folder")
    return root


class TestParseOwnerRoots:
    def test_parses_owner_to_paths(self, tmp_path: Path) -> None:
        roots = parse_owner_roots(f"casey={tmp_path / 'a'};dana={tmp_path / 'b'},casey={tmp_path}")
        assert roots["casey"] == (tmp_path / "a", tmp_path)
        assert roots["dana"] == (tmp_path / "b",)

    def test_rejects_ambiguous_or_malformed_owner(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            parse_owner_roots(f"my={tmp_path}")
        with pytest.raises(ValueError):
            parse_owner_roots("casey")
        assert parse_owner_roots("") == {}


class TestApprovedRootResolver:
    def test_resolves_a_folder_under_the_owners_root(self, casey_root: Path) -> None:
        resolver = ApprovedRootResolver(roots={"casey": (casey_root,)})
        resolved = resolver.resolve(ProjectLocator(owner="casey", folder="projects"))
        assert resolved.path == (casey_root / "projects").resolve()
        assert resolved.root == casey_root.resolve()
        nested = resolver.resolve(ProjectLocator("casey", "projects/video-channel"))
        assert nested.path.name == "video-channel"

    def test_unknown_owner_is_refused(self, casey_root: Path) -> None:
        resolver = ApprovedRootResolver(roots={"casey": (casey_root,)})
        with pytest.raises(ProjectResolutionError, match="no approved project root"):
            resolver.resolve(ProjectLocator("dana", "projects"))

    def test_nonexistent_folder_is_refused(self, casey_root: Path) -> None:
        resolver = ApprovedRootResolver(roots={"casey": (casey_root,)})
        with pytest.raises(ProjectResolutionError, match="does not exist"):
            resolver.resolve(ProjectLocator("casey", "missing"))

    def test_a_file_is_not_a_project(self, casey_root: Path) -> None:
        resolver = ApprovedRootResolver(roots={"casey": (casey_root,)})
        with pytest.raises(ProjectResolutionError, match="not a directory"):
            resolver.resolve(ProjectLocator("casey", "notes.txt"))

    def test_refusals_name_labels_never_local_paths(self, casey_root: Path) -> None:
        """The refusal text travels to the peer and to Discord; local paths do not."""
        resolver = ApprovedRootResolver(roots={"casey": (casey_root,)})
        for folder in ("missing", "notes.txt"):
            with pytest.raises(ProjectResolutionError) as excinfo:
                resolver.resolve(ProjectLocator("casey", folder))
            text = str(excinfo.value)
            assert str(casey_root) not in text
            assert casey_root.name not in text
            assert folder in text and "casey" in text

    def test_pinned_refusals_name_labels_never_local_paths(self, tmp_path: Path) -> None:
        pinned = tmp_path / "absent"
        locator = ProjectLocator("casey", "projects")
        resolver = ApprovedRootResolver(roots={}, pinned={locator: pinned})
        with pytest.raises(ProjectResolutionError) as excinfo:
            resolver.resolve(locator)
        assert str(tmp_path) not in str(excinfo.value)
        assert "projects" in str(excinfo.value)

    def test_symlink_escape_is_refused(self, casey_root: Path, tmp_path: Path) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        link = casey_root / "escape"
        try:
            os.symlink(outside, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not permitted on this host")
        resolver = ApprovedRootResolver(roots={"casey": (casey_root,)})
        with pytest.raises(ProjectResolutionError, match="outside"):
            resolver.resolve(ProjectLocator("casey", "escape"))

    def test_remote_absolute_paths_never_become_locators(self) -> None:
        with pytest.raises(HandoffValidationError):
            ProjectLocator("casey", "/home/user/projects")
        with pytest.raises(HandoffValidationError):
            ProjectLocator("casey", "C:/Users/casey/projects")
        with pytest.raises(HandoffValidationError):
            ProjectLocator("casey", "../projects")

    def test_first_matching_root_wins_and_later_roots_are_tried(self, tmp_path: Path) -> None:
        first = tmp_path / "one"
        second = tmp_path / "two"
        (second / "proj").mkdir(parents=True)
        first.mkdir()
        resolver = ApprovedRootResolver(roots={"casey": (first, second)})
        assert resolver.resolve(ProjectLocator("casey", "proj")).root == second.resolve()

    def test_pinned_locator_resolves_to_its_exact_path(self, casey_root: Path) -> None:
        pinned = casey_root / "projects"
        resolver = ApprovedRootResolver(roots={}, pinned={DEFAULT_LOOKUP_LOCATOR: pinned})
        assert resolver.resolve(DEFAULT_LOOKUP_LOCATOR).path == pinned.resolve()

    def test_satisfies_the_injectable_protocol(self, casey_root: Path) -> None:
        resolver: ProjectResolver = ApprovedRootResolver(roots={"casey": (casey_root,)})
        assert resolver.resolve(ProjectLocator("casey", "projects")).path.is_dir()


class TestLookupRoot:
    def test_precedence_is_explicit_then_env_then_project_roots_then_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        a, b, c, d = (tmp_path / n for n in "abcd")
        for folder in (a, b, c, d):
            folder.mkdir()
        monkeypatch.setenv("CCDB_PROJECT_LOOKUP_ROOT", str(b))
        monkeypatch.setenv("CCDB_PROJECT_ROOTS", f"{c},{d}")
        assert lookup_root(configured=str(a), fallback=str(d)) == str(a)
        assert lookup_root(fallback=str(d)) == str(b)
        monkeypatch.delenv("CCDB_PROJECT_LOOKUP_ROOT")
        assert lookup_root(fallback=str(d)) == str(c)
        monkeypatch.delenv("CCDB_PROJECT_ROOTS")
        assert lookup_root(fallback=str(d)) == str(d)

    def test_missing_directory_is_an_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_PROJECT_LOOKUP_ROOT", str(tmp_path / "nope"))
        with pytest.raises(ValueError):
            lookup_root()

    def test_build_project_resolver_pins_the_default_lookup_locator(
        self, casey_root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_PROJECT_LOOKUP_ROOT", str(casey_root / "projects"))
        monkeypatch.setenv("CCDB_HANDOFF_PROJECT_ROOTS", f"casey={casey_root}")
        resolver = build_project_resolver()
        expected = (casey_root / "projects").resolve()
        assert resolver.resolve(DEFAULT_LOOKUP_LOCATOR).path == expected
        nested = resolver.resolve(ProjectLocator("casey", "projects/video-channel"))
        assert nested.path.name == "video-channel"

    def test_build_project_resolver_without_a_lookup_root_still_serves_owner_roots(
        self, casey_root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CCDB_PROJECT_LOOKUP_ROOT", raising=False)
        monkeypatch.delenv("CCDB_PROJECT_ROOTS", raising=False)
        monkeypatch.setenv("CCDB_HANDOFF_PROJECT_ROOTS", f"casey={casey_root}")
        resolver = build_project_resolver(fallback_lookup_root=str(casey_root / "does-not-exist"))
        assert resolver.resolve(ProjectLocator("casey", "projects")).path.is_dir()
