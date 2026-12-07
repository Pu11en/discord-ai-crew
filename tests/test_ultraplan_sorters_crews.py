"""The sorter knows Casey's crew names and their real routing habits (6 Dec routing eval).

Misses fixed: "No, that was for Atlas. That wasn't for Vega." made no pull-back because
the sorter never saw that Vega is Blue Harbor; "?" and "still at 6?" went to projects.
"""

from __future__ import annotations

from pathlib import Path

from claude_discord import ultraplan_sorters as us
from claude_discord.ultraplan_sorters import Intake, Project
from tests.test_ultraplan_sorters import FakePoster, Sorter, _folders, _lane, _now

CREWS = {"blue-harbor": "vega", "discord-ai-crew": "atlas", "widgetco": "Hydra"}


def _prompt(**kw: object) -> str:
    return us.build_prompt(
        Intake(9, "No, that was for Atlas. That wasn't for Vega.", 1.0),
        [],
        [Project("blue-harbor", "/p/blue-harbor"), Project("widgetco", "/p/widgetco")],
        here="/p/projects, discord-ai-crew",
        **kw,  # type: ignore[arg-type]
    )


def test_projects_show_their_crew_word_and_atlas_is_here() -> None:
    prompt = _prompt(crews=CREWS)
    assert "- blue-harbor (Vega) = /p/blue-harbor" in prompt
    assert "- widgetco (Hydra) = /p/widgetco" in prompt
    assert "- here (Atlas) = /p/projects, discord-ai-crew" in prompt


def test_without_crews_the_list_is_unchanged() -> None:
    prompt = _prompt()
    assert "- blue-harbor = /p/blue-harbor" in prompt and "- here = /p/projects" in prompt


def test_rules_from_his_history_are_in_the_prompt() -> None:
    prompt = _prompt(crews=CREWS)
    for rule in (
        "A crew name",  # Atlas/Vega/... address that project; Atlas = here
        "pull_back",  # "that was for Atlas, not Vega" undoes Vega's piece
        "still at 6?",  # status questions and nudges are bot talk
        "card answers",  # answers for the bot's own Deck tab stay here
    ):
        assert rule in prompt, rule


def test_every_catalog_project_fits_in_the_prompt() -> None:
    many = [Project(f"p{n}", f"/p/p{n}") for n in range(120)]
    prompt = us.build_prompt(Intake(1, "hi", 1.0), [], many, here=None)
    assert "- p119 = /p/p119" in prompt


async def test_lane_gives_the_sorter_the_crew_words(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)

    async def crews() -> dict[str, str]:
        return {"blueharbor": "vega"}

    lane, _said = _lane(tmp_path, sorter, FakePoster(), crews=crews)
    lane.take(Intake(1, "for vega: the blueharbor script.", _now()))
    await lane.drain()
    assert f"- blueharbor (Vega) = {folders['blueharbor']}" in sorter.prompts[0]


def test_here_names_every_word_of_the_bots_own_folders_atlas_first() -> None:
    prompt = us.build_prompt(
        Intake(1, "hi", 1.0),
        [],
        [],
        here="/p/projects, discord-ai-crew",
        crews={"projects": "spica", "discord-ai-crew": "atlas"},
    )
    assert "- here (Atlas, Spica) = /p/projects, discord-ai-crew" in prompt
