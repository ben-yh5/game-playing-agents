"""Names for team-sport tournaments: a team is a club, and its players are people.

A team's place comes from its bloodline's founder and its mascot from the team itself, so a
family reads "Krairstou Comets", "Krairstou Herons", ... Each of its players has their own
name. All are derived from ids, so they never change and need nothing stored.
"""
import numpy as np

from train.evolve import player_name

MASCOTS = ["Comets", "Herons", "Foxes", "Owls", "Otters", "Falcons", "Tigers", "Wolves", "Bears", "Hawks",
           "Ravens", "Sharks", "Rockets", "Rams", "Bisons", "Pumas", "Vipers", "Hornets", "Eagles", "Cranes",
           "Badgers", "Stags", "Gulls", "Orcas", "Mustangs", "Jaguars", "Panthers", "Lynxes", "Coyotes", "Kites",
           "Pelicans", "Marlins", "Wasps", "Yaks", "Geckos", "Ibises", "Moles", "Beavers", "Swifts", "Bulls"]


def place(root: int) -> str:
    """A made-up place name for a bloodline (two syllables of the founder's own name generator)."""
    return player_name(root + 104729).split(" ")[1]


def team_name(team_id: int, root: int) -> str:
    return f"{place(root)} {MASCOTS[np.random.default_rng(team_id + 31).integers(len(MASCOTS))]}"


def roster(team_id: int, n: int) -> list:
    """The team's n players' own names (seeded apart from racket players' names)."""
    return [player_name(1_000_003 + team_id * 8 + j) for j in range(n)]


def name_teams(players: list, n: int) -> list:
    """Season player rows of a team sport, renamed as clubs with rosters (the files are left as they are)."""
    return [{**p, "name": team_name(p["id"], p.get("lineage", p["id"])), "roster": roster(p["id"], n)} for p in players]
