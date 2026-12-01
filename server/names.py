"""Made-up names, derived from ids so they never change and need nothing stored: players are
people ("Krairstou Benva"), and a team is a club ("Krairstou Comets") with a roster of people.
"""
import numpy as np

_ON = ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "kr", "st"]
_NU = ["a", "e", "i", "o", "u", "ai", "ei", "ou"]
_CO = ["", "n", "r", "s", "l", "x", "th"]

MASCOTS = ["Comets", "Herons", "Foxes", "Owls", "Otters", "Falcons", "Tigers", "Wolves", "Bears", "Hawks",
           "Ravens", "Sharks", "Rockets", "Rams", "Bisons", "Pumas", "Vipers", "Hornets", "Eagles", "Cranes",
           "Badgers", "Stags", "Gulls", "Orcas", "Mustangs", "Jaguars", "Panthers", "Lynxes", "Coyotes", "Kites",
           "Pelicans", "Marlins", "Wasps", "Yaks", "Geckos", "Ibises", "Moles", "Beavers", "Swifts", "Bulls"]


def player_name(pid: int) -> str:
    r = np.random.default_rng(pid + 7919)
    syl = lambda: _ON[r.integers(len(_ON))] + _NU[r.integers(len(_NU))] + _CO[r.integers(len(_CO))]
    return (syl() + syl()).capitalize() + " " + (syl() + _ON[r.integers(len(_ON))] + _NU[r.integers(len(_NU))]).capitalize()


def place(root: int) -> str:
    """A made-up place name for a bloodline (two syllables of the founder's own name generator)."""
    return player_name(root + 104729).split(" ")[1]


def team_name(team_id: int, root: int) -> str:
    return f"{place(root)} {MASCOTS[np.random.default_rng(team_id + 31).integers(len(MASCOTS))]}"


def roster(team_id: int, n: int) -> list:
    """The team's n players' own names (seeded apart from racket players' names)."""
    return [player_name(1_000_003 + team_id * 8 + j) for j in range(n)]
