"""pub40 ZM4 part 2 (Olmo-Hybrid-7B base, demonstrated language): English passages = translations of ZC3's nine French / German passages (topics 0-8; 8 = pilot, 0-3 = draw d1, 4-7 = draw d2).
The French and German passages and the 16 queries are ZC3's (hybridmem.text.parallel_passages).  Pure text, no model.  Seeds >= 40400."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
from hybridmem.text.parallel_passages import CTX, QUERIES   # noqa: E402,F401

EN = [
    "In the morning, the village bakery opens its doors before sunrise. The smell of warm bread spreads down the street and draws in the neighbours. Customers line up, talking about the rain and the sunshine. Everyone leaves with a baguette still warm under one arm.",
    "The night train leaves the station a few minutes late. In the compartment, an old lady carefully puts away her knitting. Outside, the lights of the city slowly disappear into the darkness. The conductor walks slowly past and checks every ticket.",
    "The pupils of the school have planted a small garden behind the building. Each class looks after a plot of vegetables and a plot of flowers. In summer, the children water the plants before lessons begin. In autumn, they make a big soup with the harvest.",
    "The lighthouse stands on a rock at the end of the bay. Every evening the keeper climbs the two hundred steps to light the lamp. The fishing boats return to the harbour following its light. When the fog falls, a horn sounds every minute.",
    "The town library now offers writing workshops for teenagers. On Tuesday evenings a small group meets around a large wooden table. They read poems, discuss stories and correct sentences together. The librarian makes tea for everyone.",
    "On the market square the vendors set up their stalls at six o'clock. Tomatoes, apples and cheeses are laid out carefully on the tablecloths. A musician plays the accordion near the fountain. By noon almost everything is sold and the square becomes quiet again.",
    "During the winter the lake freezes and the villagers come to skate. The children draw circles on the ice with their skates. The parents drink hot chocolate while watching the sun go down. When the cold becomes too strong, everyone goes home.",
    "In his small workshop the watchmaker repairs an old pocket watch. He works with a magnifying glass and tiny steel tools. Every part is cleaned, oiled and put back in its place. The customer will come back next week to collect the precious object.",
    "Every Sunday the painter sets up his easel on the bank of the river. He mixes the colours carefully and watches the light on the water. Walkers sometimes stop to look at his picture. At the end of the day he puts away his brushes and goes home.",
]
LANGS = ("fr", "de", "en")


def passage(topic, lang):
    return {"fr": CTX[topic][0], "de": CTX[topic][1], "en": EN[topic]}[lang]


def selftest():
    assert len(EN) == 9 and len(CTX) == 9 and len(QUERIES) == 16
    for t in range(9):
        assert EN[t].count(".") == CTX[t][0].count("."), t
    return "ok"


if __name__ == "__main__":
    print(selftest())
