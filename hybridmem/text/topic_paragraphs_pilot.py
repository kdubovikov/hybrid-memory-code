"""pub39 ZL3 topic arm text: builds on hybridmem.text.topic_paragraphs (ten topics x paragraphs 0-4, header, demos, neutral filler).  Adds pilot paragraph index 5 (new, hand-written, used only to calibrate
the topic gap per family; never scored).  Paragraph index 0-1 = draw A, 2-3 = draw B (as ZK4; same passages, different models), 4-5 = pilot.  Pure text, no model.  Seeds >= 39300."""
from __future__ import annotations
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
from hybridmem.text import topic_paragraphs as TD  # noqa: E402

TOPICS, LABELS, PARAS = TD.TOPICS, TD.LABELS, TD.PARAS
SEED = 39300
PARA5 = {
    "cooking": "He whisked the batter until it was smooth, poured it into a buttered tin and slid it into the oven. While it rose, she grated lemon zest and melted chocolate over a pan of warm water. The kitchen filled with a sweet smell, and everyone gathered around the counter.",
    "football": "The goalkeeper rushed off his line and smothered the shot at the striker's feet. The referee blew for a corner, and both benches stood up as the winger curled the ball toward the penalty area. A header from the captain sent the stadium into a roar.",
    "astronomy": "The professor pointed the lens at a distant cluster and asked the students to record its brightness every ten minutes. A faint glow from a dying sun showed up on the screen. Later they compared the readings with images taken by an orbiting telescope last year.",
    "medicine": "The patient arrived with a high temperature and a swollen knee, so the nurse took blood and called the consultant. After the scan the physician prescribed rest, a course of tablets and a check-up in a fortnight. Her recovery was steady, and she went home on Friday.",
    "sailing": "The skipper steered the sloop around the headland while the crew hauled on the halyard and trimmed the sheets. Spray flew over the bow, and the keel hummed through the swell. By late afternoon they were tying up alongside the quay of a quiet fishing village.",
    "music": "The drummer counted four beats, and the whole band crashed into the first verse. The singer leaned into the microphone while the bassist kept a steady groove and the keyboard player added a bright solo. The crowd clapped along from the first chorus to the encore.",
    "banking": "The clerk checked her account, confirmed the transfer and printed a statement for the loan application. The manager then explained the rate, the monthly repayment and the penalty for paying early. She left the branch with a signed contract and a folder of forms.",
    "gardening": "He loosened the soil with a fork, pressed the seeds into shallow rows and covered them with a thin layer of earth. Every evening he watered the beds, pulled the weeds and tied the young stems to bamboo canes. By midsummer the border was crowded with blooms and bees.",
    "aviation": "The captain levelled the wings, adjusted the flaps and began the final descent toward the runway. The co-pilot read out the altitude while the cabin crew checked that every seatbelt was fastened. The landing gear touched the tarmac with a gentle bump.",
    "chess": "He advanced the pawn, castled to safety and waited for her to commit her bishop. She sacrificed the exchange, opened the file and attacked the exposed king with both rooks. The spectators leaned forward as the clock ticked under a minute.",
}
PILOT_IDX = (4, 5)


def para(topic, idx):
    return TD.PARAS[topic][idx] if idx < 5 else PARA5[topic]


def pilot_passages():
    return [(t, i, para(t, i)) for t in TOPICS for i in PILOT_IDX]


def selftest():
    cw = TD.class_words()
    for t, tx in PARA5.items():
        hit = [w for w in TD.words(tx) if TD.stem(w) in cw]
        assert not hit, (t, hit)
        assert 35 <= len(TD.words(tx)) <= 60, (t, len(TD.words(tx)))
    assert set(PARA5) == set(TOPICS)
    P = pilot_passages()
    assert len(P) == 20 and len({p[2] for p in P}) == 20
    # pilot passages are disjoint from the scored passages (index 0-3)
    scored = {p for t in TOPICS for p in TD.PARAS[t][:4]}
    assert not ({p[2] for p in P} & scored)
    return TD.selftest()


if __name__ == "__main__":
    print(selftest())
