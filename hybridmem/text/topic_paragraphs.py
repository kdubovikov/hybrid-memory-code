"""pub38 ZK4 topic arm (content-type contrast): text builder.  Pure text, no model; seeds >= 38400.
Ten topics x five hand-written three-sentence paragraphs.  Paragraph index 0-1 = draw A, 2-3 = draw B, 4 = screen / pilot.  Three demo paragraphs (other topics) with their labels.
No paragraph contains any word of any class label set (checked in `selftest`), so the readout cannot be a copy of a label word from the passage.
Topic-neutral filler sentences are used between the passage and the question (they avoid every class word and every demo label)."""
from __future__ import annotations
import re
import numpy as np

TOPICS = ["cooking", "football", "astronomy", "medicine", "sailing", "music", "banking", "gardening", "aviation", "chess"]
# class label words (leading-space words; first-piece token ids are taken in the job and must be disjoint across classes)
LABELS = {
    "cooking": ["cooking", "food", "recipes", "baking", "cuisine"],
    "football": ["football", "soccer", "sports", "sport"],
    "astronomy": ["astronomy", "space", "stars", "planets"],
    "medicine": ["medicine", "health", "medical", "doctors"],
    "sailing": ["sailing", "boats", "boating", "ships"],
    "music": ["music", "songs", "singing", "instruments"],
    "banking": ["banking", "finance", "money", "bank"],
    "gardening": ["gardening", "plants", "flowers", "garden"],
    "aviation": ["aviation", "flying", "aircraft", "planes", "flight"],
    "chess": ["chess", "games", "game"],
}
DEMO_LABELS = ["weather", "painting", "trains"]

PARAS = {
    "cooking": [
        "She chopped the onions and garlic, then let them simmer in butter until soft. A pinch of salt and a splash of cream turned the sauce silky. Everything went over fresh pasta that the whole table ate hungrily.",
        "The dough needs to rest for an hour before it goes into a hot oven. Whisk the eggs with sugar, fold in the flour gently, and brush the top with melted butter. The kitchen smelled of warm bread by noon.",
        "Season the lamb with rosemary and pepper, sear it in a heavy pan, and roast it slowly until tender. Meanwhile peel the potatoes, boil them, and mash them with milk. The gravy should be thick enough to coat a spoon.",
        "Our grandmother stirred the soup pot every few minutes and tasted it with a wooden spoon. She added carrots, a bay leaf and a little vinegar from the cupboard. The stove stayed on low all afternoon.",
        "To make the dumplings, knead the dough, roll it flat, and cut out small circles. Spoon the filling into the middle, pinch the edges shut, and steam them over boiling water. Serve with a dish of soy sauce and ginger.",
    ],
    "football": [
        "The striker ran past two defenders and fired the ball into the top corner of the net. The crowd in the stadium rose together as the referee pointed to the centre circle. It was his third goal of the season.",
        "After ninety minutes the score was level, so the match went to penalties. The goalkeeper dived left, saved the first kick, and his teammates rushed across the pitch to hug him. The coach clapped quietly on the touchline.",
        "The midfield controlled the tempo while the full backs pushed forward on both wings. A late tackle brought a yellow card, and the whistle stopped play for several minutes. The league table now shows three clubs separated by a single point.",
        "Thousands of supporters wearing red scarves filled the streets before the cup final. The captain lifted the trophy, and the team paraded it on an open bus through the city. Children kicked a ball in the square all evening.",
        "The young forward trained every morning, practising crosses and headers until the sun rose over the training ground. His coach said he had pace, a sharp first touch and a cool head in front of the goalkeeper. A transfer fee was agreed on Friday.",
    ],
    "astronomy": [
        "Through the telescope the rings of Saturn appeared as a thin bright line against the dark sky. The observatory stayed open until dawn so visitors could see a faint nebula in the east. A comet was expected to pass nearest the sun on Tuesday.",
        "The galaxy lies more than two million light-years from Earth, and its light left long before humans existed. Researchers measured its spin using a spectrograph mounted on a mountain. Their data showed a huge mass of dark matter at its centre.",
        "During the eclipse the moon slid across the sun, and the afternoon turned to twilight in a few minutes. Birds went quiet, and the temperature dropped by several degrees. Crowds gathered on rooftops with special glasses to watch the corona appear.",
        "The probe travelled for seven years before it entered orbit around Jupiter. Its cameras sent back images of storms larger than whole continents and of icy moons beneath crackling radiation belts. Engineers cheered when the first signal arrived.",
        "On a clear winter night the constellation of Orion rises over the hills, with its belt of three bright points. A student sketched it carefully in a notebook and marked the distant glow of the Milky Way. Her teacher showed her how to use it to find the north.",
    ],
    "medicine": [
        "The surgeon explained the operation to the patient and her family before the nurse wheeled her down the corridor. The procedure lasted two hours and the recovery ward was quiet. By evening the fever had gone and the wound was clean.",
        "A new vaccine was tested on thousands of volunteers across three countries. The trial showed a strong immune response with only mild side effects such as a sore arm. Regulators approved it for adults after reviewing the full data.",
        "The clinic opens at eight, and the waiting room fills with people who have coughs, rashes and sprained ankles. A nurse takes each temperature and blood pressure before the physician examines the symptoms. Prescriptions are printed at the front desk.",
        "The antibiotics cleared the infection within a week, but the specialist warned against stopping the treatment early. He ordered a blood test, a scan and a follow-up visit. The diagnosis, he said, was good news.",
        "Rehabilitation after the injury involved weekly therapy, gentle exercises and a strict diet. The physiotherapist measured his progress with a simple scale and adjusted the plan each time. He walked without crutches after ten weeks.",
    ],
    "sailing": [
        "The crew raised the mainsail and trimmed the jib as the yacht left the harbour on the morning tide. A steady breeze from the west filled the canvas, and the hull heeled gently. The skipper held the tiller and watched the horizon.",
        "We dropped the anchor in a sheltered cove and tied the dinghy to the stern. The mast creaked in the evening wind while the crew laid out supper on deck. The tide would turn at midnight, so someone had to stay awake and check the rope.",
        "The regatta started with a cannon shot, and forty yachts crossed the line within seconds. Spinnakers bloomed in red and yellow as the fleet reached down the coast. The leading helmsman gained two lengths at the last buoy.",
        "Waves slapped against the hull while the rigging hummed in the gale. The captain ordered the crew to reef the sails and lash everything on deck before dark. By dawn the storm had passed and the sea turned calm and silver.",
        "The old fisherman taught the boy to read the wind from the ripples and to tie a bowline in the dark. They crossed the channel at dusk with the sheets pulled tight. Gulls followed the wake until the lighthouse came into view.",
    ],
    "music": [
        "The orchestra tuned together while the conductor raised her baton and the hall fell silent. The violins began a slow melody, and the cellos answered underneath. By the final movement the whole audience was holding its breath.",
        "He learned guitar by copying chords from old records, practising the rhythm until his fingers hurt. The band rehearsed in a garage every Friday with a drummer who never arrived on time. Their first concert drew about thirty friends.",
        "The choir stood in three rows, and the chorus filled the church with warm harmony. The lyrics were in Latin, and the soprano's high note rang out over the organ. People afterwards said it had given them goosebumps.",
        "The pianist ran her hands over the keys, building a rolling theme into a loud climax. The symphony had been written two centuries ago, yet the crowd cheered as if it were new. Critics praised her timing and the delicate pedal work.",
        "The festival opened with a street band playing trumpets, a banjo and a thumping bass drum. Dancers filled the square and clapped to the beat, and a fiddle player joined from the balcony. The final tune lasted until midnight.",
    ],
    "banking": [
        "The lender approved a mortgage at a fixed interest rate for twenty-five years. The couple signed the papers, transferred their savings as a deposit and received the keys the following week. Their monthly repayment was lower than their old rent.",
        "Investors watched the central rate decision closely, and share prices moved sharply after the announcement. Bond yields rose, the currency weakened, and several funds sold their holdings. Analysts expect a further increase before the end of the year.",
        "The accountant reviewed the balance sheet, the quarterly profits and the unpaid invoices. She advised the company to cut costs, repay its short-term loans and keep a larger cash reserve. The auditors would visit again in March.",
        "She opened a savings account at the branch and set up a standing order for the first of each month. The clerk explained the fees, the overdraft limit and how to check the balance online. Interest is paid every quarter.",
        "The firm issued new shares to raise capital for a factory abroad. Dividends were paid to the owners of the older stock, and the credit rating improved slightly. The treasurer reported the figures to the board on Thursday.",
    ],
    "gardening": [
        "In April she dug the soil with a spade, mixed in compost and sowed rows of carrots and beans. By May the first green shoots had pushed through, and she pulled the weeds by hand each evening. The watering can stood by the shed.",
        "He trimmed the hedge, mowed the lawn and raked the fallen leaves into a heap beside the greenhouse. The roses needed pruning before the frost, and the tulip bulbs had to go in by November. The neighbours admired the neat borders.",
        "Tomatoes ripen best in a sunny, sheltered corner with plenty of water. Tie the stems to a stake, pinch off the side shoots, and feed the soil every fortnight. A late frost can kill the seedlings overnight.",
        "The old orchard behind the house had apple trees, a rhubarb patch and beds of lavender. Every autumn they spread manure around the roots and covered the beds with straw. In spring the blossom made the whole hill look white.",
        "The children sowed sunflower seeds in paper cups on the windowsill and watched them each morning. Within two weeks tiny leaves appeared, and by June the seedlings were taller than the fence. They measured each one with a ruler.",
    ],
    "aviation": [
        "The pilot ran through the checklist, released the brakes and pushed the throttles forward. The jet gathered speed down the runway, and the wheels left the ground after thirty seconds. Passengers watched the airport shrink below the wings.",
        "Turbulence rattled the cabin as the airliner crossed the mountains at thirty thousand feet. The captain asked the crew to stay seated and the passengers to fasten their belts. Ten minutes later the air was smooth again.",
        "The mechanics rolled the biplane out of the hangar and checked the propeller, the rudder and the fuel. The pilot adjusted his goggles, waved to the crowd and took off into a pale morning sky. He circled the field twice before landing.",
        "At the control tower, the controller guided each jet toward its gate, calling out headings and altitude in a calm voice. Rain slowed the arrivals, and several airlines delayed their departures. The terminal was full of tired travellers.",
        "The cadet's first solo took her ten minutes around the field. She kept the nose level, watched the airspeed and made a gentle descent over the trees. After the wheels touched down her instructor gave her a thumbs up.",
    ],
    "chess": [
        "The grandmaster moved his knight to the centre and offered a pawn as a gambit. His opponent hesitated, took it, and lost the initiative within five moves. Soon the queen was trapped and the king had nowhere to hide.",
        "In the endgame each side had a rook and a few pawns, and the clock was running low. She pushed the passed pawn to the seventh rank and forced her opponent to give up his rook. The audience whispered as checkmate came into view.",
        "The tournament began on Saturday with sixty players, each seated at a numbered board. Silence filled the room, broken only by the soft tap of pieces and the click of clocks. A young prodigy opened with the king's pawn and never looked up.",
        "He studied the opening for months, memorising lines of the Sicilian and the Ruy Lopez. His coach insisted that he also learn to castle early, trade bishops at the right moment and keep his pieces safe. Patience, she said, wins more points than tricks.",
        "The two rivals sat across a wooden board and shook hands before the first move. The bishop slid along the diagonal and pinned the knight to the queen. After an hour of thought, one of them tipped over the king and resigned.",
    ],
}
DEMOS = [
    ("A band of dark clouds moved in from the coast, bringing heavy rain and gusty winds by the afternoon. The forecast promised clearer skies on Sunday, with temperatures rising to twenty degrees. Farmers hoped the showers would end before the weekend.", "weather"),
    ("The artist mixed blue and yellow on her palette and covered the canvas with broad strokes of the brush. After a week the landscape showed hills, a river and a pale morning light. She signed it in the corner with a small red mark.", "painting"),
    ("The express pulled into the station ten minutes late, and passengers hurried along the platform with their luggage. The conductor checked the tickets while the engine hissed beside the signal. The next departure to the capital left from track four.", "trains"),
]
NEUTRAL = [
    "The meeting room on the second floor has twelve chairs and a long table.",
    "Please return the signed form to the front desk by the end of the week.",
    "The new office has three windows, a grey carpet and a small kitchen at the back.",
    "A delivery arrived at nine, and the receptionist signed for two large boxes.",
    "The printer on the third floor is out of paper again, according to the notice.",
    "Parking permits are available at the town hall every weekday morning.",
    "The report has forty pages, an index and a short summary at the front.",
    "Nobody remembered where the spare keys were kept, so they searched the drawers.",
    "The lift stopped working on Monday, and the repair is scheduled for next week.",
    "He wrote the address on an envelope, added a stamp and walked to the corner.",
    "The cleaning staff come in the evening and leave a list of tasks by the door.",
    "A blue folder on the shelf holds the old letters and the signed agreements.",
    "The walls are white, and the door still sticks in summer.",
    "Visitors must sign the book at the entrance and wear a badge at all times.",
    "The notice board in the hall is full of old papers, as everyone in the building knows.",
    "Two chairs, a lamp and a small round table stand near the window.",
]
HEADER = "Name the topic of each text.\n\n"
SEED = 38400
PARA_IDX = {"A": (0, 1), "B": (2, 3), "S": (4,)}


def words(t):
    return re.findall(r"[a-z]+", t.lower())


def stem(w):
    return w[:-1] if w.endswith("s") and len(w) > 3 else w


def class_words():
    return {stem(w) for ws in LABELS.values() for w in ws} | {stem(w) for w in DEMO_LABELS}


def demo_prefix():
    return HEADER + "".join(f"Text: {p}\nTopic: {l}\n\n" for p, l in DEMOS)


def neutral_text(tok, n_tok, rng):
    """about n_tok tokens of topic-neutral filler (same construction as Z5's filler_text)."""
    if n_tok == 0:
        return ""
    idx = rng.permutation(len(NEUTRAL))
    ids, k = [], 0
    while len(ids) < n_tok:
        ids += tok(" " + NEUTRAL[idx[k % len(idx)]], add_special_tokens=False).input_ids
        k += 1
    return tok.decode(ids[:n_tok])


def pairs(which, n=16):
    """n distinct unordered topic pairs (X, pX), (Y, pY) from the paragraph indices of `which` ('A', 'B', 'S').  Returns [(id, host, donor)] where host = (topic, para idx, text),
    for one ordered direction; the other direction is added by the caller.  Every passage is used by >= 1 pair."""
    rng = np.random.default_rng(SEED + {"A": 1, "B": 2, "S": 3}[which])
    idxs = PARA_IDX[which]
    allp = [(a, b) for a in range(len(TOPICS)) for b in range(a + 1, len(TOPICS))]
    for _ in range(1000):
        sel = [allp[i] for i in rng.permutation(len(allp))[:n]]
        cnt = np.zeros(len(TOPICS), int)
        for a, b in sel:
            cnt[a] += 1; cnt[b] += 1
        if cnt.min() >= 2 and cnt.max() <= 5:
            break
    out = []
    for k, (a, b) in enumerate(sel):
        pa, pb = int(rng.choice(idxs)), int(rng.choice(idxs))
        out.append((f"t{which}{k:02d}", (TOPICS[a], pa, PARAS[TOPICS[a]][pa]), (TOPICS[b], pb, PARAS[TOPICS[b]][pb])))
    return out


def selftest():
    cw = class_words()
    for t, ps in PARAS.items():
        assert len(ps) == 5, t
        for p in ps:
            hit = [w for w in words(p) if stem(w) in cw]
            assert not hit, (t, hit, p[:40])
            assert 35 <= len(words(p)) <= 60, (t, len(words(p)))
    for p, l in DEMOS:
        assert not [w for w in words(p) if stem(w) in cw], p[:30]
    for s in NEUTRAL:
        assert not [w for w in words(s) if stem(w) in cw], s
    for k in ("A", "B", "S"):
        P = pairs(k)
        assert len(P) == 16 and len({(h[0], h[1], d[0], d[1]) for _, h, d in P}) == 16
        for _, h, d in P:
            assert h[0] != d[0]
    pa = {(h[0], h[1]) for _, h, d in pairs("A")} | {(d[0], d[1]) for _, h, d in pairs("A")}
    pb = {(h[0], h[1]) for _, h, d in pairs("B")} | {(d[0], d[1]) for _, h, d in pairs("B")}
    assert not (pa & pb)
    allw = [w for ws in LABELS.values() for w in ws]
    assert len(allw) == len(set(allw))
    return "ok"


if __name__ == "__main__":
    print(selftest())
    for k in "ABS":
        P = pairs(k)
        print(k, [(h[0][:4], h[1], d[0][:4], d[1]) for _, h, d in P][:6])
