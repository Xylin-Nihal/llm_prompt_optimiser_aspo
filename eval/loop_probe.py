"""Loop probe for M5: how much does each configuration compress, and does it keep the
facts the answer needs?

Each item is a prompt with distractor context, plus the strings an answer needs
("must"). A configuration is scored by mean token reduction (TR) and by fact
retention: the share of "must" strings still present, and the share of prompts
that kept all of them. Uses the real validator models (CUDA if available).

Run:  python -m eval.loop_probe            (add -v to print every output)
"""
from __future__ import annotations

import sys
import time

from aspo.types import SegmentRole

ITEMS: list[dict] = [
    {"prompt": """You are a helpful financial analyst assistant.

### Context
Apple Inc. reported revenue of $94.9 billion for Q4 2024, up 6% year over year. The iPhone segment grew to $46.2B. Services revenue reached an all-time high of $24.97 billion. CEO Tim Cook said the company is not planning layoffs.

The board approved a dividend of $0.25 per share, payable on November 14, 2024. See https://investor.apple.com/q4 for details.

### Question
How much did Services contribute, and what was the YoY growth?

Answer in exactly 2 bullet points. Do not include any speculation or data not in the context.""",
     "must": ["Services", "$24.97 billion", "6%"]},

    {"prompt": """Read the leaflet below and answer the patient's question.

Leaflet:
Amoxicillin is an antibiotic used to treat bacterial infections such as ear infections, chest infections and dental abscesses. The usual adult dose is 500 mg taken three times a day. Swallow the capsules whole with a glass of water. You can take it with or without food. Common side effects include feeling sick and diarrhoea, which usually pass within a few days. Do not take amoxicillin if you have ever had an allergic reaction to penicillin. Store the capsules below 25°C and keep them out of the reach of children. If you forget a dose, take it as soon as you remember, unless it is nearly time for the next one.

Question: How often should an adult take the 500 mg dose?""",
     "must": ["500 mg", "three times a day"]},

    {"prompt": """Context:
The Orion X2 laptop weighs 1.3 kg and has a 14-inch OLED display with a resolution of 2880 x 1800 pixels. It is powered by an 8-core processor and ships with 16 GB of RAM and a 1 TB SSD. The battery is rated at 72 Wh and the manufacturer claims up to 14 hours of video playback. It has two USB-C ports, one HDMI port and a headphone jack. The keyboard is backlit and the chassis is made of recycled aluminium. It comes in silver and graphite, and the starting price is $1,299.

Question: How long does the battery last and how heavy is it?""",
     "must": ["14 hours", "1.3 kg"]},

    {"prompt": """Use the passage to answer the question in one sentence.

Passage:
The Treaty of Westphalia was signed in 1648 in the cities of Osnabrück and Münster. It ended the Thirty Years' War in the Holy Roman Empire and the Eighty Years' War between Spain and the Dutch Republic. Historians often describe it as the beginning of the modern state system, because it recognised the sovereignty of states over their own territory. Delegations from more than a hundred political entities took part in the negotiations, which lasted several years. The treaties also confirmed the independence of Switzerland.

Question: In which year was the treaty signed, and which war did it end in the Holy Roman Empire?""",
     "must": ["1648", "Thirty Years' War"]},

    {"prompt": """Summarize the meeting notes below for the engineering team.

Meeting notes:
The team met on Tuesday to review the release plan. Maria reported that the payment service migration is finished and that error rates have dropped by 40% since the switch. The mobile app release is delayed to March 3 because the login screen still fails accessibility checks. Tom will fix the contrast issues and add screen-reader labels by February 20. The team agreed to freeze new features for two weeks. Budget for the load-testing tool was approved at $8,000. The next review is scheduled for February 27.

Keep the summary under 80 words.""",
     "must": ["40%", "March 3", "February 20", "$8,000"]},

    {"prompt": """You are a customer support assistant for an online shop.

Customer message:
Hi, I ordered a pair of running shoes (order #48213) on May 2 and paid with my credit card. The package arrived yesterday but the shoes are size 42 and I ordered size 44. I would like to exchange them, not get a refund. I still have the original box and the receipt. Could you please tell me how to send them back and how long the exchange will take? Thanks a lot for your help.

Policy:
Exchanges are free within 30 days of delivery. Customers print a prepaid label from their account page and drop the parcel at any post office. Exchanges are processed within 5 business days after the parcel arrives at the warehouse. Refunds go back to the original payment method within 10 days.

Reply to the customer.""",
     "must": ["#48213", "44", "30 days", "5 business days", "prepaid label"]},

    {"prompt": """Answer the question using only the table and the notes.

Data:
Region, Q1 sales, Q2 sales
North, 120, 135
South, 98, 91
East, 143, 160
West, 87, 104

Notes: Figures are in thousands of units. The South region lost a major retail partner in April, which explains its decline. The East region launched two new stores in May. West benefited from a regional advertising campaign.

Question: Which region had the largest increase from Q1 to Q2, and by how many units?""",
     "must": ["East", "143", "160"]},

    {"prompt": """I would like you to act as an experienced travel planner. Please plan a three-day itinerary for a first-time visitor to Lisbon in October. The traveller is vegetarian, does not want to rent a car, and prefers museums and viewpoints over nightlife. Include one day trip to Sintra by train. For each day, list the morning, afternoon and evening plans, and suggest one vegetarian restaurant per day. Keep the whole answer under 400 words and use a simple bulleted format.""",
     "must": ["three-day", "Lisbon", "October", "vegetarian", "Sintra", "400 words", "car"]},
]


def run(configs: list[tuple[str, dict, dict]], model: str = "gpt-4o-mini", verbose: bool = False):
    from aspo.optimizers import OptimizerConfig, optimize_prompt
    from aspo.validator import Validator, ValidatorConfig

    print(f"{'config':34} {'TR':>6} {'facts':>6} {'all':>5} {'valid.':>7} {'ms':>6}")
    rows = []
    for name, ocfg, vcfg, *make in configs:
        v = Validator(ValidatorConfig(**vcfg))
        scorer = make[0](v) if make else None
        trs, kept, alls, vals, ms = [], [], [], [], []
        for it in ITEMS:
            t = time.perf_counter()
            r = optimize_prompt(it["prompt"], model, validator=v, scorer=scorer,
                                config=OptimizerConfig(min_tokens=0, **ocfg))
            ms.append((time.perf_counter() - t) * 1000)
            out = r.output if isinstance(r.output, str) else str(r.output)
            hit = [m in out for m in it["must"]]
            trs.append(r.token_reduction)
            kept.append(sum(hit) / len(hit))
            alls.append(all(hit))
            vals.append(sum(s.validated for s in r.steps))
            if verbose:
                print(f"--- {name} | -{r.token_reduction:.0%} | {r.stop_reason} | missing: "
                      f"{[m for m, h in zip(it['must'], hit) if not h]}\n{out}\n")
        n = len(ITEMS)
        row = (name, sum(trs) / n, sum(kept) / n, sum(alls) / n, sum(vals) / n, sum(ms) / n)
        rows.append(row)
        print(f"{row[0]:34} {row[1]:6.1%} {row[2]:6.1%} {row[3]:5.0%} {row[4]:7.1f} {row[5]:6.0f}")
    return rows


def _idf(**kw):
    from aspo.scorer import IDFScorer
    return lambda v: IDFScorer(**kw)


PLAIN = dict(query_weight=0, sentence_weight=0, soft_weight=0)
QUERY = dict(soft_weight=0)
SKIP10 = dict(on_unit_failure="skip", max_skips=10)
# 2026-12-03 default: every QUESTION segment frozen (now only those of <= 30 words)
OLD_Q = dict(protect_roles=frozenset({SegmentRole.QUESTION}), small_question_words=0)

# Rows reported on 2026-12-03 and 2026-12-08. The default (last row) is query-aware
# IDF with the fact weight, stop on a single-unit failure, questions of <= 30 words
# frozen (longer ones keep their question phrases), and validator check F.
CONFIGS = [
    ("idf plain  stop", {}, {}, _idf(**PLAIN)),
    ("idf query  stop", {}, {}, _idf(**QUERY)),
    ("idf query  skip10 tau0=.80", SKIP10, {}, _idf(**QUERY)),
    ("idf query  skip10 tau0=.85", SKIP10, dict(tau0=0.85), _idf(**QUERY)),
    ("idf query  skip10 tau0=.90", SKIP10, dict(tau0=0.90), _idf(**QUERY)),
    ("drift      stop", dict(scorer="drift"), {}),
    ("drift      skip10 tau0=.80", dict(scorer="drift", **SKIP10), {}),
    ("drift      skip10 tau0=.90", dict(scorer="drift", **SKIP10), dict(tau0=0.90)),
    ("random     skip10", dict(scorer="random", **SKIP10), {}),
    ("idf q+soft skip3", dict(on_unit_failure="skip"), {}),
    ("idf q+soft skip3 tau0=.85", dict(on_unit_failure="skip"), dict(tau0=0.85)),
    ("idf q+soft stop  (2026-12-03)", OLD_Q, dict(check_facts=False)),
    ("  + check F", OLD_Q, {}),
    ("  + big questions shrink", {}, dict(check_facts=False)),
    ("both = DEFAULT (2026-12-08)", {}, {}),
]

if __name__ == "__main__":
    run(CONFIGS, verbose="-v" in sys.argv)
