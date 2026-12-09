#!/usr/bin/env python3
"""Collect local teacher labels, then assemble LoRA datasets and a held-out test."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from adapter_zip import chat_prompt


TASKS = {
    "routing": (
        "Choose our support routing code. Reply with just the code.",
        {
            "ORCHID": ("invoices, duplicate charges, refunds, and payments", """
Please resend last month's invoice.|This payment was taken twice.|My refund never arrived.|
Can I pay by bank transfer?|The receipt has the wrong tax number.|You charged me after I canceled.|
Why was my card declined?|Where can I change the billing address?|
I need an itemized statement.|I was billed for an extra seat.|
A second debit appeared for the same subscription.|Could you return the money to my original card?|
Please issue a receipt for our accounting department.
"""),
            "SLATE": ("passwords, sign-in, verification, and account access", """
I forgot my password.|The sign-in link has expired.|I am locked out of my account.|
My login code did not arrive.|Help me update my recovery email.|My two-factor device was lost.|
I cannot pass identity verification.|Please reset my account PIN.|
Sign-in always asks for a code I cannot access.|I no longer have my recovery phone.|
My password reset email points to an expired page.|A new security key will not let me log in.|
The account verification email still hasn't arrived.
"""),
            "MANGO": ("delivery, shipment tracking, and packages", """
My package is late.|The tracking link is broken.|Please change my shipping address.|
My order came damaged.|The carrier says delivered, but there is no box.|When will this parcel ship?|
Can I hold this delivery at the pickup point?|Only one of my parcels arrived.|
What carrier is bringing my order?|The box is going to the wrong address.|
Tracking has been stuck at the depot for a week.|Please reroute my parcel to a locker.|
My replacement package hasn't been dispatched.
"""),
        },
    ),
    "priority": (
        "Choose our incident priority code. Reply with just the code.",
        {
            "EMBER": ("urgent: an active security breach or a complete outage affecting everyone", """
All customers are unable to sign in right now.|An attacker is actively stealing customer data.|
The entire checkout service is down for every region.|No users can open the application.|
Confirmed compromise is exposing live credentials.|Production is down for the entire company.|
An unauthorized party is actively exporting private data.|Every customer request is failing.|
Our whole platform is offline with no workaround.|The security team confirmed an active intrusion.|
All tenants lost access after the deployment.|Private records are being downloaded by an intruder now.|
Every storefront currently returns an error and nobody can order.
"""),
            "LANTERN": ("high: a single user or one team is blocked on important work, with no workaround", """
One accounting team cannot publish payroll and has no workaround.|I am blocked from submitting today's report.|
Our team alone cannot send orders, and there is no alternate path.|One employee cannot finish a required upload.|
Only the finance team is blocked from closing invoices today.|One warehouse cannot print any shipping labels.|
The export fails for my account and I have no other way to finish.|My team cannot complete the release checklist.|
One regional team cannot submit its required files.|My deadline is today and the upload is blocked.|
Only the support team is blocked from opening tickets, without an alternative.|
I cannot submit a mandatory form and the fallback is unavailable.|
One branch cannot process any transactions, though the other branches work.
"""),
            "PEBBLE": ("routine: cosmetic issues, feature suggestions, documentation, or minor problems with a workaround", """
Could you add a dark theme?|The logo is slightly off center.|Please document this shortcut.|
The tooltip contains a small typo.|Could we sort this list by color?|A button label has inconsistent capitalization.|
The report can still be printed using the menu.|The icon is blurry on my second monitor.|
Can we get a calendar view someday?|The padding around this heading looks uneven.|
Please add an example to the setup guide.|The settings icon looks fuzzy but works.|
The quick print button is odd, but printing through the menu works fine.
"""),
        },
    ),
}

TEACHER_DEMOS = {
    "routing": (
        ("Our credit card was charged for a plan we don't have.", "ORCHID"),
        ("The verification code is going to my old number.", "SLATE"),
        ("The courier left my shipment at a different building.", "MANGO"),
    ),
    "priority": (
        ("The platform is currently unreachable for every customer.", "EMBER"),
        ("Legal cannot upload the signed agreement and has no alternate way.", "LANTERN"),
        ("The help screen uses the wrong shade of blue.", "PEBBLE"),
    ),
}

TEACHER_LABELS = {
    "routing": {"ORCHID": "billing", "SLATE": "account", "MANGO": "shipping"},
    "priority": {"EMBER": "critical", "LANTERN": "blocking", "PEBBLE": "routine"},
}

EXTRA_PRIORITY_TRAIN = {
    "EMBER": (
        "The status page confirms a total loss of service worldwide.",
        "We have evidence someone is exfiltrating production records right now.",
        "The application has stopped accepting requests for all of our clients.",
        "An intruder is using stolen production credentials at this moment.",
        "Every account is seeing the same blank error page and service is unavailable.",
    ),
    "LANTERN": (
        "Our only recruiter cannot send candidate offers today.",
        "One workshop is blocked from completing safety paperwork. Nothing else is affected.",
        "The reservation tool works for everyone except our night shift, which cannot finish.",
        "A single client cannot submit a time-sensitive filing and has no workaround.",
        "Our dispatch office cannot complete today's required sign-off, while other offices can.",
    ),
    "PEBBLE": (
        "The chart preview is awkward, but the exported chart works.",
        "Can the update notes include screenshots?",
        "A redundant separator appears in the menu.",
        "The link is broken on our help page, but the article is easy to find by searching.",
        "The optional shortcut stopped working. The keyboard command still works.",
    ),
}


def teacher_label(url, skill, message):
    _, labels = TASKS[skill]
    names = TEACHER_LABELS[skill]
    rules = "\n".join(f"{names[code]}: {description}" for code, (description, _) in labels.items())
    demonstrations = "\n".join(f"{text} -> {names[code]}" for text, code in TEACHER_DEMOS[skill])
    system = (
        f"Classify the text using these labels. Return the single best code.\n{rules}"
        f"\n\nExamples:\n{demonstrations}"
    )
    prompt = chat_prompt(system, message)
    grammar = "root ::= " + " | ".join(json.dumps(name) for name in names.values())
    body = json.dumps({
        "prompt": prompt, "grammar": grammar, "temperature": 0,
        "n_predict": 12, "cache_prompt": True,
    }).encode()
    request = Request(f"{url.rstrip('/')}/completion", body, {"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        label = json.load(response)["content"].strip()
    return {name: code for code, name in names.items()}.get(label, label)


def examples(skill):
    for label, (_, text) in TASKS[skill][1].items():
        phrases = [phrase.strip() for phrase in text.split("|")]
        assert len(phrases) == 13, (skill, label, len(phrases))
        for index, phrase in enumerate(phrases):
            split = "train" if index < 8 else "valid" if index < 10 else "test"
            yield split, phrase, label
        if skill == "priority":
            for phrase in EXTRA_PRIORITY_TRAIN[label]:
                yield "train", phrase, label


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(url, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for skill, (instruction, _) in TASKS.items():
        skill_dir = directory / skill
        skill_dir.mkdir(exist_ok=True)
        collected = list(examples(skill))
        io_examples = [(message, expected) for split, message, expected in collected if split != "test"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            labels = iter(pool.map(lambda item: teacher_label(url, skill, item[0]), io_examples))
        accepted = {"train": [], "valid": [], "test": []}
        audit = []
        for split, message, expected in collected:
            if split == "test":
                accepted[split].append({"system": instruction, "message": message, "expected": expected})
                continue
            label = next(labels)
            audit.append({"split": split, "message": message, "teacher": label, "expected": expected})
            if label == expected:
                accepted[split].append({"messages": [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": label},
                ]})
        for split, rows in accepted.items():
            if not rows:
                raise RuntimeError(f"No rows survived for {skill}/{split}")
            random.Random(17).shuffle(rows)
            filename = "held-out.jsonl" if split == "test" else f"{split}.jsonl"
            write_rows(skill_dir / filename, rows)
        write_rows(skill_dir / "teacher-audit.jsonl", audit)
        print(skill, {split: len(rows) for split, rows in accepted.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:19879")
    args = parser.parse_args()
    build(args.url, args.directory)
