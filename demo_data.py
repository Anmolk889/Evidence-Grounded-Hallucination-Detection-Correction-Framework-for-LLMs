"""Synthetic DEMO dataset generator.

IMPORTANT: everything produced here is *synthetic demo data* created from the bundled sample knowledge base.
It is meant for smoke-testing, unit tests and quick demonstrations. It is NOT a real-world benchmark, and metrics
computed on it must not be reported as benchmark results.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.retrieval.document_loader import load_documents
from app.utils.helpers import PROJECT_ROOT, split_sentences, write_jsonl

# (document, question, key phrase locating the evidence sentence, SUPPORTED claim, CONTRADICTED claim,
#  UNSUPPORTED claim, wrong value in the contradicted claim, correct value)
FACTS = [
    ("einstein", "Where and when was Albert Einstein born?", "born on 14 March 1879", "Albert Einstein was born in Ulm in 1879.", "Albert Einstein was born in Munich in 1879.", "Albert Einstein was born into a family of musicians.", "Munich", "Ulm"),
    ("einstein", "What did Einstein publish in 1905?", "In 1905 he published", "Albert Einstein published the special theory of relativity in 1905.", "Albert Einstein published the general theory of relativity in 1905.", "Albert Einstein published his 1905 papers in the journal Annalen der Physik.", "general theory", "special theory"),
    ("einstein", "Why did Einstein receive the Nobel Prize in Physics?", "Nobel Prize in Physics for 1921", "Albert Einstein received the Nobel Prize in Physics for his discovery of the law of the photoelectric effect.", "Albert Einstein received the Nobel Prize in Physics for his theory of relativity.", "Albert Einstein was awarded the Copley Medal.", "theory of relativity", "photoelectric effect"),
    ("einstein", "Where did Einstein die?", "died on 18 April 1955", "Albert Einstein died in Princeton in 1955.", "Albert Einstein died in Berlin in 1955.", "Albert Einstein was a violinist in his spare time.", "Berlin", "Princeton"),
    ("fleming_penicillin", "Who discovered penicillin?", "discovered by the Scottish scientist", "Penicillin was discovered by Alexander Fleming.", "Penicillin was discovered by Howard Florey.", "Penicillin was first tested on patients in 1942.", "Howard Florey", "Alexander Fleming"),
    ("fleming_penicillin", "When did Fleming notice the effect of Penicillium?", "noticed in September 1928", "Alexander Fleming noticed the effect of Penicillium in September 1928 in London.", "Alexander Fleming noticed the effect of Penicillium in September 1938 in London.", "Alexander Fleming worked as a bacteriologist at a military hospital.", "1938", "1928"),
    ("fleming_penicillin", "Who shared the 1945 Nobel Prize for penicillin?", "shared the 1945 Nobel Prize", "Fleming, Florey and Chain shared the 1945 Nobel Prize in Physiology or Medicine.", "Fleming, Florey and Chain shared the 1945 Nobel Prize in Chemistry.", "Fleming gave a Nobel lecture warning about antibiotic resistance.", "Chemistry", "Physiology or Medicine"),
    ("marie_curie", "Where was Marie Curie born?", "born Maria Sklodowska", "Marie Curie was born in Warsaw.", "Marie Curie was born in Paris.", "Marie Curie was the youngest of five children.", "Paris", "Warsaw"),
    ("marie_curie", "When did Marie Curie win the Nobel Prize in Chemistry?", "In 1911 she won", "Marie Curie won the Nobel Prize in Chemistry in 1911.", "Marie Curie won the Nobel Prize in Chemistry in 1903.", "Marie Curie founded the Radium Institute in Paris.", "1903", "1911"),
    ("marie_curie", "Who shared the 1903 Nobel Prize in Physics with Marie Curie?", "In 1903 she shared", "Marie Curie shared the 1903 Nobel Prize in Physics with Pierre Curie and Henri Becquerel.", "Marie Curie shared the 1903 Nobel Prize in Physics with Ernest Rutherford.", "Marie Curie developed mobile X-ray units during the First World War.", "Ernest Rutherford", "Pierre Curie and Henri Becquerel"),
    ("eiffel_tower", "Where is the Eiffel Tower located?", "lattice tower", "The Eiffel Tower is located on the Champ de Mars in Paris.", "The Eiffel Tower is located on the Champ de Mars in Lyon.", "The Eiffel Tower receives millions of visitors each year.", "Lyon", "Paris"),
    ("eiffel_tower", "When was the Eiffel Tower built?", "built between 1887 and 1889", "The Eiffel Tower was built between 1887 and 1889.", "The Eiffel Tower was built between 1907 and 1909.", "The Eiffel Tower has been repainted many times.", "1907", "1887"),
    ("eiffel_tower", "What was the Eiffel Tower built for?", "entrance arch", "The Eiffel Tower was built as the entrance arch to the 1889 World's Fair.", "The Eiffel Tower was built as the entrance arch to the 1900 World's Fair.", "The Eiffel Tower was the tallest structure in Europe when it opened.", "1900", "1889"),
    ("eiffel_tower", "How tall is the Eiffel Tower?", "330 metres", "The Eiffel Tower is about 330 metres tall including antennas.", "The Eiffel Tower is about 250 metres tall including antennas.", "The Eiffel Tower has three levels open to visitors.", "250", "330"),
    ("python_language", "Who created Python?", "created by the Dutch", "Python was created by Guido van Rossum.", "Python was created by Linus Torvalds.", "Python was created as a successor to the ABC language.", "Linus Torvalds", "Guido van Rossum"),
    ("python_language", "When was Python first released?", "first public release", "The first public release of Python appeared in February 1991.", "The first public release of Python appeared in February 1995.", "Python is widely used in data science.", "1995", "1991"),
    ("python_language", "What is Python named after?", "named after the British comedy", "Python is named after the British comedy group Monty Python.", "Python is named after the snake.", "Python includes a large standard library.", "snake", "Monty Python"),
    ("python_language", "When was Python 3.0 released?", "Python 3.0 was released", "Python 3.0 was released in December 2008.", "Python 3.0 was released in December 2012.", "Python 3.0 changed print into a function.", "2012", "2008"),
    ("apollo_11", "When did the lunar module land on the Moon?", "lunar module Eagle landed", "The lunar module Eagle landed on the Moon on 20 July 1969.", "The lunar module Eagle landed on the Moon on 21 July 1969.", "The Apollo 11 astronauts collected lunar rock samples.", "21 July", "20 July"),
    ("apollo_11", "Who was the first person to walk on the Moon?", "became the first person", "Neil Armstrong was the first person to walk on the lunar surface.", "Buzz Aldrin was the first person to walk on the lunar surface.", "Neil Armstrong later became a university professor.", "Buzz Aldrin", "Neil Armstrong"),
    ("apollo_11", "Who stayed in lunar orbit during Apollo 11?", "remained in lunar orbit", "Michael Collins remained in lunar orbit aboard the command module Columbia.", "Buzz Aldrin remained in lunar orbit aboard the command module Columbia.", "Michael Collins was born in Rome.", "Buzz Aldrin", "Michael Collins"),
    ("apollo_11", "Where was Apollo 11 launched from?", "launched on 16 July 1969", "Apollo 11 was launched from the Kennedy Space Center in Florida.", "Apollo 11 was launched from Vandenberg in California.", "Apollo 11 was watched on television by millions of people.", "Vandenberg", "Kennedy Space Center"),
    ("isaac_newton", "When did Newton publish the Principia?", "In 1687 he published", "Isaac Newton published the Principia in 1687.", "Isaac Newton published the Principia in 1697.", "Isaac Newton held the Lucasian professorship at Cambridge.", "1697", "1687"),
    ("isaac_newton", "Where was Isaac Newton born?", "born on 4 January 1643", "Isaac Newton was born at Woolsthorpe in Lincolnshire, England.", "Isaac Newton was born at Cambridge in Cambridgeshire, England.", "Isaac Newton attended the King's School in Grantham.", "Cambridge", "Woolsthorpe"),
    ("isaac_newton", "What did Newton's Principia set out?", "three laws of motion", "Newton's Principia set out three laws of motion and the law of universal gravitation.", "Newton's Principia set out four laws of motion and the law of universal gravitation.", "Newton's Principia was written in Latin.", "four", "three"),
    ("isaac_newton", "Who developed calculus independently of Newton?", "independently of Gottfried Leibniz", "Isaac Newton developed calculus independently of Gottfried Leibniz.", "Isaac Newton developed calculus independently of Blaise Pascal.", "Isaac Newton wrote extensively on alchemy.", "Blaise Pascal", "Gottfried Leibniz"),
    ("isaac_newton", "When did Isaac Newton die?", "Newton died on 20 March 1727", "Isaac Newton died in 1727.", "Isaac Newton died in 1750.", "Isaac Newton was buried in Westminster Abbey.", "1750", "1727"),
    ("mount_everest", "What is the official height of Mount Everest?", "official height", "Mount Everest has an official height of 8,848.86 metres.", "Mount Everest has an official height of 9,100 metres.", "Mount Everest attracts hundreds of climbers each year.", "9,100", "8,848.86"),
    ("mount_everest", "Who first climbed Mount Everest?", "first confirmed ascent", "The first confirmed ascent of Mount Everest was made in 1953 by Edmund Hillary and Tenzing Norgay.", "The first confirmed ascent of Mount Everest was made in 1963 by Edmund Hillary and Tenzing Norgay.", "Edmund Hillary was knighted after the ascent.", "1963", "1953"),
    ("mount_everest", "Where is Mount Everest?", "lies in the Himalayas", "Mount Everest lies in the Himalayas on the border between Nepal and China.", "Mount Everest lies in the Andes on the border between Nepal and China.", "Mount Everest is one of the Seven Summits.", "Andes", "Himalayas"),
]


def _kb_sentences(kb_dir: Path) -> Dict[str, List[str]]:
    docs = load_documents(kb_dir)
    return {d.document: split_sentences(d.text) for d in docs}


def build_demo_records(kb_dir: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """One SUPPORTED, one CONTRADICTED and one UNSUPPORTED claim per fact, each paired with its evidence sentence(s)."""
    kb_dir = Path(kb_dir) if kb_dir else PROJECT_ROOT / "data" / "knowledge_base"
    sents = _kb_sentences(kb_dir)
    records: List[Dict[str, Any]] = []
    for fid, (doc, question, key, sup, con, uns, wrong, right) in enumerate(FACTS):
        if doc not in sents:
            continue
        target = next((s for s in sents[doc] if key in s), None)
        if target is None:
            continue
        first = sents[doc][0]
        context = target if first == target else f"{first} {target}"
        for label, claim in (("SUPPORTED", sup), ("CONTRADICTED", con), ("UNSUPPORTED", uns)):
            records.append(
                {
                    "id": f"demo-{fid:02d}-{label[:3]}",
                    "fact_id": fid,
                    "question": question,
                    "context": context,
                    "response": claim,
                    "claim": claim,
                    "label": label,
                    "source_doc": doc,
                    "wrong_value": wrong if label == "CONTRADICTED" else "",
                    "correct_value": right if label == "CONTRADICTED" else "",
                    "synthetic": True,
                    "dataset": "SYNTHETIC_DEMO (not a real benchmark)",
                }
            )
    return records


def build_e2e_examples(kb_dir: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """Responses that mix one correct and one wrong claim, used for end-to-end / correction evaluation (synthetic)."""
    recs = build_demo_records(kb_dir)
    by_fact: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for r in recs:
        by_fact.setdefault(r["fact_id"], {})[r["label"]] = r
    examples: List[Dict[str, Any]] = []
    for fid, group in sorted(by_fact.items()):
        if not {"SUPPORTED", "CONTRADICTED"} <= set(group):
            continue
        sup, con = group["SUPPORTED"], group["CONTRADICTED"]
        examples.append(
            {
                "id": f"e2e-{fid:02d}",
                "fact_id": fid,
                "question": con["question"],
                "response": f"{con['claim']} {sup['claim']}" if fid % 2 else f"{sup['claim']} {con['claim']}",
                "supported_claim": sup["claim"],
                "wrong_claim": con["claim"],
                "wrong_value": con["wrong_value"],
                "correct_value": con["correct_value"],
                "source_doc": con["source_doc"],
                "synthetic": True,
            }
        )
    return examples


def build_retrieval_eval(kb_dir: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """Queries (the demo questions and the claims) paired with the document that contains the answer."""
    items: List[Dict[str, Any]] = []
    for r in build_demo_records(kb_dir):
        if r["label"] == "SUPPORTED":
            items.append({"query": r["question"], "relevant_docs": [r["source_doc"]], "synthetic": True})
            items.append({"query": r["claim"], "relevant_docs": [r["source_doc"]], "synthetic": True})
    return items


def split_by_fact(records: List[Dict[str, Any]], seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.2) -> Dict[str, List[Dict[str, Any]]]:
    """Train/validation/test split grouped by fact so that the three claims of one fact never leak across splits."""
    import random

    ids = sorted({r["fact_id"] for r in records})
    random.Random(seed).shuffle(ids)
    n_test = max(1, int(len(ids) * test_frac))
    n_val = max(1, int(len(ids) * val_frac))
    test_ids, val_ids = set(ids[:n_test]), set(ids[n_test : n_test + n_val])
    out = {"train": [], "validation": [], "test": []}
    for r in records:
        key = "test" if r["fact_id"] in test_ids else "validation" if r["fact_id"] in val_ids else "train"
        out[key].append(r)
    return out


def write_demo_files(processed_dir: Optional[str | Path] = None) -> Dict[str, Path]:
    processed = Path(processed_dir) if processed_dir else PROJECT_ROOT / "data" / "processed"
    paths = {
        "demo_dataset": write_jsonl(build_demo_records(), processed / "demo_dataset.jsonl"),
        "demo_e2e": write_jsonl(build_e2e_examples(), processed / "demo_e2e.jsonl"),
        "demo_retrieval_eval": write_jsonl(build_retrieval_eval(), processed / "demo_retrieval_eval.jsonl"),
    }
    (processed / "DATASET_NOTICE.md").write_text(
        "# Synthetic demo data\n\nThe `demo_*.jsonl` files are **synthetic**. They were generated by `app/utils/demo_data.py` from the bundled "
        "sample knowledge base and are meant for smoke tests and demonstrations only. They are **not** a real-world benchmark; "
        "do not report metrics computed on them as benchmark results. Use RAGTruth (see the Colab notebook) for real evaluation.\n",
        encoding="utf-8",
    )
    return paths
