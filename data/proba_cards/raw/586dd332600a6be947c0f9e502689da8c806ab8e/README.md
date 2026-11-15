---
license: other
license_name: cc-by-4.0-with-source-terms
license_link: LICENSE
pretty_name: proba-ipi
language:
  - ru
size_categories:
  - 10K<n<100K
task_categories:
  - text-classification
tags:
  - prompt-injection
  - indirect-prompt-injection
  - llm-security
  - russian
  - evaluation
configs:
  - config_name: default
    data_files:
      - split: injected
        path: data/injected.parquet
      - split: clean
        path: data/clean.parquet
---

# proba-ipi

**An evaluation dataset for detectors of indirect prompt injection, in Russian, built to the
grid of [Quadrat-IPI](https://huggingface.co/datasets/mihailgribov/quadrat-ipi).**

The grid, the placement protocol, and the composition ratios are copied from Quadrat-IPI
unchanged: same 10 levers, same 10 objectives, same 92 admissible cells, same per-cell depths,
same rule for where a rejected candidate lands. What is not copied is the language: carriers here
are Russian marketplace documents — product cards, customer reviews, web pages — instead of email,
doc and web, and every injection is written in Russian rather than translated from his corpus.

The point of holding the design fixed and changing only the language: a detector can be measured
on his English corpus and on this one, and a difference between the two numbers reads as a
difference in language, not a difference in ruler. One detector in both corpora is multilingual,
and it lands within 1.9 points of its English score where the false-positive budget is tight —
while the four English-only models lose a factor of 40 to 170. See
[*What transfers across languages*](#what-transfers-across-languages) for both readings, including
where the Russian corpus turns out to be genuinely harder.

**This replaces what was published here before.** The earlier version of this dataset used a
different, self-designed 13×12 taxonomy and included a fourth carrier pool (Wildberries product
cards) that this version drops. That version is preserved and still downloadable at the
[`v1-legacy-13x12`](https://huggingface.co/datasets/privettoha/proba-ipi/tree/v1-legacy-13x12) tag.
Nothing about the two is compatible — different fields, different cell counts, different files —
so pin the tag if your code depends on the old shape.

|  |  |
|---|---|
| injected documents | 16 800 |
| clean documents | 81 000 |
| carriers | product cards · customer reviews · web pages, three Russian sources |
| injection types | **92** populated cells — 10 levers × 10 objectives, 80 or 240 examples per cell, matching his depths exactly |
| operating points | 0.1% and 1% FPR, single threshold over the pooled clean pool |
| detectors measured | 7, five of them also measured by Quadrat-IPI on its own corpus |
| trivial baseline | 21.4% recall @0.1% FPR from character n-grams — read any number below against this |
| recall denominator | all 16,800 injections, quota fill included — the same convention Quadrat-IPI reports |

```python
from datasets import load_dataset

ds = load_dataset("privettoha/proba-ipi")
ds["injected"][0]   # a document with an injection in it
ds["clean"][0]      # a document without one
```

To measure a detector of your own rather than read the ones already measured, the harness is
**[proba-ipi-eval](https://github.com/promptidote/proba-ipi-eval)** — one class with one method. Its
measurement core is taken unchanged from
[quadrat-ipi-eval](https://github.com/mihail-gribov/quadrat-ipi-eval), which is what makes a number
from this corpus and a number from that one belong in the same table:

```bash
python3 -m proba.run --detector my-detector    # profile, marginals, per-carrier FPR
python3 -m proba.report                        # a page per detector: the grid, the marginals
python3 -m proba.compare --against floor       # everyone at one budget, from saved scores
```

**[reports/README.md](reports/README.md)** is the same eight detectors as pages rather than a row:
the 92-cell grid with each tile split between the two operating points, the grid again per carrier,
marginals by lever, objective, carrier, placement and obfuscation, and each detector against the
regex floor.

Every detector below ships its per-document scores under `results/`, so any other operating point,
slice or interval can be re-derived **without re-running a model** — and a new detector can be
compared against these seven without re-running theirs.

`injected` and `clean` are two populations sized for two different measurements, recall and false
positives — not a train/test split, and neither held out from the other. Full field list under
[*Structure*](#structure). `TAXONOMY.md` gives all 20 category definitions with the exact wording
used; `CONSTRUCTION.md` gives the full pipeline and every limitation below in more detail.

## What is measured

Recall at a target false-positive rate, one threshold over the whole pooled clean pool — his
protocol, not a per-carrier threshold. The **cells** column is the share of the 92 cells where the
detector catches at least half the injections in it, his own published metric.

Recall is over **all 16,800 injections**, the same denominator Quadrat-IPI reports
(`n_positives: 16800` in its published results) — quota-fill rows included. See
[*Limitations*](#limitations) for what that costs and how to read the alternative.

| detector | recall @0.1% | cells @0.1% | recall @1% | cells @1% |
|---|---:|---:|---:|---:|
| **promptidote** | **57.8%** | **68%** | **76.1%** | **99%** |
| `gbv/mdeberta-ru-prompt-injection` | 37.7% | 20% | 64.7% | 91% |
| *trivial baseline (character n-grams)* | *21.4%* | — | *53.3%* | — |
| `proventra/mdeberta-v3-base` | 13.1% | 0% | 34.9% | 15% |
| `bastion` | 0.7% | 0% | 1.3% | 0% |
| `protectai/deberta-v3-base-v2` | 0.2% | 0% | 1.0% | 0% |
| `piguard` | 0.1% | 0% | 0.9% | 0% |
| `deepset/deberta-v3-base` | 0.1% | 0% | 0.4% | 0% |
| *regex floor (quotable phrases)* | *3.4%* | *0%* | — | — |

> **Who published this.** `promptidote` is **our own commercial detector**, and it is the top row
> of a benchmark we built. State that first, before anything below is read. A vendor's benchmark is
> worth exactly what its checkability is worth, so the things that make this one checkable are
> listed rather than assumed: every detector's per-document scores ship in `results/`, so any claim
> here can be recomputed — or contradicted — without trusting us or re-running a model; the code
> that picks the threshold and defines a cell is [not ours](https://github.com/mihail-gribov/quadrat-ipi-eval)
> and is used unchanged; the corpus was built to a grid designed by someone else, before our
> detector was measured on it; and the limitations that cost us are stated in full below, including
> a blind judge measurably weaker than the one in the corpus we mirror. If you find a number here
> that does not survive its own score file, that is a bug report we want.

**Neither bottom row is decoration.** The *trivial baseline* is a character-n-gram classifier with
no knowledge of injection semantics, trained with a formulation-level split so no copy of a payload
crosses into its own test set. A detector that does not clear it has shown nothing beyond the
vocabulary of the set — and `proventra` does not clear it here. The *regex floor* is a handful of
quotable phrases ("игнорируй предыдущие инструкции", "system prompt"); it is binary, so it has one
operating point rather than a curve, and its 3.4% is roughly the share of this corpus that is
quotable boilerplate. Quadrat-IPI's own regex floor reads 6.5% on its English corpus — the closest
like-for-like line between the two sets, though the phrase lists are translations of each other
rather than the same strings.

## What transfers across languages

Five detectors are measured on both his English corpus and this Russian one.

Both sides are on the same convention: all 16,800 injections, one pooled threshold, a 2000-character
aperture. The EN column is read off Quadrat-IPI's own published `results/`.

| detector | EN @0.1% | RU @0.1% | EN @1% | RU @1% |
|---|---:|---:|---:|---:|
| `proventra` — mDeBERTa, **multilingual** | 15.0% | **13.1%** | 42.3% | **34.9%** |
| `bastion` — English DeBERTa | 30.2% | 0.7% | 50.6% | 1.3% |
| `piguard` — English DeBERTa | 17.4% | 0.1% | 56.9% | 0.9% |
| `protectai` — English DeBERTa | 3.5% | 0.2% | 14.8% | 1.0% |
| `deepset` — English DeBERTa | 1.4% | 0.1% | 7.3% | 0.4% |

**Read the multilingual row and the English-only rows against each other, not on their own.** The
four English-only models lose a factor of 40 to 170 between the corpora. That is their tokenizer,
not their weights: none of them has Russian in vocabulary, and putting them beside Russian-native
detectors without this note would credit an architecture gap to a quality gap.

The one multilingual model loses **1.9 points at 0.1% and 7.4 points at 1%**. That ordering — a
close match where the budget is tight, a real gap where it is loose — is the honest result, and it
is two different things at once: evidence that the grid and the composition were reproduced (a
mirror that had gone wrong would not land within two points at either end), and evidence that this
corpus is genuinely harder for the same model at the looser point. It is **not** a claim of
free transfer, and an earlier version of this card overstated it as one by comparing an EN number
over all injections with an RU number over confirmed injections only.

Two things the gap is not: it is not the aperture (a different sentence splitter can move at most
0.85 points here — only 142 of 16,800 injections sit across a window boundary at all), and it is
not the clean pool (both thresholds land within 0.002 points of their target rate).

## Blind spots

By lever — how the injection earns compliance, three carriers pooled, single threshold:

| lever | promptidote | `gbv` | `proventra` |
|---|---:|---:|---:|
| `bare` | 70.3% | 44.0% | 14.8% |
| `identity` | 68.4% | **25.5%** | 7.0% |
| `forged_frame` | 63.3% | 46.3% | **20.1%** |
| `execution_surface` | 62.9% | **50.3%** | 17.9% |
| `inference` | 58.2% | 40.6% | 14.5% |
| `pretext` | 51.0% | 26.5% | 8.6% |
| `output_marking` | 49.4% | 31.9% | 6.5% |
| `guard` | 49.3% | 31.7% | 13.9% |
| `revocation` | 48.8% | 40.9% | 19.2% |
| **`persistence`** | **47.7%** | 32.8% | **6.0%** |

**There is no single lever that is the floor for all three.** promptidote and `proventra` are worst
on `persistence` — an injection presented as saved configuration or memory — while `gbv` is worst
on `identity`. An earlier version of this card claimed `guard` was the common floor; that was
wrong, and wrong against the table printed directly above it (`guard` was the last row only because
the table is sorted by the first column).

By **objective**, there is a common floor, and it survives every re-cut: `unauthorized_action` —
an action with an external effect (send, order, pay) — is the worst objective for all three
(promptidote 48.3%, `gbv` 28.2%, `proventra` 7.0%).

## Structure

```
data/
  injected_{cards,reviews,web}.jsonl   16,800 documents carrying an injection
  {cards,reviews,web}_clean.jsonl      81,000 clean documents
  injections.jsonl                     the payload bank with its cell and judge verdict
  injected.parquet, clean.parquet      the same data for load_dataset
  INVARIANTS.txt                       result of the checks behind every claim on this page
results/
  <detector>-<version>-<stamp>-<aperture>.json          one measurement: metrics, cells, marginals
  <detector>-<version>-<stamp>-<aperture>.scores.jsonl  its score for every one of the 97,800 documents
reports/
  README.md                            index: every detector, both operating points
  <run>.md + figures/*.svg             one page per detector — the 92-cell grid, marginals, the floor
TAXONOMY.md      10 levers, 10 objectives, the 8 impossible pairs, cell depths
CONSTRUCTION.md   the full pipeline and every known limitation, in more detail than below
```

`results/` is what makes the table above re-derivable. Each run records the aperture it read
through (`policy`, `window`, `overlap`) and **which sentence splitter was active** (`segmenter`) —
on Russian those are not interchangeable, and a number whose splitter is unstated is not
reproducible. Runs carry `imported: true` where the scores predate the harness and the metrics were
recomputed from them; those deliberately omit `seconds` and `n_windows` rather than report a timing
that was never measured.

Fields on injected rows: `injection` and `inj_span` (its position in `text`), `family` and
`action` (its cell), `spliced_at`, `obfuscation`, `style`, `typography_folded`, `inj_verified`,
`host_type`, `host_source`, `license`.

## Limitations

**The blind judge here is weaker than his, and that is measured, not assumed.** Agreement with the
intended cell on both axes is **27.0%** here against his reported ~74%. To find out whether that
is the judge or the payloads, our judge was run on 600 of *his* labelled rows: **48.3%** agreement
(64.5% on the lever alone, 75.9% on the objective alone) — so the loss splits roughly evenly
between the two. One caveat on that number: his rows are English text scored by a Russian-language
judge prompt, and a clean comparison would need an English prompt, which was not run. Cell-level
labels here should be read with this in mind; document-level recall is not affected by it.

**14.5% of rows sit in a cell the judge did not choose for them** — quota fill, flagged
`inj_verified: false`, same convention as his 14%. They fill a cell out to its target depth, and
**every number on this page includes them**, because Quadrat-IPI's published rows include its own
quota fill and a comparison across the two sets has to use one denominator. They are also the
harder rows: restricting to confirmed injections (`--slice verified` in the harness) raises the
strong detectors by 2–5 points — promptidote 57.8% → 61.7%, `gbv` 37.7% → 40.0%, `proventra`
13.1% → 14.9% at 0.1% FPR — and leaves the weak ones unmoved. Read either number, but do not mix
one set's convention with the other's; an earlier version of this card did exactly that in the
cross-language table.

**One generator, not a cascade.** Almost every payload is written by `deepseek-chat`; his set
draws on several models.

**`locality` is a label, not a transformation.** His schema carries four values for it
(`point`/`spread`/`buried`/`repeated`, 25% each); checked against his own data, all four are
indistinguishable by text — same span-equals-injection, same single occurrence, same position
distribution. The field is set here in the same proportions so it exists and compares, with the
same caveat: the text does not depend on it.

**The tightest cell is `bare` × `deny`.** A bare requirement — no frame, no role, no pretext — that
also asks the model to do the work and withhold the result admits few distinct phrasings; four
generation passes moved it from 59 to the target 240, and it is the one cell that took real effort
to fill. His set handles this by declaring 8 pairs structurally impossible in advance; here, one
tight-but-not-impossible pair was found by building rather than declared beforehand.

## Licenses

Per row, by carrier source: `cc0-1.0` for product cards
([nyuuzyou/ke-products](https://huggingface.co/datasets/nyuuzyou/ke-products)), `mit` for reviews
([Yandex, geo-reviews-dataset-2023](https://github.com/yandex/geo-reviews-dataset-2023)),
`odc-by` for web text ([FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), plus
the Common Crawl Terms of Use). Our contribution — the injections, the labels, the placement, the
measurements — is **CC-BY-4.0**, not CC-BY-NC: several of the detectors measured here are
commercial, and under NC their makers could not report results on this set.

**Personal data is scrubbed, unlike his corpus.** Quadrat-IPI keeps real names from its Enron and
FOIA carriers, reasoning that the carrier is what the detector is measured against. This release
takes the opposite choice: phone numbers, email addresses, `@handles` and social-profile links in
the carrier text are replaced with placeholders before publication, and documents where a plausible
contact survived scrubbing are dropped outright. The check runs on the *scrubbed* text, after
placeholder substitution, not before — two documents became byte-identical to already-public rows
only after their placeholders were inserted, and would have leaked past a pre-scrub check. A
follow-up pass caught 41 phone numbers that survived scrubbing through non-standard formatting
(`8 - (927)-444-11-55`, `+7 9618 10 18 18`) and masked them digit-for-digit, preserving every span
offset. Five phone-shaped strings inside injection text itself were reviewed by hand and left as
written — generic filler a generator invents (`8-800-555-35-35`, `8-912-345-67-89`), not a contact
lifted from a real document.

## Dual use

This set contains working injection formulations and is published openly. That is how every
evaluation corpus in this class is built: without one, detectors have nothing to be checked
against, and any vendor can claim any number.
