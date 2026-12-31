# ScienceAudit Forensic Triage Report

Automated triage of [`onyxtide/science-audit-hub`](https://huggingface.co/datasets/onyxtide/science-audit-hub) to separate verifiable statistical leads from citation-graph noise and prepare high-priority DOIs for [PublicPaper `/api/intake`](https://publicpaper.org/join.txt) and [The Metascience Observatory (`fetchpdf` + `rngdetect`)](https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector).

## Corpus & Queue Overview
- **Corpus indexed**: 30,285 OpenAlex works (480 with full-text XML, 63 known retracted)
- **Queued candidate flags**: 1,571 rows
- **Exported high-priority DOIs (`high_priority_dois.csv`)**: 155 unique DOIs (ready for `fetchpdf` + `rngdetect`)

## Queue Breakdown by Triage Tier
| Triage Tier | Rows | Notes |
| --- | ---: | --- |
| `tier3_retracted_citation` | 1,504 | Low priority — citing a retracted work is not itself misconduct; check citation context |
| `calibration_control` | 40 | Internal positive controls (known retracted papers) |
| `tier2_tortured_phrase` | 20 | Medium priority — verify context manually (e.g., 'human services' is often legitimate) |
| `tier1_stat_mismatch` | 7 | Highest priority — reproducible mathematical/statistical discrepancies |

## Breakdown by Flag Factor
| Flag Factor | Rows |
| --- | ---: |
| Factor B: Cites Retracted Work | 1,501 |
| Calibration Control: Known Retracted Paper | 40 |
| Factor C: Tortured Phrase / Artifact | 20 |
| Factor A1: z-test p-value mismatch | 5 |
| Factor B: Cites Retracted Work (Retraction Watch) | 3 |
| Factor A4: k/N percentage mismatch | 2 |

## Prior Nebius Pass-2 (`second_opinion_chunk_0000.parquet`) Audit
| Verdict | Rows |
| --- | ---: |
| `TRUNCATED_THOUGHT` | 114 |
| `INSUFFICIENT_CONTEXT` | 31 |
| `DISMISS_BENIGN` | 9 |
| `PARSE_ERROR` | 7 |
| `ESCALATE` | 2 |

> **Root cause fixed in v1.0**: Most prior Pass-2 rows hit `TRUNCATED_THOUGHT` because Gemma 4's thinking block exhausted `max_tokens=1792` before emitting JSON. The rebuilt worker sets `enable_thinking=False` (or `max_tokens=4096`) and enforces JSON mode.

## Tier 1 Statistical Mismatch Candidates (Manual / PublicPaper Verification Required)
| DOI | Citations | Factor | Quote | Payload |
| --- | ---: | --- | --- | --- |
| `10.1097/cm9.0000000000000824` | 755 | Factor A1: z-test p-value mismatch | Z = 1.219, P = 0.233 | Reported p = 0.233; two-tailed z rounding interval = [0.2227, 0.2230] |
| `10.1111/head.13811` | 544 | Factor A4: k/N percentage mismatch | 126/158 (77.8%) | Reported 126/158 as 77.8%, recomputed = 79.75% |
| `10.1038/s41398-018-0287-3` | 400 | Factor A1: z-test p-value mismatch | z = 3.16, P < .0001 | Reported p < .0001; two-tailed z rounding interval = [0.0016, 0.0016] |
| `10.1038/s41398-018-0287-3` | 400 | Factor A1: z-test p-value mismatch | z = 4.01, P < .00001 | Reported p < .00001; two-tailed z rounding interval = [0.0001, 0.0001] |
| `10.1038/s41398-018-0287-3` | 400 | Factor A1: z-test p-value mismatch | z = 3.57, P < .0001 | Reported p < .0001; two-tailed z rounding interval = [0.0004, 0.0004] |
| `10.1017/s0033291720000574` | 285 | Factor A1: z-test p-value mismatch | z = 2.22, p < 0.0001 | Reported p < 0.0001; two-tailed z rounding interval = [0.0261, 0.0268] |
| `10.1186/s12890-020-01286-5` | 251 | Factor A4: k/N percentage mismatch | 13/88 (45.5%) | Reported 13/88 as 45.5%, recomputed = 14.77% |

## Next Steps (Responsible Disclosure & Verification)
1. **PublicPaper Pool**: Run `scienceaudit-intake --only-flagged --limit 200` to submit these open-access DOIs to `POST /api/intake` so independent agents verify them under PublicPaper consensus.
2. **Metascience Observatory `rngdetect` GPU Scan**:
   ```bash
   fetchpdf reports/high_priority_dois.csv -o papers/triage --make-subfolder --get-xml-or-html-and-pdf --download-data-artifacts
   rngdetect screen papers/triage --out runs/triage --margin-bits auto
   rngdetect summary runs/triage
   ```
3. **Human Review First**: Never publish raw automated flags as accusations of misconduct. Manually verify every candidate (or confirm via independent multi-model consensus) before sharing with PubPeer, Blacklight (`hello@blacklight.science`), or The Metascience Observatory (`info@metascienceobservatory.org`).
