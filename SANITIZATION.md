# Sanitized public copies of the raw records

The raw logs and result files of this repository record the absolute paths of the machines
they were made on. Those paths contained the local account names of the person who ran the
measurements. In this release the account names are replaced by placeholders. Nothing else
in any file was changed.

## What was replaced

| In the original records | In the public copies | Machine |
|---|---|---|
| `/Users/<first account name>` | `/Users/user1` | Apple M4 Pro, July 2026 |
| `/Users/<second account name>` | `/Users/user2` | Apple M5 laptop, November 2026 |

The same names inside a path written with dashes (`-Users-<name>-`, five occurrences in
five July result files) are replaced in the same way. Paths of the Kaggle session
(`/kaggle/working/...`) and of the CI runner (`/home/runner/...`) are unchanged.

- 9,870 occurrences in 1,668 files, all under `results/`: 387 JSON files and 1,281 logs.
- The names occurred only inside file paths; there was no occurrence outside one.
- The replacement was made by `scripts/sanitize_paths.py`, on bytes, with
  `python scripts/sanitize_paths.py --name <first name>=user1 --name <second name>=user2`.
  `--check` reports without writing and is how the result was verified.
- Verification: every file of the sanitized tree was compared with the original. 1,668
  files differ, and each differs only by these replacements. No measured value, timestamp,
  command-line flag, hash of a model or image, or line of any log changed otherwise.
- The analysis was rerun on the sanitized copies: `scripts/followup_analysis.py`,
  `scripts/finalization_analysis.py` and `paper_tables/gen_numbers.py` reproduce every number
  and table row of the manuscript (`paper_tables/README.md`).

## Consequences to know about

**File hashes.** The SHA-256 of a sanitized file differs from that of its original. Hashes
of model files, images and embedding dumps recorded inside result files are unaffected,
because those files do not contain a path. One result file records hashes of logs that
were sanitized: `results/20261115-115033_warm_server_timing_p3_textvqa_m4_cpu.json` gives the
SHA-256 of six server logs as they were when it was written. Those recorded values are left
as they are; the public copies of the six logs have these hashes:

| File | Recorded (original) | Public copy |
|---|---|---|
| `results/raw/p3_textvqa_m4_cpu_keep1_server.log` | `d7637b0edccfc9f0ffe5c3d30dbe734f82720ae5b08fb3d38da8568f1860cbd4` | `a818bd6e29d572326ad7927f4e11d2f479aaafda622bbf8dffe5700e7793534c` |
| `results/raw/p3_textvqa_m4_cpu_keep0.75_server.log` | `ce2407d3fa9ec6d7f61ae86c77a416f0f4f49bae207c9342aa78296a063ab088` | `6779226af410939e9f85c27615b84448985935a348c85d529076106ebdf24604` |
| `results/raw/p3_textvqa_m4_cpu_keep0.5_server.log` | `67c4da76568d88c917e8ba43b4cb8269347a8382b89fa9760d2ddb8cf6a6e986` | `2216216a93d7f1a319fe09823f41f99127f3fdbe88543cd9d4fd9ebc79cc1df1` |
| `results/raw/p3_textvqa_m4_cpu_keep0.25_server.log` | `ba1ce9f077eaff3c4f330798163632502bbb45b000e02e372c604452dad214dd` | `bf4e1d7e8782e006ea609a73cce64025c5444e7aa1f7d5175275daf7291c55c8` |
| `results/raw/p3_textvqa_m4_cpu_keep0.1_server.log` | `41bf8c5cb562a0436d76646d320f644a316eac76be57f3782ce5fd7b4fdbb449` | `0501bf00be0219836c1c625e5b593b5116b7b7b687fbae4d854609971e4670da` |
| `results/raw/p3_textvqa_m4_cpu_keep0.05_server.log` | `e1eb353b025344b5f5da00b0a07ecf1d62e49e5878e123d91b3f66357d8bdbc1` | `327f545e606ad0bcea9a886751ae7e6b935b5439413ca2a6529448b34671a283` |

**Commits.** The 25 commits made after release v1.0.1 and before this note were recreated,
one for one, so that each contains the sanitized files. Author, committer, dates and
messages are those of the original commits, with one change to the messages: a line that
linked to a private assistant session was removed (the `Co-Authored-By` lines that name the
AI model are kept). The hashes of the recreated commits therefore differ from those of the
originals, and the commit hashes cited in `NOTES.md` were updated to the public ones.

**What the recreated commits do and do not show.** They were created on 2 December 2026.
Their author and committer dates are copies of the dates of the original commits. They
show the order and the times that the author's original history records, but they are not
independent evidence of them. The evidence for the order of predictions and data is the
original commits, which the author keeps privately together with dated backups. Those
dates, too, were set by the author's own machine: no design or prediction of this project
was registered with a third party.

| Public commit | Original (private) | Author date | Subject |
|---|---|---|---|
| `7ff1f1e` | `e990b34` | Thu Nov 26 22:15:07 2026 +0300 | Checkpoint: November 2026 measurements, analysis and hardeni |
| `2f7ffca` | `3fb7f48` | Thu Nov 26 22:27:26 2026 +0300 | Amendment 15: second fork build (random baseline, encoder sy |
| `66b9635` | `4f80850` | Thu Nov 26 22:30:34 2026 +0300 | Amendment 16: design and predictions of timing session P17 ( |
| `e76fbcf` | `d2b5fd9` | Thu Nov 26 22:31:18 2026 +0300 | Amendment 17: random-selection baseline (E1) design, seeds a |
| `f8395fb` | `e31a8c5` | Thu Nov 26 22:36:18 2026 +0300 | Gate results of Amendment 15 (new build reproduces the old o |
| `8719f3b` | `d3d2f87` | Thu Nov 26 22:40:36 2026 +0300 | Amendment 19: prepare E3 (Kaggle T4, CUDA graphs on/off) and |
| `a59e8d7` | `b641086` | Thu Nov 26 22:47:34 2026 +0300 | Amendment 18: design and predictions of P18 (E2 replication, |
| `b77f9de` | `6cd1af6` | Fri Nov 27 01:17:17 2026 +0300 | Results of P17 (Amendment 16): Metal fresh-process encoder c |
| `b90368f` | `29b3226` | Fri Nov 27 01:20:50 2026 +0300 | Amendment 18 deviation: E7 reduced to fixes-only current mas |
| `3fa4ecf` | `de25c0e` | Fri Nov 27 01:23:59 2026 +0300 | Add the row/session/encoder-time provenance table and its ge |
| `2570ce5` | `0cb8d37` | Fri Nov 27 01:32:06 2026 +0300 | Figure 1: Metal fresh-process prefill with the logged encode |
| `84e8f5c` | `718cf48` | Fri Nov 27 01:34:10 2026 +0300 | Add third-party notices and a fetch script for the COCO phot |
| `96745ee` | `6e1325e` | Fri Nov 27 01:38:53 2026 +0300 | README: Metal fresh-process values with the validated logged |
| `392e472` | `12ee296` | Fri Nov 27 01:49:46 2026 +0300 | P18 driver cells (E6 BakLLaVA, reduced E7) and E6 accuracy s |
| `faa7d23` | `af7364a` | Fri Nov 27 08:52:37 2026 +0300 | E1 random-baseline results and analysis; E6 gate failed (Bak |
| `d135916` | `0213ac9` | Fri Nov 27 08:54:42 2026 +0300 | Prepare v2.0.0: release notes draft and CITATION.cff (not re |
| `f6ffd82` | `47fef04` | Fri Nov 27 08:57:49 2026 +0300 | Finalization analysis: P18 replication and current-master se |
| `c795b24` | `3da1af8` | Fri Nov 27 10:22:39 2026 +0300 | Results of P18: sync test replicated; both fixed-cost source |
| `3874a0a` | `68da84c` | Fri Nov 27 10:25:30 2026 +0300 | README: random baseline and validation runs of 26-27 Novembe |
| `3045c7a` | `c4621fe` | Fri Nov 27 10:31:03 2026 +0300 | NOTES: correct the times in the headings of 26-27 November e |
| `c84886d` | `66a6db5` | Fri Nov 27 10:34:23 2026 +0300 | Regenerated figures (final build) |
| `64aad9c` | `625afa0` | Fri Nov 27 10:36:00 2026 +0300 | Provenance table including the P18 cells |
| `9cce79e` | `18649de` | Fri Nov 27 10:43:08 2026 +0300 | Final build: regenerated figures and T4 notebook |
| `b09baa8` | `6976a20` | Fri Nov 27 11:47:38 2026 +0300 | Close the research phase: P100 and TTFT terminology, licensi |
| `aec4e7b` | `5e31bce` | Wed Dec 2 11:41:50 2026 +0300 | Prepare v2.0.0: number-generation scripts and provenance tab |

**What is not sanitized.** Releases v1.0.0 and v1.0.1 and the history up to them have been
public since July 2026 and still contain the first account name. Public history is not
rewritten.

**Originals.** The unmodified records and the original commits are kept privately by the
author and can be shown to an editor or reviewer on request.
