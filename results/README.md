# Direct evaluation

Each test recording was processed at its original speed on channel zero in one whole-meeting generation. No ground-truth speaker count or speaker enrollment list was supplied to decoding. Reference transcripts enter only at evaluation time.

| Metric | AliMeeting Test | AISHELL-4 Test |
|---|---:|---:|
| Meetings | 20 | 20 |
| Character errors / reference characters | 31,940 / 209,813 | 27,728 / 180,665 |
| cpCER | 15.2231% | 15.3477% |
| DER | 13.5751% | 11.1655% |
| Split time | 0.3051% | 1.8654% |
| Merge time | 0.3051% | 0.8895% |
| Persistent extra labels | 0 | 3 |

## Reading the counts

- **cpCER.** Within each meeting, concatenate normalized output by speaker and minimize the total character edit distance over speaker assignments. Include unmatched streams. Sum insertions, deletions and substitutions over all meetings and divide by total reference characters. Scoring used MeetEval 0.4.3 and the project's frozen Mandarin normalization.
- **DER.** Use the project word-activity conversion, a one-second same-speaker gap threshold, zero collar and overlap included. Divide the total missed, false alarm and confusion seconds by reference speaker-seconds. This differs from scoring the unmodified raw turn spans.
- **Split and merge.** Use the unedited parsed turn intervals. Count time with exactly one reference and one predicted speaker. Split time is the portion outside each reference person's dominant output label. Merge time reverses the roles. Both use the matched duration as denominator.
- **Persistent extra labels.** For each person, count labels with at least five seconds, at least 5% of that person's matched time and at least 80% purity for that person. Count the qualifying labels beyond the first. Three such extra labels occur across two AISHELL-4 meetings. Zero persistent extras can coexist with short assignment errors.

Run `python tools/summarize.py` from the repository root. It checks edit counts and aggregates [the 40 rows](meetings.csv). It does not require access to private waveforms or rescore audio.

## What was tested

The 40-meeting results are from the original Direct CUDA graph implementation, rescored from its saved generations. The standalone export was checked against that implementation on one short recording and two full meetings on RTX 4090. It produced identical raw strings, parsed turns, timestamps, speaker IDs and end-of-sequence status for all three.

| Release regression check | Generated tokens | Parsed turns |
|---|---:|---:|
| Short sample | 106 | 5 |
| AliMeeting R8008_M8017 | 11,595 | 316 |
| AISHELL-4 L_R004S06C01 | 9,502 | 220 |

Training and evaluation used separate recordings. The test sets were used for earlier error analysis. Treat these results as regression evidence on the stated protocol. The release does not establish performance in unseen rooms, other languages or streaming settings. The biggest practical limitation is that speaker IDs can drift within a long recording.
