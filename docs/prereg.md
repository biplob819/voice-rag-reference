# Pre-registration

Written and committed before the first measured run. Values are filled by the owner; the build does not start measured runs until every threshold below is a number.

- End-to-end voice-to-voice latency p50 under 2.5 seconds.
- Answer correctness at least 80% and grounded-correct (correct and citing a passage that contains the gold evidence) at least 90% on the question set.
- ASR word error rate under 8% on the recorded questions.
- A seeded rerun on the same question set reproduces answer correctness and grounded-correct within 2 percentage points.
- If a threshold fails, the page says so.

Committed on: 2026-12-05 (repeatability line added 2026-12-05; the 90% bar moved from citation accuracy to grounded-correct by the owner on 2026-12-05, D-10; all before any measured run) · git SHA of this commit is the prereg reference.

N2.1 readings, set by the owner on 2026-12-09 before any measured voice run (D-19; the thresholds above are unchanged): the word error rate line is judged on the owner's own recordings of the 100 questions, kept in a private Kaggle dataset, with only their checksums committed; word error rate is total word errors over total reference words across all questions; the 2.5-second p50 is one median over the turns of all three repeats pooled; the answer is spoken only after it passes the citation check, and an answer that fails it is never spoken: one fixed fallback line is said instead and the turn counts as failed (D-20, 2026-12-10); voice answer correctness and grounded-correct are reported next to N1.1's text results and not judged again against the 80% and 90% bars.

N2.1 amendment, 2026-12-10, before any measured voice run (D-21, D-22; the owner's choice "A, go with the recommended design", recorded in D-22). The owner will not record the questions (D-21), so this replaces the D-19 line's clause about the owner's own recordings, slot by slot. No threshold above is changed.
- Word error rate, the owner's "under 8%" line: judged on the HeySQuAD_human questions, read aloud by people (Hugging Face dataset yijingwu/HeySQuAD_human, CC BY 4.0, commit 2a9aff6032a76185b98eff703144a2a896313e49), validation split, all 4,158 rows, every file checked against its pinned sha256. The reference for each row is its original `question` text, not the dataset's `transcription` field (another model's ASR output). Both sides go through vrag's normaliser (D-18). The aggregate is corpus WER, total word errors over total reference words (D-19), and it must be strictly under 8%.
- LibriSpeech test-clean (openslr/librispeech_asr, CC BY 4.0, commit 71cacbfb7e2354c4226d01e70d77d5fca3d04ba1, all 2,620 utterances, reference = each row's `text`): its WER is reported next to the 1.93% the Parakeet v3 model card states, and is not judged.
- The voice loop's question audio: the spoken forms of the 100 Kubernetes questions (D-18), synthesised by Piper (piper-tts 1.9.0, voice en_US-ljspeech-high from rhasspy/piper-voices at commit 3aa81dc90fa03bbac332095ba85e1f705d495d13). The latency line (voice-to-voice p50 under 2.5 seconds, one median over the three repeats pooled), the speak mode and fallback (D-20), the seeded rerun and the quality reading (reported next to N1.1, not judged again) are unchanged and are read on this audio. Its WER is reported, and is not judged.
- No audio is published or redistributed. The results hold ids, counts, aggregates and attribution only.
