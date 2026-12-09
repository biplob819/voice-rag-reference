# Recording the spoken questions (N2.1, D-19)

The N2.1 voice loop scores word error rate on the owner's own reading of the question set (D-19: "I record, private").
This kit covers how to record it, check it, and upload it. The audio goes only to a **private** Kaggle dataset. The
public repo holds the list of questions and one file of checksums, never the audio.

The set has **100 questions**, `k8s-001` to `k8s-100`. The two warm-up turns before each repeat reuse the first
questions' audio, so there is nothing extra to record. Expect about 15 to 20 minutes, including re-takes.

## 1. What to read

[`questions-to-read.txt`](questions-to-read.txt): one line per question, the id, a tab, then the text to read. The
text is the spoken form (rule `vrag-spoken-1`, D-18). Symbols are already written out the way they are said, for
example "dash dash" for `--`. Read it as written. That text is the reference the word error rate is scored against.

## 2. How to record

- **One file per id**, named exactly `k8s-001.wav` ... `k8s-100.wav`, all in one folder **outside the repo**, for
  example `~/vrag-voice-questions/`. The repo's `.gitignore` refuses audio files, but keep them out of the working tree
  anyway.
- **Format:** WAV, 16 kHz, mono, 16-bit PCM. Most recorders save something else (`.m4a`, 44.1 or 48 kHz, stereo). On
  macOS, convert each take with the built-in `afconvert`:

  ```sh
  afconvert -f WAVE -d LEI16@16000 -c 1 take.m4a ~/vrag-voice-questions/k8s-001.wav
  ```

  To convert a whole folder of takes already named by id (`k8s-001.m4a` ...):

  ```sh
  for f in ~/takes/k8s-*.m4a; do afconvert -f WAVE -d LEI16@16000 -c 1 "$f" ~/vrag-voice-questions/"$(basename "${f%.*}")".wav; done
  ```

- **Room:** a quiet room, with no fan, music or other voices. Keep the same distance from the mic throughout.
- **Reading:** read naturally, at your normal pace, the way you would ask the question out loud. Do not slow down or
  over-articulate.
- **Fluffed a line?** Record that id again and overwrite its file. Only the final take per id goes in the folder, so
  delete extra takes such as `k8s-001-take2.wav`.
- Leave a short pause (under a second) before and after each question. Trimming is not needed.

## 3. Check the folder and write the checksum manifest

From the repo root:

```sh
uv run python -m vrag.voice_eval record-manifest --audio-dir ~/vrag-voice-questions
```

The command checks:

- every id has its file, and the folder holds no other audio;
- each file is 16 kHz mono 16-bit WAV;
- each duration fits its question: between 0.12 s and 1.2 s a word, plus up to 4 s of slack;
- no file is silent or very quiet.

Every problem is listed with its id. If any check fails, nothing is written: fix or re-record those files and run the
command again.

When every check passes, it writes two identical files:

- `~/vrag-voice-questions/manifest.json`, which goes into the private dataset with the audio;
- `data/questions/k8s_voice_v1_audio_manifest.json` in the repo. It holds the sha256, duration and sample rate per file,
  and no audio. Commit this one:

```sh
git add data/questions/k8s_voice_v1_audio_manifest.json
git commit -m "N2.1: checksum manifest of the recorded questions (D-19)"
```

If you re-record anything later, run `record-manifest` again, commit the new manifest and upload a new dataset
version (step 5). The run refuses recordings whose `manifest.json` is not, byte for byte, the manifest committed at the
run's tag.

## 4. Create the private Kaggle dataset

These steps need the Kaggle CLI (`kaggle`, version 2.2.5 when this was written) signed in as biplob819. Source: the
`kaggle datasets create -h` help, read 2026-12-09, which says `-u, --public  Create publicly (default is private)`.
The metadata format is from https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets_metadata.md, read 2026-12-09.
So **leave out `-u` / `--public`**: without it the dataset is private.

```sh
cp docs/recording/dataset-metadata.json ~/vrag-voice-questions/
kaggle datasets create -p ~/vrag-voice-questions
kaggle datasets status biplob819/vrag-voice-questions
```

- `dataset-metadata.json` sets the title (6 to 50 characters), the id `biplob819/vrag-voice-questions` and one licence.
  The template's licence `copyright-authors` grants no reuse. The licence is the owner's choice: change it before the
  upload if you prefer another from the page above.
- `status` should print `ready` once Kaggle has processed the upload.
- On https://www.kaggle.com/datasets/biplob819/vrag-voice-questions, check that the page shows the dataset as
  **Private** and lists 100 WAV files plus `manifest.json`.

## 5. Update it after a re-take

```sh
uv run python -m vrag.voice_eval record-manifest --audio-dir ~/vrag-voice-questions
git add data/questions/k8s_voice_v1_audio_manifest.json && git commit -m "N2.1: re-recorded questions (D-19)"
kaggle datasets version -p ~/vrag-voice-questions -m "re-recorded k8s-0NN"
```

A new version keeps the dataset's privacy setting. `-d` (`--delete-old-versions`) also removes the older versions.

## 6. Attach it to the N2.1 notebook

In the Kaggle editor for `notebooks/kaggle/n21_voice_loop.ipynb`, open **Add Input → Your Datasets** and add
`vrag-voice-questions`. If you push the kernel with `kaggle kernels push`, put
`"dataset_sources": ["biplob819/vrag-voice-questions"]` in its `kernel-metadata.json` and keep `"is_private": true`.

The notebook finds the dataset's folder under `/kaggle/input`. Its `question-audio` step runs before anything is
installed and checks:

- every file against the dataset's `manifest.json`;
- that `manifest.json` against the committed `data/questions/k8s_voice_v1_audio_manifest.json`.

A missing or changed recording, or a manifest that is not the committed one, fails the run in seconds, before any GPU
time is spent on the eval. (Stray audio files are refused earlier, by `record-manifest`.) The run's
zip carries the manifest (checksums only), never the audio.

## What stays private

- The audio: only in the private dataset and on your machine.
- The repo and the run's zip: the reading list, the checksum manifest, the transcripts the speech recogniser produced,
  and the scores. Transcripts are text derived from the reading; they are part of the published per-turn results.
