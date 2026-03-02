# Video Transcription Pipeline

This directory contains the transcription workflow for BodyCam videos using WhisperX, with optional speaker diarization and timestamped transcript export.

## Prerequisites

> [!IMPORTANT]
> Run all commands from the `video_transcription` directory. Ensure your data/ directory is structured as follows:
>
> - `data/videos`: input video files (default pattern: `video*.mp4`)

Optional environment variable:
- `HF_TOKEN`: Hugging Face token used to enable speaker diarization (via `pyannote.audio`). This can be set via command line.

---

## Quick Start

Run transcription directly:

```bash
python -m video_transcription.transcribe \
	--input_dir data/videos \
	--output_dir output_transcripts \
	--model_size large-v3
```

Run on a subset of videos:

```bash
python -m video_transcription.transcribe \
	--input_dir data/videos \
	--output_dir output_transcripts \
	--start_index 0 \
	--end_index 10
```

### Quick Start Arguments

| Argument | What it does | Example |
| :--- | :--- | :--- |
| `--input_dir` | Directory containing input videos | `data/videos` |
| `--output_dir` | Directory where transcript outputs are saved | `output_transcripts` |
| `--model_size` | WhisperX model variant (`tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`) | `large-v3` |
| `--pattern` | File name pattern for matching videos | `video*.mp4` |
| `--start_index` | Start position (0-based) in the sorted video list | `0` |
| `--end_index` | End position (exclusive) in the sorted video list | `10` |

#### What is `--model_size large-v3`?

- `large-v3` is Whisper/WhisperX's largest and most accurate general-purpose model.
- It typically gives better transcription quality on noisy, multi-speaker, or fast speech audio.
- The tradeoff is higher GPU/CPU memory usage and slower runtime than smaller models.
- If you need faster runs, use `medium` or `small`; if you need strongest quality, keep `large-v3`.

---

## Pipeline Stages

The script runs the following sequence for each video:

1. **ASR Transcription** with WhisperX
2. **Word Alignment** to refine timestamps
3. **Speaker Diarization** (if `HF_TOKEN` is set)
4. **Export** to plain text, JSON, and timestamped text formats

---

## Outputs

For each input `videoN.mp4`, outputs are written under:

`output_transcripts/videoN/`

Generated files:

| File | Description |
| :--- | :--- |
| `VideoNTranscript.txt` | Speaker-grouped readable transcript |
| `VideoNTranscript.json` | Full structured output with segment metadata |
| `VideoNTranscript_timestamped.txt` | Human-readable transcript with `[start --> end]` timestamps |

---

## Utility Script

`reorganize_output.sh` can flatten transcript outputs by:
- moving `*_timestamped.txt` files to the parent output folder
- deleting per-video subfolders afterward

Before using it, update `OUTPUT_DIR` inside the script to your actual output location.

---

## Notes

- The script auto-selects `cuda` when available, otherwise falls back to CPU.
- If no `HF_TOKEN` is provided, transcription still runs but speaker diarization is skipped.
- You can change `--pattern` if your videos are not named `video*.mp4`.






