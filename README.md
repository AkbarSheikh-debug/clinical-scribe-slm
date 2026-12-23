# clinical-scribe-slm

A 4B-parameter language model, fine-tuned to turn a doctor–patient conversation into a structured
JSON note, then compressed to 2,382 MiB so it can run on a local device without sending
audio or text to a server.

**LoRA adapter:** [Akbar2706/qwen3-4b-clinical-scribe-lora](https://huggingface.co/Akbar2706/qwen3-4b-clinical-scribe-lora)

> Research project on public, synthetic and role-played data. It invents facts, including drug doses. Not for clinical use.

## Results

| 120 test encounters | Base Qwen3-4B | **Fine-tuned (final)** | Final as Q4_K_M GGUF | First version (Qwen2.5-1.5B) |
|---|---|---|---|---|
| **Valid JSON, exactly five string fields** | 100.0% | 100.0% | 99.2% | 98.3% |
| **ROUGE-L F1** | 0.266 | 0.354 | 0.334 | 0.300 |
| Unsupported facts per note ↓ | 0.26 | 0.25 | 0.14 | 0.29 |
| Notes flagged for an unheard denial ↓ | 20.8% | 18.3% | 20.8% | 62.5% |
| Drugs from the reference that were found | 90.7% | 87.9% | 88.8% | 78.6% |
| Median words per note | 272 | 320 | 342 | 298 |
| Hit the token limit | 0 | 0 | 1 | 1 |

The base column is the same model without fine-tuning, given the same five requests per note. Served as GGUF, a note
takes 2.65 s (median) at 208 tokens/s on a desktop RTX 5080. That is not a smart-glasses benchmark.

What the numbers say:

- **Content improves clearly.** ROUGE-L rises by 0.088 over the base model (95% CI 0.077 to 0.099).
- **Format was not the hard part for this base model.** Qwen3-4B already returns valid JSON every time with this prompt.
  (The first version's base model, Qwen2.5-1.5B, scored 0%.) Asked for the whole note in one call, the base model scores 0.262.
- **Fine-tuning did not make it safer.** Unsupported facts per note are level with the base model (0.25 against 0.26).
  Asked for a whole note at once, the untrained model writes a much shorter one with fewer of them (0.11, 3% flagged).
- **Quantization costs some overlap** (0.354 → 0.334) and one note in 120 was not valid JSON.

## How the final setup was chosen

The first version of this project (Qwen2.5-1.5B, one call per note) invented a lot, so I ran an ablation study on the
**20 validation encounters only**. The [selection rule](configs/ablation.yaml) was written before the runs: screen with one seed,
repeat the leaders with two more, and replace the baseline only for a gain of 0.01 ROUGE-L or a 20-point drop in unheard
denials, without losing JSON validity; a model larger than 1.5B must gain 0.02.

| Setup | Runs | Valid JSON | ROUGE-L | Unsupported facts | Flagged for denials | Drugs found |
|---|---|---|---|---|---|---|
| Preference training (DPO) on top of the above | 1 | 100% | 0.363 | 0.20 | 10% | 85% |
| **Qwen3-4B + per section + MTS-Dialog + no denial lists** | 3 | 100% | 0.350 | 0.20 | 12% | 93% |
| Base model Qwen3-4B | 3 | 100% | 0.341 | 0.20 | 55% | 95% |
| One call per note + MTS-Dialog | 3 | 97% | 0.324 | 0.15 | 57% | 88% |
| One call per section | 1 | 100% | 0.318 | 0.30 | 40% | 78% |
| One call per section + MTS-Dialog | 1 | 100% | 0.317 | 0.15 | 60% | 91% |
| 10 epochs | 1 | 100% | 0.317 | 0.10 | 55% | 76% |
| Stricter prompt about denials | 1 | 100% | 0.315 | 0.25 | 35% | 89% |
| LoRA rank 16 | 1 | 100% | 0.310 | 0.05 | 70% | 87% |
| Per section + MTS-Dialog + no denial lists | 3 | 100% | 0.309 | 0.15 | 17% | 82% |
| LoRA rank 4 | 1 | 100% | 0.308 | 0.20 | 65% | 89% |
| Learning rate 1e-4 | 1 | 95% | 0.305 | 0.50 | 45% | 85% |
| Half the training notes | 1 | 100% | 0.305 | 0.40 | 65% | 87% |
| Training notes without “denies …” lists | 1 | 100% | 0.301 | 0.40 | 25% | 87% |
| Baseline: Qwen2.5-1.5B, one call per note | 3 | 98% | 0.300 | 0.33 | 52% | 87% |
| Notes as written (unsupported facts kept) | 1 | 95% | 0.297 | 1.55 | 60% | 78% |
| Learning rate 5e-4 | 1 | 95% | 0.296 | 0.10 | 75% | 78% |
| LoRA rank 32 | 1 | 95% | 0.282 | 0.25 | 75% | 76% |
| Rank 16 + no denial lists + stricter prompt | 1 | 95% | 0.273 | 0.50 | 20% | 83% |

Single runs on 20 notes move by about 0.01 ROUGE-L from seed to seed, so small differences in this table mean nothing.
Three changes carried the result: a larger base model, writing one section per call (which lets
[MTS-Dialog](https://github.com/abachaa/MTS-Dialog)'s single-section examples be used properly), and removing the standard
“denies …” lists from the training notes. Preference training raised ROUGE-L by less than the noise and found fewer drugs, so it was not used.
The stricter-prompt run and the combined "rank 16" run show that stacking individually good changes does not always help.

The first version had already been scored on the test split. The final setup was chosen on validation alone, but this is
the second time the test split has been used, which is worth knowing when reading the last two columns of the results.

## Data

| Source | Used for |
|---|---|
| [ACI-Bench](https://www.nature.com/articles/s41597-023-02487-3) train, 66 of 67 encounters (CC BY 4.0, pinned revision) | Training, one example per section |
| [MTS-Dialog](https://aclanthology.org/2023.eacl-main.168/) training set, 1,148 usable rows (CC BY 4.0, pinned commit) | Training, one section each |
| ACI-Bench valid, 20 | Every choice: best epoch, setup, decoding, quantization |
| ACI-Bench test1 + test2 + test3, 120 | Final evaluation |

All conversations are synthetic, role-played or written from de-identified sample notes. No real patient data is used.
There is no overlap in IDs or dialogue text between the ACI-Bench splits, and no 12-word overlap between MTS-Dialog and ACI-Bench valid or test.

**Five-field targets.** ACI-Bench notes are free text, so [scribe/parser.py](scribe/parser.py) maps their sections to the five fields with fixed
rules. It copies text and never writes new content. `medications` means what the patient takes now; new prescriptions go to `plan`.
These targets are rule-derived, not checked by a clinician.

**Do not train on facts nobody said.** The reference notes were written with the patient chart, so they contain details that are never
spoken. [scribe/grounding.py](scribe/grounding.py) removes unsupported names, ages, dates, numbers, drugs and body sides from the training notes,
and the final setup also drops the “denies …” lists.

## Training

| | |
|---|---|
| Base model | [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B), Apache 2.0, loaded as Unsloth's 4-bit copy |
| Method | QLoRA with Unsloth, loss on the JSON answer only, reasoning mode off |
| LoRA | rank 8, alpha 16, dropout 0, all attention and MLP projections (16.5M parameters) |
| Learning rate | 0.0002, cosine schedule, 5 warm-up steps, AdamW 8-bit |
| Epochs | 5 (1850 steps); best epoch 2 is kept |
| Batch size | 1 × 4 gradient accumulation |
| Training examples | 1,478 (one per section) |
| Training time | **35 minutes**, including validation after each epoch |
| Peak VRAM | **10.26 GiB** allocated, 17.82 GiB reserved by PyTorch |
| Hardware | NVIDIA GeForce RTX 5080 16 GB, Ryzen 9 9950X, Ubuntu on WSL2, bf16 |

The reserved figure is larger than the card, so part of it sat in system memory and slowed training. I have not tested a free T4.

| Epoch | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Training loss | – | 1.221 | 0.889 | 0.606 | 0.350 | 0.200 |
| Validation loss | 3.130 | 0.716 | **0.716** | 0.786 | 0.926 | 1.048 |

**Decoding.** Greedy, with a repetition penalty of 1.1 over the last 256 tokens, chosen on validation: without a penalty only 60% of notes were
valid JSON because the model repeated itself; 1.05 gave 95%, 1.1 gave 100%, and 1.15 lost 0.04 ROUGE-L. See [results/decoding_sweep.json](results/decoding_sweep.json).

## Error analysis

Five invented facts from the final model's test notes, found by rule-based shortlisting ([candidates](results/hallucination_candidates.md))
and then reading the conversations. Quotes are shortened.

**1. Invented opioid dose** · `aci::D2N186` · `plan`

> Conversation: [patient] how about some demerol / [doctor] hmmm sure i'll prescribe demerol
>
> Model: **I also prescribed Demerol 12 mg qid.**

No dose or frequency was spoken. A made-up opioid prescription is the most dangerous error found. A dose that is not in the transcript should be blocked by code, not just flagged.

**2. Wrong drug** · `virtscribe::D2N105` · `medications`

> Conversation: [doctor] we're not going to change your amlodipine or lisinopril
>
> Model: **Patient reports taking amiodarone 10 mg daily, lisinopril 20 mg daily, ...**

Amlodipine (blood pressure) became amiodarone (heart rhythm), with doses nobody said. The two names look alike and the drugs are very different. Drug names need to be checked against the transcript.

**3. Invented history** · `virtassist::D2N175` · `medications`

> Conversation: [doctor] we actually increased your dose last time ... so right now you're on 1,000 milligrams a day
>
> Model: **... 1000 mg daily, which was increased from her previous dose of 500 mg daily.**

The increase was said, the old dose was not. The model filled the gap with a plausible number.

**4. Measurement never spoken** · `aci::D2N160` · `assessment`

> Conversation: [doctor] your blood pressure's a little bit high it was a one fifty over seven over ninety
>
> Model: **his blood pressure today was 150/79 mmHg**

The doctor stumbled, and the model turned the stumble into a new reading. The same note writes it as 150/70/90 elsewhere, so the two sections disagree, which is a cost of writing each section separately.

**5. Invented body side** · `aci::D2N114` · `history`

> Conversation: [patient] some blurred like on the / [doctor] on the side of my vision
>
> Model: **intermittent blurred vision in the left side of her visual field**

No side was named. Left or right would change what a neurologist looks for, and the sentence reads as if it were observed.

**What the pattern is.** The model writes like a finished clinical note, and a finished note has doses, sides and history. Where the
conversation leaves a gap, it tends to fill it.

**Does the quantized model make the same errors?** Partly. On these five it gives no Demerol dose, no old metformin dose and no side, but it
still writes amiodarone for amlodipine and still reports 150/79.

**Other weaknesses.**

- Sections are written independently, so `history`, `assessment` and `plan` often repeat each other and can disagree.
- `medications` can miss a drug that another section mentions, as in the example below.
- The optional safety check that deletes unheard denials stayed off: on validation it changed nothing.
- The automatic checks only match strings. They miss wrong diagnoses, reversed answers and mixed-up facts, and they flag some correct
  wording by mistake. Use the counts to compare models, not as a safety measure.

<details>
<summary><b>ROUGE-L by field, test split and visit type</b></summary>

| ROUGE-L F1 by field | References | Base | **Fine-tuned** | GGUF |
|---|---|---|---|---|
| Chief complaint | 120 | 0.410 | 0.726 | 0.707 |
| History | 120 | 0.260 | 0.324 | 0.303 |
| Medications | 99 | 0.246 | 0.324 | 0.343 |
| Assessment | 118 | 0.185 | 0.359 | 0.358 |
| Plan | 120 | 0.255 | 0.372 | 0.346 |

| Final model on | Encounters | Valid JSON | ROUGE-L | Unsupported facts |
|---|---|---|---|---|
| test1 | 40 | 100.0% | 0.352 | 0.20 |
| test2 | 40 | 100.0% | 0.360 | 0.28 |
| test3 | 40 | 100.0% | 0.352 | 0.28 |
| aci | 66 | 100.0% | 0.335 | 0.24 |
| virtassist | 30 | 100.0% | 0.431 | 0.07 |
| virtscribe | 24 | 100.0% | 0.314 | 0.50 |

`aci` is natural conversation, `virtassist` includes voice-assistant commands, `virtscribe` includes dictation.
</details>

## Export and local serving

The adapter is merged into the 16-bit base model, converted with llama.cpp and quantized to Q4_K_M:
7,678 MiB becomes **2,382 MiB**. Ollama 0.40.25 serves it on `127.0.0.1` using 3,250 MiB of GPU memory.

| Level, on validation (20 notes) | MiB | Valid JSON | ROUGE-L | Unsupported facts | Seconds per note |
|---|---|---|---|---|---|
| Q4_K_M | 2,382 | 100% | 0.355 | 0.20 | 2.7 |
| Q5_K_M | 2,756 | 100% | 0.355 | 0.35 | 2.5 |
| Q8_0 | 4,082 | 100% | 0.363 | 0.15 | 3.2 |
| f16 | 7,678 | 100% | 0.345 | 0.30 | 5.0 |

The differences in quality are within noise, so the smallest level is used.

**Example request and response** (`virtassist::D2N092`, the shortest test conversation, 2.71 s). Each note is five requests that
differ only in the last line; the first one is:

```bash
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "clinical-scribe", "stream": false,
  "messages": [
    {"role": "system", "content": "<SECTION_SYSTEM_PROMPT from scribe/prompts.py>"},
    {"role": "user", "content": "Conversation:\n[doctor] hello , mrs . martinez . good to see you today . [...]\n\nWrite the \"chief_complaint\" section: the main reason for the visit."}
  ],
  "options": {"temperature": 0, "repeat_penalty": 1.1, "repeat_last_n": 256, "num_ctx": 5120}
}'
```

<details>
<summary>The five answers merged into one note (unedited)</summary>

```json
{
  "chief_complaint": "Right wrist pain.",
  "history": "The patient is a 43-year-old female who presents today because her arm hurts toward her wrist. She was playing tennis and hit the top of the net pole with her backhand. It jarred her arm and she noticed a little bit of swelling. She has no numbness in her hand but does have some pain when she moves her wrist. The patient has allergies and takes Flonase. She had a trauma to her arm from falling on a rake doing lawn work. On exam, she has tenderness over the distal radius. She has pain with stress especially the thumb and flexion of the thumb. I think what she has is just a strain and maybe a contusion to that muscle from hitting it. We will treat this conservatively with ice for pain and swelling and anti-inflammatory. I gave her Motrin 800 mg three times a day with food.",
  "medications": "None mentioned",
  "assessment": "The patient is a 43-year-old female who presents today complaining of pain in her distal radius. She states she was playing tennis and hit the top of the net pole, which jarred her arm. She has had some mild swelling but no numbness. On exam, she has tenderness over the distal radius. She also has pain with stress especially of the thumb and flexion of the thumb. I believe this is just a strain and maybe a contusion to that muscle from hitting it. We will treat this conservatively with ice, anti-inflammatories, and Motrin 800 mg 3 times daily with food.",
  "plan": "The patient is a 43-year-old female who presents today for an evaluation of right distal radius pain. The patient states she was playing tennis and hit the top of the net pole with her arm. She reports some swelling but denies numbness in her hand. On exam, she has tenderness over the distal radius on the medial aspect of her forearm. She also has pain with stress testing of her thumb and flexion of her thumb. I believe this is most likely a strain and contusion to the muscle from hitting it. We will treat conservatively. I have prescribed Motrin 800 mg 3 times daily with food. If she does not improve in the next week, we will consider further treatment options. All questions were answered."
}
```
</details>

The JSON is valid, but the note has faults: the doctor's dictation is copied in the first person, three sections repeat each other,
and `medications` says "None mentioned" although the patient takes Flonase and was given Motrin.
The full requests and responses are in [results/serving_example.json](results/serving_example.json).

## Run it

Needs Linux or WSL2, an NVIDIA GPU with 16 GB, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
git clone https://github.com/AkbarSheikh-debug/clinical-scribe-slm && cd clinical-scribe-slm
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt --index-strategy unsafe-best-match

# llama.cpp, for the GGUF export
git clone https://github.com/ggml-org/llama.cpp ~/src/llama.cpp
git -C ~/src/llama.cpp checkout 06a0bf6714f1
cmake -S ~/src/llama.cpp -B ~/src/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/src/llama.cpp/build --target llama-quantize -j

ollama serve &        # skip if Ollama is already running
./run_all.sh
```

`SKIP_SERVING=1 ./run_all.sh` stops before the Ollama steps. If Ollama runs on Windows and the rest in WSL, as on my machine, run
the last commands of `run_all.sh` from Windows. `python scripts/ablation.py` repeats the ablation study (several hours).

**Reproducibility.** GPU training is not bit-for-bit repeatable. Over three seeds the final setup scored 0.350 ± 0.007 ROUGE-L on validation.
The adapter used for every test number is the seed-42 run. I rerun-tested the first version from a fresh clone
([results](results/v1_qwen2.5_1.5b/reproduction.json)), but not this one end to end.

| Step | Script |
|---|---|
| Check GPU and libraries | `scripts/00_verify_env.py` |
| Audit splits, leakage and lengths; build targets | `scripts/01_audit_dataset.py`, `02_prepare_data.py` |
| Train | `scripts/03_train.py --targets nolists` |
| Tune decoding on valid | `scripts/tune_decoding.py` |
| Predict and score | `scripts/04_generate.py`, `05_score.py` |
| Shortlist invented facts | `scripts/06_find_hallucinations.py` |
| Export, serve, compare levels, publish | `scripts/07_export_gguf.py`, `08_serve.py`, `11_quantization.py`, `09_push_to_hub.py` |
| Ablation study and preference training | `scripts/ablation.py`, `10_preference.py` |

Settings live in [configs/config.yaml](configs/config.yaml). The first version's outputs are in [results/v1_qwen2.5_1.5b](results/v1_qwen2.5_1.5b).
`pytest` covers the schema, parser, grounding rules, prompt and section merging.

## With a week and a larger GPU

I would have a clinician check a few hundred transcript-grounded five-field notes, because the training data limits this model more than its size does.
I would add code that rejects any drug name, dose or body side that cannot be traced to a line of the transcript, and preference-train on those rejections with far more than the 46 pairs I had.
I would try writing each section with the earlier ones visible, to stop sections repeating and contradicting each other.
I would replace ROUGE-L as the main metric with clinician-validated checks of drugs, doses, negation and side.
Finally, I would measure latency, memory and heat on the target glasses or phone, where a 4B model may well be too large and a distilled 1.5B one the better choice.

## Time and tools

**Time spent:** about 6 hours.
The ablation study and the final model that came out of it are extra work, beyond the time box, and are not part of those hours.
Training ran on a local RTX 5080, where single runs took from about 2 to 35 minutes.

**AI assistants:** Claude Code (code, runs, error shortlisting and drafting of this README), Gemini and ChatGPT (first project plan).
**Documentation:** Unsloth, TRL, PEFT, llama.cpp, Ollama, Qwen2.5 and Qwen3 docs; the ACI-Bench and MTS-Dialog papers; RxNorm from the U.S. National Library of Medicine.

Code is MIT licensed. ACI-Bench and MTS-Dialog are CC BY 4.0; Qwen3-4B and Qwen2.5-1.5B-Instruct are Apache 2.0.
