# clinical-scribe-slm

A 1.5B-parameter language model, fine-tuned to turn a doctor–patient conversation into a structured
JSON note, then compressed to 940 MiB so it can run on a local device without sending
audio or text to a server.

**LoRA adapter:** [Akbar2706/qwen2.5-1.5b-clinical-scribe-lora](https://huggingface.co/Akbar2706/qwen2.5-1.5b-clinical-scribe-lora)

> Research project on public, synthetic and role-played data. It invents facts. Not for clinical use.

## Results

| 120 test encounters | Base | Fine-tuned, raw notes | **Fine-tuned, grounded (final)** | Final as Q4_K_M GGUF |
|---|---|---|---|---|
| **Valid JSON, exactly five string fields** | 0.0% | 97.5% | 98.3% | 98.3% |
| All five fields, any JSON shape | 94.2% | 97.5% | 98.3% | 98.3% |
| **ROUGE-L F1**, invalid output scores 0 | 0.000 | 0.306 | 0.300 | 0.291 |
| **ROUGE-L F1**, content only (95% CI) | 0.182 (0.173–0.192) | 0.310 (0.295–0.324) | 0.304 (0.290–0.317) | 0.296 (0.285–0.308) |
| Unsupported facts per note ↓ | 0.14 | 1.24 | 0.29 | 0.25 |
| Notes with an unheard denial ↓ | 0.0% | 60.8% | 62.5% | 54.2% |
| Drugs from the reference that were found | 77.6% | 80.5% | 78.6% | 81.5% |
| Median words per note | 99 | 314 | 298 | 228 |
| Hit the token limit | 0 | 3 | 1 | 0 |

Median latency for the GGUF model is 0.9 s per note at 394 tokens/s on a desktop
RTX 5080. That is not a smart-glasses benchmark.

What the numbers say:

- **Format is solved.** The base model names the right five fields 94.2% of the time, but it
  wrapped every answer in Markdown and nested objects or lists in 114 of 120. Both rows are shown because "0% to 98.3%" alone would exaggerate the gain.
- **Content overlap improves by 0.121 ROUGE-L** (95% CI 0.105 to 0.137). Part of this is learned length and
  style: base notes are a third as long.
- **Cleaning the training notes cut unsupported names, ages, dates, numbers and drugs by 76%** (1.24 to 0.29 per note), for 0.006 ROUGE-L.
- **Fine-tuning made one thing worse.** 62.5% of notes contain a "denies ..." statement about something that
  does not appear in the conversation. The base model has none. See [Error analysis](#error-analysis).

## The main idea: do not train on facts nobody said

ACI-Bench notes were written with access to the patient chart, so they contain details that are never
spoken. A simple checker ([scribe/grounding.py](scribe/grounding.py)) found unsupported names, ages, dates,
numbers, drugs or body sides in 37 of 66 training notes. Training on them teaches the model to invent.

I trained two adapters with identical settings, one on the notes as written (*raw*) and one with those
details removed (*grounded*). The choice was made on the 20 validation encounters with a rule written in
advance ([scripts/05_score.py](scripts/05_score.py)), before either model saw the test split.

ROUGE-L alone would have picked the raw model. The test references themselves contain
1.07 unsupported facts per note, so the metric rewards guessing them.

## Data

[ACI-Bench](https://www.nature.com/articles/s41597-023-02487-3) (Yim et al., 2023, CC BY 4.0), from
[`mkieffer/ACI-Bench`](https://huggingface.co/datasets/mkieffer/ACI-Bench) at a pinned revision. The encounters are
synthetic or role-played; no real patient data is used.

| Split | Encounters | Used for |
|---|---|---|
| train | 67 (66 used) | Fine-tuning |
| valid | 20 | Best epoch, repetition penalty, choice of adapter |
| test1 + test2 + test3 | 120 | Final evaluation only |

There is no overlap in IDs or dialogue text between splits. One training note is left out because its
assessment and plan could not be separated reliably. MTS-Dialog was not used because it pairs short snippets with a single note section, not a full note.

**Five-field targets.** The reference notes are free text, so [scribe/parser.py](scribe/parser.py) maps their sections to
the five fields with fixed rules, written from train and valid only. It copies text and never writes new content.

- `medications` means what the patient takes now. Only some notes have a medication section, so sentences that name a
  drug from the public RxNorm list are used as well. New prescriptions go to `plan`.
- Physical exam, vitals and results have no field in this schema and are left out.
- These targets are rule-derived, not checked by a clinician. One known gap: a sentence such as "has allergies and takes Flonase"
  is skipped, because the rule avoids listing allergens as medications. This affects no training note and 2 test references.

## Training

| | |
|---|---|
| Base model | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), Apache 2.0 (the 3B version is research-only) |
| Method | QLoRA with Unsloth, 4-bit base, loss on the JSON answer only |
| LoRA | rank 8, alpha 16, dropout 0, all attention and MLP projections (9.2M parameters) |
| Learning rate | 0.0002, cosine schedule, 5 warm-up steps, AdamW 8-bit |
| Epochs | 5 (85 steps); best epoch 3 is kept |
| Batch size | 1 × 4 gradient accumulation |
| Training time | **100 s** (raw: 104 s), including validation after each epoch |
| Peak VRAM | **8.3 GiB** allocated, 13.46 GiB reserved |
| Hardware | NVIDIA GeForce RTX 5080 16 GB, Ryzen 9 9950X, Ubuntu on WSL2, bf16 |

| Epoch | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Training loss | – | 1.403 | 1.131 | 0.962 | 0.844 | 0.790 |
| Validation loss | 1.489 | 1.192 | 1.087 | **1.060** | 1.063 | 1.061 |

Validation loss stops improving after epoch 3 while training loss keeps falling, which is expected with 66 examples.

**Decoding.** With plain greedy decoding the fine-tuned model repeated sentences until the token limit in 12 of 20
validation notes. A repetition penalty of 1.1 (Qwen's own default) over the last 256 tokens raised valid JSON from
40% to 100%. The penalty ignores the older prompt so that copying drug names is not
discouraged. All models use the same setting; without it the base model scores 0.190 ROUGE-L and is cut off 24 times. See
[results/decoding_sweep.json](results/decoding_sweep.json).

## Error analysis

Rules shortlisted 83 of 120 notes from the final model
([full list](results/hallucination_candidates.md)). These five were picked by reading the conversations. Quotes from the conversation are shortened.

**1. Wrong dose** · `aci::D2N122` · `history`

> Conversation: [patient] ... i take methotrexate ... i think it's seven and a half milligrams every week
>
> Model: **Methotrexate 750 mg weekly.**

A 100-fold dose error: 7.5 became 750. The transcript spells numbers as words, and the model most likely failed to convert "seven and a half" to digits. This is the most dangerous error found. A dose should be checked by code against the transcript before a clinician sees it.

**2. Reversed answer** · `aci::D2N117` · `history`

> Conversation: [doctor] does the pain radiate anywhere like down to your arm up to your shoulder or anywhere else / [patient] no it does n't
>
> Model: **He states that the pain radiates down to his left shoulder.**

The patient said no. The model used the words of the question, ignored the answer and added a side (the injury is to the right elbow). The same note also invents insulin glargine and an A1c result of 7.8%, although the A1c had only been ordered.

**3. Symptoms never discussed** · `aci::D2N118` · `history`

> Conversation: The doctor asked about blood in the urine, pain, chest pain, belly pain and sleep. None of the symptoms below came up.
>
> Model: **Denies fever, chills, fatigue, weight loss, or weight gain. [...] Denies headache. [...] Denies shortness of breath.**

The model filled in a standard review-of-systems list. ACI-Bench reference notes contain such lists, and my training targets kept them because the grounding rules did not cover denials. It is the most common error type found, and easy to miss because it reads like a normal note.

**4. Two readings merged** · `aci::D2N161` · `assessment`

> Conversation: [doctor] your blood pressure was two hundred over ninety [in hospital] ... your blood pressure today is actually pretty good at one twenty eight over seventy two
>
> Model: **His blood pressure was elevated at 208/72 mm Hg, which prompted hospitalization for treatment of CHF.**

208/72 was never measured. The model appears to have mixed the hospital reading (200/90) with today's (128/72), which are far apart in the conversation. Each vital sign needs a link back to the line where it was said.

**5. Invented dose** · `aci::D2N164` · `assessment`

> Conversation: [doctor] i'm gon na go ahead and start you on some hydrochlorothiazide it's a pretty low dose medication
>
> Model: **start hydrochlorothiazide 25 mg daily.**

No dose was given. 25 mg is a common dose, so the model probably filled the gap from general knowledge. It is plausible and therefore hard to notice. The note should say that the dose was not stated.

**The pattern behind example 3.** The base model produced no unheard denials. The reference notes contain them in
57.5% of cases, and the fine-tuned model learned the habit. My cleaning rules did not cover denials, so this is a gap in my training data,
not only a weakness of a small model. I found it on the test split, so I report it instead of retraining and testing again on the same data.

**Does the quantized model make the same errors?** Not the same ones. On these five conversations it gets the methotrexate dose right and avoids errors 2, 3 and 4,
but it still invents a hydrochlorothiazide dose (12.5 mg) and says the patient in example 3 "denies insomnia", which she had. Its overall rates are similar, so the risk stays.

**Limits of the automatic checks.** They match strings. They miss wrong diagnoses, reversed answers and mixed-up facts, and the denial check
flags some synonyms by mistake. Treat the counts as a comparison between models, not as a safety measure.

<details>
<summary><b>ROUGE-L by field, test split and visit type</b></summary>

| ROUGE-L F1 by field | References | Base | Fine-tuned, raw notes | **Fine-tuned, grounded (final)** | Final as Q4_K_M GGUF |
|---|---|---|---|---|---|
| Chief complaint | 120 | 0.502 | 0.704 | 0.719 | 0.669 |
| History | 120 | 0.108 | 0.288 | 0.275 | 0.267 |
| Medications | 99 | 0.218 | 0.272 | 0.262 | 0.323 |
| Assessment | 118 | 0.187 | 0.321 | 0.313 | 0.310 |
| Plan | 120 | 0.174 | 0.292 | 0.301 | 0.280 |

| Final model on | Encounters | Valid JSON | ROUGE-L | Unsupported facts |
|---|---|---|---|---|
| test1 | 40 | 100.0% | 0.299 | 0.30 |
| test2 | 40 | 100.0% | 0.314 | 0.23 |
| test3 | 40 | 95.0% | 0.288 | 0.35 |
| aci | 66 | 98.5% | 0.280 | 0.36 |
| virtassist | 30 | 96.7% | 0.352 | 0.13 |
| virtscribe | 24 | 100.0% | 0.290 | 0.29 |

`aci` is natural conversation, `virtassist` includes voice-assistant commands, `virtscribe` includes dictation.
</details>

## Export and local serving

The adapter is merged into the 16-bit base model, converted with llama.cpp and quantized to Q4_K_M:
2950 MiB becomes **940 MiB**. Ollama 0.40.25 serves it on `127.0.0.1` using 1208 MiB of GPU memory.
The table above includes all 120 test encounters run through the quantized model, which is the version that would be deployed.

<details>
<summary><b>Example request and response</b> (<code>virtassist::D2N092</code>, 0.44 s, 397.1 tokens/s)</summary>

```bash
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "clinical-scribe", "stream": false,
  "messages": [
    {"role": "system", "content": "<system prompt from scribe/prompts.py>"},
    {"role": "user", "content": "Conversation:\n[doctor] hello , mrs . martinez . good to see you today .\n[patient] hey , dr . gomez .\n[doctor] hey , dragon , i’m here seeing mrs . martinez . she’s a 43-year-old female . why are we seeing you today ?\n[patient] um , my arm hurts right here . kind of toward my wrist . this part of my arm .\n[doctor] so you have pai..."}
  ]
}'
```

Response (indented for reading):

```json
{
  "chief_complaint": "Right arm pain.",
  "history": "Allergies: Flonase. Past surgical history: Trauma of stabbing while raking.",
  "medications": "Motrin, 800 mg qid w/food",
  "assessment": "Right distal radius contusion.",
  "plan": "I explained to the patient that she likely has a right distal radius contusion based on her exam findings today. I advised her that there was no evidence of a fracture. We will treat this conservatively with ice, anti-inflammatory medication, and Motrin 800 mg qid w/food. If her symptoms don't improve within the next week, I recommended we reevaluate her."
}
```

This shortest test conversation is also a good warning: the JSON is valid, but the note is wrong. The patient takes Flonase *for* allergies and is not
allergic to it, and the doctor said Motrin three times a day, not "qid" (four).

The complete request and the unedited response are in [results/serving_example.json](results/serving_example.json).
</details>

## Run it

Needs Linux or WSL2, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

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
the last commands of `run_all.sh` from Windows. Precision falls back to fp16 on GPUs without bf16, such as the free Colab or Kaggle T4; I have not tested that path.

### Does it reproduce?

I ran everything a second time from a fresh clone in a new environment, on the same machine. Base model notes came out identical.
Fine-tuned notes did not: GPU training is not bit-for-bit repeatable, so only 3 of 120 notes matched word for word. The same adapter and best epoch were chosen.

| Test split, published → second run | Final model | Final as GGUF |
|---|---|---|
| Valid JSON, five string fields | 98.3% → 96.7% | 98.3% → 99.2% |
| ROUGE-L, content | 0.304 → 0.300 | 0.296 → 0.299 |
| Unsupported facts per note | 0.29 → 0.26 | 0.25 → 0.23 |
| Notes with an unheard denial | 62.5% → 63.3% | 54.2% → 51.7% |
| Reference drugs found | 78.6% → 77.6% | 81.5% → 82.4% |

| Step | Script |
|---|---|
| Check GPU and libraries | `scripts/00_verify_env.py` |
| Audit splits, leakage and lengths; build targets | `scripts/01_audit_dataset.py`, `02_prepare_data.py` |
| Train | `scripts/03_train.py --targets raw\|grounded` |
| Tune decoding on valid | `scripts/tune_decoding.py` |
| Predict and score | `scripts/04_generate.py`, `05_score.py` |
| Shortlist invented facts | `scripts/06_find_hallucinations.py` |
| Export, serve, publish | `scripts/07_export_gguf.py`, `08_serve.py`, `09_push_to_hub.py` |

Settings live in [configs/config.yaml](configs/config.yaml). Every number above comes from a file in [results/](results).
`pytest` covers the schema, parser, grounding rules and prompt.

## With a week and a larger GPU

I would fix the data before the model size: remove unsupported denials from the targets, and have a clinician check a few hundred transcript-grounded five-field notes.
I would then add preference training (DPO) on pairs where the only difference is an invented dose, a reversed answer or an unheard denial, because those are the errors that matter clinically.
A larger GPU would let me compare permissively licensed 3–4B models and test whether they stop errors such as 7.5 mg becoming 750 mg, and whether that survives 4-bit quantization.
I would replace ROUGE-L as the main metric with clinician-validated checks of drugs, doses, negation and side, each linked to the line of the conversation that supports it.
Finally, I would measure latency, memory and heat on the target glasses or phone, because desktop numbers do not transfer.

## Time and tools

**Time spent:** about 6 hours.

**AI assistants:** Claude Code (code, runs, error shortlisting and drafting of this README), Gemini and ChatGPT (first project plan).
**Documentation:** Unsloth, TRL, PEFT, llama.cpp, Ollama and Qwen2.5 docs; the ACI-Bench paper; RxNorm from the U.S. National Library of Medicine.

Code is MIT licensed. ACI-Bench is CC BY 4.0 and Qwen2.5-1.5B-Instruct is Apache 2.0.
