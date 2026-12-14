# @ai-ecoverse/kev.js

[Kev](https://github.com/jaredpalmer/kev) decision models running in the browser on WebGPU (or WASM), with the same
TypeSafe System One request and response shapes as `kev.serve`. No server: the model, tokenizer and pointer head
run in a Web Worker: ask yes/no, score or choice questions about a text (or an image) and get calibrated
probabilities back, without sending the text anywhere.

**[Homepage and live demo](https://ai-ecoverse.github.io/kev.js/)** · **[Weights](https://huggingface.co/ai-ecoverse/kev.js)** · `npm install @ai-ecoverse/kev.js onnxruntime-web`

![kev.js demo](docs/demo.png)

```ts
import * as ort from "onnxruntime-web/webgpu";
import { loadKev } from "@ai-ecoverse/kev.js";

const kev = await loadKev("https://huggingface.co/ai-ecoverse/kev.js/resolve/main/kev-0.8b", { ort, variant: "q8f32" });
const res = await kev.systemOne({
  state: "I was charged twice. Please fix this ASAP.",
  questions: {
    billing: { type: "noul", instructions: "Is this ticket about billing?" },
    urgency: { type: "score", instructions: "How urgent is this ticket?", criteria: ["can wait", "this week", "today"] },
  },
});
// Kev-0.8B (kev-0.8b@9a45d25, Kev 1.0), as served (T ≈ 2.35):
res.answers.billing.noul;    // 0.9005 probability of yes, rounded to 4 places like kev.serve
res.answers.urgency.score;   // 1.226  expected level (0 "can wait" … 2 "today"); "today" has 0.4369
```

To serve these models over HTTP instead, [slicc-ortllama](https://github.com/ai-ecoverse/slicc-ortllama#system-one)
exposes kev.js as a `/v1/systemone` endpoint.

## Quick Start

Using the library needs nothing but the npm package, `onnxruntime-web` and the published weights. `q8f32` (int8
weights, fp32 activations) is the default variant everywhere.

- `kev.systemOne(req, { onAnswer })` reports each question as it finishes, so a UI can fill answers in as they land.
- `kev.systemOneSeparate()` answers each question in its own pass.
- `kev.probs(record)` returns probabilities after the checkpoint temperature.
- The pointer head applies the checkpoint's fitted temperature by default (0.8B 2.35, 4B 2.41, 9B 2.19), matching
  `kev.serve`. It never changes the argmax. Pass `{ temperature: 1 }` to `loadKev` for the raw logits.
- `{ dateFacts: true }`, on `loadKev` or a single `systemOne` call, appends day counts between absolute dates in the
  state (`KEV_DATE_FACTS=1`).
- Requests run one at a time per model instance. Weight files are cached in Cache Storage (`kev-web-v1`).

**Context limit.** A state over 65,536 tokens (`maxState`, the `<state>` token included) is refused before anything
runs, with a `ContextOverflow` (a `RangeError`) carrying `stateTokens` and `maxState`, where `kev.serve` answers 422.
`loadKev(…, { truncateStates: true })` (`KEV_TRUNCATE_STATES=1`) reads the first 65,536 tokens instead and marks the
response `truncated`. Kev was validated on states up to 8,192 tokens; accuracy already drops at 16k.

**Loading a bundle from disk.** Instead of a URL, `loadKev` takes a directory handle (OPFS, or
`showDirectoryPicker()`) or a function that reads a file by its bundle path. Nothing is fetched or copied into Cache
Storage, so a 9 GB model is stored once. `modelFiles(manifest, variant)` lists the files a variant loads with their
sizes, for a download or resume step; a local file of the wrong size fails the load by name.

```ts
const opfs = await (await navigator.storage.getDirectory()).getDirectoryHandle("kev-9b");
const kev = await loadKev(opfs, { ort, variant: "q8f32" });
// or through a virtual file system: loadKev((path) => fs.readFileBinary(`/models/kev-9b/${path}`), { ort })
```

Read that way, loading peaks near twice the bundle's size. To avoid that, give `filePath` (onnxruntime-node: ONNX
Runtime reads the files itself) or `readSync` (onnxruntime-web: synchronous reads, such as OPFS sync access handles in
a worker, one tensor at a time).

```ts
const kev = await loadKev((path) => readFile(join(dir, path)), { ort, filePath: (path) => join(dir, path) });   // Node
const kev = await loadKev(opfs, { ort, readSync: (path, at, length) => {                                       // worker
  const bytes = new Uint8Array(length);
  return bytes.subarray(0, handles.get(path).read(bytes, { at }));
} });
```

With `filePath`, loading `kev-9b` on an M4 Max peaks at 9.1 GB of memory instead of 18.6 GB.

**The demo** loads weights from Hugging Face unless `VITE_MODEL_BASE` or `?models=<url>` says otherwise, and exposes
`window.kev.systemOne(...)` in the console; `?verbose` logs where onnxruntime placed each node.

### Building the weights

Building the bundles yourself needs Python 3.12 with [uv](https://docs.astral.sh/uv/) and a lot of disk (Kev-0.8B
about 20 GB, Kev-4B about 45 GB, Kev-9B about 85 GB at peak):

```bash
git clone --recursive https://github.com/ai-ecoverse/kev.js && cd kev.js
cd export && uv sync
./build_model.sh kev-0.8b                  # or kev-4b, kev-9b; optionally a pinned run: jaredpalmer/kev-4b@<sha>
cd .. && npm install && npm run dev        # http://127.0.0.1:5173, serving public/models
```

`build_model.sh` pins the checkpoint, builds the int8 graph and an fp32 reference, writes the PyTorch fixtures,
measures parity and packages the bundle into `public/models/<name>`.

### Publishing

```bash
HF_TOKEN=... uv run python -m kev_web_export.upload_hf --repo ai-ecoverse/kev.js   # weights + model card
npm run build:lib                                                                 # dist/ for npm (tsc)
npm run build:demo                                                                # homepage (PAGES_BASE=/kev.js/ in CI)
```

CI builds the homepage to GitHub Pages on every push to `main` and publishes the npm package with
[semantic-release](https://semantic-release.org/) from [Conventional Commits](https://www.conventionalcommits.org/).
GitHub Pages cannot set COOP/COEP headers, so the WASM fallback runs single-threaded there; WebGPU is unaffected.

## Results

Measured in Chrome on an Apple M4 Max (WebGPU on Metal), against the fp32 PyTorch model at the same commit, on 300
held-out transfer-v4 development records (sources Kev was not trained on). Accuracy and Brier are raw logits (T = 1);
the serving temperature does not change any answer.

| Model (pinned checkpoint) | Download | Accuracy, browser / reference | Brier, browser / reference | Mean / max \|Δp\| (300 records) | Answers changed | 3-question request |
|---|---|---|---|---|---|---|
| Kev-0.8B `q8f32` (`kev-0.8b@9a45d25`) | 838 MB | 0.640 / 0.640 | 0.492 / 0.491 | 0.0056 / 0.036 | 0 / 300 | 108 ms |
| Kev-0.8B `q8` (int8, fp16 activations) | 805 MB | 0.640 / 0.640 | 0.492 / 0.491 | 0.0068 / 0.036 | 0 / 300 | 115 ms |
| Kev-4B `q8f32` (`kev-4b@139fdd9`) | 4.7 GB | 0.800 / 0.807 | 0.281 / 0.281 | 0.0032 / 0.050 | 3 / 300 | 360 ms |
| Kev-9B v2 `q8f32` (`kev-9b@b5d8c18`) | 8.8 GB | 0.807 / 0.810 | 0.312 / 0.311 | 0.0037 / 0.089 | 1 / 300 | 570 ms |

For comparison, Kev's own PyTorch server takes 329 ms (0.8B), 779 ms (4B) and about 2 s (9B) on an M5 with MPS. The
WASM (CPU) fallback is roughly 5× slower than WebGPU. The answers that changed were near-ties in the reference. int4
is not offered: it moved probabilities by 0.24–0.78 and flipped answers, which disqualifies a model whose output is a
calibrated probability (`export/build.sh` lists the variants tried).

### Checkpoint revisions

The published bundles are [Kev 1.0](https://github.com/jaredpalmer/kev/releases/tag/kev-1.0) (`kev-0.8b@9a45d25`,
`kev-4b@139fdd9`, `kev-9b@b5d8c18`); Kev-27B is not exported. Kev republishes checkpoints under the same Hub ids, so
every bundle is pinned to a commit and keeps its files under `r-<sha>/`: a new checkpoint never overwrites a file an
older manifest points at, and browsers key their cache by the manifest's digest, so they never serve stale bytes.

## Images

Kev was fine-tuned on text only, but its Qwen3.5 bases are vision-language models and the LoRA leaves the vision tower
alone. A vision bundle (`kev-4b-vision`, `kev-0.8b-vision`) puts that stock tower, unchanged and untrained, in front of
the same decoder. A request may then carry one image as RGBA pixels; without an image it is exactly the text request.

```ts
const kev = await loadKev(".../kev-4b-vision", { ort, variant: "q8f32" });
const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
const ctx = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d")!;
ctx.drawImage(bitmap, 0, 0);
const res = await kev.systemOne({
  state: "A screenshot of an online shop.",
  image: ctx.getImageData(0, 0, bitmap.width, bitmap.height),   // any { width, height, data: RGBA bytes }
  questions: { stock: { type: "noul", instructions: "Is the coffee grinder in stock?" } },
});
kev.timing;   // { preprocess, vision, state, branches, imageTokens, cached } of the last request, in ms
```

Images are resized as Qwen's processor does, to at most 768 × 768 pixels (about 576 image tokens), and need a
float32-io variant (`q8f32`). The tower adds 668 MB to Kev-4B's download and 202 MB to Kev-0.8B's. The text path does
not move: a vision bundle's decoder is the published graph with one extra input spliced in, on the same weight files.

Two eval sets measure it: [vision-v1](eval/vision-v1) (41 images, 106 questions: generated images and public-domain
photos) and [vision-v2](eval/vision-v2) (44 images, 128 questions: full screens, dense charts, counting, small print).
Each runs in four conditions; accuracy with a 95% interval, PyTorch fp32, raw logits:

| Model | Set | Image | Caption | Context only | Other image | Chance |
|---|---|---|---|---|---|---|
| Kev-4B `kev-4b@139fdd9` | v1 | 0.991 [0.971, 1.000] | 1.000 | 0.292 | 0.208 | 0.360 |
| | v2 | 0.898 [0.847, 0.945] | 0.914 | 0.305 | 0.242 | 0.320 |
| Kev-0.8B `kev-0.8b@9a45d25` | v1 | 0.906 [0.845, 0.961] | 0.906 | 0.321 | 0.236 | 0.360 |
| | v2 | 0.648 [0.551, 0.738] | 0.750 | 0.344 | 0.258 | 0.320 |

Kev-4B reads an image about as well as a caption holding the same facts, and its answers follow the image. Counting
is what fails (11 of its 13 v2 errors). Each eval set's README breaks the results down further.

In the browser (Chrome, WebGPU on an Apple M4 Max), against the fp32 PyTorch reference (`fixtures/<model>-vision.json`):

| Model | Set | Accuracy, browser / PyTorch | Mean / max \|Δp\| | Answers changed (reference margin) | Vision / decoder, median |
|---|---|---|---|---|---|
| Kev-4B | v1 | 0.991 / 0.991 | 0.0004 / 0.010 | 0 / 106 | 134 / 551 ms |
| | v2 | 0.891 / 0.898 | 0.0034 / 0.146 | 1 / 128 (0.004) | 488 / 1027 ms |
| Kev-0.8B | v1 | 0.896 / 0.906 | 0.0029 / 0.034 | 3 / 106 (0.011, 0.003, 0.003) | 45 / 141 ms |
| | v2 | 0.648 / 0.648 | 0.0051 / 0.029 | 0 / 128 | 189 / 252 ms |

Every answer that changed was a near-tie. To build a vision bundle, run `vision_onnx`, `splice`, `vision_fixtures`,
`vision_parity` and `package --vision` from `export/kev_web_export`.

## kev-ministral

[kev-ministral](https://huggingface.co/ai-ecoverse/kev-ministral) is Kev's recipe on Ministral-3-3B-Base: a decision
LoRA and a pointer head, trained on Kev's decision suite and webrunner browser-agent data, with Pixtral's vision
encoder in front. The LoRA sits in the decoder behind a `lora_scale` input, so one 6.6 GB download is both the
decision model and the stock base model, and `loadKevMinistral` gives you both from one instance:

```ts
import * as ort from "onnxruntime-web/webgpu";
import { loadKevMinistral } from "@ai-ecoverse/kev.js";

const km = await loadKevMinistral("https://huggingface.co/ai-ecoverse/kev-ministral/resolve/<commit>/kev-ministral-3b", { ort });
const res = await km.systemOne({ state, image: screenshot, questions: { action: { type: "choice", instructions, criteria } } });
const out = await km.generate("[IMG]\nThis screenshot shows a web page with", { image: screenshot, maxTokens: 80 });
out.text;   // greedy by default; { temperature, topK } sample. The base model continues text: it does not chat.
```

`systemOne`, the options and the sources work as for `loadKev`. Caller text cannot produce control tokens. Against
the reference runtime (`fixtures/kev-ministral-3b.json`, 20 questions and three greedy generations), Chrome and
onnxruntime-node on WebGPU match to 2e-7 with identical generations; on the CPU, int8 kernels move probabilities by up
to 0.04 without changing an answer. On an M4 Max a request with a screenshot takes 4.1 s in Chrome (median), 1.8 s
without.

The [kev-ministral demo](https://ai-ecoverse.github.io/kev.js/ministral.html) (`demo/ministral/`) shows decisions
with a screenshot, image description and text completion. The tests use the bundle once downloaded:

```bash
hf download ai-ecoverse/kev-ministral --include 'kev-ministral-3b/*' --local-dir public/models/_kev-ministral
ln -s _kev-ministral/kev-ministral-3b public/models/kev-ministral-3b
```

## How It Works

Kev is a Qwen3.5 base, a rank-16 LoRA and a small pointer head. The head scores each option's `</opt>` hidden state
against the question's `<decide>` hidden state and divides by a temperature fitted for that checkpoint. Nothing is
generated, so one forward pass is the whole job. The state runs once, and each question runs as a continuation of
the state's cache, which maps onto an ordinary exported decoder with a KV cache:

1. **Merge** (`kev_web_export.merge`): fold the LoRA into the base in fp32 (exact).
2. **Build** (`export/build.sh`): the onnxruntime-genai model builder emits hidden states; every op it uses has a
   WebGPU kernel in onnxruntime-web 1.30.
3. **Post-process** (`kev_web_export.postprocess`): int8 embeddings, rotary caches trimmed to `kev.serve`'s 73,728
   positions (longer requests fail with a `RangeError`), weights split into files of at most 32 MB.
4. **Package** (`kev_web_export.package`): `manifest.json`, tokenizer, head and one directory per variant.

The runtime (`src/`) is a port of `kev/api.py` and `kev/model.py`; rendering, encoding and delimiter escaping match
Python exactly. On WebGPU the state's caches stay on the GPU and are reused by every question, and by later requests
with the same state (LRU of 4, as in `kev.serve`).

## Testing

```bash
npm test                                   # rendering, tokenization, encoding, date_facts, temperature; full runtime on onnxruntime-node
KEV_MODEL=kev-4b npm test                  # fixtures/kev-4b.json against public/models/kev-4b
npm run fetch-model -- kev-0.8b q8f32      # published bundle -> public/models/kev-0.8b (resumes; keeps files at size)
npx playwright install chromium && npm run test:browser   # Chromium: loadKev from the real OPFS, the model on WASM and WebGPU
```

Tests that need a bundle skip without it (`KEV_REQUIRE_MODEL=1` makes that a failure). CI runs both suites on the
Kev-0.8B bundle, with WebGPU on SwiftShader. `fixtures/` holds the PyTorch references, regenerated by `kev_web_export`.

## Limitations

- JSON parsing loses two things Kev's Python server keeps: `1.0` arrives as `1` and is rendered `1`, and object keys
  that look like integers are iterated in numeric order, which can reorder Choice options with numeric names.
- The first load downloads 838 MB for Kev-0.8B, 4.7 GB for Kev-4B or 8.8 GB for Kev-9B; serve them from a fast
  origin. Kev-9B needs a GPU with roughly 9 GB free, and some browsers cap Cache Storage below that, in which case the
  loader runs uncached and downloads again next time.
- Only Chrome was tested; Safari and Firefox WebGPU are untested.
- onnxruntime-node 1.30 on Node 24+ reads 0 bytes from `Float16Array` float16 tensors, so the tests hide
  `Float16Array` (`test/no-float16.ts`). Browsers are not affected.

## Related

- [slicc-ortllama](https://github.com/ai-ecoverse/slicc-ortllama#system-one): an OpenAI-compatible local server that
  serves kev.js bundles and kev-ministral as `/v1/systemone`.
- [cua-s1.js](https://github.com/ai-ecoverse/cua-s1.js): Cua's form-filling and next-action models in the browser,
  built with this repo's export pipeline. Its cua-s1-4b screenshot bundle shares the Qwen3.5 vision tower.
- [jev-omni.js](https://github.com/ai-ecoverse/jev-omni.js): the Gemma 4 12B Jev-Omni decision classifier on WebGPU.
- [decision-vision-bench](https://github.com/ai-ecoverse/decision-vision-bench): Kev vision, cua-s1-4b-0.2 multimodal
  and Jev-Omni on one mixed image decision set, with this repo's vision-v1 and vision-v2 questions.

## License

Apache-2.0, like Kev and the Qwen3.5 weights. Kev itself is vendored as a pinned submodule (`vendor/kev`).
