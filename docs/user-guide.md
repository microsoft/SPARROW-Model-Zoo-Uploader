# Submission guide

This guide explains what to prepare before you submit a model to the Sparrow model zoo, what the
uploader checks, and what happens after you hand over the package. For installation and the
command reference, see the [README](../README.md).

Where your submission goes: a public pull request on the Hugging Face repository
`ai-for-good-lab/sparrow-model-zoo-submission`. That is where your part ends. The zoo maintainers
review the pull request and publish approved models to the zoo (Zenodo release and catalogue).
You never upload to Zenodo yourself and need no Zenodo account or token.

## Following or resuming the upload

Use the [15-step checklist](../skills/sparrow-model-uploader/references/upload-checklist.md)
with the [step-by-step commands](../skills/sparrow-model-uploader/SKILL.md#stages).
The agent shows the steps first. When `init` succeeds it prints `checklist`, the path to
`UPLOAD_CHECKLIST.md` in your model's workspace. The agent, or you if working manually,
fills in this copy. The commands do not tick boxes. The file stays local, even when you
submit. Running `init --force` preserves the notes, not the validity of earlier results.

Expect one current step, its result and the next action. For example:

> S8 engine run: passed on 8 images. Next: S9 compare the original and converted outputs.

The agent can leave the checklist only for a proven blocker or a specific extra action
you approve. It records the reason, one action and the exact step to return to. For
example, if the reference script needs a missing library, it fixes that dependency
and immediately retries the comparison. It does not start benchmarking other models.
If still blocked, it tells you what it needs instead of switching tasks.

After an interruption, give the agent your checklist path. It checks the evidence, resumes
at the first unfinished or invalidated step and continues. If the upload might already
have happened, it checks the receipt first. A note or a prior approval is not permission
to upload different files.

## 1. Before you start

### Is the model in scope?

| Model | Uploader support |
|---|---|
| Image detector (boxes + labels) | Supported |
| Image classifier (one label per image or crop) | Supported |
| Image encoder (embedding vector) | Supported |
| Audio model | Not in this version of the uploader. Sparrow Engine runs audio models; packaging support will follow. |
| Video, segmentation masks, tiled orthomosaics | Not supported by the engine. The agent writes an engine-gap report instead. |

The engine runs ONNX models on CPU. The agent converts your model (PyTorch, TorchScript,
Ultralytics, TensorFlow, or an existing ONNX file) to ONNX.

### Licence and rights

The uploader is MIT-licensed. Your model keeps its own licence, and that licence describes
only the submission bundle. Any stated weights licence is accepted and recorded as given:

- Permissive and attribution licences (MIT, Apache-2.0, BSD, CC-BY-4.0 and similar) are
  recorded with `commercial_use = true`.
- Non-commercial terms (for example CC-BY-NC, "research only") are recorded with
  `commercial_use = false` and a `non_commercial` restriction.
- Licences the uploader does not know (custom or proprietary terms) are recorded with
  `commercial_use_status = unverified`; the zoo reviewer reads the licence text.
- Conditions the licence implies (attribution, share-alike, copyleft, no-derivatives) are
  recorded as restrictions automatically; add others the licence text states with
  `--restrictions`. The zoo reviewer decides whether and how the weights are hosted.
- If code under another licence is compiled into the ONNX graph, name it with
  `--framework-licenses`. When the conversion uses Ultralytics (AGPL-3.0), `init` adds
  `AGPL-3.0` to the bundle's framework licences automatically.

You will be asked for: the weights licence (SPDX id) and a URL to its text, the rights holder,
the developer, a citation or reference, the URL where the original weights are published, and
the revision you used. If you do not know an answer, say so. The agent must not guess licence,
provenance or training-data facts.

### Your parity images

Prepare a folder of 10–50 of your own images that the model is meant to work on. For camera
traps, include images with and without animals. These images:

- are used to compare the original model's own inference code with the engine;
- **stay on your machine**. Only file hashes and predictions go into the package.

Without images, the pipeline check is recorded as `skipped` and `lint` fails: the reviewer does
not run parity for you and would send the submission back. Run
`sparrow-uploader parity pipeline --images <dir>` on a few of your own images before packaging.

## 2. During conversion

### Two parity checks, two purposes

| Check | Compares | Catches |
|---|---|---|
| Raw parity | Identical seeded tensors through the original model and the ONNX file | Conversion errors (wrong ops, dropped layers, precision loss) |
| Pipeline parity | The original inference code on your images vs `spe` on the same files | Preprocessing differences: resize method, interpolation, channel order, normalisation |

If raw parity passes but pipeline parity fails, the agent checks the reported error and
compares preprocessing with the original. If settings need correction, it regenerates
the manifest (your edited model card is kept) and repeats the checks.

### Gate thresholds

| Gate | Threshold |
|---|---|
| Raw parity (all tasks) | max abs delta ≤ 1e-3 and cosine ≥ 0.999999 |
| Detector pipeline | every detection matched with the same label and IoU ≥ 0.5; misses within 0.05 of the confidence threshold are reported but do not block |
| Classifier pipeline | same top-1 label; max probability delta ≤ 0.01 passes, 0.01–0.05 needs your decision, above 0.05 fails |
| Encoder pipeline | cosine ≥ 0.99 on every image |

Thresholds are fixed. The agent fixes the cause of a failure and never loosens a threshold.

### The classifier decision band

When a resize kernel cannot be reproduced exactly, a classifier with identical weights can land
a few hundredths away from the reference. If top-1 agrees on every image and the maximum
probability delta is between 0.01 and 0.05, the result is `needs_decision`:

1. The agent checks the original resize method and tests only plausible corrections.
2. If the delta stays in the band, it shows you the delta, the affected files and what it tried.
3. You choose: investigate further, or accept with a written reason
   (`--accept-delta "<reason>"`). The reason is printed in the model card and flagged to the
   reviewer.

Only you can accept. In an unattended run the agent writes the question to `QUESTIONS.md` and
leaves the result at `needs_decision`.

### The model card

`scaffold` writes `MODEL_CARD.md`. The header table and provenance are filled from your intake
answers, and `lint` fills the parity tables from the evidence. You fill in the sections marked
`TODO`:

- **Training data:** the data, number of images, label source and known biases;
- **Intended use and region:** where and on what imagery the model is expected to work, and
  where it is not;
- **Conversion recipe:** the exact export command or script (framework version, opset, any
  wrapper modules such as baked-in NMS or preprocessing).

Lint blocks packaging while any `TODO` remains. "Unknown" is an acceptable answer; a guess is not.

### Duplicates and overlap

Lint compares your model with the published zoo catalogue:

- the same model id is a blocking error;
- a zoo model from the same upstream repository is a warning. The agent compares predictions
  with the hosted bundle; if they match, the weights are already in the zoo;
- another model for the same domain and task is an informational warning.

## 3. The submission package

`prepare-submit` runs `lint`, builds `<model_id>-submission.zip` with `package`, re-checks it
with `verify`, and shows the upload preview (`submit --dry-run`). It stops at the first failure
and names the failed stage; it never logs in to Hugging Face or uploads. A built zip is not yet a
submission. The package holds the
engine bundle, the zoo compliance files (`ATTRIBUTION.md`, `CONVERSION.md`, `SOURCE.md`,
`SOURCE_ARTIFACT.json`), the evidence of every check, your reference predictions, and
`submission.json`.

What never leaves your machine:

- your parity images;
- your email address;
- local file paths (replaced by `<workspace>` and `~`).

The agent asks before anything is uploaded or any issue is opened.

## 4. Submission and review

The hand-off has two steps:

1. **Hugging Face intake (you).** After you read the `prepare-submit` preview and agree to a
   public upload, run the `submit ... --confirm-public` command it printed (your agent runs it for
   you once you say yes). It uploads the zip, `submission.json` and a short README to
   `submissions/<model_id>/<timestamp>/` in a new pull request on the Hugging Face repository
   `ai-for-good-lab/sparrow-model-zoo-submission`, and prints the pull request link and the
   `status` command for it. You need a Hugging Face Write token. The pull request is public from
   the moment it is opened, so only submit weights you may redistribute.
2. **Publishing (maintainers only).** The zoo maintainers review the pull request and publish
   approved models to the zoo (Zenodo release and catalogue) with their own release tools.

The agent runs the returned `status` command for that exact pull request and reports the
link and state. `draft` or `open` means submitted for review, not published. A closed one
has a decision in its last comment. Pull requests are never merged. This ends the upload;
the agent does not act on review comments without your agreement.

To answer a review comment, fix the bundle and re-run `prepare-submit`. Once a submission is
recorded, its preview is an update of the same pull request on the same repository, and the
printed command (with `--repo` and `--pr`) pushes a new revision there after you agree to it.

The printed command is bound to the previewed zip hash (`--expected-sha256`): if the zip changes
after the preview, `submit` uploads nothing and asks you to re-run `prepare-submit`. `submit`
uploads a private, verified snapshot of the zip, never bytes that changed after the check. If the
latest `prepare-submit` failed, `submit` refuses to upload an older package until a new
`prepare-submit` passes.

On review:

1. The reviewer re-runs `verify` and reads the evidence files.
2. The reviewer checks the licence and the source of the weights against `SOURCE.md` and the
   hashes in `SOURCE_ARTIFACT.json`.
3. On approval the reviewer sets the fields listed in `submission.json` under
   `review_required.set_on_approval`. For a licence with no conditions these are
   `hosting_status = "hosted"`, `rights_status = "verified"` and
   `conversion_permission = "verified"`; for a licence with conditions (non-commercial, no
   derivatives, share-alike) they are `hosted_restricted`, `conditional` and `conditional`. The
   reviewer also removes the "Unreviewed submission" banner from the model card. Until then the draft entry stays `pending_rights` and the zoo does not host the
   weights.

## 5. When something goes wrong

| Situation | What happens |
|---|---|
| You do not know the weights licence | The agent asks you to find it; it never guesses one |
| Audio or video model | The agent stops before downloading weights |
| Three failed conversion attempts, or no engine contract fits | The agent writes `engine_gap_report.md`; with your consent it opens an issue on Sparrow Engine |
| A gate fails | The agent fixes the cause and re-runs; thresholds are not changed |
| A fact for the model card is unknown | The agent asks you |
| The upload timed out and there is no matching receipt | Check Hugging Face for the submission before considering another attempt. Do not blindly retry |
| The upload succeeded but the status check failed | Keep the pull request link and retry `status` only |

Bugs in the uploader itself: see [SUPPORT.md](../SUPPORT.md).
