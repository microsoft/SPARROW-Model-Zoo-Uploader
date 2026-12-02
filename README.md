# Sparrow Model Zoo Uploader

**An agent toolkit for putting your model in the Sparrow model zoo.** Give an AI coding agent
one prompt. It installs the tools it needs, converts your image model to a
[Sparrow Engine](https://github.com/microsoft/SPARROW-Engine) bundle, proves the converted model
gives the same results as the original, packages it with that proof, and, after you agree to a
public upload, submits it as a pull request on the Hugging Face submission repository
[`ai-for-good-lab/sparrow-model-zoo-submission`](https://huggingface.co/ai-for-good-lab/sparrow-model-zoo-submission).
The zoo maintainers review that pull request and publish approved models to the zoo (Zenodo
release and catalogue); contributors never publish to Zenodo themselves. You answer a few questions; you do not need to install anything
or write code.

![You paste one prompt, your AI agent sets up, converts, checks and packages the model, and the Sparrow model zoo reviews and publishes it](docs/images/agentic-workflow.svg)

It works as a plugin or skill for coding agents. It has been run end to end with
**Claude Code**, **GitHub Copilot CLI** and **OpenAI Codex CLI**. Other agents that can run
shell commands and read files (Gemini CLI, Cursor and others) should also work.

**Supported models:** image **detectors**, **classifiers** and **image encoders** (camera-trap,
overhead, marine or general images). Sparrow Engine also runs audio models; this version of the
uploader does not package them yet. Video models are not supported by the engine.

There are two ways to use it:

1. **[Let your agent do everything](#quick-start-let-your-agent-do-it)** (recommended). You need
   only an AI coding agent.
2. **[Run the command-line tool yourself](#manual-workflow-command-line)**, for developers who
   want to drive each step.

For what to prepare and how the zoo review works, read the [submission guide](docs/user-guide.md).
To fine-tune your own ResNet-50 or EfficientNet-B0 classifier in the Sparrow fine-tune service
instead of publishing it, see [local training package](#local-training-package-for-the-sparrow-fine-tune-service).

## Quick start: let your agent do it

### What you need

- **An AI coding agent** that can run commands on your computer, for example
  [Claude Code](https://docs.anthropic.com/en/docs/claude-code),
  [GitHub Copilot CLI](https://github.com/features/copilot/cli) or
  [Codex CLI](https://github.com/openai/codex). Nothing else needs to be installed first: the
  agent installs Python, the uploader and the Sparrow Engine for you.
- **Your model**: a download link, a file on your computer, or the name of a public model.
- **The licence of the model weights** (any licence; the zoo reviewer decides how to host it).
- **10–50 of your own images** the model should work on (recommended; the agent uses them to
  prove the converted model matches the original).
- **A free [Hugging Face](https://huggingface.co/join) account**, only for the final submission.
  The agent checks whether you have one and walks you through it.

### Start

Open your agent in an empty folder and paste this prompt, with your model filled in:

```text
Get https://github.com/microsoft/SPARROW-Model-Zoo-Uploader and follow its skill,
skills/sparrow-model-uploader/SKILL.md, to convert my model and submit it to the
Sparrow model zoo's Hugging Face submission repository. Set up every tool you need yourself, explain each step to me in
plain words, and ask me before installing anything that needs administrator rights.

My model: <download link, file path, or model name>
```

That is the whole setup. The agent reads the skill in this repository and takes it from there.

### What happens next

| The agent does | You do |
|---|---|
| Installs [uv](https://docs.astral.sh/uv/) (which brings Python), the `sparrow-uploader` tool and the Sparrow Engine, then checks they work | Say yes to the installs |
| Asks about your model: where it comes from, its licence, who made it, what it detects or classifies | Answer the questions |
| Converts the model to ONNX and builds the engine bundle | Nothing |
| Runs the original and the converted model on your images and compares the results | Point it to your images |
| Writes the model card and packages everything with the evidence | Read and correct the model card |
| Checks your Hugging Face login, shows exactly what will be uploaded, and submits only after you confirm | Log in to Hugging Face yourself, then say yes |
| Reports the zoo reviewer's comments and fixes what they ask for | Nothing, unless asked |

If a check fails, the agent fixes the cause and runs it again; it is not allowed to loosen a
check to get a pass. If the engine cannot run your kind of model, the agent stops and drafts a
report for the Sparrow Engine team instead.

The agent never needs your Hugging Face token in the chat. When it is time to submit, it asks
you to log in yourself in a terminal.

### Optional: install as a plugin

Installing the skill as a plugin lets you skip the long prompt and just say *"Help me submit my
model to the Sparrow model zoo."* Pick the command for your agent:

```bash
# Claude Code
claude plugin marketplace add microsoft/SPARROW-Model-Zoo-Uploader
claude plugin install sparrow-model-uploader

# GitHub Copilot CLI
copilot plugin install microsoft/SPARROW-Model-Zoo-Uploader

# Gemini CLI (extension format checked against the docs, not yet run end to end)
gemini extensions install https://github.com/microsoft/SPARROW-Model-Zoo-Uploader

# Any agent that reads a skills folder, once the CLI is installed (see below)
sparrow-uploader install-skill --target claude     # ~/.claude/skills
sparrow-uploader install-skill --target copilot    # ~/.copilot/skills
sparrow-uploader install-skill --target codex      # ~/.agents/skills
sparrow-uploader install-skill --dest /path/to/skills
```

### For AI agents reading this

Start at [`skills/sparrow-model-uploader/SKILL.md`](skills/sparrow-model-uploader/SKILL.md) and
follow its stages in order. Stage S0 sets up the user's environment from nothing. Use the
`sparrow-uploader` commands for every check; do not write your own. Ask before any install that
needs administrator rights, and never ask the user to paste a token into the conversation.

## How it works

The repository contains two parts:

- **The agent skill** (`skills/sparrow-model-uploader/`). It tells the agent what to ask you, how
  to convert your model to ONNX, which checks to run, and what to do when a check fails.
  Third-party models differ a lot in framework, preprocessing and output format, so the
  conversion itself is agent work.
- **The `sparrow-uploader` command-line tool.** It runs the fixed checks the same way for every
  model: ONNX validation, engine manifest generation, a run in the real engine, parity against
  the original model, bundle lint, packaging, verification and submission. Every command writes
  an evidence file, and the submission package carries that evidence to the zoo reviewer.

The agent calls the tool for every check. The steps:

```mermaid
flowchart LR
    A[1. Check<br/>doctor · init<br/>tools, licence, source, rights,<br/>your parity images] --> B[2. Convert<br/>agent exports ONNX<br/>validate · fit<br/>checker, CPU run, engine contract]
    B --> C[3. Bundle<br/>scaffold · model card · smoke<br/>manifest, labels, run in spe]
    C --> D{4. Parity<br/>raw tensors, then<br/>original code vs spe}
    D -- pass --> E[5. Prepare<br/>prepare-submit: lint · package ·<br/>verify · upload preview<br/>no upload, no login]
    D -- classifier delta 0.01–0.05:<br/>you accept with a reason --> E
    E -- you agree to a<br/>public upload --> G[6. Submit<br/>returned submit command<br/>Hugging Face pull request · status]
    G --> F([7. Maintainers<br/>review the pull request,<br/>publish to Zenodo and catalogue])
    A -. not an image model or<br/>licence unknown .-> X([Stop or<br/>engine-gap report])
    B -. no engine contract fits .-> X
    D -. fail .-> B
    E -. blocking lint item .-> C
```

Each step writes `.sparrow-upload/<model_id>/evidence/<step>.json` with a result of `pass`,
`warn`, `fail` or `skipped`. Dotted arrows show early exits and where the agent goes back when a check fails. A failed gate is
fixed at its cause; the skill forbids loosening a threshold to get a pass.

## Manual workflow (command line)

Use this if you want to run each step yourself, or to script the uploader. The agent runs the
same commands.

### Requirements

- Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/).
- Sparrow Engine's `spe` command, version 0.1.30. It is not on PyPI (the `sparrow-engine` wheel
  there is the Python API only). Install it with
  `brew install microsoft/sparrow-engine/sparrow-engine`, or download
  `sparrow-engine-cpu-0.1.30-<platform>.tar.gz` from the
  [v0.1.30 release](https://github.com/microsoft/SPARROW-Engine/releases/tag/v0.1.30), extract
  it and put its `bin/` on `PATH`.
- The licence of your model **weights**.
- 10–50 of your own images the model should work on (recommended; see the guide).

### Install

The command-line tool (not on PyPI yet; install from this repository):

```bash
uv tool install git+https://github.com/microsoft/SPARROW-Model-Zoo-Uploader
sparrow-uploader doctor
```

Models whose source is PyTorch or Ultralytics need the optional extra for the raw-parity check:

```bash
uv tool install 'sparrow-model-uploader[ultralytics] @ git+https://github.com/microsoft/SPARROW-Model-Zoo-Uploader'
```

The extra installs Ultralytics (AGPL-3.0) into your environment for conversion only. It does not
change the uploader's MIT licence. A model converted with it gets `AGPL-3.0` in its bundle's
framework licences. Extras combine: `[ultralytics,submit]`.

### Run the steps
```bash
M=my-deer-detector
sparrow-uploader init --model-id $M --task detector --domain camera_trap --license MIT \
  --source https://example.org/weights --developer "My Lab" --reference https://doi.org/... \
  --description "Deer detector" --submitter my-hf-user --parity-data ./my_images \
  --rights-holder "My Lab" --license-url https://example.org/LICENSE \
  --display-name "My Deer Detector" --source-weights ./downloaded/weights.pt
sparrow-uploader validate --model-id $M model.onnx
sparrow-uploader fit --model-id $M
sparrow-uploader scaffold --model-id $M --labels labels.txt --license-file LICENSE.txt \
  --preprocess letterbox --normalization unit --interpolation cv2_bilinear \
  --family MyFamily --version v1 --geo-scope regional --geo-regions north_america
# edit the bundle's MODEL_CARD.md and replace every TODO
sparrow-uploader smoke --model-id $M
sparrow-uploader parity raw --model-id $M --source-torchscript model.pt
sparrow-uploader parity pipeline --model-id $M --reference reference_predictions.json
sparrow-uploader prepare-submit --model-id $M --out dist   # lint, package, verify, upload preview
```

`prepare-submit` runs `lint`, `package`, `verify` and `submit --dry-run` and stops at the first
failure (`"result": "fail"` with the failed `stage`). It never logs in or uploads. On success it
prints `"stage": "ready_for_confirmation"`, the destination, the zip with its size and sha256,
the upload preview, and `next_command`: the exact `submit ... --confirm-public` command, with
absolute paths and `--expected-sha256` set to the previewed zip hash. A packaged zip is not yet
submitted. The single steps (`lint`, `package`, `verify`) still work on their own.

`submit` copies the zip to a private snapshot, verifies and hashes that snapshot, and uploads only
those bytes. With `--expected-sha256` it refuses, before any upload, when the zip no longer
matches the preview (for example after a re-package): re-run `prepare-submit` and confirm the new
preview. If the latest `prepare-submit` failed, `submit --confirm-public` refuses to upload an
older package until a new `prepare-submit` passes (`--dry-run` still works).

Every command prints JSON on stdout. Exit codes: `0` pass or warn, `1` gate failed, `2` usage or
input error. `sparrow-uploader <command> --help` lists all options;
`sparrow-uploader capabilities` lists what the installed engine can run.

### Submit

`submit` opens a pull request with the zip on the Hugging Face repository
[`ai-for-good-lab/sparrow-model-zoo-submission`](https://huggingface.co/ai-for-good-lab/sparrow-model-zoo-submission).
It needs the `[submit]` extra and a Hugging Face **Write** token
([settings/tokens](https://huggingface.co/settings/tokens)) in `HF_TOKEN` or from `hf auth login`.

```bash
uv tool install 'sparrow-model-uploader[submit] @ git+https://github.com/microsoft/SPARROW-Model-Zoo-Uploader'
sparrow-uploader prepare-submit --model-id my-detector --out dist   # checks + preview, no upload
# read the preview; run the printed next_command only if you agree to a public upload, e.g.
sparrow-uploader submit --model-id my-detector --workspace /abs/.sparrow-upload \
  --zip /abs/dist/my-detector-submission.zip --expected-sha256 <previewed sha256> \
  --confirm-public                                                  # open the pull request
sparrow-uploader status --model-id my-detector                      # review state and comments
```

`submit` prints the pull request link and a `next_command` for `status` with the actual
repository and pull request number.

The pull request and its files are **public** as soon as they are uploaded, before any review.
Submit only weights you are allowed to redistribute. Pull requests are never merged: the zoo
maintainers review the submission, publish approved models to the zoo (Zenodo release and
catalogue) through their own release process, comment the decision and close the pull request.
Publishing to Zenodo is maintainer-only; the uploader never does it. To answer review comments, fix the bundle,
re-run `prepare-submit`, and after agreeing to its preview run its new `next_command`. Once a
submission is recorded, `prepare-submit` previews an update of the recorded pull request on the
recorded repository, and its `next_command` carries `--repo` and `--pr`, so it pushes a new
revision to the same pull request instead of opening another one. See the
[submission guide](docs/user-guide.md) for what the reviewer checks.

## Local training package for the Sparrow fine-tune service

`prepare-finetune` turns your own image classifier into a package the Sparrow fine-tune service
can train from (a "local base model"). It is not a zoo submission: it runs offline, uploads
nothing, publishes nothing to the zoo, and needs no workspace or ONNX file. You import the ZIP
into your fine-tune service yourself (`POST /v1/base-models/local`). The package is prepared
locally, but once imported into a shared fine-tune service, other users of that service can see
the imported model.

```bash
uv tool install --force 'sparrow-model-uploader[finetune] @ git+https://github.com/microsoft/SPARROW-Model-Zoo-Uploader'
sparrow-uploader prepare-finetune --weights weights.safetensors --labels labels.txt \
  --output resnet50-finetune.zip
sparrow-uploader prepare-finetune --weights weights.safetensors --labels labels.txt \
  --model-arch efficientnet_b0 --output efficientnet_b0-finetune.zip
```

- `--model-arch`: the network the weights belong to. The model must be built with timm
  (PyTorch Image Models, a PyTorch library that offers many image architectures). Only the
  architectures validated with the fine-tune service are accepted: `resnet50` (the default) and
  `efficientnet_b0`. Other names are refused even when timm can build them, and the architecture
  is never guessed from the weights.
- `--weights`: a timm state dict of that architecture saved with safetensors, for example
  `safetensors.torch.save_file(model.state_dict(), "weights.safetensors")` for a model built with
  `timm.create_model("efficientnet_b0", num_classes=N)`. Pickle, `.pt` and `.pth` files are
  refused without being loaded, because loading them can run code.
- `--labels`: UTF-8 text, one label per line, in the order of the classifier head rows, at least
  two labels (a one-class classifier cannot be trained). Blank lines and duplicates are refused.
- The command refuses, and writes nothing, when the safetensors header is malformed, when tensors
  are missing, extra, reshaped, of another dtype or of another architecture than the declared
  one, hold NaN or infinite values, or when the head size differs from the number of labels. It
  then runs one real training step on the CPU, on a copy of the weights, and checks that the loss
  and gradients are finite.
- The ZIP holds exactly two uncompressed files: `weights.safetensors` (your tensors, unchanged)
  and `manifest.json` (`schema` `sparrow-finetune/base-v1`, `pipeline` `conventional_classifier`,
  `model_arch` as declared, your labels, and the sha256 of the weights). It is written to a
  temporary file and moved into place, so an interrupted run leaves no partial package; an
  existing `--output` is replaced only with `--force`.

## What gets checked

| Check | Command | Passes when |
|---|---|---|
| ONNX is valid and portable | `validate` | `onnx.checker` passes, loads in onnxruntime CPU, opset ≥ 17, no external data, no custom ops |
| Engine can run it | `fit`, `smoke` | output layout matches an engine contract; `spe` runs the bundle with sane outputs |
| Conversion is exact | `parity raw` | max abs delta ≤ 1e-3 and cosine ≥ 0.999999 against the original model |
| Preprocessing matches | `parity pipeline` | detectors: every detection matched (IoU ≥ 0.5); classifiers: same top-1, probability delta ≤ 0.01 (0.01–0.05 needs your decision); encoders: cosine ≥ 0.99 |
| Bundle is complete | `lint` | labels, licence text, filled-in model card, unique id, zoo compliance files |

Details: [parity gates](skills/sparrow-model-uploader/references/parity-gates.md).

## What is in the submission package

`<model_id>-submission.zip` contains:

- the engine bundle: `manifest.toml`, `1/model.onnx`, `labels.txt`, `MODEL_CARD.md`,
  `LICENSE.md`, and the generated `ATTRIBUTION.md`, `CONVERSION.md`, `SOURCE.md`,
  `SOURCE_ARTIFACT.json`;
- the evidence file from every step and your reference predictions;
- `submission.json`: a draft zoo catalogue row with the rights fields, tool versions and the
  sha256 of every file. It is marked `hosting_status = "pending_rights"`, and its
  `review_required` block lists the fields the zoo reviewer sets on approval.

It never contains your parity images, your email address, or local file paths.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the code layout, conventions and the Contributor
License Agreement. Report bugs on [GitHub Issues](SUPPORT.md).

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use
of Microsoft trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause
confusion or imply Microsoft sponsorship. Any use of third-party trademarks or logos are subject
to those third-party's policies.

## License

MIT. See [LICENSE](LICENSE). Models you package keep their own licence.
