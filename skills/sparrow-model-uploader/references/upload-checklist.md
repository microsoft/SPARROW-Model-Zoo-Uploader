# Sparrow model upload checklist

One model, one working copy. The agent updates this sheet by hand, not the
evidence files. Keep it local. Never put credentials here.

- Model and workspace:
- Goal: submit for review / local only (name the requested file)
- Current step and state: S__ | working / waiting / blocked / finished
- Next action or exact question:
- Upload: not sent / outcome unknown / sent (archive hash, repository, request number and link)

## Steps

Use the matching section of `SKILL.md` for commands. Work top to bottom. Check a
box only after adding the result or evidence beside it. A tick is not proof.
If inputs change, reopen the affected steps. Never erase a previous upload receipt.

- [ ] S0 Check support and tools. Image model in scope; `doctor` passes.
- [ ] S1 Confirm the model, source revision, weights licence, rights and contributor details.
- [ ] S2 Run `init`. Check `PROVENANCE.json`, image folder or missing images, and workspace.
- [ ] S3 Inspect upstream inference. Record input, preprocessing, outputs and label order.
- [ ] S4 Export and inspect the ONNX model, or record the inspected upstream ONNX if no conversion is needed.
- [ ] S5 Run `validate`. The checked model is in the bundle.
- [ ] S6 Run `fit`. Record the matching engine method.
- [ ] S7 Run `scaffold`. Check the manifest, version, labels if needed, full licence and completed model card.
- [ ] S8 Run `smoke` in the real engine. Record images tested and result.
- [ ] S9 Run `parity raw` against the original. Record passing measurements.
- [ ] S10 Run `parity pipeline` on the user's images against upstream inference. Record `pass` or the user's reason for `accepted`. Never count `skipped` or `needs_decision`.
- [ ] S11 Run `lint`. Resolve errors, review possible duplicates and report warnings.
- [ ] S12 Run `prepare-submit`. Require `ready_for_confirmation`; record the verified zip, size, SHA-256 and destination. Nothing uploaded yet.
- [ ] S13 Show the preview and warnings. For a local package, hand back the zip and stop here. For submission, wait for an explicit yes to this public upload.
- [ ] S14 Use the approved `submit` command once. Save the receipt above, then run `status` for that same pull request. Report its link and state. Stop before maintainer review.

## Interruptions

Stay on the current step. Leave it only for an unavoidable blocker or one
specific action the user approved. Record the return point **before** leaving:

`S__ | blocker and why required, or explicit approval | one action | return to S__ and check ...`

On success, failure or cancellation, append the outcome and immediately return
to that step. Retry its check, not a possibly completed upload. If still blocked,
leave it unchecked and state exactly what is needed. Do not start another task.
