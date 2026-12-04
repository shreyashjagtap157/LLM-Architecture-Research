# Dataset-rights manifests — pending (M-33 readiness)

This directory holds pending dataset-rights manifests, one per dataset
revision, prepared per Section 6.3 of the project goal:

```
datasets/
  manifests/
    pending/
      <dataset-id>/
        <revision>/
```

## Status of this manifest

**PENDING — fail closed.** This manifest is a draft prepared for human
rights review. It is NOT approved, and the dataset-rights gate remains
**CLOSED**. No corpus may be downloaded, materialized, trained on, or
evaluated until an authorized human reviews and approves a specific,
immutable dataset revision (§6.2).

## Placeholder values

The following fields contain placeholder values that MUST be replaced with
real, computed values during human review before the manifest can pass the
gate:

- `dataset.revision` / source `immutable_revision` — full 40-character
  immutable commit SHA of the dataset revision (currently a placeholder).
- `dataset.dataset_card_sha256`, `dataset.terms_snapshot_sha256` — SHA-256
  of the frozen dataset card and terms snapshots.
- `source.license_evidence_sha256` — SHA-256 of the source licence evidence.
- `rights_review.evidence_bundle_sha256` — SHA-256 of the rights evidence bundle.
- `privacy_review.report_sha256` — SHA-256 of the privacy review report.

These placeholders use a valid SHA-256 / SHA-1 hex format so the manifest is
structurally parseable by the gate, but they are NOT real content hashes. The
gate validates structure and recorded attestations only; it does not verify
hashes against actual file contents.

## Gate behavior

Running the gate on this manifest returns an error (fail closed):

```
python experiments/v11_prototypes/dataset_rights_gate.py \
  --manifest datasets/manifests/pending/salesforce-wikitext-wikitext-2-raw-v1/manifest.json \
  --use research_training
```

Expected error: `rights_review.status: must be 'approved'; pending/rejected manifests fail closed`

A manifest passes the gate only when `rights_review.status`,
`privacy_review.status`, and every included source's `rights_status` are all
`"approved"`, and `approved_uses` contains the requested use. Even then, the
output is `ATTESTATIONS_PRESENT_FOR_REQUESTED_USE` — attestation structure
only, **not legal clearance**.

## Dataset

- Repo: Salesforce/wikitext
- Configuration: wikitext-2-raw-v1 (referenced in v10 spec R104)
- Intended use: research_training (readiness only)
