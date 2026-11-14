# SAMP protocol state machine

This specification defines the records, transitions, and invariants of a SAMP
round. The implementation coverage appears in
[STATE_MACHINE_IMPLEMENTATION_STATUS.md](STATE_MACHINE_IMPLEMENTATION_STATUS.md).

## 1. Roles and trust boundary

| Role | Responsibility | Current boundary |
|---|---|---|
| Aggregation server | Select an eligible roster, collect records, homomorphically aggregate, post one candidate | Fully malicious in the formal protocol |
| Client | Commit to one canonical input, upload one consistent ciphertext, verify manifests, hold a key share when assigned, and return post-beacon tags | Fewer than `t` clients are statically and passively corrupted in the theorem |
| Key holder/decryptor | Verify authorization and release one transcript-bound partial decryption | Must never release for an unauthorized ciphertext |
| Bulletin board | Expose one consistent, append-only value for each labeled stage | Assumed consistent; current quorum witnesses are a single-host prototype |
| Randomness beacon | Emit a public value unpredictable before candidate fixation and consistent for all clients | Abstract paper assumption; the current commit/reveal smoke is one prototype adapter |

The current processes share one trusted host and administrative domain.

## 2. Identifiers and canonical digests

Every record must include or be transitively bound to:

- `protocol_version`;
- `setup_epoch_id`;
- `round_id` unique within the epoch;
- `stage`;
- `previous_stage_digest`;
- `roster_digest` once the roster exists;
- `public_key_digest` and backend identifier;
- `encoding_parameters_digest`;
- `client_id` for client records;
- a canonical payload length and encoding.

The paper uses `e` as its round identifier. In the implementation, the transcript encoding of `e` is the pair `(setup_epoch_id, round_id)`
so that reconfiguration and rounds within one setup cannot collide.

Changing membership starts a new setup epoch and DKG. An aborted round never
reuses commitments, encryption randomness, offsets, ephemeral channel keys, or
beacon contributions.

## 3. State sequence

```text
EPOCH_SETUP
  -> READINESS_OPEN
  -> ROSTER_FIXED
  -> COMMITMENTS_FIXED
  -> UPLOADS_FIXED
  -> DECRYPTION_AUTHORIZED
  -> AGGREGATE_OFFSETS_FIXED
  -> CANDIDATE_FIXED
  -> BEACON_FIXED
  -> TAGS_FIXED
  -> ACCEPTED

Any nonterminal state -> ABORTED
```

There is no transition from `ABORTED` back into the same round. Retrying creates
a new `round_id`; changing a key holder creates a new `setup_epoch_id` and DKG.

## 4. State definitions and transitions

### 4.1 `EPOCH_SETUP`

Inputs:

- participant and key-holder identities;
- threshold `t` and epoch capacity `n`;
- selected threshold-encryption backend;
- real commitment/proof CRS;
- signature and authenticated-channel public keys;
- verification field, projection count, encoding, packing, and modulus bounds.

Output: one board-certified `EpochParameters` record. It binds all public
parameters and implementation version digests.

Required checks:

- DKG completes under the chosen backend;
- no process receives a full private key unless the selected backend explicitly
  has that architecture, in which case it is not a qualifying final backend;
- all participants agree on the exact epoch-parameter digest;
- the real CRS path stores no simulation or extraction trapdoor.

Failure: abort setup. No aggregation round starts.

### 4.2 `READINESS_OPEN`

Clients may post signed readiness notices:

```text
Readiness = (epoch_id, round_id, client_id, ready)
```

Withdrawal is allowed only before roster fixation. Readiness is not an upload
and does not grant seamless membership in the epoch.

### 4.3 `ROSTER_FIXED`

The server selects at least `t` eligible clients and posts one ordered roster:

```text
Roster = (epoch_id, round_id, ordered_client_ids, readiness_digests)
```

The board accepts exactly one roster for the round. The choice may be
adversarial and is public leakage, but it becomes immutable before any honest
upload ciphertext exists. Define `U_1` as this roster and `n_e = |U_1|`.

Failure conditions include duplicate identities, an unregistered identity,
fewer than `t` identities, an incorrect readiness digest, or a second roster.

### 4.4 `COMMITMENTS_FIXED`

Every rostered client posts exactly one signed commitment `D_i` to:

```text
(epoch_id, round_id, client_id, x_i, beta_i[0..4], f_i[0..4])
```

The board fixes:

```text
C_e = {(client_id, D_i)} for exactly client_id in U_1
```

No honest rostered client encrypts its upload before `C_e` is immutable.
Private offset bundles may then be sent over authenticated pairwise channels.
Each bundle for recipient `j` contains `f_i[h](j)` and a hiding evaluation
opening for every `h`.

Failure conditions include a missing commitment, identity-set mismatch,
duplicate commitment, invalid type/dimension, or invalid evaluation opening.
The round aborts before any share release.

### 4.5 `UPLOADS_FIXED`

Each rostered client posts:

```text
Upload = (
    epoch_id,
    round_id,
    client_id,
    commitment_manifest_digest,
    ciphertext,
    commitment_digest,
    private_offset_bundle_digest,
    upload_consistency_proof,
    signature
)
```

The server verifies every identity, signature, proof, and exact set equality
with `U_1`, computes the homomorphic sum, and posts:

```text
M_e = ordered full upload manifest
c   = homomorphic sum of exactly the ciphertexts in M_e
tau_ct = H(epoch || round || roster || C_e || M_e || c)
```

The board fixes one upload manifest and aggregate ciphertext. A missing upload
from a rostered client aborts the round; the server may not replace the client
or finalize a smaller set in the same round.

### 4.6 `DECRYPTION_AUTHORIZED`

Before releasing a partial decryption, each key holder independently verifies:

- the unique roster, commitment manifest, and upload manifest;
- exact equality of their identity sets;
- all signatures and upload-consistency proofs;
- the canonical manifest ordering and digest chain;
- `c` equals the homomorphic sum of exactly the manifest ciphertexts;
- the ciphertext and parameters are valid for the selected backend.

Only then may it return:

```text
PartialDecryption = (
    epoch_id,
    round_id,
    key_holder_id,
    tau_ct,
    partial_decryption,
    validity_proof,
    signature
)
```

Any different ciphertext, digest, or predecessor receives no share. Cached
idempotent retransmission is allowed only for the identical authorized digest.

### 4.7 `AGGREGATE_OFFSETS_FIXED`

Recipient `j` verifies all private evaluation openings addressed to it and
computes, for every projection `h`:

```text
bar_beta_j_h = sum_i f_i_h(j) mod q_v
```

It posts a signed `OffsetRecord` with the aggregate-offset consistency proof
bound to `tau_ct`. The board fixes one manifest `B_e` containing at least `t`
distinct accepted records before a candidate may be posted.

The record set may contain any valid threshold subset. A record with a wrong
opening, sum, round, identity, or authorized-ciphertext digest is rejected.

### 4.8 `CANDIDATE_FIXED`

The combiner uses `t` authorized decryption shares to recover the encoded
aggregate.

For SAMP-Paillier it must:

- canonically unpack every raw slot;
- check that each slot equals the decoded coordinate plus `n_e * Delta_b`;
- check no-carry and plaintext-modulus bounds;
- subtract the public bias.

For SAMP-BFV it must perform centered canonical decoding and enforce the
plaintext-modulus/noise-budget bounds selected for the run.

The server posts exactly one signed, board-fixed candidate vector and its
source digests. Client verification later uses this public vector; clients do
not receive Paillier raw slots.

### 4.9 `BEACON_FIXED`

Only after the candidate is immutable does the beacon emit one public value
bound to:

```text
(epoch_id, round_id, roster_digest, C_e, M_e, c, B_e, candidate_digest)
```

All clients must obtain the same output. The beacon adapter must document why
the value was unpredictable to the server before candidate fixation.

The current commit/reveal adapter aborts on a missing reveal. A concrete
beacon requires an unpredictability and availability argument for its deployment model.

### 4.10 `TAGS_FIXED`

For each projection `h`, every rostered client derives the same challenge and
posts:

```text
TagRecord = (
    epoch_id,
    round_id,
    client_id,
    candidate_digest,
    beacon_digest,
    projection_index,
    pi_i_h,
    tag_consistency_proof,
    signature
)
```

The board requires exactly one valid response from every client retained in
`M_e`. Each verifier checks signatures, proofs, exact identity equality, and
the unique `B_e`; reconstructs each aggregate offset from any `t` valid
records; recomputes the tag sums; and evaluates all five projection equations.

A missing, duplicate, replayed, stale, unsigned, forged, or inconsistent tag
aborts the round.

### 4.11 `ACCEPTED` and `ABORTED`

`ACCEPTED` records the candidate digest, complete transcript digest, and
verification outcome. Only then may the decoded aggregate update the FL model.

`ABORTED` records the first public failure stage and reason code. It must not
include secret-dependent diagnostic data. The same round never resumes.

## 5. Global invariants

1. One immutable board value exists per labeled stage and round.
2. Roster, commitment, and upload identity sets are exactly equal.
3. No honest upload encryption precedes roster and commitment fixation.
4. No honest partial decryption is released for a ciphertext other than the
   unique manifest-derived sum.
5. `B_e` is fixed before the candidate.
6. The candidate is fixed before the beacon.
7. Every accepted tag opens the same commitment used by the upload proof.
8. Every signature, proof, and digest includes epoch, round, role, and stage
   domain separation.
9. The accepted aggregate is in the public canonical range based on `n_e`.
10. Membership changes start a new epoch and DKG.

## 6. Failure and retry policy

| Failure | Current protocol result | Retry rule |
|---|---|---|
| Withdrawal before roster fixation | Client omitted from roster | Continue before fixation |
| Missing commitment/upload/tag from a rostered client | Abort | New round with fresh roster and randomness |
| Fewer than `t` valid decryptors or offset records | Abort | New round; if membership changes, new setup epoch and DKG |
| Invalid proof, signature, opening, digest, or canonical encoding | Abort and record public reason | New round; do not reuse artifacts |
| Board equivocation or rollback | Abort | Operational recovery outside the theorem; preserve audit evidence |
| Beacon unavailable or inconsistent | Abort | New round with fresh beacon context |

Tests exercise the transitions and rejection conditions listed above.

## 7. Mapping to current code

| Required element | Existing starting point | Gap before final implementation |
|---|---|---|
| Signed canonical records | `real_threshold.protocol`, `real_threshold.wire` | Extend schemas to epoch, commitments, proofs, offsets, and all predecessor digests |
| Quorum-certified board prototype | `QuorumBoard`, witness services, durable state-machine runtime | The abstract stage sequence now stores and re-verifies complete stage-QC chains on a trusted host; the board still lacks independent administrative fault domains and a final multi-host implementation |
| Manifest-bound share release | `AggregateReleaseGate`, BFV party service | Add commitment and proof verification and final backend adapters |
| Threshold Paillier/BFV components | `real_threshold.backends` and service code | Must meet the theorem's DKG and share-simulation assumptions before a final-backend claim |
| Candidate-bound challenge | beacon and verification helpers | Select and justify the final beacon model |
| Projection verification | `real_threshold.verification` | Replace pairwise-mask smoke with the theorem's committed Shamir-offset and proof relations |
| FL bridge | opt-in real-threshold BFV path | Add every state through final tag acceptance for the full model |

## 8. State-machine acceptance tests

The implementation test suite must include at least:

- honest SAMP-Paillier and SAMP-BFV completion;
- second roster, manifest fork, rollback, and cross-round replay;
- missing, duplicated, and extra identities at every manifest stage;
- substituted target ciphertext and homomorphic modification;
- corrupted-identity re-signing with an invalid proof;
- invalid commitment type, vector range, polynomial degree, and opening;
- inconsistent aggregate-offset share;
- candidate replacement before and after beacon generation;
- altered, duplicated, missing, and cross-client tag proofs;
- insufficient decryption or offset shares;
- process restart with identical and conflicting cached authorization;
- membership change requiring a new epoch/DKG;
- abort followed by a fresh round with no state or randomness reuse.
