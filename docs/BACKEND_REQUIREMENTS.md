# SAMP Concrete Backend Requirements


This specification defines the joint commitment and proof interfaces used by
SAMP. The implementation exposes these interfaces through abstract adapters.
The concrete joint proof backend is unimplemented.

## 1. Scope

The backend must bind each rostered identity to one canonical input, five
input-independent offsets, and five degree-below-threshold sharing polynomials.
It must connect this commitment to the encrypted upload, aggregate-offset
records, and post-beacon tags.

The paper denotes a round by `e`. The implementation represents that domain
separation explicitly as `(setup_epoch_id, round_id)`; this is a serialization
mapping for the same round identifier `e`.

The backend targets a fixed roster under fewer than `t` static, passive
client corruptions. DKG, board consistency, threshold-encryption security,
and post-candidate beacon unpredictability are separate protocol assumptions.

## 2. Required algorithms

A candidate backend must specify typed, serializable algorithms equivalent to
the following interface. The interface fixes the algorithm semantics.

| Interface | Required behavior |
|---|---|
| `CSetup(1^lambda)` | Produce the real CRS or public parameters. The real protocol retains no extraction or equivocation trapdoor. |
| `CSimSetup(1^lambda)` | Produce an indistinguishable simulated CRS and compatible extraction and equivocation trapdoors for the proof. |
| `Com(crs, message; randomness)` | Commit to the full typed tuple `(epoch, round, client, x, beta, f)`. |
| `Extract(td_ext, commitment)` | Extract every new adversarial commitment, including executions containing simulated honest commitments and proofs. |
| `EquivCommit/EquivOpen(td_eq, ...)` | Produce commitments distributed like real commitments and later open them to simulator-selected full messages or polynomial evaluations. |
| `EvalOpen/EvalVerify` | Open `f(j)` without revealing other polynomial information; reject inconsistent evaluations. |
| `Prove/Verify` | Prove and verify the three relations below with canonical public-input serialization. |
| `SimProve` | Simulate proofs under the simulated CRS for adaptive, multi-theorem use. |
| `Ext` | Extract a valid witness from every new accepted adversarial proof after simulated honest commitments and proofs. |

All algorithms must define failure behavior, randomness sources, supported
message dimensions, and maximum statement sizes.

## 3. Committed object

For finalized roster `U_1`, client `i` commits before honest upload encryption:

```text
D_i = Com(
    epoch_id,
    round_id,
    client_id=i,
    x_i,
    beta_i[0..s-1],
    f_i[0..s-1],
    randomness=omega_i
)
```

Required type constraints:

- `s = 9` for the current paper configuration (P1; `P1_PROJECTIONS` in `real_threshold/state_machine.py`), `s = 2` under P2;
- every coordinate of `x_i` is a canonical signed `b`-bit integer;
- every `f_i[h]` has degree below `t` over `Z_qv`;
- `f_i[h](0) = beta_i[h]`;
- epoch, round, and client identity are commitment inputs, not external labels;
- vector length and model/update schema are public and transcript-bound.

The implementation must reject a commitment whose dimensions, field elements,
degree, identity, epoch, or round are noncanonical. Extraction failure is a
security-proof bad event, not an implementation fallback that accepts the
record.

## 4. Proof relations

### 4.1 Upload consistency

Public statement:

```text
y_up = (
    public_parameters,
    epoch_id,
    round_id,
    client_id,
    commitment_manifest_digest,
    ciphertext,
    D_i,
    encryption_backend_id,
    encoding_parameters_digest
)
```

Witness:

```text
(x_i, beta_i, f_i, omega_i, encryption_randomness_i)
```

The relation must establish:

1. `x_i` is in the canonical signed range and has the required dimension.
2. `D_i` commits to the exact epoch, round, identity, `x_i`, offsets, and
   degree-below-`t` polynomials.
3. Each polynomial constant equals its corresponding offset.
4. The ciphertext encrypts the exact canonical encryption-domain encoding of
   `x_i` under the transcript-bound public key.
5. For SAMP-Paillier, the relation uses public-bias packing `P_+(x_i)`.
6. For SAMP-BFV, the relation uses centered slot encoding and the selected
   plaintext-modulus bounds.

Paillier and BFV adapters may use different circuits or relations. Their
public inputs and accepted plaintext semantics must remain identical at the
SAMP state-machine boundary.

### 4.2 Aggregate-offset consistency

After recipient `j` authenticates and decrypts the private offset bundles, its
public statement is:

```text
y_off = (
    public_parameters,
    epoch_id,
    round_id,
    client_id=j,
    commitment_manifest_digest,
    ciphertext_manifest_digest,
    authorized_ciphertext_digest,
    aggregate_offset_share[0..s-1]
)
```

The witness contains every evaluation `f_i[h](j)` and its accepted hiding
evaluation opening. The relation verifies the openings against the fixed
`D_i` values and proves, for every `h`:

```text
aggregate_offset_share[h] = sum_i f_i[h](j) mod q_v
```

The proof must not reveal the individual evaluations. At least `t` distinct,
accepted offset records are needed to finalize the aggregate-offset manifest.

### 4.3 Tag consistency

Public statement:

```text
y_tag = (
    upload_statement,
    accepted_upload_proof_digest,
    epoch_id,
    round_id,
    client_id,
    candidate_digest,
    beacon_output_digest,
    projection_index,
    challenge_vector_digest,
    pi_i_h
)
```

The witness opens the same `D_i` used by the upload proof and establishes:

```text
pi_i_h = <r_e_h, [x_i]_qv> + beta_i_h mod q_v
```

The relation must bind the proof to the fixed candidate and post-candidate
beacon output. A proof copied across epochs, rounds, identities, candidates, or
projection indices must fail.

## 5. Required security-property matrix

Each candidate backend must fill the Evidence column with a primary
specification, theorem, or locally checked reduction. Until then its status is
`UNVERIFIED`.

| Property | Why SAMP needs it | Required evidence | Initial status |
|---|---|---|---|
| Real/simulated CRS indistinguishability | Privacy hybrid changes setup mode | Exact theorem and assumptions | UNVERIFIED |
| Commitment hiding and binding | Hide honest values; prevent post-commit changes | Definition and reduction | UNVERIFIED |
| Straight-line extraction of new adversarial commitments | Fix corrupted inputs before honest encryption | Extraction interface and timing argument | UNVERIFIED |
| Equivocal full openings | Replace honest inputs in the same-sum hybrid | Distribution and opening proof | UNVERIFIED |
| Equivocal evaluation openings | Simulate private polynomial-share delivery | Compatible evaluation-opening theorem | UNVERIFIED |
| Evaluation-opening hiding and soundness | Hide other coefficients and reject altered shares | Definition and parameterized bound | UNVERIFIED |
| Adaptive multi-theorem zero knowledge | Simulate all three proof families in one execution | Multi-theorem theorem | UNVERIFIED |
| Simulation extractability after simulated proofs | Stop exposed signing keys from authenticating inconsistent records | Exact SE experiment matching SAMP interfaces | UNVERIFIED |
| Concurrent/sequential composition for polynomial rounds | Paper allows polynomially many sequential rounds | Composition argument and freshness conditions | UNVERIFIED |
| Concrete security parameters | Support an explicit security claim | Curve/field/modulus, failure bounds, estimator output if applicable | TBD |

Vanilla knowledge soundness, Fiat-Shamir heuristics, or extraction in an
experiment that excludes simulated proofs do not automatically satisfy the
simulation-extractability row.

## 6. CRS and lifecycle requirements

The selected backend must document:

- who generates the real CRS;
- whether generation is trusted, distributed, updatable, or transparent;
- which toxic-waste values exist and how they are destroyed;
- how clients authenticate the CRS digest;
- whether a CRS is global, setup-epoch scoped, or circuit scoped;
- whether updates to dimensions, threshold, encoding, or proof relations
  require a new CRS;
- how proof-system and circuit versions are transcript-bound;
- which simulator trapdoors exist only in the proof and never in deployed
  state.

The CRS model is a parameter of the concrete backend and its security argument.

## 7. Encoding and transcript requirements

- Use one canonical binary encoding with explicit version and length fields.
- Reject unknown, duplicate, missing, non-minimal, or out-of-range fields.
- Hash exact encoded bytes with domain-separated labels.
- Bind `epoch_id`, `round_id`, `client_id`, backend identifier, public-key
  digest, roster digest, commitment-manifest digest, and relevant predecessor
  digests into every proof statement.
- Do not use Python pickle length as the protocol wire-size definition.
- Preserve `SAMP-Paillier` and `SAMP-BFV` as distinct backend identifiers.
- Record proof, commitment, opening, CRS, verification-key, and public-input
  byte lengths independently.
