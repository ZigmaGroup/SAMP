# SAMP joint backend security experiment

## 1. Security model

The aggregation server may be malicious. Fewer than `t` clients are statically
and passively corrupted. The board is consistent and the post-candidate beacon
is unpredictable. DKG and threshold-encryption security are separate assumptions.

The joint backend must support polynomially many sequential rounds. In each
round, the adversary may choose the roster, corrupted-client commitments,
uploads, offset records, and tags subject to the public state machine. The
adversary sees equivocal honest commitments and simulated proofs and holds the
signing keys of corrupted clients.

## 2. Required joint syntax

For relation family

```text
R = {UPLOAD, AGGREGATE_OFFSET, TAG}
```

the backend must provide:

```text
JRealSetup(1^lambda, shape) -> pp
JSimSetup(1^lambda, shape)
  -> (pp_sim, td_com_ext, td_com_eq, td_proof_sim, td_proof_ext)

Com(pp, message; randomness) -> commitment
OpenFull(pp, commitment, message, randomness) -> {0,1}
ExtractCommit(td_com_ext, commitment) -> message or failure
EquivCommit(td_com_eq, type) -> (commitment, state)
EquivOpen(td_com_eq, state, message) -> opening

EvalOpen(pp, commitment, polynomial, point; randomness) -> opening
EvalVerify(pp, commitment, point, value, opening) -> {0,1}
EquivEvalOpen(td_com_eq, state, point, value) -> opening

Prove_R(pp, statement, witness) -> proof
Verify_R(pp, statement, proof) -> {0,1}
SimProve_R(td_proof_sim, statement) -> proof
ExtractProof_R(td_proof_ext, statement, proof) -> witness or failure
```

`shape` fixes vector dimensions, threshold, projection count, encryption
adapter, encoding, and circuit versions. The real setup stores no trapdoor.
The simulated setup must produce one compatible public parameter distribution,
not independently secure components whose joint distribution is unproved.

## 3. Stateful simulator interface

The experiment maintains the following tables:

```text
T_commit : commitment -> committed tuple or simulator handle
T_open   : (commitment, opening type, point) -> opened value
T_sim    : ordered simulated (relation, statement, proof) triples
T_ext    : adversarial commitment -> extracted tuple
```

The simulator exposes only operations that correspond to the SAMP execution:

1. `SimCommit(type)` creates an honest commitment before encryption.
2. `SimFullOpen(handle, message)` selects one complete tuple for the current
   privacy hybrid.
3. `SimEvalOpen(handle, point)` opens the polynomial fixed by that selected
   tuple at the requested recipient point.
4. `SimProof(R, statement)` returns a simulated proof and appends it to
   `T_sim`.
5. `RegisterAdversarialCommitment(commitment)` immediately runs commitment
   extraction when the commitment manifest is fixed.

Full and evaluation openings for one commitment must be mutually consistent
within one simulated execution. The simulator cannot answer two openings that
contradict the tuple selected for that transcript.

## 4. Experiment A: setup and simulated-view indistinguishability

The challenger samples a hidden bit `b`.

```text
if b = 0: pp <- JRealSetup(1^lambda, shape)
if b = 1: (pp, trapdoors...) <- JSimSetup(1^lambda, shape)
```

For `b = 0`, honest commitments, openings, and proofs are generated with real
algorithms and valid witnesses. For `b = 1`, the challenger uses the stateful
simulator interface above. The adversary selects the legal public transcript
schedule and outputs a guess `b'`.

The advantage

```text
| Pr[b' = b] - 1/2 |
```

must be negligible. The comparison includes the joint CRS, commitments, full
openings exposed by allowed corruption behavior, evaluation openings delivered
to corrupted recipients, and all three proof families. Proving each marginal
distribution indistinguishable is insufficient.

## 5. Experiment B: commitment extraction at manifest fixation

After arbitrary prior access to simulated honest commitments, openings, and
proofs, the adversary submits a new commitment for a corrupted identity. The
challenger registers it in the commitment manifest and immediately runs:

```text
m_ext <- ExtractCommit(td_com_ext, commitment)
```

The experiment returns `1` if any of the following occurs:

- extraction fails for a commitment later accepted by the protocol;
- the extracted tuple is noncanonical but a later upload proof accepts;
- the adversary later opens the commitment to a different tuple;
- an accepted upload or tag proof extracts a witness inconsistent with
  `m_ext`;
- extraction requires waiting for the upload proof.

The last condition is essential. SAMP fixes corrupted inputs before honest
encryption, so proof-of-knowledge extraction performed only after upload does
not satisfy the privacy hybrid.

## 6. Experiment C: full and evaluation equivocation

The challenger creates an equivocal honest commitment before its final dummy
tuple is selected. It later selects one complete canonical tuple and produces:

- a full opening when required by the proof hybrid;
- polynomial evaluations and hiding openings for every corrupted recipient;
- witnesses for upload, aggregate-offset, and tag proof simulation.

The experiment returns `1` if a verifier rejects a simulator-produced opening,
if an evaluation differs from the selected polynomial, or if the adversary
distinguishes this view from an honest commitment/opening view with
non-negligible advantage.

Evaluation-opening privacy must hold jointly across all points disclosed to
fewer than `t` corrupted clients. A single-opening hiding statement is not
enough.

## 7. Experiment D: proof simulation extractability

The adversary adaptively sees simulated proofs from all three relations and
then outputs `(R*, statement*, proof*)`. A forgery is new when the complete
triple is not an entry in `T_sim`; replay of an identical simulated triple is
handled by the protocol replay rules.

If verification accepts a new triple, the proof extractor must return a valid
witness for the selected relation. In addition:

- an upload witness must match the tuple previously extracted from `D_i` and
  the exact ciphertext and encoding parameters in the statement;
- an aggregate-offset witness must contain accepted openings to every fixed
  `D_i` and sum to the public aggregate offset;
- a tag witness must open the same `D_i` used by the accepted upload proof and
  satisfy the candidate- and beacon-bound tag equation.

The experiment returns `1` if extraction fails, the relation rejects the
extracted witness, or cross-relation commitment binding fails. The security
statement must specify whether it holds in the standard model, ROM, AGM, or
AGM with oblivious sampling and must retain every policy restriction used by
the theorem.

## 8. Composition obligations

A candidate passes only with an argument covering all of these obligations:

| Obligation | Current status |
|---|---|
| One jointly distributed real/simulated setup | `UNRESOLVED` |
| Straight-line extraction of a complete fixed `D_i` before upload | `UNRESOLVED` |
| Stateful full and polynomial-evaluation equivocation | `UNRESOLVED` |
| Privacy of fewer than `t` joint evaluation openings | `UNRESOLVED` |
| Strong simulation extractability for all three relations | `PARTIAL_SOURCE_RESULT` |
| Consistency between commitment extraction and proof extraction | `UNRESOLVED` |
| Concrete vector lifting, parameters, and reduction loss | `UNRESOLVED` |
| Maintained implementation of the combined construction | `NOT_AVAILABLE` |

The 2024 universal-zkSNARK result supplies a relevant strong simulation-
extractability theorem for compiler-safe PIOPs compiled with KZG under its
stated AGM/oblivious-sampling, random-oracle, and one-more-q-SDH conditions. It
also supports commit-and-prove relations. It does not by itself instantiate the
separate SAMP commitment extractor or prove the joint experiment above.

The TCC 2009 two-key commitment abstraction supplies extractable and strongly
equivocal modes and analyzes security after relevant witness-indistinguishable
proof access. Its presented construction and experiment do not directly
provide SAMP's typed vector/polynomial evaluation interface or the complete
composition with the selected universal proof system.

## 9. Primary sources

- [Two-key extractable and strongly equivocal commitments, TCC 2009](https://www.iacr.org/archive/tcc2009/54440311/54440311.pdf), Section 4 and Appendix A.
- [LegoSNARK](https://eprint.iacr.org/2019/142), especially its commit-and-prove and extractable trapdoor polynomial-commitment definitions.
- [Real-world Universal zkSNARKs are non-malleable](https://eprint.iacr.org/2024/721), especially its policy-based simulation-extractability model and Theorem 4.
