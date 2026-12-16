# SAMP protocol state machine

This specification defines the records, transitions, and invariants of a SAMP
round. The implementation coverage appears in
[STATE_MACHINE_IMPLEMENTATION_STATUS.md](STATE_MACHINE_IMPLEMENTATION_STATUS.md).

## 0. Dropout tolerance after participant selection

The state machine implements the following rules. Sections 1-8 below are
written to conform to them; where any text conflicts with this section, this
section governs.

- **Minimum active set.** Epoch parameters carry `h_min >= 2`; define
  `n_min = t - 1 + h_min`. The roster `R_e`, the committed set, and the
  contributor set `M_e` each contain at least `n_min` identities.
- **Subsets instead of equality.** The committed set is any subset of `R_e`;
  `M_e` is any subset of the committed set. `c` is the homomorphic sum over
  exactly `M_e`, and the authorization digest binds `M_e`.
- **One sum per round.** Stage order fixes `M_e` once per round; a different
  subset requires a fresh round. This blocks same-round subset subtraction.
- **Decryption set fixed before release.** `UPLOADS_FIXED` also fixes the
  decryption set `S` (a subset of the key holders with `|S| >= t`, in
  key-holder order), and the authorization digest binds it:
  `tau_ct = H(head || c || S)`. Each holder in `S` releases its partial
  decryption only for that `tau_ct`, so `S` is known before any share leaves
  a holder (in the paper's threshold decryption each member multiplies its
  key share by the Lagrange coefficient for `S` before adding the flooding
  noise). `DECRYPTION_AUTHORIZED` accepts partials from exactly `S`; a share
  released for `S` is unusable for any other `S'`. The default is `S` = all
  key holders. The OpenFHE BFV service implements this t-of-n: n-of-n key
  generation, then Shamir resharing of each additive secret, and partials
  `lambda_j^S s_j c_1 + e` from the stock lead/main decryption on the
  Lagrange-scaled share ([security status](../real_threshold/SECURITY_STATUS.md)).
- **Re-fixing S for the same sum.** If a member of `S` does not release, the
  coordinator may re-fix `S'` before `DECRYPTION_AUTHORIZED`
  (`DECRYPTION_SET_REFIXED_1`, `DECRYPTION_SET_REFIXED_2`): at most
  `MAX_DECRYPTION_SET_REFIXES = 2` re-fixes per round. The re-fix carries no
  aggregate, so `M_e` and `c` stay as fixed at `UPLOADS_FIXED`; re-fixing `S`
  for a different sum is not possible (that still needs a fresh round). Its
  payload is `S'` and the `tau_ct` of the `S` it replaces, and
  `tau_ct(S') = H(head' || c || S')` uses the new head, so partials released
  for an abandoned `S` do not count for `S'`. `S'` must differ from every `S`
  already fixed in the round. Each key holder keeps a durable release record
  and releases at most once per `(round, S)`, only for the round's one sum,
  and for at most `1 + MAX_DECRYPTION_SET_REFIXES` sets per round.
- **Every release counts toward the statistical leakage budget.** Each set
  `S` that releases yields `|S|` partial decryptions of the same `c`, each
  with fresh flooding noise; an adversary who sees releases for several sets
  (abandoned ones included) gets several noisy samples of the same
  key-dependent values. Every release, not only the one that completes the
  round, is therefore charged to the noise-flooding leakage budget, and the
  flooding parameter must account for up to
  `1 + MAX_DECRYPTION_SET_REFIXES` releases per holder per round on top of
  the per-round count over the key's lifetime.
- **Downstream sets.** Aggregate-offset verification, the candidate range
  bound, and tags use `M_e`, not `R_e`.
- **Two acceptance paths after the beacon.** Fast path: tags from every member
  of `M_e`, then `verify_final`. Fallback path: at least `t` signed shares of
  the aggregate commitment randomness `W = sum_{i in M_e} omega_i`
  (`FALLBACK_OPENINGS_FIXED`), then `verify_fallback`, which checks
  `prod_{i in M_e} D^x_i = Com(x*; W)` on the input commitments and relies on
  commitment binding.
  A round's history contains exactly one of the two paths.
- **Beaconless challenges (random-oracle mode).** `rho_e` is empty. After
  `CANDIDATE_FIXED`, `BEACON_FIXED` stores the seed
  `H("SAMP-RO-CHALLENGE-SEED-V1", setup_epoch_id, round_id, candidate snapshot
  digest)`; no beacon identity signs it, and any verifier recomputes it (a
  restored state with any other seed is rejected). Each challenge vector
  `r_{e,h}` is one SHAKE256 stream over (`SAMP-XOF-CHALLENGE-V1`, seed, h, d,
  q_v), read as `ceil(b / 8)`-byte little-endian words with
  `b = bitlen(q_v - 1)`, masked to `b` bits, rejecting words `>= q_v`
  (rejection sampling, no wide-integer reduction). The epoch-parameter digest
  domain is `SAMP-EPOCH-PARAMETERS-V4` and the round-state wire schema
  `samp-round-state-v7` (v6 added the decryption set; v7 records every `S`
  fixed in the round, for re-fixes), so epochs and stored states under the
  earlier per-coordinate challenge function (V3 / v4), without a fixed
  decryption set (v5), or with a single unrefixable set (v6) are not
  accepted. Since the server can grind
  candidates offline, epoch parameters require `q_v^s > 2^255`, i.e.
  `projections * log2(verification_modulus) > 255`; the prototype default is
  P1 with `q_v = 2^31 - 1` and `s = 9` (278.99 bits); P2 uses the BLS12-381
  scalar field with `s = 2` (509.71 bits). `s = 5` under P1 (155 bits) and a
  single P2 projection (254.86 bits) are rejected. Tag records still bind
  `beacon_digest`. The commit/reveal `derive_beacon` helper, the legacy
  per-coordinate `challenge_vectors` (HashToField of `h:j`), and the
  smoke/regression scripts that use them are kept only to reproduce recorded
  runs.
- **Tag masks over `M_e`, no recovery.** Each `UploadRecord` signs the
  client's per-round X25519 `mask_public_key`, so `UPLOADS_FIXED` fixes `M_e`
  and every mask key together, before any challenge exists. A client masks its
  tags only at `BEACON_FIXED`, only if it is in the fixed `M_e`, only with the
  key in its own fixed upload, and only with peers and keys read from the fixed
  uploads (`verification.ContributorMasker`); no caller-supplied identity list
  or key map is accepted. Mask labels bind the epoch, round, candidate
  snapshot, challenge seed, `M_e`, and projection index. There is no mask
  recovery: a missing tag from any member of `M_e` leaves its masks
  uncancelled, so the round takes the fallback path. Recovering a dropped
  client's masks would let a server that later receives that client's tag
  unmask its individual projections.
- **Mask-key validity, no duplicate exclusion.** `fix_uploads` (and state
  restore) rejects a mask key that is not a canonical X25519 encoding
  (u >= 2^255 - 19, including a set high bit) or has small order, exactly like
  an invalid upload proof: the server must exclude that client. Duplicate keys
  across clients are deliberately not excluded. A client that copies another
  client's key cannot compute the shared masks, so its presence only forces
  the fallback path and leaks nothing; an exclusion rule would instead let a
  malicious client copy an honest client's key to push that honest client out
  of `M_e`.
- **One candidate per round, durably.** An honest client answers at most one
  (candidate, challenge set) pair per round. A round's aggregate offsets and
  masks are single-use: tags for two candidates or two challenge sets in one
  round, under challenges `r` and `r'`, reveal `<r - r', x_i>` for the
  client's own input. Before computing any tag, the client appends
  `round -> (candidate digest, challenge digest)` to its `RoundResponseLog`
  (atomic write, fsync, mode 0600) and refuses any other pair for that round,
  also after a restart; re-answering the recorded pair is allowed. The round
  key binds the setup epoch and round identifier (the legacy manifest flow
  uses a separate domain). Both `ContributorMasker` and the legacy
  `PairwiseMasker` require the log. The X25519 mask key itself is not
  persisted: a client that restarts after uploading cannot produce tags, and
  the round takes the fallback path.
- **Split commitments.** Each client commits its input and its offset
  polynomials separately, with independent generators and independent
  randomness (Pedersen over BLS12-381 G1):
  `D^x_i = g_0^{omega_i} prod_l g_l^{x_{i,l}}` commits the input only;
  `D^f_i = k_0^{rho_i} prod_{h,k} k_{h,k}^{f_{i,h,k}}` commits the
  coefficients of the `s` offset polynomials `f_{i,h}` (degree `t - 1` over
  `Z_{q_v}`, `beta_{i,h} = f_{i,h,0}`). The commitment record carries the
  pair `(D^x_i, D^f_i)`; offset proofs refer to `D^f_i`, the fallback check
  only to `D^x_i`. Reason: a joint commitment to `(x_i, beta_i)` opens, after
  multiplying over `M_e`, to the integer sum of the `beta_i`, while the offset
  records give `F` only modulo `q_v`. Bridging the two requires publishing
  that integer sum (or its quotient by `q_v`), which reveals how often each
  offset coefficient wrapped modulo `q_v`; that is leakage beyond what the
  ideal functionality allows. With the split, the fallback relation contains
  no offset term and holds for every profile (P1 and P2): `x*` and the `x_i`
  are integers far below `q_zk`, so the relation over `Z_{q_zk}` is the
  integer relation. (Under P2, where `q_v = q_zk`, a shift of `x*` by a
  multiple of `q_v` is invisible to the commitment; the candidate range check
  at `CANDIDATE_FIXED` rejects it.)
- **Fallback openings: one release per round, no proof.** Each contributor
  Shamir-shares the input randomness `omega_i` t-of-n modulo `q_zk` (the
  BLS12-381 scalar field) to every roster member inside the private share
  bundle sent at upload time; `rho_i` is never shared. On the fallback path
  each holder `j` releases `W_j = sum_{i in M_e} omega_{i,j}` only for the
  board-fixed `M_e`, signed and bound to the authorization digest, and only
  once per round: before releasing it durably records
  `round -> (authorization digest, M_e digest)` in its `FallbackReleaseLog`
  (atomic write, fsync, mode 0600) and refuses any other pair for that round,
  also after a restart. Reason: `W` for two different subsets `S` and `S'`
  gives the server `W(S) - W(S') = sum_{S \ S'} omega_i - sum_{S' \ S} omega_i`,
  which for subsets differing in one client is that client's `omega_i`; with
  `omega_i` known, `D^x_i` no longer hides `x_i` and the server can test
  guesses for the input. `W_j` carries no proof: a wrong `W_j` (or a wrong
  `omega` share in a bundle) can only make the check fail, so it causes
  rejection, never false acceptance. `verify_fallback` reconstructs `W` from
  any `t` shares `W_j` (further shares must be consistent) and checks
  `prod_{i in M_e} D^x_i = Com(x*; W)`; it does not use `F`.
- **Sealed share bundles bound to their upload.** Each bundle from `i` to `j`
  is sealed with AES-256-GCM under the pairwise key `k_{i,j}`; the associated
  data is `(epoch, round, sender i, recipient j)`, and the opener rebuilds it
  from the context it expects, so a bundle replayed from another round or
  redirected to another pair fails to open and is rejected. The upload
  record's `private_offset_bundle_digest` commits to the list of
  `(recipient, sealed-bundle digest)` of the sender; the server relays that
  list with each bundle. Before using a bundle in a release, holder `j`
  checks that the list hashes to the digest in the sender's signed upload
  record and that its own entry is the digest of the bundle it holds; any
  mismatch aborts the release before anything is logged or released. The FL
  simulations seal relayed offset shares and summed shares the same way
  (associated data: message kind, round, sender, recipient); a share from a
  member of `M_e` that is missing or fails the check rejects the round.

## 1. Roles and trust boundary

| Role | Responsibility | Current boundary |
|---|---|---|
| Aggregation server | Select an eligible roster, collect records, fix the committed set and the contributor set `M_e`, homomorphically aggregate over `M_e`, post one candidate | Fully malicious in the formal protocol |
| Client | Commit to one canonical input, upload one consistent ciphertext and its per-round mask key, verify manifests, hold a key share when assigned, and return masked tags for the one fixed candidate of the round | Fewer than `t` clients are statically and passively corrupted in the theorem; a contributor may drop out after uploading |
| Key holder/decryptor | Verify authorization and release one transcript-bound partial decryption for the one authorized sum of the round | Must never release for an unauthorized ciphertext |
| Bulletin board | Expose one consistent, append-only value for each labeled stage | Assumed consistent; current quorum witnesses are a single-host prototype |
| Challenge oracle | Derive the challenge seed from the fixed candidate (random-oracle mode, Section 0); no party contributes randomness | Any verifier recomputes the seed; the commit/reveal beacon adapter is kept only to reproduce recorded runs |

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

The paper uses `e` as its round identifier. In the implementation, the
transcript encoding of `e` is the pair `(setup_epoch_id, round_id)` so that
reconfiguration and rounds within one setup cannot collide.

The epoch-parameter digest uses domain `SAMP-EPOCH-PARAMETERS-V4`; stored
round states use wire schema `samp-round-state-v7` (Section 0).

Changing membership starts a new setup epoch and DKG. An aborted round never
reuses commitments, encryption randomness, offsets, mask keys, or ephemeral
channel keys.

## 3. State sequence

```text
EPOCH_SETUP
  -> READINESS_OPEN
  -> ROSTER_FIXED
  -> COMMITMENTS_FIXED            (committed set, subset of R_e, >= n_min)
  -> UPLOADS_FIXED                (M_e, subset of committed set, >= n_min; S)
  [-> DECRYPTION_SET_REFIXED_1    (S' for the same c; optional)
   [-> DECRYPTION_SET_REFIXED_2]] (S'' for the same c; optional)
  -> DECRYPTION_AUTHORIZED
  -> AGGREGATE_OFFSETS_FIXED
  -> CANDIDATE_FIXED
  -> BEACON_FIXED                 (random-oracle challenge seed)
  -> TAGS_FIXED                   (fast path)
     | FALLBACK_OPENINGS_FIXED    (fallback path)
  -> ACCEPTED

Any nonterminal state -> ABORTED
```

A round's history contains exactly one of `TAGS_FIXED` and
`FALLBACK_OPENINGS_FIXED`. There is no transition from `ABORTED` back into the
same round. Retrying creates a new `round_id`; changing a key holder creates a
new `setup_epoch_id` and DKG.

## 4. State definitions and transitions

### 4.1 `EPOCH_SETUP`

Inputs:

- participant and key-holder identities;
- threshold `t`, epoch capacity `n`, and `h_min >= 2`, which define
  `n_min = t - 1 + h_min`;
- selected threshold-encryption backend;
- real commitment/proof CRS;
- signature and authenticated-channel public keys;
- verification modulus `q_v`, projection count `s`, encoding, packing, and
  modulus bounds.

Output: one board-certified `EpochParameters` record. It binds all public
parameters and implementation version digests.

Required checks:

- DKG completes under the chosen backend;
- no process receives a full private key unless the selected backend explicitly
  has that architecture, in which case it is not a qualifying final backend;
- all participants agree on the exact epoch-parameter digest;
- the real CRS path stores no simulation or extraction trapdoor;
- `q_v^s > 2^255` (P1: `q_v = 2^31 - 1`, `s = 9`; P2: BLS12-381 scalar field,
  `s = 2`);
- `2 * n * Delta < q_v` with `Delta = 2^(signed_bits - 1) - 1`, so two
  in-range candidates that agree modulo `q_v` are equal.

Failure: abort setup. No aggregation round starts.

### 4.2 `READINESS_OPEN`

Clients may post signed readiness notices:

```text
Readiness = (epoch_id, round_id, client_id, ready)
```

Withdrawal is allowed only before roster fixation. Readiness is not an upload
and does not grant seamless membership in the epoch.

### 4.3 `ROSTER_FIXED`

The server selects between `n_min` and `n` ready clients and posts one ordered
roster:

```text
Roster = (epoch_id, round_id, ordered_client_ids, readiness_digests)
```

The board accepts exactly one roster `R_e` for the round. The choice may be
adversarial and is public leakage, but it becomes immutable before any honest
upload ciphertext exists.

Failure conditions include duplicate identities, an unregistered or unready
identity, fewer than `n_min` or more than `n` identities, an incorrect
readiness digest, or a second roster.

### 4.4 `COMMITMENTS_FIXED`

Each rostered client that is still online posts one signed commitment
`D_i = (D^x_i, D^f_i)` (Section 0), bound to `(epoch_id, round_id, client_id)`
by the signed record:

```text
D^x_i = Com_x(x_i; omega_i)                         input only
D^f_i = Com_f(f_i[0..s-1] coefficients; rho_i)      offset polynomials
```

with independent generator sets and independent randomness `omega_i`,
`rho_i`. The board fixes the committed set, any subset of `R_e` with at least
`n_min` members:

```text
C_e = {(client_id, D_i)} for client_id in the committed set
```

A rostered client that drops before committing is excluded; no honest client
has encrypted yet, so the exclusion reveals nothing. No honest client encrypts
its upload before `C_e` is immutable. Private share bundles may then be sent
sealed under the pairwise keys, with associated data
`(epoch, round, i, j)` (Section 0). Each bundle for recipient `j` contains
`f_i[h](j)` for every `h`, a hiding evaluation opening against `D^f_i`, and
the Shamir share `omega_{i,j}` of the input-commitment randomness.

Failure conditions include fewer than `n_min` commitments, an identity outside
the roster, a duplicate commitment, invalid type/dimension, or an invalid
evaluation opening. The round aborts before any share release.

### 4.5 `UPLOADS_FIXED`

Each committed client that is still online posts:

```text
Upload = (
    epoch_id,
    round_id,
    client_id,
    commitment_manifest_digest,
    commitment_digest,
    ciphertext,
    private_offset_bundle_digest,
    mask_public_key,
    upload_consistency_proof,
    signature
)
```

`mask_public_key` is the client's per-round X25519 key for tag masks. The
server verifies every identity, signature, and proof, rejects mask keys that
are non-canonical or of small order (duplicates across clients are admitted,
Section 0), fixes the contributor set `M_e` (any subset of the committed set
with at least `n_min` members), computes the homomorphic sum over exactly
`M_e`, and posts:

```text
M_e = ordered upload manifest of the contributors
c   = homomorphic sum of exactly the ciphertexts in M_e
S   = decryption set: key holders, |S| >= t, key-holder order (default: all)
tau_ct = H(head || c || S)  (the authorization digest; head binds M_e and S)
```

The board fixes one upload manifest, aggregate ciphertext, and decryption set
per round. A
committed client that drops before uploading is excluded from `M_e`. A
different subset requires a fresh round, so the server cannot obtain two sums
over different subsets in one round.

### 4.5a `DECRYPTION_SET_REFIXED_k` (k = 1, 2)

Optional, before `DECRYPTION_AUTHORIZED`, when a member of the current `S`
does not release. The board fixes:

```text
S'        = new decryption set: key holders, |S'| >= t, key-holder order,
            different from every S already fixed this round
tau_prev  = tau_ct of the S being replaced
tau_ct(S') = H(head' || c || S')   (head' is this snapshot's digest)
```

`M_e` and `c` are unchanged. At most two re-fixes per round; a third
attempt, a re-fix after `DECRYPTION_AUTHORIZED`, or one that names a
different sum is rejected. Each key holder releases at most once per
`(round, S)`, and each release counts toward the leakage budget (Section 0).

### 4.6 `DECRYPTION_AUTHORIZED`

Before releasing a partial decryption, each key holder independently verifies:

- the unique roster, commitment manifest, and upload manifest;
- `M_e` is a subset of the committed set, which is a subset of `R_e`, and each
  has at least `n_min` members;
- all signatures and upload-consistency proofs;
- the canonical manifest ordering and digest chain;
- `c` equals the homomorphic sum of exactly the ciphertexts of `M_e`;
- it is a member of the fixed decryption set `S`, and `tau_ct` binds `S`;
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

Any different ciphertext, digest, decryption set, or predecessor receives no
share. Cached idempotent retransmission is allowed only for the identical
authorized digest. The stage accepts partial decryptions from exactly `S`
(`|S| >= t`); a partial from a key holder outside `S` is rejected.

### 4.7 `AGGREGATE_OFFSETS_FIXED`

Recipient `j` verifies all private evaluation openings addressed to it and
computes, for every projection `h`, over the contributors only:

```text
bar_beta_j_h = sum_{i in M_e} f_i_h(j) mod q_v
```

It posts a signed `OffsetRecord` with the aggregate-offset consistency proof
bound to `tau_ct`. The board fixes one manifest `B_e` containing at least `t`
distinct accepted records before a candidate may be posted.

The record set may contain any valid threshold subset of roster members. The
verifier interpolates the aggregate offsets `F` at 0 from the points
`1 + registered index`; records beyond the first `t` must lie on the same
polynomial. A record with a wrong opening, sum, round, identity, or
authorized-ciphertext digest is rejected.

### 4.8 `CANDIDATE_FIXED`

The combiner uses `t` authorized decryption shares to recover the encoded
aggregate.

For SAMP-Paillier it must:

- canonically unpack every raw slot;
- check that each slot equals the decoded coordinate plus `|M_e| * Delta_b`;
- check no-carry and plaintext-modulus bounds;
- subtract the public bias.

For SAMP-BFV it must perform centered canonical decoding and enforce the
plaintext-modulus/noise-budget bounds selected for the run.

The server posts exactly one signed, board-fixed candidate vector and its
source digests. The state machine rejects a candidate outside the public range
`|x*_j| <= |M_e| * Delta`. Client verification later uses this public vector;
clients do not receive Paillier raw slots.

### 4.9 `BEACON_FIXED`

Only after the candidate is immutable, the state machine stores the
random-oracle challenge seed

```text
H("SAMP-RO-CHALLENGE-SEED-V1", setup_epoch_id, round_id, candidate_digest)
```

No party contributes randomness and no beacon identity signs it; every
verifier recomputes it, and a restored state with any other seed is rejected.
Each challenge vector `r_{e,h}` is one SHAKE256 stream with rejection sampling
(Section 0). Because the server can grind candidates offline, soundness rests
on `q_v^s > 2^255` (Section 4.1).

### 4.10 `TAGS_FIXED` (fast path)

Each contributor in `M_e` answers at most one (candidate, challenge set) pair
per round, recorded in its durable `RoundResponseLog` before any tag is
computed (Section 0). For every projection `h` it derives the challenge and
posts its tags masked with pairwise masks over the fixed `M_e`:

```text
TagRecord = (
    epoch_id,
    round_id,
    client_id,
    candidate_digest,
    beacon_digest,
    tags[0..s-1],
    tag_consistency_proof,
    signature
)
```

The board requires exactly one valid response from every member of `M_e`.
Each verifier checks signatures, proofs, exact identity equality with `M_e`,
and the unique `B_e`; reconstructs the aggregate offsets from any `t` valid
records; sums the tags (the masks cancel over `M_e`); and evaluates all `s`
projection equations

```text
<r_{e,h}, x*> + F_h = sum_{i in M_e} tag_{i,h}   (mod q_v)
```

together with the candidate range check, before `verify_final`.

A duplicate, replayed, stale, unsigned, forged, or inconsistent tag aborts the
round. A missing tag does not abort by itself: masks are not recovered, so the
round takes the fallback path.

### 4.11 `FALLBACK_OPENINGS_FIXED` (fallback path)

Used when some member of `M_e` returns no tag. At least `t` holders post a
signed share `W_j = sum_{i in M_e} omega_{i,j} mod q_zk` of the aggregate
commitment randomness `W = sum_{i in M_e} omega_i`, bound to `tau_ct`; each
holder releases for one `M_e` per round only, recorded durably before release
(Section 0). `W_j` carries no proof. The verifier reconstructs `W` from any
`t` shares and checks, on the input commitments only,

```text
prod_{i in M_e} D^x_i = Com_x(x*; W)
```

The offsets and `F` take no part, so the check holds for P1 and P2.
Soundness rests on commitment binding, not on the challenge, so the choice of
path does not depend on the challenge.

### 4.12 `ACCEPTED` and `ABORTED`

`ACCEPTED` records the candidate digest, complete transcript digest, and
verification outcome of the path taken. Only then may the decoded aggregate
update the FL model.

`ABORTED` records the first public failure stage and reason code. It must not
include secret-dependent diagnostic data. The same round never resumes.

## 5. Global invariants

1. One immutable board value exists per labeled stage and round.
2. `M_e` is a subset of the committed set, which is a subset of `R_e`; each has
   at least `n_min = t - 1 + h_min` members.
3. No honest upload encryption precedes roster and commitment fixation.
4. Exactly one contributor set, one aggregate ciphertext, and one decryption
   set `S` exist per round; no honest partial decryption is released for a
   ciphertext other than the sum over that `M_e`, or for another `S`.
5. `B_e` is fixed before the candidate.
6. The candidate is fixed before the challenge seed, which is derived from it.
7. An honest client answers at most one (candidate, challenge set) pair per
   round, also across restarts.
8. Every accepted tag opens the same commitment used by the upload proof.
9. Every signature, proof, and digest includes epoch, round, role, and stage
   domain separation.
10. The accepted aggregate is in the public canonical range based on `|M_e|`.
11. A round's history contains exactly one acceptance path.
12. Membership changes start a new epoch and DKG.

## 6. Failure and retry policy

| Failure | Current protocol result | Retry rule |
|---|---|---|
| Withdrawal before roster fixation | Client omitted from roster | Continue before fixation |
| Rostered client misses its commitment, or committed client misses its upload | Client excluded; continue if at least `n_min` remain | Otherwise abort; new round with fresh roster and randomness |
| Contributor in `M_e` returns no tag | Fallback path (`FALLBACK_OPENINGS_FIXED`) | Abort only if fewer than `t` valid opening shares |
| Fewer than `t` valid decryptors, offset records, or fallback opening shares | Abort | New round; if membership changes, new setup epoch and DKG |
| Candidate out of range or projection equation fails | Abort | New round; do not reuse artifacts |
| Invalid proof, signature, opening, digest, mask key, or canonical encoding | Abort and record public reason | New round; do not reuse artifacts |
| Second candidate or challenge set for a round | Honest clients refuse (`RoundResponseLog`) | New round |
| Board equivocation or rollback | Abort | Operational recovery outside the theorem; preserve audit evidence |

Tests exercise the transitions and rejection conditions listed above.

## 7. Mapping to current code

| Required element | Existing starting point | Gap before final implementation |
|---|---|---|
| Signed canonical records | `real_threshold.protocol`, `real_threshold.wire`, `real_threshold.state_machine` | Real commitment, offset, and tag proofs behind the abstract backend |
| Quorum-certified board prototype | `QuorumBoard`, witness services, durable state-machine runtime | The stage sequence stores and re-verifies complete stage-QC chains on a trusted host; the board still lacks independent administrative fault domains and a final multi-host implementation |
| Subset rules and `n_min` | `EpochParameters.n_min`, `fix_commitments`, `fix_uploads` | Revised privacy and verifiability proofs (Section 0) |
| Manifest-bound share release | `AggregateReleaseGate`, BFV party service | Add commitment and proof verification and final backend adapters |
| Threshold Paillier/BFV components | `real_threshold.backends` and service code | Must meet the theorem's DKG and share-simulation assumptions before a final-backend claim |
| Candidate-bound challenge | `BeaconRecord.derive`, `round_challenges` (XOF) | None for the random-oracle mode |
| Projection verification | `check_candidate_range`, `aggregate_projection_check`, `verification.ContributorMasker`, `RoundResponseLog` | Joint tag proof backend |
| Fallback verification | `real_threshold.fallback` (`shamir_share` of `omega_i`, `PrivateShareBundle`, `FallbackOpeningReleaser` with `FallbackReleaseLog`, `verify_fallback`) and `real_threshold.bls12_381` (G1, Pedersen) | Real upload/offset/tag NIZKs over `D^x_i`/`D^f_i` (tests use `TestOnlyAssumedProofsBackend`); a constant-time curve library for client-side commitments |
| FL bridge | `encryption.samp_verify` (post-candidate tags, s = 9, same check); opt-in real-threshold BFV path | Add every state through final acceptance for the full model |

## 8. State-machine acceptance tests

The implementation test suite must include at least:

- honest SAMP-Paillier and SAMP-BFV completion;
- second roster, manifest fork, rollback, and cross-round replay;
- duplicated and extra identities at every manifest stage; missing identities
  down to `n_min` accepted, below `n_min` rejected;
- a second contributor subset in one round, and shares bound to another
  subset;
- substituted target ciphertext and homomorphic modification;
- corrupted-identity re-signing with an invalid proof;
- invalid commitment type, vector range, polynomial degree, and opening;
- invalid, small-order, and non-canonical mask keys; duplicate keys admitted;
- inconsistent aggregate-offset share;
- candidate replacement before and after the challenge seed; substituted seed
  on restore;
- candidates moved by multiples of `q_v` (range check) and values moved between
  in-range coordinates (projection check);
- altered, duplicated, and cross-client tag proofs; a missing tag leading to
  the fallback path;
- a second candidate or challenge set refused by the response log, also after
  restart;
- fallback acceptance with at least `t` opening shares; fewer shares rejected;
  path exclusivity;
- insufficient decryption or offset shares;
- process restart with identical and conflicting cached authorization;
- membership change requiring a new epoch/DKG;
- abort followed by a fresh round with no state or randomness reuse.
