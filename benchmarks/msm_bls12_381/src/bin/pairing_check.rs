//! Micro-benchmark: BLS12-381 pairing checks (arkworks 0.5).
//!
//! Times three verifier-side checks on random points, each built so that the
//! pairing-product equation holds and asserted to equal 1 in G_T:
//!
//! * `single`: one pairing e(P, Q) (Miller loop + final exponentiation).
//! * `groth16`: one 3-pair product e(A,B) e(C,D) e(E,F) = 1, i.e. three Miller
//!   loops and one final exponentiation, the shape of a Groth16 verification
//!   with e(alpha, beta) folded in.
//! * `gm17`: the two pairing-product equations of a Groth--Maller SE-SNARK
//!   verification, a 3-pair and a 2-pair product, i.e. five Miller loops and two
//!   final exponentiations.
//! * `amine_sect3`: the verifier of the main construction (Sect. 3) of Amine,
//!   Baghery, Pindado and Rafols, "Simulation extractable versions of Groth's
//!   zk-SNARK revisited" (IJIS 2024), proof ([A, C]_1, [B, delta']_2). Its cost
//!   (their Table 1: one verification equation, 3 pairings, one G2
//!   exponentiation, hash to Z_p) is reproduced as:
//!   m = H(x || A || B || delta') with SHA-256 reduced mod r over the
//!   compressed proof bytes, D = delta' + m [delta]_2, and
//!   e(A, B) = e(alpha, beta) e(IC, [gamma]_2) e(C, D) checked as one
//!   3-pair product against the precomputed e(alpha, beta) in G_T.
//!   The equation is reconstructed from Table 1 and from the relation
//!   C = (AB - alpha beta - sum_j a_j (...)) / (delta' + m delta) stated in
//!   their security proof.
//!
//! None of the checks includes the public-input MSM IC = sum_j a_j [..]_1,
//! point decompression or subgroup checks. G2 inputs are passed as affine
//! points (no precomputed G2Prepared), so the line coefficients are computed
//! inside the timed call. Output: one JSON
//! object on stdout. Thread count follows RAYON_NUM_THREADS (multi_pairing
//! parallelizes across pairs).

use std::hint::black_box;
use std::process::Command;
use std::time::Instant;

use ark_bls12_381::{Bls12_381, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::pairing::{Pairing, PairingOutput};
use ark_ec::{CurveGroup, PrimeGroup};
use ark_ff::{PrimeField, UniformRand};
use ark_serialize::CanonicalSerialize;
use sha2::{Digest, Sha256};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;

type Gt = PairingOutput<Bls12_381>;

fn stats(samples: &[f64]) -> String {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    };
    let list: Vec<String> = samples.iter().map(|x| format!("{x:.6}")).collect();
    format!(
        "{{\"runs\": {}, \"mean_ms\": {mean:.6}, \"sample_stdev_ms\": {:.6}, \"median_ms\": {median:.6}, \"min_ms\": {:.6}, \"max_ms\": {:.6}, \"samples_ms\": [{}]}}",
        samples.len(),
        var.sqrt(),
        sorted[0],
        sorted[sorted.len() - 1],
        list.join(", ")
    )
}

fn time<F: FnMut() -> bool>(warmup: usize, reps: usize, mut f: F) -> Vec<f64> {
    for _ in 0..warmup {
        assert!(black_box(f()), "pairing check failed");
    }
    (0..reps)
        .map(|_| {
            let start = Instant::now();
            let ok = black_box(f());
            let ms = start.elapsed().as_secs_f64() * 1e3;
            assert!(ok, "pairing check failed");
            ms
        })
        .collect()
}

fn main() {
    let mut reps = 200usize;
    let mut warmup = 20usize;
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        let value = raw.get(i + 1).unwrap_or_else(|| panic!("missing value for {}", raw[i]));
        match raw[i].as_str() {
            "--reps" => reps = value.parse().expect("--reps"),
            "--warmup" => warmup = value.parse().expect("--warmup"),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }

    let mut rng = ChaCha20Rng::seed_from_u64(20261217);
    let g = G1Projective::generator();
    let h = G2Projective::generator();
    let g1 = |s: Fr| -> G1Affine { (g * s).into_affine() };
    let g2 = |s: Fr| -> G2Affine { (h * s).into_affine() };

    // Bilinearity sanity check.
    let (a, b) = (Fr::rand(&mut rng), Fr::rand(&mut rng));
    assert_eq!(
        Bls12_381::pairing(g1(a), g2(b)),
        Bls12_381::pairing(g1(a * b), h.into_affine())
    );

    // single: e(P, Q) == target.
    let (p, q) = (g1(a), g2(b));
    let target = Bls12_381::pairing(g1(a * b), h.into_affine());
    let single = time(warmup, reps, || Bls12_381::pairing(black_box(p), black_box(q)) == target);

    // groth16: e(aG, bH) e(cG, dH) e(-(ab+cd)G, H) = 1.
    let (c, d) = (Fr::rand(&mut rng), Fr::rand(&mut rng));
    let g16_g1 = [g1(a), g1(c), g1(-(a * b + c * d))];
    let g16_g2 = [g2(b), g2(d), h.into_affine()];
    let groth16 = time(warmup, reps, || {
        Bls12_381::multi_pairing(black_box(g16_g1), black_box(g16_g2)) == Gt::default()
    });

    // gm17: a 3-pair and a 2-pair product, two final exponentiations.
    let (e, f) = (Fr::rand(&mut rng), Fr::rand(&mut rng));
    let gm_g1_2 = [g1(e), g1(-(e * f))];
    let gm_g2_2 = [g2(f), h.into_affine()];
    let gm17 = time(warmup, reps, || {
        Bls12_381::multi_pairing(black_box(g16_g1), black_box(g16_g2)) == Gt::default()
            && Bls12_381::multi_pairing(black_box(gm_g1_2), black_box(gm_g2_2)) == Gt::default()
    });

    // amine_sect3: proof ([A, C]_1, [B, delta']_2), one 3-pair equation after
    // m = H(x || A || B || delta') and D = delta' + m [delta]_2.
    let (alpha, beta, gamma, delta) = (Fr::rand(&mut rng), Fr::rand(&mut rng), Fr::rand(&mut rng), Fr::rand(&mut rng));
    let (sa, sb, sdp, sic, x) = (Fr::rand(&mut rng), Fr::rand(&mut rng), Fr::rand(&mut rng), Fr::rand(&mut rng), Fr::rand(&mut rng));
    let (pa, pb, pdp) = (g1(sa), g2(sb), g2(sdp));
    let mut prefix = Vec::new();
    x.serialize_compressed(&mut prefix).unwrap();
    pa.serialize_compressed(&mut prefix).unwrap();
    pb.serialize_compressed(&mut prefix).unwrap();
    pdp.serialize_compressed(&mut prefix).unwrap();
    let hash_to_fr = |bytes: &[u8]| Fr::from_be_bytes_mod_order(&Sha256::digest(bytes));
    let m = hash_to_fr(&prefix);
    let sc = (sa * sb - alpha * beta - sic * gamma) / (sdp + m * delta);
    let pc = g1(sc);
    let neg_ic = g1(-sic);
    let gamma2 = g2(gamma);
    let delta2 = h * delta;
    let e_alpha_beta: Gt = Bls12_381::pairing(g1(alpha), g2(beta));
    let amine = time(warmup, reps, || {
        let m = hash_to_fr(black_box(&prefix));
        let d = (pdp + delta2 * m).into_affine();
        Bls12_381::multi_pairing(black_box([pa, neg_ic, -pc]), black_box([pb, gamma2, d])) == e_alpha_beta
    });

    let rustc = Command::new("rustc")
        .arg("--version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let threads = std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "default".into());
    println!(
        "{{\"benchmark\": \"bls12-381 pairing checks (arkworks 0.5)\", \"rayon_num_threads\": \"{threads}\", \"rustc\": \"{rustc}\", \"warmup\": {warmup}, \"single_pairing\": {}, \"groth16_3pair_product\": {}, \"gm17_3pair_plus_2pair\": {}, \"amine_sect3_3pair_g2mul_hash\": {}}}",
        stats(&single),
        stats(&groth16),
        stats(&gm17),
        stats(&amine)
    );
}
