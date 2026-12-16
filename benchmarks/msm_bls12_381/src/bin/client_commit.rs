//! One client's input commitment D^x_i = g_0^omega * prod_l g_l^{x_l} in
//! BLS12-381 G1 (arkworks), with the prototype's own generators.
//!
//! * Generators: the d + 1 points of `real_threshold.bls12_381.input_pedersen(d)`
//!   (try-and-increment SHA-512 hash to the curve, cofactor cleared, domain
//!   "SAMP-PEDERSEN-INPUT-BLS12-381-G1-V2|<d>"; g_0 is index 0). Deriving them is
//!   one-time setup per (epoch, d) and is reported separately as
//!   `generator_seconds`; it is not part of the commitment time.
//! * Scalars: x_l uniform in the client input range [-Delta, Delta],
//!   Delta = 2^(bits-1) - 1, and omega uniform in F_r.
//! * Timed: the signed MSM over x (each sign moved onto its base, negation
//!   timed) plus g_0^omega.
//!
//! `--vector` prints a small deterministic test vector (x, omega, commitment,
//! generator digest) for the cross-check against the Python prototype
//! (`check_client_commit.py`). Otherwise one JSON object on stdout.
//! Thread count follows RAYON_NUM_THREADS.

use std::hint::black_box;
use std::process::Command;
use std::time::Instant;

use ark_bls12_381::{Fq, Fr, G1Affine, G1Projective};
use ark_ec::{AffineRepr, CurveGroup, VariableBaseMSM};
use ark_ff::{Field, PrimeField, UniformRand, Zero};
use ark_serialize::CanonicalSerialize;
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;
use sha2::{Digest, Sha256, Sha512};

const INPUT_DOMAIN: &[u8] = b"SAMP-PEDERSEN-INPUT-BLS12-381-G1-V2";
// The G1 cofactor h = 0x396c8c005555e1568c00aaab0000aaab, as in the prototype.
const COFACTOR: [u64; 2] = [0x8c00aaab0000aaab, 0x396c8c005555e156];
const CHUNK: usize = 4096;

struct Args {
    d: usize,
    reps: usize,
    warmup: usize,
    bits: u32,
    seed: u64,
    vector: bool,
}

fn parse_args() -> Args {
    let mut args = Args { d: 472_756, reps: 20, warmup: 3, bits: 16, seed: 20261211, vector: false };
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == "--vector" {
            args.vector = true;
            i += 1;
            continue;
        }
        let value = raw.get(i + 1).unwrap_or_else(|| panic!("missing value for {}", raw[i]));
        match raw[i].as_str() {
            "--d" => args.d = value.parse().expect("--d"),
            "--reps" => args.reps = value.parse().expect("--reps"),
            "--warmup" => args.warmup = value.parse().expect("--warmup"),
            "--bits" => args.bits = value.parse().expect("--bits"),
            "--seed" => args.seed = value.parse().expect("--seed"),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    assert!(args.d > 0 && args.reps >= 2, "need d > 0 and reps >= 2");
    assert!((2..=32).contains(&args.bits));
    args
}

/// `hash_to_g1(domain, index)` of the Python prototype.
fn hash_to_g1(domain: &[u8], index: u64) -> G1Affine {
    let half = Fq::MODULUS_MINUS_ONE_DIV_TWO;
    let mut counter: u32 = 0;
    loop {
        let mut hasher = Sha512::new();
        hasher.update(domain);
        hasher.update([0u8]);
        hasher.update(index.to_be_bytes());
        hasher.update(counter.to_be_bytes());
        let x = Fq::from_be_bytes_mod_order(&hasher.finalize());
        let rhs = x * x * x + Fq::from(4u64);
        if let Some(mut y) = rhs.sqrt() {
            if y.into_bigint() > half {
                y = -y; // the smaller square root, as the prototype
            }
            let point = G1Affine::new_unchecked(x, y).mul_bigint(COFACTOR);
            if !point.is_zero() {
                return point.into_affine();
            }
        }
        counter += 1;
    }
}

/// g_0, g_1..g_d of `input_pedersen(d)`, derived in parallel.
fn input_generators(d: usize) -> Vec<G1Affine> {
    let mut domain = INPUT_DOMAIN.to_vec();
    domain.extend_from_slice(format!("|{d}").as_bytes());
    (0..=d as u64).into_par_iter().map(|index| hash_to_g1(&domain, index)).collect()
}

fn compressed(point: &G1Affine) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(48);
    point.serialize_compressed(&mut bytes).expect("serialize");
    bytes
}

fn generators_digest(generators: &[G1Affine]) -> String {
    let mut hasher = Sha256::new();
    for point in generators {
        hasher.update(compressed(point));
    }
    hex(&hasher.finalize())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn chunk_rng(seed: u64, stream: u64, chunk: usize) -> ChaCha20Rng {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    rng.set_stream(stream);
    rng.set_word_pos((chunk as u128) << 40);
    rng
}

/// x_l uniform in [-delta, delta].
fn client_input(d: usize, seed: u64, delta: u64) -> Vec<i64> {
    let span = 2 * delta + 1;
    (0..d.div_ceil(CHUNK))
        .into_par_iter()
        .flat_map_iter(|chunk| {
            let mut rng = chunk_rng(seed, 4, chunk);
            let len = CHUNK.min(d - chunk * CHUNK);
            (0..len)
                .map(move |_| (rng.next_u64() % span) as i64 - delta as i64)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn field_of(value: i64) -> Fr {
    if value < 0 {
        -Fr::from(value.unsigned_abs())
    } else {
        Fr::from(value as u64)
    }
}

/// The client's commitment: signed MSM over x plus g_0^omega.
fn commit(g0: &G1Affine, bases: &[G1Affine], values: &[i64], omega: &Fr) -> G1Projective {
    let (signed_bases, magnitudes): (Vec<G1Affine>, Vec<<Fr as PrimeField>::BigInt>) = bases
        .par_iter()
        .zip(values.par_iter())
        .map(|(base, &value)| {
            let base = if value < 0 { -*base } else { *base };
            (base, Fr::from(value.unsigned_abs()).into_bigint())
        })
        .unzip();
    G1Projective::msm_bigint(&signed_bases, &magnitudes) + *g0 * omega
}

/// Generic reference: one MSM over (g_0, g_1..g_d) with field scalars.
fn reference(generators: &[G1Affine], values: &[i64], omega: &Fr) -> G1Projective {
    let scalars: Vec<Fr> =
        std::iter::once(*omega).chain(values.iter().map(|&v| field_of(v))).collect();
    G1Projective::msm(generators, &scalars).expect("equal lengths")
}

fn cpu_model() -> String {
    if let Ok(output) = Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]).output() {
        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !text.is_empty() {
            return text;
        }
    }
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|info| {
            info.lines()
                .find(|line| line.starts_with("model name"))
                .and_then(|line| line.split(':').nth(1))
                .map(|name| name.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into())
}

fn json_list(values: &[f64]) -> String {
    let items: Vec<String> = values.iter().map(|v| format!("{v:.6}")).collect();
    format!("[{}]", items.join(", "))
}

fn main() {
    let args = parse_args();
    let threads = rayon::current_num_threads();
    let delta = (1u64 << (args.bits - 1)) - 1;

    let started = Instant::now();
    let generators = input_generators(args.d);
    let generator_seconds = started.elapsed().as_secs_f64();
    let digest = generators_digest(&generators);
    let (g0, bases) = (generators[0], &generators[1..]);

    let values = client_input(args.d, args.seed, delta);
    let omega = Fr::rand(&mut chunk_rng(args.seed, 5, 0));
    let expected = reference(&generators, &values, &omega);
    assert_eq!(commit(&g0, bases, &values, &omega), expected, "signed MSM disagrees with reference");

    if args.vector {
        let x: Vec<String> = values.iter().map(|v| v.to_string()).collect();
        println!("{{");
        println!("  \"d\": {},", args.d);
        println!("  \"bits\": {},", args.bits);
        println!("  \"x\": [{}],", x.join(", "));
        println!("  \"omega\": \"{}\",", omega.into_bigint());
        println!("  \"commitment\": \"{}\",", hex(&compressed(&expected.into_affine())));
        println!("  \"generators_sha256\": \"{digest}\"");
        println!("}}");
        return;
    }

    for _ in 0..args.warmup {
        let _ = black_box(commit(&g0, black_box(bases), black_box(&values), &omega));
    }
    let mut seconds = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let started = Instant::now();
        let result = commit(&g0, black_box(bases), black_box(&values), &omega);
        seconds.push(started.elapsed().as_secs_f64());
        assert_eq!(black_box(result), expected);
    }

    let n = seconds.len() as f64;
    let mean = seconds.iter().sum::<f64>() / n;
    let std = (seconds.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let mut sorted = seconds.clone();
    sorted.sort_by(f64::total_cmp);
    let median = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    };

    println!("{{");
    println!("  \"benchmark\": \"one client's input commitment D^x_i in BLS12-381 G1\",");
    println!("  \"library\": \"arkworks ark-ec 0.5.0 / ark-bls12-381 0.5.0 (parallel, asm)\",");
    println!("  \"algorithm\": \"signed MSM (msm_bigint) over x plus g_0^omega\",");
    println!("  \"generators\": \"real_threshold.bls12_381.input_pedersen(d): d + 1 points, try-and-increment SHA-512\",");
    println!("  \"d\": {},", args.d);
    println!("  \"bits\": {},", args.bits);
    println!("  \"scalar_distribution\": \"x_l uniform in [-{delta}, {delta}]; omega uniform in F_r\",");
    println!("  \"cpu_model\": \"{}\",", cpu_model());
    println!("  \"os\": \"{} {}\",", std::env::consts::OS, std::env::consts::ARCH);
    println!("  \"rayon_threads\": {threads},");
    println!("  \"seed\": {},", args.seed);
    println!("  \"generator_seconds\": {generator_seconds:.3},");
    println!("  \"generator_scope\": \"one-time setup per (epoch, d); not part of the commitment time\",");
    println!("  \"generators_sha256\": \"{digest}\",");
    println!("  \"warmup\": {},", args.warmup);
    println!("  \"reps\": {},", args.reps);
    println!("  \"mean_seconds\": {mean:.6},");
    println!("  \"std_seconds\": {std:.6},");
    println!("  \"min_seconds\": {:.6},", sorted[0]);
    println!("  \"median_seconds\": {median:.6},");
    println!("  \"max_seconds\": {:.6},", sorted[sorted.len() - 1]);
    println!("  \"correctness\": \"signed MSM == generic MSM reference; all runs == reference\",");
    println!("  \"run_seconds\": {}", json_list(&seconds));
    println!("}}");
    eprintln!(
        "d={} threads={}: commit {:.3} ± {:.3} s (mean ± sample std, n={}); generators {:.1} s (one-time)",
        args.d, threads, mean, std, args.reps, generator_seconds
    );
}
