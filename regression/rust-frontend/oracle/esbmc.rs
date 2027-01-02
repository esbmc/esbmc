//! Test-only stand-in for `src/rust-frontend/runtime.rs` that runs a fixture
//! natively. It is never linked into ESBMC.
//!
//! `ESBMC_ORACLE_INPUTS` holds comma-separated values consumed by the
//! `any_*` calls in order (`0`/`1` for `bool`; anything `str::parse` accepts,
//! such as `NaN` or `-inf`, for floats; the scalar value for `char`). Once they run out, values
//! come from a generator seeded by `ESBMC_ORACLE_SEED` if it is set;
//! otherwise the process prints `esbmc-oracle: need <type>` and exits with
//! status 3 so the caller can extend the list. Every value handed out is
//! printed as `esbmc-oracle: <type> <value>`. `assume(false)` marks an
//! infeasible path and exits with status 0.
#![forbid(unsafe_code)]

use std::sync::Mutex;

struct Inputs {
    values: Vec<String>,
    next: usize,
    seed: Option<u64>,
}

static INPUTS: Mutex<Option<Inputs>> = Mutex::new(None);

fn load() -> Inputs {
    let values = std::env::var("ESBMC_ORACLE_INPUTS")
        .unwrap_or_default()
        .split(',')
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .collect();
    let seed = std::env::var("ESBMC_ORACLE_SEED")
        .ok()
        .map(|s| s.parse().expect("ESBMC_ORACLE_SEED must be a u64"));
    Inputs {
        values,
        next: 0,
        seed,
    }
}

// splitmix64
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

// Log-uniform magnitude so that small values, which `assume`s tend to
// select, are drawn as often as large ones; the sign bit is random.
fn log_uniform(seed: &mut u64) -> u64 {
    let width = random(seed) % 64 + 1;
    let magnitude = random(seed) >> (64 - width);
    if random(seed) & 1 == 1 {
        magnitude.wrapping_neg()
    } else {
        magnitude
    }
}

/// The next listed input, or `Err` with bits from draw for the caller to
/// truncate.
fn next(ty: &str, draw: fn(&mut u64) -> u64) -> Result<String, u64> {
    let mut guard = INPUTS.lock().unwrap();
    let inputs = guard.get_or_insert_with(load);
    let value = if let Some(text) = inputs.values.get(inputs.next) {
        Ok(text.clone())
    } else if let Some(seed) = inputs.seed.as_mut() {
        Err(draw(seed))
    } else {
        eprintln!("esbmc-oracle: need {ty}");
        std::process::exit(3);
    };
    inputs.next += 1;
    value
}

macro_rules! any {
    ($($name:ident: $t:ty),*) => {$(
        pub fn $name() -> $t {
            let ty = stringify!($t);
            let v = match next(ty, log_uniform) {
                Ok(text) => text
                    .parse::<$t>()
                    .ok()
                    .unwrap_or_else(|| panic!("esbmc-oracle: bad input {text:?} for {ty}")),
                Err(bits) => bits as $t,
            };
            eprintln!("esbmc-oracle: {ty} {v}");
            v
        }
    )*};
}

any!(any_u8: u8, any_u16: u16, any_u32: u32, any_u64: u64, any_u128: u128, any_usize: usize,
     any_i8: i8, any_i16: i16, any_i32: i32, any_i64: i64, any_i128: i128, any_isize: isize);

// Half the draws are any bit pattern, NaNs and infinities included; the
// other half are integers, which `assume`s and casts tend to select.
macro_rules! any_float {
    ($($name:ident: $t:ty, $bits:ty),*) => {$(
        pub fn $name() -> $t {
            let ty = stringify!($t);
            let v = match next(ty, |seed| {
                if random(seed) & 1 == 1 {
                    random(seed)
                } else {
                    (log_uniform(seed) as i64 as $t).to_bits().into()
                }
            }) {
                Ok(text) => text
                    .parse()
                    .unwrap_or_else(|_| panic!("esbmc-oracle: bad input {text:?} for {ty}")),
                Err(bits) => <$t>::from_bits(bits as $bits),
            };
            eprintln!("esbmc-oracle: {ty} {v:?}");
            v
        }
    )*};
}

any_float!(any_f32: f32, u32, any_f64: f64, u64);

/// A char's input is its scalar value as an integer, as ESBMC's test case
/// writes it; a random draw that is not a scalar value is redrawn.
pub fn any_char() -> char {
    let v = match next("char", |seed| loop {
        let bits = log_uniform(seed) % 0x11_0000;
        if char::from_u32(bits as u32).is_some() {
            return bits;
        }
    }) {
        Ok(text) => text
            .parse::<u32>()
            .ok()
            .and_then(char::from_u32)
            .unwrap_or_else(|| panic!("esbmc-oracle: bad input {text:?} for char")),
        Err(bits) => char::from_u32(bits as u32).unwrap(),
    };
    eprintln!("esbmc-oracle: char {}", v as u32);
    v
}

pub fn any_bool() -> bool {
    let v = match next("bool", log_uniform).as_deref() {
        Ok("0" | "false") => false,
        Ok("1" | "true") => true,
        Ok(text) => panic!("esbmc-oracle: {text} is not a bool"),
        Err(bits) => bits & 1 == 1,
    };
    eprintln!("esbmc-oracle: bool {v}");
    v
}

pub fn assume(condition: bool) {
    if !condition {
        eprintln!("esbmc-oracle: infeasible");
        std::process::exit(0);
    }
}

/// Checks the base case: `main` cannot see whether an iteration keeps the invariant.
#[track_caller]
pub fn loop_invariant<F: Fn() -> bool>(invariant: F) {
    if !invariant() {
        panic!("loop invariant base case");
    }
}

/// Whether a contract clause holds: one that panics does not.
pub fn holds<F: FnOnce() -> bool>(clause: F) -> bool {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(clause));
    std::panic::set_hook(hook);
    result.unwrap_or(false)
}

/// Checks a precondition at `caller`, the call of its function.
pub fn required<F: Fn() -> bool>(caller: &std::panic::Location, condition: F) {
    if !holds(condition) {
        eprintln!("thread 'main' panicked at {caller}:\ncontract requires");
        std::process::exit(101);
    }
}

/// Runs `body`, the rest of a function, and checks its postcondition.
#[track_caller]
pub fn ensured<T, C: Fn(&T) -> bool, F: FnOnce() -> T>(condition: C, body: F) -> T {
    let result = body();
    if !holds(|| condition(&result)) {
        panic!("contract ensures");
    }
    result
}

/// The clauses of a contract that ESBMC does not use, which have no effect.
pub fn requires<F: Fn() -> bool>(_condition: F) {}
pub fn ensures<T, F: Fn(&T) -> bool>(_condition: F) {}
