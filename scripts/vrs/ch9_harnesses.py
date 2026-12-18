#!/usr/bin/env python3
"""Write the Challenge 9 (core::time::Duration) harness crates for the native
Rust frontend, one directory per harness, each with a main.rs.

Every harness calls the public `core::time::Duration` method named in the
challenge and states the specification as exact u128 arithmetic over
(secs * 10^9 + nanos). A valid `Duration` is built with `Duration::new(secs,
nanos)` for a nondeterministic `secs` and a nondeterministic `nanos` assumed
below 10^9 (the type invariant). No code is copied from core.

usage: ch9_harnesses.py <output directory>
"""
import sys
from pathlib import Path

PRE = '''use core::time::Duration;
const NPS: u128 = 1_000_000_000;
fn total(d: &Duration) -> u128 {
    (d.as_secs() as u128) * NPS + d.subsec_nanos() as u128
}
fn any_duration() -> Duration {
    let s = esbmc::any_u64();
    let n = esbmc::any_u32();
    esbmc::assume((n as u128) < NPS);
    Duration::new(s, n)
}
'''


cases = {}

cases["new"] = '''
fn main() {
    let s = esbmc::any_u64();
    let n = esbmc::any_u32();
    esbmc::assume((s as u128) + (n as u128 / NPS) <= u64::MAX as u128);
    let d = Duration::new(s, n);
    assert!(d.as_secs() as u128 == s as u128 + n as u128 / NPS);
    assert!(d.subsec_nanos() as u128 == n as u128 % NPS);
    assert!(d.subsec_nanos() < 1_000_000_000);
}
'''
cases["new_overflow_fail"] = '''
fn main() {
    let s = esbmc::any_u64();
    let n = esbmc::any_u32();
    let _ = Duration::new(s, n);
}
'''
cases["from_secs"] = '''
fn main() {
    let s = esbmc::any_u64();
    let d = Duration::from_secs(s);
    assert!(d.as_secs() == s && d.subsec_nanos() == 0);
}
'''
for name, per, mult in (("millis", 1_000, 1_000_000), ("micros", 1_000_000, 1_000),
                        ("nanos", 1_000_000_000, 1)):
    cases[f"from_{name}"] = f'''
fn main() {{
    let x = esbmc::any_u64();
    let d = Duration::from_{name}(x);
    assert!(d.as_secs() == x / {per});
    assert!(d.subsec_nanos() as u64 == (x % {per}) * {mult});
    assert!(d.subsec_nanos() < 1_000_000_000);
}}
'''
cases["as_secs"] = '''
fn main() {
    let s = esbmc::any_u64();
    let n = esbmc::any_u32();
    esbmc::assume((n as u128) < NPS);
    assert!(Duration::new(s, n).as_secs() == s);
}
'''
cases["as_millis"] = '''
fn main() {
    let d = any_duration();
    assert!(d.as_millis() == total(&d) / 1_000_000);
}
'''
cases["as_micros"] = '''
fn main() {
    let d = any_duration();
    assert!(d.as_micros() == total(&d) / 1_000);
}
'''
cases["as_nanos"] = '''
fn main() {
    let d = any_duration();
    assert!(d.as_nanos() == total(&d));
}
'''
cases["subsec_millis"] = '''
fn main() {
    let d = any_duration();
    assert!(d.subsec_millis() as u128 == d.subsec_nanos() as u128 / 1_000_000);
    assert!(d.subsec_millis() < 1_000);
}
'''
cases["subsec_micros"] = '''
fn main() {
    let d = any_duration();
    assert!(d.subsec_micros() as u128 == d.subsec_nanos() as u128 / 1_000);
    assert!(d.subsec_micros() < 1_000_000);
}
'''
cases["subsec_nanos"] = '''
fn main() {
    let s = esbmc::any_u64();
    let n = esbmc::any_u32();
    esbmc::assume((n as u128) < NPS);
    assert!(Duration::new(s, n).subsec_nanos() == n);
}
'''
cases["checked_add"] = '''
fn main() {
    let a = any_duration();
    let b = any_duration();
    let t = total(&a) + total(&b);
    match a.checked_add(b) {
        Some(c) => { assert!(t / NPS <= u64::MAX as u128); assert!(total(&c) == t); }
        None => assert!(t / NPS > u64::MAX as u128),
    }
}
'''
cases["checked_sub"] = '''
fn main() {
    let a = any_duration();
    let b = any_duration();
    match a.checked_sub(b) {
        Some(c) => { assert!(total(&a) >= total(&b)); assert!(total(&c) == total(&a) - total(&b)); }
        None => assert!(total(&a) < total(&b)),
    }
}
'''
cases["checked_mul"] = '''
fn main() {
    let a = any_duration();
    let r = esbmc::any_u32();
    let t = total(&a) * r as u128;
    match a.checked_mul(r) {
        Some(c) => { assert!(t / NPS <= u64::MAX as u128); assert!(total(&c) == t); }
        None => assert!(t / NPS > u64::MAX as u128),
    }
}
'''
cases["checked_div"] = '''
fn main() {
    let a = any_duration();
    let r = esbmc::any_u32();
    match a.checked_div(r) {
        Some(c) => { assert!(r != 0); assert!(total(&c) == total(&a) / r as u128); }
        None => assert!(r == 0),
    }
}
'''
# Mutants: each asserts a wrong specification and must read FAILED.
cases["mut_checked_sub_fail"] = '''
fn main() {
    let a = any_duration();
    let b = any_duration();
    if let Some(c) = a.checked_sub(b) { assert!(total(&c) == total(&a) - total(&b) + 1); }
}
'''
cases["mut_from_millis_fail"] = '''
fn main() {
    let x = esbmc::any_u64();
    assert!(Duration::from_millis(x).subsec_nanos() as u64 == (x % 1_000) * 1_000);
}
'''
cases["mut_checked_div_fail"] = '''
fn main() {
    let a = any_duration();
    let r = esbmc::any_u32();
    if let Some(c) = a.checked_div(r) { assert!(total(&c) == total(&a) / r as u128 + 1); }
}
'''

def main():
    out = Path(sys.argv[1])
    for name, body in cases.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "main.rs").write_text(PRE + body)

if __name__ == "__main__":
    main()
