// `Option<&u32>` is 8 bytes in Rust and larger in ESBMC: this reads past its end.
fn main() {
    let x = 1u32;
    let e: Option<&u32> = Some(&x);
    let p = &raw const e as *const u64;
    let y = unsafe { p.add(1).read() };
    assert!(y == y);
}
