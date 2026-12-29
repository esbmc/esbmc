fn main() {
    let mut v = esbmc::any_u32();
    let p = &raw mut v;
    // The closure has no `unsafe` block of its own.
    let b = unsafe { (|| Box::from_raw(p))() };
    drop(b);
}
