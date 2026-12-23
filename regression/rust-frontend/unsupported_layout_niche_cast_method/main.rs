fn main() {
    let x = 1u32;
    let e: Option<&u32> = Some(&x);
    let p = (&raw const e).cast::<u64>();
    let y = unsafe { p.add(1).read() };
    assert!(y == y);
}
