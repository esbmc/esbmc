fn make() -> Box<[u8]> {
    Box::new([1, 2])
}

fn main() {
    let v = esbmc::any_u8();
    // Not in the `unsafe` block, so core's transmutes inlined here are allowed.
    let second = |b: Box<[u8]>| b[1];
    assert!(second(make()) == 2 && unsafe { *(&raw const v) } == v);
}
