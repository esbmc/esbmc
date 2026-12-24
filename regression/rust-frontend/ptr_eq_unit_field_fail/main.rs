// The `()` may lie at the end of `a`, which may be the start of `b`.
fn main() {
    let (a, b) = ((1u8, (), 2u8), 3u8);
    assert!(&raw const a.1 != (&raw const b).cast());
}
