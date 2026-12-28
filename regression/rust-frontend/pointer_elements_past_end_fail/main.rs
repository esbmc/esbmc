fn main() {
    let (a, b) = ([1u8; 4], [1u8; 4]);
    // The end of `a` may be the start of `b`.
    let end = a.as_ptr_range().end;
    assert!(![end].contains(&b.as_ptr()));
}
