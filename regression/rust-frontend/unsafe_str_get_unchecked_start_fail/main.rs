fn main() {
    let start = esbmc::any_usize();
    esbmc::assume(start < 3);
    let text = unsafe { "\u{e9}a".get_unchecked(start..) };
    assert!(text.len() == 3 - start);
}
