fn main() {
    let end = esbmc::any_usize();
    esbmc::assume(end < 3);
    let text = unsafe { "\u{e9}a".get_unchecked(..end) };
    assert!(text.len() == end);
}
