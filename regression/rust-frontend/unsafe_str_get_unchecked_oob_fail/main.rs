fn main() {
    let end = esbmc::any_usize();
    esbmc::assume(end >= 1 && end <= 3);
    let text = unsafe { "ab".get_unchecked(1..end) };
    assert!(text.len() == end - 1);
}
