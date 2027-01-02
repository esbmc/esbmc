fn main() {
    let mut text = String::from("\u{e9}a");
    let start = esbmc::any_usize();
    esbmc::assume(start < 3);
    let part = unsafe { text.get_unchecked_mut(start..=2) };
    assert!(part.len() == 3 - start);
}
