fn main() {
    let mut text = String::from("a-b");
    let c = esbmc::any_u8() % 128;
    // SAFETY: the text stays ASCII.
    unsafe { text.as_mut_ptr().add(1).write(c) };
    let len = format!("{text:?}").len();
    assert!(len >= 5 && len != 7 && len <= 10);
}
