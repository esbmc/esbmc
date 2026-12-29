fn main() {
    let mut text = String::from("abc");
    let c = if esbmc::any_bool() {
        [0xC3, 0xA9]
    } else {
        [b'a', b'b']
    };
    // SAFETY: the text is `é` or two ASCII characters, then `c`.
    unsafe { text.as_mut_ptr().cast::<[u8; 2]>().write(c) };
    assert!(format!("{text:.1}").len() == 1);
}
