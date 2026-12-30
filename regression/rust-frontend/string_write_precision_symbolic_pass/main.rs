use std::fmt::Write;

fn main() {
    let mut text = String::from("abc");
    let wide = esbmc::any_bool();
    let c = if wide {
        [0xC3, 0xA9]
    } else {
        [esbmc::any_u8() % 128, b'b']
    };
    // SAFETY: the text is `é` or two ASCII characters, then `c`.
    unsafe { text.as_mut_ptr().cast::<[u8; 2]>().write(c) };
    let mut first = String::with_capacity(4);
    write!(first, "{text:.1}|").unwrap();
    assert!(first.len() == if wide { 3 } else { 2 });
    assert!(first.as_bytes()[0] == c[0]);
}
