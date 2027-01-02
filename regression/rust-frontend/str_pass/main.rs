const GREETING: &str = "héllo";
const NAMES: [&str; 3] = ["", "ab", "éé"];

struct Label<'a> {
    text: &'a str,
    width: u8,
}

fn bytes(s: &str) -> usize {
    s.len()
}

fn pick(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn main() {
    // é is two bytes in UTF-8.
    assert!(bytes(GREETING) == 6);
    let b = GREETING.as_bytes();
    assert!(b[0] == b'h' && b[1] == 0xC3 && b[2] == 0xA9 && b[5] == b'o');
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    assert!(NAMES[i].len() == 2 * i);
    assert!(NAMES[i].is_empty() == (i == 0));
    let label = Label { text: pick(esbmc::any_bool()), width: 4 };
    assert!(label.text.len() < label.width as usize);
    let r: &&str = &label.text;
    assert!(r.len() == 2 || r.len() == 3);
    assert!(GREETING.is_char_boundary(1) && !GREETING.is_char_boundary(2));
}
