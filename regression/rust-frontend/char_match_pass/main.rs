fn class(c: char) -> u8 {
    match c {
        'a'..='z' => 1,
        'A' | 'B' => 2,
        '\u{E9}' => 3,
        _ => 0,
    }
}

fn main() {
    let b = esbmc::any_u8();
    let c = b as char;
    let r = class(c);
    if b == 66 {
        assert!(r == 2);
    }
    if b >= 97 && b <= 122 {
        assert!(r == 1);
    }
    if b == 0xE9 {
        assert!(r == 3);
    }
    assert!(c as u32 == b as u32);
}
