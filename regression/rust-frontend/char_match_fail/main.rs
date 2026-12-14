fn class(c: char) -> u8 {
    match c {
        'a'..='z' => 1,
        'A' | 'B' => 2,
        _ => 0,
    }
}

fn main() {
    let c = esbmc::any_char();
    if c > 'Z' {
        assert!(class(c) != 1 || c != '{');
        assert!(class(c) != 0 || c >= '{');
    }
}
