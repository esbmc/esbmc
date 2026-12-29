fn main() {
    let n = esbmc::any_u8();
    let c = esbmc::any_char();
    let e: Option<Option<Option<char>>> = match n {
        0 => None,
        1 => Some(None),
        2 => Some(Some(None)),
        _ => Some(Some(Some(c))),
    };
    assert!(e == Some(Some(None)) || n != 1);
}
