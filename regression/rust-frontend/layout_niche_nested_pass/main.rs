fn main() {
    let n = esbmc::any_u8();
    let c = esbmc::any_char();
    let e: Option<Option<Option<char>>> = match n {
        0 => None,
        1 => Some(None),
        2 => Some(Some(None)),
        _ => Some(Some(Some(c))),
    };
    assert!(size_of_val(&e) == 4);
    assert!(e.is_none() == (n == 0));
    assert!(e == Some(None) || n != 1);
    assert!(e == Some(Some(None)) || n != 2);
    assert!(e.flatten().flatten() == Some(c) || n < 3);
}
