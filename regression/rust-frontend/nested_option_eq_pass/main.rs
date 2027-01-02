fn pick(n: u8) -> Option<Option<u8>> {
    match n {
        0 => None,
        1 => Some(None),
        _ => Some(Some(n)),
    }
}

fn main() {
    let n = esbmc::any_u8();
    let a = pick(n);
    assert!(a.is_none() == (n == 0));
    assert!((a == Some(None)) == (n == 1));
    assert!((a == Some(Some(n))) == (n >= 2));
    assert!(a != Some(Some(n.wrapping_add(1))));
}
