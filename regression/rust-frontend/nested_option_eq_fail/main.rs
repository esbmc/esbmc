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
    assert!(a != Some(None));
}
