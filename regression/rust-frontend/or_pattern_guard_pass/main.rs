fn f(a: (Option<u8>, Option<u8>)) -> u8 {
    match a {
        (Some(x), _) | (None, Some(x)) if x > 3 => x,
        (Some(x), None) | (None, Some(x)) => x + 1,
        _ => 0,
    }
}

fn main() {
    let v = esbmc::any_u8();
    let w = unsafe { *(&raw const v) };
    let expected = if v > 3 { v } else { v + 1 };
    assert!(f((Some(w), None)) == expected);
    assert!(f((None, Some(w))) == expected);
    assert!(f((Some(w), Some(1))) == if v > 3 { v } else { 0 });
    assert!(f((None, None)) == 0);
}
