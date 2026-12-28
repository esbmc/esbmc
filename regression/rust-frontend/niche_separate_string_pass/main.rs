enum M {
    Text(String),
    Number(u64),
    Pair(Box<u8>, u8),
    Quit,
}

fn size(m: &M) -> u64 {
    match m {
        M::Text(s) => s.len() as u64,
        M::Number(n) => *n,
        M::Pair(a, b) => u64::from(**a) + u64::from(*b),
        M::Quit => 0,
    }
}

fn main() {
    let n = esbmc::any_u64();
    let p = &raw const n;
    let n = unsafe { *p };
    let messages = [
        M::Text("ab".into()),
        M::Number(n),
        M::Pair(Box::new(3), 4),
        M::Quit,
    ];
    assert!(size(&messages[0]) == 2);
    assert!(size(&messages[1]) == n);
    assert!(size(&messages[2]) == 7);
    assert!(size(&messages[3]) == 0);
}
