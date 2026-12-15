fn tail_first(x: &[u8]) -> Option<u8> {
    match x {
        [_, tail @ ..] if !tail.is_empty() => Some(tail[0]),
        _ => None,
    }
}

fn middle(x: &[u8]) -> (usize, Option<u8>) {
    match x {
        [_, rest @ .., _] => match rest {
            [.., last] => (rest.len(), Some(*last)),
            [] => (0, None),
        },
        _ => (0, None),
    }
}

fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let b = [esbmc::any_u8()];
    let short = esbmc::any_bool();
    let s: &[u8] = if short { &b } else { &a };
    let t = tail_first(s);
    let (n, last) = middle(s);
    if short {
        assert!(t.is_none() && n == 0 && last.is_none());
    } else {
        assert!(t == Some(a[1]));
        assert!(n == 2 && last == Some(a[2]));
    }
}
