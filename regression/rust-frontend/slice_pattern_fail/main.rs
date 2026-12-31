fn last(s: &[u8]) -> u8 {
    match s {
        [] => 0,
        [.., y] => *y,
    }
}

fn main() {
    let x = esbmc::any_u8();
    let a = [3u8, 3, x];
    let b = [x, 3u8];
    let c = esbmc::any_bool();
    let s: &[u8] = if c { &a } else { &b };
    assert!(last(s) == 3);
}
