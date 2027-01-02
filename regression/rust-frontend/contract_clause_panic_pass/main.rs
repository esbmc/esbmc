fn small(x: u8) {
    assert!(x < 4);
}

fn weight(x: u8) -> u8 {
    match x {
        0 | 1 => 1,
        2 | 3 => 2,
        _ => panic!("no weight"),
    }
}

fn twice(x: u8) -> u8 {
    esbmc::requires(|| x < 4);
    esbmc::ensures(|_: &u8| { small(x); true });
    esbmc::ensures(|r: &u8| weight(x) <= *r + 1);
    2 * x
}

fn main() {
    twice(esbmc::any_u8());
}
