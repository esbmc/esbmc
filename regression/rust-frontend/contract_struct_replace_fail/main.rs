#[derive(Clone, Copy)]
struct Pair {
    low: i32,
    high: (i32, bool),
}
fn sort(a: i32, b: i32) -> Pair {
    esbmc::ensures(|r: &Pair| r.low <= r.high.0 && r.high.1 == (a > b));
    esbmc::ensures(|r: &Pair| (r.low == a && r.high.0 == b) || (r.low == b && r.high.0 == a));
    if a > b {
        Pair { low: b, high: (a, true) }
    } else {
        Pair { low: a, high: (b, false) }
    }
}
fn main() {
    let (a, b) = (esbmc::any_i32(), esbmc::any_i32());
    let p = sort(a, b);
    assert!(p.low <= a && p.low <= b && p.high.0 > a);
}
// esbmc-oracle: abstracted: the contract admits what the body does not do.
