struct Pair(u8, u8);

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    esbmc::assume(x < y);
    let f: fn(u8, u8) -> Pair = Pair;
    let p = f(x, y);
    assert!(p.0 >= p.1);
}
