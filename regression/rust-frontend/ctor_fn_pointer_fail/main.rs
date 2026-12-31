struct W(u8);

fn main() {
    let x = esbmc::any_u8();
    let f: fn(u8) -> W = W;
    assert!(f(x).0 != 200);
}
