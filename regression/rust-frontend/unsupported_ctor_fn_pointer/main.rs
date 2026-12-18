struct W(u8);

fn main() {
    let f: fn(u8) -> W = W;
    assert!(f(4).0 == 4);
}
