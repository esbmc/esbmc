use std::sync::Arc;

#[derive(Clone, Copy)]
struct Pair {
    a: u8,
    b: u32,
}

fn main() {
    let x = esbmc::any_u32();
    let s = [Pair { a: 1, b: x }, Pair { a: 2, b: 3 }];
    let r: Arc<[Pair]> = Arc::from(&s[..]);
    let v: Arc<[Pair]> = Arc::from(vec![s[1], s[0]]);
    assert!(r[1].a == 2 && r[1].b == 3 && v[0].b == 3);
    assert!(r[0].b == x && v[1].b != x);
}
