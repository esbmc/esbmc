#[derive(Clone, Copy, PartialEq)]
struct P(u8, u32);

fn main() {
    let (a, b) = (P(2, esbmc::any_u32()), P(3, esbmc::any_u32()));
    let mut v = vec![P(1, 1), a, b, P(4, 4)];
    v.drain(..1);
    assert!(v.len() == 3);
    assert!(v[0] == a && v[1] == b && v[2] == P(4, 4));
}
