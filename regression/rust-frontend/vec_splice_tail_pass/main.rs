#[derive(Clone, PartialEq)]
struct P(u8, u32);

fn main() {
    let x = esbmc::any_u32();
    let mut v = vec![P(1, 1), P(2, 2), P(3, x), P(4, 4)];
    v.splice(1..2, [P(5, 5), P(6, 6), P(7, 7)]);
    assert!(v.len() == 6 && v[3] == P(7, 7));
    assert!(v[4] == P(3, x) && v[5] == P(4, 4));
}
