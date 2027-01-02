#[derive(Clone, Copy, PartialEq)]
struct P {
    a: u8,
    b: u32,
}
fn main() {
    let x = P { a: esbmc::any_u8(), b: 1 };
    let old = [x, P { a: 2, b: 3 }, P { a: 4, b: 5 }];
    let mut v = vec![old[0], old[1], old[2]];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    assert!(v.remove(i) == old[i] && v.len() == 2);
    assert!(v[0] == old[if i == 0 { 1 } else { 0 }]);
    assert!(v[1] == old[if i == 2 { 1 } else { 2 }]);
}
