use std::cmp::Ordering;
use std::num::NonZeroU16;
#[derive(Clone, Copy, PartialEq)]
enum I {
    A(u8),
    B(u16),
}
fn main() {
    let n: u16 = esbmc::any_u16();
    let refs = vec![None, Some(&n), None];
    assert!(refs[0].is_none() && refs[1] == Some(&n) && refs[2].is_none());
    let nested = vec![None, Some(I::B(n)), Some(I::A(7))];
    assert!(nested[0] == None && nested[1] == Some(I::B(n)));
    let zero = vec![NonZeroU16::new(n), None];
    assert!(zero[0].is_none() == (n == 0) && zero[1].is_none());
    let order = vec![Some(n.cmp(&5)), None];
    assert!(order[1].is_none() && (order[0] == Some(Ordering::Less)) == (n < 5));
}
