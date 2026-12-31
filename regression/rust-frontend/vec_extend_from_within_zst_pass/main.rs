#[repr(align(4))]
#[derive(Clone)]
struct Z;

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 2);
    let mut v = vec![Z, Z];
    v.extend_from_within(..n);
    assert!(v.len() == 2 + n);
}
