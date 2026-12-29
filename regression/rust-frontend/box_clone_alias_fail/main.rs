// A clone that shared the allocation would make this hold.
fn main() {
    let x = esbmc::any_u8();
    let a = Box::new(x);
    let mut b = a.clone();
    *b = x.wrapping_add(1);
    assert!(*a == *b);
}
