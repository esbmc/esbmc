fn main() {
    let x = esbmc::any_u32();
    let r: &mut u32 = Box::leak(Box::new(x));
    assert!(*r == x);
    *r = x.wrapping_add(1);
    assert!(*r == x.wrapping_add(1));
}
