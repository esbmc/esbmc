fn main() {
    let x = esbmc::any_u32();
    let mut b = Box::<u32>::new_uninit();
    b.write(x);
    let mut b = unsafe { b.assume_init() };
    assert!(*b == x);
    *b = x.wrapping_add(1);
    assert!(*b == x.wrapping_add(1));
}
