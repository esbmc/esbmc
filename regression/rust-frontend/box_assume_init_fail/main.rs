fn main() {
    let mut b = Box::<u32>::new_uninit();
    b.write(esbmc::any_u32());
    let b = unsafe { b.assume_init() };
    assert!(*b != 7);
}
