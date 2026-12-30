fn main() {
    let b = Box::<u64>::new_zeroed();
    let b = unsafe { b.assume_init() };
    assert!(*b == 1);
}
