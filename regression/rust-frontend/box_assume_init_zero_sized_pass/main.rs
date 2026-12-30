fn main() {
    let b = Box::<()>::new_uninit();
    assert!(unsafe { *b.assume_init() } == ());
    let s = Box::<[()]>::new_uninit_slice(3);
    assert!(unsafe { s.assume_init() }.len() == 3);
}
