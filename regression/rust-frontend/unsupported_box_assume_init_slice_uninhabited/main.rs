fn main() {
    let s = Box::<[std::convert::Infallible]>::new_uninit_slice(1);
    let s = unsafe { s.assume_init() };
    assert!(s.len() == 1);
}
