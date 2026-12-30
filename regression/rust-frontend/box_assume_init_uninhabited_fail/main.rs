fn main() {
    let b = Box::<std::convert::Infallible>::new_uninit();
    let _b = unsafe { b.assume_init() };
}
