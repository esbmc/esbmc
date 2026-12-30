fn main() {
    let mut b = Box::<bool>::new_uninit();
    unsafe { b.as_mut_ptr().cast::<u8>().write(2) };
    let _b = unsafe { b.assume_init() };
}
