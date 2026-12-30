fn main() {
    let b = Box::<u32>::new_uninit();
    let _b = unsafe { b.assume_init() };
}
