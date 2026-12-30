fn main() {
    let _b = unsafe { Box::<fn()>::new_zeroed().assume_init() };
}
