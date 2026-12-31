use std::num::NonZeroU8;

fn main() {
    let _b = unsafe { Box::<NonZeroU8>::new_zeroed().assume_init() };
}
