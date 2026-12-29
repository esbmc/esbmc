use std::num::NonZeroU32;

extern "C" {
    fn next(x: &mut NonZeroU32);
}

fn main() {
    let mut x = NonZeroU32::MIN;
    unsafe { next(&mut x) };
}
