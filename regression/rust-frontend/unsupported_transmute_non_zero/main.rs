use std::mem::transmute;

use std::num::NonZeroU8;

fn main() {
    let x = unsafe { transmute::<u8, NonZeroU8>(esbmc::any_u8()) };
    assert!(x.get() > 0);
}
