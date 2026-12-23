use std::num::NonZeroU8;

fn main() {
    let x: NonZeroU8 = unsafe { (|| std::mem::transmute::<u8, NonZeroU8>(0))() };
    assert!(x.get() == 0);
}
