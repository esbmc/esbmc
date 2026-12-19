use std::mem;
use std::num::NonZeroU8;

fn main() {
    let n: NonZeroU8 = unsafe { mem::zeroed() };
    assert!(n.get() == 0);
}
