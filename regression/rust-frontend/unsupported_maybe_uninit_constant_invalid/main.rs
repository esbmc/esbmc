use std::mem::MaybeUninit;
use std::num::NonZeroU8;

// Zero is no value of a NonZeroU8, so reading it as one is undefined behaviour.
const ZERO: MaybeUninit<NonZeroU8> = MaybeUninit::zeroed();

fn main() {
    let zero = ZERO;
    assert!(unsafe { *zero.as_ptr() }.get() == 0);
}
