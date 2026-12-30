use std::sync::Arc;

// The value is 32 bytes from the start of the allocation.
#[repr(align(32))]
struct Aligned(u8);

fn main() {
    let r = unsafe { Arc::<Aligned>::new_zeroed().assume_init() };
    assert!(r.0 == 0 && Arc::as_ptr(&r) as usize % 32 == 0);
    // Smaller than the counts.
    assert!(unsafe { *Arc::<u8>::new_zeroed().assume_init() } == 0);
}
