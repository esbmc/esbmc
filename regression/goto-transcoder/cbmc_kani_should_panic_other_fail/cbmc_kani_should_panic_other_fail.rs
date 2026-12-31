// The .goto is `kani other_fails.rs --only-codegen --keep-temps` of this file saved as other_fails.rs (Kani at 87c87010,
// the commit verify-rust-std pins; CBMC 6.11.0).
// A should_panic harness that fails: one input panics, another fails a Kani check that is not a panic.
#[kani::proof]
#[kani::should_panic]
fn harness() {
    let x: u8 = kani::any();
    if x == 1 {
        panic!("one");
    }
    kani::assert(x != 2, "two is not a panic");
}
