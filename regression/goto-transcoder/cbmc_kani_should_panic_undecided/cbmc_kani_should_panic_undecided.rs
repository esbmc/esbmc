// The .goto is `kani panics.rs --only-codegen --keep-temps` of this file saved as panics.rs (Kani at 87c87010,
// the commit verify-rust-std pins; CBMC 6.11.0).
// A should_panic harness that holds: every input panics, and nothing else fails.
#[kani::proof]
#[kani::should_panic]
fn harness() {
    let x: u8 = kani::any();
    kani::assume(x < 10);
    if x < 10 {
        panic!("too small");
    }
    assert!(x == 0);
}
