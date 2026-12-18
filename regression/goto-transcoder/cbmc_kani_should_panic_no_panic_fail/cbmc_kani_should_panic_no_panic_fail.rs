// The .goto is `kani no_panic.rs --only-codegen --keep-temps` of this file saved as no_panic.rs (Kani at 87c87010,
// the commit verify-rust-std pins; CBMC 6.11.0).
// A should_panic harness that fails: no input panics.
#[kani::proof]
#[kani::should_panic]
fn harness() {
    let x: u8 = kani::any();
    if x > 200 && x < 100 {
        panic!("never");
    }
}
