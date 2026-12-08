#![feature(core_intrinsics)]
#[kani::proof]
fn main() {
    let x: u8 = kani::any();
    let _ = unsafe { std::intrinsics::ctlz_nonzero(x) };
}
