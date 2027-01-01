#[global_allocator]
static GLOBAL: std::alloc::System = std::alloc::System;

unsafe extern "C" {
    fn abs(x: i32) -> i32;
}

// The functions that the attribute generates are no symbols for `abs` to call.
fn main() {
    let b = Box::new(5);
    let _x = unsafe { abs(1) };
    assert!(*b == 5);
}
