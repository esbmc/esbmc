// The null pointer is valid for a zero-sized `read` or `write`, which say so,
// but not for `ptr::swap`.
#[allow(invalid_null_arguments)]
fn main() {
    let mut z = [0u32; 0];
    let null: *mut [u32; 0] = std::ptr::null_mut();
    unsafe { std::ptr::swap(&raw mut z, null) };
}
