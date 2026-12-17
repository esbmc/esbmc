fn dangling() -> *const u32 {
    let x = 7u32;
    &raw const x
}

fn main() {
    let p = dangling();
    let mut dst = [0u32; 1];
    unsafe { core::ptr::copy_nonoverlapping(p, dst.as_mut_ptr(), 1) };
    assert!(dst[0] == 7);
}
