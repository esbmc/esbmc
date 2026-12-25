fn main() {
    let values = [1u32, 2];
    let mut s = &values[..];
    // The size in bytes, 2^64 + 4, wraps around to 4.
    unsafe { *(&raw mut s as *mut usize).add(1) = (1 << 62) + 1 };
    let t = s;
    assert!(t[0] == 1);
}
