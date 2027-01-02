// The buffer of a Vec<u8> read as a u32.
fn main() {
    let v = vec![1u8, 2, 3, esbmc::any_u8()];
    let x = unsafe { *(v.as_ptr() as *const u32) };
    assert!(x & 0xff == 1);
}
