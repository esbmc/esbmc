// A box of a [u8; 4] is not aligned for a u32.
fn main() {
    let b = Box::new([esbmc::any_u8(); 4]);
    let x = unsafe { *(&raw const *b as *const u32) };
    assert!(x & 0xff == b[0] as u32);
}
