fn main() {
    let mut bytes = [1u8; 100];
    let i = esbmc::any_usize();
    esbmc::assume(i < 100);
    bytes[i] = 2;
    let flags = unsafe { *(&raw const bytes as *const [bool; 100]) };
    assert!(flags[0] || !flags[0]);
}
