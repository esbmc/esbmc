fn main() {
    let bytes = [[0u8, 1, 0], [1, 1, esbmc::any_u8()]];
    let flags = unsafe { *(&raw const bytes as *const [[bool; 3]; 2]) };
    assert!(flags[1][0]);
}
