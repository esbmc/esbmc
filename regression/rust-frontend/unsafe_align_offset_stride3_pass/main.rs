fn main() {
    let arr = [[0u8; 3]; 8];
    let k = esbmc::any_usize();
    esbmc::assume(k < 8);
    let p = unsafe { arr.as_ptr().add(k) };
    let o = p.align_offset(4);
    assert!(o < 4);
    assert!((p as usize + 3 * o) % 4 == 0);
}
