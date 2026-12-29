fn main() {
    let arr = [[0u16; 3]; 8];
    let k = esbmc::any_usize();
    esbmc::assume(k < 8);
    let p = unsafe { arr.as_ptr().add(k) };
    let o = p.align_offset(4);
    assert!(o < 2);
    assert!((p as usize + 6 * o) % 4 == 0);
}
