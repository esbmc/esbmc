fn main() {
    let mut arr = [0u8; 16];
    let k = esbmc::any_usize();
    esbmc::assume(k < 16);
    let p = unsafe { arr.as_mut_ptr().add(k) };
    let o = p.align_offset(4);
    assert!(o < 4);
    assert!((p as usize + o) % 4 == 0);
    let q = p as *const u8;
    let o8 = q.align_offset(8);
    assert!(o8 < 8);
    assert!((q as usize + o8) % 8 == 0);
}
