fn main() {
    let c = esbmc::any_usize();
    esbmc::assume(c <= 9);
    let mut buf = [5u8; 32];
    let q = buf.as_mut_ptr();
    unsafe { core::ptr::copy_nonoverlapping(q as *const u8, q.add(8), c) };
    assert!(buf[8] == 5);
}
