use core::ptr::NonNull;

fn main() {
    let mut buf = [0u32; 8];
    let base = NonNull::new(&raw mut buf as *mut u32).unwrap();
    let k = esbmc::any_usize();
    esbmc::assume(k < 8);
    let p = unsafe { base.add(k) };
    let o = p.align_offset(8);
    assert!(o < 2);
    assert!((p.as_ptr() as usize + 4 * o) % 8 == 0);
}
