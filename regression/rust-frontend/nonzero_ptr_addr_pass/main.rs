use std::ptr::NonNull;

fn main() {
    let mut buf = [esbmc::any_u32(); 4];
    let base = NonNull::new(&raw mut buf as *mut u32).unwrap();
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let p = unsafe { base.add(k) };
    assert!(p.addr().get() == p.as_ptr() as usize);
    assert!(p.addr().get() - base.addr().get() == 4 * k);
    assert!(p.map_addr(|a| a) == p);
}
