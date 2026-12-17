use std::ptr::NonNull;

fn main() {
    let mut buf = [esbmc::any_u32(); 4];
    let base = NonNull::new(&raw mut buf as *mut u32).unwrap();
    let p = unsafe { base.add(1) };
    assert!(p.addr().get() - base.addr().get() == 5);
}
