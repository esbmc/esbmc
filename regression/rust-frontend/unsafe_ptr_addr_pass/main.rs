use std::ptr::NonNull;

fn main() {
    let buf = [esbmc::any_u32(); 4];
    let p = &raw const buf as *const u32;
    let k = esbmc::any_usize();
    esbmc::assume(k <= 4);
    let q = unsafe { p.add(k) };
    assert!(q as usize - p as usize == k * 4);
    assert!(p as usize != 0);
    assert!(p as usize % 4 == 0);

    let bytes = [esbmc::any_u8(); 4];
    let b = &raw const bytes as *const u8;
    assert!(unsafe { b.add(3) } as usize == b as usize + 3);

    let n = NonNull::new(p as *mut u32).unwrap();
    assert!(n.as_ptr() as usize == p as usize);
}
