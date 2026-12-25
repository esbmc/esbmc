fn main() {
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let x = [1u16, 2, 3, 4];
    let o = 9u16;
    let p = unsafe { (&raw const x as *mut u16).add(k) };
    unsafe { core::ptr::copy_nonoverlapping(&raw const o, p, 1) };
    assert!(x[k] == 9);
}
