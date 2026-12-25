fn main() {
    let x = [1u32, 2];
    let o = 9u32;
    let p = &raw const x as *mut u32;
    unsafe { core::ptr::copy(&raw const o, p, 0) };
    unsafe { p.write_bytes(0, 0) };
    unsafe { (p as *mut ()).write(()) };
    assert!(x[0] == 1);
}
