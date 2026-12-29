fn main() {
    let x = [1u32, 2];
    unsafe { (&raw const x as *mut u32).write_bytes(0, 2) };
    assert!(x[0] == 0 && x[1] == 0);
}
