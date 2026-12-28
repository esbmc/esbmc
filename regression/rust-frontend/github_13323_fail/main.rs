fn main() {
    let x = esbmc::any_u32();
    let mut c = 'a';
    unsafe { *(&raw mut c as *mut u32) = x };
    let d = c;
    assert!(d as u32 == x);
}
