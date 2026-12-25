fn main() {
    let x = esbmc::any_u32();
    let mut c = 'a';
    unsafe { *(&raw mut c as *mut u32) = x };
    c = 'b';
    let d = c;
    assert!(d == 'b');
}
