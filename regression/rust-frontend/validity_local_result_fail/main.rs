fn make(x: u32) -> char {
    let mut c = 'a';
    unsafe { *(&raw mut c as *mut u32) = x };
    c
}

fn main() {
    let x = esbmc::any_u32();
    assert!(make(x) as u32 == x);
}
