extern "C" {
    fn fill(address: usize);
}

fn main() {
    let mut x = 1u32;
    let address = &raw mut x as usize;
    let f: unsafe extern "C" fn(usize) = fill;
    unsafe { f(address) };
    assert!(x == 1);
}
