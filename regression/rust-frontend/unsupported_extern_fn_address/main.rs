extern "C" {
    fn fill(address: usize);
}

fn main() {
    let mut x = 1u32;
    let address = &raw mut x as usize;
    unsafe { fill(address) };
    assert!(x == 1);
}
