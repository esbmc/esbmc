extern "C" {
    fn fill(x: &mut u32);
}

fn main() {
    let mut x = 5;
    let f: unsafe extern "C" fn(&mut u32) = fill;
    unsafe { f(&mut x) };
    assert!(x == 5);
}
