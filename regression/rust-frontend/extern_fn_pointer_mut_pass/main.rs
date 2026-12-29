extern "C" {
    fn fill(x: &mut u32);
}

fn main() {
    let mut xs = [1, 2, 3];
    let f: unsafe extern "C" fn(&mut u32) = fill;
    unsafe { f(&mut xs[1]) };
    assert!(xs[0] == 1 && xs[2] == 3);
}
