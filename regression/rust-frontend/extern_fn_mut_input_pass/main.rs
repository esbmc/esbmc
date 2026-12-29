extern "C" {
    fn grow(n: u32, x: &mut u32, y: &u32);
}

fn main() {
    let mut x = 5;
    let y = 6;
    unsafe { grow(x, &mut x, &y) };
    assert!(y == 6);
    esbmc::assume(x > 10);
    assert!(x != 10);
}
