extern "C" {
    fn halve(x: &mut u32) -> bool;
}

fn main() {
    let y = esbmc::any_u32();
    let mut x = y;
    let z = x;
    unsafe { halve(&mut x) };
    assert!(z == y);
    x = 7;
    assert!(x == 7);
}
