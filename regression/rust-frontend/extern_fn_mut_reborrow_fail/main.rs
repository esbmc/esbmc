extern "C" {
    fn bump(x: &mut u32);
}

fn through(x: &mut u32) {
    unsafe { bump(x) };
    unsafe { bump(x) };
}

fn main() {
    let mut x = Box::new(1);
    through(&mut x);
    assert!(*x < 100);
}
