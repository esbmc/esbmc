extern "C" {
    fn swap(a: &mut u8, b: &mut u8);
}

fn main() {
    let (mut a, mut b) = (1, 2);
    unsafe { swap(&mut a, &mut b) };
    assert!(a != 2 || b != 1);
}
