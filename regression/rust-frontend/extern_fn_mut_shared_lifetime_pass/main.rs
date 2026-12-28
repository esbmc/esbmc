extern "C" {
    fn swap<'a>(a: &'a mut u8, b: &'a mut u8, c: &'a u8);
}

fn main() {
    let (mut a, mut b, c) = (1, 2, 3);
    unsafe { swap(&mut a, &mut b, &c) };
    assert!(c == 3);
}
