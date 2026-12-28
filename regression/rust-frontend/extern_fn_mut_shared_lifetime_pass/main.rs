extern "C" {
    fn update<'a>(a: &'a mut u8, b: &'a mut bool, c: &'a u8);
}

fn main() {
    let (mut a, mut b, c) = (1, true, 3);
    unsafe { update(&mut a, &mut b, &c) };
    assert!(c == 3);
}
