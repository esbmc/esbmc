extern "C" {
    fn step(x: &mut u8);
}

fn main() {
    let mut x = 0;
    let mut n = 0;
    while x < 3 && n < 4 {
        unsafe { step(&mut x) };
        n += 1;
    }
    assert!(x != 200 || n != 2);
}
