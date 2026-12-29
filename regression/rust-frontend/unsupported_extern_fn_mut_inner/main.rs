extern "C" {
    fn next(x: &mut &mut u32);
}

fn main() {
    let mut x = 1;
    let mut r = &mut x;
    unsafe { next(&mut r) };
}
