extern "C" {
    fn next(x: &mut char);
}

fn main() {
    let mut x = 'a';
    unsafe { next(&mut x) };
}
