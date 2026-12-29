extern "C" {
    fn scan(n: u32, ...) -> u32;
}

fn main() {
    let mut x = 1;
    unsafe { scan(1, &mut x) };
}
