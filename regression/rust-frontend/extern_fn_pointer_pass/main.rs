extern "C" {
    fn next(x: u32) -> u32;
}

fn apply(f: unsafe extern "C" fn(u32) -> u32, x: u32) -> u32 {
    unsafe { f(x) }
}

fn main() {
    let x = 7;
    let y = apply(next, x) % 10;
    assert!(x == 7 && y < 10);
}
