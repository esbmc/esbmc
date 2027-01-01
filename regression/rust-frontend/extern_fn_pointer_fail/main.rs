extern "C" {
    fn next(x: u32) -> u32;
}

fn main() {
    let f: unsafe extern "C" fn(u32) -> u32 = next;
    let x = unsafe { f(1) };
    assert!(x == 1);
}
