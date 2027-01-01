extern "C" {
    fn next(x: u32) -> u32;
    fn call(f: unsafe extern "C" fn(u32) -> u32);
}

fn main() {
    unsafe { call(next) };
}
