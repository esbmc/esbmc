extern "C" {
    fn report(n: u8, ...) -> u8;
}

fn main() {
    let f: unsafe extern "C" fn(u8, ...) -> u8 = report;
    let x = unsafe { f(1, 2u32) };
    assert!(x == 1);
}
