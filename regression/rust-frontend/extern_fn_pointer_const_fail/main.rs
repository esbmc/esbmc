extern "C" {
    fn next(x: u32) -> u32;
}

const NEXT: unsafe extern "C" fn(u32) -> u32 = next;

fn main() {
    let x = unsafe { NEXT(1) };
    assert!(x == 1);
}
