const MAKE: unsafe fn(*mut u8) -> Box<u8> = Box::from_raw;

fn main() {
    let mut v = 3u8;
    let b = unsafe { MAKE(&raw mut v) };
    assert!(*b == 3);
    std::mem::forget(b);
}
