fn main() {
    let mut v = 3u8;
    let make: unsafe fn(*mut u8) -> Box<u8> = Box::from_raw;
    let b = unsafe { make(&raw mut v) };
    assert!(*b == 3);
    std::mem::forget(b);
}
