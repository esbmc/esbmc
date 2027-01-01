extern "C-unwind" {
    fn throw() -> u8;
}

fn main() {
    let x = unsafe { throw() };
    assert!(x <= 255);
}
