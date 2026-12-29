extern "system" {
    fn status(x: u8) -> u8;
}

fn main() {
    let s = unsafe { status(1) };
    assert!(s / 2 < 127);
}
