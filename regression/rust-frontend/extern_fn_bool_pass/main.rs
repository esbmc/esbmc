extern "C" {
    fn ready() -> bool;
}

fn main() {
    let r = unsafe { ready() };
    assert!(r as u8 <= 1);
    assert!(r || !r);
}
