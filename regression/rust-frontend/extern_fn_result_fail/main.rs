extern "C" {
    fn sensor(channel: u8) -> u8;
}

fn main() {
    let v = unsafe { sensor(1) };
    assert!(v < 255);
}
