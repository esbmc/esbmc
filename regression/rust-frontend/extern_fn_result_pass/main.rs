extern "C" {
    fn sensor(channel: u8) -> u8;
}

fn read(channel: u8) -> u8 {
    let v = unsafe { sensor(channel) };
    if v > 100 {
        100
    } else {
        v
    }
}

fn main() {
    assert!(read(1) <= 100);
}
