extern "C" {
    fn fill(buffer: &mut [u8; 64]);
}

fn main() {
    let mut buffer = [0; 64];
    unsafe { fill(&mut buffer) };
    assert!(buffer[0] != 1 || buffer[63] != 255);
}
