#[derive(Clone, Copy)]
enum Level {
    Low,
    High,
}

union Bits<T: Copy> {
    value: T,
    byte: u8,
}

fn read<T: Copy>(byte: u8) -> T {
    unsafe { Bits { byte }.value }
}

fn main() {
    let byte = esbmc::any_u8();
    esbmc::assume(byte <= 2);
    assert!(read::<u8>(byte) == byte);
    match read::<Level>(byte) {
        Level::Low => assert!(byte == 0),
        Level::High => assert!(byte != 0),
    }
}
