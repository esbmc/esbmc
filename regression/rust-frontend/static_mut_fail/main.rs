static mut COUNTER: u8 = 0;

fn bump() -> u8 {
    unsafe {
        COUNTER += 1;
        COUNTER
    }
}

fn main() {
    bump();
    assert!(bump() != 2);
}
