extern "C" {
    static mut COUNTER: u8;
}

fn main() {
    unsafe { COUNTER = 5 };
    assert!(unsafe { COUNTER } != 5);
}
