extern "C" {
    static mut COUNTER: u32;
    fn increment();
}

fn main() {
    unsafe {
        COUNTER = 7;
        increment();
        assert!(COUNTER == 7);
    }
}
