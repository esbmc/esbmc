extern "C" {
    static mut COUNTER: u32;
    fn increment();
}

fn main() {
    unsafe {
        assert!(COUNTER == COUNTER);
        increment();
    }
}
