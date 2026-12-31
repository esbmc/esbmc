extern "C" {
    static mut COUNTER: u32;
    static LIMIT: bool;
    fn increment();
}

static mut OWN: u8 = 3;

fn main() {
    unsafe {
        let limit = LIMIT;
        increment();
        assert!(LIMIT == limit);
        assert!(OWN == 3);
        COUNTER = 7;
        assert!(COUNTER == 7);
    }
}
