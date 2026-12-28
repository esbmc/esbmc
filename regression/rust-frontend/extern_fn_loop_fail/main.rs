extern "C" {
    static mut TICKS: u8;
    fn tick();
}

fn main() {
    unsafe {
        TICKS = 0;
        for _ in 0..3 {
            tick();
        }
        assert!(TICKS == 0);
    }
}
