static mut COUNTER: u8 = 0;

fn main() {
    unsafe {
        COUNTER += 1;
        assert!(COUNTER == 1);
    }
}
