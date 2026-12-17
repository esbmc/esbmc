static mut VALUE: u8 = 0;

fn main() {
    unsafe {
        let p = &raw mut VALUE;
        *p = 1;
        assert!(VALUE == 1);
    }
}
