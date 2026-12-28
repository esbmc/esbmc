extern "C" {
    fn run();
}

static mut CALLS: u8 = 0;

#[no_mangle]
extern "C" fn count() {
    unsafe { CALLS += 1 };
}

fn main() {
    unsafe {
        run();
        assert!(CALLS == 0);
    }
}
