extern "C" {
    fn f();
}

#[link_section = "cfg"]
static mut X: u32 = 1;

fn main() {
    unsafe {
        X = 1;
        f();
        assert!(X == 1);
    }
}
