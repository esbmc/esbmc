extern "C" {
    fn f();
}

#[cfg_attr(target_os = "macos", link_section = "__DATA,cfg")]
#[cfg_attr(not(target_os = "macos"), link_section = "cfg")]
static mut X: u32 = 1;

fn main() {
    unsafe {
        X = 1;
        f();
        assert!(X == 1);
    }
}
