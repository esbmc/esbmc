#[repr(C)]
struct Wide {
    a: u8,
    b: u16,
}

extern "C" {
    fn f(x: &mut Wide);
}

fn main() {
    let mut x = Wide { a: 1, b: 2 };
    unsafe {
        let p = &raw mut x;
        *(p as *mut u8).add(1) = 3;
        assert!(*(p as *const u8).add(1) == 3);
        f(&mut *p);
        let padding = *(p as *const u8).add(1);
        assert!(padding == padding);
    }
}
