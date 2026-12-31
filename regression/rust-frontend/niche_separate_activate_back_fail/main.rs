// The write activates A, whose first bytes are then those of B(7, 7).
enum K {
    A(*const u8, u32, char),
    B(u32, u32),
    C,
}

fn main() {
    let mut k = K::A(std::ptr::null(), 1, 'a');
    let p = &raw mut k;
    let K::A(_, _, c) = (unsafe { &mut *p }) else {
        return;
    };
    let c = c as *mut char;
    unsafe { *p = K::B(7, 7) };
    unsafe { *c = 'b' };
    if let K::A(n, _, _) = unsafe { &*p } {
        assert!(n.is_null());
    }
    let _ = K::C;
}
