#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let mut x = Some(Padded { a: 1, b: 2 });
    let Some(ref mut r) = x else { return };
    let p = &raw mut *r as *mut u8;
    unsafe {
        *p.add(1) = 9;
        *(p as *mut Padded) = Padded { a: 3, b: 2 }; *p = 3;
        let _v = *p.add(1);
    }
}
