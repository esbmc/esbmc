const C: &[u8; 3] = &[1, 2, 3];

fn main() {
    let p = C.as_ptr() as *mut u8;
    unsafe { *p.add(2) = 9 };
}
