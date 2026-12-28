#[repr(align(16))]
struct Aligned([u16; 16]);

fn main() {
    let a = Aligned([7; 16]);
    let p = unsafe { a.0.as_ptr().add(3) };
    let mut n = 0;
    while n < p.align_offset(16) {
        assert!(a.0[3 + n] == 7);
        n += 1;
    }
    assert!(n == 13);
}
