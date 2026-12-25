// `read_unaligned` and `write_unaligned` need no alignment, zero-sized or not,
// and a type of alignment 1 is aligned everywhere.
struct Byte;

fn main() {
    let mut a = [1u32, 2];
    let p = unsafe { a.as_mut_ptr().byte_add(1) };
    let q = p as *mut Byte;
    unsafe {
        q.write(Byte);
        let _ = q.read();
        std::ptr::swap(q, q);
        (p as *mut [u8; 0]).write([]);
        (p as *mut [u32; 0]).write_unaligned([]);
        assert!((p as *mut [u32; 0]).read_unaligned().len() == 0);
    }
    assert!(a[0] == 1 && a[1] == 2);
}
