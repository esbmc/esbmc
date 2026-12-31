// esbmc#13179: the alignment is the one `repr(align)` asks for, not the fields'.
#[repr(align(8))]
#[derive(Clone, Copy)]
struct Wide(u32);

fn main() {
    let mut a = [Wide(1), Wide(2), Wide(3)];
    let p = a.as_mut_ptr();
    let q = unsafe { p.byte_add(4) };
    unsafe { std::ptr::copy(q, p, 0) };
    assert!(a[0].0 == 1);
}
