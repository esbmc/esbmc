use std::mem::MaybeUninit;

struct S {
    a: u32,
    e: [u32; 0],
}
static X: [u32; 2] = [5, 6];
static Y: S = S { a: 1, e: [] };

// A write of no byte may target an immutable static.
fn main() {
    let p = &raw const X as *mut u32;
    let unit = p as *mut ();
    let empty = p as *mut [u32; 0];
    unsafe {
        empty.write([]);
        (&raw const Y.e as *mut [u32; 0]).write([]);
        (p as *mut MaybeUninit<[u8; 0]>).write_volatile(MaybeUninit::uninit());
        std::ptr::write_bytes(unit, 1, 3);
        std::ptr::swap(unit, unit);
        std::mem::swap(&mut *unit, &mut *(p.add(1) as *mut ()));
        std::ptr::copy(empty as *const [u32; 0], p.add(1) as *mut [u32; 0], 2);
    }
    assert!(X[0] == 5 && X[1] == 6 && Y.a == 1);
}
