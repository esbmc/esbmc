use std::ptr;

#[derive(Clone, Copy)]
struct P {
    a: u32,
    b: u32,
}

fn main() {
    let n = esbmc::any_u32();
    esbmc::assume(n <= 4);
    let src = [esbmc::any_u32(); 4];
    let mut dst = [0u32; 6];
    unsafe { ptr::copy(src.as_ptr(), dst.as_mut_ptr(), n as usize) };
    let mut i = 0;
    while i < 4 {
        if (i as u32) < n {
            assert!(dst[i] == src[i]);
        } else {
            assert!(dst[i] == 0);
        }
        i += 1;
    }

    // Destination above the source: a forward copy would smear a[0].
    let mut a = [1u8, 2, 3, 4, 5];
    let p = a.as_mut_ptr();
    unsafe { ptr::copy(p as *const u8, p.add(1), 4) };
    assert!(a == [1, 1, 2, 3, 4]);

    // Destination below the source.
    let mut b = [1u8, 2, 3, 4, 5];
    let q = b.as_mut_ptr();
    unsafe { ptr::copy(q.add(1) as *const u8, q, 4) };
    assert!(b == [2, 3, 4, 5, 5]);

    // Same range, and an empty copy.
    let mut c = [7u8, 8];
    let r = c.as_mut_ptr();
    unsafe { ptr::copy(r as *const u8, r, 2) };
    unsafe { ptr::copy(r as *const u8, r.add(1), 0) };
    assert!(c == [7, 8]);

    let s = [P { a: 1, b: 2 }, P { a: 3, b: 4 }];
    let mut d = [P { a: 0, b: 0 }; 2];
    unsafe { ptr::copy(s.as_ptr(), d.as_mut_ptr(), 2) };
    assert!(d[1].a == 3 && d[1].b == 4 && d[0].b == 2);
}
