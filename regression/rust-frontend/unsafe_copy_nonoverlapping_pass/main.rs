use core::ptr;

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
    unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), n as usize) };
    let mut i = 0;
    while i < 4 {
        if (i as u32) < n {
            assert!(dst[i] == src[i]);
        } else {
            assert!(dst[i] == 0);
        }
        i += 1;
    }

    let s = [P { a: 1, b: 2 }, P { a: 3, b: 4 }];
    let mut d = [P { a: 0, b: 0 }; 2];
    unsafe { ptr::copy_nonoverlapping(s.as_ptr(), d.as_mut_ptr(), 2) };
    assert!(d[1].a == 3 && d[1].b == 4 && d[0].b == 2);

    let mut m = [1u8, 2, 3, 4];
    let q = &raw mut m;
    let (lo, hi) = (q as *mut u8, unsafe { &raw mut m[2] });
    unsafe { ptr::copy_nonoverlapping(lo as *const u8, hi, 2) };
    assert!(m == [1, 2, 1, 2]);
}
