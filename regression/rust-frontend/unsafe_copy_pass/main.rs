#[derive(Clone, Copy)]
struct P {
    a: u16,
    b: u16,
}

fn main() {
    let src = [esbmc::any_u8(), esbmc::any_u8(), 7, 9];
    let mut dst = [0u8; 4];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    unsafe { core::ptr::copy_nonoverlapping(src.as_ptr().add(1), dst.as_mut_ptr(), n) };
    let mut i = 0;
    while i < 4 {
        if i < n {
            assert!(dst[i] == src[i + 1]);
        } else {
            assert!(dst[i] == 0);
        }
        i += 1;
    }

    let s = [P { a: 1, b: 2 }, P { a: 3, b: 4 }];
    let mut t = [P { a: 0, b: 0 }; 2];
    unsafe { core::ptr::copy_nonoverlapping(&raw const s as *const P, &raw mut t as *mut P, 2) };
    assert!(t[0].a == 1 && t[0].b == 2 && t[1].a == 3 && t[1].b == 4);

    // A count of zero touches neither pointer.
    let dangling: *const u8;
    {
        let x = 1u8;
        dangling = &raw const x;
    }
    unsafe { core::ptr::copy_nonoverlapping(dangling, dst.as_mut_ptr(), 0) };
}
