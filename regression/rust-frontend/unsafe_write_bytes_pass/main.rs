use std::ptr;

fn main() {
    let b = esbmc::any_u8();
    let mut a8 = [9u8; 4];
    let mut a16 = [9u16; 4];
    let mut a32 = [9u32; 4];
    let mut a64 = [9u64; 4];
    let mut a128 = [9u128; 4];
    let mut s32 = [9i32; 4];
    unsafe {
        ptr::write_bytes(a8.as_mut_ptr(), b, 3);
        ptr::write_bytes(a16.as_mut_ptr(), b, 3);
        ptr::write_bytes(a32.as_mut_ptr(), b, 3);
        ptr::write_bytes(a64.as_mut_ptr(), b, 3);
        ptr::write_bytes(a128.as_mut_ptr(), b, 3);
        ptr::write_bytes(s32.as_mut_ptr(), b, 3);
    }
    let w = b as u32;
    let mut i = 0;
    while i < 3 {
        assert!(a8[i] == b);
        assert!(a16[i] == (b as u16) * 0x0101);
        assert!(a32[i] == w * 0x0101_0101);
        assert!(a64[i] == (b as u64) * 0x0101_0101_0101_0101);
        assert!(a128[i] == (b as u128) * 0x0101_0101_0101_0101_0101_0101_0101_0101);
        assert!(s32[i] as u32 == w * 0x0101_0101);
        i += 1;
    }
    // Elements past the count are untouched.
    assert!(a8[3] == 9 && a16[3] == 9 && a32[3] == 9 && a64[3] == 9 && a128[3] == 9 && s32[3] == 9);

    // 0xff bytes make a signed element -1.
    let mut m = [0i64; 2];
    unsafe { ptr::write_bytes(m.as_mut_ptr(), 0xff, 2) };
    assert!(m[0] == -1 && m[1] == -1);

    // Method form, starting inside the array.
    let mut z = [5u32; 4];
    unsafe { z.as_mut_ptr().add(1).write_bytes(0, 2) };
    assert!(z == [5, 0, 0, 5]);

    // A symbolic count within the array.
    let n = esbmc::any_u32();
    esbmc::assume(n <= 4);
    let mut y = [1u16; 4];
    unsafe { ptr::write_bytes(y.as_mut_ptr(), 0, n as usize) };
    let mut j = 0;
    while j < 4 {
        if (j as u32) < n {
            assert!(y[j] == 0);
        } else {
            assert!(y[j] == 1);
        }
        j += 1;
    }

    // An empty write through a pointer at the end of the array.
    let e = [0u32; 2];
    unsafe { ptr::write_bytes(e.as_ptr().add(2) as *mut u32, 7, 0) };
}
