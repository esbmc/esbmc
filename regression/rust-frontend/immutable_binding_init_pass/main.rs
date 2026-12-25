fn read<T: Copy>(p: *const T) -> T {
    unsafe { p.read() }
}

fn sum(n: u32) -> u32 {
    let here = n;
    let rest = if n == 0 { 0 } else { sum(n - 1) };
    read(&raw const here) + read(&raw const rest)
}

fn main() {
    let v = esbmc::any_u8();
    let deferred;
    if v > 9 {
        deferred = [v, 1];
    } else {
        deferred = [v, 2];
    }
    assert!(read(&raw const deferred)[0] == v);
    let mut i = 0u8;
    while i < 3 {
        let square = i * i;
        assert!(read(&raw const square) == i * i);
        i += 1;
    }
    let (a, b) = (v, v ^ 1);
    assert!(read(&raw const a) == read(&raw const b) ^ 1);
    let bytes: [u8; 4] = unsafe { core::mem::transmute(0x0102_0304u32) };
    assert!(read(&raw const bytes) == [4, 3, 2, 1]);
    let some = Some(v);
    match read(&raw const some) {
        Some(w) => assert!(read(&raw const w) == v),
        None => unreachable!(),
    }
    assert!(sum(3) == 6);
}
