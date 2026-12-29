#[repr(u8)]
#[derive(Clone, Copy)]
enum Level {
    Low = 1,
    High = 4,
}

fn main() {
    let (mut a, mut b) = ([Level::Low; 3], [Level::High; 3]);
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    unsafe { *(&raw mut a[i] as *mut u8) = 4 };
    std::mem::swap(&mut a, &mut b);
    assert!(a[i] as u8 == 4 && b[i] as u8 == 4 && b[(i + 1) % 3] as u8 == 1);
}
