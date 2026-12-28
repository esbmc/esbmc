use std::mem::transmute;

fn double(x: u8) -> u16 {
    x as u16 * 2
}

fn negate(x: u8) -> u16 {
    !(x as u16)
}

fn main() {
    let x = esbmc::any_u8();
    let table = [double as *const (), negate as *const ()];
    let f = unsafe { transmute::<*const (), fn(u8) -> u16>(table[(x % 2) as usize]) };
    let result = f(x);
    assert!(result == if x % 2 == 0 { x as u16 * 2 } else { !(x as u16) });
    let raw = unsafe { transmute::<fn(u8) -> u16, *const u8>(f) };
    let g: fn(u8) -> u16 = unsafe { transmute(raw as *mut u8) };
    assert!(g(x) == result);
}
