use std::mem::transmute;

#[repr(i16)]
enum Level {
    Low = -300,
    Zero = 0,
    High = 300,
}

fn main() {
    let x = esbmc::any_i16();
    esbmc::assume(x == -300 || x == 0 || x == 300);
    let level = unsafe { transmute::<[u8; 2], Level>(x.to_le_bytes()) };
    match level {
        Level::Low => assert!(x < 0),
        Level::Zero => assert!(x == 0),
        Level::High => assert!(x > 0),
    }
    assert!(unsafe { transmute::<Level, u16>(level) } == x as u16);
}
