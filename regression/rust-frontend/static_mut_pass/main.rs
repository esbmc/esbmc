static mut COUNTER: u8 = 0;
static mut TABLE: [u32; 3] = [10, 20, 30];

struct Point {
    x: i16,
    y: i16,
}
static mut ORIGIN: Point = Point { x: 1, y: -1 };

fn bump() -> u8 {
    unsafe {
        COUNTER += 1;
        COUNTER
    }
}

fn main() {
    assert!(bump() == 1);
    assert!(bump() == 2);
    let n = esbmc::any_u8();
    esbmc::assume(n < 3);
    unsafe {
        TABLE[n as usize] += 1;
        assert!(TABLE[0] + TABLE[1] + TABLE[2] == 61);
        ORIGIN.x += ORIGIN.y;
        assert!(ORIGIN.x == 0 && ORIGIN.y == -1);
        assert!(COUNTER == 2);
    }
}
