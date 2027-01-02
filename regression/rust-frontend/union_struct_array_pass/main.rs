#[repr(C)]
#[derive(Clone, Copy)]
struct Pixel {
    red: u8,
    green: u8,
}

#[repr(C)]
union Row {
    word: u64,
    pixels: [Pixel; 4],
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    let mut row = Row { word: 0 };
    unsafe {
        row.pixels[i].green = 0xab;
        assert!(row.word == 0xab00 << (16 * i));
        row.word = 0x0807_0605_0403_0201;
        assert!(row.pixels[i].red as usize == 2 * i + 1);
    }
}
