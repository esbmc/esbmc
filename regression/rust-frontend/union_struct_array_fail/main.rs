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
    let row = Row { word: 0x0807_0605_0403_0201 };
    unsafe {
        assert!(row.pixels[i].red < 8);
        assert!(row.pixels[i].green < 8);
    }
}
