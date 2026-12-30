use std::mem::MaybeUninit;

#[derive(Clone, Copy, PartialEq)]
struct Padded {
    a: u8,
    b: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Empty,
    Square(u32),
}

fn main() {
    let x = esbmc::any_u32();
    let mut structs = [const { MaybeUninit::<Padded>::uninit() }; 2];
    let s = structs.write_copy_of_slice(&[Padded { a: 1, b: x }, Padded { a: 2, b: 3 }]);
    assert!(s[0].a == 1 && s[0].b == x && s[1] == Padded { a: 2, b: 3 });
    let mut enums = [const { MaybeUninit::<Shape>::uninit() }; 2];
    let s = enums.write_copy_of_slice(&[Shape::Square(x), Shape::Empty]);
    assert!(s[0] == Shape::Square(x) && s[1] == Shape::Empty);
    let mut floats = [const { MaybeUninit::<f32>::uninit() }; 1];
    assert!(floats.write_copy_of_slice(&[1.5])[0] == 1.5);
    let mut bools = [const { MaybeUninit::<bool>::uninit() }; 2];
    let s = bools.write_copy_of_slice(&[x > 5, true]);
    assert!(s[0] == (x > 5) && s[1]);
    let mut pairs = [const { MaybeUninit::<[bool; 2]>::uninit() }; 1];
    let s = pairs.write_copy_of_slice(&[[x > 5, false]]);
    assert!(s[0][0] == (x > 5) && !s[0][1]);
    let mut chars = [const { MaybeUninit::<char>::uninit() }; 1];
    assert!(chars.write_copy_of_slice(&['z'])[0] == 'z');
    let mut refs = [const { MaybeUninit::<&u32>::uninit() }; 1];
    assert!(*refs.write_copy_of_slice(&[&x])[0] == x);
    let mut arrays = [const { MaybeUninit::<[u16; 2]>::uninit() }; 1];
    assert!(arrays.write_copy_of_slice(&[[7, 8]])[0][1] == 8);
}
