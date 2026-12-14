#[derive(Clone, Copy)]
enum Shape {
    Circle(u8),
    Rect { w: u8, h: u8 },
    Empty,
}

#[repr(u8)]
#[derive(Clone, Copy)]
enum Level {
    Low = 1,
    High = 200,
}

enum Signed {
    Neg = -2,
    Pos = 3,
}

struct Tagged {
    shape: Shape,
    level: Level,
}

fn area(s: Shape) -> u16 {
    match s {
        Shape::Circle(r) => r as u16 * 3,
        Shape::Rect { w, h } => w as u16 * h as u16,
        Shape::Empty => 0,
    }
}

fn half(x: i16) -> Option<i16> {
    if x % 2 == 0 { Some(x / 2) } else { None }
}

fn main() {
    let x = esbmc::any_u8();
    let s = if x < 10 {
        Shape::Circle(x)
    } else if x < 100 {
        Shape::Rect { w: x, h: 2 }
    } else {
        Shape::Empty
    };
    let a = area(s);
    assert!(if x < 10 { a == x as u16 * 3 } else if x < 100 { a == x as u16 * 2 } else { a == 0 });

    let t = Tagged { shape: s, level: if x == 0 { Level::Low } else { Level::High } };
    let l = t.level as i32;
    assert!((x == 0 && l == 1) || (x != 0 && l == 200));
    let n = if x > 50 { Signed::Neg } else { Signed::Pos };
    let d = n as i8;
    assert!(d == -2 || d == 3);
    match t.shape {
        Shape::Rect { w, .. } if w > 90 => assert!(x > 90 && x < 100),
        Shape::Rect { h, .. } => assert!(h == 2),
        Shape::Circle(_) => assert!(x < 10),
        Shape::Empty => assert!(x >= 100),
    }

    let v = x as i16 - 100;
    let mut o = half(v);
    if let Some(ref mut h) = o {
        *h += 1;
    }
    match o {
        Some(h) => assert!(v % 2 == 0 && h == v / 2 + 1),
        None => assert!(v % 2 != 0),
    }
    let r = &o;
    assert!(matches!(r, Some(_)) == (v % 2 == 0));
}
