#[derive(Clone, Copy)]
struct Point {
    x: u8,
    y: i16,
}

#[derive(Clone, Copy)]
struct Marker;

struct Shape {
    corners: [Point; 2],
    tag: (bool, ()),
    marker: Marker,
}

#[derive(Clone, Copy)]
enum Light {
    Red,
    Green,
}

#[derive(Clone, Copy)]
enum Command {
    Move { dx: i8, dy: i8 },
    Wait(u16),
    Stop,
}

impl Point {
    const ORIGIN: Point = Point { x: 0, y: 0 };
}

const CORNER: Point = Point { x: 7, y: -3 };
const PAIR: (u8, i32) = (200, -70000);
const TABLE: [u16; 4] = [10, 20, 300, 4000];
const SHAPE: Shape = Shape {
    corners: [Point::ORIGIN, CORNER],
    tag: (true, ()),
    marker: Marker,
};
const START: Light = Light::Green;
const STEP: Command = Command::Move { dx: -1, dy: 2 };
const PAUSE: Command = Command::Wait(500);
const MAYBE: Option<u8> = Some(42);
const NOTHING: Option<u8> = None;
const FLAG: Option<bool> = Some(false);
const LIGHT: Option<Light> = Some(Light::Red);

fn distance(p: Point) -> i32 {
    p.x as i32 - p.y as i32
}

fn duration(c: Command) -> u16 {
    match c {
        Command::Move { dx, dy } => (dx as i16 + dy as i16) as u16,
        Command::Wait(t) => t,
        Command::Stop => 0,
    }
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 4);

    let p = CORNER;
    assert!(p.x == 7 && p.y == -3);
    assert!(distance(CORNER) == 10);
    assert!(distance(Point::ORIGIN) == 0);

    assert!(PAIR.0 == 200 && PAIR.1 == -70000);
    let t = TABLE;
    let v = t[x as usize];
    assert!(v == if x == 0 { 10 } else if x == 1 { 20 } else if x == 2 { 300 } else { 4000 });

    let s = SHAPE;
    assert!(s.corners[0].x == 0 && s.corners[1].y == -3);
    assert!(s.tag.0);
    let _m: Marker = s.marker;
    let points = [CORNER; 3];
    assert!(points[x as usize % 3].x == 7);
    let wrapped = (CORNER, x);
    assert!(wrapped.0.y == -3 && wrapped.1 == x);

    let light = if x == 3 { Light::Red } else { START };
    assert!(matches!(light, Light::Green) == (x != 3));
    assert!(duration(STEP) == 1);
    assert!(duration(PAUSE) == 500);
    assert!(duration(Command::Stop) == 0);
    match MAYBE {
        Some(m) => assert!(m == 42),
        None => assert!(false),
    }
    assert!(matches!(NOTHING, None));
    assert!(matches!(FLAG, Some(false)));
    assert!(matches!(LIGHT, Some(Light::Red)));
}
