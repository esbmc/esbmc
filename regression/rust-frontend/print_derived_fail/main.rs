use std::collections::{BTreeMap, HashMap, LinkedList};

#[derive(Debug)]
enum Shape {
    Circle { radius: f64 },
    Line(Point, Point),
    Empty,
}
#[derive(Debug)]
struct Point {
    x: f32,
    y: f32,
}
#[derive(Debug)]
struct Drawing<'a, T> {
    name: &'a str,
    shapes: Vec<Shape>,
    next: Option<Box<Drawing<'a, T>>>,
    tags: Result<BTreeMap<u8, String>, T>,
}
fn main() {
    let radius = esbmc::any_f64();
    let line = Shape::Line(Point { x: 0.0, y: 1.0 }, Point { x: 2.0, y: 3.0 });
    let inner = Drawing {
        name: "inner",
        shapes: vec![Shape::Empty],
        next: None,
        tags: Err('e'),
    };
    let mut drawing = Drawing {
        name: "outer",
        shapes: vec![Shape::Circle { radius }, line],
        next: Some(Box::new(inner)),
        tags: Ok(BTreeMap::from([(1, String::from("one"))])),
    };
    println!("{:?} {drawing:#?}", drawing.shapes[0]);
    println!("{:>2$} {:?}", radius, 'c', 8);
    drawing.shapes.pop();
    println!("{:?} {:?}", [1, 2], (LinkedList::from([1u8]), HashMap::from([(1, 2.5)])));
    assert!(drawing.shapes.len() == 2);
}
