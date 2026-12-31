// A long chain of distinct types is finite: none of them is recursive.
struct Last {
    v: u8,
}
macro_rules! chain {
    ($prev:ident) => {};
    ($prev:ident $t:ident $($rest:ident)*) => {
        #[allow(dead_code)]
        struct $t {
            v: u8,
            p: Option<Box<$prev>>,
        }
        chain!($t $($rest)*);
    };
}
chain!(Last A B C D E F G H I J K L M N O P Q R S T U V W X);

fn main() {
    let x = esbmc::any_u8();
    let a = A { v: 1, p: Some(Box::new(Last { v: x })) };
    assert!(a.p.as_ref().unwrap().v == x && a.v == 1);
    let end = X { v: x, p: None };
    assert!(end.v == x && end.p.is_none());
}
