use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Node {
    Start,
    Id(u8),
}
#[derive(Clone, Default, PartialEq)]
struct Graph {
    edges: HashMap<u8, HashSet<Node>>,
}
fn main() {
    let x = esbmc::any_u8();
    let mut g = Graph::default();
    g.edges.entry(1).or_default().insert(Node::Start);
    g.edges.entry(1).or_default().insert(Node::Id(x));
    assert!(g.edges[&1].len() == 2 && g.edges[&1].contains(&Node::Id(x)));
    assert!(g.clone() == g);
}
