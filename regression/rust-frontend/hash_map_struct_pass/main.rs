use std::collections::HashMap;

#[derive(Clone, PartialEq, Eq, Hash)]
enum Name {
    Id(u8),
    Pair(u8, bool),
}
#[derive(Clone, Default, PartialEq)]
struct Table {
    ids: HashMap<Name, usize>,
}
impl Table {
    fn get_or_insert(&mut self, name: &Name) -> usize {
        if let Some(&id) = self.ids.get(name) {
            return id;
        }
        let id = self.ids.len();
        self.ids.insert(name.clone(), id);
        id
    }
}
fn main() {
    let mut table = Table::default();
    let id = table.get_or_insert(&Name::Id(4));
    let pair = table.get_or_insert(&Name::Pair(4, true));
    assert!(id != pair);
    assert!(table.get_or_insert(&Name::Id(4)) == id);
    let copy = table.clone();
    assert!(copy == table);
    let maps = [Some(copy.ids), None];
    assert!(maps[0].as_ref().map(|m| m.len()) == Some(2));
}
