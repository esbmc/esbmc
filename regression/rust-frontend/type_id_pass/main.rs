// `TypeId`s are equal exactly for the same type: types of equal layout differ,
// and an associated type is the type it names.
use std::any::TypeId;

struct Metres(u32);
struct Feet(u32);

trait Associated {
    type Typ;
}
impl<T> Associated for T {
    type Typ = T;
}

fn same<T: 'static + ?Sized, U: 'static + ?Sized>() -> bool {
    TypeId::of::<T>() == TypeId::of::<U>()
}

const WORD: TypeId = TypeId::of::<u32>();
static KNOWN: Option<TypeId> = Some(TypeId::of::<Feet>());

struct Tagged {
    id: TypeId,
    value: u32,
}

fn main() {
    assert!(same::<Metres, Metres>());
    assert!(!same::<Metres, Feet>());
    assert!(!same::<u32, i32>());
    assert!(!same::<Metres, u32>());
    assert!(!same::<&'static u32, &'static mut u32>());
    assert!(!same::<[u8], str>());
    assert!(same::<<u32 as Associated>::Typ, u32>());

    assert!(KNOWN == Some(TypeId::of::<Feet>()) && KNOWN != Some(WORD));

    let value = esbmc::any_u32();
    let id = if value > 7 { TypeId::of::<Metres>() } else { WORD };
    let tagged = Tagged { id, value };
    assert!((tagged.id == TypeId::of::<u32>()) == (tagged.value <= 7));
    assert!((tagged.id != TypeId::of::<Metres>()) == (Metres(value).0 <= Feet(7).0));
}
