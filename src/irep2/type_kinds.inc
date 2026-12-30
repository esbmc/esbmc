// Single source of truth for irep2 type kinds.
//
// Includers must `#define IREP2_TYPE(kind, pretty_name)` before including this
// file and `#undef IREP2_TYPE` after. The order of the entries is the order of
// the `type2t::type_ids` enum.
//
// Arguments:
//   kind         — bare identifier (e.g. `array`), from which the generators
//                  derive `<kind>_type2t`, `<kind>_id`, `is_<kind>_type`,
//                  `to_<kind>_type` and `try_to_<kind>_type`.
//   pretty_name  — string literal used by pretty() and in diagnostics. It
//                  currently always matches `kind`; expr_kinds.inc has
//                  exceptions.

IREP2_TYPE(bool,       "bool")
IREP2_TYPE(empty,      "empty")
IREP2_TYPE(symbol,     "symbol")
IREP2_TYPE(struct,     "struct")
IREP2_TYPE(union,      "union")
IREP2_TYPE(code,       "code")
IREP2_TYPE(array,      "array")
IREP2_TYPE(vector,     "vector")
IREP2_TYPE(pointer,    "pointer")
IREP2_TYPE(unsignedbv, "unsignedbv")
IREP2_TYPE(signedbv,   "signedbv")
IREP2_TYPE(fixedbv,    "fixedbv")
IREP2_TYPE(floatbv,    "floatbv")
IREP2_TYPE(complex,    "complex")
IREP2_TYPE(cpp_name,   "cpp_name")
