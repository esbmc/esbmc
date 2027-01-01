#include <util/irep/type.h>

unsigned bv_width(const typet &type);

/// Whether \p type is an integer type with fewer bits than \p other, as the
/// type of a bit-field has fewer than its declared type.
bool is_narrower_integer(const typet &type, const typet &other);
