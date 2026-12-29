#include <cassert>
#include <optional>

int main()
{
  // value() of an empty optional throws.
  std::optional<int> a;
  bool caught = false;
  try
  {
    a.value();
  }
  catch (const std::bad_optional_access &)
  {
    caught = true;
  }
  assert(caught);

  std::optional b(4);
  std::optional<unsigned> c = b;
  assert(*c == 4);
  c = a;
  assert(!c);
  swap(a, b);
  assert(*a == 4 && !b);
}
