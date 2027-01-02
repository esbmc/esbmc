#include <cassert>
#include <source_location>

int line_of(int line = __builtin_LINE())
{
  return line;
}

const char *caller(const char *name = __builtin_FUNCTION())
{
  return name;
}

int nested(int line = line_of())
{
  return line;
}

int own(int line = [] { return __builtin_LINE(); }())
{
  return line;
}

struct S
{
  int line = __builtin_LINE();
  S()
  {
  }
};

struct A
{
  int line = __builtin_LINE();
};

int main()
{
  auto here = std::source_location::current();
  assert(here.line() == 39);
  assert(here.column() == 15);
  assert(caller()[0] == 'm' && caller()[1] == 'a');
  assert(line_of() == 43);
  assert(line_of(3) == 3);
  assert(nested() == 45);
  assert(own() == 19);
  S s;
  assert(s.line == 27);
  A a{};
  assert(a.line == 49);
}
