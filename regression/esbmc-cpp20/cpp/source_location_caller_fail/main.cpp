#include <cassert>
#include <source_location>

int main()
{
  auto first = std::source_location::current();
  auto second = std::source_location::current();
  assert(first.line() == second.line());
}
