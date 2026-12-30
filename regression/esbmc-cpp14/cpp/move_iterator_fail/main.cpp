#include <cassert>
#include <iterator>

int main()
{
  int b[3] = {1, 2, 3};
  assert(*std::make_reverse_iterator(b + 2) == 3);
}
