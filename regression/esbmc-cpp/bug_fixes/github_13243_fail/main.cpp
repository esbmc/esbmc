// esbmc/esbmc#13243: a 12-element tuple built in a loop took exponential time
// to rewrite the loop's symbols during GOTO processing.
#include <cassert>
#include <tuple>

int main()
{
  for (int i = 0; i < 2; i++)
  {
    std::tuple<int, int, int, int, int, int, int, int, int, int, int, int> t(
      i, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
    assert(std::get<0>(t) == i);
    assert(std::get<11>(t) == 12);
  }
}
