#include <cassert>
#include <tuple>

int live, peak;

struct C
{
  int id;
  C(int i) : id(i)
  {
    count();
  }
  C(const C &o) : id(o.id)
  {
    count();
  }
  C &operator=(const C &) = default;
  ~C()
  {
    --live;
  }
  static void count()
  {
    if (++live > peak)
      peak = live;
  }
};

int main()
{
  {
    std::tuple<C, C, C> a(1, 2, 3), b(4, 5, 6);
    assert(live == 6);
    peak = live;
    a.swap(b);
    // [tuple.swap]: one element is swapped at a time, so one temporary is alive.
    assert(peak == 7);
    assert(std::get<0>(a).id == 4 && std::get<0>(b).id == 1);
    assert(std::get<1>(a).id == 5 && std::get<1>(b).id == 2);
    assert(std::get<2>(a).id == 6 && std::get<2>(b).id == 3);
  }
  assert(live == 0);
}
