#include <cassert>

int destroyed;

struct C
{
  int *p;
  C(int x) : p(new int(x)) {}
  C(const C &o) : p(new int(*o.p)) {}
  ~C()
  {
    ++destroyed;
    delete p;
  }
};

C arms(bool b) { return b ? C(*C(1).p) : C(2); }
C argument(bool b) { return C(b ? *C(3).p : 4); }

int main()
{
  {
    C c = arms(true);
    assert(*c.p == 1);
    assert(destroyed == 1);
  }
  assert(destroyed == 2);
  {
    C c = arms(false);
    assert(*c.p == 2);
    assert(destroyed == 2);
  }
  assert(destroyed == 3);
  {
    C c = argument(true);
    assert(*c.p == 3);
    assert(destroyed == 4);
  }
  assert(destroyed == 5);
  {
    C c = argument(false);
    assert(*c.p == 4);
    assert(destroyed == 5);
  }
  assert(destroyed == 6);
}
