// esbmc/esbmc#3894: (fails) a side-effecting operand converted to a shared
// virtual base is evaluated once, and a null pointer stays null.
#include <cassert>

struct V
{
  int v = 1;
};
struct B : virtual V
{
  int b = 2;
};
struct C : virtual V
{
  int c = 3;
};
struct D : B, C
{
};

D gd;
int calls = 0;
D *get()
{
  ++calls;
  return &gd;
}
D &getr()
{
  ++calls;
  return gd;
}
D *getnull()
{
  ++calls;
  return nullptr;
}
D make()
{
  return D();
}

int main()
{
  get()->v = 5;
  assert(calls == 1 && gd.v == 5);
  assert(getr().v == 5 && calls == 2);
  C *cp = get();
  assert(calls == 3 && cp->v == 5);
  V *pv = get();
  assert(calls == 5 && pv->v == 5);
  V *pn = getnull();
  assert(calls == 5 && pn == nullptr);
  assert(make().v == 1);
  const V &r = make();
  assert(r.v == 1);
  return 0;
}
