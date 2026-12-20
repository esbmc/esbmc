#include <cassert>
// <stdexcept> brings in the exception_ptr model, which must not stop the
// exception object from being destroyed.
#include <stdexcept>

struct E
{
  int *p;
  E() : p(new int(1))
  {
  }
  E(const E &o) : p(new int(*o.p))
  {
  }
  ~E()
  {
    delete p;
  }
};

int main()
{
  E *kept = nullptr;
  try
  {
    throw E();
  }
  catch (E &e)
  {
    kept = &e;
  }
  // The exception object died with its last handler.
  assert(*kept->p == 1);
  return 0;
}
