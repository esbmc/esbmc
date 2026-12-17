#include <cassert>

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
    try
    {
      throw E();
    }
    catch (E &)
    {
      // `throw;` escapes the inner try unmatched; the outer handler is the
      // last one for the object.
      try
      {
        throw;
      }
      catch (int)
      {
      }
    }
  }
  catch (E &e)
  {
    kept = &e;
  }
  assert(*kept->p == 1);
  return 0;
}
