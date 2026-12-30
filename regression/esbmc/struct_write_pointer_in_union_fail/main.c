// A pointer in a union is written through a struct of another type: the write
// must reach the pointer, not the integers it shares its bytes with.
#include <assert.h>
struct source
{
  union
  {
    struct
    {
      int low;
      int high;
    } parts;
    char *text;
  } u;
  long id;
};
struct target
{
  void *data;
  long id;
};
int main()
{
  char c = 5, d = 6;
  struct source s;
  s.u.text = &c;
  s.id = 7;
  struct target t = {&d, 8};
  *(struct target *)&s = t;
  assert(s.id == 8);
  assert(!(s.u.text == &d && *s.u.text == 6));
}
