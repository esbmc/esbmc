#include <assert.h>

struct Part
{
  unsigned char data[8];
  void *link;
};

struct Object
{
  struct Part a, b;
};

int nondet_int(void);

int main(void)
{
  struct Object obj = {0};
  void **slot = nondet_int() ? &obj.a.link : &obj.b.link;
  void *value = &obj.a.data[3];
  *slot = value;
  assert(obj.b.link == value);
}
