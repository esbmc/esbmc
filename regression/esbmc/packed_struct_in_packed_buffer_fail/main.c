#include <assert.h>
// A packed struct is copied to and from bytes at an address of no alignment.
struct __attribute__((packed)) inner
{
  unsigned char a;
  unsigned b;
};
struct __attribute__((packed)) outer
{
  char tag;
  char buffer[sizeof(struct inner)];
};
unsigned nondet_uint();
int main()
{
  struct outer o;
  unsigned x = nondet_uint();
  struct inner s = {1, x}, *p = (struct inner *)o.buffer;
  *p = s;
  struct inner q = *p;
  assert(q.a == 1 && q.b == x + 1);
}
