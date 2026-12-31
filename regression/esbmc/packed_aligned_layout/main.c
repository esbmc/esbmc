#include <assert.h>
#include <stddef.h>
#include <stdint.h>

struct __attribute__((packed, aligned(16))) S
{
  char c;
  int i;
};
union __attribute__((packed, aligned(16))) V
{
  char c;
  int i;
};
struct T
{
  char c;
  struct S s;
  char d;
  union V v;
  char e;
};

int main(void)
{
  // `packed` applies to the members, `aligned` to the type
  struct S s;
  union V v;
  struct T t;
  assert((uintptr_t)&s % 16 == 0 && (uintptr_t)&v % 16 == 0);
  assert((char *)&t.s - (char *)&t == offsetof(struct T, s));
  assert((char *)&t.v - (char *)&t == offsetof(struct T, v));
  assert(&t.e - (char *)&t == offsetof(struct T, e));
  union V a[2] = {0}, *p = &a[1];
  p->i = 3;
  v = *p;
  assert(v.i == 3 && (char *)p - (char *)a == 16);
  assert((char *)&s.i - (char *)&s == 1);
}
