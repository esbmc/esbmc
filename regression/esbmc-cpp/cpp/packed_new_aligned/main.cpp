#include <cassert>
#include <cstdint>

struct __attribute__((packed)) S
{
  int i;
  char c[21];
};
union __attribute__((packed)) U
{
  int i;
  char c[21];
};

int main()
{
  S *s = new S, *t = new S[2];
  U *u = new U, *v = new U[2];
  assert((uintptr_t)s % 16 == 0 && (uintptr_t)t % 16 == 0);
  assert((uintptr_t)u % 16 == 0 && (uintptr_t)v % 16 == 0);
  int *p = &s->i, *q = &v->i;
  *p = 1;
  *q = 2;
  assert(s->i == 1 && v->i == 2);
}
