#include <assert.h>

unsigned __VERIFIER_nondet_uint(void);
union u1 { unsigned char v; };
union u2 { unsigned char v[2]; };

int main(void)
{
  union u1 buf[4];
  unsigned k = __VERIFIER_nondet_uint();
  __CPROVER_assume(k < 3);
  union u2 w = {{1, 2}};
  *(union u2 *)&buf[k] = w;
  assert(buf[k].v == 1 && buf[k + 1].v == 2);
  return 0;
}
