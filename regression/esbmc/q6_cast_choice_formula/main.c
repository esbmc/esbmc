#include <stdint.h>
int g[16];
enum status
{
  OK = 5,
  BAD = 7
};
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int c = __VERIFIER_nondet_int();
  unsigned i = __VERIFIER_nondet_uint();
  long wide = i < 9 ? 5 : -1;
  if (wide == 5)
    *(int *)(base + 4 * i) = 1;
  unsigned j = __VERIFIER_nondet_uint();
  unsigned char narrow = j < 9 ? 5 : -1;
  if (narrow == 5)
    *(int *)(base + 4 * j) = 2;
  unsigned k = __VERIFIER_nondet_uint();
  enum status st = k < 9 ? OK : BAD;
  if (st == OK)
    *(int *)(base + 4 * k) = 3;
  unsigned m = __VERIFIER_nondet_uint();
  int nested = m < 9 ? 5 : c ? 2 : -1;
  long sum = 3L * nested - 1;
  if (sum == 14)
    *(int *)(base + 4 * m) = 4;
  unsigned n = __VERIFIER_nondet_uint();
  int merged;
  if (n < 9)
    merged = 5;
  else
    merged = -1;
  long copy = merged;
  if (copy == 5)
    *(int *)(base + 4 * n) = 5;
  unsigned o = __VERIFIER_nondet_uint();
  int held = o < 9;
  unsigned char flag = held;
  long code = flag + 4;
  if (code == 5)
    *(int *)(base + 4 * o) = 6;
  __ESBMC_assert(g[0] <= 6, "last store");
  return 0;
}
