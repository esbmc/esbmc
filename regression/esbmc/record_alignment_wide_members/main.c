/* On x86-64 a record with a _BitInt(65) member is 8-aligned, and one with a
 * 32-byte vector member is 32-aligned. The members' widths tell neither. */
typedef int v8si __attribute__((vector_size(32)));

struct wide
{
  _BitInt(65) x;
};

struct lanes
{
  v8si x;
};

unsigned nondet_uint(void);

int main(void)
{
  _Alignas(64) char buf[128] = {0};
  unsigned i = nondet_uint();
  __ESBMC_assume(i <= 2);
  struct wide w = *(struct wide *)(buf + 8 * i);
  struct lanes l = *(struct lanes *)(buf + 32 * i);
  __ESBMC_assert(w.x == 0, "wide");
  __ESBMC_assert(l.x[0] == 0, "lanes");
  return 0;
}
