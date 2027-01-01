/* A record with a 32-byte vector member is 32-aligned on x86-64, so it cannot
 * be read at every multiple of 16. */
typedef int v8si __attribute__((vector_size(32)));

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
  struct lanes l = *(struct lanes *)(buf + 16 * i);
  __ESBMC_assert(l.x[0] == 0, "lanes");
  return 0;
}
